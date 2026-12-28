import argparse, json, os, sys, collections, logging
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import load_training_config, prepare_tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--config_path", required=True)
ap.add_argument("--members", nargs="+", required=True)  # name=beam_candidates.json
ap.add_argument("--priority", nargs="+", default=["avgbcc", "avgbase1", "avgvia"])
ap.add_argument("--output_dir", required=True)
ap.add_argument("--cross", nargs="+", default=[])
args = ap.parse_args()
logger = logging.getLogger("beam"); logging.basicConfig(level=logging.INFO)
config = load_training_config(args.config_path, logger=logger)
tokenizer = prepare_tokenizer(config, logger)

members = {}
for spec in args.members:
    k, v = spec.split("=", 1)
    members[k] = json.load(open(v))
cross = {}
for spec in args.cross:
    k, v = spec.split("=", 1)
    rows = sorted(json.load(open(v)), key=lambda r: r["idx"])
    cross[k] = [r["scores"] for r in rows]
names = list(members.keys())
rows0 = sorted(members[names[0]], key=lambda r: r["idx"])
refs = [r["original"] for r in rows0]
n = len(refs)
for k in names:
    rows = sorted(members[k], key=lambda r: r["idx"])
    assert [r["idx"] for r in rows] == list(range(n)), k
    assert [r["original"] for r in rows] == refs, k

canon_cache = {}
def canon(s):
    if s in canon_cache: return canon_cache[s]
    try:
        m = Chem.MolFromSmiles(s)
        c = Chem.MolToSmiles(m, canonical=True) if m is not None else None
    except Exception:
        c = None
    canon_cache[s] = c
    return c

tok_cache = {}
def toks(s):
    if s not in tok_cache:
        tok_cache[s] = tokenizer.encode(s, add_special_tokens=False)
    return tok_cache[s]

fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fp_cache = {}
def fp(c):
    if c is None: return None
    if c not in fp_cache:
        m = Chem.MolFromSmiles(c)
        fp_cache[c] = fpgen.GetFingerprint(m) if m is not None else None
    return fp_cache[c]

ref_c = [canon(x) for x in refs]
# per-member per-sample candidate dict: key -> {raw, canon, valid, score}
member_cands = {k: [] for k in names}
for k in names:
    rows = sorted(members[k], key=lambda r: r["idx"])
    for r in rows:
        d = {}
        for rank, c in enumerate(r["cands"]):
            ck = c["canon"] if c.get("canon") is not None else c["smiles"]
            if ck not in d or c["score"] > d[ck]["score"]:
                d[ck] = {"raw": c["smiles"], "canon": c.get("canon"), "valid": bool(c.get("valid")),
                         "score": float(c["score"]), "rank": rank}
        member_cands[k].append(d)

def build_pool(ks, i, rule, cross=None):
    prio = [k for k in args.priority if k in ks]
    pool = {}
    for k in ks:
        cands = member_cands[k][i]
        if rule == "valid":
            items = {c: d for c, d in cands.items() if d["valid"]}
            if not items:
                items = cands
        else:
            items = cands
        for c, d in items.items():
            if c not in pool:
                pool[c] = {"votes": 0, "members": [], "scores": {}, "valid": d["valid"],
                           "raw": d["raw"], "canon": d["canon"]}
            pool[c]["votes"] += 1
            pool[c]["members"].append(k)
            pool[c].setdefault("member_ranks", {})[k] = d.get("rank", 0)
            if cross and k in cross and i < len(cross[k]) and c in cross[k][i]:
                pool[c]["scores"][k] = float(cross[k][i][c])
            else:
                pool[c]["scores"][k] = d["score"]
    for c, d in pool.items():
        vals = list(d["scores"].values())
        d["mean_score"] = float(np.mean(vals))
        d["sum_score"] = float(np.sum(vals))
        d["priority"] = min(((prio.index(k), d.get("member_ranks", {}).get(k, 0)) for k in d["members"] if k in prio), default=(99, 99))
    return pool

def rank_pool(pool, rank_mode):
    def key(c):
        d = pool[c]
        if rank_mode == "vote_priority":
            return (-d["votes"], d["priority"], c)
        if rank_mode == "vote_confidence":
            return (-d["votes"], -int(d["valid"]), -d["mean_score"], d["priority"], c)
        if rank_mode == "score_rank":
            return (-d["mean_score"], -d["votes"], -int(d["valid"]), d["priority"], c)
        if rank_mode == "loglik_sum":
            return (-d["sum_score"], -d["votes"], -int(d["valid"]), d["priority"], c)
        if rank_mode == "cross_score":
            return (-d["cross_mean"], -d["votes"], -int(d["valid"]), d["priority"], c)
        if rank_mode == "cross_sum":
            return (-d["cross_sum"], -d["votes"], -int(d["valid"]), d["priority"], c)
        raise ValueError(rank_mode)
    return sorted(pool.keys(), key=key)

def metrics_for(ks, rule, rank_mode, cross=None):
    if cross is None:
        cross = globals().get("cross", {})
    top1=top3=top5=top10=oracle=valid=0
    tok_acc=0.0; sims=[]; uq=[]; vc=[]; votes_top=[]
    for i in range(n):
        pool = build_pool(ks, i, rule, cross=cross)
        ranked = rank_pool(pool, rank_mode)
        pred = ranked[0]
        rc = ref_c[i]
        pc = canon(pred)
        top1 += int(rc is not None and pc == rc)
        valid += int(pc is not None)
        uq.append(len(ranked)); vc.append(sum(1 for c in ranked if pool[c]["valid"]))
        top3 += int(rc in ranked[:3]); top5 += int(rc in ranked[:5]); top10 += int(rc in ranked[:10])
        oracle += int(any(pool[c]["canon"] == rc for c in ranked))
        votes_top.append(pool[pred]["votes"])
        tr = toks(refs[i]); tp = toks(pred); m = min(len(tr), len(tp))
        tok_acc += (sum(1 for a,b in zip(tr[:m], tp[:m]) if a == b)/m if m > 0 else 0.0)
        fr = fp(rc); fp2 = fp(pc)
        if fr is not None and fp2 is not None:
            sims.append(DataStructs.TanimotoSimilarity(fr, fp2))
    return {"n": n, "rule": rule, "rank_mode": rank_mode, "members": ks,
            "top1": round(100*top1/n,2),
            "top3": round(100*top3/n,2), "top5": round(100*top5/n,2), "top10": round(100*top10/n,2),
            "token_acc": round(100*tok_acc/n,2), "valid": round(100*valid/n,2),
            "tanimoto": round(float(np.mean(sims)),4) if sims else None,
            "avg_unique_cands": round(float(np.mean(uq)),2), "avg_valid_cands": round(float(np.mean(vc)),2),
            "oracle_union": round(100*oracle/n,2),
            "avg_top1_votes": round(float(np.mean(votes_top)),2)}

combos = [("base1+bcc", ["avgbase1","avgbcc"]), ("base1+via", ["avgbase1","avgvia"]),
          ("bcc+via", ["avgbcc","avgvia"]), ("base1+bcc+via", ["avgbase1","avgbcc","avgvia"])]
out = []
for label, ks in combos:
    for rule in ["majority", "valid"]:
        for rank_mode in ["vote_priority", "vote_confidence", "score_rank", "loglik_sum"]:
            m = metrics_for(ks, rule, rank_mode)
            m["combo"] = label; out.append(m)
            print("BEAM", label, rule, rank_mode,
                  json.dumps({k:v for k,v in m.items() if k not in ("members","n","rule","combo","rank_mode")}), flush=True)
# single model beam metrics
for k in names:
    rows = sorted(members[k], key=lambda r: r["idx"])
    top1=top3=top5=top10=valid=0; tok_acc=0.0; sims=[]
    for i,r in enumerate(rows):
        rc = ref_c[i]
        cands = r["cands"]
        top1 += int(rc is not None and cands[0]["canon"] == rc)
        top3 += int(any(c["canon"] == rc for c in cands[:3]))
        top5 += int(any(c["canon"] == rc for c in cands[:5]))
        top10 += int(any(c["canon"] == rc for c in cands[:10]))
        chosen = next((c for c in cands if c["valid"]), cands[0])
        pc = chosen["canon"]
        valid += int(pc is not None)
        tr = toks(refs[i]); tp = toks(chosen["smiles"]); m = min(len(tr), len(tp))
        tok_acc += (sum(1 for a,b in zip(tr[:m], tp[:m]) if a == b)/m if m > 0 else 0.0)
        fr = fp(rc); fp2 = fp(pc)
        if fr is not None and fp2 is not None:
            sims.append(DataStructs.TanimotoSimilarity(fr, fp2))
    out.append({"n": n, "rule": "beam_single", "rank_mode": "beam", "members": [k],
                "top1": round(100*top1/n,2), "top3": round(100*top3/n,2),
                "top5": round(100*top5/n,2), "top10": round(100*top10/n,2),
                "token_acc": round(100*tok_acc/n,2), "valid": round(100*valid/n,2),
                "tanimoto": round(float(np.mean(sims)),4) if sims else None,
                "avg_unique_cands": 10.0, "avg_valid_cands": None, "oracle_union": round(100*top10/n,2),
                "avg_top1_votes": None})
os.makedirs(args.output_dir, exist_ok=True)
json.dump(out, open(os.path.join(args.output_dir, "beam_rerank_metrics.json"), "w"), indent=2)
