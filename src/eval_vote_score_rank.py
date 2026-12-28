import argparse, collections, json, os, sys, logging
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import load_training_config, prepare_tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--config_path", required=True)
ap.add_argument("--members", nargs="+", required=True)   # name=pred_json
ap.add_argument("--logprobs", nargs="+", required=True)  # name=logprob_json
ap.add_argument("--priority", nargs="+", default=["avgbcc", "avgbase1", "avgvia"])
ap.add_argument("--output_dir", required=True)
args = ap.parse_args()
logger = logging.getLogger("vote"); logging.basicConfig(level=logging.INFO)
config = load_training_config(args.config_path, logger=logger)
tokenizer = prepare_tokenizer(config, logger)

members = {}
for spec in args.members:
    k, v = spec.split("=", 1); members[k] = json.load(open(v))
logs = {}
for spec in args.logprobs:
    k, v = spec.split("=", 1)
    rows = json.load(open(v))
    logs[k] = {int(r["idx"]): float(r["mean_logprob"]) for r in rows}

names = list(members.keys())
refs = [r["original"] for r in members[names[0]]]
n = len(refs)
for k in names:
    rows = sorted(members[k], key=lambda r: r["idx"])
    assert [r["original"] for r in rows] == refs, k
    assert sorted(logs[k].keys()) == list(range(n)), k
for k in names:
    vals = np.array(list(logs[k].values()))
    print("LOGPROB_STATS", k, "mean", round(float(vals.mean()), 4),
          "median", round(float(np.median(vals)), 4),
          "p10", round(float(np.percentile(vals, 10)), 4),
          "p90", round(float(np.percentile(vals, 90)), 4), flush=True)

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
    if s not in tok_cache: tok_cache[s] = tokenizer.encode(s, add_special_tokens=False)
    return tok_cache[s]

fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fp_cache = {}
def fp(c):
    if c is None: return None
    if c not in fp_cache:
        m = Chem.MolFromSmiles(c); fp_cache[c] = fpgen.GetFingerprint(m) if m is not None else None
    return fp_cache[c]

ref_c = [canon(x) for x in refs]
pred_raw = {k: [r["greedy"] for r in sorted(members[k], key=lambda r: r["idx"])] for k in names}
pred_c = {k: [canon(x) for x in pred_raw[k]] for k in names}
def out_str(k, i):
    return pred_c[k][i] if pred_c[k][i] is not None else pred_raw[k][i]

def build_pool(ks, i, rule):
    prio = [k for k in args.priority if k in ks]
    cands = [(k, out_str(k, i)) for k in ks if (rule != "valid" or pred_c[k][i] is not None)]
    if not cands:
        cands = [(k, out_str(k, i)) for k in ks]
    pool = {}
    for k, c in cands:
        if c not in pool:
            pool[c] = {"votes": 0, "members": [], "logprobs": [], "valid": canon(c) is not None}
        pool[c]["votes"] += 1
        pool[c]["members"].append(k)
        pool[c]["logprobs"].append(logs[k][i])
    for c, d in pool.items():
        d["mean_logprob"] = float(np.mean(d["logprobs"]))
        d["priority"] = min((prio.index(k) for k in d["members"]), default=99)
    return pool, prio

def rank_pool(pool, rank_mode):
    def key(c):
        d = pool[c]
        if rank_mode == "vote":
            return (-d["votes"], -int(d["valid"]), -d["mean_logprob"], d["priority"], c)
        elif rank_mode == "score":
            return (-d["mean_logprob"], -d["votes"], -int(d["valid"]), d["priority"], c)
        elif rank_mode == "vote_valid_priority":
            return (-d["votes"], -int(d["valid"]), d["priority"], c)
        else:  # old priority-only tie-break, for reference
            return (-d["votes"], d["priority"], c)
    return sorted(pool.keys(), key=key)

def metrics_for(ks, rule, rank_mode):
    prio = [k for k in args.priority if k in ks]
    top1=top3=top5=top10=oracle=valid=all_same=strict=0
    tok_acc=0.0; sims=[]; uq=[]; vc=[]
    for i in range(n):
        pool, _ = build_pool(ks, i, rule)
        ranked = rank_pool(pool, rank_mode)
        pred = ranked[0]
        rc = ref_c[i]; pc = canon(pred)
        top1 += int(rc is not None and pc == rc)
        valid += int(pc is not None)
        uq.append(len(ranked)); vc.append(sum(1 for c in ranked if canon(c) is not None))
        top3 += int(rc in ranked[:3]); top5 += int(rc in ranked[:5]); top10 += int(rc in ranked[:10])
        oracle += int(any(pred_c[k][i] == rc for k in ks))
        all_same += int(len(pool) == 1)
        strict += int(pool[pred]["votes"] * 2 > len(ks))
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
            "consistency_all_same": round(100*all_same/n,2), "strict_majority": round(100*strict/n,2),
            "avg_unique_cands": round(float(np.mean(uq)),2), "avg_valid_cands": round(float(np.mean(vc)),2),
            "oracle_union": round(100*oracle/n,2)}

combos = [("base1+bcc", ["avgbase1","avgbcc"]), ("base1+via", ["avgbase1","avgvia"]),
          ("bcc+via", ["avgbcc","avgvia"]), ("base1+bcc+via", ["avgbase1","avgbcc","avgvia"])]
out = []
for label, ks in combos:
    for rule in ["majority", "valid"]:
        for rank_mode in ["vote", "score", "vote_valid_priority", "vote_priority_only"]:
            m = metrics_for(ks, rule, rank_mode); m["combo"] = label; out.append(m)
            print("VOTE", label, rule, rank_mode,
                  json.dumps({k:v for k,v in m.items() if k not in ("members","n","rule","combo","rank_mode")}),
                  flush=True)
os.makedirs(args.output_dir, exist_ok=True)
json.dump(out, open(os.path.join(args.output_dir, "vote_score_rank_metrics.json"), "w"), indent=2)
