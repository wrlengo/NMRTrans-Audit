import argparse, collections, json, os, sys, logging
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import load_training_config, prepare_tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--config_path", required=True)
ap.add_argument("--members", nargs="+", required=True)
ap.add_argument("--priority", nargs="+", default=["avgbcc", "avgbase1", "avgvia"])
ap.add_argument("--output_dir", required=True)
args = ap.parse_args()
logger = logging.getLogger("vote"); logging.basicConfig(level=logging.INFO)
config = load_training_config(args.config_path, logger=logger)
tokenizer = prepare_tokenizer(config, logger)
members = {}
for spec in args.members:
    k, v = spec.split("=", 1); members[k] = json.load(open(v))
names = list(members.keys())
refs = [r["original"] for r in members[names[0]]]
n = len(refs)
for k in names: assert [r["original"] for r in members[k]] == refs, k
canon_cache = {}
def canon(s):
    if s in canon_cache: return canon_cache[s]
    try:
        m = Chem.MolFromSmiles(s)
        c = Chem.MolToSmiles(m, canonical=True) if m is not None else None
    except Exception: c = None
    canon_cache[s] = c; return c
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
pred_raw = {k: [r["greedy"] for r in members[k]] for k in names}
pred_c = {k: [canon(x) for x in pred_raw[k]] for k in names}
def out_str(k, i):
    return pred_c[k][i] if pred_c[k][i] is not None else pred_raw[k][i]
def vote_one(ks, i, rule):
    prio = [k for k in args.priority if k in ks]
    cands = [(k, out_str(k, i)) for k in ks if (rule != "valid" or pred_c[k][i] is not None)]
    if not cands:
        cands = [(k, out_str(k, i)) for k in ks]
    cnt = collections.Counter(c for _, c in cands)
    maxc = max(cnt.values())
    tied = set(c for c, v in cnt.items() if v == maxc)
    for k in prio:
        if out_str(k, i) in tied:
            return out_str(k, i), cnt, len(cands), maxc
    return list(tied)[0], cnt, len(cands), maxc
def metrics_for(ks, rule):
    top1=top3=top5=top10=oracle=valid=all_same=strict=0
    tok_acc=0.0; sims=[]; uq=[]; vc=[]
    prio = [k for k in args.priority if k in ks]
    for i in range(n):
        pred, cnt, nv, maxc = vote_one(ks, i, rule)
        rc = ref_c[i]; pc = canon(pred)
        top1 += int(rc is not None and pc == rc)
        valid += int(pc is not None)
        # rank unique candidates: count desc, then priority order
        ranked = sorted(cnt.items(), key=lambda kv: (-kv[1], next((j for j,k in enumerate(prio) if out_str(k,i)==kv[0]), 99), kv[0]))
        uniq = [c for c,_ in ranked]
        uq.append(len(uniq)); vc.append(sum(1 for c in uniq if canon(c) is not None))
        top3 += int(rc in uniq[:3]); top5 += int(rc in uniq[:5]); top10 += int(rc in uniq[:10])
        oracle += int(any(pred_c[k][i] == rc for k in ks))
        all_same += int(len(set(out_str(k,i) for k in ks)) == 1)
        strict += int(maxc * 2 > len(ks))
        tr = toks(refs[i]); tp = toks(pred); m = min(len(tr), len(tp))
        tok_acc += (sum(1 for a,b in zip(tr[:m], tp[:m]) if a == b)/m if m > 0 else 0.0)
        fr = fp(rc); fp2 = fp(pc)
        if fr is not None and fp2 is not None:
            sims.append(DataStructs.TanimotoSimilarity(fr, fp2))
    return {"n": n, "rule": rule, "members": ks, "top1": round(100*top1/n,2),
            "top3": round(100*top3/n,2), "top5": round(100*top5/n,2), "top10": round(100*top10/n,2),
            "token_acc": round(100*tok_acc/n,2), "valid": round(100*valid/n,2),
            "tanimoto": round(float(np.mean(sims)),4) if sims else None,
            "consistency_all_same": round(100*all_same/n,2), "strict_majority": round(100*strict/n,2),
            "avg_unique_cands": round(float(np.mean(uq)),2), "avg_valid_cands": round(float(np.mean(vc)),2),
            "oracle_union": round(100*oracle/n,2)}
combos = [("base1+bcc", ["avgbase1","avgbcc"]), ("base1+via", ["avgbase1","avgvia"]),
          ("bcc+via", ["avgbcc","avgvia"]), ("base1+bcc+via", ["avgbase1","avgbcc","avgvia"])]
out=[]
for label, ks in combos:
    for rule in ["majority","valid"]:
        m = metrics_for(ks, rule); m["combo"]=label; out.append(m)
        print("VOTE", label, rule, json.dumps({k:v for k,v in m.items() if k not in ("members","n","rule","combo")}))
os.makedirs(args.output_dir, exist_ok=True)
json.dump(out, open(os.path.join(args.output_dir,"vote_full_metrics.json"),"w"), indent=2)
