import argparse, json, os, sys, logging
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

ap = argparse.ArgumentParser()
ap.add_argument("--members", nargs="+", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
members = {}
for spec in args.members:
    k, v = spec.split("=", 1); members[k] = json.load(open(v))
names = list(members.keys())
rows0 = sorted(members[names[0]], key=lambda r: r["idx"])
refs = [r["original"] for r in rows0]; n = len(refs)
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
    canon_cache[s] = c; return c

rows_sorted = {k: sorted(members[k], key=lambda r: r["idx"]) for k in names}
out = []
for i in range(n):
    pool = {}
    for k in names:
        row = rows_sorted[k][i]
        for c in row["cands"]:
            ck = c["canon"] if c.get("canon") is not None else c["smiles"]
            if ck not in pool:
                pool[ck] = {"key": ck, "canon": c.get("canon"), "valid": bool(c.get("valid")),
                            "smiles_for_scoring": c["canon"] if c.get("canon") is not None else c["smiles"],
                            "members": []}
            if k not in pool[ck]["members"]:
                pool[ck]["members"].append(k)
    out.append({"idx": i, "original": refs[i], "candidates": list(pool.values())})
json.dump(out, open(args.out, "w"))
print("UNION", len(out), "avg_cands", sum(len(r["candidates"]) for r in out)/len(out), flush=True)
