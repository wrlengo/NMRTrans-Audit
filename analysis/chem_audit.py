import json, collections, os, sys, time
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog("rdApp.*")

ROOT = "/home/bingxing2/home/scx9kyg/NMR/code/NMRTrans/results"
MEMBER_FILES = {
    "avgbase1": f"{ROOT}/full_avgbase1_merged/eval_tool_per_sample.json",
    "avgbcc": f"{ROOT}/full_avgbcc_merged/eval_tool_per_sample.json",
    "avgvia": f"{ROOT}/full_avgvia_merged/eval_tool_per_sample.json",
}
PRIORITY = ["avgbcc", "avgbase1", "avgvia"]
REF_ROW = json.load(open(MEMBER_FILES["avgbase1"]))
REF_ROW = sorted(REF_ROW, key=lambda r: r["idx"])
N = len(REF_ROW)
REFS = [r["original"] for r in REF_ROW]
NC = [int(r["n_c_peaks"]) for r in REF_ROW]
NH = [int(r["n_h_peaks"]) for r in REF_ROW]

canon_cache = {}
def canon(s):
    if s is None:
        return None
    if s in canon_cache:
        return canon_cache[s]
    try:
        m = Chem.MolFromSmiles(s)
        c = Chem.MolToSmiles(m, canonical=True) if m is not None else None
    except Exception:
        c = None
    canon_cache[s] = c
    return c

# load members and canonical predictions
pred = {}
valid = {}
for k, path in MEMBER_FILES.items():
    rows = sorted(json.load(open(path)), key=lambda r: r["idx"])
    assert [r["idx"] for r in rows] == list(range(N))
    assert [r["original"] for r in rows] == REFS
    pred[k] = [r["greedy"] for r in rows]
    valid[k] = [canon(x) is not None for x in pred[k]]

ref_c = [canon(x) for x in REFS]

def out_str(k, i):
    c = canon(pred[k][i])
    return c if c is not None else pred[k][i]

def vote_one(ks, i, rule):
    prio = [k for k in PRIORITY if k in ks]
    cands = [(k, out_str(k, i)) for k in ks if (rule != "valid" or valid[k][i])]
    if not cands:
        cands = [(k, out_str(k, i)) for k in ks]
    cnt = collections.Counter(c for _, c in cands)
    maxc = max(cnt.values())
    tied = set(c for c, v in cnt.items() if v == maxc)
    for k in prio:
        if out_str(k, i) in tied:
            return out_str(k, i)
    return sorted(tied)[0]

# beam union + cross scores
print("loading beam union/cross...", flush=True)
union = json.load(open(f"{ROOT}/beam_rerank/beam_union.json"))
union = sorted(union, key=lambda r: r["idx"])
cross = {}
for k in ["avgbase1", "avgbcc", "avgvia"]:
    rows = sorted(json.load(open(f"{ROOT}/beam_rerank/cross_{k}.json")), key=lambda r: r["idx"])
    cross[k] = [r["scores"] for r in rows]
assert len(union) == N

def beam_one(ks, i, rule="valid", rank_mode="score_rank"):
    prio = [k for k in PRIORITY if k in ks]
    pool = []
    for c in union[i]["candidates"]:
        if rule == "valid" and not c.get("valid", False):
            continue
        ms = [m for m in c.get("members", []) if m in ks]
        if not ms:
            continue
        scores = []
        for m in ms:
            sc = cross[m][i].get(c["key"])
            if sc is not None:
                scores.append(float(sc))
        if not scores:
            continue
        mean_score = float(np.mean(scores))
        votes = len(ms)
        priority = min(prio.index(m) for m in ms if m in prio) if any(m in prio for m in ms) else 99
        pool.append((c["key"], mean_score, votes, int(bool(c.get("valid", False))), priority))
    if not pool:
        return None
    if rank_mode == "score_rank":
        pool.sort(key=lambda x: (-x[1], -x[2], -x[3], x[4], x[0]))
    elif rank_mode == "vote_priority":
        pool.sort(key=lambda x: (-x[2], x[4], x[0]))
    else:
        raise ValueError(rank_mode)
    return pool[0][0]

print("building per-sample predictions...", flush=True)
greedy3 = [vote_one(["avgbase1", "avgbcc", "avgvia"], i, "valid") for i in range(N)]
greedy2_novia = [vote_one(["avgbase1", "avgbcc"], i, "valid") for i in range(N)]
beam3 = [beam_one(["avgbase1", "avgbcc", "avgvia"], i, "valid", "score_rank") for i in range(N)]
beam2_novia = [beam_one(["avgbase1", "avgbcc"], i, "valid", "score_rank") for i in range(N)]

def top1(preds, idxs):
    return 100.0 * sum(1 for i in idxs if ref_c[i] is not None and canon(preds[i]) == ref_c[i]) / len(idxs)

print("overall greedy3", round(top1(greedy3, range(N)), 2), "beam3", round(top1(beam3, range(N)), 2), flush=True)

# descriptors
print("computing descriptors...", flush=True)
smarts_chain = Chem.MolFromSmarts("[CH2][CH2][CH2][CH2]")
def desc_for(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    d = {
        "heavy": m.GetNumHeavyAtoms(),
        "formula": rdMolDescriptors.CalcMolFormula(m),
        "aromatic": any(a.GetIsAromatic() for a in m.GetAtoms()),
        "heteroaromatic": any(a.GetIsAromatic() and a.GetSymbol() != "C" for a in m.GetAtoms()),
        "heteroatom": any(a.GetSymbol() not in ("C", "H") for a in m.GetAtoms()),
        "long_chain": m.HasSubstructMatch(smarts_chain),
        "rings": m.GetRingInfo().NumRings(),
    }
    try:
        d["chiral"] = len(Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False)) > 0
    except Exception:
        d["chiral"] = False
    return d

DESC = [desc_for(s) for s in REFS]
assert all(d is not None for d in DESC)

def formula_check(preds, idxs):
    ok = 0
    fm = 0
    neutral = 0
    for i in idxs:
        p = preds[i]
        if p is None:
            continue
        m = Chem.MolFromSmiles(p)
        if m is None:
            continue
        ok += 1
        if rdMolDescriptors.CalcMolFormula(m) == DESC[i]["formula"]:
            fm += 1
        if Chem.GetFormalCharge(m) == 0:
            neutral += 1
    n = len(idxs)
    return round(100*ok/n, 2), round(100*fm/n, 2), round(100*neutral/n, 2)

methods = {
    "checkpoint_avg": [pred["avgbcc"][i] for i in range(N)],
    "via_avg": [pred["avgvia"][i] for i in range(N)],
    "greedy_vote_V": greedy3,
    "beam_score_V": beam3,
}
# Note: per-sample prediction strings for checkpoint_avg/via_avg are raw; top1 handles canon.

def summarize(idxs, label):
    if not idxs:
        return None
    row = {"label": label, "n": len(idxs)}
    for name, p in methods.items():
        row[name] = round(top1(p, idxs), 2)
    row["greedy_LOO_via_delta"] = round(top1(greedy3, idxs) - top1(greedy2_novia, idxs), 2)
    row["beam_LOO_via_delta"] = round(top1(beam3, idxs) - top1(beam2_novia, idxs), 2)
    # formula checks for vote/beam/checkpoint/via
    for name, p in [("checkpoint_avg", methods["checkpoint_avg"]), ("via_avg", methods["via_avg"]),
                    ("greedy_vote_V", greedy3), ("beam_score_V", beam3)]:
        ok, fm, neut = formula_check(p, idxs)
        row[name + "_formula_match"] = fm
        row[name + "_neutral"] = neut
        row[name + "_chem_valid"] = ok
    return row

strata = {}
strata["heavy_atoms"] = []
for label, lo, hi in [("<15", 0, 14), ("15-24", 15, 24), ("25-34", 25, 34), ("35-49", 35, 49), (">=50", 50, 10**9)]:
    idxs = [i for i in range(N) if lo <= DESC[i]["heavy"] <= hi]
    strata["heavy_atoms"].append(summarize(idxs, label))
strata["13C_peaks"] = []
for label, lo, hi in [("0-5", 0, 5), ("6-10", 6, 10), ("11-20", 11, 20), ("21-30", 21, 30), ("31-60", 31, 10**9)]:
    idxs = [i for i in range(N) if lo <= NC[i] <= hi]
    strata["13C_peaks"].append(summarize(idxs, label))
strata["chemical_class"] = []
for key, label in [("aromatic", "aromatic"), ("heteroaromatic", "heteroaromatic"),
                   ("long_chain", "long aliphatic chain"), ("heteroatom", "heteroatom"),
                   ("chiral", "stereocenter")]:
    idxs = [i for i in range(N) if DESC[i][key]]
    strata["chemical_class"].append(summarize(idxs, label))
strata["ring_count"] = []
for label, lo, hi in [("0", 0, 0), ("1-2", 1, 2), ("3-4", 3, 4), (">=5", 5, 10**9)]:
    idxs = [i for i in range(N) if lo <= DESC[i]["rings"] <= hi]
    strata["ring_count"].append(summarize(idxs, label))

overall = summarize(list(range(N)), "all")
out = {"n": N, "overall": overall, "strata": strata}
os.makedirs(f"{ROOT}/chem_audit", exist_ok=True)
json.dump(out, open(f"{ROOT}/chem_audit/chem_audit.json", "w"), indent=2)
print(json.dumps(out, indent=2))
