import argparse, glob, json, os, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dirs", nargs="+", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
rows = []
for d in args.dirs:
    p = os.path.join(d, "eval_tool_per_sample.json")
    rows.extend(json.load(open(p)))
rows.sort(key=lambda r: r["idx"])
keys = [k for k in rows[0].keys() if k.endswith("_ok")]
summary = {
    "n": len(rows),
    "idx_min": rows[0]["idx"],
    "idx_max": rows[-1]["idx"],
    "decode": "greedy",
    "valid_ratio": float(np.mean([r["valid"] for r in rows])),
    "similarity": float(np.mean([r["similarity"] for r in rows if r["similarity"] >= 0])),
}
for k in keys:
    summary[k] = float(np.mean([r[k] for r in rows]))
os.makedirs(args.out, exist_ok=True)
with open(os.path.join(args.out, "eval_tool_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
with open(os.path.join(args.out, "eval_tool_per_sample.json"), "w") as f:
    json.dump(rows, f)
# paired CI via bootstrap
acc = np.array([r["greedy_ok"] for r in rows])
rng = np.random.default_rng(0)
bs = [acc[rng.integers(0, len(acc), len(acc))].mean() for _ in range(500)]
print("MERGE_SUMMARY", json.dumps(summary))
print("BOOT_95CI", round(100*np.percentile(bs, 2.5), 2), round(100*np.percentile(bs, 97.5), 2))
