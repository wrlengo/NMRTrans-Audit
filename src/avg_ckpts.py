import argparse, os, torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    args = ap.parse_args()
    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in args.ckpts]
    ws = args.weights if args.weights else [1.0] * len(cks)
    assert len(ws) == len(cks)
    tot = sum(ws)
    ws = [w / tot for w in ws]
    sds = [c["state_dict"] for c in cks]
    avg = {}
    for k in sds[0].keys():
        vals = [sd[k] for sd in sds if k in sd]
        if len(vals) != len(sds):
            avg[k] = vals[0]
            continue
        if vals[0].is_floating_point():
            acc = sum(w * v.float() for w, v in zip(ws, vals))
            avg[k] = acc.to(vals[0].dtype)
        else:
            avg[k] = vals[0].clone()
    out = dict(cks[0])
    out["state_dict"] = avg
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(out, args.out)
    print(f"AVG_SAVED {args.out} n_ckpts={len(cks)} n_tensors={len(avg)} weights={ws}")

if __name__ == "__main__":
    main()
