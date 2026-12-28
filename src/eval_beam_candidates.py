#!/usr/bin/env python3
import argparse, json, os, sys, time
import numpy as np
import torch
from tqdm import tqdm

src = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, src)
import test as T
from config import load_training_config, prepare_tokenizer
from eval_tool import make_inputs


def canon_smiles(s):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    try:
        m = Chem.MolFromSmiles(s)
        return Chem.MolToSmiles(m, canonical=True) if m is not None else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_path", required=True)
    ap.add_argument("--ckpt_path", required=True)
    ap.add_argument("--features", default="c_nmr,h_nmr,formula")
    ap.add_argument("--test_file", default="cache/test.pkl.lz4")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--beam_size", type=int, default=10)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    np.random.seed(1234)
    logger = T.logger
    config = load_training_config(args.config_path, logger=logger)
    config.SAVE_DIR = os.path.abspath(args.output_dir)
    os.makedirs(config.SAVE_DIR, exist_ok=True)
    config.TEST_BATCH_SIZE = args.batch_size
    tokenizer = prepare_tokenizer(config, logger)
    model = T.load_model(config, tokenizer, args.ckpt_path)
    model.eval()
    model_module = T.get_model_module(model)
    device = next(model_module.parameters()).device
    enabled = T.resolve_enabled_features(T.parse_features(args.features), model_module)
    loader = T.build_test_dataloader(config, tokenizer, test_file=args.test_file, enabled_features=enabled)
    max_len = config.MAX_SMILES_LENGTH_WITH_SPECIAL_TOKENS

    rows = []
    n = 0
    pos = 0
    t0 = time.time()
    for batch in tqdm(loader):
        if args.limit and n >= args.limit:
            break
        bs0 = len(batch["original_smiles"])
        if pos + bs0 <= args.offset:
            pos += bs0
            continue
        start = max(0, args.offset - pos) if pos < args.offset else 0
        pos += bs0
        if start > 0:
            for k in list(batch.keys()):
                v = batch[k]
                if torch.is_tensor(v):
                    batch[k] = v[start:]
                elif isinstance(v, list):
                    batch[k] = v[start:]
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        bs = len(batch["original_smiles"])
        use = min(bs, args.limit - n) if args.limit else bs
        if use < bs:
            for k in list(batch.keys()):
                v = batch[k]
                if torch.is_tensor(v):
                    batch[k] = v[:use]
                elif isinstance(v, list):
                    batch[k] = v[:use]
            bs = use
        orig = batch["original_smiles"]
        inp = make_inputs(batch, enabled)
        b = args.beam_size
        with torch.no_grad():
            out = model_module.generate(
                **inp, max_length=max_len, num_beams=b, num_return_sequences=b,
                do_sample=False, early_stopping=True,
                return_dict_in_generate=True, output_scores=True,
            )
        seqs = out.sequences.view(bs, b, -1)
        scores = out.sequences_scores.view(bs, b).float().cpu().tolist()
        for i in range(bs):
            ref = orig[i]
            ref_c = canon_smiles(ref)
            cands = []
            for j in range(b):
                smi = model_module.tokens_to_smiles(seqs[i, j])
                c = canon_smiles(smi)
                cands.append({
                    "smiles": smi,
                    "canon": c,
                    "valid": bool(c is not None),
                    "score": float(scores[i][j]),
                    "rank": j,
                })
            first = cands[0]
            chosen = next((c for c in cands if c["valid"]), cands[0])
            topk = {}
            for k in (1, 3, 5, 10):
                topk[str(k)] = float(any(c["canon"] == ref_c for c in cands[:k]))
            row = {
                "idx": args.offset + n + i,
                "original": ref,
                "cands": cands,
                "beam_top1": first["smiles"],
                "beam_top1_ok": float(first["canon"] == ref_c),
                "beam_topk_ok": topk,
                "rerank": chosen["smiles"],
                "rerank_ok": float(chosen["canon"] == ref_c),
                "valid": bool(chosen["valid"]),
                "similarity": T.calculate_smiles_similarity(ref, chosen["smiles"]),
            }
            cm = batch.get("c_nmr_mask"); hm = batch.get("h_nmr_mask")
            if cm is not None:
                row["n_c_peaks"] = int(cm[i].sum().item())
            if hm is not None:
                row["n_h_peaks"] = int(hm[i].sum().item())
            rows.append(row)
        n += bs
    elapsed = time.time() - t0
    summary = {
        "n": len(rows), "decode": "beam", "beam_size": args.beam_size,
        "ckpt": args.ckpt_path, "config": args.config_path, "elapsed_s": elapsed,
        "valid_ratio": float(np.mean([r["valid"] for r in rows])),
        "similarity": float(np.mean([r["similarity"] for r in rows if r["similarity"] >= 0])),
        "beam_top1_ok": float(np.mean([r["beam_top1_ok"] for r in rows])),
        "rerank_ok": float(np.mean([r["rerank_ok"] for r in rows])),
    }
    for k in (1, 3, 5, 10):
        summary[f"beam_top{k}_ok"] = float(np.mean([r["beam_topk_ok"][str(k)] for r in rows]))
    with open(os.path.join(config.SAVE_DIR, "beam_candidates_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(config.SAVE_DIR, "beam_candidates.json"), "w") as f:
        json.dump(rows, f)
    print("BEAM_SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
