#!/usr/bin/env python3
import argparse, json, os, sys, time
import numpy as np
import torch
from tqdm import tqdm

src = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, src)
import test as T
from config import load_training_config, prepare_tokenizer


def make_inputs(batch, enabled):
    return dict(
        c_peaks=batch.get("c_nmr_peaks") if "c_nmr" in enabled else None,
        h_features=batch.get("h_nmr_features") if "h_nmr" in enabled else None,
        formula_vector=batch.get("formula_vector") if "formula" in enabled else None,
        c_nmr_mask=batch.get("c_nmr_mask") if "c_nmr" in enabled else None,
        h_nmr_mask=batch.get("h_nmr_mask") if "h_nmr" in enabled else None,
    )


def compute_logprobs(model_module, inp, seqs, bs, K, config):
    flat = seqs.reshape(bs * K, -1)
    def rep(x):
        if x is None:
            return None
        if torch.is_tensor(x):
            return x.repeat_interleave(K, dim=0)
        if isinstance(x, list):
            return [v for v in x for _ in range(K)]
        return x
    inp2 = {k: rep(v) for k, v in inp.items()}
    labels = flat.clone()
    labels[labels == config.PAD_TOKEN_ID] = -100
    with torch.no_grad():
        out = model_module(
            c_peaks=inp2["c_peaks"],
            h_features=inp2["h_features"],
            formula_vector=inp2["formula_vector"],
            smiles_ids=labels,
            c_nmr_mask=inp2["c_nmr_mask"],
            h_nmr_mask=inp2["h_nmr_mask"],
        )
        logp = torch.log_softmax(out.logits.float(), dim=-1)
        mask = (flat != config.PAD_TOKEN_ID)
        tok = flat.clamp(min=0)
        gathered = logp.gather(-1, tok.unsqueeze(-1)).squeeze(-1)
        lp = (gathered * mask).sum(dim=-1)
    return lp.view(bs, K).tolist()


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
    ap.add_argument("--decode", choices=["greedy", "beam", "power"], default="greedy")
    ap.add_argument("--beam_size", type=int, default=5)
    ap.add_argument("--num_samples", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=1.5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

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
        with torch.no_grad():
            if args.decode == "greedy":
                gen = model_module.generate(**inp, max_length=max_len, num_beams=1, do_sample=False)
                cands = [[gen[i]] for i in range(bs)]
                logps = None
            elif args.decode == "beam":
                b = args.beam_size
                rg = model_module.generate(**inp, max_length=max_len, num_beams=b, num_return_sequences=b, do_sample=False, early_stopping=True)
                rg = rg.view(bs, b, -1)
                cands = [[rg[i, j] for j in range(b)] for i in range(bs)]
                logps = None
            else:
                K = args.num_samples
                sg = model_module.generate(**inp, max_length=max_len, num_beams=1, do_sample=True, temperature=args.temperature, top_k=0, top_p=1.0, num_return_sequences=K)
                sg = sg.view(bs, K, -1)
                cands = [[sg[i, j] for j in range(K)] for i in range(bs)]
                logps = compute_logprobs(model_module, inp, sg, bs, K, config)
        for i in range(bs):
            ref = orig[i]
            sms = [model_module.tokens_to_smiles(c) for c in cands[i]]
            row = {"idx": args.offset + n + i, "original": ref}
            if args.decode == "power":
                w = [(args.alpha - 1.0) * lp for lp in logps[i]]
                valids = [j for j, s in enumerate(sms) if T.is_valid_smiles(s)]
                pool = valids if valids else list(range(len(sms)))
                best_j = max(pool, key=lambda j: w[j])
                chosen = sms[best_j]
                row["power"] = chosen
                row["power_ok"] = float(T.calculate_sequence_accuracy(ref, chosen))
                row["cands"] = sms
                row["weights"] = w
            elif args.decode == "beam":
                first = sms[0]
                chosen = first
                for s in sms:
                    if T.is_valid_smiles(s):
                        chosen = s
                        break
                row["beam_top1"] = first
                row["beam_top1_ok"] = float(T.calculate_sequence_accuracy(ref, first))
                row["rerank"] = chosen
                row["rerank_ok"] = float(T.calculate_sequence_accuracy(ref, chosen))
                row["cands"] = sms
            else:
                chosen = sms[0]
                row["greedy"] = chosen
                row["greedy_ok"] = float(T.calculate_sequence_accuracy(ref, chosen))
            row["valid"] = bool(T.is_valid_smiles(chosen))
            row["similarity"] = T.calculate_smiles_similarity(ref, chosen)
            cm = batch.get("c_nmr_mask"); hm = batch.get("h_nmr_mask")
            if cm is not None:
                row["n_c_peaks"] = int(cm[i].sum().item())
            if hm is not None:
                row["n_h_peaks"] = int(hm[i].sum().item())
            rows.append(row)
        n += bs
    elapsed = time.time() - t0
    keys = [k for k in rows[0].keys() if k.endswith("_ok")]
    summary = {"n": len(rows), "decode": args.decode, "ckpt": args.ckpt_path, "config": args.config_path,
               "elapsed_s": elapsed, "valid_ratio": float(np.mean([r["valid"] for r in rows])),
               "similarity": float(np.mean([r["similarity"] for r in rows if r["similarity"] >= 0]))}
    for k in keys:
        summary[k] = float(np.mean([r[k] for r in rows]))
    with open(os.path.join(config.SAVE_DIR, "eval_tool_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(config.SAVE_DIR, "eval_tool_per_sample.json"), "w") as f:
        json.dump(rows, f)
    print("EVAL_TOOL_SUMMARY", json.dumps(summary))


if __name__ == "__main__":
    main()
