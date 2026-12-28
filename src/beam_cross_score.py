#!/usr/bin/env python3
import argparse, json, os, sys, time
import numpy as np
import torch
from tqdm import tqdm
src = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, src)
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
    ap.add_argument("--union_json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    logger = T.logger
    cfg = load_training_config(args.config_path, logger=logger)
    cfg.TEST_BATCH_SIZE = args.batch_size
    tok = prepare_tokenizer(cfg, logger)
    union = json.load(open(args.union_json))
    if args.limit: union = union[:args.limit]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = T.load_model(cfg, tok, args.ckpt_path, device=device); model.eval(); mm = T.get_model_module(model)
    enabled = T.resolve_enabled_features(T.parse_features("c_nmr,h_nmr,formula"), mm)
    loader = T.build_test_dataloader(cfg, tok, test_file="cache/test.pkl.lz4", enabled_features=enabled)
    max_len = cfg.MAX_SMILES_LENGTH_WITH_SPECIAL_TOKENS
    pad = cfg.PAD_TOKEN_ID
    out = []
    n = 0; t0 = time.time()
    for batch in tqdm(loader):
        if args.limit and n >= args.limit: break
        bs0 = len(batch["original_smiles"])
        use = min(bs0, args.limit - n) if args.limit else bs0
        if use <= 0: break
        for k in list(batch.keys()):
            v = batch[k]
            if torch.is_tensor(v): batch[k] = v[:use]
            elif isinstance(v, list): batch[k] = v[:use]
        inp = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        inp = make_inputs(inp, enabled)
        # flatten all candidates in this batch
        seq_list = []
        keys_per_sample = []
        for j in range(use):
            row = union[n + j]
            keys = []
            for c in row["candidates"]:
                ids = tok.encode(c["smiles_for_scoring"], max_length=cfg.MAX_SMILES_LENGTH, add_special_tokens=True)
                if len(ids) > max_len:
                    ids = ids[:max_len - 1] + [cfg.EOS_TOKEN_ID]
                ids = ids + [pad] * (max_len - len(ids))
                seq_list.append(ids); keys.append(c["key"])
            keys_per_sample.append(keys)
        flat = torch.tensor(seq_list, dtype=torch.long, device=device)
        labels = flat.clone(); labels[labels == pad] = -100
        # expand inputs per candidate
        K = flat.shape[0]
        counts_t = torch.tensor([len(k) for k in keys_per_sample], device=device)
        def rep(x):
            if x is None: return None
            if torch.is_tensor(x): return x.repeat_interleave(counts_t, dim=0)
            if isinstance(x, list):
                return [v for v, c in zip(x, counts_t.tolist()) for _ in range(c)]
            return x
        inp2 = {k: rep(v) for k, v in inp.items()}
        # process in chunks to limit memory
        lp_all = []
        chunk = 128
        with torch.no_grad():
            for s in range(0, K, chunk):
                e = min(K, s + chunk)
                outs = mm(c_peaks=inp2["c_peaks"][s:e] if inp2["c_peaks"] is not None else None,
                          h_features=inp2["h_features"][s:e] if inp2["h_features"] is not None else None,
                          formula_vector=inp2["formula_vector"][s:e] if inp2["formula_vector"] is not None else None,
                          smiles_ids=labels[s:e],
                          c_nmr_mask=inp2["c_nmr_mask"][s:e] if inp2["c_nmr_mask"] is not None else None,
                          h_nmr_mask=inp2["h_nmr_mask"][s:e] if inp2["h_nmr_mask"] is not None else None)
                lp = torch.log_softmax(outs.logits.float(), dim=-1)
                m = (flat[s:e] != pad)
                g = lp.gather(-1, flat[s:e].clamp(min=0).unsqueeze(-1)).squeeze(-1)
                mean_lp = (g * m).sum(-1) / m.sum(-1).clamp(min=1)
                lp_all.extend(mean_lp.cpu().tolist())
        pos = 0
        for j in range(use):
            d = {}
            for k in keys_per_sample[j]:
                d[k] = float(lp_all[pos]); pos += 1
            out.append({"idx": n + j, "original": union[n + j]["original"], "scores": d})
        n += use
    json.dump(out, open(args.out, "w"))
    print("DONE", len(out), "time", round(time.time() - t0, 1), flush=True)

if __name__ == "__main__":
    main()
