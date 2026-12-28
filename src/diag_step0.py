#!/usr/bin/env python3
"""Step-0 comparison: how much does switching on VIA (with trained coupling from
the from-scratch arm) change the logits of the official base checkpoint?

Compares three models on the same validation batch:
  A: official base, official mask semantics (MASK_PADDING=False), softmax
  B: official base weights, fixed mask semantics (MASK_PADDING=True), softmax
  C: official base weights + VIA coupling loaded from the from-scratch arm,
     MASK_PADDING=True
"""

import argparse
import logging
import os
import sys
from functools import partial

import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))

from config import load_training_config, prepare_tokenizer  # noqa: E402
from data import MergedDataset  # noqa: E402
from features import enabled_features_from_config, peaks_collate_fn  # noqa: E402
from model import BoltzmannMAB, NMR2SMILESModel  # noqa: E402

LOGGER = logging.getLogger("diag")
logging.basicConfig(level=logging.ERROR)
COUPLING_PREFIXES = ("J", "U", "hyper_net", "U_net", "pair_")


def load_weights(model, path, only=None):
    sd = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    msd = model.state_dict()
    filtered = {}
    for k, v in sd.items():
        if k in msd and msd[k].shape == v.shape:
            if only is not None and not only(k):
                continue
            filtered[k] = v
    model.load_state_dict(filtered, strict=False)
    return len(filtered)


def coupling_filter(key):
    parts = key.split(".")
    return any(p in COUPLING_PREFIXES or p.startswith(COUPLING_PREFIXES) for p in parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_config", default="configs/exp_official_legacy.yaml")
    ap.add_argument("--off_config", required=True)
    ap.add_argument("--base_ckpt", required=True)
    ap.add_argument("--coupling_ckpt", required=True)
    ap.add_argument("--batch_size", type=int, default=64)
    args = ap.parse_args()

    tok_cfg = load_training_config(args.off_config, logger=LOGGER)
    tok = prepare_tokenizer(tok_cfg, LOGGER)

    cfg_a = load_training_config(args.base_config, logger=LOGGER)
    cfg_a.MASK_PADDING = False
    cfg_b = load_training_config(args.base_config, logger=LOGGER)
    cfg_b.MASK_PADDING = True
    cfg_c = load_training_config(args.off_config, logger=LOGGER)
    cfg_c.MASK_PADDING = True

    m_a = NMR2SMILESModel(cfg_a, tok); m_a.eval(); load_weights(m_a, args.base_ckpt)
    m_b = NMR2SMILESModel(cfg_b, tok); m_b.eval(); load_weights(m_b, args.base_ckpt)
    m_c = NMR2SMILESModel(cfg_c, tok); m_c.eval()
    load_weights(m_c, args.base_ckpt, only=lambda k: not coupling_filter(k))
    n_cp = load_weights(m_c, args.coupling_ckpt, only=coupling_filter)
    print(f"loaded {n_cp} coupling tensors from {args.coupling_ckpt}")

    ds = MergedDataset(cfg_c.VAL_FILE)
    feats = enabled_features_from_config(cfg_c)
    atom_mapping = {a: i for i, a in enumerate(cfg_c.ALL_ATOMS)} if cfg_c.USE_FORMULA_GUIDANCE else None
    collate = partial(peaks_collate_fn, tokenizer=tok, config=cfg_c, atom_mapping=atom_mapping, enabled_features=feats)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate, num_workers=0)
    batch = next(iter(loader))
    labels = batch["smiles"].long().clone()
    labels[labels == m_a.config.PAD_TOKEN_ID] = -100

    def logits(m):
        with torch.no_grad():
            out = m(
                c_peaks=batch.get("c_nmr_peaks"),
                h_peaks=None,
                formula_vector=batch.get("formula_vector"),
                smiles_ids=labels,
                c_nmr_mask=batch.get("c_nmr_mask"),
                h_nmr_mask=batch.get("h_nmr_mask"),
                h_features=batch.get("h_nmr_features"),
            )
            return out.logits.float()

    la, lb, lc = logits(m_a), logits(m_b), logits(m_c)
    mask = labels != -100

    def cmp(x, y, name):
        d = (x - y).abs()
        dm = d[mask].mean().item()
        agree = ((x.argmax(-1) == y.argmax(-1)) & mask).sum().item() / max(1, mask.sum().item())
        print(f"{name}: mean|dlogit|={dm:.4f} max={d[mask].max().item():.4f} argmax_agree={agree:.4f}")

    print("\n=== STEP-0 LOGIT DIFFERENCE (batch=%d) ===" % args.batch_size)
    cmp(la, lb, "A(base,official mask) vs B(base,fixed mask)")
    cmp(lb, lc, "B(base,fixed mask,softmax) vs C(base+cont coupling,VIA)")
    cmp(la, lc, "A(official base) vs C(off init)")


if __name__ == "__main__":
    main()
