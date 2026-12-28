#!/usr/bin/env python3
"""Stage-2 step-0 equivalence check.

Compares two models on the same validation batch:
  A: stage-1 base-cont best checkpoint, softmax, corrected mask
  B: the same backbone weights loaded into the stage-2 VIA config
     (BOLTZMANN_ZERO_INIT: true, coupling zero-initialised), corrected mask

With a zero-initialised coupling the logits of B must equal the logits of A
(up to floating-point noise); otherwise the stage-2 arms must not be launched.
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
from model import NMR2SMILESModel  # noqa: E402

LOGGER = logging.getLogger("s2eq")
logging.basicConfig(level=logging.ERROR)
COUPLING_PREFIXES = ("J", "U", "hyper_net", "U_net", "pair_", "shift_mlp")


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
    ap.add_argument("--stage1_config", required=True)
    ap.add_argument("--s2_config", required=True)
    ap.add_argument("--stage1_ckpt", required=True)
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()

    cfg1 = load_training_config(args.stage1_config, logger=LOGGER)
    cfg2 = load_training_config(args.s2_config, logger=LOGGER)
    tok = prepare_tokenizer(cfg1, LOGGER)

    m1 = NMR2SMILESModel(cfg1, tok)
    m1.eval()
    n1 = load_weights(m1, args.stage1_ckpt)

    m2 = NMR2SMILESModel(cfg2, tok)
    m2.eval()
    n2 = load_weights(m2, args.stage1_ckpt, only=lambda k: not coupling_filter(k))
    cp = {k: v for k, v in m2.state_dict().items() if coupling_filter(k)}
    cmax = max((float(v.abs().max()) for v in cp.values()), default=0.0)
    print(f"stage1 loaded {n1} tensors; s2 backbone loaded {n2}; "
          f"s2 coupling tensors {len(cp)}; max|coupling weight| init = {cmax:.6g} "
          f"(hyper/lowrank_feature/pairmlp zero only their last layer, so the generated J is zero)")

    ds = MergedDataset(cfg2.VAL_FILE)
    feats = enabled_features_from_config(cfg2)
    atom_mapping = {a: i for i, a in enumerate(cfg2.ALL_ATOMS)} if cfg2.USE_FORMULA_GUIDANCE else None
    collate = partial(peaks_collate_fn, tokenizer=tok, config=cfg2,
                      atom_mapping=atom_mapping, enabled_features=feats)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        collate_fn=collate, num_workers=0)
    batch = next(iter(loader))
    labels = batch["smiles"].long().clone()
    labels[labels == cfg1.PAD_TOKEN_ID] = -100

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

    l1, l2 = logits(m1), logits(m2)
    mask = labels != -100
    d = (l1 - l2).abs()
    dm = d[mask].mean().item()
    dmax = d[mask].max().item()
    agree = ((l1.argmax(-1) == l2.argmax(-1)) & mask).sum().item() / max(1, mask.sum().item())
    print(f"S2_EQUIV mean|dlogit|={dm:.6f} max={dmax:.6f} argmax_agree={agree:.6f}")
    ok = dm < 1e-4 and dmax < 1e-2 and agree > 0.9999
    print("S2_EQUIV_PASS" if ok else "S2_EQUIV_FAIL")


if __name__ == "__main__":
    main()
