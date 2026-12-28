"""Numerical permutation-invariance test for the encoder variants.

NMRTrans claims f(Pi X) = f(X) for any peak permutation Pi. This script feeds a
batch twice -- once as-is, once with the valid 1H/13C peaks randomly permuted --
and reports how much the decoder logits change.

Position-indexed coupling (original/lowrank) is expected to break invariance;
feature-driven coupling (hyper/lowrank_feature/pairmlp) should stay invariant.

Usage:
    python src/permutation_test.py --config_path configs/xxx.yaml [--seed 0]
"""

import argparse
import logging
import os
import sys
from functools import partial

os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import load_training_config, prepare_tokenizer
from data import MergedDataset
from features import enabled_features_from_config, peaks_collate_fn
from model import NMR2SMILESModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def permute_valid(x, mask, generator):
    """Randomly permute rows where mask==1, keeping padded rows fixed."""
    out = x.clone()
    for i in range(x.size(0)):
        idx = torch.where(mask[i] > 0)[0]
        n = idx.numel()
        if n <= 1:
            continue
        perm = idx[torch.randperm(n, generator=generator)]
        out[i, idx] = x[i, perm]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--amplify", type=float, default=20.0,
                        help="Scale fixed J/U to expose the structural violation.")
    args = parser.parse_args()

    config = load_training_config(args.config_path, logger=logger)
    tokenizer = prepare_tokenizer(config, logger)
    atom_mapping = {a: i for i, a in enumerate(config.ALL_ATOMS)} if config.USE_FORMULA_GUIDANCE else None
    enabled = enabled_features_from_config(config)

    dataset = MergedDataset(config.VAL_FILE)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=partial(peaks_collate_fn, tokenizer=tokenizer, config=config,
                           atom_mapping=atom_mapping, enabled_features=enabled),
        num_workers=0,
    )
    batch = next(iter(loader))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NMR2SMILESModel(config, tokenizer).to(device).eval()

    # Amplify fixed (position-indexed) coupling so the violation is visible even
    # at initialization. `_generate_J` clamps J to [-1, 1], so a large factor
    # saturates the coupling strength.
    variant = getattr(config, "BOLTZMANN_VARIANT", "none")
    if not getattr(config, "USE_BOLTZMANN", False):
        variant = "base"
    elif variant in ("original", "lowrank"):
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name.endswith(".J") or name.endswith(".U"):
                    p.mul_(args.amplify)
        logger.info(f"Amplified position-indexed coupling x{args.amplify}")

    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    labels = batch["smiles"].long().clone()
    labels[labels == config.PAD_TOKEN_ID] = -100

    def forward(b):
        return model(
            c_peaks=b.get("c_nmr_peaks") if model.c_encoder is not None else None,
            h_features=b.get("h_nmr_features") if model.h_encoder is not None else None,
            formula_vector=b.get("formula_vector") if model.formula_encoder is not None else None,
            smiles_ids=labels,
            c_nmr_mask=b.get("c_nmr_mask") if model.c_encoder is not None else None,
            h_nmr_mask=b.get("h_nmr_mask") if model.h_encoder is not None else None,
        ).logits

    with torch.no_grad():
        logits_a = forward(batch)

        gen = torch.Generator().manual_seed(args.seed)
        perm = dict(batch)
        if "h_nmr_features" in perm:
            perm["h_nmr_features"] = permute_valid(perm["h_nmr_features"], perm["h_nmr_mask"], gen)
        if "c_nmr_peaks" in perm:
            perm["c_nmr_peaks"] = permute_valid(perm["c_nmr_peaks"], perm["c_nmr_mask"], gen)
        logits_b = forward(perm)

        # Encoder-level check: the pooled 1H global representation must be
        # identical under permutation for a set-invariant encoder.
        enc_rel = float("nan")
        if model.h_encoder is not None:
            _, g_a, _ = model.h_encoder(batch["h_nmr_features"], mask=batch["h_nmr_mask"])
            _, g_b, _ = model.h_encoder(perm["h_nmr_features"], mask=perm["h_nmr_mask"])
            enc_rel = ((g_a - g_b).norm() / g_a.norm().clamp(min=1e-9)).item()

    max_diff = (logits_a - logits_b).abs().max().item()
    mean_diff = (logits_a - logits_b).abs().mean().item()
    agree = (logits_a.argmax(-1) == logits_b.argmax(-1)).float().mean().item()

    print("PERMUTATION_RESULT")
    print(f"variant={variant}")
    print(f"max_abs_logit_diff={max_diff:.6e}")
    print(f"mean_abs_logit_diff={mean_diff:.6e}")
    print(f"argmax_token_agreement={agree:.6f}")
    print(f"h_encoder_global_rel_diff={enc_rel:.6e}")


if __name__ == "__main__":
    main()
