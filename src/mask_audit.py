"""Audit how the peak-set encoder consumes the peak mask.

The encoders (SetTransformerPeakEncoder / SetTransformer1HNMRPeakEncoder) build
`pad_mask` where True == padding and hand it to ISAB/PMA. This script measures,
without modifying the model, whether attention actually lands on the real peaks
or on the padding slots, and whether the encoder output reacts to a real change
of the spectrum.

Reported numbers per encoder:
  valid_att_mass  : attention mass (sum over keys) placed on non-padding keys
                    in the first ISAB's MAB(I, X). ~1 => real peaks attended,
                    ~0 => only padding slots attended.
  perm_rel_diff_* : rel. change of per-peak / global features when the valid
                    peaks are permuted (should be ~0 for a set encoder).
  alter_rel_diff_*: rel. change when the valid peak features are modified
                    (must be clearly > 0 for a working encoder).

Usage:
    python src/mask_audit.py --config_path configs/xxx.yaml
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
    out = x.clone()
    for i in range(x.size(0)):
        idx = torch.where(mask[i] > 0)[0]
        n = idx.numel()
        if n <= 1:
            continue
        out[i, idx] = x[i, idx[torch.randperm(n, generator=generator)]]
    return out


def alter_valid(x, mask):
    """Deterministically distort the valid peak features (a different spectrum)."""
    out = x.clone()
    rows = mask.bool()
    out[rows] = out[rows] * 0.5 + 0.3
    return out


def rel(a, b):
    return (a - b).norm().item() / a.norm().clamp(min=1e-9).item()


def audit_encoder(name, encoder, feats, mask, gen, legacy=False):
    mab = encoder.isab_layers[0].mab1
    captured = {}

    def hook(_mod, args, kwargs):
        captured["Q"] = args[0].detach()
        captured["K"] = args[1].detach()
        captured["mask"] = kwargs.get("mask", args[2] if len(args) > 2 else None)

    handle = mab.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        X_a, g_a, _ = encoder(feats, mask=mask)
    finally:
        handle.remove()

    used_mask = captured["mask"]
    print(f"[{name}] encoder_called_mask={'None' if used_mask is None else 'tensor'} "
          f"batch_pad_slots={int(mask.numel() - mask.sum().item())} "
          f"keys={mask.size(1)} samples={mask.size(0)}", flush=True)

    with torch.no_grad():
        Q = mab.ln1(captured["Q"])
        K = mab.ln1(captured["K"])
        head_dim = mab.dim_V // mab.num_heads
        q = mab.fc_q(Q).view(Q.size(0), Q.size(1), mab.num_heads, head_dim).permute(0, 2, 1, 3)
        k = mab.fc_k(K).view(K.size(0), K.size(1), mab.num_heads, head_dim).permute(0, 2, 3, 1)
        att = torch.matmul(q, k) / (head_dim ** 0.5)
        m = used_mask
        pad = (m == 0).bool() if legacy else m.bool()
        att = att.masked_fill(pad[:, None, None, :], -1e9)
        att = torch.softmax(att, dim=-1)
        mass_pad = (att * (m != 0).to(att.dtype)[:, None, None, :]).sum(-1).mean().item()
        mass_valid = (att * (m == 0).to(att.dtype)[:, None, None, :]).sum(-1).mean().item()
        per_sample = (att * (m != 0).to(att.dtype)[:, None, None, :]).sum(-1).mean(dim=(1, 2))

    X_p, g_p, _ = encoder(permute_valid(feats, mask, gen), mask=mask)
    X_m, g_m, _ = encoder(alter_valid(feats, mask), mask=mask)

    rows = mask.bool()
    print(f"[{name}] att_mass_real_peaks={mass_valid:.6f} att_mass_padding={mass_pad:.6f} "
          f"perm_rel_diff_x={rel(X_a[rows], X_p[rows]):.3e} perm_rel_diff_g={rel(g_a, g_p):.3e} "
          f"alter_rel_diff_x={rel(X_a[rows], X_m[rows]):.3e} alter_rel_diff_g={rel(g_a, g_m):.3e} "
          f"pad_mass_per_sample={[round(v, 3) for v in per_sample.tolist()]}",
          flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--legacy", action="store_true",
                        help="replicate the official HEAD masking rule (masked_fill(mask == 0))")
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
    gen = torch.Generator(device="cpu").manual_seed(args.seed)

    print("MASK_AUDIT", flush=True)
    with torch.no_grad():
        if model.h_encoder is not None:
            h_feats = batch["h_nmr_features"].to(device)
            h_mask = batch["h_nmr_mask"].to(device)
            audit_encoder("1H", model.h_encoder, h_feats, h_mask, gen, args.legacy)
        if model.c_encoder is not None:
            c_peaks = batch["c_nmr_peaks"].to(device)
            c_mask = batch["c_nmr_mask"].to(device)
            audit_encoder("13C", model.c_encoder, c_peaks, c_mask, gen, args.legacy)
    print("AUDIT_DONE")


if __name__ == "__main__":
    main()
