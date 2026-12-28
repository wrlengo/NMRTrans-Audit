#!/usr/bin/env python3
"""Measure attention score magnitude ||S|| and cross-sample attention variation
at the first ISAB layer of the C and H encoders.

Reports per block:
  ||S||        mean L2 norm of the masked attention scores (per query)
  ||delta||    mean L2 norm of the coupling field (0 for softmax blocks)
  attn_CV      mean over keys of std_batch(p) / mean_batch(p): how much the
               attention distribution varies across samples (0 = sample-independent)
  H(p)         mean attention entropy in nats
"""

import argparse
import logging
import math
import os
import sys
from functools import partial

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))

from config import load_training_config, prepare_tokenizer  # noqa: E402
from data import MergedDataset  # noqa: E402
from features import enabled_features_from_config, peaks_collate_fn  # noqa: E402
from model import BoltzmannMAB, MAB, NMR2SMILESModel  # noqa: E402

LOGGER = logging.getLogger("diag")
logging.basicConfig(level=logging.ERROR)
STATS = []


def _record(name, att, valid, delta=None):
    with torch.no_grad():
        a = att.float()
        if valid is not None:
            a = a * valid[:, None, None, :].float()
            a = a / (a.sum(dim=-1, keepdim=True) + 1e-9)
        p = a.mean(dim=(1, 2))  # (B, Lk)
        if valid is not None:
            p = p * valid.float()
        mean_p = p.mean(dim=0)
        std_p = p.std(dim=0, unbiased=False)
        denom = mean_p.mean().item() + 1e-9
        cv = (std_p.mean().item()) / denom
        ent = -(a.clamp_min(1e-12) * a.clamp_min(1e-12).log()).sum(-1).mean().item()
        STATS.append(
            {
                "name": name,
                "cv": cv,
                "entropy": ent,
                "n_valid": valid.float().sum(-1).mean().item() if valid is not None else float(att.size(-1)),
            }
        )


def make_mab_forward(orig):
    def fwd(self, Q, K, mask=None):
        Qn = self.ln1(Q)
        Kn = self.ln1(K)
        q = self.fc_q(Qn).view(Q.size(0), Q.size(1), self.num_heads, self.dim_V // self.num_heads).permute(0, 2, 1, 3)
        k = self.fc_k(Kn).view(K.size(0), K.size(1), self.num_heads, self.dim_V // self.num_heads).permute(0, 2, 3, 1)
        v = self.fc_v(Kn).view(K.size(0), K.size(1), self.num_heads, self.dim_V // self.num_heads).permute(0, 2, 1, 3)
        att = torch.matmul(q, k) / math.sqrt(self.dim_V // self.num_heads)
        valid = None
        if mask is not None:
            valid = (~mask.bool()) if self.mask_padding else (mask != 0)
            att = att.masked_fill(~valid[:, None, None, :], -1e9)
        attn = torch.softmax(att, dim=-1)
        _record(getattr(self, "_diag_name", "?"), attn, valid)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v).permute(0, 2, 1, 3).contiguous()
        out = out.view(out.size(0), out.size(1), self.dim_V)
        return self.ln2(Qn + self.dropout(self.fc_o(out)))

    return fwd


def boltz_forward(self, Q, K, mask=None):
    Qn = self.ln1(Q)
    Kn = self.ln1(K)
    q = self.fc_q(Qn).view(Q.size(0), Q.size(1), self.num_heads, self.dim_V // self.num_heads).permute(0, 2, 1, 3)
    k = self.fc_k(Kn).view(K.size(0), K.size(1), self.num_heads, self.dim_V // self.num_heads).permute(0, 2, 3, 1)
    v = self.fc_v(Kn).view(K.size(0), K.size(1), self.num_heads, self.dim_V // self.num_heads).permute(0, 2, 1, 3)
    att = torch.matmul(q, k) / math.sqrt(self.dim_V // self.num_heads)
    valid = None
    if mask is not None:
        valid = (~mask.bool()) if self.mask_padding else (mask != 0)
        att = att.masked_fill(~valid[:, None, None, :], -1e9)
    J = self._generate_J(K, valid, K.size(1)).unsqueeze(1)
    m = torch.softmax(att / self.temperature, dim=-1)
    for _ in range(self.steps):
        delta = torch.matmul(m, J).clamp(-2.0, 2.0)
        m = 0.7 * m + 0.3 * torch.softmax((att + delta * 0.3) / self.temperature, dim=-1)
    delta = torch.matmul(m, J).clamp(-2.0, 2.0)
    attn = torch.softmax((att + delta) / self.temperature, dim=-1)
    _record(getattr(self, "_diag_name", "?"), attn, valid)
    if valid is not None:
        attn = attn * valid[:, None, None, :].to(attn.dtype)
        attn = attn / (attn.sum(dim=-1, keepdim=True) + 1e-9)
    out = torch.matmul(self.dropout(attn), v).permute(0, 2, 1, 3).contiguous()
    out = out.view(out.size(0), out.size(1), self.dim_V)
    return self.ln2(Qn + self.dropout(self.fc_o(out)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mask_padding", type=int, default=-1, help="override MASK_PADDING (0/1), -1 = keep")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--n_batches", type=int, default=2)
    args = ap.parse_args()

    MAB.forward = make_mab_forward(MAB.forward)
    BoltzmannMAB.forward = boltz_forward

    cfg = load_training_config(args.config, logger=LOGGER)
    if args.mask_padding in (0, 1):
        cfg.MASK_PADDING = bool(args.mask_padding)
    tok = prepare_tokenizer(cfg, LOGGER)
    model = NMR2SMILESModel(cfg, tok)
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)["state_dict"]
    msd = model.state_dict()
    model.load_state_dict({k: v for k, v in sd.items() if k in msd and msd[k].shape == v.shape}, strict=False)
    model.eval()
    for name, mod in model.named_modules():
        if isinstance(mod, MAB):
            mod._diag_name = name

    ds = MergedDataset(cfg.VAL_FILE)
    feats = enabled_features_from_config(cfg)
    am = {a: i for i, a in enumerate(cfg.ALL_ATOMS)} if cfg.USE_FORMULA_GUIDANCE else None
    collate = partial(peaks_collate_fn, tokenizer=tok, config=cfg, atom_mapping=am, enabled_features=feats)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate, num_workers=0)
    with torch.no_grad():
        for i, b in enumerate(loader):
            if i >= args.n_batches:
                break
            labels = b["smiles"].long().clone()
            labels[labels == model.config.PAD_TOKEN_ID] = -100
            model(
                c_peaks=b.get("c_nmr_peaks"),
                h_peaks=None,
                formula_vector=b.get("formula_vector"),
                smiles_ids=labels,
                c_nmr_mask=b.get("c_nmr_mask"),
                h_nmr_mask=b.get("h_nmr_mask"),
                h_features=b.get("h_nmr_features"),
            )
    groups = {}
    for s in STATS:
        groups.setdefault(s["name"], []).append(s)
    print(f"cfg={args.config} ckpt={os.path.basename(args.ckpt)} MASK_PADDING={cfg.MASK_PADDING}")
    print(f"{'block':<36} {'attn_CV':>8} {'entropy':>8} {'n_valid':>7}")
    for name, items in groups.items():
        if ".isab_layers.0.mab1" not in name:
            continue
        cv = sum(x["cv"] for x in items) / len(items)
        en = sum(x["entropy"] for x in items) / len(items)
        nv = sum(x["n_valid"] for x in items) / len(items)
        print(f"{name:<36} {cv:>8.4f} {en:>8.4f} {nv:>7.1f}")


if __name__ == "__main__":
    main()
