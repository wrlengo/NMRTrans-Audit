#!/usr/bin/env python3
"""Diagnostics for the Boltzmann/VIA coupling: how strong is the effective field?

Reports per BoltzmannMAB block:
  - mean ||delta|| / ||S|| (coupling field vs attention scores)
  - max |delta|, max |J|, stable rank of J
  - mean TV distance between initial softmax attention and final attention
Also reports optimizer-based update/param ratio (coupling vs backbone) and
gradient norms from one training loss backward.
"""

import argparse
import logging
import glob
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
from model import BoltzmannMAB, NMR2SMILESModel  # noqa: E402

LOGGER = logging.getLogger("diag")
logging.basicConfig(level=logging.ERROR)
STATS = []
RECORD = True


def _stable_rank(J):
    s = torch.linalg.svdvals(J)
    denom = (s * s).sum()
    if denom <= 0:
        return 0.0
    return float((s.sum() ** 2) / denom)


def instrumented_forward(self, Q, K, mask=None):
    """Copy of BoltzmannMAB.forward with statistics collection."""
    Qn = self.ln1(Q)
    Kn = self.ln1(K)
    q = self.fc_q(Qn).view(Q.size(0), Q.size(1), self.num_heads, self.dim_V // self.num_heads)
    k = self.fc_k(Kn).view(K.size(0), K.size(1), self.num_heads, self.dim_V // self.num_heads)
    v = self.fc_v(Kn).view(K.size(0), K.size(1), self.num_heads, self.dim_V // self.num_heads)
    q = q.permute(0, 2, 1, 3)
    k = k.permute(0, 2, 3, 1)
    v = v.permute(0, 2, 1, 3)

    att = torch.matmul(q, k) / math.sqrt(self.dim_V // self.num_heads)

    valid = None
    if mask is not None:
        valid = (~mask.bool()) if self.mask_padding else (mask != 0)
        att = att.masked_fill(~valid[:, None, None, :], -1e9)

    n_keys = K.size(1)
    J = self._generate_J(K, valid, n_keys)
    J4 = J.unsqueeze(1)

    m = torch.softmax(att / self.temperature, dim=-1)
    m0 = m
    for _ in range(self.steps):
        delta = torch.matmul(m, J4).clamp(-2.0, 2.0)
        fields = att + delta * 0.3
        m_new = torch.softmax(fields / self.temperature, dim=-1)
        m = 0.7 * m + 0.3 * m_new
    delta = torch.matmul(m, J4).clamp(-2.0, 2.0)
    attn = torch.softmax((att + delta) / self.temperature, dim=-1)

    if RECORD:
        with torch.no_grad():
            s_clean = att.masked_fill(~valid[:, None, None, :], 0.0) if valid is not None else att
            s_norm = s_clean.norm(dim=-1).mean().item()
            d_norm = delta.norm(dim=-1).mean().item()
            tv = (0.5 * (attn - m0).abs().sum(dim=-1)).mean().item()
            STATS.append(
                {
                    "name": getattr(self, "_diag_name", "?"),
                    "ratio": d_norm / (s_norm + 1e-9),
                    "s_norm": s_norm,
                    "d_norm": d_norm,
                    "max_delta": delta.abs().max().item(),
                    "max_J": J.abs().max().item(),
                    "stable_rank": _stable_rank(J[0]),
                    "tv": tv,
                }
            )

    if valid is not None:
        attn = attn * valid[:, None, None, :].to(attn.dtype)
        attn = attn / (attn.sum(dim=-1, keepdim=True) + 1e-9)

    attn = self.dropout(attn)
    out = torch.matmul(attn, v)
    out = out.permute(0, 2, 1, 3).contiguous()
    out = out.view(out.size(0), out.size(1), self.dim_V)
    out = self.fc_o(out)
    out = self.ln2(Qn + self.dropout(out))
    return out


BoltzmannMAB.forward = instrumented_forward


def coupling_param_names(model):
    names = set()
    for mod_name, mod in model.named_modules():
        if isinstance(mod, BoltzmannMAB):
            for pname, _ in mod.named_parameters():
                if pname.startswith(("J", "U", "hyper_net", "U_net", "pair_")):
                    names.add(f"{mod_name}.{pname}" if mod_name else pname)
    return names


def build_model(cfg, tokenizer, ckpt_path, mask_padding=None):
    if mask_padding is not None:
        cfg.MASK_PADDING = mask_padding
    model = NMR2SMILESModel(cfg, tokenizer)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"]
    msd = model.state_dict()
    filtered = {k: v for k, v in sd.items() if k in msd and msd[k].shape == v.shape}
    model.load_state_dict(filtered, strict=False)
    model.eval()
    for name, mod in model.named_modules():
        if isinstance(mod, BoltzmannMAB):
            mod._diag_name = name
    return model, sd


def make_loader(cfg, tokenizer, batch_size, n_batches):
    ds = MergedDataset(cfg.VAL_FILE)
    feats = enabled_features_from_config(cfg)
    atom_mapping = {a: i for i, a in enumerate(cfg.ALL_ATOMS)} if cfg.USE_FORMULA_GUIDANCE else None
    collate = partial(
        peaks_collate_fn,
        tokenizer=tokenizer,
        config=cfg,
        atom_mapping=atom_mapping,
        enabled_features=feats,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate, num_workers=0)
    batches = []
    for i, b in enumerate(loader):
        if i >= n_batches:
            break
        batches.append(b)
    return batches


def forward_loss(model, batch):
    labels = batch["smiles"].long().clone()
    labels[labels == model.config.PAD_TOKEN_ID] = -100
    out = model(
        c_peaks=batch.get("c_nmr_peaks"),
        h_peaks=None,
        formula_vector=batch.get("formula_vector"),
        smiles_ids=labels,
        c_nmr_mask=batch.get("c_nmr_mask"),
        h_nmr_mask=batch.get("h_nmr_mask"),
        h_features=batch.get("h_nmr_features"),
    )
    return out


def summarize_stats():
    groups = {}
    for s in STATS:
        groups.setdefault(s["name"], []).append(s)
    rows = []
    for name, items in groups.items():
        n = len(items)
        rows.append(
            {
                "name": name,
                "ratio": sum(x["ratio"] for x in items) / n,
                "max_delta": sum(x["max_delta"] for x in items) / n,
                "max_J": sum(x["max_J"] for x in items) / n,
                "stable_rank": sum(x["stable_rank"] for x in items) / n,
                "tv": sum(x["tv"] for x in items) / n,
                "d_norm": sum(x["d_norm"] for x in items) / n,
                "s_norm": sum(x["s_norm"] for x in items) / n,
            }
        )
    return rows


def optimizer_update_ratios(model, ckpt_path, coupling_names):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    opt = ck.get("optimizer_states")
    if not opt:
        return None
    st = opt[0]
    pg = st["param_groups"][0]
    lr = pg["lr"]
    b1, b2 = pg["betas"]
    eps = pg["eps"]
    params = list(model.named_parameters())
    # Reconstruct the optimizer's parameter ordering (state indices are positional).
    freeze_backbone = bool(getattr(model.config, "FREEZE_BACKBONE", False))
    lr_mult = float(getattr(model.config, "BOLTZMANN_LR_MULT", 1.0) or 1.0)
    coupling_segs = ("J", "U", "hyper_net", "U_net", "pair_proj", "pair_mlp")
    is_cpl = lambda n: any(seg in n.split(".") for seg in coupling_segs)  # noqa: E731
    if freeze_backbone:
        ordered = [(n, p) for n, p in params if is_cpl(n)]
    elif lr_mult != 1.0:
        ordered = [(n, p) for n, p in params if not is_cpl(n)] + [(n, p) for n, p in params if is_cpl(n)]
    else:
        ordered = params
    acc = {"coupling": [], "backbone": [], "none": []}
    state = st["state"]
    for pidx, (name, p) in enumerate(ordered):
        s = state.get(pidx)
        if s is None:
            acc["none"].append(name)
            continue
        if tuple(s["exp_avg"].shape) != tuple(p.shape):
            print("WARN shape mismatch for state idx %d -> %s" % (pidx, name))
            continue
        step = float(s["step"])
        m = s["exp_avg"].float()
        v = s["exp_avg_sq"].float()
        m_hat = m / (1 - b1 ** step)
        v_hat = v / (1 - b2 ** step)
        lr_p = lr * (lr_mult if (lr_mult != 1.0 and not freeze_backbone and is_cpl(name)) else 1.0)
        upd = lr_p * m_hat / (v_hat.sqrt() + eps)
        ratio = (upd.abs().mean() / (p.float().abs().mean() + 1e-12)).item()
        group = "coupling" if name in coupling_names else "backbone"
        acc[group].append((name, ratio, float(m.abs().mean()), float(v.sqrt().mean())))
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--n_batches", type=int, default=4)
    ap.add_argument("--grad", action="store_true")
    args = ap.parse_args()

    cfg = load_training_config(args.config, logger=LOGGER)
    tok = prepare_tokenizer(cfg, LOGGER)
    model, _ = build_model(cfg, tok, args.ckpt)
    batches = make_loader(cfg, tok, args.batch_size, args.n_batches)

    with torch.no_grad():
        for b in batches:
            forward_loss(model, b)

    rows = summarize_stats()
    print("\n=== ATTENTION / COUPLING FIELD (mean over %d batches, bs=%d) ===" % (len(batches), args.batch_size))
    print(f"{'block':<46} {'||S||':>8} {'||d||':>8} {'d/S':>8} {'max|d|':>8} {'max|J|':>8} {'srank':>6} {'TV':>7}")
    for r in rows:
        print(f"{r['name']:<46} {r['s_norm']:>8.4f} {r['d_norm']:>8.4f} {r['ratio']:>8.3f} {r['max_delta']:>8.4f} {r['max_J']:>8.4f} {r['stable_rank']:>6.2f} {r['tv']:>7.4f}")
    if rows:
        print(
            "MEAN over blocks: ratio=%.4f  max_delta=%.4f  max_J=%.4f  srank=%.2f  TV=%.4f"
            % (
                sum(r["ratio"] for r in rows) / len(rows),
                sum(r["max_delta"] for r in rows) / len(rows),
                sum(r["max_J"] for r in rows) / len(rows),
                sum(r["stable_rank"] for r in rows) / len(rows),
                sum(r["tv"] for r in rows) / len(rows),
            )
        )

    cnames = coupling_param_names(model)
    print("\n=== OPTIMIZER STATE (approx Adam |update|/|param|) ===")
    acc = optimizer_update_ratios(model, args.ckpt, cnames)
    if acc is None:
        print("no optimizer state in ckpt")
    else:
        for g in ("coupling", "backbone"):
            if acc[g]:
                rs = [x[1] for x in acc[g]]
                ms = [x[2] for x in acc[g]]
                vs = [x[3] for x in acc[g]]
                print(
                    f"{g:<9} n_params={len(rs):>4}  mean|upd|/|param|={sum(rs)/len(rs):.3e}  max={max(rs):.3e}  "
                    f"mean|m|={sum(ms)/len(ms):.3e}  mean sqrt(v)={sum(vs)/len(vs):.3e}"
                )
        if acc["none"]:
            print(f"no optimizer state: {len(acc['none'])} params (e.g. {acc['none'][0]})")

    if args.grad:
        print("\n=== GRADIENT NORMS (one batch, loss backward) ===")
        STATS.clear()
        model.train()
        b = batches[0]
        model.zero_grad(set_to_none=True)
        out = forward_loss(model, b)
        out.loss.backward()
        gs = []
        for n, p in model.named_parameters():
            if p.grad is None:
                continue
            gn = p.grad.norm().item()
            pn = p.detach().norm().item()
            gs.append((n, gn, pn, n in cnames))
        for grp, flag in (("coupling", True), ("backbone", False)):
            sel = [x for x in gs if x[3] == flag]
            if sel:
                tot_g = sum(x[1] for x in sel)
                tot_p = sum(x[2] for x in sel)
                print(f"{grp:<9} n={len(sel):>4}  total grad norm={tot_g:.4f}  total param norm={tot_p:.4f}  grad/param={tot_g/(tot_p+1e-12):.3e}")
        print("top-10 coupling grad norms:")
        for n, gn, pn, _ in sorted([x for x in gs if x[3]], key=lambda t: -t[1])[:10]:
            print(f"  {n:<60} grad={gn:.4e} param={pn:.4e}")


if __name__ == "__main__":
    main()
