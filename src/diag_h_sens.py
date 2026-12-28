#!/usr/bin/env python3
"""Is the encoder attention driven by content, or fixed by the position-indexed J?

Metrics (validation batches), reported for every ISAB layer of both encoders
(h_encoder.isab_layers.0..5.mab1 and c_encoder.isab_layers.0..5.mab1):
  TV_within_group : mean pairwise total variation between per-sample attention
                    distributions of samples that have the SAME number of valid
                    peaks (removes the padding-length confound)
  swap_rel_change : relative change of the encoder output when each sample's
                    spectrum is replaced by another sample with the same number
                    of peaks
"""

import argparse
import logging
import math
import os
import re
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
from model import BoltzmannMAB, MAB, NMR2SMILESModel  # noqa: E402

LOGGER = logging.getLogger("diag")
logging.basicConfig(level=logging.ERROR)
CAPT = {}
LAYER_RE = re.compile(r"^(h|c)_encoder\.isab_layers\.(\d+)\.mab1$")


def _store(name, attn, valid):
    if not LAYER_RE.match(name):
        return
    with torch.no_grad():
        a = attn.float()
        if valid is not None:
            a = a * valid[:, None, None, :].float()
            a = a / (a.sum(dim=-1, keepdim=True) + 1e-9)
        p = a.mean(dim=(1, 2))  # (B, Lk)
        n = valid.float().sum(-1).long() if valid is not None else None
        CAPT[name] = (p, n)


def mab_forward(self, Q, K, mask=None):
    Qn, Kn = self.ln1(Q), self.ln1(K)
    H, D = self.num_heads, self.dim_V // self.num_heads
    q = self.fc_q(Qn).view(Q.size(0), Q.size(1), H, D).permute(0, 2, 1, 3)
    k = self.fc_k(Kn).view(K.size(0), K.size(1), H, D).permute(0, 2, 3, 1)
    v = self.fc_v(Kn).view(K.size(0), K.size(1), H, D).permute(0, 2, 1, 3)
    att = torch.matmul(q, k) / math.sqrt(D)
    valid = None
    if mask is not None:
        valid = (~mask.bool()) if self.mask_padding else (mask != 0)
        att = att.masked_fill(~valid[:, None, None, :], -1e9)
    attn = torch.softmax(att, dim=-1)
    _store(getattr(self, "_diag_name", "?"), attn, valid)
    out = torch.matmul(self.dropout(attn), v).permute(0, 2, 1, 3).contiguous().view(Q.size(0), Q.size(1), self.dim_V)
    return self.ln2(Qn + self.dropout(self.fc_o(out)))


def boltz_forward(self, Q, K, mask=None):
    Qn, Kn = self.ln1(Q), self.ln1(K)
    H, D = self.num_heads, self.dim_V // self.num_heads
    q = self.fc_q(Qn).view(Q.size(0), Q.size(1), H, D).permute(0, 2, 1, 3)
    k = self.fc_k(Kn).view(K.size(0), K.size(1), H, D).permute(0, 2, 3, 1)
    v = self.fc_v(Kn).view(K.size(0), K.size(1), H, D).permute(0, 2, 1, 3)
    att = torch.matmul(q, k) / math.sqrt(D)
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
    _store(getattr(self, "_diag_name", "?"), attn, valid)
    if valid is not None:
        attn = attn * valid[:, None, None, :].to(attn.dtype)
        attn = attn / (attn.sum(dim=-1, keepdim=True) + 1e-9)
    out = torch.matmul(self.dropout(attn), v).permute(0, 2, 1, 3).contiguous().view(Q.size(0), Q.size(1), self.dim_V)
    return self.ln2(Qn + self.dropout(self.fc_o(out)))


def _pairwise_tv(p, n):
    out = []
    for k in torch.unique(n).tolist():
        idx = (n == k).nonzero(as_tuple=True)[0]
        if len(idx) < 4:
            continue
        sub = p[idx][:, :k]
        for i in range(len(idx)):
            for j in range(i + 1, len(idx)):
                out.append(float(0.5 * (sub[i] - sub[j]).abs().sum()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mask_padding", type=int, default=-1)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--n_batches", type=int, default=2)
    args = ap.parse_args()

    MAB.forward = mab_forward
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

    out_box = {}

    def hook_h(mod, inp, out):
        out_box["h"] = out[0].detach()

    def hook_c(mod, inp, out):
        out_box["c"] = out[0].detach()

    model.h_encoder.register_forward_hook(hook_h)
    model.c_encoder.register_forward_hook(hook_c)

    ds = MergedDataset(cfg.VAL_FILE)
    feats = enabled_features_from_config(cfg)
    am = {a: i for i, a in enumerate(cfg.ALL_ATOMS)} if cfg.USE_FORMULA_GUIDANCE else None
    collate = partial(peaks_collate_fn, tokenizer=tok, config=cfg, atom_mapping=am, enabled_features=feats)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate, num_workers=0)

    tvs = {}
    swap_h, swap_c = [], []
    with torch.no_grad():
        for bi, b in enumerate(loader):
            if bi >= args.n_batches:
                break
            labels = b["smiles"].long().clone()
            labels[labels == model.config.PAD_TOKEN_ID] = -100

            def run(batch):
                model(
                    c_peaks=batch.get("c_nmr_peaks"),
                    h_peaks=None,
                    formula_vector=batch.get("formula_vector"),
                    smiles_ids=labels,
                    c_nmr_mask=batch.get("c_nmr_mask"),
                    h_nmr_mask=batch.get("h_nmr_mask"),
                    h_features=batch.get("h_nmr_features"),
                )

            CAPT.clear()
            run(b)
            for name, (p, n) in CAPT.items():
                tvs.setdefault(name, []).extend(_pairwise_tv(p, n))

            # swap H spectra between samples with the same number of valid H peaks
            p_h, n_h = CAPT["h_encoder.isab_layers.0.mab1"]
            z0 = out_box["h"]
            hf = b["h_nmr_features"].clone()
            b2 = dict(b)
            for k in torch.unique(n_h).tolist():
                idx = (n_h == k).nonzero(as_tuple=True)[0].tolist()
                if len(idx) < 2:
                    continue
                for a_i, b_i in zip(idx, idx[1:] + idx[:1]):
                    hf[a_i] = b["h_nmr_features"][b_i]
            b2["h_nmr_features"] = hf
            run(b2)
            z1 = out_box["h"]
            swap_h.append(float((z1 - z0).norm() / (z0.norm() + 1e-9)))

            # swap C peak sets between samples with the same number of valid C peaks
            p_c, n_c = CAPT["c_encoder.isab_layers.0.mab1"]
            zc0 = out_box["c"]
            cp = b["c_nmr_peaks"].clone()
            b3 = dict(b)
            for k in torch.unique(n_c).tolist():
                idx = (n_c == k).nonzero(as_tuple=True)[0].tolist()
                if len(idx) < 2:
                    continue
                for a_i, b_i in zip(idx, idx[1:] + idx[:1]):
                    cp[a_i] = b["c_nmr_peaks"][b_i]
            b3["c_nmr_peaks"] = cp
            run(b3)
            zc1 = out_box["c"]
            swap_c.append(float((zc1 - zc0).norm() / (zc0.norm() + 1e-9)))

    print(
        "cfg=%s ckpt=%s MASK_PADDING=%s | swap_h=%.4f swap_c=%.4f"
        % (args.config, os.path.basename(args.ckpt), cfg.MASK_PADDING,
           sum(swap_h) / max(1, len(swap_h)), sum(swap_c) / max(1, len(swap_c)))
    )
    for name in sorted(tvs.keys()):
        vals = tvs[name]
        print("  %-34s TV_within_group=%.4f (n=%d pairs)" % (name, sum(vals) / max(1, len(vals)), len(vals)))


if __name__ == "__main__":
    main()
