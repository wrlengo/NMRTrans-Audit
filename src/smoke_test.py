"""Single-GPU smoke test: builds the model, runs a few train steps, and reports
parameter counts, step time and peak GPU memory for one config.

Usage:
    python src/smoke_test.py --config_path configs/exp_c_h_formula_boltzmann_original.yaml --steps 3
"""

import argparse
import logging
import os
import sys
import time
from functools import partial

os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", required=True)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    config = load_training_config(args.config_path, logger=logger)
    tokenizer = prepare_tokenizer(config, logger)
    atom_mapping = {a: i for i, a in enumerate(config.ALL_ATOMS)} if config.USE_FORMULA_GUIDANCE else None
    enabled = enabled_features_from_config(config)

    dataset = MergedDataset(config.TRAIN_FILE)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=partial(
            peaks_collate_fn,
            tokenizer=tokenizer,
            config=config,
            atom_mapping=atom_mapping,
            enabled_features=enabled,
        ),
        num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}, cuda devices={torch.cuda.device_count()}")
    model = NMR2SMILESModel(config, tokenizer).to(device)
    model.train()

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Params total={total/1e6:.2f}M trainable={trainable/1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)

    it = iter(loader)
    torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None
    for step in range(args.steps):
        batch = next(it)
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        labels = batch["smiles"].long().clone()
        labels[labels == config.PAD_TOKEN_ID] = -100
        start = time.time()
        outputs = model(
            c_peaks=batch.get("c_nmr_peaks") if model.c_encoder is not None else None,
            h_features=batch.get("h_nmr_features") if model.h_encoder is not None else None,
            formula_vector=batch.get("formula_vector") if model.formula_encoder is not None else None,
            smiles_ids=labels,
            c_nmr_mask=batch.get("c_nmr_mask") if model.c_encoder is not None else None,
            h_nmr_mask=batch.get("h_nmr_mask") if model.h_encoder is not None else None,
        )
        loss = outputs.loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
        optimizer.step()
        torch.cuda.synchronize() if device.type == "cuda" else None
        elapsed = time.time() - start
        logger.info(f"step {step}: loss={loss.item():.4f} time={elapsed:.3f}s")

    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated(device) / 1e9
        logger.info(f"Peak GPU memory: {peak:.2f} GB")


if __name__ == "__main__":
    main()
