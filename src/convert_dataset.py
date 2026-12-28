"""Convert the released SA-MolNMR-SI-240K parquet splits to the pkl.lz4 format
expected by MergedDataset, and report basic statistics.

Usage:
    python src/convert_dataset.py --src ../data/SA-MolNMR-SI-240K/data --dst cache
"""

import argparse
import json
import logging
import os
import pickle

import lz4.frame
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ["id", "smiles", "atom_count", "molecular_formula", "tokenized_input"]
SPLIT_MAP = {"train": "train", "validation": "val", "test": "test"}


def convert_split(src_file, dst_file):
    df = pd.read_parquet(src_file, columns=REQUIRED_COLUMNS)
    records = []
    kept = 0
    for row in df.to_dict("records"):
        tokenized = row["tokenized_input"]
        if not isinstance(tokenized, str):
            continue
        try:
            parsed = json.loads(tokenized)
        except json.JSONDecodeError:
            continue
        if not parsed.get("1HNMR") or not parsed.get("13CNMR"):
            continue
        records.append(
            {
                "id": int(row["id"]),
                "smiles": str(row["smiles"]),
                "atom_count": int(row["atom_count"]),
                "molecular_formula": str(row["molecular_formula"]),
                "tokenized_input": tokenized,
            }
        )
        kept += 1

    with lz4.frame.open(dst_file, "wb") as handle:
        pickle.dump(records, handle, protocol=pickle.HIGHEST_PROTOCOL)

    logger.info(f"{src_file} -> {dst_file}: {kept} samples kept (raw {len(df)})")
    return kept


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="../data/SA-MolNMR-SI-240K/data")
    parser.add_argument("--dst", default="cache")
    args = parser.parse_args()

    os.makedirs(args.dst, exist_ok=True)
    for split, out_name in SPLIT_MAP.items():
        src_file = os.path.join(args.src, f"{split}.parquet")
        if not os.path.exists(src_file):
            logger.warning(f"Missing split: {src_file}")
            continue
        convert_split(src_file, os.path.join(args.dst, f"{out_name}.pkl.lz4"))

    sizes = {}
    for out_name in SPLIT_MAP.values():
        path = os.path.join(args.dst, f"{out_name}.pkl.lz4")
        if os.path.exists(path):
            sizes[out_name] = os.path.getsize(path)
    logger.info(f"Output sizes (MB): { {k: round(v / 1e6, 1) for k, v in sizes.items()} }")


if __name__ == "__main__":
    main()
