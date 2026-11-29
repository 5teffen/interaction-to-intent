#!/usr/bin/env python3
"""
Write a tiny stratified subsample of the train/test CSVs for smoke-testing.

Keeps up to --per-class sequences for every (dataset, task_type) pair, so each
development dataset still has every class (nested leave-one-dataset-out and
the per-class metrics need that) and the held-out recipes source is present.
Used by `make smoke`; the numbers it produces are meaningless.

Usage:
    python scripts/make_subsample.py \
        --train-csv data/processed/train_filtered.csv \
        --test-csv data/processed/test_filtered.csv \
        --out-dir data/smoke/processed --per-class 4
"""

import argparse
from pathlib import Path

import pandas as pd


def subsample(df: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    parts = [
        g.sample(n=min(per_class, len(g)), random_state=seed)
        for _, g in df.groupby(["dataset", "task_type"], sort=True)
    ]
    return pd.concat(parts).sort_index().reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description="Stratified subsample for smoke tests")
    p.add_argument("--train-csv", required=True)
    p.add_argument("--test-csv", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--per-class", type=int, default=4,
                   help="Sequences kept per (dataset, task_type) pair")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for src, name in [(args.train_csv, "train_filtered.csv"),
                      (args.test_csv, "test_filtered.csv")]:
        df = pd.read_csv(src)
        sub = subsample(df, args.per_class, args.seed)
        sub.to_csv(out / name, index=False)
        counts = sub.groupby("dataset")["task_type"].nunique().to_dict()
        print(f"  {name}: {len(sub)}/{len(df)} rows; classes per dataset: {counts}")


if __name__ == "__main__":
    main()
