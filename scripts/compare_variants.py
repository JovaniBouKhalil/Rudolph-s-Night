"""Paired comparison of two DQN variants evaluated on the same test nights.

Usage:
  python scripts/compare_variants.py \
    --memory results/episodes_memory_v3_final.csv \
    --no-memory results/episodes_nomemory_v3_final.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]


def dqn_rows(path):
    df = pd.read_csv(path)
    return df[df["policy"].str.startswith("DQN")].copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--memory", default="results/episodes_memory_v3_final.csv")
    parser.add_argument("--no-memory", default="results/episodes_nomemory_v3_final.csv")
    parser.add_argument("--out", default="results/paired_memory_effect.csv")
    args = parser.parse_args()

    memory = dqn_rows(ROOT / args.memory)
    no_memory = dqn_rows(ROOT / args.no_memory)
    keys = ["seed", "night"]
    paired = memory.merge(no_memory, on=keys, suffixes=("_memory", "_no_memory"),
                          validate="one_to_one")
    for metric in ("ret", "deliveries", "crashed", "bright_steps"):
        paired[f"{metric}_difference"] = (paired[f"{metric}_memory"]
                                           - paired[f"{metric}_no_memory"])

    per_seed = paired.groupby("seed", as_index=False).agg(
        memory_return=("ret_memory", "mean"),
        no_memory_return=("ret_no_memory", "mean"),
        return_difference=("ret_difference", "mean"),
        memory_deliveries=("deliveries_memory", "mean"),
        no_memory_deliveries=("deliveries_no_memory", "mean"),
        delivery_difference=("deliveries_difference", "mean"),
    )
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(out, index=False)

    diff = per_seed["return_difference"].to_numpy()
    half = t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
    print(per_seed.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\nPaired return effect: {diff.mean():.2f} "
          f"(95% t interval [{diff.mean() - half:.2f}, {diff.mean() + half:.2f}])")
    print("saved", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
