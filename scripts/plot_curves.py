"""Learning curves and training-stability plots.

Learning curves: greedy validation return (epsilon = 0) against environment steps. Thick
line = mean over seeds, shaded band = 95% bootstrap confidence interval over seeds, thin
lines = every individual seed (failed runs included). Dashed lines = baselines on the same
validation nights.

Stability: TD loss and exploration rate against environment steps, per seed.

Usage:
  python scripts/plot_curves.py --runs dqn_memory dqn_nomemory --out figures/memory_vs_nomemory
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rudolph import RudolphEnv  # noqa: E402
from rudolph.baselines import RulePolicy  # noqa: E402

COLORS = ["#2a6fdb", "#d1495b", "#00a6a6", "#edae49", "#66a182", "#8d6a9f"]


def load_run(run, metric):
    curves = {}
    for d in sorted((ROOT / "runs" / run).glob("seed*")):
        if (d / "eval.csv").exists():
            df = pd.read_csv(d / "eval.csv")
            curves[d.name] = df.set_index("step")[metric]
    if not curves:
        raise SystemExit(f"no eval.csv found for run {run}")
    table = pd.DataFrame(curves).dropna()  # steps reached by every seed
    cfg = json.loads(next((ROOT / "runs" / run).glob("seed*/config.json")).read_text())
    return table, cfg


def bootstrap_band(table, reps=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = table.to_numpy()  # (steps, seeds)
    idx = rng.integers(0, x.shape[1], size=(reps, x.shape[1]))
    means = x[:, idx].mean(axis=2)  # (steps, reps)
    return np.percentile(means, 2.5, axis=1), np.percentile(means, 97.5, axis=1)


def baseline_values(cfg, metric):
    env = RudolphEnv(memory=cfg["memory"], config=RudolphEnv.config_from_dict(cfg["env"]))
    seeds = cfg["validation_seed_start"] + np.arange(cfg["eval_episodes"])
    out = {}
    for pol in [RulePolicy("rule"), RulePolicy("dim"), RulePolicy("bright")]:
        vals = []
        for s in seeds:
            obs, info = env.reset(seed=int(s))
            total, done = 0.0, False
            while not done:
                obs, r, term, trunc, info = env.step(pol(obs))
                total += r
                done = term or trunc
            vals.append(total if metric == "return_mean" else info["deliveries"])
        out[pol.name] = float(np.mean(vals))
    return out


def plot_learning(runs, metric, out, labels):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    base = None
    for i, run in enumerate(runs):
        table, cfg = load_run(run, metric)
        steps = table.index.to_numpy()
        mean = table.mean(axis=1).to_numpy()
        lo, hi = bootstrap_band(table)
        col = COLORS[i % len(COLORS)]
        for s in table.columns:
            ax.plot(steps, table[s], color=col, alpha=0.25, lw=0.8)
        ax.fill_between(steps, lo, hi, color=col, alpha=0.2)
        ax.plot(steps, mean, color=col, lw=2.2,
                label=f"{labels[i]} (mean of {table.shape[1]} seeds, 95% CI)")
        if base is None:
            base = baseline_values(cfg, metric)
            base_memory = cfg["memory"]
    for (name, v), ls in zip(base.items(), ["--", ":", "-."]):
        ax.axhline(v, color="black", ls=ls, lw=1.2, alpha=0.7, label=f"{name} baseline{'' if len(runs) == 1 else ' (with memory)' if base_memory else ' (no memory)'}")
    ax.set_xlabel("environment steps")
    ax.set_ylabel("greedy validation return" if metric == "return_mean"
                  else "gifts delivered per night")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


def plot_stability(runs, out, labels):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for i, run in enumerate(runs):
        col = COLORS[i % len(COLORS)]
        for d in sorted((ROOT / "runs" / run).glob("seed*")):
            pf = d / "progress.csv"
            if not pf.exists():
                continue
            df = pd.read_csv(pf)
            if "train/loss" in df:
                loss = df[["time/total_timesteps", "train/loss"]].dropna()
                axes[0].plot(loss["time/total_timesteps"],
                             loss["train/loss"].rolling(20, min_periods=1).mean(),
                             color=col, alpha=0.6, lw=1)
            axes[1].plot(df["time/total_timesteps"], df["rollout/exploration_rate"],
                         color=col, alpha=0.6, lw=1)
        axes[0].plot([], [], color=col, label=labels[i])
    axes[0].set_title("TD loss (Huber), smoothed, one line per seed")
    axes[0].set_yscale("log")
    axes[1].set_title("exploration rate ε")
    for ax in axes:
        ax.set_xlabel("environment steps")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--labels", nargs="*")
    p.add_argument("--out", required=True, help="output prefix, e.g. figures/main")
    args = p.parse_args()
    labels = args.labels or args.runs
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    plot_learning(args.runs, "return_mean", f"{out}_return.png", labels)
    plot_learning(args.runs, "deliveries", f"{out}_deliveries.png", labels)
    plot_stability(args.runs, f"{out}_stability.png", labels)


if __name__ == "__main__":
    main()
