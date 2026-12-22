"""Day-1 check: does the nose matter, and does the rule leave room for DQN?

Runs every baseline on the same held-out nights and prints one row per policy.
Pass conditions:
  * Rule clearly beats Always Dim and Always Bright (the nose trade-off is real)
  * Rule is not near-perfect (DQN has room to improve)

Usage: python scripts/check_baselines.py [--episodes 100] [--no-memory]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from gymnasium.utils.env_checker import check_env

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rudolph import RudolphEnv  # noqa: E402
from rudolph.baselines import all_baselines  # noqa: E402

EVAL_SEED_START = 1_000_000  # evaluation nights are never used for training


def run(policy, env, seeds):
    rows = []
    for s in seeds:
        obs, info = env.reset(seed=int(s))
        total, done = 0.0, False
        while not done:
            obs, r, term, trunc, info = env.step(policy(obs))
            total += r
            done = term or trunc
        rows.append((total, info["deliveries"], info["misses"], info["crashed"],
                     info["reached_end"], info["bright_steps"], info["steps"]))
    return np.array(rows, dtype=float)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--no-memory", action="store_true")
    args = p.parse_args()

    check_env(RudolphEnv(memory=not args.no_memory))
    env = RudolphEnv(memory=not args.no_memory)
    seeds = EVAL_SEED_START + np.arange(args.episodes)
    n_houses = env.cfg.n_houses
    print(f"{args.episodes} nights, memory={not args.no_memory}")
    print(f"{'policy':<14}{'return':>16}{'delivered':>14}{'misses':>9}{'crash%':>8}"
          f"{'end%':>7}{'bright':>8}{'steps':>7}")
    for pol in all_baselines(seed=0):
        a = run(pol, env, seeds)
        print(f"{pol.name:<14}{a[:, 0].mean():>9.1f} ± {a[:, 0].std():<5.1f}"
              f"{a[:, 1].mean():>7.2f}/{n_houses:<5}{a[:, 2].mean():>8.2f}"
              f"{100 * a[:, 3].mean():>7.0f}%{100 * a[:, 4].mean():>6.0f}%"
              f"{a[:, 5].mean():>8.1f}{a[:, 6].mean():>7.0f}")


if __name__ == "__main__":
    main()
