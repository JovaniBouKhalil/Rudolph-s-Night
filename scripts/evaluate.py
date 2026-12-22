"""Final evaluation on held-out test nights (never used in training or validation).

For every DQN run (all seeds, final model by default) and every baseline, plays the same
test nights with the greedy policy and writes:
  results/episodes_<tag>.csv   one row per (policy, seed, night)
  results/summary_<tag>.csv    one row per policy: mean ± std over seeds, 95% bootstrap CI,
                               IQM over seeds, and the task metrics

Usage:
  python scripts/evaluate.py --runs dqn_memory --tag memory
  python scripts/evaluate.py --runs dqn_nomemory --no-memory --tag nomemory
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rudolph import RudolphEnv  # noqa: E402
from rudolph.baselines import all_baselines  # noqa: E402

TEST_SEED_START = 1_000_000


def play(policy_fn, env, seeds):
    rows = []
    for s in seeds:
        obs, info = env.reset(seed=int(s))
        total, done = 0.0, False
        while not done:
            obs, r, term, trunc, info = env.step(policy_fn(obs))
            total += r
            done = term or trunc
        rows.append(dict(night=int(s), ret=total, deliveries=info["deliveries"],
                         misses=info["misses"], crashed=int(info["crashed"]),
                         reached_end=int(info["reached_end"]),
                         all_delivered=int(info["deliveries"] == env.cfg.n_houses),
                         bright_steps=info["bright_steps"], switches=info["switches"],
                         steps=info["steps"]))
    return rows


def iqm(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return x[lo:hi].mean() if hi > lo else x.mean()


def bootstrap_ci(x, stat=np.mean, reps=10_000, seed=0):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    stats = np.array([stat(rng.choice(x, size=len(x), replace=True)) for _ in range(reps)])
    return np.percentile(stats, [2.5, 97.5])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="*", default=["dqn_memory"])
    p.add_argument("--model", default="final_model", choices=["final_model", "best_model"])
    p.add_argument("--no-memory", action="store_true")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--tag", default="memory")
    args = p.parse_args()

    from stable_baselines3 import DQN

    memory = not args.no_memory
    configs = [json.loads(f.read_text()) for run in args.runs
               for f in sorted((ROOT / "runs" / run).glob("seed*/config.json"))]
    overrides = configs[0].get("env_overrides", {}) if configs else {}
    assert all(c["env"] == configs[0]["env"] for c in configs), \
        "runs use different environment settings"
    # rebuild the exact environment the runs were trained in (also for old runs)
    env = RudolphEnv(memory=memory, config=RudolphEnv.config_from_dict(configs[0]["env"])) \
        if configs else RudolphEnv(memory=memory)
    print("environment overrides:", overrides or "none", "| route", env.cfg.route_len)
    seeds = TEST_SEED_START + np.arange(args.episodes)
    rows = []

    for run in args.runs:
        for seed_dir in sorted((ROOT / "runs" / run).glob("seed*")):
            cfg = json.loads((seed_dir / "config.json").read_text())
            assert cfg["memory"] == memory, f"{seed_dir}: memory setting does not match"
            lr = float(cfg["dqn"]["learning_rate"])
            model = DQN.load(seed_dir / args.model, device="cpu",
                             custom_objects={"learning_rate": lr,
                                             "lr_schedule": lambda _: lr})
            fn = lambda o, m=model: int(m.predict(o, deterministic=True)[0])  # noqa: E731
            for r in play(fn, env, seeds):
                rows.append(dict(policy=f"DQN ({run})", seed=cfg["seed"], **r))
            print("evaluated", seed_dir.relative_to(ROOT))

    for pol in all_baselines(seed=0):
        for r in play(pol, env, seeds):
            rows.append(dict(policy=pol.name, seed=0, **r))
        print("evaluated", pol.name)

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    ep = pd.DataFrame(rows)
    ep.to_csv(out / f"episodes_{args.tag}.csv", index=False)

    summary = []
    for name, g in ep.groupby("policy", sort=False):
        per_seed = g.groupby("seed")["ret"].mean().to_numpy()
        n_seeds = len(per_seed)
        ci = bootstrap_ci(per_seed) if n_seeds > 1 else bootstrap_ci(g["ret"])
        summary.append(dict(
            policy=name, seeds=n_seeds, nights=args.episodes,
            return_mean=per_seed.mean(),
            return_std_over_seeds=per_seed.std(ddof=1) if n_seeds > 1 else np.nan,
            return_std_over_nights=g["ret"].std(ddof=1),
            ci95_low=ci[0], ci95_high=ci[1],
            iqm_over_seeds=iqm(per_seed),
            deliveries=g["deliveries"].mean(), all_delivered_rate=g["all_delivered"].mean(),
            misses=g["misses"].mean(), crash_rate=g["crashed"].mean(),
            reached_end_rate=g["reached_end"].mean(), bright_steps=g["bright_steps"].mean(),
            switches=g["switches"].mean(), steps=g["steps"].mean(),
        ))
    sm = pd.DataFrame(summary)
    sm.to_csv(out / f"summary_{args.tag}.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30,
                           "display.float_format", "{:.2f}".format):
        print(sm[["policy", "seeds", "return_mean", "return_std_over_seeds", "ci95_low",
                  "ci95_high", "deliveries", "all_delivered_rate", "misses", "crash_rate",
                  "reached_end_rate", "bright_steps"]])


if __name__ == "__main__":
    main()
