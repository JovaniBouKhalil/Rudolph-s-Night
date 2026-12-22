"""Train one DQN agent on Rudolph's Night (one seed, one configuration).

Every --eval-every environment steps, the greedy policy (epsilon = 0, deterministic=True)
is evaluated on a fixed set of validation nights that are never used for training.
Outputs, in runs/<name>/seed<k>/:
  config.json      every DQN and environment setting
  eval.csv         step, mean/std return, deliveries, crash rate... of the greedy policy
  progress.csv     SB3 training log (TD loss, exploration rate, training returns)
  final_model.zip  model at the end of training (the one we report)
  best_model.zip   model with the best validation return (kept for comparison only)

Usage:
  python scripts/train.py --name dqn_memory --seed 0
  python scripts/train.py --name dqn_nomemory --seed 0 --no-memory
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rudolph import RudolphEnv  # noqa: E402

VALIDATION_SEED_START = 2_000_000  # validation nights during training
TEST_SEED_START = 1_000_000        # final test nights (scripts/evaluate.py), never seen here

DEFAULTS = dict(
    total_steps=300_000,
    learning_rate=5e-4,
    lr_final_frac=1.0,  # learning rate decays linearly to learning_rate * lr_final_frac
    buffer_size=100_000,
    learning_starts=5_000,
    batch_size=128,
    train_freq=4,
    gradient_steps=1,
    target_update_interval=1_000,
    exploration_fraction=0.3,
    exploration_initial_eps=1.0,
    exploration_final_eps=0.05,
    gamma=0.99,
    net_arch=[128, 128],
)


def parse_overrides(items):
    """["drop_only_over_house=true", "rewards.crash=-10"] -> dict with typed values."""
    out = {}
    for item in items:
        key, value = item.split("=", 1)
        low = value.lower()
        if low in ("true", "false"):
            out[key] = low == "true"
        else:
            try:
                out[key] = int(value)
            except ValueError:
                out[key] = float(value)
    return out


def evaluate(model, env, seeds):
    """Greedy evaluation on fixed nights. Returns per-night metrics."""
    rows = []
    for s in seeds:
        obs, info = env.reset(seed=int(s))
        total, done = 0.0, False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(int(action))
            total += r
            done = term or trunc
        rows.append(dict(ret=total, deliveries=info["deliveries"], misses=info["misses"],
                         crashed=float(info["crashed"]), reached_end=float(info["reached_end"]),
                         bright=info["bright_steps"], steps=info["steps"]))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--no-memory", action="store_true")
    p.add_argument("--eval-every", type=int, default=10_000)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--env", nargs="*", default=[], metavar="KEY=VALUE",
                   help="environment overrides, e.g. drop_only_over_house=true rewards.crash=-10")
    for k, v in DEFAULTS.items():
        if k == "net_arch":
            p.add_argument("--net-arch", type=int, nargs="+", default=v)
        else:
            p.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    args = p.parse_args()

    import torch
    from stable_baselines3 import DQN
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.monitor import Monitor

    torch.set_num_threads(1)  # several seeds run in parallel, one core each
    out = Path("runs") / args.name / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    memory = not args.no_memory
    overrides = parse_overrides(args.env)
    train_env = Monitor(RudolphEnv(memory=memory, overrides=overrides))
    eval_env = RudolphEnv(memory=memory, overrides=overrides)
    val_seeds = VALIDATION_SEED_START + np.arange(args.eval_episodes)

    hp = {k: getattr(args, k) for k in DEFAULTS}
    lr0, frac = hp["learning_rate"], hp["lr_final_frac"]
    # SB3 calls the schedule with progress_remaining, going from 1 (start) to 0 (end)
    lr_schedule = (lambda progress: lr0 * (frac + (1.0 - frac) * progress)) if frac != 1.0 else lr0
    model = DQN(
        "MlpPolicy", train_env,
        learning_rate=lr_schedule, buffer_size=hp["buffer_size"],
        learning_starts=hp["learning_starts"], batch_size=hp["batch_size"],
        train_freq=hp["train_freq"], gradient_steps=hp["gradient_steps"],
        target_update_interval=hp["target_update_interval"],
        exploration_fraction=hp["exploration_fraction"],
        exploration_initial_eps=hp["exploration_initial_eps"],
        exploration_final_eps=hp["exploration_final_eps"],
        gamma=hp["gamma"], policy_kwargs=dict(net_arch=hp["net_arch"]),
        seed=args.seed, device="cpu", verbose=0,
    )
    model.set_logger(configure(str(out), ["csv"]))

    config = dict(name=args.name, seed=args.seed, memory=memory, dqn=hp, env_overrides=overrides,
                  env=eval_env.config_dict(), eval_every=args.eval_every,
                  eval_episodes=args.eval_episodes, validation_seed_start=VALIDATION_SEED_START,
                  torch=torch.__version__, threads=1)
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str))

    eval_file = open(out / "eval.csv", "w", newline="")
    fields = ["step", "wall_time", "return_mean", "return_std", "deliveries", "misses",
              "crash_rate", "end_rate", "bright_steps", "epsilon"]
    writer = csv.DictWriter(eval_file, fieldnames=fields)
    writer.writeheader()
    start = time.time()
    best = [-np.inf]

    def log_eval(step):
        rows = evaluate(model, eval_env, val_seeds)
        ret = np.array([r["ret"] for r in rows])
        row = dict(step=step, wall_time=round(time.time() - start, 1),
                   return_mean=ret.mean(), return_std=ret.std(),
                   deliveries=np.mean([r["deliveries"] for r in rows]),
                   misses=np.mean([r["misses"] for r in rows]),
                   crash_rate=np.mean([r["crashed"] for r in rows]),
                   end_rate=np.mean([r["reached_end"] for r in rows]),
                   bright_steps=np.mean([r["bright"] for r in rows]),
                   epsilon=model.exploration_rate)
        writer.writerow(row)
        eval_file.flush()
        if ret.mean() > best[0]:
            best[0] = ret.mean()
            model.save(out / "best_model")
        print(f"[{args.name} s{args.seed}] step {step:>7}  return {ret.mean():6.1f}  "
              f"delivered {row['deliveries']:.2f}  crash {row['crash_rate']:.2f}  "
              f"eps {model.exploration_rate:.2f}  {row['wall_time']:.0f}s", flush=True)

    class EvalCallback(BaseCallback):
        def _on_step(self):
            if self.num_timesteps % args.eval_every == 0:
                log_eval(self.num_timesteps)
            return True

    log_eval(0)
    model.learn(total_timesteps=hp["total_steps"], callback=EvalCallback())
    model.save(out / "final_model")
    eval_file.close()
    total = time.time() - start
    config["wall_time_s"] = round(total, 1)
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str))
    print(f"[{args.name} s{args.seed}] done in {total / 60:.1f} min")


if __name__ == "__main__":
    main()
