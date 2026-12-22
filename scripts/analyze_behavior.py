"""Analysis of the learned behaviour (rubric item 5) for one trained DQN agent.

Plays held-out test nights with the greedy policy and produces, in figures/behavior_<tag>_*:
  nose_gap.png      Q(best Bright action) - Q(best Dim action) against fog density, distance
                    to the next chimney and staleness of the estimate: when does the agent
                    think lighting the nose is worth it?
  nose_use.png      how often the nose is actually Bright, by fog and by distance
  q_vs_return.png   predicted max Q at the start of each night against the discounted return
                    actually obtained (over/under-estimation check)
  altitude.png      altitude profile of the agent vs the rule baseline
and in results/behavior_<tag>.txt a summary: crash causes, action frequencies, reward check.
GIFs of a typical night and of a failure night go to media/.

Usage:
  python scripts/analyze_behavior.py --run dqn_memory --seed 0 --tag memory
"""

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rudolph import RudolphEnv, ACTION_NAMES, OBS, decode_action  # noqa: E402
from rudolph.baselines import RulePolicy  # noqa: E402

TEST_SEED_START = 1_000_000
BRIGHT_ACTIONS = [a for a in range(12) if decode_action(a)[1] == 1]
DIM_ACTIONS = [a for a in range(12) if decode_action(a)[1] == 0]


def binned(x, y, bins):
    idx = np.digitize(x, bins) - 1
    centers, means, errs = [], [], []
    for b in range(len(bins) - 1):
        m = idx == b
        if m.sum() >= 5:
            centers.append(0.5 * (bins[b] + bins[b + 1]))
            means.append(y[m].mean())
            errs.append(1.96 * y[m].std() / np.sqrt(m.sum()))
    return np.array(centers), np.array(means), np.array(errs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="dqn_memory")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="memory")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--no-gif", action="store_true")
    args = p.parse_args()

    import torch
    from stable_baselines3 import DQN

    run_dir = ROOT / "runs" / args.run / f"seed{args.seed}"
    cfg = json.loads((run_dir / "config.json").read_text())
    gamma = cfg["dqn"]["gamma"]
    lr = float(cfg["dqn"]["learning_rate"])
    # Replace the serialized training-time lambda. This makes old models portable across
    # Python/cloudpickle versions; inference does not use the learning-rate schedule.
    model = DQN.load(run_dir / "final_model", device="cpu",
                     custom_objects={"learning_rate": lr, "lr_schedule": lambda _: lr})
    env = RudolphEnv(memory=cfg["memory"], config=RudolphEnv.config_from_dict(cfg["env"]))

    def qvalues(obs):
        with torch.no_grad():
            return model.q_net(torch.as_tensor(obs[None], dtype=torch.float32))[0].numpy()

    states, nights = [], []
    key_states = {}
    actions = collections.Counter()
    crash_causes = collections.Counter()
    for k in range(args.episodes):
        seed = TEST_SEED_START + k
        obs, info = env.reset(seed=seed)
        q0 = qvalues(obs).max()
        rewards, done = [], False
        while not done:
            q = qvalues(obs)
            a = int(q.argmax())
            actions[ACTION_NAMES[a]] += 1
            target = env.target
            true_dist = (env.house_x[target] - env.x) if target is not None else np.nan
            clearance = float(obs[OBS["clearance_fine"]] * 0.1)
            candidates = {
                "Searching: target unknown": not bool(obs[OBS["target_known"]] > 0.5),
                "Approach: target visible and near": bool(env.visible and abs(true_dist) <= 3),
                "Safety: low clearance": clearance <= 0.08,
                "Uncertain: stale hidden estimate": bool(env.mem_known and not env.visible
                                                          and env.staleness >= 5
                                                          and abs(true_dist) <= 12),
            }
            for label, matches in candidates.items():
                if matches and label not in key_states:
                    key_states[label] = dict(
                        night=seed, step=env.t, fog=float(env.fog(env.x, env.y)),
                        distance=float(true_dist), altitude=float(env.y),
                        clearance=clearance, battery=float(env.battery),
                        visible=bool(env.visible), known=bool(env.mem_known),
                        staleness=int(env.staleness if env.mem_known else -1), q=q.copy())
            states.append(dict(
                fog=float(env.fog(env.x, env.y)), dist=float(true_dist),
                stale=float(env.staleness if env.mem_known else 99),
                visible=float(env.visible), battery=env.battery, altitude=env.y,
                gap=float(q[BRIGHT_ACTIONS].max() - q[DIM_ACTIONS].max()),
                bright=float(decode_action(a)[1]), night=seed))
            obs, r, term, trunc, info = env.step(a)
            rewards.append(r)
            done = term or trunc
        if info["crashed"]:
            over = np.any(np.abs(env.house_x - env.x) <= env.cfg.house_half_width)
            crash_causes["roof" if over and env.y > env.cfg.ground else "ground"] += 1
        disc = sum(r * gamma ** t for t, r in enumerate(rewards))
        nights.append(dict(seed=seed, q0=q0, disc_return=disc, ret=sum(rewards),
                           deliveries=info["deliveries"], misses=info["misses"],
                           crashed=info["crashed"], bright=info["bright_steps"]))

    S = {k: np.array([s[k] for s in states]) for k in states[0]}
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    pre = out / f"behavior_{args.tag}"

    # 1. value of the nose: Q gap
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, key, bins, lab in [
        (axes[0], "fog", np.linspace(0, 1, 11), "fog density at the sleigh"),
        (axes[1], "dist", np.linspace(-5, 40, 16), "true distance to next chimney"),
        (axes[2], "stale", np.array([-0.5, 0.5, 2.5, 5.5, 10.5, 20.5, 50.5, 100]),
         "steps since chimney last seen (99 = never)"),
    ]:
        c, m, e = binned(S[key], S["gap"], bins)
        ax.errorbar(c, m, yerr=e, marker="o", color="#d1495b", capsize=3)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xlabel(lab)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Q(Bright) − Q(Dim)")
    fig.suptitle("When does the agent value lighting the nose? (mean ± 95% CI over states)")
    fig.tight_layout()
    fig.savefig(f"{pre}_nose_gap.png", dpi=150)
    plt.close(fig)

    # 2. actual nose use
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, key, bins, lab in [(axes[0], "fog", np.linspace(0, 1, 11), "fog density"),
                               (axes[1], "dist", np.linspace(-5, 40, 16),
                                "true distance to next chimney")]:
        c, m, e = binned(S[key], S["bright"], bins)
        ax.bar(c, m, width=(bins[1] - bins[0]) * 0.8, color="#ff5a5a", alpha=0.8)
        ax.set_xlabel(lab)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("fraction of steps with nose Bright")
    fig.tight_layout()
    fig.savefig(f"{pre}_nose_use.png", dpi=150)
    plt.close(fig)

    # 3. predicted Q at the start vs discounted return obtained
    q0 = np.array([n["q0"] for n in nights])
    dr = np.array([n["disc_return"] for n in nights])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.scatter(dr, q0, c=["#d1495b" if n["crashed"] else "#2a6fdb" for n in nights], s=18)
    lim = [min(dr.min(), q0.min()) - 2, max(dr.max(), q0.max()) + 2]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("discounted return actually obtained")
    ax.set_ylabel("predicted max Q(s0, a)")
    ax.set_title(f"mean Q(s0) {q0.mean():.1f} vs mean return {dr.mean():.1f}\n"
                 "(red = night ended in a crash)", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{pre}_q_vs_return.png", dpi=150)
    plt.close(fig)

    # 4. altitude profile vs the rule
    rule_alt = []
    rule = RulePolicy("rule")
    for k in range(min(args.episodes, 20)):
        obs, _ = env.reset(seed=TEST_SEED_START + k)
        done = False
        while not done:
            obs, r, term, trunc, _ = env.step(rule(obs))
            rule_alt.append(env.y)
            done = term or trunc
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.hist(S["altitude"], bins=40, range=(0, 1), alpha=0.6, density=True, label="DQN")
    ax.hist(rule_alt, bins=40, range=(0, 1), alpha=0.6, density=True, label="Rule")
    ax.set_xlabel("altitude")
    ax.set_ylabel("density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{pre}_altitude.png", dpi=150)
    plt.close(fig)

    # 5. text summary
    rets = np.array([n["ret"] for n in nights])
    deliv = np.array([n["deliveries"] for n in nights])
    lines = [
        f"run {args.run} seed {args.seed}, {args.episodes} test nights, memory={cfg['memory']}",
        f"return {rets.mean():.1f} ± {rets.std():.1f}; deliveries {deliv.mean():.2f}; "
        f"misses {np.mean([n['misses'] for n in nights]):.2f}; "
        f"crash rate {np.mean([n['crashed'] for n in nights]):.2f}",
        f"reward check: corr(return, deliveries) = {np.corrcoef(rets, deliv)[0, 1]:.3f}",
        f"Q(s0) mean {q0.mean():.2f} vs discounted return mean {dr.mean():.2f} "
        f"(bias {q0.mean() - dr.mean():+.2f})",
        f"crash causes: {dict(crash_causes)}",
        f"nose Bright on {S['bright'].mean():.1%} of steps; "
        f"in fog > 0.45: {S['bright'][S['fog'] > 0.45].mean():.1%}, "
        f"in fog < 0.3: {S['bright'][S['fog'] < 0.3].mean():.1%}",
        f"mean altitude DQN {S['altitude'].mean():.2f} vs rule {np.mean(rule_alt):.2f}",
        "action frequencies: " + ", ".join(f"{k} {v / sum(actions.values()):.1%}"
                                           for k, v in actions.most_common()),
    ]
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"behavior_{args.tag}.txt").write_text("\n".join(lines))
    print("\n".join(lines))

    # 6. Literal key-state inspection: state context and the complete action-value vector.
    # This complements the aggregate Q-gap plots and directly answers the rubric item.
    q_table = ROOT / "results" / f"q_key_states_{args.tag}.md"
    q_lines = [
        f"# Key-state Q-values: {args.run}, seed {args.seed}", "",
        "Values come from the final greedy network on held-out test nights.", "",
    ]
    for label, state in key_states.items():
        q = state.pop("q")
        q_lines += [f"## {label}", "",
                    (f"Night {state['night']}, step {state['step']}; altitude "
                     f"{state['altitude']:.3f}, clearance {state['clearance']:.3f}, "
                     f"target distance {state['distance']:.2f}, fog {state['fog']:.2f}, "
                     f"battery {state['battery']:.2f}, visible={state['visible']}, "
                     f"known={state['known']}, staleness={state['staleness']}.") , "",
                    "| Action | Q-value |", "|---|---:|"]
        for i in np.argsort(q)[::-1]:
            q_lines.append(f"| {ACTION_NAMES[i]} | {q[i]:.3f} |")
        q_lines.append("")
    q_table.write_text("\n".join(q_lines), encoding="utf8")
    print("saved", q_table.relative_to(ROOT))

    # 7. GIFs: a typical night (median return) and a failure (lowest return)
    if not args.no_gif:
        import imageio.v2 as imageio
        order = np.argsort(rets)
        picks = {"typical": nights[order[len(order) // 2]]["seed"],
                 "failure": nights[order[0]]["seed"]}
        media = ROOT / "media"
        media.mkdir(exist_ok=True)
        renv = RudolphEnv(render_mode="rgb_array", memory=cfg["memory"],
                          config=RudolphEnv.config_from_dict(cfg["env"]))
        for name, seed in picks.items():
            obs, _ = renv.reset(seed=int(seed))
            frames, done, t = [renv.render()], False, 0
            while not done:
                obs, r, term, trunc, _ = renv.step(int(qvalues(obs).argmax()))
                done = term or trunc
                t += 1
                if t % 2 == 0 or r != 0 or done:
                    frames.append(renv.render())
            # Hold the terminal result card for three seconds at 15 fps.
            frames.extend([frames[-1]] * 45)
            path = media / f"dqn_{args.tag}_{name}_night{seed}.gif"
            # Save through Pillow directly so every viewer receives explicit GIF
            # frame-delay metadata (ImageIO can omit it with some Pillow versions).
            from PIL import Image
            gif_frames = [Image.fromarray(frame) for frame in frames]
            gif_frames[0].save(
                path, save_all=True, append_images=gif_frames[1:],
                duration=70, loop=0, disposal=2,
            )
            print("saved", path.relative_to(ROOT))
        renv.close()


if __name__ == "__main__":
    main()
