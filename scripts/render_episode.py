"""Render one night of a policy to MP4 or GIF (for the video and the report).

Usage:
  python scripts/render_episode.py --policy dqn --run dqn_memory_lrdecay --seed 3 --night 1000043 --out media/dqn_night.mp4
  python scripts/render_episode.py --policy rule --night 1000043 --out media/rule_night.mp4
  python scripts/render_episode.py --policy dqn --run dqn_memory_lrdecay --seed 3 --night 1000043 --out media/still.png --frame 120
Policies: dqn, rule, dim, bright, random. Larger --every values and smaller dimensions
produce a much faster preview; the simulated policy and episode are unchanged.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rudolph import RudolphEnv  # noqa: E402
from rudolph.baselines import RandomPolicy, RulePolicy  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="dqn", choices=["dqn", "rule", "dim", "bright", "random"])
    p.add_argument("--run", default="dqn_memory_lrdecay")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default="final_model")
    p.add_argument("--night", type=int, default=1_000_000)
    p.add_argument("--out", required=True)
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--width", type=int, default=1280, help="output width in pixels")
    p.add_argument("--height", type=int, default=540, help="output height in pixels")
    p.add_argument("--progress-every", type=int, default=50,
                   help="print progress every N environment steps; 0 disables it")
    p.add_argument("--frame", type=int, default=None,
                   help="save only this step as a PNG; use -1 for the terminal frame")
    p.add_argument("--no-memory", action="store_true", help="for baselines without memory")
    args = p.parse_args()
    if args.every < 1 or args.fps < 1 or args.width < 1 or args.height < 1:
        p.error("--every, --fps, --width and --height must all be positive")

    import imageio.v2 as imageio

    memory, overrides, config = not args.no_memory, {"rewards.crash": -10}, None
    if args.policy == "dqn":
        from stable_baselines3 import DQN
        run_dir = ROOT / "runs" / args.run / f"seed{args.seed}"
        cfg = json.loads((run_dir / "config.json").read_text())
        memory, config = cfg["memory"], RudolphEnv.config_from_dict(cfg["env"])
        lr = float(cfg["dqn"]["learning_rate"])
        model = DQN.load(run_dir / args.model, device="cpu",
                         custom_objects={"learning_rate": lr, "lr_schedule": lambda _: lr})
        policy = lambda o: int(model.predict(o, deterministic=True)[0])  # noqa: E731
    elif args.policy == "random":
        policy = RandomPolicy(0)
    else:
        policy = RulePolicy({"rule": "rule", "dim": "dim", "bright": "bright"}[args.policy])

    env = RudolphEnv(render_mode="rgb_array", memory=memory, overrides=overrides) if config is None \
        else RudolphEnv(render_mode="rgb_array", memory=memory, config=config)
    obs, info = env.reset(seed=args.night)
    # The environment defaults to the report-quality 1280x540 renderer. Allow a smaller
    # canvas for interactive checks without changing the environment or policy.
    from rudolph.render import Renderer
    env._renderer = Renderer(env, width_px=args.width, height_px=args.height)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    frames, t, done = [], 0, False
    print(f"rendering night {args.night} at {args.width}x{args.height}, "
          f"one frame every {args.every} steps ...", flush=True)
    if args.frame is None:
        frames.append(env.render())
    while not done:
        obs, r, term, trunc, info = env.step(policy(obs))
        done = term or trunc
        t += 1
        if args.progress_every and t % args.progress_every == 0:
            print(f"  step {t}/{env.cfg.dawn_steps}, frames {len(frames)}, "
                  f"delivered {info['deliveries']}/10", flush=True)
        if args.frame is not None:
            if t == args.frame or (args.frame == -1 and done):
                imageio.imwrite(out, env.render())
                print("saved", out)
                return
            continue
        if t % args.every == 0 or r != 0 or done:
            frames.append(env.render())
    for _ in range(args.fps * 3):  # hold the result card for three seconds
        frames.append(frames[-1])
    print(f"encoding {len(frames)} frames to {out} ...", flush=True)
    if out.suffix == ".gif":
        # Save through Pillow directly so every viewer receives explicit GIF
        # frame-delay metadata (ImageIO can omit it with some Pillow versions).
        from PIL import Image
        gif_frames = [Image.fromarray(frame) for frame in frames]
        gif_delay_ms = max(10, round(1000 / args.fps / 10) * 10)
        gif_frames[0].save(
            out, save_all=True, append_images=gif_frames[1:],
            duration=gif_delay_ms, loop=0, disposal=2,
        )
    else:
        imageio.mimsave(out, frames, fps=args.fps, quality=8, macro_block_size=1)
    print(f"saved {out}: {len(frames)} frames, delivered {info['deliveries']}/10, "
          f"crashed={info['crashed']}")


if __name__ == "__main__":
    main()
