"""Interactive viewer for trained Rudolph DQN agents.

This is an evaluation/demo tool. It loads an already-trained checkpoint and runs a
deterministic greedy policy; it never trains or modifies a model.

Controls
--------
Space       pause/resume
Right       advance one environment step while paused
Up/Down     increase/decrease playback speed
R           restart the current night
N           advance to the next night seed
F           toggle fog visually (the agent's observation is unchanged)
Escape      quit
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rudolph import ACTION_NAMES, RudolphEnv  # noqa: E402


RUNS = {
    "Memory": "dqn_memory_v3_crash20",
    "No memory": "dqn_nomemory_v3_crash20",
}
CHECKPOINTS = {"Final": "final_model", "Best": "best_model"}


def load_agent(variant: str, seed: int, checkpoint: str):
    """Load a checkpoint and the exact environment configuration used to train it."""
    from stable_baselines3 import DQN

    run_name = RUNS[variant]
    run_dir = ROOT / "runs" / run_name / f"seed{seed}"
    config_path = run_dir / "config.json"
    model_path = run_dir / CHECKPOINTS[checkpoint]
    if not config_path.exists():
        raise FileNotFoundError(f"missing saved configuration: {config_path}")
    if not model_path.with_suffix(".zip").exists() and not model_path.exists():
        raise FileNotFoundError(f"missing saved model: {model_path}.zip")

    saved = json.loads(config_path.read_text(encoding="utf8"))
    expected_memory = variant == "Memory"
    if bool(saved["memory"]) != expected_memory:
        raise ValueError(
            f"{run_name}/seed{seed} has memory={saved['memory']}; "
            f"it is incompatible with the selected {variant!r} variant"
        )
    lr = float(saved["dqn"]["learning_rate"])
    model = DQN.load(
        model_path,
        device="cpu",
        custom_objects={"learning_rate": lr, "lr_schedule": lambda _: lr},
    )
    config = RudolphEnv.config_from_dict(saved["env"])
    return model, config, saved, run_name


def q_values(model, obs: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        tensor = torch.as_tensor(obs[None], dtype=torch.float32)
        return model.q_net(tensor)[0].cpu().numpy()


class ViewerApp:
    BG = "#080d22"
    PANEL = "#111831"
    PANEL_2 = "#182344"
    TEXT = "#edf3ff"
    MUTED = "#a8b3cc"
    GOLD = "#f1c84b"
    CYAN = "#64d8ff"
    RED = "#ff6576"

    def __init__(self, root, defaults):
        import tkinter as tk
        from tkinter import ttk

        self.tk, self.ttk, self.root = tk, ttk, root
        self.root.title("Rudolph RL — Interactive DQN Viewer")
        self.root.configure(bg=self.BG)
        self.root.minsize(900, 650)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.model = self.env = self.obs = self.info = None
        self.run_name = ""
        self.variant = ""
        self.training_seed = 0
        self.checkpoint = ""
        self.night_seed = defaults.night
        self.total_return = 0.0
        self.done = False
        self.paused = False
        self.visual_fog = True
        self.after_id = None
        # Matplotlib frame composition is much slower than an environment step. Higher
        # speeds therefore advance several policy steps between displayed frames.
        self.speed_index = 2
        self.speed_names = ["1 step/frame", "2 steps/frame", "5 steps/frame",
                            "10 steps/frame", "20 steps/frame"]
        self.speed_steps = [1, 2, 5, 10, 20]
        self.speed_delays = [300, 180, 60, 20, 1]
        self.mode = "select"
        self.photo = None
        self.q_labels = []

        style = ttk.Style()
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("TFrame", background=self.BG)
        style.configure("TLabel", background=self.BG, foreground=self.TEXT, font=("Segoe UI", 11))
        style.configure("Title.TLabel", font=("Segoe UI Semibold", 24), foreground=self.GOLD)
        style.configure("Sub.TLabel", foreground=self.MUTED)
        style.configure("TButton", font=("Segoe UI Semibold", 10), padding=(12, 7))
        style.configure("TCombobox", padding=5)

        self.variant_var = tk.StringVar(value=defaults.variant)
        self.seed_var = tk.StringVar(value=str(defaults.seed))
        self.checkpoint_var = tk.StringVar(value=defaults.checkpoint)
        self.night_var = tk.StringVar(value=str(defaults.night))
        self.selection_status = tk.StringVar(value="")
        self.show_selection()

    def clear_root(self):
        self.cancel_tick()
        for child in self.root.winfo_children():
            child.destroy()

    def show_selection(self):
        self.mode = "select"
        self.clear_root()
        outer = self.ttk.Frame(self.root, padding=36)
        outer.pack(fill="both", expand=True)
        card = self.tk.Frame(outer, bg=self.PANEL, padx=36, pady=30,
                             highlightthickness=1, highlightbackground="#34436d")
        card.place(relx=0.5, rely=0.48, anchor="center", width=610, height=500)

        self.tk.Label(card, text="RUDOLPH RL", bg=self.PANEL, fg=self.GOLD,
                      font=("Segoe UI Semibold", 25)).pack(pady=(0, 4))
        self.tk.Label(card, text="Interactive trained-agent viewer", bg=self.PANEL,
                      fg=self.MUTED, font=("Segoe UI", 11)).pack(pady=(0, 25))

        form = self.tk.Frame(card, bg=self.PANEL)
        form.pack(fill="x")
        fields = [
            ("Agent variant", self.variant_var, tuple(RUNS)),
            ("Training seed", self.seed_var, tuple(str(i) for i in range(5))),
            ("Checkpoint", self.checkpoint_var, tuple(CHECKPOINTS)),
        ]
        for row, (label, variable, values) in enumerate(fields):
            self.tk.Label(form, text=label, bg=self.PANEL, fg=self.TEXT,
                          font=("Segoe UI Semibold", 10)).grid(row=row, column=0, sticky="w", pady=8)
            box = self.ttk.Combobox(form, textvariable=variable, values=values,
                                    state="readonly", width=28)
            box.grid(row=row, column=1, sticky="ew", padx=(22, 0), pady=8)

        self.tk.Label(form, text="Night seed", bg=self.PANEL, fg=self.TEXT,
                      font=("Segoe UI Semibold", 10)).grid(row=3, column=0, sticky="w", pady=8)
        self.ttk.Entry(form, textvariable=self.night_var, width=31).grid(
            row=3, column=1, sticky="ew", padx=(22, 0), pady=8
        )
        form.columnconfigure(1, weight=1)

        self.tk.Label(
            card,
            text="The selected model determines the matching memory setting automatically.",
            bg=self.PANEL, fg=self.MUTED, font=("Segoe UI", 9), wraplength=500,
        ).pack(pady=(18, 8))
        self.tk.Label(card, textvariable=self.selection_status, bg=self.PANEL,
                      fg=self.RED, font=("Segoe UI", 9), wraplength=500).pack()
        self.ttk.Button(card, text="Load trained agent", command=self.begin_loading).pack(pady=(18, 0))

    def begin_loading(self):
        try:
            night = int(self.night_var.get())
            if night < 0:
                raise ValueError
        except ValueError:
            self.selection_status.set("Night seed must be a non-negative integer.")
            return
        self.selection_status.set("Loading checkpoint …")
        self.root.update_idletasks()
        self.root.after(20, self.load_selected)

    def load_selected(self):
        try:
            variant = self.variant_var.get()
            seed = int(self.seed_var.get())
            checkpoint = self.checkpoint_var.get()
            model, config, saved, run_name = load_agent(variant, seed, checkpoint)
            if self.env is not None:
                self.env.close()
            self.model = model
            self.variant, self.training_seed = variant, seed
            self.checkpoint, self.run_name = checkpoint, run_name
            self.night_seed = int(self.night_var.get())
            self.env = RudolphEnv(render_mode="rgb_array", memory=bool(saved["memory"]), config=config)
            self.build_viewer()
            self.reset_night()
        except Exception as exc:  # show a useful GUI error instead of closing the viewer
            self.selection_status.set(f"Could not load agent: {exc}")

    def build_viewer(self):
        self.mode = "viewer"
        self.clear_root()
        screen_w = max(900, self.root.winfo_screenwidth())
        self.render_width = min(1120, screen_w - 80)
        self.render_height = round(self.render_width * 540 / 1280)
        from rudolph.render import Renderer
        self.env._renderer = Renderer(self.env, self.render_width, self.render_height)

        top = self.tk.Frame(self.root, bg=self.BG, padx=14, pady=8)
        top.pack(fill="x")
        self.title_label = self.tk.Label(top, bg=self.BG, fg=self.GOLD,
                                         font=("Segoe UI Semibold", 12), anchor="w")
        self.title_label.pack(side="left", fill="x", expand=True)
        self.state_label = self.tk.Label(top, bg=self.BG, fg=self.CYAN,
                                         font=("Segoe UI Semibold", 11))
        self.state_label.pack(side="right")

        self.image_label = self.tk.Label(self.root, bg="#030615", bd=0)
        self.image_label.pack(padx=14)

        lower = self.tk.Frame(self.root, bg=self.PANEL, padx=14, pady=10)
        lower.pack(fill="both", expand=True, padx=14, pady=(8, 0))
        left = self.tk.Frame(lower, bg=self.PANEL, width=380)
        left.pack(side="left", fill="y", padx=(0, 18))
        left.pack_propagate(False)
        self.info_label = self.tk.Label(left, bg=self.PANEL, fg=self.TEXT, justify="left",
                                        anchor="nw", font=("Consolas", 10))
        self.info_label.pack(fill="both", expand=True)

        qpanel = self.tk.Frame(lower, bg=self.PANEL)
        qpanel.pack(side="left", fill="both", expand=True)
        self.tk.Label(qpanel, text="Q-values in the current state  •  gold = selected action",
                      bg=self.PANEL, fg=self.GOLD,
                      font=("Segoe UI Semibold", 10)).grid(row=0, column=0, columnspan=5, pady=(0, 8))
        for col, name in enumerate(("Dim", "Dim + Throw", "Bright", "Bright + Throw"), 1):
            self.tk.Label(qpanel, text=name, bg=self.PANEL, fg=self.MUTED,
                          font=("Segoe UI", 9)).grid(row=1, column=col, padx=3, pady=2)
        for row, vert in enumerate(("Climb", "Level", "Dive"), 2):
            self.tk.Label(qpanel, text=vert, bg=self.PANEL, fg=self.TEXT,
                          font=("Segoe UI Semibold", 9), width=7).grid(row=row, column=0, padx=3)
            for col in range(4):
                label = self.tk.Label(qpanel, text="—", bg=self.PANEL_2, fg=self.TEXT,
                                      font=("Consolas", 10), width=12, pady=5,
                                      highlightthickness=1, highlightbackground="#34436d")
                label.grid(row=row, column=col + 1, padx=3, pady=3, sticky="ew")
                self.q_labels.append(label)
        for col in range(1, 5):
            qpanel.columnconfigure(col, weight=1)

        controls = self.tk.Frame(self.root, bg=self.BG, padx=14, pady=9)
        controls.pack(fill="x")
        for text, command in [
            ("Pause / Resume", self.toggle_pause), ("Step", self.single_step),
            ("Restart", self.restart), ("Next night", self.next_night),
            ("Fog", self.toggle_fog), ("Choose model", self.back_to_selection),
            ("Quit", self.close),
        ]:
            self.ttk.Button(controls, text=text, command=command).pack(side="left", padx=(0, 6))
        self.control_hint = self.tk.Label(
            controls, bg=self.BG, fg=self.MUTED, font=("Segoe UI", 9),
            text="SPACE pause   RIGHT step   UP/DOWN speed   R restart   N next   F fog   ESC quit",
        )
        self.control_hint.pack(side="right")

        self.root.bind("<space>", lambda _e: self.toggle_pause())
        self.root.bind("<Right>", lambda _e: self.single_step())
        self.root.bind("<Up>", lambda _e: self.change_speed(1))
        self.root.bind("<Down>", lambda _e: self.change_speed(-1))
        self.root.bind("<Key-r>", lambda _e: self.restart())
        self.root.bind("<Key-R>", lambda _e: self.restart())
        self.root.bind("<Key-n>", lambda _e: self.next_night())
        self.root.bind("<Key-N>", lambda _e: self.next_night())
        self.root.bind("<Key-f>", lambda _e: self.toggle_fog())
        self.root.bind("<Key-F>", lambda _e: self.toggle_fog())
        self.root.bind("<Escape>", lambda _e: self.close())
        self.root.focus_force()

    def reset_night(self):
        self.cancel_tick()
        self.obs, self.info = self.env.reset(seed=self.night_seed)
        self.total_return = 0.0
        self.done = False
        self.paused = False
        self.visual_fog = True
        self.update_display()
        self.schedule_tick()

    def restart(self):
        if self.mode == "viewer":
            self.reset_night()

    def next_night(self):
        if self.mode == "viewer":
            self.night_seed += 1
            self.reset_night()

    def current_q(self):
        q = q_values(self.model, self.obs)
        return q, int(q.argmax())

    def step_once(self):
        if self.done:
            return
        _, action = self.current_q()
        self.obs, reward, terminated, truncated, self.info = self.env.step(action)
        self.total_return += reward
        self.done = bool(terminated or truncated)

    def tick(self):
        self.after_id = None
        if self.mode != "viewer":
            return
        if not self.paused and not self.done:
            for _ in range(self.speed_steps[self.speed_index]):
                self.step_once()
                if self.done:
                    break
            self.update_display()
        self.schedule_tick()

    def schedule_tick(self):
        self.cancel_tick()
        if self.mode == "viewer":
            self.after_id = self.root.after(self.speed_delays[self.speed_index], self.tick)

    def cancel_tick(self):
        if self.after_id is not None:
            try:
                self.root.after_cancel(self.after_id)
            except Exception:
                pass
            self.after_id = None

    def toggle_pause(self):
        if self.mode == "viewer":
            self.paused = not self.paused
            self.update_status()

    def single_step(self):
        if self.mode == "viewer" and self.paused and not self.done:
            self.step_once()
            self.update_display()

    def change_speed(self, delta):
        if self.mode == "viewer":
            self.speed_index = int(np.clip(self.speed_index + delta, 0, len(self.speed_names) - 1))
            self.update_status()

    def toggle_fog(self):
        if self.mode == "viewer":
            self.visual_fog = not self.visual_fog
            self.update_display()

    def render_frame(self):
        if self.visual_fog:
            return self.env.render()
        # Temporarily hide fog only while drawing. Perception was already computed using
        # the real fog, and all values are restored before the next environment step.
        c = self.env.cfg
        base, altitude, banks = c.fog_base, c.fog_altitude, self.env.fog_banks
        try:
            c.fog_base = c.fog_altitude = 0.0
            self.env.fog_banks = [(x, w, 0.0) for x, w, _a in banks]
            return self.env.render()
        finally:
            c.fog_base, c.fog_altitude, self.env.fog_banks = base, altitude, banks

    def update_display(self):
        from PIL import Image, ImageTk

        frame = self.render_frame()
        self.photo = ImageTk.PhotoImage(Image.fromarray(frame))
        self.image_label.configure(image=self.photo)
        q, action = self.current_q()
        for index, label in enumerate(self.q_labels):
            label.configure(
                text=f"{q[index]:.2f}",
                bg="#6f5920" if index == action else self.PANEL_2,
                fg="#fff4b0" if index == action else self.TEXT,
                highlightbackground=self.GOLD if index == action else "#34436d",
                highlightthickness=2 if index == action else 1,
            )
        self.update_status(action)

    def update_status(self, action=None):
        if self.mode != "viewer":
            return
        if action is None and self.obs is not None:
            _, action = self.current_q()
        state = "FINISHED" if self.done else ("PAUSED" if self.paused else "RUNNING")
        fog = "fog visible" if self.visual_fog else "visual fog hidden"
        self.state_label.configure(
            text=f"{state}  •  {self.speed_names[self.speed_index]}  •  {fog}",
            fg=self.RED if self.done else (self.GOLD if self.paused else self.CYAN),
        )
        self.title_label.configure(
            text=f"DQN • {self.variant} • {self.run_name} • training seed {self.training_seed} • "
                 f"{self.checkpoint.lower()} checkpoint"
        )
        action_name = ACTION_NAMES[action] if action is not None else "—"
        self.info_label.configure(text=(
            f"night seed   {self.night_seed}\n"
            f"step         {self.info['t']}/{self.env.cfg.dawn_steps}\n"
            f"return       {self.total_return:.1f}\n"
            f"delivered    {self.info['deliveries']}/{self.env.cfg.n_houses}\n"
            f"misses       {self.info['misses']}\n"
            f"battery      {self.info['battery']:.2f}\n"
            f"altitude     {self.info['y']:.3f}\n"
            f"position     {self.info['x']:.1f}/{self.env.cfg.route_len:.0f}\n"
            f"action       {action_name}\n\n"
            + ("Episode finished — press R to replay or N for the next night."
               if self.done else "The policy is greedy (epsilon = 0).")
        ))

    def back_to_selection(self):
        if self.env is not None:
            self.env.close()
            self.env = None
        self.night_var.set(str(self.night_seed))
        self.show_selection()

    def close(self):
        self.mode = "closed"
        self.cancel_tick()
        if self.env is not None:
            self.env.close()
        self.root.destroy()


def smoke_test(args):
    model, config, saved, run_name = load_agent(args.variant, args.seed, args.checkpoint)
    env = RudolphEnv(render_mode="rgb_array", memory=bool(saved["memory"]), config=config)
    obs, info = env.reset(seed=args.night)
    for _ in range(5):
        q = q_values(model, obs)
        obs, _reward, term, trunc, info = env.step(int(q.argmax()))
        if term or trunc:
            break
    from rudolph.render import Renderer
    env._renderer = Renderer(env, 640, 270)
    frame = env.render()
    env.close()
    print(
        f"viewer smoke test passed: {run_name}, {args.variant}, seed {args.seed}, "
        f"night {args.night}, frame {frame.shape}, step {info['t']}"
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=tuple(RUNS), default="Memory")
    parser.add_argument("--seed", type=int, choices=range(5), default=2)
    parser.add_argument("--checkpoint", choices=tuple(CHECKPOINTS), default="Final")
    parser.add_argument("--night", type=int, default=1_000_021)
    parser.add_argument("--smoke-test", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.smoke_test:
        smoke_test(args)
        return
    import tkinter as tk
    root = tk.Tk()
    ViewerApp(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
