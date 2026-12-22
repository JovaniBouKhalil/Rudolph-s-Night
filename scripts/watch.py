"""Live viewer: watch a policy fly Rudolph's Night in real time (pygame window).

Usage (from the rudolph-rl folder):
  .venv\\Scripts\\python scripts/watch.py                       # final DQN agent (memory, seed 2)
  .venv\\Scripts\\python scripts/watch.py --policy rule         # hand-written rule
  .venv\\Scripts\\python scripts/watch.py --run dqn_nomemory_v3_crash20 --seed 0
  .venv\\Scripts\\python scripts/watch.py --night 1000005       # a specific test night

Keys:  SPACE pause / resume    RIGHT one step (while paused)    UP / DOWN speed
       N next night    R restart this night    F fog on/off    ESC quit

The bottom panel shows the agent's Q-values for the 12 actions in the current state
(rows: Climb / Level / Dive; columns: nose Dim / Bright, Hold / Throw). The chosen action
is outlined in gold. For the hand-written rule only the chosen action is shown.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rudolph import RudolphEnv, decode_action  # noqa: E402
from rudolph.baselines import RandomPolicy, RulePolicy  # noqa: E402
from rudolph.render import VIEW_AHEAD, VIEW_BACK, ellipse_pts, reindeer_shapes, sleigh_shapes  # noqa: E402

W, H, PANEL = 1280, 540, 175
GOLD = (232, 184, 74)
INK = (11, 9, 18)
NOSE_RED = (255, 42, 42)
SPEEDS = [2, 5, 10, 20, 40, 80, 160]  # environment steps per second


def load_policy(args):
    """Returns (policy(obs) -> action, q_values(obs) -> array or None, env, label)."""
    if args.policy == "dqn":
        import torch
        from stable_baselines3 import DQN
        run_dir = ROOT / "runs" / args.run / f"seed{args.seed}"
        cfg = json.loads((run_dir / "config.json").read_text())
        model = DQN.load(run_dir / args.model, device="cpu")
        env = RudolphEnv(memory=cfg["memory"], config=RudolphEnv.config_from_dict(cfg["env"]))

        def q_values(obs):
            with torch.no_grad():
                return model.q_net(torch.as_tensor(obs[None], dtype=torch.float32)).numpy()[0]

        def policy(obs):
            return int(np.argmax(q_values(obs)))

        mem = "memory" if cfg["memory"] else "no memory"
        return policy, q_values, env, f"DQN ({mem}, {args.run}, seed {args.seed})"
    env = RudolphEnv(memory=not args.no_memory, overrides={"rewards.crash": -20})
    if args.policy == "random":
        return RandomPolicy(0), None, env, "Random"
    pol = RulePolicy({"rule": "rule", "dim": "dim", "bright": "bright"}[args.policy])
    name = {"rule": "Rule (hand-written)", "dim": "Always Dim", "bright": "Always Bright"}[args.policy]
    return pol, None, env, name


class Viewer:
    def __init__(self, env, policy, q_values, label, night, steps_per_s):
        import pygame
        self.pg = pygame
        pygame.init()
        pygame.display.set_caption("Rudolph's Night — live")
        self.screen = pygame.display.set_mode((W, H + PANEL))
        self.font = pygame.font.SysFont("segoeui,arial", 15)
        self.font_b = pygame.font.SysFont("segoeui,arial", 15, bold=True)
        self.font_big = pygame.font.SysFont("segoeui,arial", 30, bold=True)
        self.font_q = pygame.font.SysFont("consolas,couriernew", 14)
        self.clock = pygame.time.Clock()
        self.env, self.policy, self.q_values, self.label = env, policy, q_values, label
        self.speed_i = min(range(len(SPEEDS)), key=lambda i: abs(SPEEDS[i] - steps_per_s))
        self.show_fog = True
        self.paused = False
        rng = np.random.default_rng(7)
        self.stars = np.c_[rng.uniform(0, W, 150), rng.uniform(0, H * 0.7, 150),
                           rng.uniform(0.6, 1.8, 150), rng.uniform(0, 6.3, 150)]
        self.sky = [self._gradient((7, 11, 38), (28, 41, 102)),
                    self._gradient((7, 11, 38), (158, 102, 115))]
        self.moon = self._glow_surface(70, (255, 246, 216), 0.18)
        self.reset(night)

    # ------------------------------------------------------------ setup helpers
    def _gradient(self, top, bottom):
        surf = self.pg.Surface((1, H))
        for yy in range(H):
            a = yy / (H - 1)
            surf.set_at((0, yy), [int(t + (b - t) * a) for t, b in zip(top, bottom)])
        return self.pg.transform.scale(surf, (W, H))

    def _glow_surface(self, r, color, peak):
        size = 2 * r
        yy, xx = np.mgrid[0:size, 0:size]
        d = np.hypot(xx - r + 0.5, yy - r + 0.5) / r
        alpha = (np.clip(1 - d, 0, 1) ** 2 * 255 * peak).astype(np.uint8)
        return self._rgba_surface(np.full((size, size, 3), color, np.uint8), alpha)

    def _rgba_surface(self, rgb, alpha):
        h, w = alpha.shape
        arr = np.dstack([rgb, alpha]).astype(np.uint8)
        surf = self.pg.image.frombuffer(arr.tobytes(), (w, h), "RGBA")
        return surf.convert_alpha()

    def reset(self, night):
        self.night = night
        self.obs, _ = self.env.reset(seed=night)
        self.prev = (self.env.x, self.env.y)
        self.ret, self.done, self.acc = 0.0, False, 0.0
        self.action = None
        self.info = {}
        self.last_cam = None
        self.q = self.q_values(self.obs) if self.q_values else None
        self.gifts, self.sparkles, self.smoke = [], [], []
        rng = np.random.default_rng(night)
        self.snow = np.c_[rng.uniform(0, 1, 260), rng.uniform(0, 1, 260), rng.uniform(0.6, 1.8, 260)]
        self.streaks = np.c_[rng.uniform(0, 1, 170), rng.uniform(0.05, 1, 170)]
        c = self.env.cfg
        n_far = int((c.route_len + 200) / 4)
        self.far = np.c_[np.linspace(-100, c.route_len + 100, n_far) + rng.uniform(-1, 1, n_far),
                         rng.uniform(0.04, 0.11, n_far), rng.uniform(1.2, 2.2, n_far),
                         rng.uniform(0, 1, n_far) < 0.5]

    # ------------------------------------------------------------ simulation
    def step(self):
        if self.done:
            return
        env = self.env
        self.prev = (env.x, env.y)
        self.action = self.policy(self.obs)
        self.obs, r, term, trunc, self.info = env.step(self.action)
        self.ret += r
        self.done = term or trunc
        self.q = self.q_values(self.obs) if self.q_values else None
        if env.last_drop is not None:
            dxp, dyp, ok = env.last_drop
            near = np.abs(env.house_x - dxp) <= env.cfg.house_half_width
            target = float(env.roofs[near].max()) if near.any() else env.cfg.ground
            self.gifts.append([dxp, dyp - 0.03, 0.0, target, ok])
        alive = []
        for g in self.gifts:
            g[2] += 0.006
            g[1] -= g[2]
            if g[1] <= g[3]:
                if g[4]:
                    self.sparkles.append([g[0], g[3] + 0.03, 0])
                    self.smoke.append([g[0], g[3] + 0.04, 0])
                continue
            alive.append(g)
        self.gifts = alive
        self.sparkles = [[x, y, a + 1] for x, y, a in self.sparkles if a < 14]
        self.smoke = [[x, y + 0.004, a + 1] for x, y, a in self.smoke if a < 45]

    # ------------------------------------------------------------ drawing helpers
    def wx(self, x):
        return (x - self.cam) / (VIEW_BACK + VIEW_AHEAD) * W

    def wy(self, y):
        return H - y * H

    def place(self, pts, x0, y0, scale):
        p = np.asarray(pts, dtype=float) * scale
        return [(self.wx(x0) + px, self.wy(y0) - py) for px, py in p]

    def silhouette(self, shapes, x0, y0, scale):
        draw = self.pg.draw
        for col, extra in [(GOLD, 3), (INK, 0)]:
            for sh in shapes:
                pts = self.place(sh[1], x0, y0, scale)
                if sh[0] == "poly":
                    draw.polygon(self.screen, col, pts, 0)
                    if extra:
                        draw.polygon(self.screen, col, pts, extra)
                else:
                    w = max(1, int(round(sh[2] * scale * 1.1 + extra)))
                    draw.lines(self.screen, col, False, pts, w)
                    for p in pts:
                        draw.circle(self.screen, col, p, w / 2)

    # ------------------------------------------------------------ frame
    def draw(self, frac):
        pg, env, c, scr = self.pg, self.env, self.env.cfg, self.screen
        sx = self.prev[0] + (env.x - self.prev[0]) * frac
        sy = self.prev[1] + (env.y - self.prev[1]) * frac
        self.cam = sx - VIEW_BACK
        span = VIEW_BACK + VIEW_AHEAD
        cam_dx = 0.0 if self.last_cam is None else self.cam - self.last_cam
        self.last_cam = self.cam
        # how many environment steps one frame represents (for wind-driven particles)
        spf = 0.0 if (self.paused or self.done) else SPEEDS[self.speed_i] / 60
        progress = env.t / c.dawn_steps
        warm = float(np.clip((progress - 0.55) / 0.45, 0, 1) ** 1.5)

        # sky, stars, moon
        scr.blit(self.sky[0], (0, 0))
        if warm > 0:
            self.sky[1].set_alpha(int(255 * warm))
            scr.blit(self.sky[1], (0, 0))
        t = pg.time.get_ticks() / 1000
        for x, y, s, ph in self.stars:
            a = (0.55 + 0.45 * math.sin(ph + 2 * t)) * (1 - 0.8 * warm)
            col = int(140 + 115 * a)
            pg.draw.circle(scr, (col, col, col), (x, y), s)
        scr.blit(self.moon, (W * 0.86 - 70, H * 0.16 - 70))
        pg.draw.circle(scr, (255, 243, 207), (W * 0.86, H * 0.16), 17)

        # distant town (parallax)
        for fx, fh, fw, lit in self.far:
            px = (fx - 0.5 * self.cam) / span * W   # moves at half speed: parallax
            if -60 < px < W + 60:
                k = W / span
                pts = [(px - fw * k, H), (px - fw * k, self.wy(fh)), (px, self.wy(fh + 0.035)),
                       (px + fw * k, self.wy(fh)), (px + fw * k, H)]
                pg.draw.polygon(scr, (26, 31, 72), pts)
                if lit:
                    pg.draw.rect(scr, (150, 125, 70), (px - 3, self.wy(fh * 0.45) - 5, 6, 5))

        # wind streaks: short lines along the local wind, coloured by speed
        xs = self.cam + self.streaks[:, 0] * span
        u, v = env.wind(xs, self.streaks[:, 1], env.t)
        speed = np.hypot(u, v * 20)
        for (fx, fy), uu, vv, sp in zip(self.streaks, u, v, speed):
            x0p, y0p = fx * W, self.wy(fy)
            k = np.clip(sp / 0.6, 0, 1)
            col = (int(60 + 130 * k), int(90 + 120 * k), int(170 + 85 * k))
            pg.draw.line(scr, col, (x0p, y0p), (x0p + uu * 90, y0p - vv * H * 4.5), 2)
        self.streaks[:, 0] += (u * spf * 1.5 - cam_dx) / span
        self.streaks[:, 1] += v * spf * 1.5
        self.streaks[:, 0] %= 1.0
        self.streaks[:, 1] = np.where((self.streaks[:, 1] < 0.03) | (self.streaks[:, 1] > 1),
                                      np.random.uniform(0.05, 1, len(self.streaks)),
                                      self.streaks[:, 1])

        # ground and houses
        pg.draw.rect(scr, (223, 232, 255), (0, self.wy(c.ground + 0.012), W, H))
        for i, (hx, h) in enumerate(zip(env.house_x, env.roofs)):
            if -80 < self.wx(hx) < W + 80:
                self.house(hx, h, bool(env.delivered[i]), i)

        # smoke and sparkles from delivered chimneys
        for x, y, a in self.smoke:
            s = pg.Surface((60, 60), pg.SRCALPHA)
            pg.draw.circle(s, (201, 211, 238, int(max(0, 90 - 2 * a))), (30, 30), 6 + a * 0.5)
            scr.blit(s, (self.wx(x + 0.02 * a) - 30, self.wy(y) - 30))
        for x, y, a in self.sparkles:
            for k in range(8):
                ang = k * math.pi / 4
                rr = 5 + 2.4 * a
                pg.draw.circle(scr, (255, 226, 122), (self.wx(x) + math.cos(ang) * rr,
                                                       self.wy(y) - math.sin(ang) * rr),
                               max(1, 4 - a * 0.25))

        # team geometry
        S_SLEIGH, S_DEER = 1.6, 1.45
        phase = 0.35 * (env.t - 1 + frac)
        ry = sy + 0.02
        deer = [(sx + 6.0 + 5.0 * k, ry + 0.006 * math.sin(phase + 0.7 * k)) for k in range(3)]
        nose_off = reindeer_shapes(0.0)[1] * S_DEER
        nose = (self.wx(deer[-1][0]) + nose_off[0], self.wy(deer[-1][1]) - nose_off[1])

        # fog with Rudolph's pool of light
        if self.show_fog:
            self.fog_layer(nose)

        # snow carried by the wind
        fx = self.cam + self.snow[:, 0] * span
        u, v = env.wind(fx, self.snow[:, 1], env.t)
        self.snow[:, 0] += (u * spf - cam_dx) / span
        self.snow[:, 1] += v * spf - 0.004 * spf * self.snow[:, 2]
        self.snow[:, :2] %= 1.0
        for x, y, s in self.snow:
            pg.draw.circle(scr, (235, 240, 255), (x * W, self.wy(y)), s)

        # the agent's belief about the next chimney (flying on memory)
        if env.mem_known and not env.visible and env.target is not None:
            bx = self.wx(env.x + env.mem_dx)
            y_top, y_bot = self.wy(env.mem_roof + 0.16), self.wy(env.mem_roof + 0.02)
            yy = y_top
            while yy < y_bot:
                pg.draw.line(scr, GOLD, (bx, yy), (bx, min(yy + 5, y_bot)), 2)
                yy += 9
            lab = self.font_big.render("?", True, GOLD)
            scr.blit(lab, (bx - lab.get_width() / 2, y_top - 36))

        # falling gifts
        for gx, gy, _, _, _ in self.gifts:
            r = pg.Rect(0, 0, 12, 12)
            r.center = (self.wx(gx), self.wy(gy))
            pg.draw.rect(scr, (200, 40, 60), r)
            pg.draw.rect(scr, GOLD, r, 2)
            pg.draw.line(scr, GOLD, (r.centerx, r.top), (r.centerx, r.bottom), 2)

        # reins, sleigh, reindeer, nose
        pts = [self.place([(-3, 13)], sx, sy, S_SLEIGH)[0]]
        pts += [self.place([(14, 4)], dx, dy, S_DEER)[0] for dx, dy in deer]
        pg.draw.lines(scr, GOLD, False, pts, 2)
        self.silhouette(sleigh_shapes(), sx, sy, S_SLEIGH)
        for k, (dx, dy) in enumerate(deer):
            shapes, _ = reindeer_shapes(phase + 1.3 * k)
            self.silhouette(shapes, dx, dy, S_DEER)
        if env.nose:
            glow = pg.Surface((80, 80), pg.SRCALPHA)
            for rr, a in [(34, 50), (22, 90), (12, 160)]:
                pg.draw.circle(glow, (*NOSE_RED, a), (40, 40), rr)
            scr.blit(glow, (nose[0] - 40, nose[1] - 40))
        pg.draw.circle(scr, NOSE_RED if env.nose else (110, 26, 26), nose, 6)

        self.hud()
        self.panel()
        if self.done:
            self.banner()

    def fog_layer(self, nose):
        pg, env, c = self.pg, self.env, self.env.cfg
        gw, gh = 160, 68
        span = VIEW_BACK + VIEW_AHEAD
        FX, FY = np.meshgrid(self.cam + (np.arange(gw) + 0.5) / gw * span,
                             1 - (np.arange(gh) + 0.5) / gh)
        F = env.fog(FX, FY)
        PX, PY = (np.arange(gw) + 0.5) / gw * W, (np.arange(gh) + 0.5) / gh * H
        dpx = np.hypot(PX[None, :] - nose[0], PY[:, None] - nose[1])
        radius = 210.0 if env.nose else 70.0
        u = np.clip((dpx / radius - 0.75) / 0.4, 0.0, 1.0)
        light = 1.0 - u * u * (3 - 2 * u)
        core = np.exp(-(dpx / (0.45 * radius)) ** 2)
        tt = 0.04 * env.t
        tex = (np.sin(0.55 * FX + 7.0 * FY + tt) + np.sin(0.23 * FX - 11.0 * FY - 1.3 * tt)
               + 0.6 * np.sin(1.1 * FX + 3.0 * FY + 2.1 * tt)) / 5.2 + 0.5
        dens = np.clip((F - 0.15) / 0.6, 0.0, 1.0)
        thick_s = np.clip((F - c.fog_dim_threshold + 0.08) / 0.16, 0.0, 1.0)
        alpha = np.clip(dens * (0.70 + 0.30 * tex) * (0.40 + 0.60 * thick_s) * 1.15, 0, 0.95)
        alpha *= 1 - (0.97 if env.nose else 0.6) * light
        shade = 0.30 + 0.16 * tex
        rgb = np.dstack([shade, shade * 1.02, shade * 1.12]) * 255
        # red light mixed into the fog layer
        g = (0.16 * light + 0.30 * core) if env.nose else 0.15 * core
        a_tot = alpha + g * (1 - alpha)
        rgb = (rgb * alpha[..., None] + np.array([255, 77, 56]) * (g * (1 - alpha))[..., None]) \
            / np.maximum(a_tot, 1e-6)[..., None]
        surf = self._rgba_surface(np.clip(rgb, 0, 255), np.clip(a_tot * 255, 0, 255))
        self.screen.blit(pg.transform.smoothscale(surf, (W, H)), (0, 0))

    def house(self, hx, h, done, i):
        pg, c, scr = self.pg, self.env.cfg, self.screen
        w = c.house_half_width
        wall = h - 0.05
        left, right = self.wx(hx - w), self.wx(hx + w)
        pg.draw.rect(scr, (20, 16, 38), (left, self.wy(wall), right - left, self.wy(0) - self.wy(wall)))
        pg.draw.rect(scr, GOLD, (left, self.wy(wall), right - left, self.wy(0) - self.wy(wall)), 1)
        roof = [(self.wx(hx - w - 0.6), self.wy(wall)), (self.wx(hx), self.wy(h + 0.015)),
                (self.wx(hx + w + 0.6), self.wy(wall))]
        pg.draw.polygon(scr, (232, 238, 255), roof)
        pg.draw.polygon(scr, GOLD, roof, 1)
        cw = c.chimney_half_width
        ch = pg.Rect(self.wx(hx - cw), self.wy(h + 0.03), self.wx(hx + cw) - self.wx(hx - cw),
                     self.wy(h - 0.02) - self.wy(h + 0.03))
        if done:
            glow = pg.Surface((70, 70), pg.SRCALPHA)
            pg.draw.circle(glow, (255, 211, 77, 50), (35, 35), 32)
            pg.draw.circle(glow, (255, 211, 77, 90), (35, 35), 18)
            self.screen.blit(glow, (ch.centerx - 35, ch.top - 30))
        pg.draw.rect(scr, (255, 211, 77) if done else (42, 37, 71), ch)
        pg.draw.rect(scr, GOLD, ch, 1)
        rng = np.random.default_rng(i)
        for wx_ in (-w * 0.55, w * 0.35):
            lit = rng.uniform() < 0.7
            pg.draw.rect(scr, (255, 207, 107) if lit else (42, 37, 71),
                         (self.wx(hx + wx_), self.wy(wall * 0.45 + 0.04), 14, 0.04 * H * 0.8))

    def hud(self):
        pg, env, c, scr = self.pg, self.env, self.env.cfg, self.screen
        box = pg.Surface((360, 78), pg.SRCALPHA)
        box.fill((5, 7, 26, 190))
        scr.blit(box, (12, 12))
        pg.draw.rect(scr, GOLD, (12, 12, 360, 78), 1)
        scr.blit(self.font_b.render("NOSE", True, (255, 255, 255)), (24, 22))
        pg.draw.rect(scr, (255, 255, 255), (80, 25, 150, 14), 1)
        pg.draw.rect(scr, NOSE_RED if env.nose else (168, 50, 50), (81, 26, 148 * env.battery, 12))
        state = "BRIGHT" if env.nose else "dim"
        scr.blit(self.font.render(f"{env.battery:.0%}  {state}", True, (255, 255, 255)), (240, 21))
        scr.blit(self.font_b.render("GIFTS", True, (255, 255, 255)), (24, 55))
        for k in range(c.n_gifts):
            r = (80 + k * 13, 58, 10, 12)
            if k < env.gifts:
                pg.draw.rect(scr, (200, 40, 60), r)
            pg.draw.rect(scr, GOLD if k < env.gifts else (85, 90, 122), r, 1)
        scr.blit(self.font_b.render(f"{int(env.delivered.sum())}/{c.n_houses} delivered", True,
                                    (255, 211, 77)), (245, 54))
        # night -> dawn bar
        x0, x1, y = 760, 1040, 26
        pg.draw.line(scr, (200, 200, 210), (x0, y), (x1, y), 2)
        p = min(1.0, env.t / c.dawn_steps)
        pg.draw.circle(scr, (255, 179, 92), (x0 + p * (x1 - x0), y), 7)
        scr.blit(self.font.render("night", True, (255, 255, 255)), (x0 - 48, y - 10))
        scr.blit(self.font.render("dawn", True, (255, 179, 92)), (x1 + 10, y - 10))

    def panel(self):
        pg, env, scr = self.pg, self.env, self.screen
        top = H
        pg.draw.rect(scr, (14, 16, 32), (0, top, W, PANEL))
        pg.draw.line(scr, GOLD, (0, top), (W, top), 1)
        info = getattr(self, "info", {}) or {}
        lines = [
            (self.label, True),
            (f"Test night {self.night}    step {env.t}/{env.cfg.dawn_steps}", False),
            (f"Return {self.ret:6.1f}    delivered {info.get('deliveries', 0)}    "
             f"misses {info.get('misses', 0)}", False),
            (f"Speed {SPEEDS[self.speed_i]} steps/s" + ("    PAUSED" if self.paused else ""), False),
            ("SPACE pause  RIGHT step  UP/DOWN speed  N next night  R restart  F fog  ESC quit", False),
        ]
        for k, (txt, bold) in enumerate(lines):
            col = (255, 211, 77) if bold else ((150, 156, 190) if k == 4 else (225, 228, 240))
            scr.blit((self.font_b if bold else self.font).render(txt, True, col), (16, top + 10 + k * 26))

        # Q-value grid: rows = vertical move, columns = nose x throw
        gx, gy, cw, chh = 700, top + 30, 132, 34
        heads = ["Dim", "Dim+Throw", "Bright", "Bright+Throw"]
        title = ("Q-values in this state  (gold = the action the agent picks)" if self.q is not None
                 else "Last action")
        scr.blit(self.font_b.render(title, True, (255, 211, 77)), (gx - 82, top + 6))
        for j, hname in enumerate(heads):
            lab = self.font.render(hname, True, (180, 186, 215))
            scr.blit(lab, (gx + j * cw + cw / 2 - lab.get_width() / 2, gy - 2))
        qmin = float(np.min(self.q)) if self.q is not None else 0
        qmax = float(np.max(self.q)) if self.q is not None else 1
        for i, rname in enumerate(["Climb", "Level", "Dive"]):
            scr.blit(self.font.render(rname, True, (180, 186, 215)), (gx - 58, gy + 22 + i * chh + 8))
            for j in range(4):
                a = i * 4 + j
                rect = pg.Rect(gx + j * cw + 3, gy + 22 + i * chh, cw - 6, chh - 5)
                if self.q is not None:
                    z = (self.q[a] - qmin) / max(qmax - qmin, 1e-6)
                    col = (int(30 + 40 * z), int(40 + 120 * z), int(80 + 110 * z))
                    pg.draw.rect(scr, col, rect, border_radius=4)
                    txt = self.font_q.render(f"{self.q[a]:6.2f}", True, (240, 242, 250))
                    scr.blit(txt, (rect.centerx - txt.get_width() / 2, rect.centery - txt.get_height() / 2))
                else:
                    pg.draw.rect(scr, (34, 38, 66), rect, border_radius=4)
                pick = int(np.argmax(self.q)) if self.q is not None else self.action
                if pick is not None and a == pick:
                    pg.draw.rect(scr, GOLD, rect, 3, border_radius=4)

    def banner(self):
        pg, env, scr = self.pg, self.env, self.screen
        info = self.info
        if info.get("crashed"):
            msg = f"CRASH!  {info['deliveries']}/10 delivered"
        elif env.t >= env.cfg.dawn_steps:
            msg = f"Dawn.  {info['deliveries']}/10 delivered"
        else:
            msg = f"Route finished!  {info['deliveries']}/10 delivered"
        box = pg.Surface((560, 90), pg.SRCALPHA)
        box.fill((5, 7, 26, 210))
        scr.blit(box, (W / 2 - 280, H / 2 - 45))
        pg.draw.rect(scr, GOLD, (W / 2 - 280, H / 2 - 45, 560, 90), 2)
        a = self.font_big.render(msg, True, (255, 211, 77))
        b = self.font.render("N: next night     R: watch again     ESC: quit", True, (225, 228, 240))
        scr.blit(a, (W / 2 - a.get_width() / 2, H / 2 - 36))
        scr.blit(b, (W / 2 - b.get_width() / 2, H / 2 + 12))

    # ------------------------------------------------------------ main loop
    def run(self, screenshot=None, screenshot_step=None):
        pg = self.pg
        self.paused = False
        fps = 60
        while True:
            for e in pg.event.get():
                if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
                    pg.quit()
                    return
                if e.type == pg.KEYDOWN:
                    if e.key == pg.K_SPACE:
                        self.paused = not self.paused
                    elif e.key == pg.K_RIGHT and self.paused:
                        self.step()
                    elif e.key == pg.K_UP:
                        self.speed_i = min(self.speed_i + 1, len(SPEEDS) - 1)
                    elif e.key == pg.K_DOWN:
                        self.speed_i = max(self.speed_i - 1, 0)
                    elif e.key == pg.K_n:
                        self.reset(self.night + 1)
                    elif e.key == pg.K_r:
                        self.reset(self.night)
                    elif e.key == pg.K_f:
                        self.show_fog = not self.show_fog
            if not self.paused and not self.done:
                self.acc += SPEEDS[self.speed_i] / fps
                while self.acc >= 1 and not self.done:
                    self.step()
                    self.acc -= 1
            frac = 1.0 if (self.paused or self.done) else min(self.acc, 1.0)
            self.draw(frac)
            pg.display.flip()
            if screenshot and (self.env.t >= screenshot_step or self.done):
                pg.image.save(self.screen, screenshot)
                pg.quit()
                return
            self.clock.tick(fps)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", default="dqn", choices=["dqn", "rule", "dim", "bright", "random"])
    p.add_argument("--run", default="dqn_memory_v3_crash20")
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--model", default="final_model")
    p.add_argument("--night", type=int, default=1_000_021)
    p.add_argument("--speed", type=int, default=20, help="environment steps per second")
    p.add_argument("--no-memory", action="store_true", help="for baselines without memory")
    p.add_argument("--screenshot", default=None, help=argparse.SUPPRESS)
    p.add_argument("--screenshot-step", type=int, default=60, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.screenshot:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    policy, q_values, env, label = load_policy(args)
    viewer = Viewer(env, policy, q_values, label, args.night, args.speed)
    viewer.run(args.screenshot, args.screenshot_step)


if __name__ == "__main__":
    main()
