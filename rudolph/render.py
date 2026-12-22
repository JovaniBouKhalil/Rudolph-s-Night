"""Renderer for Rudolph's Night: vector sprites drawn with matplotlib.

Style: black silhouettes with gold outlines on a blue night sky, glowing wind streamlines,
fog banks, snowflakes carried by the simulated wind, and Rudolph's red nose.

Sprites are defined in pixel units (x right, y up) and placed in world coordinates, so
their shape does not depend on the different x / y scales of the world.
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402

VIEW_BACK, VIEW_AHEAD = 22.0, 58.0
INK = "#0b0912"
GOLD = "#e8b84a"
NOSE_RED = "#ff2a2a"
WIND_CMAP = LinearSegmentedColormap.from_list("wind", ["#27408f", "#5d82d6", "#d9e8ff"])


def ellipse_pts(cx, cy, w, h, angle=0.0, n=28):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x, y = 0.5 * w * np.cos(t), 0.5 * h * np.sin(t)
    a = np.deg2rad(angle)
    return np.c_[cx + x * np.cos(a) - y * np.sin(a), cy + x * np.sin(a) + y * np.cos(a)]


def reindeer_shapes(phase):
    """A galloping reindeer facing right, in pixels; origin at the body centre."""
    s = []
    s.append(("poly", ellipse_pts(0, 0, 30, 12)))
    s.append(("poly", np.array([(8, 2), (14, 12), (18, 16), (21, 13), (15, 4), (11, -4)])))
    s.append(("poly", ellipse_pts(21.5, 14.5, 11, 6, -18)))
    s.append(("poly", np.array([(17, 17), (13.5, 21.5), (19, 18.5)])))
    s.append(("poly", np.array([(-14, 2), (-19, 6), (-16, -1)])))
    s.append(("line", np.array([(18, 17.5), (15, 26), (12, 33)]), 1.6))
    s.append(("line", np.array([(15.5, 24.5), (19.5, 30)]), 1.4))
    s.append(("line", np.array([(13.2, 29.5), (8.5, 33)]), 1.4))
    s.append(("line", np.array([(20, 17.5), (20, 26), (18, 33)]), 1.6))
    s.append(("line", np.array([(20, 25), (24, 29.5)]), 1.4))
    swing = np.sin(phase)
    for hip_x, sign, off in [(10, 1, 0.0), (7, 1, 0.9), (-11, -1, 0.0), (-8, -1, 0.9)]:
        a = sign * (0.9 * np.sin(phase + off)) - 0.15
        knee = (hip_x + 7 * np.sin(a) * sign + 3 * sign, -4 - 7 * np.cos(a))
        hoof = (knee[0] + 7 * sign * (0.6 + 0.4 * swing), knee[1] - 4)
        s.append(("line", np.array([(hip_x, -3), knee, hoof]), 2.0))
    return s, np.array([27.0, 13.0])  # nose position


def sleigh_shapes():
    """Santa's sleigh facing right, in pixels; origin at the drop point (under Santa)."""
    s = []
    s.append(("poly", ellipse_pts(-24, 19, 18, 18)))                     # sack
    s.append(("poly", np.array([(-30, 26), (-26, 31), (-22, 27)])))      # sack knot
    s.append(("poly", np.array([(-36, 4), (-32, -6), (16, -6), (24, 1), (28, 11), (23, 13),
                                (19, 5), (-6, 5), (-12, 16), (-24, 20), (-35, 18),
                                (-38, 11)])))                             # body
    s.append(("poly", ellipse_pts(-10, 12, 15, 18)))                     # Santa
    s.append(("poly", ellipse_pts(-8, 25, 9, 9)))                        # head
    # Santa faces right, so the soft tip of the hat trails behind him to the left.
    s.append(("poly", np.array([(-13, 27), (-3, 28.5), (-18, 38)])))     # hat
    s.append(("poly", ellipse_pts(-18.5, 38, 4, 4)))                     # pompom
    s.append(("line", np.array([(-36, -14), (18, -14), (26, -11), (29, -5), (25, -1)]), 2.0))
    s.append(("line", np.array([(-22, -6), (-22, -14)]), 1.6))
    s.append(("line", np.array([(6, -6), (6, -14)]), 1.6))
    return s


class Renderer:
    def __init__(self, env, width_px: int = 1280, height_px: int = 540):
        self.env = env
        self.dpi = 100
        self.w_px, self.h_px = width_px, height_px
        self.fig = plt.figure(figsize=(width_px / self.dpi, height_px / self.dpi), dpi=self.dpi)
        self.fig.set_facecolor("#070b26")
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self._win = None
        self._episode_key = None

    # ------------------------------------------------------------ helpers
    def _px(self):
        return (VIEW_BACK + VIEW_AHEAD) / self.w_px, 1.0 / self.h_px

    def _place(self, pts, x0, y0, scale=1.0, flip=False):
        sx, sy = self._px()
        p = np.asarray(pts, dtype=float) * scale
        if flip:
            p[:, 0] = -p[:, 0]
        return np.c_[x0 + p[:, 0] * sx, y0 + p[:, 1] * sy]

    def _silhouette(self, shapes, x0, y0, scale=1.0, z=6, outline=GOLD, fill=INK):
        """Two passes (thick gold, then black) give one outline around the whole shape."""
        ax = self.ax
        for pass_, (col, extra) in enumerate([(outline, 2.4), (fill, 0.0)]):
            for sh in shapes:
                if sh[0] == "poly":
                    ax.add_patch(Polygon(self._place(sh[1], x0, y0, scale), closed=True,
                                         fc=col, ec=col, lw=extra, joinstyle="round",
                                         zorder=z + pass_ * 0.1))
                else:
                    p = self._place(sh[1], x0, y0, scale)
                    ax.plot(p[:, 0], p[:, 1], color=col, lw=sh[2] * scale * 1.1 + extra,
                            solid_capstyle="round", solid_joinstyle="round",
                            zorder=z + pass_ * 0.1)

    def _new_episode(self):
        rng = np.random.default_rng(12345)
        c = self.env.cfg
        self.stars = np.c_[rng.uniform(0, 1, 140), rng.uniform(0.3, 1.0, 140),
                           rng.uniform(0.3, 1.6, 140), rng.uniform(0, 2 * np.pi, 140)]
        self.snow = np.c_[rng.uniform(0, 1, 220), rng.uniform(0, 1, 220),
                          rng.uniform(0.6, 1.8, 220)]
        span = c.route_len + 200
        n_far = int(span / 4)
        self.far_x = np.linspace(-100, c.route_len + 100, n_far) + rng.uniform(-1, 1, n_far)
        self.far_h = rng.uniform(0.04, 0.11, n_far)
        self.far_w = rng.uniform(1.2, 2.2, n_far)
        self.far_lit = rng.uniform(0, 1, n_far) < 0.5
        self.gifts = []      # falling gift boxes: [x, y, vy, target_y, hit]
        self.sparkles = []   # [x, y, age]
        self.smoke = []      # [x, y, age]
        self.last_t, self.last_x = self.env.t, self.env.x

    # ------------------------------------------------------------ drawing
    def draw(self):
        env, c, ax = self.env, self.env.cfg, self.ax
        key = (id(env.house_x), float(env.house_x[0]))
        if key != self._episode_key or env.t < self.last_t:
            self._episode_key = key
            self._new_episode()
        dt = max(0, env.t - self.last_t)
        cam_dx = env.x - self.last_x
        self.last_t, self.last_x = env.t, env.x

        ax.clear()
        x0, x1 = env.x - VIEW_BACK, env.x + VIEW_AHEAD
        W = x1 - x0
        ax.set_xlim(x0, x1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        progress = env.t / c.dawn_steps

        # sky gradient, warming toward dawn
        top = np.array([0.027, 0.043, 0.15])
        bottom = np.array([0.11, 0.16, 0.40])
        dawn = np.array([0.62, 0.40, 0.45])
        warm = np.clip((progress - 0.55) / 0.45, 0, 1) ** 1.5
        grad = np.linspace(0, 1, 64)[:, None]
        sky = top + (1 - grad) * ((bottom * (1 - warm) + dawn * warm) - top)
        ax.imshow(np.repeat(sky[:, None, :], 2, axis=1), extent=(x0, x1, 0, 1),
                  origin="upper", aspect="auto", zorder=0)

        # stars (twinkle, fade at dawn) and moon
        tw = 0.55 + 0.45 * np.sin(self.stars[:, 3] + 0.3 * env.t)
        ax.scatter(x0 + self.stars[:, 0] * W, self.stars[:, 1], s=self.stars[:, 2] * 4,
                   c="white", alpha=np.clip(tw * (1 - 0.8 * warm), 0, 1), lw=0, zorder=0.5)
        mx, my = x0 + 0.86 * W, 0.84
        sx, sy = self._px()
        for r, a in [(60, 0.05), (40, 0.08), (26, 0.12)]:
            ax.add_patch(Polygon(self._place(ellipse_pts(0, 0, 2 * r, 2 * r), mx, my),
                                 fc="#fff6d8", ec="none", alpha=a, zorder=0.6))
        ax.add_patch(Polygon(self._place(ellipse_pts(0, 0, 34, 34), mx, my),
                             fc="#fff3cf", ec="none", zorder=0.7))

        # distant town (parallax 0.5)
        par = env.x * 0.5
        vis = (self.far_x - par > x0 - VIEW_BACK) & (self.far_x - par < x1 + 5)
        for fx, fh, fw, lit in zip(self.far_x[vis], self.far_h[vis], self.far_w[vis],
                                   self.far_lit[vis]):
            bx = x0 + (fx - par - x0) * 1.0
            ax.add_patch(Polygon([(bx - fw, 0), (bx - fw, fh), (bx, fh + 0.035),
                                  (bx + fw, fh), (bx + fw, 0)], fc="#1a1f48", ec="none",
                                 zorder=1))
            if lit:
                ax.add_patch(Rectangle((bx - 0.3, fh * 0.45), 0.5, 0.018, fc="#ffcf6b",
                                       alpha=0.6, zorder=1.1))

        # wind streamlines
        gx = np.linspace(x0, x1, 56)
        gy = np.linspace(0.0, 1.0, 26)
        X, Y = np.meshgrid(gx, gy)
        U, V = env.wind(X, Y, env.t)
        speed = np.hypot(U, V * 20.0)
        ax.streamplot(gx, gy, U, V, color=speed, cmap=WIND_CMAP, norm=Normalize(0, 0.6),
                      density=1.5, linewidth=0.5 + 1.2 * np.clip(speed / 0.6, 0, 1),
                      arrowsize=0.5, zorder=2).lines.set_alpha(0.55)

        # snow, carried by the wind
        fxw = x0 + self.snow[:, 0] * W
        wx, wy = env.wind(fxw, self.snow[:, 1], env.t)
        self.snow[:, 0] += (wx * dt - cam_dx) / W
        self.snow[:, 1] += wy * dt - 0.004 * dt * self.snow[:, 2]
        self.snow[:, 0] %= 1.0
        self.snow[:, 1] %= 1.0
        ax.scatter(x0 + self.snow[:, 0] * W, self.snow[:, 1], s=self.snow[:, 2] * 5,
                   c="white", alpha=0.85, lw=0, zorder=5.5)

        # snowy ground
        ax.add_patch(Rectangle((x0, 0), W, c.ground + 0.012, fc="#dfe8ff", ec="none", zorder=4))

        # houses
        for i, (hx, h) in enumerate(zip(env.house_x, env.roofs)):
            if hx < x0 - 6 or hx > x1 + 6:
                continue
            self._house(hx, h, bool(env.delivered[i]), i)

        # smoke from delivered chimneys and sparkles
        self.smoke = [[x, y + 0.004 * dt, a + dt] for x, y, a in self.smoke if a < 40]
        for x, y, a in self.smoke:
            r = 6 + a * 0.5
            ax.add_patch(Polygon(self._place(ellipse_pts(0, 0, r, r), x + 0.02 * a, y),
                                 fc="#c9d3ee", ec="none", alpha=max(0, 0.35 - a / 120),
                                 zorder=4.5))
        self.sparkles = [[x, y, a + dt] for x, y, a in self.sparkles if a < 12]
        for x, y, a in self.sparkles:
            for k in range(8):
                ang = k * np.pi / 4
                rr = 4 + 2.2 * a
                p = self._place([(np.cos(ang) * rr, np.sin(ang) * rr)], x, y)[0]
                ax.plot(p[0], p[1], "*", color="#ffe27a", ms=7 - 0.45 * a, zorder=8,
                        alpha=max(0.0, 1 - a / 12))

        # The agent's belief about the next chimney. Keep it visible in clear/lit areas too,
        # so viewers do not mistake the marker for part of the fog effect.
        if env.mem_known and env.target is not None:
            bx = env.x + env.mem_dx
            belief_alpha = 0.65 if env.visible else 0.9
            ax.plot([bx, bx], [env.mem_roof + 0.02, env.mem_roof + 0.16], ls=(0, (3, 3)),
                    color=GOLD, lw=1.3, alpha=belief_alpha, zorder=7)
            ax.text(bx, env.mem_roof + 0.175, "?", color=GOLD, ha="center", fontsize=13,
                    fontweight="bold", alpha=belief_alpha, zorder=7)

        # falling gifts
        if env.last_drop is not None and dt > 0:
            dxp, dyp, ok = env.last_drop
            near = np.abs(env.house_x - dxp) <= c.house_half_width
            target = float(env.roofs[near].max()) if near.any() else c.ground
            self.gifts.append([dxp, dyp - 0.03, 0.0, target, ok])
        alive = []
        for g in self.gifts:
            for _ in range(max(dt, 1)):
                g[2] += 0.006
                g[1] -= g[2]
            if g[1] <= g[3]:
                if g[4]:
                    self.sparkles.append([g[0], g[3] + 0.03, 0])
                    self.smoke.append([g[0], g[3] + 0.04, 0])
                continue
            alive.append(g)
            box = self._place([(-5, -5), (5, -5), (5, 5), (-5, 5)], g[0], g[1])
            ax.add_patch(Polygon(box, fc="#c8283c", ec=GOLD, lw=1.2, zorder=7.5))
            p = self._place([(0, -5), (0, 5)], g[0], g[1])
            ax.plot(p[:, 0], p[:, 1], color=GOLD, lw=1.4, zorder=7.6)
            p = self._place([(-5, 0), (5, 0)], g[0], g[1])
            ax.plot(p[:, 0], p[:, 1], color=GOLD, lw=1.4, zorder=7.6)
        self.gifts = alive

        # sleigh team geometry (sprites scaled up for visibility)
        S_SLEIGH, S_DEER = 1.6, 1.45
        phase = 0.35 * env.t
        ry = env.y + 0.02
        deer_x = [env.x + 6.0 + 5.0 * k for k in range(3)]
        # The three animals are one team: keep their pose and height closely matched.
        reins_y = [ry + 0.004 * np.sin(phase) for _ in range(3)]
        nose_world = self._place([reindeer_shapes(0.0)[1]], deer_x[-1], reins_y[-1], S_DEER)[0]

        # dark fog, cleared by a round pool of light around Rudolph's nose
        fx = np.linspace(x0, x1, 256)
        fy = np.linspace(0.0, 1.0, 108)
        FX, FY = np.meshgrid(fx, fy)
        F = env.fog(FX, FY)
        nx, ny = nose_world
        dpx = np.hypot((FX - nx) / W * self.w_px, (FY - ny) * self.h_px)
        radius = 210.0 if env.nose else 70.0
        u = np.clip((dpx / radius - 0.75) / 0.4, 0.0, 1.0)
        light = 1.0 - u * u * (3 - 2 * u)            # round pool of light with a soft rim
        core = np.exp(-(dpx / (0.45 * radius)) ** 2)
        # misty texture fixed to the world, slowly drifting
        tt = 0.04 * env.t
        tex = (np.sin(0.55 * FX + 7.0 * FY + tt) + np.sin(0.23 * FX - 11.0 * FY - 1.3 * tt)
               + 0.6 * np.sin(1.1 * FX + 3.0 * FY + 2.1 * tt)) / 5.2 + 0.5
        dens = np.clip((F - 0.15) / 0.6, 0.0, 1.0)
        thick = F >= c.fog_dim_threshold
        rgba = np.zeros(F.shape + (4,))
        shade = 0.30 + 0.16 * tex                      # moonlit grey mist, lighter than the sky
        rgba[..., 0], rgba[..., 1], rgba[..., 2] = shade, shade * 1.02, shade * 1.12
        thick_s = np.clip((F - c.fog_dim_threshold + 0.08) / 0.16, 0.0, 1.0)  # soft edge, no outline
        alpha = dens * (0.70 + 0.30 * tex) * (0.40 + 0.60 * thick_s)
        rgba[..., 3] = np.clip(alpha * 1.15, 0, 0.95) * (1 - (0.97 if env.nose else 0.6) * light)
        ax.imshow(rgba, extent=(x0, x1, 0, 1), origin="lower", aspect="auto",
                  interpolation="bilinear", zorder=4.8)
        glow = np.zeros(F.shape + (4,))
        glow[..., :3] = (1.0, 0.30, 0.22)
        glow[..., 3] = (0.16 * light + 0.30 * core) if env.nose else 0.15 * core
        ax.imshow(glow, extent=(x0, x1, 0, 1), origin="lower", aspect="auto",
                  interpolation="bilinear", zorder=4.9)

        # reins
        pts = [self._place([(-3, 13)], env.x, env.y, S_SLEIGH)[0]]
        pts += [self._place([(14, 4)], dx, yy, S_DEER)[0] for dx, yy in zip(deer_x, reins_y)]
        pts = np.array(pts)
        ax.plot(pts[:, 0], pts[:, 1], color=GOLD, lw=1.3, zorder=6.5)

        # sleigh with Santa, then the reindeer (Rudolph leads)
        self._silhouette(sleigh_shapes(), env.x, env.y, scale=S_SLEIGH, z=6.6)
        for k, (dx, yy) in enumerate(zip(deer_x, reins_y)):
            shapes, _ = reindeer_shapes(phase)
            self._silhouette(shapes, dx, yy, scale=S_DEER, z=6.7 + 0.01 * k)

        # Foreground mist: the first fog pass hides the town, while this lighter second pass
        # also veils Santa and the team. Rudolph's nose is drawn afterwards and stays legible.
        foreground_fog = rgba.copy()
        foreground_fog[..., 3] *= 0.55
        ax.imshow(foreground_fog, extent=(x0, x1, 0, 1), origin="lower", aspect="auto",
                  interpolation="bilinear", zorder=6.85)
        if env.nose:
            for r, a in [(30, 0.25), (16, 0.5)]:
                ax.add_patch(Polygon(self._place(ellipse_pts(0, 0, r, r), *nose_world),
                                     fc=NOSE_RED, ec="none", alpha=a, zorder=6.9))
        ax.add_patch(Polygon(self._place(ellipse_pts(0, 0, 8, 8), *nose_world),
                             fc=NOSE_RED if env.nose else "#6e1a1a", ec="none", zorder=7))

        # drop line
        if env.last_drop is not None:
            dxp, dyp, ok = env.last_drop
            ax.plot([dxp, dxp], [dyp - 0.02, 0.04], ls=":", lw=1.0, zorder=5.9,
                    color="#ffe27a" if ok else "#ff8080", alpha=0.7)

        self._hud(x0, x1)
        self._outcome_overlay(x0, x1)
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()

    def _house(self, hx, h, done, i):
        ax, c = self.ax, self.env.cfg
        w = c.house_half_width
        wall = h - 0.05
        ax.add_patch(Rectangle((hx - w, 0), 2 * w, wall, fc="#141026", ec=GOLD, lw=0.8,
                               zorder=4.2))
        ax.add_patch(Polygon([(hx - w - 0.6, wall), (hx, h + 0.015), (hx + w + 0.6, wall)],
                             fc="#141026", ec=GOLD, lw=0.8, zorder=4.25))
        ax.add_patch(Polygon([(hx - w - 0.6, wall), (hx, h + 0.015), (hx + w + 0.6, wall),
                              (hx + w * 0.85, wall + 0.006), (hx, h + 0.003),
                              (hx - w * 0.85, wall + 0.006)], fc="#e8eeff", ec="none",
                             zorder=4.3))
        cw = c.chimney_half_width
        ax.add_patch(Rectangle((hx - cw, h - 0.02), 2 * cw, 0.05,
                               fc="#ffd34d" if done else "#2a2547", ec=GOLD, lw=0.8,
                               zorder=4.35))
        ax.add_patch(Rectangle((hx - cw - 0.15, h + 0.027), 2 * cw + 0.3, 0.008, fc="#e8eeff",
                               ec="none", zorder=4.4))
        if done:
            sx, sy = self._px()
            for r, a in [(30, 0.10), (16, 0.2)]:
                ax.add_patch(Polygon(self._place(ellipse_pts(0, 0, r, r), hx, h + 0.03),
                                     fc="#ffd34d", ec="none", alpha=a, zorder=4.36))
        rng = np.random.default_rng(i)
        for wx_ in (-w * 0.55, w * 0.35):
            lit = rng.uniform() < 0.7
            ax.add_patch(Rectangle((hx + wx_, wall * 0.45), 0.9, min(0.04, wall * 0.3),
                                   fc="#ffcf6b" if lit else "#2a2547", ec="none", zorder=4.4))
        ax.add_patch(Rectangle((hx - 0.4, 0.0), 0.8, min(0.05, wall * 0.45), fc="#3a2a20",
                               ec="none", zorder=4.4))

    def _hud(self, x0, x1):
        env, c, ax = self.env, self.env.cfg, self.ax
        W = x1 - x0
        sx, sy = self._px()
        # panel
        ax.add_patch(Rectangle((x0 + 0.8, 0.80), 27.5, 0.17, fc="#05071a", ec=GOLD, lw=0.8,
                               alpha=0.75, zorder=9))
        tx = x0 + 1.6
        ax.text(tx, 0.925, "NOSE", color="white", fontsize=9, fontweight="bold", zorder=10,
                va="center")
        ax.add_patch(Rectangle((tx + 3.2, 0.905), 8, 0.04, fc="none", ec="white", lw=0.8,
                               zorder=10))
        ax.add_patch(Rectangle((tx + 3.2, 0.905), 8 * env.battery, 0.04,
                               fc=NOSE_RED if env.nose else "#a83232", ec="none", zorder=10))
        ax.text(tx + 12, 0.925, f"{env.battery:.0%}", color="white", fontsize=9, zorder=10,
                va="center")
        ax.text(tx, 0.85, "GIFTS", color="white", fontsize=9, fontweight="bold", zorder=10,
                va="center")
        for k in range(c.n_gifts):
            gx = tx + 3.6 + k * 1.0
            ax.add_patch(Rectangle((gx - 0.35, 0.835), 0.7, 0.03,
                                   fc="#c8283c" if k < env.gifts else "none",
                                   ec=GOLD if k < env.gifts else "#555a7a", lw=0.7, zorder=10))
        ax.text(tx + 16.0, 0.85, f"{int(env.delivered.sum())}/{c.n_houses} delivered",
                color="#ffd34d", fontsize=9, fontweight="bold", zorder=10, va="center")
        # dawn bar
        bx0, bx1 = x0 + 0.55 * W, x0 + 0.78 * W
        ax.plot([bx0, bx1], [0.95, 0.95], color="white", lw=1.0, alpha=0.6, zorder=10)
        p = min(1.0, env.t / c.dawn_steps)
        ax.plot(bx0 + p * (bx1 - bx0), 0.95, "o", color="#ffb35c", ms=7, zorder=10)
        ax.text(bx0 - 0.6, 0.95, "night", color="white", fontsize=8, ha="right", va="center",
                zorder=10)
        ax.text(bx1 + 0.6, 0.95, "dawn", color="#ffb35c", fontsize=8, ha="left", va="center",
                zorder=10)

        # Live wind compass at the sleigh. Horizontal wind determines head/tailwind;
        # vertical wind shows an updraft or downdraft. Pixel-space geometry keeps it round.
        wx, wy = env.wind(env.x, env.y, env.t)
        cx, cy = x1 - 5.6, 0.885
        ring = self._place(ellipse_pts(0, 0, 66, 66), cx, cy)
        ax.add_patch(Polygon(ring, closed=True, fc="#05071a", ec=GOLD, lw=1.1,
                             alpha=0.82, zorder=10))
        ax.text(cx, cy + 0.083, "WIND", color="white", fontsize=7, fontweight="bold",
                ha="center", va="bottom", zorder=11)
        for px, py, label in [(0, 25, "N"), (25, 0, "E"), (0, -25, "S"), (-25, 0, "W")]:
            p = self._place([(px, py)], cx, cy)[0]
            ax.text(p[0], p[1], label, color="#abb5d9", fontsize=5.5,
                    ha="center", va="center", zorder=11)
        # Use the same scales as the observation, then cap the display vector.
        vx, vy = float(wx) / 0.6, float(wy) / 0.03
        mag = max(1.0, np.hypot(vx, vy))
        vx, vy = vx / mag, vy / mag
        end = self._place([(vx * 24, vy * 24)], cx, cy)[0]
        colour = "#68d8ff" if wx >= 0 else "#ff9b62"
        ax.annotate("", xy=end, xytext=(cx, cy),
                    arrowprops=dict(arrowstyle="-|>", color=colour, lw=2.0,
                                    shrinkA=0, shrinkB=0), zorder=12)
        state = "TAIL" if wx >= 0 else "HEAD"
        vertical = "UP" if wy > 0.004 else "DOWN" if wy < -0.004 else "LEVEL"
        ax.text(cx, cy - 0.088, f"{state} / {vertical}", color=colour, fontsize=6,
                fontweight="bold", ha="center", va="top", zorder=11)

    def _outcome_overlay(self, x0, x1):
        """Make terminal failures unmistakable in videos and GIFs."""
        env, ax = self.env, self.ax
        if not env.stats["crashed"]:
            return
        cx = 0.5 * (x0 + x1)
        ax.add_patch(Rectangle((cx - 18, 0.405), 36, 0.19, fc="#16060a", ec="#ff6670",
                               lw=2.0, alpha=0.90, zorder=20))
        ax.text(cx, 0.525, "RUN FAILED", color="#ff6670", fontsize=22, fontweight="bold",
                ha="center", va="center", zorder=21)
        ax.text(cx, 0.455, "The sleigh crashed", color="white", fontsize=11,
                ha="center", va="center", zorder=21)

    def show(self, frame):
        if self._win is None:
            plt.ion()
            self._win = plt.figure("Rudolph's Night")
            self._img = self._win.add_axes([0, 0, 1, 1]).imshow(frame)
            self._win.axes[0].axis("off")
        else:
            self._img.set_data(frame)
        plt.pause(1.0 / self.env.metadata["render_fps"])

    def close(self):
        plt.close(self.fig)
        if self._win is not None:
            plt.close(self._win)
