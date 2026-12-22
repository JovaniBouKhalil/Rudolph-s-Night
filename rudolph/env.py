"""Rudolph's Night: a Gymnasium environment about when information is worth paying for.

The sleigh flies a fixed route over a town at night. Wind (layered jet streams plus
drifting vortices) speeds it up, slows it down and pushes it up or down. Fog banks hide
the chimneys. Rudolph's nose can be turned Bright to see the next chimney through the fog,
but it drains a limited battery. Gifts are dropped straight down: a drop scores only if the
sleigh is above the chimney opening at that moment. The night ends at dawn, at the end of
the route, or when the sleigh crashes into the ground or a roof.

Coordinates: x is the distance along the route (0 .. route_len), y is the altitude (0 .. 1).
One unit of altitude is drawn as Y_SCALE units of distance (used for vortex geometry).
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
import gymnasium as gym
from gymnasium import spaces

Y_SCALE = 20.0

# Action encoding: action = vert * 4 + nose * 2 + throw  (12 actions)
CLIMB, LEVEL, DIVE = 0, 1, 2
DIM, BRIGHT = 0, 1
HOLD, THROW = 0, 1


def make_action(vert: int, nose: int, throw: int) -> int:
    return vert * 4 + nose * 2 + throw


def decode_action(action: int) -> tuple[int, int, int]:
    action = int(action)
    return action // 4, (action // 2) % 2, action % 2


ACTION_NAMES = [
    f"{['Climb', 'Level', 'Dive'][v]}+{['Dim', 'Bright'][n]}{'+Throw' if t else ''}"
    for v in range(3) for n in range(2) for t in range(2)
]

OBS_NAMES = [
    "altitude",          # y, 0..1
    "ground_speed",      # last ground speed / 1.2
    "wind_x",            # local horizontal wind / 0.6
    "wind_y",            # local vertical wind / 0.03
    "fog",               # fog density at the sleigh, 0..1
    "battery",           # nose battery left, 0..1
    "nose_on",           # 1 if the nose was Bright this step
    "target_known",      # 1 if the agent has an estimate of the next chimney
    "target_visible",    # 1 if the next chimney is seen right now
    "target_dx",         # estimated distance to next chimney / 40, clipped
    "target_dx_fine",    # same distance / 2, clipped: resolves "the chimney is right below"
    "target_roof_dy",    # estimated roof height of next house minus altitude
    "target_staleness",  # steps since the chimney was last seen / 50 (1 if unknown)
    "clearance",         # altitude above the ground or the roof just ahead
    "clearance_fine",    # same clearance / 0.1, clipped: resolves "about to hit the roof"
    "gifts_left",        # gifts in the sack / n_gifts
    "houses_left",       # undelivered houses still ahead / n_houses
    "night_left",        # fraction of the night left before dawn
    "route_left",        # fraction of the route left
]
OBS = {name: i for i, name in enumerate(OBS_NAMES)}


@dataclass
class RewardConfig:
    hit: float = 10.0     # gift lands in the chimney
    miss: float = -1.0    # gift dropped anywhere else
    crash: float = -10.0  # sleigh hits the ground or a roof (also ends the night)


@dataclass
class RudolphConfig:
    route_len: float = 300.0         # v3: was 200 (houses ~27 apart instead of ~17)
    n_houses: int = 10
    n_gifts: int = 12
    dawn_steps: int = 660            # v3: was 440, scaled with the route
    airspeed: float = 0.5            # distance per step with no wind
    climb_rate: float = 0.025        # altitude per step for Climb / Dive
    ceiling: float = 1.0             # storm clouds: altitude is capped here
    ground: float = 0.02
    # wind
    jet_amp: float = 0.30            # max horizontal wind of the jet layers
    jet_k_range: tuple = (1.0, 1.6)  # jet layers per unit altitude
    n_vortices: int = 4              # v3: was 3, same density on the longer route
    vortex_core: float = 4.0         # vortex core radius (distance units)
    vortex_peak: float = 0.30        # peak vortex wind speed (distance units / step)
    # fog
    fog_base: float = 0.10
    fog_altitude: float = 0.60       # extra fog high up (clouds)
    n_fog_banks: int = 9             # v3: was 6, same density on the longer route
    fog_bank_width: tuple = (8.0, 18.0)
    fog_bank_density: tuple = (0.4, 0.8)
    fog_dim_threshold: float = 0.45  # with the nose Dim, chimneys are hidden above this fog
    dim_range: float = 20.0          # visibility range with the nose Dim (clear air)
    bright_range: float = 35.0       # visibility range with the nose Bright (any fog)
    battery_steps: int = 50          # number of Bright steps in a full battery
    odometry_noise: float = 0.15     # std of the per-step error when tracking a hidden chimney
    # houses
    chimney_half_width: float = 0.6
    house_half_width: float = 3.0
    roof_range: tuple = (0.08, 0.25)
    drop_only_over_house: bool = False  # if True, "throw" over the street does nothing
    rewards: RewardConfig = field(default_factory=RewardConfig)


class RudolphEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 15}

    def __init__(self, render_mode: str | None = None, memory: bool = True,
                 config: RudolphConfig | None = None, overrides: dict | None = None):
        self.cfg = config or RudolphConfig()
        for key, value in (overrides or {}).items():  # e.g. {"rewards.crash": -10}
            target, attr = self.cfg, key
            if "." in key:
                head, attr = key.split(".", 1)
                target = getattr(self.cfg, head)
            if not hasattr(target, attr):
                raise KeyError(f"unknown config key {key}")
            setattr(target, attr, value)
        self.memory = memory
        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(12)
        n = len(OBS_NAMES)
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(n,), dtype=np.float32)
        self._renderer = None

    # ------------------------------------------------------------------ world
    def wind(self, x, y, t):
        """Wind (wx, wy) at position(s) x, y and time t. Works on scalars or arrays."""
        c = self.cfg
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        wx = c.jet_amp * np.sin(2 * np.pi * (self.jet_k * y + self.jet_phase)) + self.jet_bias
        wy = np.zeros_like(wx + x)
        wx = wx + np.zeros_like(x)
        for cx0, cy, gamma, drift in self.vortices:
            cx = cx0 + drift * t
            dx = x - cx
            dY = (y - cy) * Y_SCALE
            r2 = dx * dx + dY * dY + 1e-9
            f = gamma * (1.0 - np.exp(-r2 / c.vortex_core ** 2)) / r2
            wx = wx - f * dY
            wy = wy + f * dx / Y_SCALE
        return wx, wy

    def fog(self, x, y):
        c = self.cfg
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        s = np.clip((y - 0.3) / 0.6, 0.0, 1.0)
        f = c.fog_base + c.fog_altitude * s * s * (3 - 2 * s)
        for bx, bw, a in self.fog_banks:
            f = f + a * np.exp(-((x - bx) / bw) ** 2)
        return np.clip(f, 0.0, 1.0)

    def _next_target(self):
        """Index of the next undelivered house not yet passed, or None."""
        hw = self.cfg.chimney_half_width
        for i in range(self.cfg.n_houses):
            if not self.delivered[i] and self.house_x[i] + hw >= self.x:
                return i
        return None

    def _roof_ahead(self):
        c = self.cfg
        near = np.abs(self.house_x - (self.x + 2.0)) <= c.house_half_width + 2.0
        return float(self.roofs[near].max()) if near.any() else 0.0

    # ------------------------------------------------------------------ api
    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        c, rng = self.cfg, self.np_random
        spacing = (c.route_len - 30.0) / c.n_houses
        self.house_x = 20.0 + spacing * (np.arange(c.n_houses) + 0.5) \
            + rng.uniform(-0.25, 0.25, c.n_houses) * spacing
        self.roofs = rng.uniform(*c.roof_range, c.n_houses)
        self.jet_k = rng.uniform(*c.jet_k_range)
        self.jet_phase = rng.uniform(0.0, 1.0)
        self.jet_bias = rng.uniform(-0.05, 0.05)
        gamma0 = c.vortex_peak * c.vortex_core / 0.638  # Lamb-Oseen peak speed
        self.vortices = [
            (rng.uniform(10.0, c.route_len + 40.0), rng.uniform(0.15, 0.85),
             gamma0 * rng.uniform(0.7, 1.3) * rng.choice([-1.0, 1.0]), rng.uniform(-0.15, -0.05))
            for _ in range(c.n_vortices)
        ]
        self.fog_banks = [
            (rng.uniform(10.0, c.route_len), rng.uniform(*c.fog_bank_width),
             rng.uniform(*c.fog_bank_density))
            for _ in range(c.n_fog_banks)
        ]
        self.x, self.y, self.t = 0.0, float(rng.uniform(0.4, 0.6)), 0
        self.battery, self.gifts, self.nose = 1.0, c.n_gifts, 0
        self.delivered = np.zeros(c.n_houses, dtype=bool)
        self.ground_speed = c.airspeed
        self.target = None
        self.mem_known, self.mem_dx, self.mem_roof, self.staleness = False, 0.0, 0.0, 10 ** 6
        self.visible = False
        self.stats = dict(deliveries=0, misses=0, crashed=False, bright_steps=0,
                          switches=0, reached_end=False, steps=0)
        self.last_drop = None
        self._perceive(moved=0.0)
        if self.render_mode == "human":
            self.render()
        return self._obs(), self._info()

    def step(self, action):
        c = self.cfg
        vert, nose_req, throw = decode_action(action)
        reward = 0.0
        self.last_drop = None

        # 1. drop a gift straight down from the current position
        over_any_house = bool(np.any(np.abs(self.house_x - self.x) <= c.house_half_width))
        if throw and self.gifts > 0 and (over_any_house or not c.drop_only_over_house):
            self.gifts -= 1
            hit = np.flatnonzero(~self.delivered
                                 & (np.abs(self.house_x - self.x) <= c.chimney_half_width))
            if hit.size:
                self.delivered[hit[0]] = True
                self.stats["deliveries"] += 1
                reward += c.rewards.hit
                self.last_drop = (self.x, self.y, True)
            else:
                self.stats["misses"] += 1
                reward += c.rewards.miss
                self.last_drop = (self.x, self.y, False)

        # 2. nose
        nose = BRIGHT if (nose_req == BRIGHT and self.battery > 0) else DIM
        if nose != self.nose:
            self.stats["switches"] += 1
        self.nose = nose
        if nose == BRIGHT:
            self.battery = max(0.0, self.battery - 1.0 / c.battery_steps)
            self.stats["bright_steps"] += 1

        # 3. move with the wind
        wx, wy = self.wind(self.x, self.y, self.t)
        self.ground_speed = float(np.clip(c.airspeed + wx, 0.05, 1.15))
        self.x += self.ground_speed
        self.y = min(c.ceiling, self.y + (c.climb_rate, 0.0, -c.climb_rate)[vert] + float(wy))
        self.t += 1
        self.stats["steps"] = self.t

        # 4. end of the night?
        over_house = np.abs(self.house_x - self.x) <= c.house_half_width
        crashed = self.y <= c.ground or bool(np.any(over_house & (self.y <= self.roofs)))
        terminated = False
        if crashed:
            reward += c.rewards.crash
            self.stats["crashed"] = True
            terminated = True
        elif self.x >= c.route_len:
            self.stats["reached_end"] = True
            terminated = True
        elif self.t >= c.dawn_steps:
            terminated = True

        self._perceive(moved=self.ground_speed)
        if self.render_mode == "human":
            self.render()
        return self._obs(), float(reward), terminated, False, self._info()

    # ------------------------------------------------------------- perception
    def _perceive(self, moved: float):
        c = self.cfg
        target = self._next_target()
        if target != self.target:  # new target: forget the old estimate
            self.target = target
            self.mem_known, self.staleness = False, 10 ** 6
        if target is None:
            self.visible = False
            return
        true_dx = self.house_x[target] - self.x
        if self.nose == BRIGHT:
            self.visible = abs(true_dx) <= c.bright_range
        else:
            self.visible = abs(true_dx) <= c.dim_range \
                and float(self.fog(self.x, self.y)) < c.fog_dim_threshold
        if self.visible:
            self.mem_known, self.mem_dx = True, float(true_dx)
            self.mem_roof, self.staleness = float(self.roofs[target]), 0
        elif self.mem_known:
            # dead reckoning: the sleigh's own odometry is noisy, so the estimate drifts
            self.mem_dx -= moved + float(self.np_random.normal(0.0, c.odometry_noise))
            self.staleness += 1

    def _obs(self):
        c = self.cfg
        wx, wy = self.wind(self.x, self.y, self.t)
        if self.memory:
            known, dx, roof, stale = self.mem_known, self.mem_dx, self.mem_roof, self.staleness
        else:  # no memory: only what is seen right now
            known = self.visible
            dx, roof, stale = (self.mem_dx, self.mem_roof, 0) if self.visible else (0.0, 0.0, 0)
        clearance = self.y - max(c.ground, self._roof_ahead())
        ahead = (~self.delivered) & (self.house_x + c.chimney_half_width >= self.x)
        o = np.array([
            self.y,
            self.ground_speed / 1.2,
            float(wx) / 0.6,
            float(wy) / 0.03,
            float(self.fog(self.x, self.y)),
            self.battery,
            float(self.nose),
            float(known),
            float(self.visible),
            dx / 40.0 if known else 0.0,
            dx / 2.0 if known else 0.0,
            (roof - self.y) if known else 0.0,
            min(stale, 50) / 50.0 if known else 1.0,
            clearance,
            clearance / 0.1,
            self.gifts / c.n_gifts,
            ahead.sum() / c.n_houses,
            1.0 - self.t / c.dawn_steps,
            1.0 - min(self.x, c.route_len) / c.route_len,
        ], dtype=np.float32)
        return np.clip(o, -1.0, 1.0)

    def _info(self):
        return dict(self.stats, battery=self.battery, gifts_left=self.gifts,
                    x=self.x, y=self.y, t=self.t)

    # --------------------------------------------------------------- render
    def render(self):
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from rudolph.render import Renderer
            self._renderer = Renderer(self)
        frame = self._renderer.draw()
        if self.render_mode == "human":
            self._renderer.show(frame)
            return None
        return frame

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    @staticmethod
    def config_from_dict(d: dict) -> "RudolphConfig":
        """Inverse of config_dict(): rebuild the exact config a run was trained with."""
        d = {k: v for k, v in d.items() if k != "memory"}
        rewards = RewardConfig(**d.pop("rewards", {}))
        for k in ("jet_k_range", "fog_bank_width", "fog_bank_density", "roof_range"):
            if k in d:
                d[k] = tuple(d[k])
        return RudolphConfig(**d, rewards=rewards)

    def config_dict(self):
        return asdict(self.cfg) | {"memory": self.memory}
