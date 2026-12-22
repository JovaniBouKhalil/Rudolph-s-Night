"""Baseline policies. Each takes an observation and returns an action index.

The hand-written rule ("RulePolicy") flies at a fixed cruising altitude, climbs when a roof
gets close, lights the nose when it has lost sight of the next chimney and is getting close,
and drops a gift when its estimate says the chimney is right below. It ignores the wind
layers, so it does not plan its altitude to ride tailwinds.

"Always Dim" and "Always Bright" use the same flying and dropping logic with the nose fixed:
they isolate the value of the nose decision.
"""

import numpy as np

from rudolph.env import OBS, make_action, CLIMB, LEVEL, DIVE, DIM, BRIGHT, HOLD, THROW


class RandomPolicy:
    name = "Random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs):
        return int(self.rng.integers(12))


class RulePolicy:
    name = "Rule"

    def __init__(self, nose_mode: str = "rule", cruise: float = 0.40, drop_window: float = 0.45,
                 relight_after: int = 2, relight_within: float = 12.0):
        assert nose_mode in ("rule", "dim", "bright")
        self.nose_mode = nose_mode
        self.cruise = cruise
        self.drop_window = drop_window
        self.relight_after = relight_after
        self.relight_within = relight_within
        if nose_mode == "dim":
            self.name = "Always Dim"
        elif nose_mode == "bright":
            self.name = "Always Bright"

    def __call__(self, obs):
        y = obs[OBS["altitude"]]
        clearance = obs[OBS["clearance"]]
        known = obs[OBS["target_known"]] > 0.5
        visible = obs[OBS["target_visible"]] > 0.5
        dx = obs[OBS["target_dx"]] * 40.0
        stale = obs[OBS["target_staleness"]] * 50.0
        roof_dy = obs[OBS["target_roof_dy"]]

        # altitude: hold the cruise altitude, keep away from roofs
        if clearance < 0.08 or (known and abs(dx) < 5 and roof_dy > -0.08):
            vert = CLIMB
        elif y < self.cruise - 0.04:
            vert = CLIMB
        elif y > self.cruise + 0.04:
            vert = DIVE
        else:
            vert = LEVEL

        # nose
        if self.nose_mode == "dim":
            nose = DIM
        elif self.nose_mode == "bright":
            nose = BRIGHT
        else:
            lost = not visible and (not known or stale >= self.relight_after)
            close = (not known) or abs(dx) <= self.relight_within
            nose = BRIGHT if (lost and close) else DIM

        # drop when the estimate says the chimney is below
        throw = THROW if (known and abs(dx) <= self.drop_window) else HOLD
        return make_action(vert, nose, throw)


def all_baselines(seed: int = 0):
    return [RandomPolicy(seed), RulePolicy("dim"), RulePolicy("bright"), RulePolicy("rule")]
