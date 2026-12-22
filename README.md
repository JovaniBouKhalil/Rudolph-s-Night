# Rudolph's Night — when is information worth paying for?

A DQN agent (Stable-Baselines3) learns to fly Santa's sleigh through a stormy, foggy night
and deliver gifts before dawn. Rudolph's nose can light up to see the next chimney through
the fog, but it drains a limited battery. The agent has to learn **when seeing is worth the
cost**.

The environment is new (written for this project as a Gymnasium environment). The project
also studies one question about observation design: **does giving DQN a memory of the
last-known chimney position change what it learns?**

## The environment (`rudolph/env.py`)

| | |
|---|---|
| World | 2D side view, route of length 300, 10 houses (about 27 apart) at random positions and roof heights |
| Weather | layered jet streams (headwind / tailwind depending on altitude), 4 drifting vortices (up/downdrafts), 9 fog banks; fog is thicker higher up |
| Actions (12) | vertical {Climb, Level, Dive} × nose {Dim, Bright} × {Hold, Throw} |
| Observation (19) | altitude, ground speed, local wind, fog, battery, nose state, next-chimney estimate (known/visible, distance at coarse and fine scale, roof height, staleness), clearance (coarse and fine), gifts left, houses left, night left, route left |
| Nose | Bright: sees the next chimney up to 35 units away through any fog, costs battery (50 Bright steps per night). Dim: sees it only within 20 units and in light fog. When the chimney is hidden, its position is tracked by noisy dead reckoning, so the estimate goes stale. |
| Gifts | 12 in the sack; a gift drops straight down and scores if the sleigh is above the chimney opening |
| Rewards | +10 gift in the chimney, −1 gift dropped elsewhere, −20 crash |
| End of the night | dawn (660 steps), end of the route, or a crash into the ground or a roof |

The renderer's upper-right wind compass shows the local wind at the sleigh: blue means a
tailwind, orange means a headwind, and the arrow plus `UP`/`DOWN` label shows the vertical
draft. A crash holds a clear failure card for three seconds in rendered videos and GIFs.

All settings are in `RudolphConfig`; any of them can be changed from the command line with
`--env key=value` (for example `--env rewards.crash=-10`).

## Baselines (`rudolph/baselines.py`)

* **Random**: uniform over the 12 actions.
* **Rule**: holds a cruise altitude, climbs near roofs, turns the nose Bright when it has
  lost sight of the next chimney and is close to it, drops when its estimate says the
  chimney is below. It does not use the wind layers.
* **Always Dim** / **Always Bright**: the same rule with the nose fixed. These isolate the
  value of the nose decision.

## Setup

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip check
```

Tested from a clean environment with **Python 3.12.1**, gymnasium 1.4.0,
stable-baselines3 2.9.2 and torch 2.16.0 (CPU). The exact package versions are pinned in
`requirements.txt`. The reported results were produced with Python 3.14 on the training PC;
the same pinned versions were installed and run from a clean Python 3.12.1 environment on a
second laptop, so either version works.

## Quick look (no training needed, the trained models are included)

```powershell
# baselines on 100 test nights (about 1 minute)
.venv\Scripts\python scripts/check_baselines.py

# evaluate the 5 saved final models on 100 test nights (a few minutes)
.venv\Scripts\python scripts/evaluate.py --runs dqn_memory_v3_crash20 --tag memory_v3_final

# render a quick 640x270 preview (larger --every = fewer rendered frames)
.venv\Scripts\python scripts/render_episode.py --policy dqn --run dqn_memory_v3_crash20 --seed 2 --night 1000021 --every 10 --fps 10 --width 640 --height 270 --out media/my_night.mp4

# interactive viewer: choose memory/no-memory, training seed, checkpoint and night
.venv\Scripts\python scripts/interactive_viewer.py

# fast live viewer (pygame, about 60 fps): smooth playback with live Q-values
.venv\Scripts\python scripts/watch.py
.venv\Scripts\python scripts/watch.py --run dqn_nomemory_v3_crash20 --seed 0 --night 1000011

# a quick 10-minute training run, just to see it learn (full runs take about 28 minutes each)
.venv\Scripts\python scripts/train.py --name my_test --seed 0 --total-steps 300000 --eval-every 30000
```

Interactive controls: `Space` pauses, `Right` advances one step while paused,
`Up`/`Down` change playback speed, `R` restarts the same night, `N` advances to the next
night seed, `F` hides/shows fog visually without changing the agent's observation, and
`Esc` quits. The viewer evaluates saved checkpoints; it does not train or alter them.

## Reproducing the results

```powershell
# 1. sanity checks: Gymnasium env checker is run inside; baselines on 100 test nights
.venv\Scripts\python scripts/check_baselines.py

# 2. train 5 seeds (in parallel) for the main agent and the no-memory variant (~28 min each on one CPU core)
.venv\Scripts\python scripts/run_seeds.py --name dqn_memory_v3_crash20 --seeds 0 1 2 3 4 --extra --total-steps 900000 --eval-every 30000 --learning-rate 0.00025 --lr-final-frac 0.1 --env rewards.crash=-20
.venv\Scripts\python scripts/run_seeds.py --name dqn_nomemory_v3_crash20 --seeds 0 1 2 3 4 --extra --total-steps 900000 --eval-every 30000 --learning-rate 0.00025 --lr-final-frac 0.1 --env rewards.crash=-20 --no-memory

# 3. final evaluation on 100 held-out test nights (final models, greedy policy)
.venv\Scripts\python scripts/evaluate.py --runs dqn_memory_v3_crash20 --tag memory_v3_final
.venv\Scripts\python scripts/evaluate.py --runs dqn_nomemory_v3_crash20 --no-memory --tag nomemory_v3_final

# 4. learning curves and training-stability plots
.venv\Scripts\python scripts/plot_curves.py --runs dqn_memory_v3_crash20 dqn_nomemory_v3_crash20 --labels "DQN with memory" "DQN without memory" --out figures/v3_final_memory_vs_nomemory

# 5. behaviour analysis (Q-values, nose use, GIFs) and videos
.venv\Scripts\python scripts/analyze_behavior.py --run dqn_memory_v3_crash20 --seed 2 --tag v3_final_memory_seed2
.venv\Scripts\python scripts/compare_variants.py --memory results/episodes_memory_v3_final.csv --no-memory results/episodes_nomemory_v3_final.csv
.venv\Scripts\python scripts/render_episode.py --policy dqn --run dqn_memory_v3_crash20 --seed 2 --night 1000021 --out media/video_dqn_memory.mp4
```

Lightweight curve data from the earlier controlled tests is also retained in `runs/`:

| Run | What it is |
|---|---|
| `dqn_memory_v3`, `dqn_nomemory_v3` | version 3, crash −10 (same command with `rewards.crash=-10`) |
| `dqn_memory_v3_g995`, `dqn_nomemory_v3_g995` | version 3, crash −20 and `--gamma 0.995` |
| `dqn_memory_lrdecay`, `dqn_nomemory_lrdecay` | earlier 200-unit route with learning-rate decay |
| `dqn_memory`, `dqn_nomemory` | earlier 200-unit route with a constant learning rate |

The environment defaults are version 3 (route 300, dawn 660). Older runs store their full
environment configuration in `config.json`, and every script rebuilds it from there.

## Seeds and evaluation protocol

* Training seeds: 0–4 (DQN initialisation, exploration and training nights).
* Validation nights (learning curves): seeds 2 000 000 – 2 000 019, greedy policy (ε = 0,
  `deterministic=True`), every 30k environment steps (20k in version 2).
* Test nights (final table): seeds 1 000 000 – 1 000 099, never used in training or
  validation.
* The reported agent is the **final model** of each seed; the best validation checkpoint is
  kept only for comparison.

## Files

```
rudolph/env.py          the environment
rudolph/baselines.py    random and hand-written policies
rudolph/render.py       the night-sky renderer (GIFs, video)
scripts/train.py        one DQN run (one seed)
scripts/run_seeds.py    several seeds in parallel
scripts/evaluate.py     final test-night evaluation, summary table
scripts/plot_curves.py  learning curves (mean + 95% bootstrap CI + every seed), TD loss, ε
scripts/analyze_behavior.py  Q-values vs. return, nose use, failure GIFs
scripts/compare_variants.py  paired per-seed memory vs. no-memory comparison
scripts/interactive_viewer.py live trained-agent viewer with Q-values and keyboard controls
scripts/watch.py             fast pygame viewer (same keys and Q-values, smooth playback)
scripts/render_episode.py    render one night to MP4/GIF/PNG
runs/                   final models plus configurations and learning-curve data
results/                evaluation tables
figures/                created by plot_curves.py (step 4 above); not included, the plots are in the report PDF
report/Rudolph_report.pdf  final report
```

## References

* Henderson et al., *Deep Reinforcement Learning that Matters*, AAAI 2018.
* Agarwal et al., *Deep Reinforcement Learning at the Edge of the Statistical Precipice*,
  NeurIPS 2021.
* Raffin et al., *Stable-Baselines3*, JMLR 2021. Towers et al., *Gymnasium*, 2024.
