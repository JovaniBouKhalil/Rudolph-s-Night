# Key-state Q-values: dqn_memory_v3_crash20, seed 2

Values come from the final greedy network on held-out test nights.

## Searching: target unknown

Night 1000000, step 0; altitude 0.551, clearance 0.100, target distance 32.29, fog 0.33, battery 1.00, visible=False, known=False, staleness=-1.

| Action | Q-value |
|---|---:|
| Climb+Bright | 19.775 |
| Level+Bright | 19.755 |
| Climb+Dim | 19.648 |
| Level+Dim | 19.639 |
| Dive+Bright | 19.575 |
| Dive+Dim | 19.469 |
| Climb+Bright+Throw | 19.404 |
| Dive+Bright+Throw | 19.126 |
| Level+Dim+Throw | 18.976 |
| Climb+Dim+Throw | 18.907 |
| Level+Bright+Throw | 18.889 |
| Dive+Dim+Throw | 18.206 |

## Uncertain: stale hidden estimate

Night 1000000, step 26; altitude 0.648, clearance 0.100, target distance 11.95, fog 0.85, battery 0.98, visible=False, known=True, staleness=25.

| Action | Q-value |
|---|---:|
| Level+Dim | 26.023 |
| Level+Bright | 25.952 |
| Climb+Dim | 25.929 |
| Climb+Bright | 25.840 |
| Dive+Bright | 25.644 |
| Dive+Dim | 25.633 |
| Climb+Bright+Throw | 25.388 |
| Level+Dim+Throw | 25.142 |
| Climb+Dim+Throw | 25.107 |
| Dive+Bright+Throw | 25.059 |
| Level+Bright+Throw | 24.994 |
| Dive+Dim+Throw | 24.333 |

## Approach: target visible and near

Night 1000000, step 38; altitude 0.696, clearance 0.100, target distance 2.72, fog 1.00, battery 0.94, visible=True, known=True, staleness=0.

| Action | Q-value |
|---|---:|
| Level+Dim | 28.505 |
| Level+Bright | 28.482 |
| Climb+Dim | 28.330 |
| Climb+Bright | 28.148 |
| Dive+Bright | 28.022 |
| Dive+Dim | 27.977 |
| Climb+Bright+Throw | 27.695 |
| Dive+Bright+Throw | 27.515 |
| Climb+Dim+Throw | 27.418 |
| Level+Bright+Throw | 27.345 |
| Level+Dim+Throw | 27.345 |
| Dive+Dim+Throw | 26.531 |

## Safety: low clearance

Night 1000000, step 345; altitude 0.287, clearance 0.078, target distance 29.77, fog 0.10, battery 0.06, visible=True, known=True, staleness=0.

| Action | Q-value |
|---|---:|
| Dive+Bright | 8.367 |
| Level+Dim | 8.246 |
| Level+Bright | 8.126 |
| Climb+Bright | 7.989 |
| Dive+Dim | 7.957 |
| Climb+Dim | 7.890 |
| Dive+Bright+Throw | 5.058 |
| Dive+Dim+Throw | 5.040 |
| Level+Bright+Throw | 4.624 |
| Level+Dim+Throw | 4.542 |
| Climb+Bright+Throw | 4.427 |
| Climb+Dim+Throw | 4.389 |
