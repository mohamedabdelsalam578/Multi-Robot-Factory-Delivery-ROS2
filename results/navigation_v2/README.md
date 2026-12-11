# Navigation v2 retrain (3M steps, five seeds)

## How it was measured

Five seeds **31–35**, **3 000 000** training steps, **200** validation and **200** test
episodes (`navigation_arenas` layouts 500–509 / 1000–1009). Selection uses **validation
only**; test is reported after the choice. Means and Student-t **95 % intervals** over
seeds are in `summary.csv` / `summary.md`. Per-file rows are in `seeds_native.csv` (C/Rust)
and `seeds_python.csv` (SB3). Assignment-1 baselines are in `shipped.csv`.
`chosen.json` is the best retrained seed per (algorithm, backend, huber) on
validation capture 0.5; `v2.json` is the one file each v2 mode installs, chosen per
(algorithm, backend) among the shipped file and all 3M retrains. Capture and
zone-folded collisions match `score`.

## Five-seed test results (reached of 200)

From `summary.csv` at 3 000 000 steps, test arenas:

| Learner | capture 0 | capture 0.5 | collisions (cap 0) |
| --- | ---: | ---: | ---: |
| C Double DQN huber 1 | 126.2 [117.2, 135.2] | 135.8 [129.6, 142.0] | 25.6 |
| C Double DQN huber 10 | 128.2 [120.3, 136.1] | 128.4 [120.5, 136.3] | 20.0 |
| C PPO | 126.6 [115.5, 137.7] | 130.0 [121.2, 138.8] | 32.2 |
| SB3 Double DQN huber 1 | 125.8 [94.2, 157.4] | 129.4 [104.3, 154.5] | 31.0 |
| SB3 Double DQN huber 10 | 107.0 [69.6, 144.4] | 108.2 [72.6, 143.8] | 23.6 |
| SB3 PPO | 121.0 [105.9, 136.1] | 124.6 [113.4, 135.8] | 34.2 |

Rust is bit-identical to C on the seeds trained on both (`seeds_native.csv`); only seeds
31–32 (huber 10 / PPO) plus huber-1 seed 34 are present for Rust so far.

SB3 Double DQN huber 1, validation capture 0.5 per seed (`seeds_python.csv`): 31→92,
32→134, 33→141, 34→149, 35→139.

## Budget curve

`budget_curve.png` (from seed 31 C runs at 0.5M / 1M / 2M / 3M in `seeds_native.csv`).
**Double DQN’s score is not monotonic in the training budget.** Huber-1 validation reached
(capture 0) was 114 → **57** → 159 → 127; huber 10 was 85 → 127 → 101 → 143. The earlier
README of the previous commit recorded a “KEEP Huber 10” decision at 1M because huber 1
was in that trough (see 1M section below).

## Conclusions

At 3M over five C seeds, Huber 10 does **not** raise goals reached versus Huber 1; it gives
somewhat fewer collisions (~20 vs ~26). On SB3 Double DQN the opposite holds for reached:
huber 1 test means (125.8 / 129.4) sit above huber 10 (107.0 / 108.2), with more collisions.
Huber stays an option; v2 picks it only when that file wins validation capture 0.5
(C/Rust and SB3 Double DQN v2 picked **huber 1, seed 34**). Capture 0.5 m helps huber-1
policies and does almost nothing for huber-10. The best SB3 PPO file on validation
capture 0.5 is below the shipped zip (seed 34: 145 vs 155), so `v2.json` keeps
`ppo.zip`. For Double DQN, seed 34 huber 1 reaches 149 vs shipped 141, so
`double_dqn_v2.zip` is installed (`old_vs_new.md` / `v2.json`).

## Shipped vs retrained / v2 modes

See `old_vs_new.md` and `v2.json`. Installed mapping: `config/navigation_v2.yaml`.

| Mode | Weight | Why |
| --- | --- | --- |
| `double_dqn_v2` | `double_dqn_v2.zip` (h1 s34) | Val capture 0.5: 149 > shipped 141 |
| `ppo_v2` | shipped `ppo.zip` | Best retrain 145 < shipped 155 |
| `double_dqn_c_v2` / `_rust_v2` | `*_h1_*_s34_3000000.npz` | Best among shipped + 3M |
| `ppo_c_v2` / `ppo_rust_v2` | `ppo_*_s31_3000000.npz` | Same rule |

## Limits

Budget curve: one seed per step count. Rust coverage is partial (see above). C and Rust
weights match when both exist.

## 1M ablation (short)

From the README of the previous commit and `ablation_1M.csv`: **KEEP** capture 0.5 m;
**DROP** frame stacks, trap curriculum, and training-loop rules. At 1M Huber 10 was far
ahead on seeds **31** (127 vs 57, `ablation_1M.csv` / `seeds_native.csv`) and **33**
(122 vs 71, table below from the previous commit’s README), and reached **121** on seed
**32** (Huber 10 only, `ablation_1M.csv`). The 3M five-seed table above revises the Huber
default for v2 selection.

Builder’s seed-33 Double DQN Huber check (previous commit README; not in `ablation_1M.csv`):

| Config | capture | reached | collisions | timeouts |
| --- | ---: | ---: | ---: | ---: |
| DQN huber=1 | 0 | 71 | 31 | 96 |
| DQN huber=1 | 0.5 | 106 | 31 | 61 |
| DQN huber=10 | 0 | 122 | 24 | 53 |
| DQN huber=10 | 0.5 | 122 | 24 | 53 |
