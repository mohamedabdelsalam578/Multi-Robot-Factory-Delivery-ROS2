# Navigation v2 ablation (1M steps)

Measured on the C Double DQN / PPO learners (seeds 31 and 32, plus PPO today settings
on seed 33 in rows 130–135; 200 validation episodes; review rows in `ablation_1M.csv`).
Keep/drop follows the project rule: options that do not help on validation are dropped
and are not in the code.

| Option | Decision | Numbers |
| --- | --- | --- |
| A2 Huber δ=10 | KEEP | DQN reached 57→127 (seed 31) and 121 (seed 32) of 200 |
| A1 capture 0.5 m | KEEP | Never hurt reached/collisions in paired evals; today's DQN 57→86 reached |
| B frames=4 | DROP | DQN 69 and 75 at 1M; PPO within noise; ~2× train time |
| C trap curriculum | DROP | Hurts both seeds; U-trap generator defective |
| D training-loop rules | DROP | With rules off at eval: DQN 23–95 and PPO 58–118 collisions of 200; DQN (b) seed 31 is the exception (136/33) against seed 32 (91/75); drop rests on stalls (40–62% of steps blocked with rules on) |

The builder's seed-33 DQN huber check (not the PPO seed-33 rows in the CSV):

| Config | capture | reached | collisions | timeouts |
| --- | ---: | ---: | ---: | ---: |
| DQN huber=1 | 0 | 71 | 31 | 96 |
| DQN huber=1 | 0.5 | 106 | 31 | 61 |
| DQN huber=10 | 0 | 122 | 24 | 53 |
| DQN huber=10 | 0.5 | 122 | 24 | 53 |
