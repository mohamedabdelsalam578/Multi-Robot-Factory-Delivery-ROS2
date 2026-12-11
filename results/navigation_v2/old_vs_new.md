# Shipped vs retrained

## double_dqn / c
shipped A1 file (trained with huber 1): validation capture=0.0: reached 137, collisions 21; validation capture=0.5: reached 148, collisions 21; test capture=0.0: reached 126, collisions 18; test capture=0.5: reached 137, collisions 18
v2 installs: double_dqn_h1_c_s34_3000000.npz (validation capture 0.5: reached 153, collisions 20; test capture 0.5: reached 140, collisions 26)
### huber=1
- validation capture=0.0: retrain mean 132.8 [121.7, 143.9] (n=5); best retrained seed (this huber) seed 34 reached 140, collisions 20
- validation capture=0.5: retrain mean 140.6 [127.9, 153.3] (n=5); best retrained seed (this huber) seed 34 reached 153, collisions 20
- test capture=0.0: retrain mean 126.2 [117.2, 135.2] (n=5); best retrained seed (this huber) seed 34 reached 131, collisions 26
- test capture=0.5: retrain mean 135.8 [129.6, 142.0] (n=5); best retrained seed (this huber) seed 34 reached 140, collisions 26

### huber=10
- validation capture=0.0: retrain mean 136.0 [125.4, 146.6] (n=5); best retrained seed (this huber) seed 34 reached 143, collisions 14
- validation capture=0.5: retrain mean 136.6 [126.5, 146.7] (n=5); best retrained seed (this huber) seed 34 reached 144, collisions 14
- test capture=0.0: retrain mean 128.2 [120.3, 136.1] (n=5); best retrained seed (this huber) seed 34 reached 127, collisions 21
- test capture=0.5: retrain mean 128.4 [120.5, 136.3] (n=5); best retrained seed (this huber) seed 34 reached 128, collisions 21

## double_dqn / python
shipped A1 file (trained with huber 1): validation capture=0.0: reached 125, collisions 20; validation capture=0.5: reached 141, collisions 20; test capture=0.0: reached 116, collisions 11; test capture=0.5: reached 133, collisions 10
v2 installs: double_dqn_h1_python_s34_3000000.zip (validation capture 0.5: reached 149, collisions 32; test capture 0.5: reached 141, collisions 27)
### huber=1
- validation capture=0.0: retrain mean 128.4 [97.5, 159.3] (n=5); best retrained seed (this huber) seed 34 reached 148, collisions 32
- validation capture=0.5: retrain mean 131.0 [103.1, 158.9] (n=5); best retrained seed (this huber) seed 34 reached 149, collisions 32
- test capture=0.0: retrain mean 125.8 [94.2, 157.4] (n=5); best retrained seed (this huber) seed 34 reached 140, collisions 27
- test capture=0.5: retrain mean 129.4 [104.3, 154.5] (n=5); best retrained seed (this huber) seed 34 reached 141, collisions 27

### huber=10
- validation capture=0.0: retrain mean 110.8 [69.6, 152.0] (n=5); best retrained seed (this huber) seed 32 reached 139, collisions 18
- validation capture=0.5: retrain mean 111.4 [70.8, 152.0] (n=5); best retrained seed (this huber) seed 32 reached 139, collisions 18
- test capture=0.0: retrain mean 107.0 [69.6, 144.4] (n=5); best retrained seed (this huber) seed 32 reached 132, collisions 25
- test capture=0.5: retrain mean 108.2 [72.6, 143.8] (n=5); best retrained seed (this huber) seed 32 reached 132, collisions 25

## double_dqn / rust
shipped A1 file (trained with huber 1): validation capture=0.0: reached 137, collisions 21; validation capture=0.5: reached 148, collisions 21; test capture=0.0: reached 126, collisions 18; test capture=0.5: reached 137, collisions 18
v2 installs: double_dqn_h1_rust_s34_3000000.npz (validation capture 0.5: reached 153, collisions 20; test capture 0.5: reached 140, collisions 26)
### huber=1
- validation capture=0.0: retrain mean 140.0 (n=1); best retrained seed (this huber) seed 34 reached 140, collisions 20
- validation capture=0.5: retrain mean 153.0 (n=1); best retrained seed (this huber) seed 34 reached 153, collisions 20
- test capture=0.0: retrain mean 131.0 (n=1); best retrained seed (this huber) seed 34 reached 131, collisions 26
- test capture=0.5: retrain mean 140.0 (n=1); best retrained seed (this huber) seed 34 reached 140, collisions 26

### huber=10
- validation capture=0.0: retrain mean 136.5 [53.9, 219.1] (n=2); best retrained seed (this huber) seed 31 reached 143, collisions 20
- validation capture=0.5: retrain mean 136.5 [53.9, 219.1] (n=2); best retrained seed (this huber) seed 31 reached 143, collisions 20
- test capture=0.0: retrain mean 134.0 [108.6, 159.4] (n=2); best retrained seed (this huber) seed 31 reached 136, collisions 22
- test capture=0.5: retrain mean 134.0 [108.6, 159.4] (n=2); best retrained seed (this huber) seed 31 reached 136, collisions 22

## ppo / c
shipped A1 file (trained with huber 1): validation capture=0.0: reached 127, collisions 41; validation capture=0.5: reached 129, collisions 41; test capture=0.0: reached 105, collisions 57; test capture=0.5: reached 109, collisions 57
v2 installs: ppo_c_s31_3000000.npz (validation capture 0.5: reached 140, collisions 30; test capture 0.5: reached 133, collisions 33)
### huber=-
- validation capture=0.0: retrain mean 131.0 [121.4, 140.6] (n=5); best retrained seed (this huber) seed 31 reached 134, collisions 30
- validation capture=0.5: retrain mean 133.4 [125.1, 141.7] (n=5); best retrained seed (this huber) seed 31 reached 140, collisions 30
- test capture=0.0: retrain mean 126.6 [115.5, 137.7] (n=5); best retrained seed (this huber) seed 31 reached 128, collisions 33
- test capture=0.5: retrain mean 130.0 [121.2, 138.8] (n=5); best retrained seed (this huber) seed 31 reached 133, collisions 33

## ppo / python
shipped A1 file (trained with huber 1): validation capture=0.0: reached 154, collisions 23; validation capture=0.5: reached 155, collisions 23; test capture=0.0: reached 133, collisions 35; test capture=0.5: reached 137, collisions 35
v2 installs: ppo.zip (validation capture 0.5: reached 155, collisions 23; test capture 0.5: reached 137, collisions 35)
### huber=-
- validation capture=0.0: retrain mean 133.4 [122.4, 144.4] (n=5); best retrained seed (this huber) seed 34 reached 145, collisions 44
- validation capture=0.5: retrain mean 135.2 [125.5, 144.9] (n=5); best retrained seed (this huber) seed 34 reached 145, collisions 44
- test capture=0.0: retrain mean 121.0 [105.9, 136.1] (n=5); best retrained seed (this huber) seed 34 reached 134, collisions 42
- test capture=0.5: retrain mean 124.6 [113.4, 135.8] (n=5); best retrained seed (this huber) seed 34 reached 134, collisions 42

## ppo / rust
shipped A1 file (trained with huber 1): validation capture=0.0: reached 127, collisions 41; validation capture=0.5: reached 129, collisions 41; test capture=0.0: reached 105, collisions 57; test capture=0.5: reached 109, collisions 57
v2 installs: ppo_rust_s31_3000000.npz (validation capture 0.5: reached 140, collisions 30; test capture 0.5: reached 133, collisions 33)
### huber=-
- validation capture=0.0: retrain mean 132.0 [106.6, 157.4] (n=2); best retrained seed (this huber) seed 31 reached 134, collisions 30
- validation capture=0.5: retrain mean 135.5 [78.3, 192.7] (n=2); best retrained seed (this huber) seed 31 reached 140, collisions 30
- test capture=0.0: retrain mean 123.5 [66.3, 180.7] (n=2); best retrained seed (this huber) seed 31 reached 128, collisions 33
- test capture=0.5: retrain mean 130.0 [91.9, 168.1] (n=2); best retrained seed (this huber) seed 31 reached 133, collisions 33
