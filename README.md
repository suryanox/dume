# dume
Simulated humanoid that takes spoken orders, built with MuJoCo and local speech and language models.

## Run

```bash
make run
```

Then say "walk forward", "step left", "turn around", "dance" or "stop" etc.


## Demo

![Demo](demo.gif)

The first run downloads the G1 models and policies into `assets/`, which git ignores:

- walking: [Unitree RL Gym](https://github.com/unitreerobotics/unitree_rl_gym)
- dancing: [g1-dance-from-video](https://github.com/diaskabdualiev/g1-dance-from-video), with the model from [Unitree RL Mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab)

## Self-improving robot gym (work in progress)

The robot learns to walk to a target without hitting obstacles. A PPO policy picks the walking speeds, and a local Qwen model suggests reward changes. A change is kept only if the robot does better on fixed test runs.

```bash
uv run python -m dume.train.ppo
uv run python -m dume.train.evaluate outputs/ppo_moving
uv run python -m dume.train.agent
uv run python -m dume.train.compare
uv run mjpython -m dume.train.watch outputs/ppo_moving
```

### Policy results

50 fixed test runs, 500k training steps, one training seed.

| Task | Controller | Success |
|---|---|---|
| 3 still obstacles | Scripted | 6% |
| 3 still obstacles | PPO | 94% |
| 3 moving obstacles | Scripted | 34% |
| 3 moving obstacles | PPO, starting reward | 82% |
| 3 moving obstacles | PPO, reward picked by the agent loop | 94% |

The 94% did not hold up as a reward improvement. See the 3-seed check below.

### Agent loop

100 validation runs, 500k training steps, one training seed per reward.

| Reward tried | Success | Hit | Timeout | Verdict |
|---|---|---|---|---|
| Starting reward | 78% | 12% | 10% | baseline |
| `time_penalty` 0.015 | 72% | 6% | 22% | rejected |
| `reach_bonus` 15 | 84% | 7% | 9% | kept |
| + `hit_penalty` 12 | 72% | 9% | 19% | rejected |
| + `near_penalty` 0.1 | 72% | 13% | 14% | rejected |
| + `turn_penalty` 0.02 | 72% | 7% | 21% | rejected |
| + `time_penalty` 0.015 | 68% | 9% | 23% | rejected |
| `reach_bonus` 18 | 70% | 5% | 25% | rejected |
| + `hit_penalty` 15 | 55% | 7% | 38% | rejected |
| + `near_penalty` 0.2 | 75% | 18% | 7% | rejected |
| + `turn_penalty` 0.03 | 72% | 17% | 11% | rejected |

Rows marked `+` are changes on top of `reach_bonus` 15.

### 3-seed checks

200 new runs.

| Reward | Training steps | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|---|
| Starting | 500k | 71% | 56.5% | 62.5% | 63% |
| `reach_bonus` 15 | 500k | 79.5% | 30.5% | 67% | 59% |
| Starting | 1M | 90% | 93% | 76.5% | 86.5% |

At 500k the training seed changes the result more than the reward does. Doubling the training steps raised success on every seed, though the seeds still differ by up to 16.5 points.
