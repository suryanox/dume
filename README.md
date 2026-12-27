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
uv run mjpython -m dume.train.watch outputs/ppo_moving
```

### Policy results

50 fixed test runs, 500k training steps.

| Task | Controller | Success |
|---|---|---|
| 3 still obstacles | Scripted | 6% |
| 3 still obstacles | PPO | 94% |
| 3 moving obstacles | Scripted | 34% |
| 3 moving obstacles | PPO | 82% |
| 3 moving obstacles | PPO with the reward picked by the agent loop | 94% |

The agent's reward raises `reach_bonus` from 10 to 15. Hits stayed at 4%, falls went from 2% to 0%, and mean time dropped from 11.6 s to 10.3 s.

### Agent loop

100 validation runs, so these numbers are not comparable with the table above.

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

Each reward was trained with only one seed, so part of the gain may be luck.
