# dume
Experiments in training a simulated humanoid, built with MuJoCo, PPO and a local language model.

## Can a local model improve the robot's training?

The robot could already walk. I wanted it to reach a target while avoiding three obstacles, and then see if a language model could make it better at that by changing how it is scored.

![Experiment](exp1.gif)

### What I built

- A task in MuJoCo: walk to a target within 20 seconds without touching the obstacles. The obstacles are circles on the floor.
- A small policy, trained with PPO (Stable-Baselines3), that tells the walking model how fast to move and turn.
- A loop where Qwen3-4B, running on my Mac, changes one number in the reward. The robot is retrained, and the change is kept only if it succeeds more often.

A **seed** fixes the randomness in a training run. Same settings with a different seed gives a different robot, so one good run can be luck.

### What happened

![Success rates across the experiment, with the win that did not hold and the gain from longer training circled](results.svg)

1. **Hand-written rule vs PPO.** With moving obstacles, a simple "face the target and walk" rule succeeded 34% of the time. PPO, trained for 500k steps, reached 82%.
2. **First win.** The loop raised the bonus for reaching the target, and success went from 82% to 94%.
3. **It did not hold.** I trained both rewards with 3 seeds. The new one averaged 59% and the old one 63%. The 94% was mostly luck.
4. **Training longer helped.** With 1M steps instead of 500k, the average went from 63% to 86.5%.
5. **Agentic loop again**, with 1M steps and 3 seeds per change. The agent's pick scored 91.5% against 88.2% for the original reward. That gap is smaller than the gap between seeds, so I don't count it.

The agent did not find a better reward. The real gain came from more training, and testing with several seeds is what showed it.

Scores are not all from the same test runs: steps 1 and 2 use 50, steps 3 to 5 use 200. Compare numbers within a step, or between steps 3 and 4.

## Try it

Run `make run` once first. It downloads the G1 models and policies into `assets/`, which git ignores.

```bash
uv run python -m dume.train.ppo outputs/ppo_moving 1000000
uv run mjpython -m dume.train.watch outputs/ppo_moving
uv run python -m dume.train.compare 1000000 starting
uv run python -m dume.train.agent
```

The last command takes about two hours on an M5 MacBook Air.

## Voice control

`make run` also lets you give the robot spoken orders, such as "walk forward", "turn around", "dance" or "stop".

![Demo](demo.gif)

## Credits

- walking: [Unitree RL Gym](https://github.com/unitreerobotics/unitree_rl_gym)
- dancing: [g1-dance-from-video](https://github.com/diaskabdualiev/g1-dance-from-video), with the model from [Unitree RL Mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab)
