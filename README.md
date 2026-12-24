# dume
Simulated humanoid that takes spoken orders, built with MuJoCo and local speech and language models.

## Run

```bash
make walk
```

Then say "walk forward", "turn left", "turn right" or "stop".

The first run downloads the G1 model and walking policy from [Unitree RL Gym](https://github.com/unitreerobotics/unitree_rl_gym) into `assets/`, which git ignores.

## Layout

```
src/dume/
├── __main__.py    viewer and simulation loop
├── pipeline.py    microphone → transcriber → intent → command
├── commands.py
├── speech/
├── intent/
├── motion/        walking policy
└── sim/           G1 robot
```
