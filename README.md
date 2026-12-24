# dume
Simulated humanoid that takes spoken orders, built with MuJoCo and local speech and language models.

# Run

```bash
make walk
```

The first run downloads the G1 model and walking policy from [Unitree RL Gym](https://github.com/unitreerobotics/unitree_rl_gym) into `assets/`, which git ignores.

# Test

## Speech Only

```bash
uv run python -m dume.speech.listen
```
