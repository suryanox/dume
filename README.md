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
