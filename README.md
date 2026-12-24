# dume
Simulated robot arm that takes spoken orders, built with MuJoCo and local speech and language models.

## Setup

    uv sync
    uv run python -m mujoco.viewer --mjcf=assets/franka_emika_panda/scene.xml

The Panda model in `assets/franka_emika_panda` comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) and keeps its own license.
