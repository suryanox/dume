# dume
Simulated robot arm that takes spoken orders, built with MuJoCo and local speech and language models.

## Setup

    uv sync
    uvx mujoco-menagerie view franka_emika_panda

The Panda model comes from the [`mujoco-menagerie`](https://pypi.org/project/mujoco-menagerie/) package, which downloads it on first use. In code, `dume.sim.scene.load_spec()` returns the editable scene.
