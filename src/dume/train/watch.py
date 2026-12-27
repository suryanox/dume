import sys
import time

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO

from dume.envs.walk_to import HIT, REACHED, WalkToEnv
from dume.sim.stage import TICK
from dume.train.evaluate import TEST_SEEDS

RUNS = 5


def draw(scene: mujoco.MjvScene, env: WalkToEnv) -> None:
    discs = [(env.goal, REACHED, (0, 0.4, 1, 0.8))]
    discs += [(obstacle, HIT, (1, 0.2, 0.2, 0.35)) for obstacle in env.obstacles]
    for geom, (point, radius, color) in zip(scene.geoms, discs):
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_CYLINDER,
            np.array([radius, 0.01, 0]),
            np.array([point[0], point[1], 0.01]),
            np.eye(3).flatten(),
            np.array(color, dtype=np.float32),
        )
    scene.ngeom = len(discs)


def caption(viewer, run: int, result: str) -> None:
    viewer.set_texts((
        mujoco.mjtFontScale.mjFONTSCALE_200,
        mujoco.mjtGridPos.mjGRID_TOPLEFT,
        "Run\nResult",
        f"{run} of {RUNS}\n{result}",
    ))


def outcome(info: dict) -> str:
    if info["is_success"]:
        return "reached"
    if info["hit"]:
        return "hit an obstacle"
    if info["fallen"]:
        return "fell"
    return "out of time"


def main() -> None:
    model = PPO.load(sys.argv[1], device="cpu")
    env = WalkToEnv()

    with mujoco.viewer.launch_passive(
        env.walker.model, env.walker.data, show_left_ui=False, show_right_ui=False
    ) as viewer:
        deadline = time.time()

        def show() -> None:
            nonlocal deadline
            with viewer.lock():
                draw(viewer.user_scn, env)
            viewer.sync()
            deadline += TICK
            time.sleep(max(0, deadline - time.time()))

        env.on_tick = show
        for run, seed in enumerate(TEST_SEEDS[:RUNS], start=1):
            if not viewer.is_running():
                break
            observation, _ = env.reset(seed=seed)
            with viewer.lock():
                viewer.cam.lookat[:] = [*(env.goal / 2), 0]
                viewer.cam.distance = 7
                viewer.cam.azimuth = np.degrees(np.arctan2(env.goal[1], env.goal[0]))
                viewer.cam.elevation = -65
            caption(viewer, run, "walking")
            deadline = time.time()
            done = False
            while not done and viewer.is_running():
                action = model.predict(observation, deterministic=True)[0]
                observation, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
            if done:
                caption(viewer, run, outcome(info))
                viewer.sync()
                time.sleep(2)


if __name__ == "__main__":
    main()
