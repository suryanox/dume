import mujoco
import numpy as np

from dume.motion.dance import Dance, axis_angle, multiply
from dume.motion.steps import MotionQueue, MotionStep
from dume.sim.g1 import Walker

TICK = 0.02


def yaw_of(quat: np.ndarray) -> float:
    w, x, y, z = quat
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def rotate(yaw: float, point: np.ndarray) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([c * point[0] - s * point[1], s * point[0] + c * point[1]])


class Stage:
    def __init__(self):
        self.dance = Dance()
        self.model = self.dance.model
        self.data = mujoco.MjData(self.model)
        self.queue = MotionQueue()
        self.caption = ("-", "listening")
        self.time = 0.0
        self.skill = "walk"
        self.active = Walker()
        self.yaw = 0.0
        self.shift = np.zeros(2)
        self._render()

    def show(self, heard: str, action: str) -> None:
        self.caption = (heard, action)

    def execute(self, steps: list[MotionStep]) -> None:
        self.queue.replace(steps)

    def step(self) -> None:
        command = self.queue.current(self.time)
        if command.skill != self.skill:
            self._switch(command.skill)

        self.active.step(command.velocity)
        self.time += TICK
        self._render()

    def _switch(self, skill: str) -> None:
        if skill == "dance":
            self.dance.reset()
            self.active = self.dance
        else:
            self.active = Walker()
        self.skill = skill

        start = self.active.data.qpos
        self.yaw = yaw_of(self.data.qpos[3:7]) - yaw_of(start[3:7])
        self.shift = self.data.qpos[:2] - rotate(self.yaw, start[:2])

    def _render(self) -> None:
        source = self.active.data.qpos
        pose = self.data.qpos
        if self.skill == "dance":
            pose[:] = source
        else:
            pose[:19] = source
            pose[19:] = self.dance.default[12:]

        pose[:2] = rotate(self.yaw, source[:2]) + self.shift
        pose[3:7] = multiply(axis_angle((0, 0, 1), self.yaw), source[3:7])
        mujoco.mj_forward(self.model, self.data)
