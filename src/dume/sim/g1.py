import mujoco
import numpy as np

from dume.commands import Command
from dume.motion.policy import WalkingPolicy


class G1:
    TIMESTEP = 0.002
    POLICY_INTERVAL = 10
    KP = np.array([100, 100, 100, 150, 40, 40] * 2)
    KD = np.array([2, 2, 2, 4, 2, 2] * 2)

    def __init__(self, scene: str, policy: WalkingPolicy):
        self.model = mujoco.MjModel.from_xml_path(scene)
        self.model.opt.timestep = self.TIMESTEP
        self.data = mujoco.MjData(self.model)
        self.policy = policy
        self.target = policy.DEFAULT_POSE.copy()
        self.command = np.array(Command.STOP.velocity)
        self.steps = 0

    def execute(self, command: Command) -> None:
        self.command = np.array(command.velocity)

    def step(self) -> None:
        qpos, qvel = self.data.qpos, self.data.qvel
        self.data.ctrl[:] = (self.target - qpos[7:]) * self.KP - qvel[6:] * self.KD
        mujoco.mj_step(self.model, self.data)
        self.steps += 1

        if self.steps % self.POLICY_INTERVAL == 0:
            self.target = self.policy.target_pose(qpos, qvel, self.command, self.steps * self.TIMESTEP)
