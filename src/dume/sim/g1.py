import mujoco
import numpy as np

from dume.motion.policy import WalkingPolicy


class Walker:
    TIMESTEP = 0.002
    SUBSTEPS = 10
    KP = np.array([100, 100, 100, 150, 40, 40] * 2)
    KD = np.array([2, 2, 2, 4, 2, 2] * 2)

    def __init__(self, scene: str = "assets/g1/scene.xml", policy: str = "assets/g1/motion.pt"):
        self.model = mujoco.MjModel.from_xml_path(scene)
        self.model.opt.timestep = self.TIMESTEP
        self.data = mujoco.MjData(self.model)
        self.policy = WalkingPolicy(policy)
        self.target = self.policy.DEFAULT_POSE.copy()
        self.time = 0.0

    def step(self, velocity: np.ndarray) -> None:
        qpos, qvel = self.data.qpos, self.data.qvel
        for _ in range(self.SUBSTEPS):
            self.data.ctrl[:] = (self.target - qpos[7:]) * self.KP - qvel[6:] * self.KD
            mujoco.mj_step(self.model, self.data)
        self.time += self.SUBSTEPS * self.TIMESTEP
        self.target = self.policy.target_pose(qpos, qvel, velocity, self.time)

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.policy.action = np.zeros(12, dtype=np.float32)
        self.target = self.policy.DEFAULT_POSE.copy()
        self.time = 0.0