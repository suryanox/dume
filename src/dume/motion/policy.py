import numpy as np
import torch


class WalkingPolicy:
    DEFAULT_POSE = np.array([-0.1, 0, 0, 0.3, -0.2, 0] * 2, dtype=np.float32)
    ACTION_SCALE = 0.25
    COMMAND_SCALE = np.array([2.0, 2.0, 0.25])
    GAIT_PERIOD = 0.8

    def __init__(self, path: str):
        self.network = torch.jit.load(path)
        self.action = np.zeros(12, dtype=np.float32)

    def target_pose(self, qpos: np.ndarray, qvel: np.ndarray, command: np.ndarray, time: float) -> np.ndarray:
        observation = torch.from_numpy(self._observe(qpos, qvel, command, time))
        with torch.no_grad():
            self.action = self.network(observation.unsqueeze(0)).numpy().squeeze()
        return self.action * self.ACTION_SCALE + self.DEFAULT_POSE

    def _observe(self, qpos: np.ndarray, qvel: np.ndarray, command: np.ndarray, time: float) -> np.ndarray:
        w, x, y, z = qpos[3:7]
        gravity = [2 * (-z * x + w * y), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)]
        phase = 2 * np.pi * (time % self.GAIT_PERIOD) / self.GAIT_PERIOD

        return np.concatenate([
            qvel[3:6] * 0.25,
            gravity,
            command * self.COMMAND_SCALE,
            qpos[7:] - self.DEFAULT_POSE,
            qvel[6:] * 0.05,
            self.action,
            [np.sin(phase), np.cos(phase)],
        ]).astype(np.float32)
