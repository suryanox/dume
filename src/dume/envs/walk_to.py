import gymnasium as gym
import numpy as np
from gymnasium import spaces

from dume.sim.g1 import Walker
from dume.sim.stage import rotate, yaw_of

LOW = np.array([-0.4, -0.4, -0.8])
HIGH = np.array([0.8, 0.4, 0.8])
TICKS_PER_ACTION = 10
MAX_ACTIONS = 100
REACHED = 0.3
FALLEN = 0.5


class WalkToEnv(gym.Env):
    def __init__(self):
        self.walker = Walker()
        self.action_space = spaces.Box(-1.0, 1.0, (3,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (8,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.walker.reset()
        angle = self.np_random.uniform(-np.pi, np.pi)
        radius = self.np_random.uniform(1.5, 3.0)
        self.goal = radius * np.array([np.cos(angle), np.sin(angle)])
        self.previous = np.zeros(3)
        self.count = 0
        self.distance = self._distance()
        return self._observe(), {}

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        command = np.where(action > 0, action * HIGH, -action * LOW)
        for _ in range(TICKS_PER_ACTION):
            self.walker.step(command)
        self.previous = action
        self.count += 1

        distance = self._distance()
        reward = self.distance - distance - 0.01
        self.distance = distance

        reached = distance < REACHED
        fallen = self.walker.data.qpos[2] < FALLEN
        reward += 10.0 * reached - 10.0 * fallen

        terminated = bool(reached or fallen)
        truncated = self.count >= MAX_ACTIONS
        info = {"is_success": bool(reached and not fallen)}
        return self._observe(), float(reward), terminated, truncated, info

    def _distance(self) -> float:
        return float(np.linalg.norm(self.goal - self.walker.data.qpos[:2]))

    def _observe(self) -> np.ndarray:
        qpos, qvel = self.walker.data.qpos, self.walker.data.qvel
        yaw = yaw_of(qpos[3:7])
        return np.concatenate([
            rotate(-yaw, self.goal - qpos[:2]),
            rotate(-yaw, qvel[:2]),
            [qvel[5]],
            self.previous,
        ]).astype(np.float32)


if __name__ == "__main__":
    from stable_baselines3.common.env_checker import check_env

    check_env(WalkToEnv())
    print("environment ok")