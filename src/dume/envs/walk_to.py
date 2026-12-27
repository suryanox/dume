import gymnasium as gym
import numpy as np
from gymnasium import spaces

from dume.envs.reward import reward
from dume.sim.g1 import Walker
from dume.sim.stage import TICK, rotate, yaw_of

LOW = np.array([-0.4, -0.4, -0.8])
HIGH = np.array([0.8, 0.4, 0.8])
TICKS_PER_ACTION = 10
MAX_ACTIONS = 100
REACHED = 0.3
FALLEN = 0.5
OBSTACLES = 3
HIT = 0.4
SPEED = 0.25


class WalkToEnv(gym.Env):
    def __init__(self):
        self.walker = Walker()
        self.action_space = spaces.Box(-1.0, 1.0, (3,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (20,), np.float32)
        self.on_tick = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.walker.reset()
        angle = self.np_random.uniform(-np.pi, np.pi)
        radius = self.np_random.uniform(1.5, 3.0)
        self.goal = radius * np.array([np.cos(angle), np.sin(angle)])
        side = np.array([-self.goal[1], self.goal[0]]) / radius
        spread = np.array([0.6, 1.0, 1.0])
        along = self.np_random.uniform(0.3, 0.7, OBSTACLES)
        across = self.np_random.uniform(-spread, spread)
        self.obstacles = along[:, None] * self.goal + across[:, None] * side
        self.velocities = self.np_random.uniform(-SPEED, SPEED, (OBSTACLES, 2))
        self.previous = np.zeros(3)
        self.count = 0
        self.distance = self._distance()
        return self._observe(), {}

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        command = np.where(action > 0, action * HIGH, -action * LOW)
        for _ in range(TICKS_PER_ACTION):
            self.walker.step(command)
            self.obstacles = self.obstacles + self.velocities * TICK
            if self.on_tick:
                self.on_tick()
        self.previous = action
        self.count += 1

        distance = self._distance()
        progress = self.distance - distance
        self.distance = distance

        offsets = self.obstacles - self.walker.data.qpos[:2]
        nearest = float(np.linalg.norm(offsets, axis=1).min())
        hit = nearest < HIT
        fallen = bool(self.walker.data.qpos[2] < FALLEN)
        reached = distance < REACHED and not (hit or fallen)
        value = reward(progress, nearest, action, reached, hit, fallen)

        terminated = bool(reached or hit or fallen)
        truncated = self.count >= MAX_ACTIONS
        info = {"is_success": bool(reached), "hit": hit, "fallen": fallen}
        return self._observe(), float(value), terminated, truncated, info

    def _distance(self) -> float:
        return float(np.linalg.norm(self.goal - self.walker.data.qpos[:2]))

    def _observe(self) -> np.ndarray:
        qpos, qvel = self.walker.data.qpos, self.walker.data.qvel
        yaw = yaw_of(qpos[3:7])
        offsets = self.obstacles - qpos[:2]
        order = np.argsort(np.linalg.norm(offsets, axis=1))
        return np.concatenate([
            rotate(-yaw, self.goal - qpos[:2]),
            rotate(-yaw, qvel[:2]),
            [qvel[5]],
            self.previous,
            *[rotate(-yaw, offset) for offset in offsets[order]],
            *[rotate(-yaw, velocity) for velocity in self.velocities[order]],
        ]).astype(np.float32)


if __name__ == "__main__":
    from stable_baselines3.common.env_checker import check_env

    check_env(WalkToEnv())
    print("environment ok")
