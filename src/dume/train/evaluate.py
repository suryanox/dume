import sys
from collections.abc import Callable

import numpy as np
from stable_baselines3 import PPO

from dume.envs.walk_to import TICKS_PER_ACTION, WalkToEnv
from dume.policies.scripted import scripted
from dume.sim.stage import TICK

TEST_SEEDS = range(1000, 1050)


def evaluate(policy: Callable[[np.ndarray], np.ndarray], seeds: range = TEST_SEEDS) -> dict:
    env = WalkToEnv()
    times, falls, hits, timeouts = [], 0, 0, 0
    for seed in seeds:
        observation, _ = env.reset(seed=seed)
        done = False
        while not done:
            observation, _, terminated, truncated, info = env.step(policy(observation))
            done = terminated or truncated
        if info["is_success"]:
            times.append(env.count * TICKS_PER_ACTION * TICK)
        else:
            falls += info["fallen"]
            hits += info["hit"]
            timeouts += not terminated

    return {
        "success_rate": len(times) / len(seeds),
        "fall_rate": falls / len(seeds),
        "hit_rate": hits / len(seeds),
        "timeout_rate": timeouts / len(seeds),
        "mean_seconds": float(np.mean(times)) if times else None,
    }


if __name__ == "__main__":
    if len(sys.argv) > 1:
        model = PPO.load(sys.argv[1], device="cpu")
        print(evaluate(lambda observation: model.predict(observation, deterministic=True)[0]))
    else:
        print(evaluate(scripted))
