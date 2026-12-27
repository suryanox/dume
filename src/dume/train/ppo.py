import sys

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from dume.envs.walk_to import WalkToEnv

torch.set_num_threads(1)

WORKERS = 8
STEPS = 500_000
OUTPUT = "outputs/ppo_moving"


def main() -> None:
    output = sys.argv[1] if len(sys.argv) > 1 else OUTPUT
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else STEPS
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    env = make_vec_env(
        WalkToEnv,
        n_envs=WORKERS,
        seed=seed * 100,
        vec_env_cls=SubprocVecEnv,
        monitor_kwargs={"info_keywords": ("is_success",)},
    )
    model = PPO(
        "MlpPolicy",
        env,
        n_steps=256,
        batch_size=256,
        ent_coef=0.005,
        device="cpu",
        seed=seed,
        verbose=1,
    )
    model.learn(total_timesteps=steps)
    model.save(output)


if __name__ == "__main__":
    main()
