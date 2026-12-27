import json
import os
import subprocess
import sys

import numpy as np

from dume.envs.reward import DEFAULTS
from dume.train.agent import score

REWARDS = {
    "starting": DEFAULTS,
    "reach_bonus_15": DEFAULTS | {"reach_bonus": 15.0},
}
SEEDS = range(3)
STEPS = 500_000
COMPARE_SEEDS = range(3000, 3200)


def main() -> None:
    rates = {name: [] for name in REWARDS}
    for seed in SEEDS:
        for name, weights in REWARDS.items():
            path = f"outputs/compare/{name}_seed{seed}"
            print(f"training {name} seed {seed}", flush=True)
            subprocess.run(
                [sys.executable, "-m", "dume.train.ppo", path, str(STEPS), str(seed)],
                env=os.environ | {"DUME_REWARD": json.dumps(weights)},
                check=True,
                stdout=subprocess.DEVNULL,
            )
            result = score(path, COMPARE_SEEDS)
            rates[name].append(result["success_rate"])
            print(name, seed, result, flush=True)
            with open("outputs/compare/log.jsonl", "a") as log:
                log.write(json.dumps({"reward": name, "seed": seed, "result": result}) + "\n")

    for name, values in rates.items():
        print(f"{name}: each {values}, mean {np.mean(values):.3f}")


if __name__ == "__main__":
    main()
