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
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else STEPS
    names = sys.argv[2:] or list(REWARDS)
    rates = {name: [] for name in names}
    for seed in SEEDS:
        for name in names:
            path = f"outputs/compare/{steps}/{name}_seed{seed}"
            print(f"training {name} seed {seed} for {steps} steps", flush=True)
            subprocess.run(
                [sys.executable, "-m", "dume.train.ppo", path, str(steps), str(seed)],
                env=os.environ | {"DUME_REWARD": json.dumps(REWARDS[name])},
                check=True,
                stdout=subprocess.DEVNULL,
            )
            result = score(path, COMPARE_SEEDS)
            rates[name].append(result["success_rate"])
            print(name, seed, result, flush=True)
            entry = {"reward": name, "seed": seed, "steps": steps, "result": result}
            with open("outputs/compare/log.jsonl", "a") as log:
                log.write(json.dumps(entry) + "\n")

    for name, values in rates.items():
        print(f"{name}: each {values}, mean {np.mean(values):.3f}")


if __name__ == "__main__":
    main()
