import json
import math
import os
import subprocess
import sys
import time

import numpy as np
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler
from stable_baselines3 import PPO

from dume.envs.reward import DEFAULTS
from dume.train.evaluate import evaluate

MODEL = "mlx-community/Qwen3-4B-4bit"
ROUNDS = 5
ATTEMPTS = 3
STEPS = 1_000_000
TRAINING_SEEDS = range(3)
VALIDATION_SEEDS = range(2000, 2100)
FINAL_SEEDS = range(4000, 4200)
RATES = ("success_rate", "hit_rate", "fall_rate", "timeout_rate")
BOUNDS = {
    "time_penalty": (0.0, 0.1),
    "reach_bonus": (5.0, 30.0),
    "hit_penalty": (5.0, 30.0),
    "near_penalty": (0.0, 0.5),
    "turn_penalty": (0.0, 0.05),
}
MEANINGS = {
    "time_penalty": "cost per step, higher makes the robot hurry",
    "reach_bonus": "reward for reaching the target",
    "hit_penalty": "cost of a collision",
    "near_penalty": "cost of being close to an obstacle",
    "turn_penalty": "cost of turning",
}
PROMPT = """You tune the reward of a robot that walks to a target while avoiding moving obstacles.
The goal is a higher success_rate. A run fails by hitting an obstacle, falling, or running out of time.
If timeout_rate is high, the robot is too cautious. If hit_rate is high, it is too reckless.

Best weights so far: {weights}
Their results: {result}
Every change tried so far, with its results:
{history}

Now choose a new value for {name} only.
It is the {meaning}. Allowed range: {low} to {high}. Current value: {current}.
Reply with only JSON, like {{"value": <number>}}"""


def average(results: list) -> dict:
    return {key: round(float(np.mean([result[key] for result in results])), 3) for key in RATES}


def score(path: str, seeds: range) -> dict:
    model = PPO.load(path, device="cpu")
    return evaluate(lambda observation: model.predict(observation, deterministic=True)[0], seeds)


def train_and_score(weights: dict, prefix: str) -> dict:
    env = os.environ | {"DUME_REWARD": json.dumps(weights)}
    results = []
    for seed in TRAINING_SEEDS:
        path = f"{prefix}_seed{seed}"
        subprocess.run(
            [sys.executable, "-m", "dume.train.ppo", path, str(STEPS), str(seed)],
            env=env, check=True, stdout=subprocess.DEVNULL,
        )
        results.append(score(path, VALIDATION_SEEDS))
        print(f"  seed {seed}: success {results[-1]['success_rate']}", flush=True)
    return average(results) | {"each": [result["success_rate"] for result in results]}


def final_score(prefix: str) -> dict:
    return average([score(f"{prefix}_seed{seed}", FINAL_SEEDS) for seed in TRAINING_SEEDS])


def parse(reply: str, name: str, weights: dict) -> dict | None:
    try:
        item = json.loads(reply[reply.index("{"): reply.rindex("}") + 1])
        value = float(item["value"])
    except (ValueError, TypeError, KeyError):
        return None
    if not math.isfinite(value):
        return None
    low, high = BOUNDS[name]
    return weights | {name: min(max(value, low), high)}


def describe(entry: dict) -> str:
    result = entry["result"]
    rates = ", ".join(f"{key} {result[key]:.2f}" for key in ("success_rate", "hit_rate", "timeout_rate"))
    verdict = "kept" if entry["kept"] else "rejected"
    return f"{entry['name']}={entry['weights'][entry['name']]}: {rates}, {verdict}"


def propose(llm, tokenizer, name: str, weights: dict, result: dict, history: list) -> dict | None:
    low, high = BOUNDS[name]
    content = PROMPT.format(
        weights=weights,
        result=result,
        history="\n".join(describe(entry) for entry in history) or "none",
        name=name,
        meaning=MEANINGS[name],
        low=low,
        high=high,
        current=weights[name],
    )
    messages = [{"role": "user", "content": content}]
    tried = [entry["weights"] for entry in history]

    for _ in range(ATTEMPTS):
        prompt = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False
        )
        reply = generate(llm, tokenizer, prompt=prompt, max_tokens=50, sampler=make_sampler(temp=0.8))
        print(f"  qwen: {name} {reply.strip()}", flush=True)
        proposal = parse(reply, name, weights)
        if proposal and proposal != weights and proposal not in tried:
            return proposal
        messages += [
            {"role": "assistant", "content": reply},
            {"role": "user", "content": "That is invalid or already tried. Choose a different value."},
        ]
    return None


def main() -> None:
    llm, tokenizer = load(MODEL)
    folder = f"outputs/agent_{time.strftime('%Y%m%d_%H%M')}"
    os.makedirs(folder, exist_ok=True)
    start_prefix = best_prefix = f"{folder}/round_0"
    best = dict(DEFAULTS)
    print("round 0: training", flush=True)
    result = train_and_score(best, best_prefix)
    print("round 0", result, flush=True)
    history = []
    names = list(BOUNDS)

    for round_number in range(1, ROUNDS + 1):
        name = names[(round_number - 1) % len(names)]
        proposal = propose(llm, tokenizer, name, best, result, history)
        if proposal is None:
            print(f"round {round_number}: no new idea for {name}", flush=True)
            continue

        print(f"round {round_number}: training {name}={proposal[name]}", flush=True)
        prefix = f"{folder}/round_{round_number}"
        candidate = train_and_score(proposal, prefix)
        kept = candidate["success_rate"] > result["success_rate"]
        print(f"round {round_number}", candidate, "kept" if kept else "rejected", flush=True)
        entry = {
            "round": round_number,
            "name": name,
            "weights": proposal,
            "result": candidate,
            "kept": kept,
        }
        history.append(entry)
        with open(f"{folder}/log.jsonl", "a") as log:
            log.write(json.dumps(entry) + "\n")

        if kept:
            best, result, best_prefix = proposal, candidate, prefix

    print("best models", best_prefix, best)
    print("final exam, starting reward", final_score(start_prefix))
    print("final exam, best reward", final_score(best_prefix))


if __name__ == "__main__":
    main()
