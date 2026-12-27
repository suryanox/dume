import json
import math
import os
import subprocess
import sys

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler
from stable_baselines3 import PPO

from dume.envs.reward import DEFAULTS
from dume.train.evaluate import TEST_SEEDS, evaluate

MODEL = "mlx-community/Qwen3-4B-4bit"
ROUNDS = 10
ATTEMPTS = 3
VALIDATION_SEEDS = range(2000, 2100)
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


def train_and_score(weights: dict, path: str) -> dict:
    env = os.environ | {"DUME_REWARD": json.dumps(weights)}
    subprocess.run(
        [sys.executable, "-m", "dume.train.ppo", path],
        env=env, check=True, stdout=subprocess.DEVNULL,
    )
    return score(path, VALIDATION_SEEDS)


def score(path: str, seeds: range) -> dict:
    model = PPO.load(path, device="cpu")
    return evaluate(lambda observation: model.predict(observation, deterministic=True)[0], seeds)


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
    best_path = "outputs/agent_round_0"
    best = dict(DEFAULTS)
    print("round 0: training", flush=True)
    result = train_and_score(best, best_path)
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
        path = f"outputs/agent_round_{round_number}"
        candidate = train_and_score(proposal, path)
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
        with open("outputs/agent_log.jsonl", "a") as log:
            log.write(json.dumps(entry) + "\n")

        if kept:
            best, result, best_path = proposal, candidate, path

    print("best model", best_path, best)
    print("final exam", score(best_path, TEST_SEEDS))


if __name__ == "__main__":
    main()
