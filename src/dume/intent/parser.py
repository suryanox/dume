import json
import math

from mlx_lm import generate, load

from dume.motion.steps import MotionStep

SYSTEM_PROMPT = """You turn spoken instructions into motion for a walking humanoid robot.
Reply with only a JSON list of steps, run in order.
Each step is {"vx": number, "vy": number, "turn": number, "seconds": number or null}.
vx: forward speed in m/s, -0.4 to 0.8, negative is backwards. Normal walking is 0.5.
vy: sideways speed in m/s, -0.4 to 0.4, positive is left.
turn: turn speed in rad/s, -0.8 to 0.8, positive is left. At 0.5, turning around takes 6 seconds.
seconds: how long the step lasts, or null to continue until the next instruction. Only the last step may be null.
To stop, reply [{"vx": 0, "vy": 0, "turn": 0, "seconds": null}].
If the words are not a movement instruction, reply []."""

LIMITS = {"vx": (-0.4, 0.8), "vy": (-0.4, 0.4), "turn": (-0.8, 0.8)}


def to_step(item: dict) -> MotionStep:
    speeds = {}
    for key, (low, high) in LIMITS.items():
        value = float(item.get(key, 0.0))
        if not math.isfinite(value):
            raise ValueError(f"{key} is not finite")
        speeds[key] = min(max(value, low), high)

    seconds = item.get("seconds")
    return MotionStep(**speeds, seconds=None if seconds is None else float(seconds))


class IntentParser:
    def __init__(self, model: str = "mlx-community/Qwen3-4B-4bit"):
        self.model, self.tokenizer = load(model)

    def parse(self, text: str) -> list[MotionStep]:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False
        )
        reply = generate(self.model, self.tokenizer, prompt=prompt, max_tokens=300)
        try:
            items = json.loads(reply[reply.index("[") : reply.rindex("]") + 1])
            return [to_step(item) for item in items]
        except (ValueError, TypeError, AttributeError):
            return []
