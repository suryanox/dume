import json
import math

from mlx_lm import generate, load

from dume.motion.steps import MotionStep

SYSTEM_PROMPT = """You turn spoken instructions into motion for a humanoid robot.
Reply with only a JSON list of steps, run in order.
Each step is {"skill": "walk" or "dance", "vx": number, "vy": number, "turn": number, "seconds": number or null}.
Use skill "dance" when asked to dance; its speeds are 0.
vx: forward speed in m/s, -0.4 to 0.8, negative is backwards. Normal walking is 0.5.
vy: sideways speed in m/s, -0.4 to 0.4, positive is left.
turn: turn speed in rad/s, -0.8 to 0.8, positive is left. At 0.5, turning around takes 6 seconds.
seconds: how long the step lasts, or null to continue until the next instruction. Only the last step may be null.
To stop, reply [{"skill": "walk", "vx": 0, "vy": 0, "turn": 0, "seconds": null}].
If the words are not a movement instruction, such as a question or small talk, reply []."""


def reply_for(skill: str = "walk", vx: float = 0, vy: float = 0, turn: float = 0) -> str:
    return json.dumps([{"skill": skill, "vx": vx, "vy": vy, "turn": turn, "seconds": None}])


EXAMPLES = [
    ("Walk.", reply_for(vx=0.5)),
    ("Left", reply_for(turn=0.5)),
    ("Go right.", reply_for(turn=-0.5)),
    ("Dance.", reply_for("dance")),
    ("What time is it?", "[]"),
    ("Stop.", reply_for()),
]

LIMITS = {"vx": (-0.4, 0.8), "vy": (-0.4, 0.4), "turn": (-0.8, 0.8)}


def to_step(item: dict) -> MotionStep:
    speeds = {}
    for key, (low, high) in LIMITS.items():
        value = float(item.get(key, 0.0))
        if not math.isfinite(value):
            raise ValueError(f"{key} is not finite")
        speeds[key] = min(max(value, low), high)

    skill = item.get("skill", "walk")
    if skill not in ("walk", "dance"):
        raise ValueError(f"unknown skill {skill}")

    seconds = item.get("seconds")
    return MotionStep(skill, **speeds, seconds=None if seconds is None else float(seconds))


class IntentParser:
    def __init__(self, model: str = "mlx-community/Qwen3-4B-4bit"):
        self.model, self.tokenizer = load(model)

    def parse(self, text: str) -> list[MotionStep]:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for said, reply in EXAMPLES:
            messages.append({"role": "user", "content": said})
            messages.append({"role": "assistant", "content": reply})
        messages.append({"role": "user", "content": text})
        prompt = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False
        )
        reply = generate(self.model, self.tokenizer, prompt=prompt, max_tokens=300)
        print(f"LLM: {reply!r}")
        try:
            items = json.loads(reply[reply.index("[") : reply.rindex("]") + 1])
            return [to_step(item) for item in items]
        except (ValueError, TypeError, AttributeError) as error:
            print(f"Bad reply ({error}): {reply!r}")
            return []
