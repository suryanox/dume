from mlx_lm import generate, load

from dume.commands import Command

SYSTEM_PROMPT = f"""You control a humanoid robot.
Reply with one action from {", ".join(c.name.lower() for c in Command)}, or none.
Use none if the user isn't asking the robot to move.
Reply with the action name only."""


class IntentParser:
    def __init__(self, model: str = "mlx-community/Qwen3-4B-4bit"):
        self.model, self.tokenizer = load(model)

    def parse(self, text: str) -> Command | None:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False
        )
        reply = generate(self.model, self.tokenizer, prompt=prompt, max_tokens=10)
        return Command.__members__.get(reply.strip().upper())
