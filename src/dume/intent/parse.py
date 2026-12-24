from mlx_lm import generate, load

ACTIONS = ("walk", "turn_left", "turn_right", "stop")

SYSTEM = f"""You control a humanoid robot.
Reply with one action from {", ".join(ACTIONS)}, or none.
Use none if the user isn't asking the robot to move.
Reply with the action name only."""

model, tokenizer = load("mlx-community/Qwen3-4B-4bit")

def parse(text: str) -> str | None:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": text},
    ]


    prompt = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False
    )

    reply = generate(model, tokenizer, prompt=prompt, max_tokens=10).strip()
    return reply if reply in ACTIONS else None

if __name__ == "__main__":
    while text := input("> ").strip():
        print(parse(text))