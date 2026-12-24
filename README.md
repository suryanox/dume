# dume
Simulated humanoid that takes spoken orders, built with MuJoCo and local speech and language models.

# Run

```bash
uv sync
make walk
```

## Speech Only
```bash
uv run python -m dume.speech.listen
```

## Action Classification Only
```bash
uv run python -m dume.intent.parse
```
