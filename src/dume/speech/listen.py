from collections import deque

import mlx_whisper
import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16_000
MODEL = "mlx-community/whisper-large-v3-turbo"

BLOCK = SAMPLE_RATE // 10  # 0.1 s
THRESHOLD = 0.02  # loudness that counts as speech; tune for your mic
QUIET_BLOCKS = 6  # 0.6 s of quiet ends a command
MAX_BLOCKS = 50  # 5 s at most

def record():
    """Wait for speech, then record until it goes quiet."""
    before = deque(maxlen=3)  # keeps the start of the first word
    speech = []
    quiet = 0
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32") as stream:
        while quiet < QUIET_BLOCKS and len(speech) < MAX_BLOCKS:
            block = stream.read(BLOCK)[0].flatten()
            loud = np.sqrt(np.mean(block**2)) > THRESHOLD
            if not speech:
                if loud:
                    speech = [*before, block]
                else:
                    before.append(block)
                continue
            speech.append(block)
            quiet = 0 if loud else quiet + 1
    return np.concatenate(speech)

def transcribe(audio) -> str:
    result = mlx_whisper.transcribe(
        audio=audio, 
        path_or_hf_repo=MODEL,
        language="en")
    return result["text"].strip()

if __name__ == "__main__":
    print("Listening...")
    print(transcribe(record()))
    