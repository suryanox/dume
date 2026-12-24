from collections import deque

import numpy as np
import sounddevice as sd


class Microphone:
    SAMPLE_RATE = 16_000
    BLOCK_SIZE = SAMPLE_RATE // 10

    def __init__(self, threshold: float = 0.02, quiet_blocks: int = 6, max_blocks: int = 50):
        self.threshold = threshold
        self.quiet_blocks = quiet_blocks
        self.max_blocks = max_blocks

    def record(self) -> np.ndarray:
        preroll = deque(maxlen=3)
        speech = []
        quiet = 0

        with sd.InputStream(samplerate=self.SAMPLE_RATE, channels=1, dtype="float32") as stream:
            while quiet < self.quiet_blocks and len(speech) < self.max_blocks:
                block = stream.read(self.BLOCK_SIZE)[0].flatten()
                loud = np.sqrt(np.mean(block**2)) > self.threshold

                if speech:
                    speech.append(block)
                    quiet = 0 if loud else quiet + 1
                elif loud:
                    speech = [*preroll, block]
                else:
                    preroll.append(block)

        return np.concatenate(speech)
