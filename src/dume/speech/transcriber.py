import mlx_whisper
import numpy as np


class Transcriber:
    def __init__(self, model: str = "mlx-community/whisper-large-v3-turbo"):
        self.model = model

    def transcribe(self, audio: np.ndarray) -> str:
        result = mlx_whisper.transcribe(audio, path_or_hf_repo=self.model, language="en")
        return result["text"].strip()
