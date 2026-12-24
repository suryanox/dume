import mlx_whisper
import sounddevice as sd

SAMPLE_RATE = 16_000
MODEL = "mlx-community/whisper-large-v3-turbo"

def record(seconds: float = 3.0):
    audio = sd.rec(
        int(seconds * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )
    sd.wait()
    return audio.flatten()

def transcribe(audio) -> str:
    result = mlx_whisper.transcribe(
        audio=audio, 
        path_or_hf_repo=MODEL,
        language="en")
    return result["text"].strip()

if __name__ == "__main__":
    input("Press Enter, then speak...")
    print(transcribe(record()))
    