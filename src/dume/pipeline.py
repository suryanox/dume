from collections.abc import Callable

from dume.intent.parser import IntentParser
from dume.motion.steps import MotionStep
from dume.speech.microphone import Microphone
from dume.speech.transcriber import Transcriber


class VoicePipeline:
    def __init__(self, microphone: Microphone, transcriber: Transcriber, parser: IntentParser):
        self.microphone = microphone
        self.transcriber = transcriber
        self.parser = parser

    def run(
        self,
        execute: Callable[[list[MotionStep]], None],
        show: Callable[[str, str], None],
    ) -> None:
        while True:
            print("Listening...")
            text = self.transcriber.transcribe(self.microphone.record())
            show(text, "thinking...")
            steps = self.parser.parse(text)
            print(f"{text!r} -> {steps}")
            show(text, ", then ".join(map(str, steps)) or "not a command")

            if steps:
                execute(steps)
