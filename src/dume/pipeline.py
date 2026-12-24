from collections.abc import Callable

from dume.commands import Command
from dume.intent.parser import IntentParser
from dume.speech.microphone import Microphone
from dume.speech.transcriber import Transcriber


class VoicePipeline:
    def __init__(self, microphone: Microphone, transcriber: Transcriber, parser: IntentParser):
        self.microphone = microphone
        self.transcriber = transcriber
        self.parser = parser

    def run(self, execute: Callable[[Command], None]) -> None:
        while True:
            print("Listening...")
            text = self.transcriber.transcribe(self.microphone.record())
            command = self.parser.parse(text)
            print(f"{text!r} -> {command.name if command else None}")

            if command:
                execute(command)
