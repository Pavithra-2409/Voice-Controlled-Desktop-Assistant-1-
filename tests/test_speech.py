import unittest

import numpy as np

from voice_assistant.speech.whisper_engine import FasterWhisperEngine


class FakeSegment:
    def __init__(self, text):
        self.text = text


class FakeWhisperModel:
    def __init__(self):
        self.audio = None
        self.options = None

    def transcribe(self, audio, **options):
        self.audio = audio
        self.options = options
        return iter(
            [
                FakeSegment("  Hello "),
                FakeSegment(""),
                FakeSegment("world.  "),
            ]
        ), object()


class FasterWhisperEngineTests(unittest.TestCase):
    def test_transcribe_enables_silero_vad_and_joins_segments(self):
        model = FakeWhisperModel()
        engine = FasterWhisperEngine(model=model)

        transcript = engine.transcribe(np.array([0.0, 0.1], dtype=np.float64))

        self.assertEqual(transcript, "Hello world.")
        self.assertEqual(model.audio.dtype, np.float32)
        self.assertTrue(model.audio.flags.c_contiguous)
        self.assertTrue(model.options["vad_filter"])
        self.assertEqual(model.options["vad_parameters"]["min_silence_duration_ms"], 500)

    def test_language_override_and_vad_parameters_are_forwarded(self):
        model = FakeWhisperModel()
        engine = FasterWhisperEngine(
            language="en",
            vad_parameters={"min_silence_duration_ms": 250},
            model=model,
        )

        engine.transcribe("recording.wav", language="fr")

        self.assertEqual(model.audio, "recording.wav")
        self.assertEqual(model.options["language"], "fr")
        self.assertEqual(model.options["vad_parameters"]["min_silence_duration_ms"], 250)

    def test_rejects_empty_or_multichannel_waveforms(self):
        engine = FasterWhisperEngine(model=FakeWhisperModel())

        for audio in (np.array([]), np.zeros((2, 10))):
            with self.subTest(audio_shape=audio.shape):
                with self.assertRaises(ValueError):
                    engine.transcribe(audio)


if __name__ == "__main__":
    unittest.main()