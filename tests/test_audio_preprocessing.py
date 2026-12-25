from collections.abc import Callable
import threading
import types
import unittest
from unittest.mock import patch

import numpy as np

from voice_assistant.preprocessing import (
    AudioProcessingConfig,
    AudioPreprocessor,
    AudioProcessingWorker,
    MicrophoneCapture,
)


class FakeAudioProcessingModule:
    def __init__(self) -> None:
        self.stream_frames: list[bytes] = []
        self.reference_frames: list[bytes] = []

    def set_stream_format(self, *_: int) -> None:
        pass

    def set_reverse_stream_format(self, *_: int) -> None:
        pass

    def set_ns_level(self, _: int) -> None:
        pass

    def set_agc_target(self, _: int) -> None:
        pass

    def process_stream(self, frame: bytes) -> bytes:
        self.stream_frames.append(frame)
        return frame

    def process_reverse_stream(self, frame: bytes) -> None:
        self.reference_frames.append(frame)


class FakeInputStream:
    instance: FakeInputStream

    def __init__(self, callback: Callable[..., None], **kwargs: object) -> None:
        del kwargs
        self.callback = callback
        self.started = False
        FakeInputStream.instance = self

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.started = False

    def close(self) -> None:
        pass


class AudioPreprocessorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.apm = FakeAudioProcessingModule()
        self.config = AudioProcessingConfig(sample_rate=8_000)
        self.preprocessor = AudioPreprocessor(self.config, self.apm)

    def test_converts_normalized_float_samples_and_processes_each_frame(self) -> None:
        audio = np.linspace(-1.0, 1.0, 160, dtype=np.float32)

        processed = self.preprocessor.process_audio(audio)

        self.assertEqual(processed.shape, (160, 1))
        self.assertEqual(processed.dtype, np.int16)
        self.assertEqual(len(self.apm.stream_frames), 2)
        self.assertEqual(processed[0, 0], -32767)
        self.assertEqual(processed[-1, 0], 32767)

    def test_playback_reference_is_fed_in_10_ms_frames(self) -> None:
        self.preprocessor.process_playback_reference(np.zeros(160, dtype=np.int16))

        self.assertEqual(len(self.apm.reference_frames), 2)

    def test_worker_buffers_partial_chunks_until_a_full_frame_is_ready(self) -> None:
        processed_audio: list[np.ndarray] = []
        audio_ready = threading.Event()

        def capture(processed: np.ndarray) -> None:
            processed_audio.append(processed)
            audio_ready.set()

        worker = AudioProcessingWorker(self.preprocessor, capture, queue_size=2)
        worker.start()
        worker.submit(np.ones(30, dtype=np.int16))
        worker.submit(np.ones(70, dtype=np.int16))

        self.assertTrue(audio_ready.wait(timeout=2))
        worker.stop(timeout=2)

        self.assertEqual(len(processed_audio), 1)
        self.assertEqual(processed_audio[0].shape, (80, 1))
        self.assertEqual(len(self.apm.stream_frames), 1)

    def test_worker_surfaces_processing_errors(self) -> None:
        def fail(_: np.ndarray) -> None:
            raise ValueError("callback failed")

        worker = AudioProcessingWorker(self.preprocessor, fail)
        worker.start()
        worker.submit(np.ones(80, dtype=np.int16))

        with self.assertRaisesRegex(RuntimeError, "audio processing worker failed"):
            worker.stop(timeout=2)

    def test_microphone_capture_queues_audio_and_reports_input_status(self) -> None:
        processed_audio: list[np.ndarray] = []
        audio_ready = threading.Event()

        def capture(processed: np.ndarray) -> None:
            processed_audio.append(processed)
            audio_ready.set()

        fake_sounddevice = types.SimpleNamespace(
            InputStream=FakeInputStream,
            CallbackAbort=type("CallbackAbort", (Exception,), {}),
        )
        microphone = MicrophoneCapture(self.preprocessor, capture)
        with patch.dict("sys.modules", {"sounddevice": fake_sounddevice}):
            microphone.start()
            FakeInputStream.instance.callback(
                np.zeros((80, 1), dtype=np.float32),
                80,
                None,
                "input overflow",
            )
            microphone.stop(timeout=2)

        self.assertTrue(audio_ready.is_set())
        self.assertEqual(processed_audio[0].shape, (80, 1))
        self.assertEqual(microphone.last_status, "input overflow")


if __name__ == "__main__":
    unittest.main()
