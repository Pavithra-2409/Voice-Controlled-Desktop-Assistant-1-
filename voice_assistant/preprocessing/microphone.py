"""Microphone capture using sounddevice and the audio preprocessing worker."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from typing import Any

import numpy as np

from .audio_processor import AudioPreprocessor, AudioProcessingWorker


class MicrophoneCapture:
    """Capture microphone input and send processed chunks to a callback."""

    def __init__(
        self,
        preprocessor: AudioPreprocessor,
        on_audio: Callable[[np.ndarray], None],
        device: int | str | None = None,
        queue_size: int = 32,
    ) -> None:
        self._preprocessor = preprocessor
        self._worker = AudioProcessingWorker(preprocessor, on_audio, queue_size)
        self._device = device
        self._stream: Any | None = None
        self._started = False
        self._dropped_chunks = 0
        self._last_status: str | None = None
        self._callback_error: Exception | None = None
        self._state_lock = threading.Lock()

    @property
    def dropped_chunks(self) -> int:
        """Number of input chunks dropped because the processing queue was full."""
        with self._state_lock:
            return self._dropped_chunks

    @property
    def last_status(self) -> str | None:
        """Most recent non-empty PortAudio input status, if any."""
        with self._state_lock:
            return self._last_status

    def start(self) -> None:
        if self._started:
            raise RuntimeError("microphone capture is already running")

        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError(
                "Microphone capture requires sounddevice. Install project requirements."
            ) from exc

        stream = sd.InputStream(
            device=self._device,
            samplerate=self._preprocessor.config.sample_rate,
            channels=self._preprocessor.config.channels,
            dtype="float32",
            blocksize=0,
            callback=self._make_callback(sd),
        )
        self._worker.start()
        try:
            stream.start()
        except Exception:
            try:
                stream.close()
            finally:
                self._worker.stop()
            raise

        self._stream = stream
        self._started = True

    def stop(self, timeout: float | None = None) -> None:
        if not self._started or self._stream is None:
            raise RuntimeError("microphone capture is not running")

        stream = self._stream
        self._started = False
        self._stream = None
        try:
            try:
                stream.stop()
            finally:
                stream.close()
        finally:
            self._worker.stop(timeout)

        if self._callback_error is not None:
            raise RuntimeError("microphone audio callback failed") from self._callback_error

    def _make_callback(
        self, sounddevice: Any
    ) -> Callable[[np.ndarray, int, Any, Any], None]:
        def capture_callback(
            indata: np.ndarray,
            frames: int,
            time_info: Any,
            status: Any,
        ) -> None:
            del frames, time_info
            if status:
                with self._state_lock:
                    self._last_status = str(status)
            try:
                self._worker.submit(indata, timeout=0)
            except queue.Full:
                with self._state_lock:
                    self._dropped_chunks += 1
            except Exception as exc:
                with self._state_lock:
                    self._callback_error = exc
                raise sounddevice.CallbackAbort

        return capture_callback

    def __enter__(self) -> MicrophoneCapture:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
