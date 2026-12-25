"""Audio buffering and WebRTC preprocessing for microphone input."""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class AudioProcessingConfig:
    sample_rate: int = 16_000
    channels: int = 1
    frame_duration_ms: int = 10
    enable_noise_suppression: bool = True
    enable_echo_cancellation: bool = True
    enable_automatic_gain_control: bool = True
    noise_suppression_level: int = 2
    agc_target_dbfs: int = 3

    def __post_init__(self) -> None:
        if self.sample_rate not in (8_000, 16_000, 32_000, 48_000):
            raise ValueError("sample_rate must be 8000, 16000, 32000, or 48000 Hz")
        if self.channels not in (1, 2):
            raise ValueError("channels must be 1 or 2")
        if self.frame_duration_ms != 10:
            raise ValueError("WebRTC Audio Processing requires 10 ms frames")
        if not 0 <= self.noise_suppression_level <= 3:
            raise ValueError("noise_suppression_level must be between 0 and 3")
        if not 0 <= self.agc_target_dbfs <= 31:
            raise ValueError("agc_target_dbfs must be between 0 and 31")

    @property
    def samples_per_frame(self) -> int:
        return self.sample_rate * self.frame_duration_ms // 1_000


class AudioPreprocessor:
    """Convert audio to PCM16 and process it with WebRTC Audio Processing."""

    def __init__(
        self,
        config: AudioProcessingConfig | None = None,
        apm: Any | None = None,
    ) -> None:
        self.config = config or AudioProcessingConfig()
        if apm is None:
            try:
                from webrtc_audio_processing import AudioProcessingModule
            except ImportError as exc:
                raise RuntimeError(
                    "WebRTC Audio Processing is required. Install a compatible "
                    "webrtc_audio_processing binding for this platform."
                ) from exc

            apm = AudioProcessingModule(
                aec_type=2 if self.config.enable_echo_cancellation else 0,
                enable_ns=self.config.enable_noise_suppression,
                agc_type=1 if self.config.enable_automatic_gain_control else 0,
            )

        self._apm = apm
        self._lock = threading.Lock()
        channels = self.config.channels
        rate = self.config.sample_rate
        self._apm.set_stream_format(rate, channels, rate, channels)
        self._apm.set_reverse_stream_format(rate, channels)

        if self.config.enable_noise_suppression:
            self._apm.set_ns_level(self.config.noise_suppression_level)
        if self.config.enable_automatic_gain_control:
            self._apm.set_agc_target(self.config.agc_target_dbfs)

    def to_pcm16(self, audio: np.ndarray) -> np.ndarray:
        """Return audio as contiguous int16 samples with shape (frames, channels)."""
        samples = np.asarray(audio)
        if samples.ndim == 1:
            if self.config.channels != 1:
                raise ValueError("multi-channel audio must have shape (frames, channels)")
            samples = samples.reshape(-1, 1)
        elif samples.ndim != 2 or samples.shape[1] != self.config.channels:
            raise ValueError(
                f"audio must have shape (frames, {self.config.channels})"
            )

        if not np.issubdtype(samples.dtype, np.number):
            raise TypeError("audio samples must have a numeric dtype")
        if np.issubdtype(samples.dtype, np.floating):
            if not np.all(np.isfinite(samples)):
                raise ValueError("audio samples must be finite")
            pcm = np.rint(np.clip(samples, -1.0, 1.0) * 32767.0)
        elif np.issubdtype(samples.dtype, np.integer):
            pcm = np.clip(samples, -32768, 32767)
        else:
            raise TypeError("audio samples must be integers or floating-point values")

        return np.ascontiguousarray(pcm, dtype=np.int16)

    def process_audio(self, audio: np.ndarray) -> np.ndarray:
        """Process one or more complete 10 ms frames of microphone audio."""
        samples = self.to_pcm16(audio)
        if len(samples) % self.config.samples_per_frame:
            raise ValueError("audio length must be a multiple of a 10 ms frame")
        if not len(samples):
            return samples

        frame_bytes = (
            self.config.samples_per_frame * self.config.channels * np.dtype(np.int16).itemsize
        )
        pcm_bytes = samples.tobytes()
        output = bytearray()
        with self._lock:
            for offset in range(0, len(pcm_bytes), frame_bytes):
                processed = self._apm.process_stream(
                    pcm_bytes[offset : offset + frame_bytes]
                )
                if len(processed) != frame_bytes:
                    raise RuntimeError(
                        "WebRTC returned an audio frame with an unexpected size"
                    )
                output.extend(processed)

        return np.frombuffer(output, dtype=np.int16).copy().reshape(samples.shape)

    def process_playback_reference(self, audio: np.ndarray) -> None:
        """Feed speaker output to WebRTC AEC as a reference signal."""
        if not self.config.enable_echo_cancellation:
            raise RuntimeError("echo cancellation is disabled in this configuration")

        samples = self.to_pcm16(audio)
        if len(samples) % self.config.samples_per_frame:
            raise ValueError("audio length must be a multiple of a 10 ms frame")

        frame_bytes = (
            self.config.samples_per_frame * self.config.channels * np.dtype(np.int16).itemsize
        )
        pcm_bytes = samples.tobytes()
        with self._lock:
            for offset in range(0, len(pcm_bytes), frame_bytes):
                self._apm.process_reverse_stream(
                    pcm_bytes[offset : offset + frame_bytes]
                )


class AudioProcessingWorker:
    """Bounded queue and worker thread for audio chunks from a capture callback."""

    def __init__(
        self,
        preprocessor: AudioPreprocessor,
        on_audio: Callable[[np.ndarray], None],
        queue_size: int = 32,
    ) -> None:
        if queue_size < 1:
            raise ValueError("queue_size must be at least 1")
        self._preprocessor = preprocessor
        self._on_audio = on_audio
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=queue_size)
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="audio-preprocessing", daemon=True
        )
        self._started = False
        self._error: Exception | None = None
        self._state_lock = threading.Lock()

    def start(self) -> None:
        with self._state_lock:
            if self._started:
                raise RuntimeError("audio processing worker can only be started once")
            self._started = True
            self._thread.start()

    def submit(self, audio: np.ndarray, timeout: float | None = None) -> None:
        """Queue a capture chunk; raises queue.Full if the bounded queue stays full."""
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must be non-negative or None")

        chunk = np.array(audio, copy=True, order="C")
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._state_lock:
                self._raise_worker_error()
                if not self._started or self._stop_event.is_set():
                    raise RuntimeError("audio processing worker is not running")
                try:
                    self._queue.put_nowait(chunk)
                    return
                except queue.Full:
                    pass

            if deadline is not None and time.monotonic() >= deadline:
                raise queue.Full
            time.sleep(
                0.01
                if deadline is None
                else min(0.01, max(0.0, deadline - time.monotonic()))
            )

    def stop(self, timeout: float | None = None) -> None:
        """Drain queued chunks and stop the worker; incomplete final frames are dropped."""
        with self._state_lock:
            if not self._started:
                raise RuntimeError("audio processing worker has not been started")
            self._stop_event.set()

        self._thread.join(timeout)
        if self._thread.is_alive():
            raise TimeoutError("audio processing worker did not stop before the timeout")
        self._raise_worker_error()

    def _run(self) -> None:
        frame_samples = self._preprocessor.config.samples_per_frame
        channels = self._preprocessor.config.channels
        pending = np.empty((0, channels), dtype=np.int16)

        try:
            while not self._stop_event.is_set() or not self._queue.empty():
                try:
                    chunk = self._queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                try:
                    chunk = self._preprocessor.to_pcm16(chunk)
                    pending = np.concatenate((pending, chunk), axis=0)
                    complete_samples = len(pending) // frame_samples * frame_samples
                    if complete_samples:
                        frames = pending[:complete_samples]
                        pending = pending[complete_samples:]
                        self._on_audio(self._preprocessor.process_audio(frames))
                finally:
                    self._queue.task_done()
        except Exception as exc:
            with self._state_lock:
                self._error = exc
            self._stop_event.set()

    def _raise_worker_error(self) -> None:
        if self._error is not None:
            raise RuntimeError("audio processing worker failed") from self._error

    def __enter__(self) -> AudioProcessingWorker:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
