"""Lightweight NumPy noise suppression and level control for microphone frames."""

import math

import numpy as np


class AudioProcessor:
    """Apply a simple spectral noise gate and smoothed RMS gain to audio frames."""

    def __init__(
        self,
        sample_rate: int = 16_000,
        frame_duration_ms: int = 20,
        noise_calibration_seconds: float = 0.5,
        target_rms: float = 0.08,
        max_gain: float = 8.0,
        noise_suppression_strength: float = 0.8,
    ) -> None:
        if sample_rate <= 0 or frame_duration_ms <= 0:
            raise ValueError("Sample rate and frame duration must be positive.")
        if sample_rate * frame_duration_ms % 1000:
            raise ValueError("Frame duration must produce a whole number of samples.")
        if noise_calibration_seconds <= 0:
            raise ValueError("Noise calibration duration must be positive.")
        if target_rms <= 0 or max_gain < 1:
            raise ValueError("Target RMS must be positive and max gain must be at least 1.")
        if not 0 <= noise_suppression_strength <= 1:
            raise ValueError("Noise suppression strength must be between 0 and 1.")

        self.frame_samples = sample_rate * frame_duration_ms // 1000
        self.calibration_frame_count = max(
            1,
            math.ceil(
                noise_calibration_seconds * sample_rate / self.frame_samples
            ),
        )
        self.target_rms = target_rms
        self.max_gain = max_gain
        self.noise_suppression_strength = noise_suppression_strength
        self._calibration_count = 0
        self._noise_magnitude_sum = np.zeros(self.frame_samples // 2 + 1)
        self._noise_rms_sum = 0.0
        self._noise_magnitude: np.ndarray | None = None
        self._noise_rms = 0.0
        self._gain = 1.0

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        samples = np.asarray(frame, dtype=np.float32)
        if samples.ndim != 1 or samples.size != self.frame_samples:
            raise ValueError(
                f"Expected a mono frame with {self.frame_samples} samples."
            )
        if not np.isfinite(samples).all():
            raise ValueError("Audio frame must contain only finite samples.")

        frame_rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
        spectrum = np.fft.rfft(samples)
        magnitude = np.abs(spectrum)
        if self._calibration_count < self.calibration_frame_count:
            self._noise_magnitude_sum += magnitude
            self._noise_rms_sum += frame_rms
            self._calibration_count += 1
            if self._calibration_count == self.calibration_frame_count:
                self._noise_magnitude = (
                    self._noise_magnitude_sum / self.calibration_frame_count
                )
                self._noise_rms = self._noise_rms_sum / self.calibration_frame_count
            return samples.copy()

        if frame_rms <= max(self._noise_rms * 1.15, 1e-4):
            self._gain = max(1.0, self._gain * 0.85)
            return np.zeros_like(samples)

        if self._noise_magnitude is None:
            raise RuntimeError("Noise calibration did not complete.")

        spectral_gain = np.clip(
            1
            - self.noise_suppression_strength
            * self._noise_magnitude
            / (magnitude + 1e-8),
            0.08,
            1.0,
        )
        cleaned = np.fft.irfft(spectrum * spectral_gain, n=self.frame_samples)
        cleaned_rms = float(np.sqrt(np.mean(cleaned**2)))
        desired_gain = min(self.max_gain, self.target_rms / (cleaned_rms + 1e-8))
        smoothing = 0.3 if desired_gain > self._gain else 0.05
        self._gain += smoothing * (desired_gain - self._gain)
        return np.clip(cleaned * self._gain, -1.0, 1.0).astype(np.float32)
