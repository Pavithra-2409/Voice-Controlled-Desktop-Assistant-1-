"""Speech transcription with faster-whisper and its Silero VAD integration."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Mapping, Protocol, Union

import numpy as np


AudioInput = Union[str, os.PathLike[str], np.ndarray]


class _Segment(Protocol):
    text: str


class _WhisperModel(Protocol):
    def transcribe(
        self,
        audio: Union[str, np.ndarray],
        language: str | None = None,
        beam_size: int = 5,
        vad_filter: bool = False,
        vad_parameters: dict[str, int | float | bool] | None = None,
    ) -> tuple[Iterable[_Segment], object]: ...


class FasterWhisperEngine:
    """Transcribe audio while filtering non-speech with faster-whisper's Silero VAD."""

    def __init__(
        self,
        model_size: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
        language: str | None = None,
        beam_size: int = 5,
        vad_parameters: Mapping[str, int | float | bool] | None = None,
        model: _WhisperModel | None = None,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.beam_size = beam_size
        self.vad_parameters = {
            "min_silence_duration_ms": 500,
            **(vad_parameters or {}),
        }
        self._model = model

    def transcribe(
        self,
        audio: AudioInput,
        language: str | None = None,
    ) -> str:
        """Return recognized speech from an audio file or mono 16 kHz waveform.

        Array input must be a non-empty, one-dimensional waveform sampled at 16 kHz.
        Audio file inputs are decoded and resampled by faster-whisper.
        """
        model_input: Union[str, np.ndarray]
        if isinstance(audio, np.ndarray):
            if audio.ndim != 1 or audio.size == 0:
                raise ValueError("Audio waveform must be a non-empty mono array.")
            if not np.issubdtype(audio.dtype, np.number) or np.issubdtype(
                audio.dtype, np.complexfloating
            ):
                raise ValueError("Audio waveform must contain real numeric samples.")
            model_input = np.ascontiguousarray(audio, dtype=np.float32)
            if not np.isfinite(model_input).all():
                raise ValueError("Audio waveform must contain only finite samples.")
        elif isinstance(audio, (str, os.PathLike)):
            model_input = str(Path(audio))
        else:
            raise TypeError("Audio must be a file path or a NumPy waveform.")

        segments, _ = self._get_model().transcribe(
            model_input,
            language=self.language if language is None else language,
            beam_size=self.beam_size,
            vad_filter=True,
            vad_parameters=dict(self.vad_parameters),
        )
        return " ".join(segment.text.strip() for segment in segments if segment.text.strip())

    def _get_model(self) -> _WhisperModel:
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
        return self._model