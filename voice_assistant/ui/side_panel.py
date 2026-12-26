"""A small desktop page for recording and testing speech transcription."""

from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QLabel,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from voice_assistant.speech.record_microphone import record_audio
from voice_assistant.speech.whisper_engine import FasterWhisperEngine


class _RecordAndTranscribeWorker(QThread):
    status_changed = Signal(str)
    transcript_ready = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        engine: FasterWhisperEngine,
        audio_path: Path,
        duration: float = 6,
    ) -> None:
        super().__init__()
        self.engine = engine
        self.audio_path = audio_path
        self.duration = duration

    def run(self) -> None:
        try:
            self.status_changed.emit(
                f"Recording for {self.duration:g} seconds. Stay quiet for the "
                "first 0.5 seconds, then speak."
            )
            record_audio(self.audio_path, self.duration)
            self.status_changed.emit(
                "Transcribing with faster-whisper and Silero VAD..."
            )
            transcript = self.engine.transcribe(str(self.audio_path))
            self.transcript_ready.emit(
                transcript if transcript else "No speech recognized. Try recording again."
            )
        except Exception as error:
            self.error_occurred.emit(f"{type(error).__name__}: {error}")


class SpeechTestPage(QWidget):
    """Record a short microphone sample and display its transcription."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Speech transcription test")
        self.resize(520, 360)
        self.audio_path = Path(__file__).resolve().parents[2] / "test_audio.wav"
        self.engine = FasterWhisperEngine(model_size="base")
        self.worker: _RecordAndTranscribeWorker | None = None

        instructions = QLabel(
            "Noise reduction and level adjustment are active. Stay quiet for the "
            "first 0.5 seconds, then speak. Echo cancellation is unavailable until "
            "the assistant has speaker playback to use as a reference."
        )
        self.record_button = QPushButton("Record 6 seconds and transcribe")
        self.status_label = QLabel("Ready")
        self.transcript_box = QTextEdit()
        self.transcript_box.setReadOnly(True)
        self.transcript_box.setPlaceholderText("Your transcript will appear here.")

        layout = QVBoxLayout(self)
        layout.addWidget(instructions)
        layout.addWidget(self.record_button)
        layout.addWidget(self.status_label)
        layout.addWidget(self.transcript_box)
        self.record_button.clicked.connect(self._start_recording)

    def _start_recording(self) -> None:
        self.record_button.setEnabled(False)
        self.transcript_box.clear()
        self.worker = _RecordAndTranscribeWorker(self.engine, self.audio_path)
        self.worker.status_changed.connect(self.status_label.setText)
        self.worker.transcript_ready.connect(self._show_transcript)
        self.worker.error_occurred.connect(self._show_error)
        self.worker.finished.connect(lambda: self.record_button.setEnabled(True))
        self.worker.start()

    def _show_transcript(self, transcript: str) -> None:
        self.transcript_box.setPlainText(transcript)
        self.status_label.setText(f"Done. Recording saved as {self.audio_path.name}.")

    def _show_error(self, message: str) -> None:
        self.status_label.setText("Recording or transcription failed.")
        self.transcript_box.setPlainText(message)