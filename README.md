# Voice-Controlled Desktop Assistant

A desktop assistant that accepts spoken natural-language requests and is planned to use a local language model to interpret commands and perform supported system operations.

## Objectives

- Provide a hands-free interface for common desktop tasks.
- Keep language-model inference local through Ollama.
- Organize speech recognition, retrieval, actions, and the user interface as separate components.
- Build toward a modular project that can be tested and extended safely.

## Speech Test Page

- Capture microphone audio and test faster-whisper transcription with Silero VAD.
- Buffer 20 ms microphone frames through a bounded queue.
- Apply NumPy spectral noise suppression and smoothed RMS gain control.

WebRTC echo cancellation is not active: this page does not play audio, so it has no speaker-reference signal to cancel.

## Planned Features

- Local language-model responses and command routing through Ollama.
- Retrieval from a user-managed knowledge base.
- Desktop file, process, and network operations.
- A compact desktop side panel.

## Technology Stack

- Python
- faster-whisper for speech recognition, with its integrated Silero VAD filter
- sounddevice for microphone capture and NumPy for frame processing
- Ollama for local language-model access
- PySide6 for the desktop interface
- ChromaDB and Sentence Transformers for retrieval
- python-dotenv for local configuration and psutil for system information

<<<<<<< HEAD
This repository is in early development. Audio preprocessing is implemented; the remaining application functionality is still planned.
=======
The speech engine is available in `voice_assistant/speech/whisper_engine.py`. It accepts an audio file path or a mono 16 kHz NumPy waveform. The PySide6 test page calibrates background noise during the first half-second, then applies spectral noise suppression and gain control before transcribing and displaying the result. The remaining assistant and action wiring is still planned.

```python
from voice_assistant.speech.whisper_engine import FasterWhisperEngine

engine = FasterWhisperEngine()
transcript = engine.transcribe("recording.wav")
```

Silero VAD filtering is enabled by default through faster-whisper. The model loads on the first transcription request.

To record a six-second sample from the default microphone and transcribe it:

```powershell
.\.venv\Scripts\python.exe -m pip install faster-whisper "av<19" sounddevice numpy PySide6
.\.venv\Scripts\python.exe -m voice_assistant.main
```

The desktop page records for six seconds, transcribes the sample, and displays the result. Stay quiet for the first half-second for noise calibration. It saves the processed mono 16 kHz PCM audio to `test_audio.wav` in the repository root.
>>>>>>> d75c6db (Added faster-whisper and connected the voice layers)
