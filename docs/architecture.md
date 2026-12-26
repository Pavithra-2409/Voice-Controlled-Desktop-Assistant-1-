# Architecture Overview

The application is organized as a Python package under `voice_assistant/`. Its components are separated by responsibility so speech input, language-model interaction, retrieval, system actions, and the desktop interface can evolve independently.

## Components

- `speech/` contains the sounddevice recorder, bounded audio-frame queue, NumPy spectral noise suppression and gain control, and `FasterWhisperEngine` with integrated Silero VAD.
- `llm/` contains the Ollama client, prompt definitions, and tool-routing layer.
- `rag/` contains retrieval and knowledge-base components, planned around ChromaDB and Sentence Transformers.
- `actions/` groups supported file, process, and network operations.
- `ui/` contains the PySide6 speech test page for recording and reviewing transcriptions.
- `utils/` contains shared configuration and utilities.
- `main.py` launches the speech test page; full assistant startup and component wiring remain planned.
- `tests/` holds focused tests for speech, language-model, and action components.

The speech page does not enable echo cancellation because it has no speaker playback reference signal. The speech test pipeline is implemented independently of the planned assistant command workflow.