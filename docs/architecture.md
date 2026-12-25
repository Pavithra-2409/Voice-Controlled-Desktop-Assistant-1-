# Architecture Overview

The application is organized as a Python package under `voice_assistant/`. Its components are separated by responsibility so speech input, language-model interaction, retrieval, system actions, and the desktop interface can evolve independently.

## Components

- `speech/` contains the planned Whisper-based speech recognition interface.
- `preprocessing/` captures microphone input with `sounddevice`, buffers chunks on a worker thread, and applies WebRTC noise suppression, echo cancellation, and automatic gain control before speech recognition.
- `llm/` contains the Ollama client, prompt definitions, and tool-routing layer.
- `rag/` contains retrieval and knowledge-base components, planned around ChromaDB and Sentence Transformers.
- `actions/` groups supported file, process, and network operations.
- `ui/` contains the planned PySide6 side panel.
- `utils/` contains shared configuration and utilities.
- `main.py` will coordinate application startup and connect the components.
- `tests/` holds focused tests for speech, language-model, and action components.

Most application components are still planned; audio preprocessing is implemented as described above.

The preprocessing layer accepts PCM or normalized floating-point NumPy arrays. `MicrophoneCapture` selects the default microphone unless a device is specified, then forwards processed chunks to the caller's callback. Its WebRTC AEC path also needs the corresponding speaker-playback reference frames. A compatible native `webrtc_audio_processing` binding must be installed separately because the available upstream binding is not distributed as a Windows-compatible dependency.