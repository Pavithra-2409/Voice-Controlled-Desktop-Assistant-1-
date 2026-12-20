# Architecture Overview

The application is organized as a Python package under `voice_assistant/`. Its components are separated by responsibility so speech input, language-model interaction, retrieval, system actions, and the desktop interface can evolve independently.

## Components

- `speech/` contains the planned Whisper-based speech recognition interface.
- `llm/` contains the Ollama client, prompt definitions, and tool-routing layer.
- `rag/` contains retrieval and knowledge-base components, planned around ChromaDB and Sentence Transformers.
- `actions/` groups supported file, process, and network operations.
- `ui/` contains the planned PySide6 side panel.
- `utils/` contains shared configuration and utilities.
- `main.py` will coordinate application startup and connect the components.
- `tests/` holds focused tests for speech, language-model, and action components.

This is an initial structural outline. No application behavior has been implemented yet.