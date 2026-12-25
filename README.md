# Voice-Controlled Desktop Assistant

A desktop assistant that accepts spoken natural-language requests and is planned to use a local language model to interpret commands and perform supported system operations.

## Objectives

- Provide a hands-free interface for common desktop tasks.
- Keep language-model inference local through Ollama.
- Organize speech recognition, retrieval, actions, and the user interface as separate components.
- Build toward a modular project that can be tested and extended safely.

## Planned Features

- Speech-to-text input using Whisper.
- Local language-model responses and command routing through Ollama.
- Retrieval from a user-managed knowledge base.
- Desktop file, process, and network operations.
- A compact desktop side panel.

## Technology Stack

- Python
- OpenAI Whisper for speech recognition
- Ollama for local language-model access
- PySide6 for the desktop interface
- ChromaDB and Sentence Transformers for retrieval
- python-dotenv for local configuration and psutil for system information

This repository is in early development. Audio preprocessing is implemented; the remaining application functionality is still planned.
