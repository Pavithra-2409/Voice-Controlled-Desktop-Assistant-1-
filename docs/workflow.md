# Application Workflow

1. The user provides a spoken request through the desktop interface.
2. The speech component transcribes the audio with the configured Whisper model.
3. The language-model client sends the request and relevant prompt context to the configured local Ollama model.
4. The tool router identifies whether the request needs a supported action or knowledge-base retrieval.
5. The selected retrieval or action component processes the request and returns a result.
6. The interface presents the response to the user.

This describes the planned high-level flow; the workflow is not implemented yet.