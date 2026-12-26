# Application Workflow

1. The speech test page captures 20 ms microphone frames through sounddevice and a bounded queue.
2. NumPy estimates background noise for the first half-second, applies a spectral gate, and adjusts frame levels.
3. `FasterWhisperEngine` applies its Silero VAD filter and transcribes the processed WAV.
4. The test page displays the transcript. Echo cancellation is unavailable until assistant speaker playback provides a reference signal.

Connecting the resulting transcription to the language-model and action workflow remains planned.