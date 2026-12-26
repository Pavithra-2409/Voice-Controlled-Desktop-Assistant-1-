"""Record a short mono WAV sample from the default microphone."""

import argparse
import math
import queue
import threading
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd

from voice_assistant.speech.audio_processing import AudioProcessor


SAMPLE_RATE = 16_000


def record_audio(output_path: Path, duration: float) -> None:
    if duration <= 0:
        raise ValueError("Recording duration must be greater than zero.")

    processor = AudioProcessor(sample_rate=SAMPLE_RATE)
    frame_count = math.ceil(duration * SAMPLE_RATE / processor.frame_samples)
    audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=64)
    queue_overflow = threading.Event()
    stream_statuses: list[str] = []

    def enqueue_audio(
        input_data: np.ndarray,
        frames: int,
        time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        if status:
            stream_statuses.append(str(status))
        try:
            audio_queue.put_nowait(input_data[:, 0].copy())
        except queue.Full:
            queue_overflow.set()

    processed_frames: list[np.ndarray] = []
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=processor.frame_samples,
        callback=enqueue_audio,
    ):
        for _ in range(frame_count):
            try:
                frame = audio_queue.get(timeout=1.0)
            except queue.Empty as error:
                raise RuntimeError("Microphone stopped delivering audio frames.") from error
            processed_frames.append(processor.process_frame(frame))

    if queue_overflow.is_set():
        raise RuntimeError("Microphone audio queue overflowed; recording was incomplete.")
    if stream_statuses:
        raise RuntimeError(f"Microphone stream reported: {', '.join(stream_statuses)}")

    recording = np.concatenate(processed_frames)
    pcm_audio = (np.clip(recording, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(output_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(pcm_audio.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--duration",
        type=float,
        default=6,
        help="Recording length in seconds (default: 6).",
    )
    args = parser.parse_args()
    if args.duration <= 0:
        parser.error("--duration must be greater than zero.")

    output_path = Path(__file__).resolve().parents[2] / "test_audio.wav"
    print(
        f"Recording for {args.duration:g} seconds. Stay quiet for the first "
        "0.5 seconds, then speak."
    )
    record_audio(output_path, args.duration)
    print(f"Saved recording as {output_path.name}")


if __name__ == "__main__":
    main()
