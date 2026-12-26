import unittest

import numpy as np

from voice_assistant.speech.audio_processing import AudioProcessor


class AudioProcessorTests(unittest.TestCase):
    def setUp(self):
        self.sample_rate = 16_000
        self.frame_samples = 320
        time = np.arange(self.frame_samples) / self.sample_rate
        self.noise = (0.04 * np.sin(2 * np.pi * 1_000 * time)).astype(np.float32)

    def test_suppresses_calibrated_noise_while_preserving_speech_tone(self):
        processor = AudioProcessor(noise_calibration_seconds=0.04)
        processor.process_frame(self.noise)
        processor.process_frame(self.noise)
        mixed = self.noise + (
            0.1
            * np.sin(
                2 * np.pi * 2_000 * np.arange(self.frame_samples) / self.sample_rate
            )
        ).astype(np.float32)

        processed = processor.process_frame(mixed)
        input_spectrum = np.abs(np.fft.rfft(mixed))
        output_spectrum = np.abs(np.fft.rfft(processed))

        self.assertLess(output_spectrum[20], input_spectrum[20] * 0.35)
        self.assertGreater(output_spectrum[40], input_spectrum[40] * 0.5)

    def test_raises_gain_for_quiet_speech(self):
        processor = AudioProcessor(noise_calibration_seconds=0.04)
        silence = np.zeros(self.frame_samples, dtype=np.float32)
        processor.process_frame(silence)
        processor.process_frame(silence)
        quiet_speech = (
            0.01
            * np.sin(
                2 * np.pi * 500 * np.arange(self.frame_samples) / self.sample_rate
            )
        ).astype(np.float32)

        processed = processor.process_frame(quiet_speech)

        self.assertGreater(np.sqrt(np.mean(processed**2)), np.sqrt(np.mean(quiet_speech**2)))

    def test_rejects_wrong_frame_size_and_nonfinite_samples(self):
        processor = AudioProcessor()
        with self.assertRaises(ValueError):
            processor.process_frame(np.zeros(100, dtype=np.float32))
        with self.assertRaises(ValueError):
            processor.process_frame(
                np.full(self.frame_samples, np.nan, dtype=np.float32)
            )


if __name__ == "__main__":
    unittest.main()
