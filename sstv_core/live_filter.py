import numpy as np
import sounddevice as sd
from scipy.signal import hilbert

SAMPLE_RATE = 12000
BLOCK_SIZE = 1024       # ~85 ms per chunk (low enough latency for live waterfall)
OVERLAP = 256           # Context padding on both sides to eliminate edge artifacts

class PhaseContinuousFilter:
    def __init__(self, model=None):
        self.model = model
        self.phase = 0.0
        self.in_buffer = np.zeros(BLOCK_SIZE + 2 * OVERLAP, dtype=np.float32)

    def _predict_freq_hz(self, window: np.ndarray) -> np.ndarray:
        """
        Replace this stub with your PyTorch/ONNX 1D U-Net inference.
        Takes noisy audio window -> returns clean frequency in Hz for the center BLOCK_SIZE.
        """
        # Temporary pass-through placeholder (replace with model output)
        analytic = hilbert(window)
        inst_phase = np.unwrap(np.angle(analytic))
        inst_freq = np.diff(inst_phase, prepend=inst_phase[0]) * (SAMPLE_RATE / (2.0 * np.pi))
        center = inst_freq[OVERLAP:-OVERLAP]
        return np.clip(center, 1100.0, 2400.0)

    def process(self, indata: np.ndarray) -> np.ndarray:
        x = indata[:, 0].astype(np.float32)

        # Slide overlap buffer
        self.in_buffer = np.roll(self.in_buffer, -len(x))
        self.in_buffer[-len(x):] = x

        # Simple squelch/passthrough check: don't synthesize pure tones on dead static
        # (Later: replace with your neural SSTV-presence probability gate)
        if np.max(np.abs(x)) < 0.005:
            return np.zeros_like(x)

        # Predict clean frequency for the center block
        freqs = self._predict_freq_hz(self.in_buffer)

        # Phase-continuous pure sinewave re-synthesis
        dphase = 2.0 * np.pi * freqs / SAMPLE_RATE
        phases = self.phase + np.cumsum(dphase)
        self.phase = phases[-1] % (2.0 * np.pi)

        clean_audio = 0.5 * np.sin(phases).astype(np.float32)
        return clean_audio

filter_engine = PhaseContinuousFilter(model=None)

def audio_callback(indata, outdata, frames, time, status):
    if status:
        print(status)
    outdata[:, 0] = filter_engine.process(indata)

if __name__ == "__main__":
    print("Devices:")
    print(sd.query_devices())
    # Set device=(input_idx, output_idx) after checking the printed list
    with sd.Stream(
        samplerate=SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
        channels=1,
        dtype="float32",
        callback=audio_callback,
    ):
        print("Running ML SSTV Pre-Filter... Press Ctrl+C to stop.")
        while True:
            sd.sleep(1000)
