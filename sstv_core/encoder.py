import numpy as np
import yaml

class SSTVEncoder:
    FREQ_SYNC = 1200.0
    FREQ_BLACK = 1500.0
    FREQ_WHITE = 2300.0
    FREQ_VIS_LEADER = 1900.0
    FREQ_VIS_BREAK = 1200.0
    FREQ_VIS_BIT_0 = 1300.0
    FREQ_VIS_BIT_1 = 1100.0

    def __init__(self, yaml_path: str, sample_rate: int = 12000):
        self.sr = sample_rate
        with open(yaml_path, "r") as f:
            self.modes = yaml.safe_load(f)["modes"]

    def _pixels_to_freq(self, vals_0_255: np.ndarray) -> np.ndarray:
        return self.FREQ_BLACK + (vals_0_255 / 255.0) * (self.FREQ_WHITE - self.FREQ_BLACK)

    def _tone_freqs(self, freq: float, duration_ms: float) -> np.ndarray:
        n = int(round(self.sr * duration_ms / 1000.0))
        return np.full(n, freq, dtype=np.float32)

    def _build_vis_header(self, vis_code: int) -> np.ndarray:
        # Standard SSTV VIS header (leader + break + leader + start + 7 bits + parity + stop)
        parts = [
            self._tone_freqs(self.FREQ_VIS_LEADER, 300.0),
            self._tone_freqs(self.FREQ_VIS_BREAK, 10.0),
            self._tone_freqs(self.FREQ_VIS_LEADER, 300.0),
            self._tone_freqs(self.FREQ_VIS_BREAK, 30.0), # Start bit
        ]
        ones = 0
        for i in range(7):
            bit = (vis_code >> i) & 1
            ones += bit
            parts.append(self._tone_freqs(self.FREQ_VIS_BIT_1 if bit else self.FREQ_VIS_BIT_0, 30.0))
        parity = ones % 2 # Even parity
        parts.append(self._tone_freqs(self.FREQ_VIS_BIT_1 if parity else self.FREQ_VIS_BIT_0, 30.0))
        parts.append(self._tone_freqs(self.FREQ_VIS_BREAK, 30.0)) # Stop bit
        return np.concatenate(parts)

    def encode_martin_m1(self, img_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (audio_float32, ground_truth_freq_hz)."""
        spec = self.modes["martin_m1"]
        assert img_rgb.shape == (spec["height"], spec["width"], 3)

        chunks = [self._build_vis_header(spec["vis_code"])]
        chan_samples = int(round(self.sr * spec["channel_ms"] / 1000.0))
        x_old = np.linspace(0, 1, spec["width"])
        x_new = np.linspace(0, 1, chan_samples)
        ch_map = {"R": 0, "G": 1, "B": 2}

        for row in range(spec["height"]):
            chunks.append(self._tone_freqs(self.FREQ_SYNC, spec["sync_ms"]))
            chunks.append(self._tone_freqs(self.FREQ_BLACK, spec["porch_ms"]))
            for ch in spec["channel_order"]:
                line = img_rgb[row, :, ch_map[ch]].astype(np.float32)
                resampled = np.interp(x_new, x_old, line)
                chunks.append(self._pixels_to_freq(resampled))
                chunks.append(self._tone_freqs(self.FREQ_BLACK, spec["sep_ms"]))

        freqs = np.concatenate(chunks)
        phase = 2.0 * np.pi * np.cumsum(freqs) / self.sr
        audio = np.sin(phase).astype(np.float32)
        return audio, freqs
