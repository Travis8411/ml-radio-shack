import numpy as np

# Compact 5x7 uppercase bitmap font (each entry = 5 columns, 7 bits LSB=bottom -> MSB=top)
FONT_5X7 = {
    " ": [0x00, 0x00, 0x00, 0x00, 0x00],
    "A": [0x3F, 0x48, 0x48, 0x48, 0x3F], "B": [0x7F, 0x49, 0x49, 0x49, 0x36],
    "C": [0x3E, 0x41, 0x41, 0x41, 0x22], "D": [0x7F, 0x41, 0x41, 0x22, 0x1C],
    "E": [0x7F, 0x49, 0x49, 0x49, 0x41], "F": [0x7F, 0x48, 0x48, 0x48, 0x40],
    "G": [0x3E, 0x41, 0x49, 0x49, 0x2E], "H": [0x7F, 0x08, 0x08, 0x08, 0x7F],
    "I": [0x00, 0x41, 0x7F, 0x41, 0x00], "J": [0x02, 0x01, 0x41, 0x7E, 0x40],
    "K": [0x7F, 0x08, 0x14, 0x22, 0x41], "L": [0x7F, 0x01, 0x01, 0x01, 0x01],
    "M": [0x7F, 0x20, 0x18, 0x20, 0x7F], "N": [0x7F, 0x20, 0x10, 0x08, 0x7F],
    "O": [0x3E, 0x41, 0x41, 0x41, 0x3E], "P": [0x7F, 0x48, 0x48, 0x48, 0x30],
    "Q": [0x3E, 0x41, 0x45, 0x42, 0x3D], "R": [0x7F, 0x48, 0x4C, 0x4A, 0x31],
    "S": [0x32, 0x49, 0x49, 0x49, 0x26], "T": [0x40, 0x40, 0x7F, 0x40, 0x40],
    "U": [0x7E, 0x01, 0x01, 0x01, 0x7E], "V": [0x7C, 0x02, 0x01, 0x02, 0x7C],
    "W": [0x7F, 0x02, 0x0C, 0x02, 0x7F], "X": [0x63, 0x14, 0x08, 0x14, 0x63],
    "Y": [0x70, 0x08, 0x07, 0x08, 0x70], "Z": [0x43, 0x45, 0x49, 0x51, 0x61],
    "0": [0x3E, 0x45, 0x49, 0x51, 0x3E], "1": [0x00, 0x21, 0x7F, 0x01, 0x00],
    "2": [0x23, 0x45, 0x49, 0x49, 0x31], "3": [0x22, 0x41, 0x49, 0x49, 0x36],
    "4": [0x0C, 0x14, 0x24, 0x7F, 0x04], "5": [0x72, 0x51, 0x51, 0x51, 0x4E],
    "6": [0x1E, 0x29, 0x49, 0x49, 0x06], "7": [0x40, 0x47, 0x48, 0x50, 0x60],
    "8": [0x36, 0x49, 0x49, 0x49, 0x36], "9": [0x30, 0x49, 0x49, 0x4A, 0x3C],
    "/": [0x02, 0x04, 0x08, 0x10, 0x20], "-": [0x08, 0x08, 0x08, 0x08, 0x08],
    ".": [0x00, 0x03, 0x03, 0x00, 0x00], "?": [0x20, 0x40, 0x45, 0x48, 0x30],
}


def text_to_hell_pixels(text: str) -> np.ndarray:
    """Convert text string into a 1D binary pixel stream (7 vertical pixels/col, bottom->top)."""
    bits = []
    for ch in text.upper():
        cols = FONT_5X7.get(ch, FONT_5X7[" "])
        for c in cols:
            for row in range(7):
                bits.append((c >> row) & 1)
        bits.extend([0] * 7)  # 1-column inter-character space
    return np.array(bits, dtype=np.float32)


def parse_hell_variant(variant: str) -> tuple[float, bool, float]:
    """Return (pixel_baud, is_fsk, shift_hz)."""
    v = (variant or "").upper()
    if "SLOW" in v:
        return 14.0, False, 0.0
    if "FSK" in v and "105" in v:
        return 105.0, True, 122.5
    if "FSK" in v:
        return 245.0, True, 245.0
    return 122.5, False, 0.0


def encode_hell_text(text: str, sr: int = 12000, center_hz: float = 1000.0, variant: str = "Feld-Hell (122.5 baud OOK)") -> np.ndarray:
    """Modulate real Hellschreiber text (Feld-Hell 122.5, Slow-Hell 14, FSK-Hell 105/245)."""
    baud, is_fsk, shift_hz = parse_hell_variant(variant)
    spp = max(8, int(round(sr / baud)))
    pix = text_to_hell_pixels(text or "CQ DE N0CALL")
    mask = np.repeat(pix, spp)
    t = np.arange(len(mask), dtype=np.float64) / float(sr)
    if is_fsk:
        freqs = center_hz + (mask - 0.5) * shift_hz
        return np.sin(2.0 * np.pi * np.cumsum(freqs) / float(sr)).astype(np.float32)
    # Soft-shaped OOK envelope to prevent key clicks
    k = max(3, (spp // 5) | 1)
    env = np.convolve(mask, np.ones(k, dtype=np.float32) / k, mode="same")
    return (env * np.sin(2.0 * np.pi * center_hz * t)).astype(np.float32)


def make_hell_segment(
    win_len: int,
    sr: int = 12000,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate (clean_wav, pixel_mask) pair for training HeavySeqTracker on Feld-Hell."""
    rng = rng or np.random.default_rng()
    alphabet = list(FONT_5X7.keys())
    msg = "".join(rng.choice(alphabet, size=14))
    baud = 122.5
    spp = max(8, int(round(sr / baud)))
    pix = text_to_hell_pixels(msg)
    mask = np.repeat(pix, spp)
    if len(mask) < win_len:
        mask = np.pad(mask, (0, win_len - len(mask)))
    else:
        start = int(rng.integers(0, max(1, len(mask) - win_len)))
        mask = mask[start:start + win_len]

    f0 = float(rng.uniform(500.0, 2200.0))
    k = max(3, (spp // 5) | 1)
    env = np.convolve(mask, np.ones(k, dtype=np.float32) / k, mode="same")
    t = np.arange(win_len, dtype=np.float64) / float(sr)
    wav = (env * np.sin(2.0 * np.pi * f0 * t)).astype(np.float32)
    return wav, mask.astype(np.float32)
