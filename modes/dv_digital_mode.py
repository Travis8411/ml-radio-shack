"""Clean-room baseband 4-FSK / C4FM synthesizers & frame helpers for DMR, P25 Phase 1, and M17.

Operates at 48 kHz (10 samples/symbol exact at 4800 baud) for flat discriminator / SDR audio.
Note: Proprietary AMBE+2 / IMBE voice vocoders are NOT implemented or bundled.
"""
from __future__ import annotations

import numpy as np

# Channel & modulation specs (4800 baud -> 10 samples/symbol @ 48 kHz)
DV_MODE_SPECS = {
    "dmr": {
        "baud": 4800.0,
        "bw_hz": 12500.0,
        "devs_hz": (-1944.0, -648.0, 648.0, 1944.0),
        "sync_hex": 0x755FD7DF75F7,  # BS voiced sync pattern (48-bit)
        "label": "DMR (ETSI 4-FSK / 12.5 kHz)",
    },
    "p25": {
        "baud": 4800.0,
        "bw_hz": 12500.0,
        "devs_hz": (-1800.0, -600.0, 600.0, 1800.0),
        "sync_hex": 0x5575F5FF77FF,  # P25 Phase 1 C4FM Frame Sync (48-bit)
        "label": "P25 Phase 1 (C4FM / 12.5 kHz)",
    },
    "m17": {
        "baud": 4800.0,
        "bw_hz": 9000.0,
        "devs_hz": (-2400.0, -800.0, 800.0, 2400.0),
        "sync_hex": 0x55F7,          # M17 LSF sync word (16-bit)
        "label": "M17 (Open 4-FSK / 9 kHz)",
    },
}

_M17_ALPHABET = " ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-/."


def m17_crc16(data: bytes) -> int:
    """Compute standard M17 CRC-16 (poly 0x5935, init 0xFFFF, MSB-first)."""
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x5935) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def m17_encode_callsign(call: str) -> bytes:
    """Base-40 encode up to 9-character M17 callsign into 6 big-endian bytes."""
    s = (call or "N0CALL").strip().upper()[:9]
    val = 0
    for ch in reversed(s):
        idx = _M17_ALPHABET.find(ch)
        if idx < 0:
            idx = 0
        val = val * 40 + idx
    return val.to_bytes(6, "big")


def build_m17_lsf(dst: str = "ALL", src: str = "N0CALL", can: int = 0, stream: bool = True) -> bytes:
    """Build a 30-byte M17 Link Setup Frame (DST + SRC + TYPE + META + CRC-16)."""
    dst_b = m17_encode_callsign(dst)
    src_b = m17_encode_callsign(src)
    # TYPE field: stream (1) or packet (0), 3200 bps voice = 0b10 in bits 1..2, CAN in bits 7..10
    type_val = ((1 if stream else 0) & 1) | (2 << 1) | ((int(can) & 0xF) << 7)
    meta = b"\x00" * 14
    body = dst_b + src_b + type_val.to_bytes(2, "big") + meta
    return body + m17_crc16(body).to_bytes(2, "big")


def _rrc_taps(sps: int, span_syms: int = 6, beta: float = 0.5) -> np.ndarray:
    """Unit-energy Root-Raised-Cosine shaping filter for clean 4-FSK / C4FM spectra."""
    n = span_syms * sps + 1
    t = (np.arange(n, dtype=np.float64) - (n - 1) / 2.0) / float(sps)
    h = np.zeros(n, dtype=np.float64)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-10:
            h[i] = 1.0 + beta * (4.0 / np.pi - 1.0)
        elif abs(abs(4.0 * beta * ti) - 1.0) < 1e-8:
            h[i] = (beta / np.sqrt(2.0)) * (
                (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * beta))
                + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * beta))
            )
        else:
            num = np.sin(np.pi * ti * (1.0 - beta)) + 4.0 * beta * ti * np.cos(np.pi * ti * (1.0 + beta))
            den = np.pi * ti * (1.0 - (4.0 * beta * ti) ** 2)
            h[i] = num / den
    h /= np.sum(h) + 1e-12
    return h


def _synth_4fsk(
    win_len: int,
    sr: int,
    devs_hz: tuple[float, float, float, float],
    baud: float = 4800.0,
    sync_bits: list[int] | None = None,
    payload_syms: list[int] | None = None,
    rng: np.random.Generator | None = None,
    beta: float = 0.5,
) -> np.ndarray:
    rng = rng or np.random.default_rng()
    sps = max(2, int(round(sr / baud)))
    n_syms = max(24, int(np.ceil(win_len / float(sps))) + 4)

    syms: list[int] = []
    if sync_bits:
        # Map dibits -> Gray/deviation indices (0..3)
        for i in range(0, len(sync_bits) - 1, 2):
            dibit = (sync_bits[i] << 1) | sync_bits[i + 1]
            # Standard C4FM/4-FSK mapping: 01->+max, 00->+min, 10->-min, 11->-max
            syms.append({3: 0, 2: 1, 0: 2, 1: 3}[dibit])
    if payload_syms:
        syms.extend(payload_syms)
    if len(syms) < n_syms:
        extra = rng.integers(0, 4, size=n_syms - len(syms)).tolist()
        syms.extend(extra)
    syms = syms[:n_syms]

    dev_arr = np.array([devs_hz[s] for s in syms], dtype=np.float64)
    inst_dev = np.repeat(dev_arr, sps)
    taps = _rrc_taps(sps, span_syms=6, beta=beta)
    shaped = np.convolve(inst_dev, taps, mode="same")[:win_len]
    # Output baseband discriminator waveform normalized to ~0.8 peak (flat audio / FM modulator input)
    max_dev = max(abs(devs_hz[0]), abs(devs_hz[3]))
    bb = np.clip(shaped / (max_dev * 1.25), -0.95, 0.95)
    return bb.astype(np.float32)


def _int_to_bits(val: int, n_bits: int) -> list[int]:
    return [(val >> (n_bits - 1 - i)) & 1 for i in range(n_bits)]


def make_dmr_signal(
    win_len: int,
    sr: int = 48000,
    variant: str = "DMR Tier II",
    color_code: int = 1,
    tg: int = 91,
    slot: int = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize DMR 4-FSK baseband (4800 baud, +/-648/+/-1944 Hz, 30 ms TDMA burst for Tier II)."""
    spec = DV_MODE_SPECS["dmr"]
    rng = rng or np.random.default_rng()
    sync_bits = _int_to_bits(spec["sync_hex"], 48)
    hdr_bits = _int_to_bits((color_code & 0xF) << 20 | (tg & 0xFFFFF), 24)
    payload_syms = [(hdr_bits[i] << 1) | hdr_bits[i + 1] for i in range(0, len(hdr_bits) - 1, 2)]
    bb = _synth_4fsk(win_len, sr, spec["devs_hz"], spec["baud"], sync_bits, payload_syms, rng=rng, beta=0.2)
    # Apply 30 ms active / 30 ms idle TDMA envelope on Tier II
    if "TIER I" not in variant.upper() and "DIRECT" not in variant.upper():
        slot_n = int(round(sr * 0.030))
        idx = np.arange(win_len)
        active = ((idx // max(1, slot_n)) % 2) == (0 if int(slot) == 1 else 1)
        bb = bb * active.astype(np.float32)
    return bb


def make_p25_signal(
    win_len: int,
    sr: int = 48000,
    variant: str = "P25 Phase 1 C4FM",
    nac: int = 0x293,
    tg: int = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize P25 Phase 1 C4FM baseband (4800 baud, +/-600/+/-1800 Hz, 48-bit FS + 12-bit NAC)."""
    spec = DV_MODE_SPECS["p25"]
    rng = rng or np.random.default_rng()
    sync_bits = _int_to_bits(spec["sync_hex"], 48)
    nid_bits = _int_to_bits(((nac & 0xFFF) << 12) | (tg & 0xFFF), 24)
    payload_syms = [(nid_bits[i] << 1) | nid_bits[i + 1] for i in range(0, len(nid_bits) - 1, 2)]
    return _synth_4fsk(win_len, sr, spec["devs_hz"], spec["baud"], sync_bits, payload_syms, rng=rng, beta=0.2)


def make_m17_signal(
    win_len: int,
    sr: int = 48000,
    dst: str = "ALL",
    src: str = "N0CALL",
    can: int = 0,
    stream: bool = True,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize M17 4-FSK baseband (4800 baud, +/-800/+/-2400 Hz, RRC alpha=0.5, LSF+CRC-16)."""
    spec = DV_MODE_SPECS["m17"]
    rng = rng or np.random.default_rng()
    lsf = build_m17_lsf(dst=dst, src=src, can=can, stream=stream)
    sync_bits = _int_to_bits(spec["sync_hex"], 16)
    lsf_bits: list[int] = []
    for byte in lsf:
        lsf_bits.extend(_int_to_bits(byte, 8))
    payload_syms = [(lsf_bits[i] << 1) | lsf_bits[i + 1] for i in range(0, len(lsf_bits) - 1, 2)]
    return _synth_4fsk(win_len, sr, spec["devs_hz"], spec["baud"], sync_bits, payload_syms, rng=rng, beta=0.5)
