import numpy as np
from scipy.signal import butter, filtfilt


def _bits_to_nrzi(bits: np.ndarray) -> np.ndarray:
    """AX.25 NRZI: 0 toggles tone, 1 holds tone."""
    out = np.empty_like(bits)
    state = 1
    for i, b in enumerate(bits):
        if b == 0:
            state ^= 1
        out[i] = state
    return out


def _bit_stuff(payload: np.ndarray) -> np.ndarray:
    out, ones = [], 0
    for b in payload:
        out.append(int(b))
        if b == 1:
            ones += 1
            if ones == 5:
                out.append(0)
                ones = 0
        else:
            ones = 0
    return np.array(out, dtype=np.int32)


def make_ax25_mark_mask(
    n_samples: int, sr: int, baud: float, rng: np.random.Generator
) -> np.ndarray:
    """Returns per-sample mark target (1.0=mark, 0.0=space) with 0x7E flags and bit-stuffing."""
    flag = np.array([0, 1, 1, 1, 1, 1, 1, 0], dtype=np.int32)
    n_pre = int(rng.integers(4, 18))
    payload = _bit_stuff(rng.integers(0, 2, size=int(rng.integers(120, 400))))
    frame_bits = np.concatenate([np.tile(flag, n_pre), payload, flag, flag])
    nrzi = _bits_to_nrzi(frame_bits)

    spb = sr / baud
    idx = np.floor(np.arange(n_samples) / spb).astype(np.int64)
    return nrzi[idx % len(nrzi)].astype(np.float32)


def _synth_afsk(
    mark_mask: np.ndarray,
    sr: int,
    mark_hz: float,
    space_hz: float,
    rng: np.random.Generator,
) -> np.ndarray:
    freqs = np.where(mark_mask > 0.5, mark_hz, space_hz).astype(np.float32)
    phi0 = float(rng.uniform(0.0, 2.0 * np.pi))
    phase = phi0 + 2.0 * np.pi * np.cumsum(freqs) / sr
    return np.sin(phase).astype(np.float32)


def _apply_twist(
    x: np.ndarray,
    sr: int,
    mid_hz: float,
    rng: np.random.Generator,
    max_db: float = 8.0,
) -> np.ndarray:
    twist_db = float(rng.uniform(-max_db, max_db))
    if abs(twist_db) <= 0.5:
        return x
    b, a = butter(1, mid_hz / (sr / 2.0), btype="high")
    hp = filtfilt(b, a, x).astype(np.float32)
    gain = 10.0 ** (twist_db / 20.0) - 1.0
    return (x + 0.5 * gain * hp).astype(np.float32)


def _fm_modulate_complex(audio: np.ndarray, sr: int, dev_hz: float, cfo_hz: float = 0.0) -> np.ndarray:
    """Complex baseband FM modulator: exp(j * (2*pi*dev*integral(audio) + 2*pi*cfo*t))."""
    phase = 2.0 * np.pi * np.cumsum(dev_hz * audio + cfo_hz) / sr
    return np.exp(1j * phase).astype(np.complex64)


def _fm_demodulate_discriminator(iq: np.ndarray, sr: int, dev_hz: float) -> np.ndarray:
    """Hard-limited FM discriminator via phase derivative: arg(iq[n] * conj(iq[n-1]))."""
    # Normalize amplitude to emulate an IF limiter stage
    mag = np.abs(iq) + 1e-8
    iq_lim = iq / mag
    prod = iq_lim[1:] * np.conj(iq_lim[:-1])
    dphi = np.angle(prod).astype(np.float32)
    audio = dphi * (sr / (2.0 * np.pi * max(dev_hz, 1.0)))
    return np.concatenate([[audio[0]], audio]).astype(np.float32)


def add_pwm_and_smps_qrm(
    n: int, sr: int, rng: np.random.Generator
) -> np.ndarray:
    """
    Synthesizes realistic power-supply / PWM QRM in the 0–3.5 kHz audio band:
      1. 60/120 Hz mains hum harmonics (bad ground loops / linear PSU ripple)
      2. PWM buzzing (fundamental + odd/even harmonics with variable duty cycle)
      3. Switching power supply (SMPS) hash: pulsed bursts drifting slightly in frequency
    """
    t = np.arange(n, dtype=np.float32) / sr
    out = np.zeros(n, dtype=np.float32)

    # 1. Mains / alternator ripple (60 Hz or 120 Hz + harmonics)
    if rng.random() < 0.65:
        f_hum = float(rng.choice([60.0, 120.0]))
        phi = float(rng.uniform(0, 2.0 * np.pi))
        for h in range(1, int(rng.integers(3, 8))):
            if h * f_hum < sr * 0.45:
                out += (1.0 / h) * np.sin(2.0 * np.pi * h * f_hum * t + phi * h).astype(np.float32)
        out *= float(rng.uniform(0.05, 0.25))

    # 2. PWM / LED-dimmer / motor-controller buzz (harmonic comb)
    if rng.random() < 0.60:
        f_pwm = float(rng.uniform(180.0, 950.0))
        duty = float(rng.uniform(0.10, 0.50))
        drift = float(rng.uniform(-12.0, 12.0)) * (t / max(t[-1], 1e-6))
        phase = (np.cumsum(f_pwm + drift) / sr) % 1.0
        pwm = np.where(phase < duty, 1.0, -1.0).astype(np.float32)
        # Bandlimit through receiver audio filter (300–3000 Hz)
        b, a = butter(3, [300.0 / (sr / 2.0), 3000.0 / (sr / 2.0)], btype="band")
        pwm_bp = filtfilt(b, a, pwm).astype(np.float32)
        rms = float(np.sqrt(np.mean(pwm_bp * pwm_bp) + 1e-12))
        out += float(rng.uniform(0.08, 0.35)) * (pwm_bp / rms)

    # 3. SMPS hash (repetitive high-frequency burst modulation / wall-wart noise)
    if rng.random() < 0.50:
        f_rep = float(rng.uniform(50.0, 240.0))  # Burst repetition rate
        mod = (np.sin(2.0 * np.pi * f_rep * t + rng.uniform(0, 6.28)) > 0.35).astype(np.float32)
        raw = rng.normal(0.0, 1.0, size=n).astype(np.float32)
        lo = float(rng.uniform(500.0, 1400.0))
        hi = min(sr * 0.45, lo + float(rng.uniform(600.0, 1600.0)))
        b, a = butter(2, [lo / (sr / 2.0), hi / (sr / 2.0)], btype="band")
        hash_sig = filtfilt(b, a, raw * mod).astype(np.float32)
        rms = float(np.sqrt(np.mean(hash_sig * hash_sig) + 1e-12))
        out += float(rng.uniform(0.08, 0.30)) * (hash_sig / rms)

    return out.astype(np.float32)


def apply_fm_qrm_and_doubles(
    clean_audio: np.ndarray,
    sr: int,
    mark_hz: float,
    space_hz: float,
    baud: float,
    rng: np.random.Generator,
    double_prob: float = 0.70,
    triple_prob: float = 0.25,
    qrm_prob: float = 0.80,
    use_rf_capture: bool = True,
    rf_capture_prob: float = 0.75,
) -> np.ndarray:
    """
    Realistic FM packet channel simulator with:
      - Optional RF complex-baseband FM capture effect (limiter + phase discriminator)
      - Overlapping AX.25 'doubles' and 'triples'
      - PWM, SMPS hash, and mains hum harmonic QRM
      - Pre-emphasis/de-emphasis twist and rapid multipath flutter
    """
    n = len(clean_audio)
    t = np.arange(n, dtype=np.float32) / sr
    mid_hz = 0.5 * (mark_hz + space_hz)
    dev_hz = 3000.0  # Typical narrowband FM packet deviation (Hz)

    # 1. Twist on the desired packet
    sig_main = _apply_twist(clean_audio.copy(), sr, mid_hz, rng, max_db=8.0)

    # Decide number of colliding packets
    n_interferers = 0
    if rng.random() < double_prob:
        n_interferers += 1
        if rng.random() < triple_prob:
            n_interferers += 1

    interferers = []
    for _ in range(n_interferers):
        other_mark = make_ax25_mark_mask(n, sr, baud, rng)
        m_off = float(rng.uniform(-45.0, 45.0))
        s_off = float(rng.uniform(-45.0, 45.0))
        other_sig = _synth_afsk(other_mark, sr, mark_hz + m_off, space_hz + s_off, rng)
        other_sig = _apply_twist(other_sig, sr, mid_hz, rng, max_db=8.0)

        # Partial or full window overlap
        if rng.random() < 0.5:
            start = int(rng.integers(0, max(1, int(0.6 * n))))
            dur = int(rng.integers(max(1, int(0.25 * n)), n - start + 1))
            env = np.zeros(n, dtype=np.float32)
            env[start:start + dur] = 1.0
            other_sig *= env

        sir_db = float(rng.uniform(1.5, 10.0))
        scale = 10.0 ** (-sir_db / 20.0)
        cfo_hz = float(rng.uniform(-400.0, 400.0))
        interferers.append((other_sig, scale, cfo_hz))

    # 2. Mix either in RF complex baseband (FM capture effect) or linear audio
    if use_rf_capture and rng.random() < rf_capture_prob:
        iq_total = _fm_modulate_complex(sig_main, sr, dev_hz, cfo_hz=0.0)
        for other_sig, scale, cfo_hz in interferers:
            iq_total += scale * _fm_modulate_complex(other_sig, sr, dev_hz, cfo_hz=cfo_hz)

        # Add complex white noise before the limiter/discriminator
        snr_db = float(rng.uniform(0.0, 20.0))
        noise_std = (1.0 / np.sqrt(2.0)) * (10.0 ** (-snr_db / 20.0))
        iq_total += (
            rng.normal(0.0, noise_std, size=n) + 1j * rng.normal(0.0, noise_std, size=n)
        ).astype(np.complex64)

        x = _fm_demodulate_discriminator(iq_total, sr, dev_hz)
        # Receiver de-emphasis / audio passband filter (300–3000 Hz)
        b, a = butter(3, [300.0 / (sr / 2.0), 3000.0 / (sr / 2.0)], btype="band")
        x = filtfilt(b, a, x).astype(np.float32)
    else:
        x = sig_main
        for other_sig, scale, _ in interferers:
            x += scale * other_sig
        snr_db = float(rng.uniform(-2.0, 18.0))
        sig_rms = float(np.sqrt(np.mean(clean_audio * clean_audio) + 1e-12))
        noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        x += rng.normal(0.0, noise_rms, size=n).astype(np.float32)

    # 3. Multipath / picket-fencing flutter
    if rng.random() < 0.70:
        f_flut = float(rng.uniform(4.0, 24.0))
        depth = float(rng.uniform(0.20, 0.75))
        x *= (1.0 - depth * (0.5 + 0.5 * np.sin(2.0 * np.pi * f_flut * t + rng.uniform(0, 6.28)))).astype(np.float32)

    # 4. Heavy QRM layer: PWM/SMPS/hum + heterodynes + splatter + ignition pops
    if rng.random() < qrm_prob:
        x += add_pwm_and_smps_qrm(n, sr, rng)

        if rng.random() < 0.55:
            f0 = float(rng.uniform(600.0, 2800.0))
            df = float(rng.uniform(-120.0, 120.0)) if rng.random() < 0.5 else 0.0
            f_inst = f0 + df * (t / max(t[-1], 1e-6))
            ph = 2.0 * np.pi * np.cumsum(f_inst) / sr + float(rng.uniform(0, 6.28))
            x += (float(rng.uniform(0.08, 0.40)) * np.sin(ph)).astype(np.float32)

        if rng.random() < 0.45:
            for _ in range(int(rng.integers(2, 10))):
                idx = int(rng.integers(0, max(1, n - 40)))
                w = int(rng.integers(6, 36))
                x[idx:idx + w] += rng.normal(0.0, float(rng.uniform(0.8, 2.5)), size=w).astype(np.float32)

    return x.astype(np.float32)
