from dataclasses import dataclass


@dataclass(frozen=True)
class ModeProfile:
    onnx_file: str
    post_mode: str          # "afsk_fsk" | "sstv_fm" | "waveform_passthrough"
    sr: int = 12000
    block_size: int = 4096
    overlap: int = 2048
    mark_hz: float = 0.0
    space_hz: float = 0.0
    baud: float = 0.0
    freq_min: float = 1100.0
    freq_max: float = 2400.0


PROFILES: dict[str, ModeProfile] = {
    "VHF/UHF Packet (1200 baud FM)": ModeProfile(
        onnx_file="packet_vhf1200_v1.onnx",
        post_mode="afsk_fsk",
        sr=12000,
        block_size=4096,
        overlap=2048,
        mark_hz=1200.0,
        space_hz=2200.0,
        baud=1200.0,
    ),
    "HF Packet (300 baud SSB)": ModeProfile(
        onnx_file="packet_hf300_v1.onnx",
        post_mode="afsk_fsk",
        sr=12000,
        block_size=4096,
        overlap=2048,
        mark_hz=1600.0,
        space_hz=1800.0,
        baud=300.0,
    ),
    "SSTV (Multi-Mode HF)": ModeProfile(
        onnx_file="sstv_prefilter_v2.onnx",
        post_mode="sstv_fm",
        sr=12000,
        block_size=4096,
        overlap=2048,
        freq_min=1100.0,
        freq_max=2400.0,
    ),
    "WEFAX (120 LPM HF)": ModeProfile(
        onnx_file="wefax_v1.onnx",
        post_mode="sstv_fm",
        sr=12000,
        block_size=4096,
        overlap=2048,
        freq_min=1400.0,
        freq_max=2400.0,
    ),
    "RTTY (45.45 baud 170Hz)": ModeProfile(
        onnx_file="rtty_45_v1.onnx",
        post_mode="afsk_fsk",
        sr=12000,
        block_size=4096,
        overlap=2048,
        mark_hz=2125.0,
        space_hz=2295.0,
        baud=45.45,
    ),
    "CW (Morse OOK)": ModeProfile(
        onnx_file="cw_ook_v1.onnx",
        post_mode="afsk_fsk",
        sr=12000,
        block_size=4096,
        overlap=2048,
        mark_hz=700.0,
        space_hz=0.0,
        baud=20.0,
    ),
    "PSK31 (HF Denoiser)": ModeProfile(
        onnx_file="psk31_denoise_v1.onnx",
        post_mode="waveform_passthrough",
        sr=12000,
        block_size=4096,
        overlap=2048,
    ),
    "Olivia (MFSK Denoiser)": ModeProfile(
        onnx_file="olivia_denoise_v1.onnx",
        post_mode="waveform_passthrough",
        sr=12000,
        block_size=4096,
        overlap=2048,
    ),
    "SSB Voice (HF Denoiser)": ModeProfile(
        onnx_file="ssb_voice_v1.onnx",
        post_mode="waveform_passthrough",
        sr=12000,
        block_size=4096,
        overlap=2048,
    ),
    # --- Newly added HF modes ---
    "MT63 (HF Denoiser)": ModeProfile(
        onnx_file="mt63_denoise_v1.onnx",
        post_mode="waveform_passthrough",
        sr=12000,
        block_size=4096,
        overlap=2048,
    ),
    "IFK (DominoEX / THOR)": ModeProfile(
        onnx_file="dominoex_denoise_v1.onnx",
        post_mode="waveform_passthrough",
        sr=12000,
        block_size=4096,
        overlap=2048,
    ),
    "MFSK16 (HF Denoiser)": ModeProfile(
        onnx_file="mfsk16_denoise_v1.onnx",
        post_mode="waveform_passthrough",
        sr=12000,
        block_size=4096,
        overlap=2048,
    ),
    "Winlink (HF Denoiser)": ModeProfile(
        onnx_file="winlink_denoise_v1.onnx",
        post_mode="waveform_passthrough",
        sr=12000,
        block_size=4096,
        overlap=2048,
    ),
    "Packet 9600 (G3RUH 48kHz)": ModeProfile(
        onnx_file="packet_9600_v1.onnx",
        post_mode="afsk_fsk",
        sr=48000,
        block_size=8192,
        overlap=4096,
        baud=9600.0,
    ),
}

def resolve_model_path(light_filename: str, tier: str = "light") -> tuple[str, str]:
    if not is_ml_supported(light_filename):
        return "", "analog"
    if str(tier).lower() == "heavy" and prefers_light_until_retrained(light_filename):
        tier = "light"
    if str(tier).lower() == "analog":
        return "", "analog"
    """Resolve an ONNX model path for 'light' or 'heavy' tier with automatic fallback.

    Returns (resolved_path, active_tier) where active_tier is 'heavy', 'light', or 'light (fallback)'.
    """
    import os
    stem, ext = os.path.splitext(os.path.basename(light_filename))

    if tier == "heavy":
        # Map known v1/v2 light filenames to heavy v3 names
        heavy_candidates = [
            os.path.join("exports", "heavy", f"{stem}_v3_heavy{ext}"),
            os.path.join("exports", "heavy", f"{stem.split('_')[0]}_v3_heavy{ext}"),
        ]
        # Special case for merged IFK profile
        if "dominoex" in stem or "thor" in stem or "ifk" in stem:
            heavy_candidates.insert(0, os.path.join("exports", "heavy", f"ifk_v3_heavy{ext}"))
        if "packet_hf300" in stem:
            heavy_candidates.insert(0, os.path.join("exports", "heavy", f"hf300_v3_heavy{ext}"))
        if "rtty_45" in stem:
            heavy_candidates.insert(0, os.path.join("exports", "heavy", f"rtty_v3_heavy{ext}"))
        if "packet_9600" in stem:
            heavy_candidates.insert(0, os.path.join("exports", "heavy", f"pkt9600_v3_heavy{ext}"))
        if "packet_vhf1200" in stem:
            heavy_candidates.insert(0, os.path.join("exports", "heavy", f"vhf1200_v3_heavy{ext}"))
        if "ssb_voice" in stem:
            heavy_candidates.insert(0, os.path.join("exports", "heavy", f"ssb_voice_v3_heavy{ext}"))
        if "mode_classifier" in stem:
            heavy_candidates.insert(0, os.path.join("exports", "heavy", f"mode_classifier_v3_heavy{ext}"))

        for cand in heavy_candidates:
            if os.path.exists(cand):
                return cand, "heavy"

        # Fall back to light if heavy model isn't exported yet
        light_path, _ = resolve_model_path(light_filename, tier="light")
        return light_path, "light (fallback)"

    # Light tier lookup order: exports/light/ -> repo root -> sibling ML-radio-prefilter/
    for cand in (
        os.path.join("exports", "light", os.path.basename(light_filename)),
        light_filename,
        os.path.join("..", "ML-radio-prefilter", os.path.basename(light_filename)),
    ):
        if os.path.exists(cand):
            return cand, "light"

    return light_filename, "light"

# --- Extended Digital & Weak-Signal Modes (FT8/JS8, FT4/FT2, Hellschreiber) ---
def _register_extended_profiles():
    import copy
    import dataclasses

    base_tf = next(
        (v for k, v in PROFILES.items() if "olivia" in k.lower() or "psk" in k.lower()),
        next(iter(PROFILES.values())),
    )
    base_seq = next(
        (v for k, v in PROFILES.items() if "cw" in k.lower()),
        next(iter(PROFILES.values())),
    )

    def _clone(template, name, onnx_file, sr=12000):
        updates = {"onnx_file": onnx_file, "sr": sr}
        if dataclasses.is_dataclass(template):
            valid = {f.name for f in dataclasses.fields(template)}
            kw = {k: v for k, v in updates.items() if k in valid}
            for nf in ("name", "label", "title", "mode"):
                if nf in valid:
                    kw[nf] = name
            return dataclasses.replace(template, **kw)
        if hasattr(template, "_replace") and hasattr(template, "_fields"):
            valid = set(template._fields)
            kw = {k: v for k, v in updates.items() if k in valid}
            for nf in ("name", "label", "title", "mode"):
                if nf in valid:
                    kw[nf] = name
            return template._replace(**kw)
        if isinstance(template, dict):
            d = dict(template)
            d.update(updates)
            for nf in ("name", "label", "title"):
                if nf in d:
                    d[nf] = name
            return d
        obj = copy.copy(template)
        for k, v in updates.items():
            try:
                setattr(obj, k, v)
            except Exception:
                object.__setattr__(obj, k, v)
        for nf in ("name", "label", "title"):
            if hasattr(obj, nf):
                try:
                    setattr(obj, nf, name)
                except Exception:
                    object.__setattr__(obj, nf, name)
        return obj

    PROFILES["FT8 / JS8Call"] = _clone(base_tf, "FT8 / JS8Call", "ft8_js8_denoise_v1.onnx", 12000)
    PROFILES["JS8Call"] = _clone(base_tf, "JS8Call", "ft8_js8_denoise_v1.onnx", 12000)
    PROFILES["FT4 / FT2"] = _clone(base_tf, "FT4 / FT2", "ft4_ft2_denoise_v1.onnx", 12000)
    PROFILES["Hellschreiber"] = _clone(base_seq, "Hellschreiber", "hell_ook_v1.onnx", 12000)
    PROFILES["WSPR"] = _clone(base_tf, "WSPR", "wspr_denoise_v1.onnx", 12000)
    PROFILES["MSK144"] = _clone(base_tf, "MSK144", "msk144_denoise_v1.onnx", 12000)
    PROFILES["JT65"] = _clone(base_tf, "JT65", "jt65_denoise_v1.onnx", 12000)
    PROFILES["Q65"] = _clone(base_tf, "Q65", "q65_denoise_v1.onnx", 12000)
    PROFILES["FreeDV"] = _clone(base_tf, "FreeDV", "freedv_denoise_v1.onnx", 12000)
    PROFILES["DMR"] = _clone(base_seq, "DMR", "dmr_denoise_v1.onnx", 48000)
    PROFILES["P25"] = _clone(base_seq, "P25", "p25_denoise_v1.onnx", 48000)
    PROFILES["M17"] = _clone(base_seq, "M17", "m17_denoise_v1.onnx", 48000)
    PROFILES["JTTY (31.25 baud 4-GFSK)"] = _clone(base_tf, "JTTY (31.25 baud 4-GFSK)", "jtty_denoise_v1.onnx", 12000)

_register_extended_profiles()

# Active ML denoisers (12 families + mode_classifier for AutoModeDetector)
ML_ENABLED_FAMILIES = frozenset({
    "ssb_voice", "sstv", "wefax", "hell", "cw", "mode_classifier",
    "rtty", "hf300", "vhf1200", "pkt9600",
    "olivia", "ifk", "mfsk16", "jtty", "psk31", "mt63",
})
ML_ENABLED_STEM_PREFIXES = (
    "ssb_voice", "sstv", "wefax", "hell", "cw_", "mode_classifier",
    "rtty", "hf300", "packet_hf300", "vhf1200", "packet_vhf1200",
    "pkt9600", "packet_9600", "olivia", "ifk", "dominoex", "mfsk16", "jtty", "psk31", "mt63",
)
# Route these to Light even when Tier='heavy' until their fixed Heavy models pass re-bench
PREFER_LIGHT_PREFIXES = ()


def is_ml_supported(identifier: str) -> bool:
    s = (identifier or "").strip().lower()
    if not s:
        return False
    if s in ML_ENABLED_FAMILIES:
        return True
    base = s.replace("\\", "/").rsplit("/", 1)[-1]
    if base.endswith(".onnx"):
        return base.startswith(ML_ENABLED_STEM_PREFIXES)
    return any(tok in s for tok in (
        "ssb voice", "sstv", "wefax", "hell", "cw (", "morse", "classifier",
        "rtty", "hf packet", "300 baud", "vhf/uhf packet", "1200 baud",
        "packet 9600", "olivia", "ifk", "dominoex", "mfsk16", "jtty", "psk31", "mt63",
    ))


def prefers_light_until_retrained(identifier: str) -> bool:
    s = (identifier or "").strip().lower().replace("\\", "/").rsplit("/", 1)[-1]
    return bool(PREFER_LIGHT_PREFIXES) and s.startswith(PREFER_LIGHT_PREFIXES)

def get_fm_unscale(identifier: str, tier: str = "heavy") -> tuple[float, float]:
    """Return (scale, offset) so freq_hz = scale * out + offset matches model training."""
    s = (identifier or "").strip().lower().replace("\\", "/").rsplit("/", 1)[-1]
    t = (tier or "").strip().lower()
    if "sstv_prefilter_v2" in s or (t == "light" and "sstv" in s):
        return 1300.0, 1100.0
    if "wefax_v1" in s or (t == "light" and "wefax" in s):
        return 1000.0, 1400.0
    return 800.0, 1900.0
