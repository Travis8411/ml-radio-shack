def lerp(a: float, b: float, t: float) -> float:
    t = max(0.0, min(1.0, t))
    return a + (b - a) * t


def scale_impairments(base_imp: dict, progress: float, start_floor: float = 0.25) -> dict:
    """
    Smoothly ramps difficulty from `start_floor` (at step 0) to 1.0 (at final step).
    - Probabilities (double_prob, qrm_prob, tts_qrm_prob, etc.) scale upward.
    - snr_db_min drops downward toward the configured hard floor.
    - offset_hz_max widens upward toward the configured max drift.
    - sir_db_min drops downward (making colliding packets tougher to separate).
    """
    c = start_floor + (1.0 - start_floor) * max(0.0, min(1.0, progress))
    scaled = dict(base_imp)

    for key in ("double_prob", "triple_prob", "qrm_prob", "tts_qrm_prob"):
        if key in base_imp:
            scaled[key] = float(base_imp[key]) * c

    if "snr_db_min" in base_imp and "snr_db_max" in base_imp:
        hard_min = float(base_imp["snr_db_min"])
        hi = float(base_imp["snr_db_max"])
        easy_min = min(hi - 2.0, hard_min + 10.0)
        scaled["snr_db_min"] = lerp(easy_min, hard_min, c)

    if "offset_hz_max" in base_imp:
        scaled["offset_hz_max"] = float(base_imp["offset_hz_max"]) * c

    if "sir_db_min" in base_imp and "sir_db_max" in base_imp:
        hard_sir = float(base_imp["sir_db_min"])
        max_sir = float(base_imp["sir_db_max"])
        scaled["sir_db_min"] = lerp(max_sir - 1.0, hard_sir, c)

    return scaled
