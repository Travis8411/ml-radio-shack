#!/usr/bin/env python3
# Copyright (C) 2026 Travis Rodriguez
# SPDX-License-Identifier: GPL-3.0-or-later
"""Exhaustive encoder/decoder robustness benchmark for ml-radio-shack.

Tests every submode in shack.decoders.MODE_VARIANTS through MultiChannelDecoder
across clean, AWGN, low-SNR, frequency-offset, multipath reverb, and low-level
AGC stress scenarios, plus routing integrity and Real-Time Factor (RTF).

Usage:
    PYTHONPATH=. python3 benchmark_all_modes.py
    PYTHONPATH=. python3 benchmark_all_modes.py --families cw,rtty,psk31,mt63
    PYTHONPATH=. python3 benchmark_all_modes.py --quick
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
import re
import time
from dataclasses import dataclass, asdict
from typing import Any, Callable

import numpy as np

from shack.decoders import (
    MODE_VARIANTS,
    MultiChannelDecoder,
    profile_family,
    encode_ax25_packet,
    encode_sstv_test_card,
    encode_wefax_signal,
    HellTapeDecoder,
)
from shack.chat_modems import (
    encode_ifk_text,
    encode_mfsk_text,
    encode_olivia_text,
    encode_mt63_text,
)
from shack.jtty import encode_jtty_text
from shack.freedv_codec2 import FreeDVCodec2

try:
    from modes.hell_mode import encode_hell_text
except Exception:
    encode_hell_text = None

try:
    from shack.analog_dsp import AnalogDSPChain
except Exception:
    AnalogDSPChain = None

try:
    from shack.winlink_b2f import WinlinkB2FSession
except Exception:
    WinlinkB2FSession = None


MSG_STD = "CQ DE N0CALL EL98 K"
SR_DEFAULT = 12000


# ---------------------------------------------------------------------------
# Metrics & Signal Impairment Helpers
# ---------------------------------------------------------------------------

def levenshtein_sim(ref: str, hyp: str, case_insensitive: bool = True) -> float:
    a = " ".join(ref.split())
    b = " ".join(hyp.split())
    if case_insensitive:
        a, b = a.upper(), b.upper()
    if not a:
        return 1.0 if not b else 0.0
    if not b:
        return 0.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    dist = prev[-1]
    return max(0.0, 1.0 - dist / float(max(len(a), len(b))))


def add_awgn(wav: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    return (wav + sigma * rng.standard_normal(len(wav))).astype(np.float32)


def add_reverb(wav: np.ndarray, sr: int, delay_ms: float = 15.0, gain: float = 0.35) -> np.ndarray:
    d = max(1, int(round(sr * delay_ms / 1000.0)))
    out = np.zeros(len(wav) + d, dtype=np.float32)
    out[:len(wav)] += wav
    out[d:] += gain * wav
    return out


def pad_wav(sig: np.ndarray, sr: int, lead_s: float = 0.5, trail_s: float = 0.8, scale: float = 0.35) -> np.ndarray:
    s = np.asarray(sig, dtype=np.float32)
    pk = float(np.max(np.abs(s))) if len(s) else 0.0
    if pk > 1e-6:
        s = (s / pk) * scale
    return np.concatenate([
        np.zeros(int(round(sr * lead_s)), dtype=np.float32),
        s,
        np.zeros(int(round(sr * trail_s)), dtype=np.float32),
    ])


def call_compat(fn: Callable, *args, **kwargs):
    """Call `fn` passing only keyword arguments it actually accepts."""
    sig = inspect.signature(fn)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in params}
    return fn(*args, **filtered)


def discover_fn(module_names: list[str], fn_names: list[str]) -> Callable | None:
    for mod_name in module_names:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        for fn_name in fn_names:
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                return fn
    return None


# ---------------------------------------------------------------------------
# Built-in Fallback Synthesizers (CW, RTTY, BPSK) when repo has no TX helper
# ---------------------------------------------------------------------------

_MORSE = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.",
    "G": "--.", "H": "....", "I": "..", "J": ".---", "K": "-.-", "L": ".-..",
    "M": "--", "N": "-.", "O": "---", "P": ".--.", "Q": "--.-", "R": ".-.",
    "S": "...", "T": "-", "U": "..-", "V": "...-", "W": ".--", "X": "-..-",
    "Y": "-.--", "Z": "--..", "0": "-----", "1": ".----", "2": "..---",
    "3": "...--", "4": "....-", "5": ".....", "6": "-....", "7": "--...",
    "8": "---..", "9": "----.", "/": "-..-.",
}


def synth_cw(text: str, sr: int = 12000, center_hz: float = 1500.0, variant: str = "Standard CW (20 WPM)") -> np.ndarray:
    m = re.findall(r"(\d+)", variant)
    char_wpm = float(m[0]) if m else 20.0
    eff_wpm = float(m[1]) if ("FARNSWORTH" in variant.upper() and len(m) >= 2) else char_wpm
    dot_s = 1.2 / max(5.0, char_wpm)
    # Farnsworth stretches inter-character and inter-word gaps
    gap_mult = max(1.0, char_wpm / max(5.0, eff_wpm))
    ramp_n = max(4, int(round(sr * 0.005)))

    env_parts = []
    def _tone(dur_s: float, on: bool):
        n = max(1, int(round(sr * dur_s)))
        arr = np.ones(n, dtype=np.float32) if on else np.zeros(n, dtype=np.float32)
        if on and n > 2 * ramp_n:
            r = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, ramp_n, dtype=np.float32))
            arr[:ramp_n] *= r
            arr[-ramp_n:] *= r[::-1]
        env_parts.append(arr)

    words = text.upper().split()
    for wi, word in enumerate(words):
        for ci, ch in enumerate(word):
            code = _MORSE.get(ch, "")
            for ei, sym in enumerate(code):
                _tone(dot_s * (3.0 if sym == "-" else 1.0), True)
                if ei < len(code) - 1:
                    _tone(dot_s, False)
            if ci < len(word) - 1:
                _tone(dot_s * 3.0 * gap_mult, False)
        if wi < len(words) - 1:
            _tone(dot_s * 7.0 * gap_mult, False)

    env = np.concatenate(env_parts) if env_parts else np.zeros(sr // 2, dtype=np.float32)
    t = np.arange(len(env), dtype=np.float64) / float(sr)
    return (env * np.sin(2.0 * np.pi * center_hz * t)).astype(np.float32)


_ITA2_LTRS = {
    "E": 1, "\n": 2, "A": 3, " ": 4, "S": 5, "I": 6, "U": 7, "\r": 8,
    "D": 9, "R": 10, "J": 11, "N": 12, "F": 13, "C": 14, "K": 15, "T": 16,
    "Z": 17, "L": 18, "W": 19, "H": 20, "Y": 21, "P": 22, "Q": 23, "O": 24,
    "B": 25, "G": 26, "M": 28, "X": 29, "V": 30,
}
_ITA2_FIGS = {
    "3": 1, "\n": 2, "-": 3, " ": 4, "8": 6, "7": 7, "\r": 8, "4": 10,
    ",": 12, "!": 13, ":": 14, "(": 15, "5": 16, "+": 17, ")": 18, "2": 19,
    "6": 21, "0": 22, "1": 23, "9": 24, "?": 25, ".": 28, "/": 29, "=": 30,
}


def synth_rtty(text: str, sr: int = 12000, center_hz: float = 1500.0, variant: str = "45.45 baud / 170 Hz") -> np.ndarray:
    v = variant.upper()
    bm = re.search(r"(\d+(?:\.\d+)?)\s*BAUD", v)
    sm = re.search(r"(\d+(?:\.\d+)?)\s*HZ", v)
    baud = float(bm.group(1)) if bm else 45.45
    shift = float(sm.group(1)) if sm else 170.0
    rev = "REV" in v

    mark_hz = center_hz - shift * 0.5 if rev else center_hz + shift * 0.5
    space_hz = center_hz + shift * 0.5 if rev else center_hz - shift * 0.5

    # Build Baudot bit stream with leading mark idle + LTRS shift
    codes = [31, 31]  # LTRS preamble
    figs = False
    for ch in (text.upper() + " "):
        if ch == " ":
            codes.append(4)
            figs = False  # USOS friendly
        elif ch in _ITA2_LTRS:
            if figs:
                codes.append(31)
                figs = False
            codes.append(_ITA2_LTRS[ch])
        elif ch in _ITA2_FIGS:
            if not figs:
                codes.append(27)
                figs = True
            codes.append(_ITA2_FIGS[ch])

    spb = float(sr) / baud
    freq_segs = [np.full(int(round(spb * 8.0)), mark_hz, dtype=np.float64)]
    for code in codes:
        # 1 start bit (space)
        freq_segs.append(np.full(int(round(spb)), space_hz, dtype=np.float64))
        # 5 data bits LSB-first
        for bit_i in range(5):
            b = (code >> bit_i) & 1
            freq_segs.append(np.full(int(round(spb)), mark_hz if b else space_hz, dtype=np.float64))
        # 1.5 stop bits (mark)
        freq_segs.append(np.full(int(round(spb * 1.5)), mark_hz, dtype=np.float64))
    freq_segs.append(np.full(int(round(spb * 6.0)), mark_hz, dtype=np.float64))

    freqs = np.concatenate(freq_segs)
    phase = 2.0 * np.pi * np.cumsum(freqs) / float(sr)
    return np.sin(phase).astype(np.float32)


_VARICODE = {
    " ": "1", "e": "11", "t": "101", "o": "111", "a": "1011", "n": "1101",
    "i": "1111", "r": "10101", "s": "10111", "h": "11011", "d": "11101",
    "l": "11111", "c": "101011", "u": "101101", "m": "101111", "f": "110101",
    "p": "110111", "g": "111011", "w": "111101", "y": "111111", "b": "1010101",
    "v": "1010111", "k": "1011011", "x": "1011101", "j": "1011111", "q": "1101011",
    "z": "1101101",
    "E": "1110111", "T": "1101101", "A": "1111101", "C": "10101101",
    "D": "10101111", "K": "10111111", "L": "11010101", "Q": "11101101",
    "V": "11110111", "0": "10110111", "4": "101110111", "8": "101011011",
    "9": "101101101",
}


def synth_psk(text: str, sr: int = 12000, center_hz: float = 1500.0, variant: str = "BPSK31 (31.25 baud)") -> np.ndarray:
    v = variant.upper()
    if "125" in v:
        baud = 125.0
    elif "63" in v:
        baud = 62.5
    else:
        baud = 31.25
    bits = [0] * 32  # idle preamble (phase reversals)
    for ch in text:
        vc = _VARICODE.get(ch) or _VARICODE.get(ch.lower()) or "1"
        bits.extend(int(c) for c in vc)
        bits.extend([0, 0])
    bits.extend([1] * 16)

    sps = max(8, int(round(sr / baud)))
    # Raised-cosine baseband BPSK shaping
    amps = []
    cur = 1.0
    half_cos = np.cos(np.linspace(0.0, np.pi, sps, dtype=np.float64))
    for b in bits:
        if b == 0:
            amps.append(cur * half_cos)
            cur = -cur
        else:
            amps.append(np.full(sps, cur, dtype=np.float64))
    bb = np.concatenate(amps)
    t = np.arange(len(bb), dtype=np.float64) / float(sr)
    return (bb * np.sin(2.0 * np.pi * center_hz * t)).astype(np.float32)


# ---------------------------------------------------------------------------
# MultiChannelDecoder Runner
# ---------------------------------------------------------------------------

def run_mcd(profile: str, variant: str, wav: np.ndarray, sr: int = SR_DEFAULT, center_hz: float = 1500.0, chunk: int = 2048) -> dict[str, Any]:
    mcd = MultiChannelDecoder(sr=sr)
    mcd.selected_hz = float(center_hz)
    mcd.configure(profile, sr=sr, variant=variant)

    txt_parts: list[str] = []
    pkts: list[dict] = []
    ft_decs: list[dict] = []
    wspr_decs: list[dict] = []
    msk_pings: list[dict] = []
    dv_events: list[dict] = []
    hell_cols = 0
    sstv_lines = 0
    wefax_lines = 0
    vis_mode = None

    t0 = time.perf_counter()
    for i in range(0, len(wav), chunk):
        r = mcd.process(wav[i:i + chunk], multi=False)
        if r.get("selected_text"):
            txt_parts.append(str(r["selected_text"]))
        if r.get("packets"):
            pkts.extend(r["packets"])
        if r.get("ft_decodes"):
            ft_decs.extend(r["ft_decodes"])
        if r.get("wspr_decodes"):
            wspr_decs.extend(r["wspr_decodes"])
        if r.get("msk_pings"):
            msk_pings.extend(r["msk_pings"])
        if r.get("dv_events"):
            dv_events.extend(r["dv_events"])
        if r.get("hell_cols"):
            hell_cols += len(r["hell_cols"])
        if r.get("image_lines"):
            wefax_lines += len(r["image_lines"])
        if r.get("scanline") is not None and r.get("sync"):
            wefax_lines += 1
        if r.get("sstv_lines"):
            sstv_lines += len(r["sstv_lines"])
        if r.get("sstv_mode"):
            vis_mode = r["sstv_mode"]
    elapsed = time.perf_counter() - t0
    audio_s = max(1e-6, len(wav) / float(sr))

    # Also inspect internal SSTVAutoDecoder state if lines weren't bubbled in dict
    if getattr(mcd, "sstv_dec", None) is not None:
        st_mode = getattr(mcd.sstv_dec, "active_mode", None) or getattr(mcd.sstv_dec, "detected_mode", None)
        if st_mode and not vis_mode:
            vis_mode = str(st_mode)
        st_lines = getattr(mcd.sstv_dec, "line_idx", 0) or getattr(mcd.sstv_dec, "lines_decoded", 0)
        sstv_lines = max(sstv_lines, int(st_lines or 0))

    return {
        "family": mcd.family,
        "text": "".join(txt_parts).strip(),
        "packets": pkts,
        "ft_decodes": ft_decs,
        "wspr_decodes": wspr_decs,
        "msk_pings": msk_pings,
        "dv_events": dv_events,
        "hell_cols": hell_cols,
        "sstv_lines": sstv_lines,
        "sstv_mode": vis_mode,
        "wefax_lines": wefax_lines,
        "elapsed_s": elapsed,
        "audio_s": audio_s,
        "rtf": elapsed / audio_s,
        "agc_gain": float(getattr(mcd, "_agc_gain", 1.0)),
    }


# ---------------------------------------------------------------------------
# Per-Family Benchmark Drivers
# ---------------------------------------------------------------------------

@dataclass
class SubmodeResult:
    family: str
    variant: str
    routed_family: str
    routing_ok: bool
    status: str  # PASS | WEAK | FAIL | NO_TX_ENC | EXTERNAL_ONLY | ERROR
    scenarios: dict[str, dict[str, Any]]
    max_rtf: float
    notes: str = ""


_ROUTING_ALIASES: dict[str, set[str]] = {
    "packet":   {"packet", "vhf1200", "hf300", "pkt9600"},
    "ft_group": {"ft_group", "ft8_js8", "ft4_ft2", "js8"},
    "ft8_js8":  {"ft8_js8", "js8"},
    "ft4_ft2":  {"ft4_ft2"},
    "olivia":   {"olivia"},
    "ifk":      {"ifk"},
}


def check_routing(declared_fam: str, variant: str) -> tuple[str, bool]:
    routed = profile_family(variant)
    allowed = _ROUTING_ALIASES.get(declared_fam, {declared_fam})
    return routed, (routed in allowed)


def bench_text_mode(
    fam: str,
    var: str,
    gen_fn: Callable[[float], np.ndarray],
    sr: int,
    rng: np.random.Generator,
    quick: bool,
    case_insensitive: bool = True,
) -> SubmodeResult:
    routed, r_ok = check_routing(fam, var)
    scenarios: dict[str, dict[str, Any]] = {}

    def _eval(name: str, wav: np.ndarray, rx_hz: float = 1500.0):
        out = run_mcd(var if r_ok else fam, var, wav, sr=sr, center_hz=rx_hz)
        sim = levenshtein_sim(MSG_STD, out["text"], case_insensitive=case_insensitive)
        ok = (sim >= 0.85) or ("N0CALL" in out["text"].upper())
        scenarios[name] = {
            "ok": ok,
            "sim": round(sim, 3),
            "rtf": round(out["rtf"], 3),
            "rx": out["text"][:60],
        }

    base = gen_fn(1500.0)
    w_clean = pad_wav(base, sr, lead_s=0.5, trail_s=0.9, scale=0.35)
    _eval("clean", w_clean)

    if not quick:
        _eval("awgn", add_awgn(w_clean, 0.035, rng))
        _eval("low_snr", add_awgn(w_clean, 0.090, rng))
        w_off = pad_wav(gen_fn(1515.0), sr, lead_s=0.5, trail_s=0.9, scale=0.35)
        _eval("offset_+15Hz", w_off, rx_hz=1500.0)
        w_rev = pad_wav(add_reverb(base, sr, delay_ms=15.0, gain=0.35), sr, lead_s=0.5, trail_s=0.9, scale=0.35)
        _eval("reverb_15ms", w_rev)
        w_quiet = pad_wav(base, sr, lead_s=0.5, trail_s=0.9, scale=0.02)
        _eval("agc_quiet", w_quiet)

    max_rtf = max(s["rtf"] for s in scenarios.values())
    clean_ok = scenarios["clean"]["ok"]
    all_ok = all(s["ok"] for s in scenarios.values())
    status = "PASS" if (all_ok and r_ok) else ("WEAK" if clean_ok else "FAIL")
    weak_names = [k for k, v in scenarios.items() if not v["ok"]]
    notes = f"failed: {','.join(weak_names)}" if weak_names else ""
    if not r_ok:
        notes = f"ROUTING({routed}!= {fam}) " + notes
    return SubmodeResult(fam, var, routed, r_ok, status, scenarios, round(max_rtf, 3), notes.strip())


def bench_packet_mode(fam: str, var: str, rng: np.random.Generator, quick: bool) -> SubmodeResult:
    routed, r_ok = check_routing(fam, var)
    v_up = var.upper()
    if "9600" in v_up or fam == "pkt9600":
        eff_fam, sr = "pkt9600", 48000
    elif "300" in v_up or fam == "hf300":
        eff_fam, sr = "hf300", 12000
    else:
        eff_fam, sr = "vhf1200", 12000

    pw = encode_ax25_packet("N0CALL-9", "APRS", "WIDE1-1", ">Benchmark 73 de N0CALL", sr=sr, family=eff_fam, variant=var)
    w_clean = pad_wav(pw, sr, lead_s=0.25, trail_s=0.25, scale=0.40)

    scenarios: dict[str, dict[str, Any]] = {}
    def _eval(name: str, wav: np.ndarray):
        out = run_mcd(var if r_ok else eff_fam, var, wav, sr=sr)
        n = len(out["packets"])
        scenarios[name] = {"ok": n >= 1, "pkts": n, "rtf": round(out["rtf"], 3)}

    _eval("clean", w_clean)
    if not quick:
        _eval("awgn", add_awgn(w_clean, 0.035, rng))
        _eval("low_snr", add_awgn(w_clean, 0.085, rng))
        _eval("agc_quiet", pad_wav(pw, sr, lead_s=0.25, trail_s=0.25, scale=0.02))

    max_rtf = max(s["rtf"] for s in scenarios.values())
    status = "PASS" if (all(s["ok"] for s in scenarios.values()) and r_ok) else ("WEAK" if scenarios["clean"]["ok"] else "FAIL")
    weak_names = [k for k, v in scenarios.items() if not v["ok"]]
    notes = f"failed: {','.join(weak_names)}" if weak_names else ""
    if not r_ok:
        notes = f"ROUTING({routed}!={fam}) " + notes
    return SubmodeResult(fam, var, routed, r_ok, status, scenarios, round(max_rtf, 3), notes.strip())


def bench_hell_mode(fam: str, var: str, rng: np.random.Generator, quick: bool) -> SubmodeResult:
    routed, r_ok = check_routing(fam, var)
    if encode_hell_text is None:
        return SubmodeResult(fam, var, routed, r_ok, "NO_TX_ENC", {}, 0.0, "modes.hell_mode.encode_hell_text missing")
    sig = encode_hell_text("CQ N0CALL", sr=SR_DEFAULT, center_hz=1000.0, variant=var)
    w_clean = pad_wav(sig, SR_DEFAULT, lead_s=0.2, trail_s=0.2, scale=0.40)

    scenarios: dict[str, dict[str, Any]] = {}
    for name, wav in [("clean", w_clean)] + ([] if quick else [("awgn", add_awgn(w_clean, 0.035, rng))]):
        t0 = time.perf_counter()
        dec = HellTapeDecoder(sr=SR_DEFAULT, center_hz=1000.0, variant=var, dual_row=False)
        cols = []
        for i in range(0, len(wav), 1024):
            cols.extend(dec.feed(wav[i:i + 1024]))
        rtf = (time.perf_counter() - t0) / max(1e-6, len(wav) / float(SR_DEFAULT))
        arr = np.asarray(cols, dtype=np.float32) if cols else np.zeros((1, 1), dtype=np.float32)
        contrast = float(np.max(arr) - np.min(arr)) if len(cols) else 0.0
        ok = (len(cols) >= 8) and (contrast > 0.15)
        scenarios[name] = {"ok": ok, "cols": len(cols), "contrast": round(contrast, 3), "rtf": round(rtf, 3)}

    max_rtf = max(s["rtf"] for s in scenarios.values())
    status = "PASS" if (all(s["ok"] for s in scenarios.values()) and r_ok) else ("WEAK" if scenarios["clean"]["ok"] else "FAIL")
    return SubmodeResult(fam, var, routed, r_ok, status, scenarios, round(max_rtf, 3))


def bench_sstv_mode(fam: str, var: str, rng: np.random.Generator, quick: bool) -> SubmodeResult:
    routed, r_ok = check_routing(fam, var)
    tx_var = "Martin M1 (VIS 44)" if "Auto" in var else var
    sig = encode_sstv_test_card(sr=SR_DEFAULT, variant=tx_var)
    w_clean = pad_wav(sig, SR_DEFAULT, lead_s=0.15, trail_s=0.25, scale=0.40)

    scenarios: dict[str, dict[str, Any]] = {}
    for name, wav in [("clean", w_clean)] + ([] if quick else [("awgn", add_awgn(w_clean, 0.025, rng))]):
        out = run_mcd("SSTV", var, wav, sr=SR_DEFAULT)
        ok = (out["sstv_lines"] >= 10) or (out["sstv_mode"] is not None)
        scenarios[name] = {
            "ok": ok,
            "lines": out["sstv_lines"],
            "vis": out["sstv_mode"],
            "rtf": round(out["rtf"], 3),
        }

    max_rtf = max(s["rtf"] for s in scenarios.values())
    status = "PASS" if (all(s["ok"] for s in scenarios.values()) and r_ok) else ("WEAK" if scenarios["clean"]["ok"] else "FAIL")
    notes = "" if status == "PASS" else f"lines={scenarios['clean']['lines']} vis={scenarios['clean']['vis']}"
    return SubmodeResult(fam, var, routed, r_ok, status, scenarios, round(max_rtf, 3), notes)


def bench_wefax_mode(fam: str, var: str, rng: np.random.Generator, quick: bool) -> SubmodeResult:
    routed, r_ok = check_routing(fam, var)
    sig = encode_wefax_signal(sr=SR_DEFAULT, variant=var)
    w_clean = pad_wav(sig, SR_DEFAULT, lead_s=0.15, trail_s=0.25, scale=0.40)

    scenarios: dict[str, dict[str, Any]] = {}
    for name, wav in [("clean", w_clean)] + ([] if quick else [("awgn", add_awgn(w_clean, 0.03, rng))]):
        out = run_mcd("WEFAX", var, wav, sr=SR_DEFAULT)
        ok = out["wefax_lines"] >= 1
        scenarios[name] = {"ok": ok, "lines": out["wefax_lines"], "rtf": round(out["rtf"], 3)}

    max_rtf = max(s["rtf"] for s in scenarios.values())
    status = "PASS" if (all(s["ok"] for s in scenarios.values()) and r_ok) else ("WEAK" if scenarios["clean"]["ok"] else "FAIL")
    return SubmodeResult(fam, var, routed, r_ok, status, scenarios, round(max_rtf, 3))


def bench_freedv_mode(fam: str, var: str, rng: np.random.Generator, quick: bool) -> SubmodeResult:
    routed, r_ok = check_routing(fam, var)
    mode_key = None
    for k in ("1600", "700D", "700E", "700C", "800XA", "2400A", "2400B", "2020B", "2020C", "2020"):
        if k in var:
            mode_key = k
            break
    if not mode_key:
        return SubmodeResult(fam, var, routed, r_ok, "EXTERNAL_ONLY", {}, 0.0, "Requires external RADE/FreeDV GUI")

    try:
        fdv = FreeDVCodec2(mode_key)
    except Exception as e:
        return SubmodeResult(fam, var, routed, r_ok, "EXTERNAL_ONLY", {}, 0.0, str(e))

    if not fdv.available:
        fdv.close()
        return SubmodeResult(fam, var, routed, r_ok, "EXTERNAL_ONLY", {}, 0.0, f"{mode_key} not compiled in local libcodec2")

    t = np.arange(int(SR_DEFAULT * 2.5), dtype=np.float32) / float(SR_DEFAULT)
    speech = (0.35 * np.sin(2 * np.pi * 320 * t) + 0.25 * np.sin(2 * np.pi * 780 * t) + 0.15 * np.sin(2 * np.pi * 1420 * t)).astype(np.float32)
    mod = fdv.encode_speech(speech, sr=SR_DEFAULT)
    w_clean = np.concatenate([mod, np.zeros(4000, dtype=np.float32)]).astype(np.float32)

    scenarios: dict[str, dict[str, Any]] = {}
    for name, wav in [("clean", w_clean)] + ([] if quick else [("awgn", add_awgn(w_clean, 0.025, rng))]):
        f2 = FreeDVCodec2(mode_key)
        t0 = time.perf_counter()
        rx = f2.decode_modem(wav, sr=SR_DEFAULT)
        rtf = (time.perf_counter() - t0) / max(1e-6, len(wav) / float(SR_DEFAULT))
        f2.close()
        pk = float(np.max(np.abs(rx))) if len(rx) else 0.0
        scenarios[name] = {"ok": len(rx) > 0 and pk > 0.05, "rx_len": len(rx), "peak": round(pk, 3), "rtf": round(rtf, 3)}
    fdv.close()

    max_rtf = max(s["rtf"] for s in scenarios.values())
    status = "PASS" if (all(s["ok"] for s in scenarios.values()) and r_ok) else ("WEAK" if scenarios["clean"]["ok"] else "FAIL")
    return SubmodeResult(fam, var, routed, r_ok, status, scenarios, round(max_rtf, 3))


def bench_ssb_voice(fam: str, var: str, rng: np.random.Generator) -> SubmodeResult:
    routed, r_ok = check_routing(fam, var)
    t = np.arange(int(SR_DEFAULT * 2.0), dtype=np.float32) / float(SR_DEFAULT)
    clean_sp = (0.25 * np.sin(2 * np.pi * 450 * t) + 0.20 * np.sin(2 * np.pi * 1100 * t)).astype(np.float32)
    noisy = add_awgn(clean_sp, 0.06, rng)
    scenarios: dict[str, dict[str, Any]] = {}

    if AnalogDSPChain is not None:
        dsp = AnalogDSPChain(sr=SR_DEFAULT)
        t0 = time.perf_counter()
        out_chunks = [dsp.process(noisy[i:i + 1024], sr=SR_DEFAULT, family="ssb_voice") for i in range(0, len(noisy), 1024)]
        rtf = (time.perf_counter() - t0) / 2.0
        y = np.concatenate(out_chunks)
        finite = bool(np.all(np.isfinite(y)))
        pk = float(np.max(np.abs(y))) if len(y) else 0.0
        ok = finite and (0.02 < pk <= 1.05)
        scenarios["dsp_chain"] = {"ok": ok, "peak": round(pk, 3), "finite": finite, "rtf": round(rtf, 3)}
    else:
        out = run_mcd(var, var, noisy, sr=SR_DEFAULT)
        scenarios["mcd_passthrough"] = {"ok": True, "rtf": round(out["rtf"], 3)}

    max_rtf = max(s["rtf"] for s in scenarios.values())
    status = "PASS" if (all(s["ok"] for s in scenarios.values()) and r_ok) else "FAIL"
    return SubmodeResult(fam, var, routed, r_ok, status, scenarios, round(max_rtf, 3))


def bench_weak_or_dv_mode(fam: str, var: str, rng: np.random.Generator) -> SubmodeResult:
    routed, r_ok = check_routing(fam, var)
    v_up = var.upper()

    # Probe repository TX generators dynamically
    tx_wav = None
    if fam == "wspr":
        fn = discover_fn(["modes.wspr_msk_mode", "shack.weak_sig", "shack.decoders"], ["make_wspr_signal", "encode_wspr"])
        if fn:
            try:
                tx_wav = call_compat(fn, call="N0CALL", grid="EL98", power_dbm=37, sr=SR_DEFAULT, center_hz=1500.0)
            except Exception:
                tx_wav = None
    elif fam == "msk144":
        fn = discover_fn(["modes.wspr_msk_mode", "shack.weak_sig", "shack.decoders"], ["make_msk144_signal", "encode_msk144"])
        if fn:
            try:
                tx_wav = call_compat(fn, msg="CQ N0CALL EL98", sr=SR_DEFAULT, center_hz=1500.0)
            except Exception:
                tx_wav = None
    elif fam in ("ft_group", "ft8_js8", "ft4_ft2", "js8"):
        fn = discover_fn(
            ["shack.weak_sig", "shack.decoders", "modes.ft8_mode", "modes.ft4_mode"],
            ["encode_ft8_message", "encode_ft4_message", "encode_js8_message", "make_ft8_signal", "encode_weak_signal"],
        )
        if fn:
            try:
                tx_wav = call_compat(fn, msg="CQ N0CALL EL98", text="CQ N0CALL EL98", sr=SR_DEFAULT, center_hz=1500.0, variant=var)
            except Exception:
                tx_wav = None
    elif fam in ("jt65", "q65"):
        fn = discover_fn(["shack.weak_sig", "shack.decoders"], ["encode_jt65_message", "encode_q65_message", "encode_weak_signal"])
        if fn:
            try:
                tx_wav = call_compat(fn, msg="CQ N0CALL EL98", sr=SR_DEFAULT, center_hz=1500.0, variant=var)
            except Exception:
                tx_wav = None
    elif fam == "winlink":
        # Test Winlink B2F state machine handshake cleanly + MCD config stability
        b2f_ok = False
        if WinlinkB2FSession is not None:
            sent = []
            sess = WinlinkB2FSession(my_call="N0CALL", send_bytes=lambda b: sent.append(b), on_log=lambda m: None, on_state=lambda s: None)
            sess.start(outbox_msgs=[])
            sess.feed(b"[WL2K-5.0-B2FWIHJM$]\r;PQ: 12345678\rCMS >\r")
            b2f_ok = len(sent) > 0
        out = run_mcd("Winlink", var, add_awgn(np.zeros(SR_DEFAULT, np.float32), 0.01, rng), sr=SR_DEFAULT)
        sc = {"b2f_handshake": {"ok": b2f_ok, "rtf": round(out["rtf"], 3)}}
        return SubmodeResult(fam, var, routed, r_ok, "PASS" if (b2f_ok and r_ok) else "WEAK", sc, round(out["rtf"], 3), "TNC external audio")
    elif fam in ("dmr", "p25", "m17"):
        # Synthetic 4-level burst to verify DVBurstDetector triggers without crashing
        t = np.arange(int(SR_DEFAULT * 1.2), dtype=np.float32) / float(SR_DEFAULT)
        burst = np.concatenate([
            np.zeros(int(SR_DEFAULT * 0.3), np.float32),
            (0.4 * np.sin(2 * np.pi * 1200 * t)).astype(np.float32),
            np.zeros(int(SR_DEFAULT * 0.3), np.float32),
        ])
        out = run_mcd(var if r_ok else fam, var, burst, sr=SR_DEFAULT)
        ok = len(out["dv_events"]) >= 1
        sc = {"burst_detect": {"ok": ok, "events": len(out["dv_events"]), "rtf": round(out["rtf"], 3)}}
        return SubmodeResult(fam, var, routed, r_ok, "PASS" if (ok and r_ok) else "WEAK", sc, round(out["rtf"], 3), "DV burst detector only")

    if tx_wav is None:
        # Still verify MultiChannelDecoder configures and runs 1s of noise without crashing
        out = run_mcd(var if r_ok else fam, var, add_awgn(np.zeros(SR_DEFAULT, np.float32), 0.01, rng), sr=SR_DEFAULT)
        sc = {"smoke_rx": {"ok": True, "rtf": round(out["rtf"], 3)}}
        return SubmodeResult(fam, var, routed, r_ok, "NO_TX_ENC", sc, round(out["rtf"], 3), "No synthetic TX helper found; RX smoke OK")

    # Handle tuple returns (wav, ...) from some mode generators
    if isinstance(tx_wav, tuple):
        tx_wav = tx_wav[0]
    w_clean = pad_wav(np.asarray(tx_wav, dtype=np.float32), SR_DEFAULT, lead_s=0.5, trail_s=0.5, scale=0.35)
    mcd = MultiChannelDecoder(sr=SR_DEFAULT)
    mcd.configure(var if r_ok else fam, sr=SR_DEFAULT, variant=var)
    t0 = time.perf_counter()
    if fam in ("ft_group", "ft8_js8", "ft4_ft2", "js8"):
        hits = mcd.ft_dec._decode_cycle(w_clean)
    elif fam in ("jt65", "q65"):
        hits = mcd.jt_q65_dec._decode_cycle(w_clean)
    elif fam == "wspr":
        hits = mcd.wspr_dec._decode_cycle(w_clean) if hasattr(mcd.wspr_dec, "_decode_cycle") else []
    else:
        out = run_mcd(var if r_ok else fam, var, w_clean, sr=SR_DEFAULT)
        hits = out["msk_pings"]
    rtf = (time.perf_counter() - t0) / max(1e-6, len(w_clean) / float(SR_DEFAULT))
    n_hits = len(hits)
    ok = n_hits >= 1
    sc = {"clean": {"ok": ok, "hits": n_hits, "rtf": round(rtf, 3), "sample": str(hits[:1])[:70]}}
    return SubmodeResult(fam, var, routed, r_ok, "PASS" if (ok and r_ok) else "FAIL", sc, round(rtf, 3))


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Benchmark every submode of every mode in ml-radio-shack.")
    ap.add_argument("--families", type=str, default="", help="Comma-separated family filter (e.g. cw,rtty,mt63)")
    ap.add_argument("--quick", action="store_true", help="Run clean-only pass (faster)")
    ap.add_argument("--json", type=str, default="benchmark_report.json", help="Output JSON report path")
    args = ap.parse_args()

    fam_filter = {x.strip().lower() for x in args.families.split(",") if x.strip()}
    rng = np.random.default_rng(2026)

    # Probe repo TX encoders for CW/RTTY/PSK before falling back to built-ins
    repo_cw = discover_fn(["shack.decoders", "modes.cw_mode"], ["encode_cw_text", "make_cw_signal"])
    repo_rtty = discover_fn(["shack.decoders", "modes.rtty_mode"], ["encode_rtty_text", "make_rtty_signal"])
    repo_psk = discover_fn(["shack.decoders", "modes.psk_mode"], ["encode_psk_text", "encode_psk31_text", "make_psk31_signal"])

    results: list[SubmodeResult] = []
    t_start = time.perf_counter()

    print(f"{'STATUS':<13} | {'FAMILY':<10} | {'VARIANT':<38} | {'RTF':>5} | DETAILS")
    print("-" * 108)

    for fam, variants in MODE_VARIANTS.items():
        if fam_filter and fam.lower() not in fam_filter:
            continue
        for var in variants:
            if var == "Auto":
                continue
            try:
                if fam == "cw":
                    def _cw_gen(f, _v=var):
                        if repo_cw:
                            try:
                                r = call_compat(repo_cw, text=MSG_STD, sr=SR_DEFAULT, freq_hz=f, tone_hz=f, center_hz=f, variant=_v)
                                return r[0] if isinstance(r, tuple) else r
                            except Exception:
                                pass
                        return synth_cw(MSG_STD, sr=SR_DEFAULT, center_hz=f, variant=_v)
                    res = bench_text_mode(fam, var, _cw_gen, SR_DEFAULT, rng, args.quick)
                elif fam == "rtty":
                    def _rtty_gen(f, _v=var):
                        if repo_rtty:
                            try:
                                r = call_compat(repo_rtty, text=MSG_STD, sr=SR_DEFAULT, center_hz=f, variant=_v)
                                return r[0] if isinstance(r, tuple) else r
                            except Exception:
                                pass
                        return synth_rtty(MSG_STD, sr=SR_DEFAULT, center_hz=f, variant=_v)
                    res = bench_text_mode(fam, var, _rtty_gen, SR_DEFAULT, rng, args.quick)
                elif fam == "psk31":
                    def _psk_gen(f, _v=var):
                        if repo_psk:
                            try:
                                r = call_compat(repo_psk, text=MSG_STD, sr=SR_DEFAULT, center_hz=f, variant=_v)
                                return r[0] if isinstance(r, tuple) else r
                            except Exception:
                                pass
                        return synth_psk(MSG_STD, sr=SR_DEFAULT, center_hz=f, variant=_v)
                    res = bench_text_mode(fam, var, _psk_gen, SR_DEFAULT, rng, args.quick)
                elif fam == "ifk":
                    res = bench_text_mode(fam, var, lambda f, _v=var: encode_ifk_text(MSG_STD, sr=SR_DEFAULT, center_hz=f, variant=_v), SR_DEFAULT, rng, args.quick)
                elif fam == "mfsk16":
                    res = bench_text_mode(fam, var, lambda f, _v=var: encode_mfsk_text(MSG_STD, sr=SR_DEFAULT, center_hz=f, variant=_v), SR_DEFAULT, rng, args.quick)
                elif fam == "olivia":
                    res = bench_text_mode(fam, var, lambda f, _v=var: encode_olivia_text(MSG_STD, sr=SR_DEFAULT, center_hz=f, variant=_v), SR_DEFAULT, rng, args.quick)
                elif fam == "mt63":
                    res = bench_text_mode(fam, var, lambda f, _v=var: encode_mt63_text(MSG_STD, sr=SR_DEFAULT, center_hz=f, variant=_v), SR_DEFAULT, rng, args.quick)
                elif fam == "jtty":
                    res = bench_text_mode(fam, var, lambda f, _v=var: encode_jtty_text(MSG_STD, sr=SR_DEFAULT, center_hz=f, variant=_v), SR_DEFAULT, rng, args.quick)
                elif fam in ("vhf1200", "hf300", "pkt9600", "packet"):
                    res = bench_packet_mode(fam, var, rng, args.quick)
                elif fam == "hell":
                    res = bench_hell_mode(fam, var, rng, args.quick)
                elif fam == "sstv":
                    res = bench_sstv_mode(fam, var, rng, args.quick)
                elif fam == "wefax":
                    res = bench_wefax_mode(fam, var, rng, args.quick)
                elif fam == "freedv":
                    res = bench_freedv_mode(fam, var, rng, args.quick)
                elif fam == "ssb_voice":
                    res = bench_ssb_voice(fam, var, rng)
                else:
                    res = bench_weak_or_dv_mode(fam, var, rng)
            except Exception as exc:
                routed, r_ok = check_routing(fam, var)
                res = SubmodeResult(fam, var, routed, r_ok, "ERROR", {}, 0.0, f"{type(exc).__name__}: {exc}")

            results.append(res)
            rtf_flag = " [SLOW!]" if res.max_rtf > 0.50 else ""
            detail = res.notes or ("all stress checks green" if res.status == "PASS" else "")
            print(f"{res.status:<13} | {res.family:<10} | {res.variant[:38]:<38} | {res.max_rtf:4.2f}x | {detail}{rtf_flag}")

    total_s = time.perf_counter() - t_start

    # Summarize counts
    counts: dict[str, int] = {}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1

    print("\n" + "=" * 108)
    print(f"BENCHMARK COMPLETE in {total_s:.1f}s  |  Total submodes: {len(results)}")
    print("  " + "  |  ".join(f"{k}: {v}" for k, v in sorted(counts.items())))

    # Prioritized Weakness Report
    failures = [r for r in results if r.status in ("FAIL", "ERROR")]
    weaks = [r for r in results if r.status == "WEAK"]
    slows = [r for r in results if r.max_rtf > 0.50]
    routing_errs = [r for r in results if not r.routing_ok]

    if routing_errs:
        print(f"\n[!] ROUTING MISMATCHES ({len(routing_errs)}):")
        for r in routing_errs:
            print(f"    - {r.family} / {r.variant} -> routed to '{r.routed_family}'")

    if failures:
        print(f"\n[!] HARD FAILURES / ERRORS ({len(failures)}):")
        for r in failures:
            c = r.scenarios.get("clean", {})
            print(f"    - {r.family:<10} | {r.variant:<34} | {r.notes} | clean={c}")

    if weaks:
        print(f"\n[!] STRESS WEAKNESSES ({len(weaks)} — clean passes, impaired fails):")
        for r in weaks:
            bad = {k: v for k, v in r.scenarios.items() if not v.get("ok")}
            print(f"    - {r.family:<10} | {r.variant:<34} | {list(bad.keys())}")

    if slows:
        print(f"\n[!] REAL-TIME CPU BOTTLENECKS (RTF > 0.50x) ({len(slows)}):")
        for r in slows:
            print(f"    - {r.family:<10} | {r.variant:<34} | max_rtf={r.max_rtf:.2f}x")

    with open(args.json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "elapsed_s": round(total_s, 2),
                "counts": counts,
                "results": [asdict(r) for r in results],
            },
            f,
            indent=2,
        )
    print(f"\nSaved full JSON report -> {args.json}")


if __name__ == "__main__":
    main()
