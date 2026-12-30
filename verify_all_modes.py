# Copyright (C) 2026 Travis Rodriguez
# SPDX-License-Identifier: GPL-3.0-or-later
import os
import sys
import numpy as np

from common.profiles import PROFILES, resolve_model_path
from auto_mode_detector import AutoModeDetector, MODE_TO_PROFILE_KEY
from shack.adif_log import map_adif_mode
from shack.band_map import CALLING_FREQS, get_calling_freq, recommended_rig_mode, get_band_calling_directory
from shack.aprs_map import parse_aprs_position
from shack.sstv_engine import SSTV_MODES, SSTVAutoDecoder, encode_sstv_mode_test_card, render_sstv_composite, encode_sstv_rgb_image
from shack.decoders import (
    MODE_VARIANTS,
    profile_family,
    MultiChannelDecoder,
    encode_cw_text,
    encode_rtty_text,
    encode_psk_text,
    encode_ax25_packet,
    encode_wefax_signal,
    encode_winlink_burst,
)
from modes.ft_js8_mode import make_ft8_js8_signal, make_ft4_ft2_signal
from modes.hell_mode import encode_hell_text, make_hell_segment
from modes.wspr_msk_mode import make_wspr_signal, make_msk144_signal
import train_heavy_all
import benchmark_heavy

failures = []


def check(cond: bool, msg: str):
    if cond:
        print(f"  [PASS] {msg}")
    else:
        print(f"  [FAIL] {msg}")
        failures.append(msg)


print("\n=== 1. Profile, Variant, ADIF & Calling Frequency Audit ===")
print(f"Total registered profiles: {len(PROFILES)}")
for pname, prof in PROFILES.items():
    fam = profile_family(pname)
    variants = MODE_VARIANTS.get(fam, [])
    check(len(variants) > 0, f"Profile '{pname}' -> family '{fam}' has {len(variants)} variant(s)")
    adif_m, adif_s = map_adif_mode(pname, variants[0] if variants else "")
    check(bool(adif_m), f"ADIF 3.1.4 '{pname}' -> ({adif_m}, {adif_s})")
    cf = get_calling_freq("20m", fam, variants[0] if variants else "", fallback_any_band=True)
    check(cf is not None and cf > 1_000_000, f"Calling freq '{pname}' -> {cf/1e6:.4f} MHz ({recommended_rig_mode(cf or 14e6, fam, variants[0] if variants else '')})")

print("\n=== 2. Real TX -> RX Loopback Verification ===")
# CW loopback
cw_wav = encode_cw_text("CQ DE N0CALL", sr=12000, freq_hz=700.0, wpm=20.0)
dec = MultiChannelDecoder(sr=12000)
dec.selected_hz = 700.0
dec.configure("CW", sr=12000, variant=MODE_VARIANTS["cw"][0])
cw_txt = ""
for i in range(0, len(cw_wav), 2048):
    cw_txt += dec.process(cw_wav[i:i + 2048], multi=False)["selected_text"]
cw_txt += dec.process(np.zeros(4096, dtype=np.float32), multi=False)["selected_text"]
check("N0CALL" in cw_txt or "CQ" in cw_txt, f"CW TX->RX loopback decoded: {cw_txt.strip()!r}")

# RTTY loopback
rtty_wav = encode_rtty_text("CQ DE N0CALL K", sr=12000, center_hz=2210.0, variant=MODE_VARIANTS["rtty"][0])
dec.selected_hz = 2210.0
dec.configure("RTTY", sr=12000, variant=MODE_VARIANTS["rtty"][0])
rtty_txt = ""
for i in range(0, len(rtty_wav), 2048):
    rtty_txt += dec.process(rtty_wav[i:i + 2048], multi=False)["selected_text"]
check("N0CALL" in rtty_txt or "CQ" in rtty_txt, f"RTTY TX->RX loopback decoded: {rtty_txt.strip()!r}")

# PSK31 loopback
psk_wav = encode_psk_text("CQ DE N0CALL", sr=12000, center_hz=1500.0, variant=MODE_VARIANTS["psk31"][0])
dec.selected_hz = 1500.0
dec.configure("PSK31", sr=12000, variant=MODE_VARIANTS["psk31"][0])
psk_txt = ""
for i in range(0, len(psk_wav), 2048):
    psk_txt += dec.process(psk_wav[i:i + 2048], multi=False)["selected_text"]
check(len(psk_txt.strip()) >= 4, f"PSK31 TX->RX loopback decoded: {psk_txt.strip()!r}")

# AX.25 1200 + APRS Position Map Parser loopback
aprs_payload = "!2604.00N/08014.00W-Shack Console Loopback"
pkt_wav = encode_ax25_packet("N0CALL-7", "APRS", "WIDE1-1", aprs_payload, sr=12000, family="vhf1200")
dec.configure("vhf1200", sr=12000)
pkts = []
for i in range(0, len(pkt_wav), 2048):
    pkts.extend(dec.process(pkt_wav[i:i + 2048], multi=False)["packets"])
check(len(pkts) >= 1 and pkts[0]["from"] == "N0CALL-7", f"AX.25 1200 TX->RX loopback decoded {len(pkts)} frame(s)")
pos = parse_aprs_position("APRS", aprs_payload)
check(pos is not None and abs(pos["lat"] - 26.0667) < 0.05, f"APRS uncompressed position parsed: {pos}")

# SSTV Auto-VIS detection across 4 major modes + Custom Template Image TX
for sstv_lbl in ("Martin M1 (VIS 44)", "Robot 36 (VIS 8)", "PD 120 (VIS 95)", "Scottie S1 (VIS 60)"):
    swav = encode_sstv_mode_test_card(sr=12000, variant_label=sstv_lbl, n_lines=6)
    sdec = SSTVAutoDecoder(sr=12000)
    sdec.configure(12000, "Auto (VIS Detect)")
    det_mode = None
    for i in range(0, len(swav), 2048):
        r = sdec.feed(swav[i:i + 2048])
        if r["vis_mode"]:
            det_mode = r["vis_mode"]
    expected_name = sstv_lbl.split(" (VIS")[0]
    check(det_mode == expected_name, f"SSTV Auto-VIS '{sstv_lbl}' -> detected {det_mode!r}")

comp = render_sstv_composite(None, "CQ SSTV DE <MYCALL>", "<GRID> <UTC>Z", {"MYCALL": "N0CALL", "GRID": "EL96", "UTC": "12:00"})
full_sstv = encode_sstv_rgb_image(comp, sr=12000, variant_label="Robot 36 (VIS 8)")
check(len(full_sstv) > 120000 and np.isfinite(full_sstv).all(), f"QSSTV Template Composite -> Robot 36 audio ({len(full_sstv)/12000:.1f}s)")

# Hellschreiber loopback
hell_wav = encode_hell_text("N0CALL", sr=12000, center_hz=1000.0)
dec.selected_hz = 1000.0
dec.configure("Hellschreiber", sr=12000, variant=MODE_VARIANTS["hell"][0])
hcols = []
for i in range(0, len(hell_wav), 2048):
    hcols.extend(dec.process(hell_wav[i:i + 2048], multi=False).get("hell_cols", []))
check(len(hcols) >= 20, f"Hellschreiber TX->RX tape produced {len(hcols)} pixel columns")

# New Weak-Signal Modes (FT8, JS8, FT4, FT2, WSPR, MSK144, Winlink, WEFAX)
for name, wav in [
    ("FT8", make_ft8_js8_signal(16384, 12000, "FT8")),
    ("JS8 Turbo", make_ft8_js8_signal(16384, 12000, "JS8 Turbo")),
    ("FT4", make_ft4_ft2_signal(12288, 12000, "FT4")),
    ("FT2", make_ft4_ft2_signal(12288, 12000, "FT2")),
    ("WSPR", make_wspr_signal(16384, 12000)),
    ("MSK144", make_msk144_signal(8192, 12000)),
    ("Winlink VARA HF", encode_winlink_burst(12000, "VARA HF 2300 Hz (Standard)")),
    ("WEFAX IOC576", encode_wefax_signal(12000, "IOC576 / 120 LPM (Standard)")),
]:
    check(len(wav) > 0 and np.isfinite(wav).all() and float(np.max(np.abs(wav))) > 0.05, f"TX/Synth '{name}' valid waveform (peak={np.max(np.abs(wav)):.2f})")

# MSK144 ping detector test
dec.configure("MSK144", sr=12000)
msk_wav = np.concatenate([np.zeros(4096, dtype=np.float32), make_msk144_signal(4096, 12000, base_hz=1500.0), np.zeros(4096, dtype=np.float32)])
pings = []
for i in range(0, len(msk_wav), 1024):
    pings.extend(dec.process(msk_wav[i:i + 1024], multi=False).get("msk_pings", []))
check(len(pings) >= 1, f"MSK144 meteor-scatter ping detector triggered ({len(pings)} ping)")

print("\n=== 3. Training Pipeline, Benchmark & AutoModeDetector Audit ===")
required_ml = ("ft8_js8", "ft4_ft2", "hell", "wspr", "msk144")
for k in required_ml:
    check(k in train_heavy_all.MODE_SPECS, f"train_heavy_all.MODE_SPECS contains '{k}'")
    check(k in MODE_TO_PROFILE_KEY and MODE_TO_PROFILE_KEY[k] in PROFILES, f"MODE_TO_PROFILE_KEY['{k}'] -> {MODE_TO_PROFILE_KEY.get(k)!r}")

amd = AutoModeDetector("mode_classifier_v1.onnx")
check(amd.available(), f"AutoModeDetector loaded cleanly ({amd.onnx_path})")

print("\n=== 4. 13-Band Plan Calling Directory Audit ===")
for b in ("160m", "80m", "60m", "40m", "30m", "20m", "17m", "15m", "12m", "10m", "6m", "2m", "70cm"):
    entries = get_band_calling_directory(b)
    check(len(entries) >= 3, f"Band {b:4s} directory has {len(entries):2d} standard calling frequencies")

print("\n=========================================")
if failures:
    print(f"FAILED: {len(failures)} check(s) failed:")
    for f_msg in failures:
        print("  -", f_msg)
    sys.exit(1)
print("ALL CHECKS PASSED WITH ZERO ERRORS!")
