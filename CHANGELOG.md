# Changelog

## v1.1.0 — 2026-12-29
### Added
- **Expanded Mode & Submode Suite (27 Profiles / 166 Variants):**
  - **JTTY (`shack/jtty.py`):** Full 31.25 baud 4-GFSK encoder/decoder, Light & Heavy ONNX prefilter support, and class #24 in `AutoModeDetector`.
  - **JT65 (A/B/C) & Q65 (`15A`–`300E`):** Dedicated cycle collectors, parallel background `jt9` decoding (`shack/parallel_weak_sig.py`), and QSO auto-sequencer (`shack/jt_autoseq.py`).
  - **Native FreeDV (`shack/freedv_codec2.py`):** Direct `ctypes` bridge to user-installed `libcodec2` supporting `1600`, `700D`, `700E`, `700C`, `800XA`, `2020/B/C`, and `2400A/B`, plus external RADE V1/V2 workflow support.
  - **Digital Voice (`modes/dv_digital_mode.py`):** Clean-room 48 kHz 4-FSK/C4FM synthesis and Nyquist-safe burst/activity detection for DMR Tier I/II, P25 Phase 1, and M17.
  - **Winlink B2F & External TNC Suite (`shack/winlink_b2f.py`, `shack/winlink_nodes.py`, `shack/xara_vara_client.py`):** Native B2F session protocol, RMS node directory, and VARA/ARDOP socket client.
  - **Packet 9600 G3RUH/IL2P:** Native baseband scrambled-NRZ descrambler in `PacketAFSKDecoder`.
- **Station, DSP & Cross-Platform Upgrades:**
  - **Zero-ML Analog DSP Tier (`shack/analog_dsp.py`)** and unified GPU/CPU hardware acceleration manager (`shack/hw_accel.py`) for PyTorch & ONNX Runtime.
  - **Station Utilities:** FCC band-privilege validator (`shack/band_rules.py`), contest logging & Cabrillo export (`shack/contest_ops.py`), live `gpsd` grid/QTH sync (`shack/gpsd_client.py`), offline SSB Voice STT transcript logger (`shack/stt_logger.py`), unified Settings dialog (`shack/settings_dialog.py`), and Windows standalone packager (`build_app.bat` + `shack/platform_utils.py`).
- **Exhaustive QA Benchmark (`benchmark_all_modes.py`):** Sweeps all 166 submodes across routing integrity, `clean`, `awgn`, `low_snr`, `offset_+15Hz`, `reverb_15ms`, `agc_quiet` (`-34 dB`), and real-time CPU factor (`RTF`).

### Improved
- **Decoder Robustness Across All Families:**
  - Fixed `profile_family()` routing for all 166 submode variant labels (FSQ, SSTV, WEFAX, RTTY, FreeDV, Winlink, SSB/FM/AM Voice, Packet).
  - Upgraded `_apply_soft_agc()` to click-free per-sample gain ramping with fast `-34 dB` quiet-signal recovery.
  - Hardened `CWDecoder` (variant WPM seeding, 4 ms step, echo-resistant envelope threshold) and `PSK31Decoder` (suppressed-carrier squared-baseband ±40 Hz AFC + native QPSK31/63 demodulation).
  - Hardened `IFKDecoder` (4-tier baud-adaptive windows for FSQ-2/3/4.5/6, DominoEX 8–22, THOR 11–22), `MFSKDecoder` (6-tone AFC median + boundary alignment for MFSK8–64), `OliviaDecoder` (peak-masked narrowband noise floor for Contestia 4/250), and `MT63Decoder` (cached DFT basis cutting CPU RTF from `0.51x` to `0.07–0.13x` + ±35 Hz STX-verified AFC).
  - Fixed `DVBurstDetector` Nyquist `NaN` guard at `12 kHz` sample rates and `ImageLineDecoder` WEFAX `1500–2300 Hz` FM carrier sync.
- **ML Training Pipeline (Round 14):**
  - Expanded Light and Heavy training generators to full submode parity (FSQ, Contestia, MFSK8/32/64, BPSK63/125, QPSK31/63, MT63-500/1000/2000, JTTY, dual-pair HF300 `1600/1800` & `2110/2310 Hz`, DMR/P25/M17).
  - Added `-8..+14 dB` SNR range, `5–20 ms` multipath dereverb training, partial-head checkpoint transfer (`23 -> 24` classifier classes), per-round cosine LR refresh, and 4 GB VRAM-safe Heavy batch sizing.

## v1.0.0 — 2026-12-26
### Added
- **Unified Shack Console (`shack_console_gui.py`):** Direct USB soundcard RX/TX, dark graphite/amber/sage UI theme, resizable binary-PPM waterfall with `500–3000 Hz` ruler, dual-trace oscilloscope, thread-safe in-stream TX playback, and persistent `shack_config.json`.
- **Headless CLI (`cli_prefilter.py`):** Zero-GUI prefilter with `--tier`, `--wet`, `--bypass`, `--auto`, `--lock-auto`, and `--decode --multi`.
- **20+ Modes & Variant Selectors:** CW, RTTY, BPSK/QPSK, Olivia/Contestia, MT63, DominoEX/THOR/FSQ, MFSK8/16/32/64, Hellschreiber (scrolling paper tape), Winlink ARQ session/Outbox console, Unified Packet/APRS (`300`/`1200`/`9600` with Auto-Submode & Live OSM APRS Map), 22-Mode Auto-VIS SSTV + QSSTV Image/Template Studio, WEFAX, FT8/JS8, FT4/FT2, WSPR, MSK144, and SSB/FM/AM Voice (squelch, RX WAV recorder, 3-slot DVK).
- **Station & Propagation Tools:** Direct Hamlib radio configuration, `rigctld` & `flrig` CAT, `rotctld` great-circle rotor steering, 13-band Auto-QSY calling directory, visual Band Plan / Band Map, Telnet DX Cluster spotter, stateful Passband/Notch QRM filter, ADIF 3.1.4 logging with POTA/SOTA `SIG`/`SIG_INFO`, and NIST WWV/WWVH/CHU radio clock sync.
- **ML Pipeline & In-App ML Studio (`Ctrl+U`):** Light (`train_light_all.py`) and Heavy (`train_heavy_all.py`) training across all 20 models, Dynamic INT8 quantization, custom ONNX overrides, background Auto-Rec OTA dataset capture, and interruptible/resumable `./train_all` with atomic ONNX rollback.
- **Standalone Packaging (`./build_app.sh`):** Builds unified single-file executable `dist/ml-radio-shack` with external updatable `exports/` and `sstv_images/` directories.
