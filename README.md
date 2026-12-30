# ML Radio Shack Console & Neural Audio Prefilter

An all-in-one amateur radio digital shack console and neural RF audio pre-filter combining **Analog DSP**, **Light (CPU)**, and **Heavy (Complex STFT / Dilated TCN+BiGRU)** ONNX denoising models across **27 mode profiles and 166 submode variants**—with direct soundcard RX/TX, CAT/Rotor control, multi-stream decoding, QSSTV-style SSTV imaging, native FreeDV (Codec 2), Winlink B2F, live APRS mapping, WWV clock sync, offline voice transcription, an in-app ML Studio, and cross-platform standalone packaging.

---

## Highlights
- **3 Interfaces + Cross-Platform Standalone Packaging (`./build_app.sh` & `build_app.bat`):**
  - `shack_console_gui.py` — Full integrated dark-mode shack console (no external virtual audio cables required).
  - `live_prefilter_gui.py` — Compact PipeWire/PulseAudio/WASAPI bridge for external apps (QSSTV, DireWolf, Fldigi, WSJT-X).
  - `cli_prefilter.py` — Headless CLI runner for SSH, Raspberry Pi, or systemd services (`--decode --multi`).
  - `dist/ml-radio-shack` — Single PyInstaller executable with external writable `exports/` and `sstv_images/` folders so models and images stay updatable without rebuilding.
- **27 Mode Profiles & 166 Submode Variants:**
  - **Weak-Signal & Synchronous:** FT8, JS8Call (Normal/Fast/Turbo/Slow/Ultra), FT4, FT2, WSPR, MSK144, JT65 (A/B/C), and Q65 (`15A`–`300E`) with parallel background `jt9` decoding and QSO auto-sequencing.
  - **Keyboard & Multi-Stream Digital:** CW (Standard/QRQ/QRS/Farnsworth with adaptive WPM), RTTY (`45.45`/`50`/`75` baud, `170`/`850 Hz`, USOS/REV), BPSK31/63/125 & QPSK31/63 (squared-baseband ±40 Hz AFC), Olivia & Contestia (`4/250`–`32/1000`), MT63 (`500L`/`1000`/`2000` with ±35 Hz STX-verified AFC), DominoEX (`8`/`11`/`16`/`22`), THOR (`11`/`16`/`22`), FSQ (`2`/`3`/`4.5`/`6` baud), MFSK (`8`/`16`/`32`/`64`), **JTTY** (`31.25` baud 4-GFSK), and Hellschreiber (Feld/Slow/FSK-Hell).
  - **Image & Fax:** 22-Mode Auto-VIS SSTV (Martin, Scottie, Robot, PD, Wraase, Pasokon) with custom image folder & QSO template studio; HF WEFAX (`IOC576`/`IOC288`, `60`/`120` LPM).
  - **Packet, APRS & Winlink:** Unified Packet/APRS (`300` baud HF `1600/1800` & `2110/2310 Hz`, `1200` baud Bell-202, `9600` baud G3RUH/IL2P baseband descrambler) with spectral Auto-Submode switching and live interactive APRS Map; Winlink B2F protocol engine, RMS node directory, and VARA/ARDOP external TNC client.
  - **Analog & Digital Voice:** SSB / FM / AM voice denoiser with squelch, RX WAV recorder, 3-slot Digital Voice Keyer (DVK), and optional offline Speech-to-Text QSO logger (`faster-whisper` / `Vosk`); native **FreeDV** (`1600`, `700D`, `700E`, `700C`, `800XA`, `2020`, `2400A/B` via optional `libcodec2`) + external RADE V1/V2; **DMR**, **P25 Phase 1**, and **M17** 4-FSK/C4FM burst & activity detectors.
- **RF & Station Integration:**
  - Direct Hamlib radio configuration (`rigctld -l`), external `rigctld`, `flrig` XML-RPC, and `rotctld` great-circle Short/Long-Path rotor steering.
  - 13-band (`160m`–`.70m`) mode-aware Auto-QSY calling directory, FCC license-class privilege & sub-band checks (`band_rules.py`), visual Band Plan / Band Map, and live Telnet DX Cluster spotting.
  - Live `gpsd` Maidenhead grid/QTH synchronization for portable/POTA operations and real-time NIST **WWV / WWVH / CHU** time-signal decoding for off-grid clock sync.
  - Zero-ML `analog` DSP fallback (`AnalogDSPChain`), click-free sample-ramped soft AGC, `300–2800 Hz` passband filter, and right-click waterfall manual QRM notch slicer.
  - **ADIF 3.1.4** logbook with dupe detection, POTA/SOTA `SIG`/`SIG_INFO`, contest logging/Cabrillo helpers, and CSV export.
- **ML Pipeline & In-App ML Studio (`Ctrl+U`):**
  - 24-class `AutoModeDetector` (`noise` + 23 modes including `jtty`) with 3-hit hysteresis and automatic hardware acceleration (`CUDA`, `ROCm`, `DirectML`, `CoreML`, or multi-threaded CPU).
  - Inspect, verify, **Import `.onnx`**, Dynamic INT8 quantize, benchmark, and hot-swap models live.
  - Background **Auto-Rec** OTA dataset capture (`training_captures/`).
  - Interruptible & resumable **`./train_all`** orchestrator with `Ctrl+C` checkpointing, submode-parity dereverb/low-SNR training (`-8..+14 dB`), partial-head checkpoint transfer, and atomic ONNX rollback.

---

## Quickstart (From Source)
~~~bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Launch the full Shack Console (press F12 inside for the complete Operator Manual)
PYTHONPATH=. python3 shack_console_gui.py
~~~

## Training Models (`./train_all`)
Requires PyTorch (`pip install torch`). The orchestrator selects available GPU/CPU acceleration (`--device`, `--amp`, `--threads`), orders jobs fastest-first with 4 GB VRAM-safe batch sizes, supports graceful `Ctrl+C` pause/resume, protects existing ONNX files via backup/rollback, and runs `verify_onnx.py` + `benchmark_heavy.py` automatically on completion:

~~~bash
./train_all --dry-run            # Preview ordered schedule and estimated times
./train_all                      # Run Light & Heavy training queue + verification + benchmark
./train_all --light-only         # Train Light CPU models only
./train_all --heavy-only         # Train Heavy V3 STFT/TCN+BiGRU models only
~~~

## Building the Standalone Executable (`./build_app.sh` / `build_app.bat`)
Bundles all Python code and ONNX Runtime into `dist/ml-radio-shack` (or `dist\ml-radio-shack.exe` on Windows) while keeping `dist/exports/` and `dist/sstv_images/` external and writable:

~~~bash
./build_app.sh                   # Build dist/ml-radio-shack and sync current ONNX models
./build_app.sh --no-copy-models  # Fast code-only rebuild keeping existing dist/exports/
./build_app.sh --install-desktop # Also add a Linux desktop application menu entry

./dist/ml-radio-shack            # Full Shack Console
./dist/ml-radio-shack --compact  # Compact PipeWire/Audio Bridge GUI
./dist/ml-radio-shack --cli --tier heavy --auto --decode --multi
./dist/ml-radio-shack --data-dir "$PWD"  # Share live repo exports/ & sstv_images/ directly
~~~

## Verification, Benchmarking & Compliance Checks
~~~bash
PYTHONPATH=. python3 benchmark_all_modes.py  # Exhaustive 166-submode stress suite (clean/AWGN/low-SNR/+15Hz/reverb/quiet-AGC/RTF)
PYTHONPATH=. python3 verify_all_modes.py     # End-to-end TX->RX loopbacks, SSTV VIS, MSK144, Band Plan & ADIF
python3 verify_onnx.py                       # Verify all exported light & heavy ONNX graphs
python3 benchmark_heavy.py                   # Light vs. Heavy SNR/SI-SDR/accuracy benchmarks
python3 license_audit.py                     # Clean-room license, attribution & GitHub hygiene check
~~~

## Repository Layout
~~~text
├── shack_console_gui.py   # Full integrated Shack Console GUI
├── live_prefilter_gui.py  # Compact PipeWire/PulseAudio/WASAPI prefilter GUI
├── cli_prefilter.py       # Headless CLI prefilter & live terminal decoder
├── app_launcher.py        # Unified entry point for standalone builds
├── auto_mode_detector.py  # 24-class spectrogram CNN & 48 kHz packet detector
├── build_app.sh           # Linux PyInstaller standalone builder
├── build_app.bat          # Windows PyInstaller standalone builder
├── train_all              # Resumable, Ctrl+C-safe training & benchmark executable
├── train_pipeline.py      # Orchestrator with atomic state & ONNX rollback
├── train_heavy_all.py     # Heavy V3 STFT/TCN+BiGRU trainer
├── train_light_all.py     # Compact single-file Light trainer
├── benchmark_all_modes.py # 166-submode encoder/decoder robustness & RTF benchmark
├── benchmark_heavy.py     # Light vs. Heavy SNR/SI-SDR/latency benchmarks
├── shack/                 # Decoders, chat modems, JTTY, FreeDV, Winlink B2F, SSTV, APRS map,
│                          # WWV, analog DSP, hw_accel, CAT/rotor, GPSD, band rules, ADIF, STT, ML Studio
├── modes/                 # Clean-room mode waveform & training generators
├── common/                # 27-profile registry & tier resolution
├── USER_MANUAL.md         # Full in-app Operator Manual (F12)
└── THIRD_PARTY_NOTICES.md # Licenses, attribution & clean-room disclaimers
~~~

## Distributing Pre-Trained Weights
Large `.onnx`, `.onnx.data`, and `.pt` checkpoint files are excluded via `.gitignore` to keep the repository lightweight. Publish trained `exports/` archives via **GitHub Releases** (or track selectively with Git LFS) and drop them into `exports/light/` or `exports/heavy/`.

## License
GNU General Public License v3.0 or later (GPL-3.0-or-later) — see [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
