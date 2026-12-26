# ML Radio Shack Console & Neural Audio Prefilter

An all-in-one amateur radio digital shack console and neural RF audio pre-filter combining **Light (CPU)** and **Heavy (Complex STFT / Dilated TCN+BiGRU)** ONNX denoising models across **20+ amateur radio modes**—with direct soundcard RX/TX, CAT/Rotor control, multi-stream decoding, QSSTV-style SSTV imaging, live APRS mapping, WWV clock sync, an in-app ML Studio, and single-command standalone packaging.

---

## Highlights
- **3 Interfaces + Standalone Binary (`./build_app.sh`):**
  - `shack_console_gui.py` — Full integrated dark-mode shack console (no external virtual audio cables required).
  - `live_prefilter_gui.py` — Compact PipeWire/PulseAudio bridge for external apps (QSSTV, DireWolf, Fldigi, WSJT-X).
  - `cli_prefilter.py` — Headless CLI runner for SSH, Raspberry Pi, or systemd services (`--decode --multi`).
  - `dist/ml-radio-shack` — Single PyInstaller executable with external writable `exports/` and `sstv_images/` folders so models and images stay updatable without rebuilding.
- **20+ Amateur Radio Modes & Variants:**
  - **Weak-Signal & Synchronous:** FT8, JS8Call (Normal/Fast/Turbo/Slow), FT4, FT2, WSPR, MSK144.
  - **Keyboard & Multi-Stream Digital:** CW, RTTY (45.45/50/75 baud, 170/850 Hz, USOS/REV), BPSK31/63/125 & QPSK31/63, Olivia & Contestia, MT63, DominoEX / THOR / FSQ, MFSK8/16/32/64, Hellschreiber (Feld/Slow/FSK-Hell).
  - **Image & Fax:** 22-Mode Auto-VIS SSTV (Martin, Scottie, Robot, PD, Wraase, Pasokon) with custom image folder & QSO template studio; HF WEFAX (`IOC576`/`IOC288`).
  - **Packet, APRS & Messaging:** Unified Packet/APRS (`300`/`1200`/`9600` baud) with spectral Auto-Submode switching and live interactive APRS Map (uncompressed & Mic-E); Winlink ARQ session & email Outbox console.
  - **Voice:** SSB / FM / AM voice denoiser with squelch, RX WAV recorder, and 3-slot Digital Voice Keyer (DVK).
- **RF & Station Integration:**
  - Direct Hamlib radio configuration (`rigctld -l`), external `rigctld`, `flrig` XML-RPC, and `rotctld` great-circle Short/Long-Path rotor steering.
  - 13-band (`160m`–`.70m`) mode-aware Auto-QSY calling directory, visual Band Plan / Band Map, and live Telnet DX Cluster spotting.
  - Real-time NIST **WWV / WWVH / CHU** time-signal decoder (1000/1200 Hz ticks + 100 Hz BCD) for off-grid app clock or Linux OS clock synchronization.
  - Stateful `300–2800 Hz` passband filter + right-click waterfall manual QRM notch slicer.
  - **ADIF 3.1.4** logbook with dupe detection, POTA/SOTA `SIG`/`SIG_INFO`, and CSV export.
- **ML Pipeline & In-App ML Studio (`Ctrl+U`):**
  - Inspect, verify, **Import `.onnx`**, Dynamic INT8 quantize, benchmark, and hot-swap models live.
  - Background **Auto-Rec** OTA dataset capture (`training_captures/`).
  - Interruptible & resumable **`./train_all`** orchestrator with `Ctrl+C` checkpointing and atomic ONNX rollback.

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
Requires PyTorch (`pip install torch`). The orchestrator orders jobs fastest-first with VRAM-safe batch sizes, supports graceful `Ctrl+C` pause/resume, protects existing ONNX files via backup/rollback, and runs `verify_onnx.py` + `benchmark_heavy.py` automatically on completion:

~~~bash
./train_all --dry-run            # Preview schedule and estimated times
./train_all                      # Train 5 new light models + all 20 heavy models + benchmark
./train_all --slim-all-light     # Also rebuild legacy V1 light models into ~0.4 MB single-file ONNX
~~~

## Building the Standalone Executable (`./build_app.sh`)
Bundles all Python code and ONNX Runtime into `dist/ml-radio-shack` while keeping `dist/exports/` and `dist/sstv_images/` external and writable:

~~~bash
./build_app.sh                   # Build dist/ml-radio-shack and sync current ONNX models
./build_app.sh --install-desktop # Also add a Linux desktop application menu entry

./dist/ml-radio-shack            # Full Shack Console
./dist/ml-radio-shack --compact  # Compact PipeWire GUI
./dist/ml-radio-shack --cli --tier heavy --auto --decode --multi
./dist/ml-radio-shack --data-dir "$PWD"  # Share live repo exports/ & sstv_images/ directly
~~~

## Verification & Compliance Checks
~~~bash
PYTHONPATH=. python3 verify_all_modes.py   # End-to-end TX->RX loopbacks, SSTV VIS, MSK144, Band Plan & ADIF
python3 verify_onnx.py                     # Verify all exported light & heavy ONNX graphs
python3 license_audit.py                   # Clean-room license, attribution & GitHub hygiene check
~~~

## Repository Layout
~~~text
├── shack_console_gui.py   # Full integrated Shack Console GUI
├── live_prefilter_gui.py  # Compact PipeWire/PulseAudio prefilter GUI
├── cli_prefilter.py       # Headless CLI prefilter & live terminal decoder
├── app_launcher.py        # Unified entry point for standalone builds
├── build_app.sh           # PyInstaller standalone builder
├── train_all              # Resumable, Ctrl+C-safe training & benchmark executable
├── train_pipeline.py      # Orchestrator with atomic state & ONNX rollback
├── train_heavy_all.py     # Heavy V3 STFT/TCN+BiGRU trainer (20 models)
├── train_light_all.py     # Compact single-file Light trainer
├── benchmark_heavy.py     # Light vs. Heavy SNR/SI-SDR/latency benchmarks
├── shack/                 # Theme, decoders, SSTV, APRS map, WWV, DSP, CAT/rotor, ADIF, DX, ML Studio
├── modes/                 # Clean-room mode waveform & training generators
├── common/                # Profile registry & tier resolution
├── USER_MANUAL.md         # Full in-app Operator Manual (F12)
└── THIRD_PARTY_NOTICES.md # Licenses, attribution & clean-room disclaimers
~~~

## Distributing Pre-Trained Weights
Large `.onnx` and `.onnx.data` files are excluded via `.gitignore` to keep the repository lightweight. Publish trained `exports/` archives via **GitHub Releases** (or track selectively with Git LFS) and drop them into `exports/light/` or `exports/heavy/`.

## License
MIT License — see [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
