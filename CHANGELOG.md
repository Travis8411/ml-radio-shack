# Changelog

## v1.0.0 — 2026-12-26
### Added
- **Unified Shack Console (`shack_console_gui.py`):** Direct USB soundcard RX/TX, dark graphite/amber/sage UI theme, resizable binary-PPM waterfall with `500–3000 Hz` ruler, dual-trace oscilloscope, thread-safe in-stream TX playback, and persistent `shack_config.json`.
- **Headless CLI (`cli_prefilter.py`):** Zero-GUI prefilter with `--tier`, `--wet`, `--bypass`, `--auto`, `--lock-auto`, and `--decode --multi`.
- **20+ Modes & Variant Selectors:** CW, RTTY, BPSK/QPSK, Olivia/Contestia, MT63, DominoEX/THOR/FSQ, MFSK8/16/32/64, Hellschreiber (scrolling paper tape), Winlink ARQ session/Outbox console, Unified Packet/APRS (`300`/`1200`/`9600` with Auto-Submode & Live OSM APRS Map), 22-Mode Auto-VIS SSTV + QSSTV Image/Template Studio, WEFAX, FT8/JS8, FT4/FT2, WSPR, MSK144, and SSB/FM/AM Voice (squelch, RX WAV recorder, 3-slot DVK).
- **Station & Propagation Tools:** Direct Hamlib radio configuration, `rigctld` & `flrig` CAT, `rotctld` great-circle rotor steering, 13-band Auto-QSY calling directory, visual Band Plan / Band Map, Telnet DX Cluster spotter, stateful Passband/Notch QRM filter, ADIF 3.1.4 logging with POTA/SOTA `SIG`/`SIG_INFO`, and NIST WWV/WWVH/CHU radio clock sync.
- **ML Pipeline & In-App ML Studio (`Ctrl+U`):** Light (`train_light_all.py`) and Heavy (`train_heavy_all.py`) training across all 20 models, Dynamic INT8 quantization, custom ONNX overrides, background Auto-Rec OTA dataset capture, and interruptible/resumable `./train_all` with atomic ONNX rollback.
- **Standalone Packaging (`./build_app.sh`):** Builds unified single-file executable `dist/ml-radio-shack` with external updatable `exports/` and `sstv_images/` directories.
