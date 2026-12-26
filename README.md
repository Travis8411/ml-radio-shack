# ML Radio Shack Console & Heavy Prefilter

An all-in-one amateur radio digital shack console and neural audio pre-filter combining **Light (CPU)** and **Heavy (Complex STFT / Dilated TCN+BiGRU)** ONNX denoising models with direct soundcard RX/TX, CAT/Rotor control, multi-stream decoding, QSSTV-style SSTV imaging, live APRS mapping, WWV clock synchronization, and an in-app ML Studio.

## Key Features
- **3 Front-Ends:**
  - `shack_console_gui.py` — Full integrated shack console (no external virtual audio cables required).
  - `live_prefilter_gui.py` — Compact PipeWire/PulseAudio bridge for external decoders.
  - `cli_prefilter.py` — Headless CLI runner with optional `--decode --multi`.
- **20+ Amateur Radio Modes:** CW, RTTY, PSK31/63/125/QPSK, Olivia/Contestia, MT63, DominoEX/THOR/FSQ, MFSK8/16/32/64, Hellschreiber (Feld/Slow/FSK), Winlink, Unified Packet/APRS (300/1200/9600 with Auto-Submode & Live Map), 22-Mode Auto-VIS SSTV + Template Gallery, WEFAX, FT8/JS8, FT4/FT2, WSPR, MSK144, and SSB/FM/AM Voice.
- **WWV / WWVH Radio Clock Sync:** Decodes NIST 1000/1200 Hz second ticks and 100 Hz BCD frames to soft-sync the console clock or set the Linux system clock.
- **Rig, Rotor & Band Plan:** Direct Hamlib radio configuration, `rigctld`, `flrig`, `rotctld` great-circle steering, 13-band mode-aware calling frequencies, interactive Band Map, and Telnet DX Cluster spotting.
- **In-App ML Studio (`Ctrl+U`):** Train models, quantize FP32 -> INT8, run Light vs. Heavy benchmarks, manage OTA training captures, and hot-swap custom ONNX overrides live.
- **ADIF 3.1.4 Logging:** Dupe detection, POTA/SOTA `SIG`/`SIG_INFO` fields, and CSV export.

## Quickstart
~~~bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=. python3 shack_console_gui.py
~~~

Press **`F12`** inside the console for the full Operator Manual (`USER_MANUAL.md`).

## License
MIT License — see [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
