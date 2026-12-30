# ML Radio Shack Console — Operator User Manual (v1.1.0)

## 1. Interfaces & Standalone Executable
All three operating front-ends share the same Analog/Light/Heavy engine and can be launched from source or via the standalone executable built by `./build_app.sh` (Linux) or `build_app.bat` (Windows):

| Interface | Source Command | Standalone Executable |
| :--- | :--- | :--- |
| **Full Shack Console** | `PYTHONPATH=. python3 shack_console_gui.py` | `./dist/ml-radio-shack` |
| **Compact Audio Bridge** | `PYTHONPATH=. python3 live_prefilter_gui.py` | `./dist/ml-radio-shack --compact` |
| **Headless CLI Runner** | `PYTHONPATH=. python3 cli_prefilter.py --tier heavy --auto --decode --multi` | `./dist/ml-radio-shack --cli --tier heavy --auto --decode --multi` |

Useful launcher flags:
- `--data-dir <path>` — Point the executable at a shared external folder for `exports/`, `sstv_images/`, `shack_log.adi`, and `shack_config.json`.
- `--repo-dir <path>` — Point ML Studio at your source checkout so in-app PyTorch training and benchmarking work from the standalone binary.
- `--version` — Print application version and exit.

---

## 2. Processing Tiers (`analog` vs. `light` vs. `heavy` vs. `custom`)
- **`analog` (Zero-ML / Ultra-Low-Latency):** Pure classical DSP (`AnalogDSPChain`) with adaptive spectral noise reduction, bandpass/notch filtering, and soft AGC—no ONNX weights required.
- **`light` (Field / Low-Power CPU):** Compact single-file ONNX models in `exports/light/` designed for minimal CPU load and battery draw.
- **`heavy` (Shack / Weak-Signal):** High-resolution V3 Complex STFT dual-path BiGRU (`HeavyTFDenoiser`), dilated TCN+BiGRU (`HeavySeqTracker` / `HeavyFMTracker`), and `128x128` 24-class `HeavyModeClassifier` in `exports/heavy/`. Automatically uses GPU acceleration (`CUDA`, `ROCm`, `DirectML`, or `CoreML`) when available, otherwise multi-threaded CPU, falling back cleanly to `light` if a heavy file is absent.
- **`custom` (Live A/B Override):** Bind any external or INT8-quantized `.onnx` file to any profile in **ML Studio (`Ctrl+U`)** without restarting.

---

## 3. DSP Controls, Waterfall & Auto-Recording
- **In / Out Audio Devices:** Talk directly to your transceiver USB audio codec (no virtual audio cables required in the Shack Console).
- **Bypass (`Ctrl+B`):** Routes raw receiver audio straight through for instant A/B verification.
- **Wet Slider (`0–100%`):** Blends AI-denoised (`100%`) and raw receiver audio (`0%`). Try `75–85%` on weak CW or SSB voice if `100%` sounds slightly processed.
- **TX Slider (`10–100%`):** Software TX audio drive trim—adjust to keep transceiver ALC at zero.
- **Soft AGC & BP (Passband):** Click-free sample-ramped AGC automatically lifts quiet inputs down to `-34 dB` without pumping; **BP** engages a 4th-order `300–2800 Hz` bandpass filter.
- **Notch (Manual QRM Slicer):** **Right-click** anywhere on the waterfall to drop a sharp notch filter directly on an interfering carrier (cyan dashed line); uncheck **Notch** to disable.
- **Left-Click Waterfall:** Tunes the red RX/TX audio cursor (`300–3000 Hz`). Active multi-stream channels appear as amber tick marks along the top edge.
- **Auto (`Ctrl+A`) & Lock (`Ctrl+K`):** Enables 24-class 3-hit hysteresis automatic mode detection (paused automatically during TX) and locks the mode mid-QSO.
- **Auto-Rec:** Saves non-blocking paired `_raw.wav`, `_denoised.wav`, and `_meta.json` clips into `training_captures/<mode>/` whenever real signal activity or a decode occurs, building your own OTA dataset.

---

## 4. Supported Modes & Dedicated Workspaces (27 Profiles / 166 Variants)
1. **CW, RTTY, PSK (`BPSK31/63/125`, `QPSK31/63`), Olivia/Contestia, MT63, DominoEX/THOR/FSQ, MFSK8/16/32/64, JTTY:**
   - **Fldigi-Style Multi-Stream Signal Browser:** Decodes up to 12 simultaneous passband streams in parallel; double-click any stream row to tune onto it.
   - Built-in AFC handles frequency offsets (`±35 Hz` on MT63 via STX-verified AFC, `±40 Hz` on BPSK/QPSK via squared-baseband acquisition, auto-AFC preambles on MFSK/Olivia/Contestia/IFK/FSQ/JTTY).
   - Mode-specific controls include CW WPM/Pitch + adaptive RX WPM, RTTY Mark/Space tuning bars + `USOS` / `REV`, `TxRSID`, and customizable `F1–F6` macros (`<MYCALL>`, `<CALL>`, `<GRID>`, `<RST>`, `<FREQ>`).
2. **FT8 / JS8Call, FT4 / FT2, JT65 (A/B/C) & Q65 (`15A`–`300E`):**
   - UTC-aligned cycle progress bar (`15s` FT8, `7.5s` FT4, `3.8s` FT2, `4/6/10/15/30s` JS8, `60s` JT65, `15/30/60/120/300s` Q65), TX Even/Odd toggle, QSO auto-sequencer (`CQ`, `Reply`, `Report`, `RR73`, `@HB`), built-in passband carrier detector, and parallel background `jt9` decoding when WSJT-X is installed.
3. **WSPR & MSK144:**
   - **WSPR:** 2-minute UTC cycle collector, `1400–1600 Hz` 4-FSK spotter (with optional `wsprd` decode), and beacon TX.
   - **MSK144:** Real-time 2000-baud meteor-scatter ping detector logging peak SNR and duration (ms).
4. **Hellschreiber (`Feld-Hell`, `Slow-Hell`, `FSK-Hell 105/245`):**
   - Live scrolling dual-row amber phosphor paper-tape display + real 5x7 bitmap text TX encoder.
5. **SSTV (22 Modes + Auto-VIS + QSSTV Image/Template Studio):**
   - **RX Imager:** Auto-detects VIS headers across Martin M1–M4, Scottie S1–S4/DX, Robot 36/72, PD 50/90/120/160/180/240/290, Wraase SC2-180, and Pasokon P3/P5/P7, scaling the decoded color frame smoothly to fit the viewport.
   - **TX Gallery & Templates:** Click **Import Image(s)...** or **Folder...** to browse custom images, pick or edit a QSO template (`CQ SSTV`, `QSO Reply / RST`, `73 / QSL Card`), and click **TX This Image Now**.
6. **WEFAX (`IOC576/120`, `IOC288/120`, `IOC576/60`):**
   - Live HF weather chart scanline receiver with `1500–2300 Hz` FM phasing sync indicator, PNG export, and start/phasing TX.
7. **Unified Packet / APRS (`VHF/UHF 1200`, `HF 300`, `UHF 9600`):**
   - **Auto Submode** automatically switches backend ONNX models and `12 kHz` / `48 kHz` sample rates based on incoming signal spectrum.
   - Real CRC-16 AX.25 UI encoder/decoder across Bell-202 (`1200`), HF Packet (`1600/1800` & `2110/2310 Hz`), and **G3RUH / IL2P 9600** baseband scrambled NRZ, paired with a **Live Interactive APRS Map** (pan/zoom, QTH range rings, uncompressed & Mic-E position decoding, cached OSM tiles with offline radar fallback).
8. **Winlink B2F & External TNC Console:**
   - Full B2F session handshake/framing engine, RMS node directory, Outbox email composer, and socket bridge for external `VARA HF`, `VARA FM`, `ARDOP`, or `Packet Winlink 1200` TNCs.
9. **Analog & Digital Voice (`SSB / FM / AM`, `FreeDV`, `DMR / P25 / M17`):**
   - **SSB / FM / AM:** Sideband/bandwidth selector, live audio squelch (`-60 to -10 dBFS`), cleaned RX WAV recorder (`recordings/`), 3-slot Digital Voice Keyer (DVK), and optional offline Speech-to-Text QSO transcript logging (`transcripts/` via `faster-whisper` or `Vosk`).
   - **FreeDV:** Native `libcodec2` modulation & demodulation across `1600`, `700D`, `700E`, `700C`, `800XA`, `2020/B/C`, and `2400A/B`, plus external RADE V1/V2 support.
   - **DMR / P25 / M17:** Real-time 4-FSK/C4FM burst & activity logging (optional external Codec 2 / vocoder decoding).

---

## 5. Rig Control, Rotor, GPSD, Band Rules & DX Cluster
- **Direct Hamlib (`Hamlib Radio...`):** Enumerates all installed Hamlib models (`rigctld -l`), scans serial ports, configures baud rate, PTT/DCD, CI-V address, and `-C` options, and manages a local daemon automatically.
- **External `rigctld` & `flrig`:** Connect to `127.0.0.1:4532` (Hamlib) or `127.0.0.1:12345` (Flrig XML-RPC) for live VFO, S-meter, band switching, and CAT PTT.
- **13-Band Calling Bar (`160m`–`.70m`), FCC Band Rules & Band Map Tab:** With **Auto-QSY** enabled, switching modes or bands tunes to that mode's standard calling frequency and recommended sideband. Band privilege checks warn if a TX frequency falls outside your configured license class segment.
- **GPSD Portable QTH Sync:** Connects to local `gpsd` (`127.0.0.1:2947`) to automatically update your 6-character Maidenhead grid square and coordinates for APRS, rotor bearings, and POTA/SOTA logging.
- **Rotor (`rotctld`):** Connect to `127.0.0.1:4533`, enter your **My Grid** and target Maidenhead grid (or double-click a heard station), and steer Short Path (**Point SP**) or Long Path (**Point LP**).
- **DX Cluster Tab:** Connect to any Telnet DX Cluster (e.g., `dxc.nc7j.com:7373`); incoming spots populate the live Band Map and double-clicking any spot QSYs your rig and pre-fills the QSO Callsign.

---

## 6. WWV / WWVH Radio Clock Sync
Open the **WWV Clock** tab to keep weak-signal cycles and ADIF timestamps accurate off-grid:
1. Click a **WWV/WWVH (`2.5–25 MHz AM`)** or **CHU** frequency button to tune and enable the decoder.
2. Click **Est QTH** to compute skywave propagation delay from Fort Collins/Kekaha to your grid square.
3. Once 1 Hz ticks or a full 60-second 100 Hz BCD frame lock, click **Soft-Sync App Clock** (adjusts in-app UTC/cycle/ADIF timing with zero root privileges) or **Set Linux Clock (Root)** (updates the OS clock via `pkexec`).

---

## 7. ADIF 3.1.4 Logbook, Contest Ops & POTA/SOTA
- Every logged QSO (`Ctrl+L`) appends a standard **ADIF 3.1.4** record to `shack_log.adi` with automatic band, frequency, variant-accurate `MODE`/`SUBMODE`, `SIG`/`SIG_INFO` (for POTA/SOTA), dupe checking, contest exchange/Cabrillo export helpers, and one-click **Export CSV**.

---

## 8. In-App ML Studio (`Ctrl+U`) & `./train_all`
- **Models & Quantization:** Verify all ONNX files, **Import .onnx...** models into the active tier, run **Dynamic INT8 Quantization**, or bind custom model overrides live.
- **Train Models:** Train any subset of Light or Heavy models with live log streaming, `--device` / `--amp` / `--threads` hardware controls, and automatic session reload.
- **CLI Orchestrator (`./train_all`):** Runs an interruptible, resumable training + verification + benchmark queue with `Ctrl+C` checkpoint saving, submode-parity dereverb/low-SNR augmentation, partial-head classifier transfer, and automatic ONNX backup/rollback.

---

## 9. Keyboard Shortcuts
| Hotkey | Action |
| :--- | :--- |
| **`F1` – `F6`** | Trigger TX Macros (`CQ`, `ANS`, `RST`, `QTH`, `73`, `BEACON`) |
| **`F7`** | Send 1.5s Tune Carrier |
| **`F8`** | Clear RX Decode Logs / Pings |
| **`F11`** | Toggle Fullscreen Window |
| **`F12`** | Open Operator User Manual |
| **`Ctrl+U`** | Open In-App ML Studio |
| **`Ctrl+T`** | Toggle CAT PTT |
| **`Esc`** | Emergency TX Abort & PTT OFF |
| **`Ctrl+L`** | Log Current QSO to ADIF |
| **`Ctrl+B`** | Toggle Prefilter Bypass |
| **`Ctrl+A`** | Toggle Auto-Mode Detection |
| **`Ctrl+K`** | Toggle Lock Auto-Switch |
| **`Ctrl+M`** | Toggle Multi-Stream Decode |
| **`Ctrl+Q`** | Save Config & Quit Cleanly |
