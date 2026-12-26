# ML Radio Shack Console — Operator User Manual

## 1. Overview & Tool Suite
This workspace ships with three interchangeable front-ends sharing the same Light/Heavy ONNX pre-filter engine:

1. **`shack_console_gui.py` (Full Shack Console)** — Direct USB soundcard RX/TX (no virtual PipeWire cables required), live dual-trace oscilloscope, clickable RF waterfall, automatic & multi-channel decoding, Heard Stations list, ADIF 3.1.4 logbook, `rigctld`/`flrig` CAT control, `rotctld` rotor steering, and customizable F1–F8 macros.
2. **`live_prefilter_gui.py` (Compact PipeWire Prefilter)** — Lightweight audio bridge for feeding cleaned audio to external apps like QSSTV, DireWolf, WSJT-X, or Fldigi.
3. **`cli_prefilter.py` (Headless CLI)** — Zero-GUI terminal runner for SSH sessions, Raspberry Pi / field laptops, or systemd services (supports `--decode` for terminal decoding).

---

## 2. Model Tiers (Light vs. Heavy)
* **`light` (Field / Battery):** Fast CPU-only V1/V2 models in `exports/light/`. Minimal latency and battery draw.
* **`heavy` (Shack / Competition):** Higher-capacity V3 Complex STFT dual-path BiGRU (`HeavyTFDenoiser`), dilated TCN+BiGRU (`HeavySeqTracker` / `HeavyFMTracker`), and `128x128` `HeavyModeClassifier` in `exports/heavy/`. Uses `CUDAExecutionProvider` automatically when `onnxruntime-gpu` is installed, otherwise runs multi-threaded optimized CPU, and falls back to `light` if a heavy model is missing.

---

## 3. DSP Controls & Audio Routing
* **In Dev / Out Dev:** Select your transceiver USB audio codec directly—no PipeWire patchbay needed.
* **Bypass (`Ctrl+B`):** Routes raw receiver audio straight through for instant A/B weak-signal verification.
* **Wet Slider (`0–100%`):** Blends AI-denoised (`100%`) and raw receiver audio (`0%`). Try `75–85%` on weak SSB voice or CW if `100%` sounds slightly underwater.
* **Auto (`Ctrl+A`):** Runs `AutoModeDetector` with 3-hit hysteresis to switch profiles automatically.
* **Lock Auto (`Ctrl+K`):** Freezes automatic mode switching so a frame decode or QSO isn't interrupted.
* **Multi-Decode (`Ctrl+M`):** Like WSJT-X/Fldigi, scans the passband (300–2800 Hz) and decodes up to 4 simultaneous CW, RTTY, or PSK31 signals at once, extracting callsigns and Maidenhead grids into the **Heard Stations** tab.
* **Clickable Waterfall:** Click anywhere on the waterfall to move the red RX/TX audio offset cursor (in Hz). Active multi-decode channels appear as cyan tick marks.

---

## 4. CAT Rig Control (`rigctld` & `flrig`)
* **Hamlib `rigctld`:** Start Hamlib's daemon for your transceiver (example for Icom IC-7300):
  `rigctld -m 3073 -r /dev/ttyUSB0 -s 19200 -t 4532`
  Select **`rigctld`**, enter `127.0.0.1:4532`, and click **Connect**.
* **Flrig XML-RPC:** Launch `flrig`, select **`flrig`**, enter `127.0.0.1:12345`, and click **Connect**.
* Once connected, the VFO readout, S-meter, Band quick-jump buttons, PTT (`Ctrl+T`), and ADIF frequency/band fields all sync automatically.

---

## 5. Rotor Control (`rotctld`) & Great-Circle Steering
* Start Hamlib's rotor daemon (example for Yaesu GS-232A):
  `rotctld -m 601 -r /dev/ttyUSB1 -t 4533`
* Open the **Rotor** tab, connect to `127.0.0.1:4533`, enter your **My Grid** (e.g. `EL96`) and a target Maidenhead grid (or double-click any station in **Heard Stations**).
* Click **Point SP** (Short Path) or **Point LP** (Long Path) to rotate, or **STOP** to halt immediately.

---

## 6. ADIF 3.1.4 Logging & Heard Stations
* Every logged QSO appends a standard **ADIF 3.1.4** record to `shack_log.adi` (compatible with QLog, LoTW, QRZ, and Cloudlog) with automatic UTC date/time, band, frequency, ADIF mode/submode, and dupe warning.
* Double-click any row in **Heard Stations** to pre-fill Callsign, Grid, and Rotor Azimuth.
* Click **Export CSV** to generate `shack_log.csv`.

---

## 7. TX Macros & Placeholder Tags
Press **F1–F8** (or click the macro buttons) to transmit text-modulated audio (CW, RTTY, PSK31) or mode bursts, automatically keying CAT PTT when connected:
* `<MYCALL>` — Your station callsign
* `<CALL>` — Current QSO target callsign
* `<GRID>` — Your Maidenhead QTH grid
* `<RST>` — Current RST Sent field
* `<FREQ>` — Current VFO frequency in MHz

---

## 8. Keyboard Shortcuts (Hotkeys)
| Hotkey | Action |
| :--- | :--- |
| **`F1` – `F6`** | Trigger TX Macros (`CQ`, `ANS`, `RST`, `QTH`, `73`, `BEACON`) |
| **`F7`** | Send 1.5s Tune Carrier |
| **`F8`** | Clear RX Decode Logs |
| **`F12`** | Open This User Manual |
| **`Ctrl+T`** | Toggle CAT PTT / Transmit |
| **`Esc`** | Emergency TX Abort & PTT OFF |
| **`Ctrl+L`** | Log Current QSO to ADIF |
| **`Ctrl+B`** | Toggle Prefilter Bypass |
| **`Ctrl+A`** | Toggle Auto-Mode Detection |
| **`Ctrl+K`** | Toggle Lock Auto-Switch |
| **`Ctrl+M`** | Toggle Multi-Channel Decode |
