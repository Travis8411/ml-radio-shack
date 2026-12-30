# Third-Party Notices, Licensing & Attribution

## 1. Python Runtime, Training & Packaging Dependencies (Installed Separately via pip)
- **PyTorch** — BSD-3-Clause License (optional, for training)
- **NumPy & SciPy** — BSD-3-Clause License
- **ONNX Runtime** — GNU General Public License v3.0 or later (GPL-3.0-or-later)
- **python-sounddevice & PortAudio** — GNU General Public License v3.0 or later (GPL-3.0-or-later)
- **Pillow (PIL)** — MIT-CMU License
- **PyInstaller** — GPL-2.0 with the PyInstaller Bootloader Exception (explicitly permits building and distributing standalone executables under GPL-3.0-or-later or permissive licenses)

## 2. Optional External Tools, Libraries & OS Utilities (Never Bundled or Linked Statically)
This application can optionally communicate with user-installed external programs or shared libraries over standard network sockets, XML-RPC, CLI subprocesses, or optional runtime `ctypes` lookup:
- **Hamlib (`rigctld`, `rotctld`)** — LGPL-2.1 / GPL-2.0
- **Flrig** — GPL-3.0
- **WSJT-X (`jt9`, `wsprd`)** — GPL-3.0
- **Codec 2 (`libcodec2`)** — LGPL-2.1 (optional dynamic runtime load via `ctypes` for native FreeDV modes; never bundled)
- **gpsd** — BSD-2-Clause (optional TCP JSON socket client for portable GPS Maidenhead grid updates)
- **External Winlink TNCs (`VARA HF`, `VARA FM`, `ARDOP`)** — Communicated with strictly over documented TCP control/data sockets
- **Linux System Utilities (`chronyc`, `timedatectl`, `pkexec`)** — System-provided OS tools

No source code or binaries from these projects are copied, statically linked, or distributed in this repository.

## 3. Map Data Attribution
When OpenStreetMap tile rendering is enabled in the live APRS Map view, map tiles are served by **OpenStreetMap** (`© OpenStreetMap contributors`, licensed under the Open Database License — ODbL). Tiles are cached locally under `map_cache/` (excluded from version control) with a compliant custom User-Agent.

## 4. Published Standards & Trademark Disclaimer
All modems, framing, and time-signal decoders in `shack/` and `modes/` are clean-room implementations of published specifications (ITU-R Morse/ITA2, AX.25, G3RUH/IL2P, APRS 1.0.1, N7CXI SSTV VIS, Winlink B2F, NIST SP 432 WWV/WWVH, ADIF 3.1.4, Cabrillo 3.0).
- All third-party product names (WSJT-X, JS8Call, QSSTV, Fldigi, Flrig, Hamlib, FreeDV, Winlink, VARA, ARDOP) are trademarks of their respective owners and are referenced strictly for interoperability and mode compatibility.
- The Winlink training/test waveform synthesizer generates clean-room synthetic OFDM test bursts for neural denoising and does not contain or implement the proprietary VARA protocol.

## 5. Optional Offline Speech-to-Text Backends (Installed Separately)
- **faster-whisper** — GNU General Public License v3.0 or later (GPL-3.0-or-later) (optional local STT engine for the SSB Voice QSO Transcript Logger)
- **Vosk** — Apache-2.0 License (optional lightweight local STT engine)

## 6. Digital Voice Modes (DMR / P25 / M17)
- **M17** baseband 4-FSK & LSF framing implement the open M17 specification; optional Codec 2 voice decoding is external.
- **DMR** & **P25 Phase 1** implement clean-room 4-FSK/C4FM baseband synthesis and burst detection only; proprietary AMBE+2/IMBE voice vocoders are not included or linked.
