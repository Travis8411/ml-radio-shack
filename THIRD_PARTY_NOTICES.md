# Third-Party Notices, Licensing & Attribution

## 1. Python Runtime, Training & Packaging Dependencies (Installed Separately via pip)
- **PyTorch** — BSD-3-Clause License (optional, for training)
- **NumPy & SciPy** — BSD-3-Clause License
- **ONNX Runtime** — MIT License
- **python-sounddevice & PortAudio** — MIT License
- **Pillow (PIL)** — MIT-CMU License
- **PyInstaller** — GPL-2.0 with the PyInstaller Bootloader Exception (explicitly permits building and distributing standalone executables under permissive licenses such as MIT)

## 2. Optional External Tools & OS Utilities (Never Bundled or Linked)
This application can optionally communicate with user-installed external programs over standard network sockets, XML-RPC, or CLI subprocesses:
- **Hamlib (`rigctld`, `rotctld`)** — LGPL-2.1 / GPL-2.0
- **Flrig** — GPL-3.0
- **WSJT-X (`jt9`, `wsprd`)** — GPL-3.0
- **Linux System Utilities (`chronyc`, `timedatectl`, `pkexec`)** — System-provided OS tools

No source code or binaries from these projects are copied, linked, or distributed in this repository.

## 3. Map Data Attribution
When OpenStreetMap tile rendering is enabled in the live APRS Map view, map tiles are served by **OpenStreetMap** (`© OpenStreetMap contributors`, licensed under the Open Database License — ODbL). Tiles are cached locally under `map_cache/` (excluded from version control) with a compliant custom User-Agent.

## 4. Published Standards & Trademark Disclaimer
All modems, framing, and time-signal decoders in `shack/` and `modes/` are clean-room implementations of published specifications (ITU-R Morse/ITA2, AX.25, APRS 1.0.1, N7CXI SSTV VIS, NIST SP 432 WWV/WWVH, ADIF 3.1.4).
- All third-party product names (WSJT-X, JS8Call, QSSTV, Fldigi, Flrig, Hamlib, Winlink, VARA, ARDOP) are trademarks of their respective owners and are referenced strictly for interoperability and mode compatibility.
- The Winlink training/test waveform synthesizer generates clean-room synthetic OFDM test bursts for neural denoising and does not contain or implement the proprietary VARA protocol.
