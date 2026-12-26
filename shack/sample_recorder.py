import datetime
import json
import os
import queue
import threading
import time
import wave
import numpy as np


class AutoSampleRecorder:
    """Non-blocking background capture engine for building real-world OTA training datasets."""

    def __init__(self, base_dir: str = "training_captures", clip_sec: float = 6.0, cooldown_sec: float = 20.0):
        self.base_dir = base_dir
        self.clip_sec = clip_sec
        self.cooldown_sec = cooldown_sec
        self.enabled = False
        self.saved_count = 0

        self._sr = 12000
        self._pre_raw: list[np.ndarray] = []
        self._pre_den: list[np.ndarray] = []
        self._cap_raw: list[np.ndarray] = []
        self._cap_den: list[np.ndarray] = []
        self._capturing = False
        self._cap_meta: dict = {}
        self._cap_samples = 0
        self._last_save_ts = 0.0

        self._q: queue.Queue = queue.Queue(maxsize=16)
        self._worker = threading.Thread(target=self._writer_loop, daemon=True)
        self._worker.start()

    def set_enabled(self, on: bool):
        self.enabled = bool(on)
        if not self.enabled:
            self._capturing = False
            self._cap_raw.clear()
            self._cap_den.clear()

    def feed(self, raw: np.ndarray, denoised: np.ndarray, sr: int, meta: dict, triggered: bool = False):
        """Called from audio thread; must stay strictly O(1) and non-blocking."""
        if not self.enabled:
            return
        if sr != self._sr:
            self._sr = sr
            self._pre_raw.clear()
            self._pre_den.clear()
            self._capturing = False

        # Keep ~1.5s pre-roll ring buffer
        max_pre_chunks = max(2, int((sr * 1.5) / max(1, len(raw))))
        self._pre_raw.append(raw.copy())
        self._pre_den.append(denoised.copy())
        if len(self._pre_raw) > max_pre_chunks:
            self._pre_raw.pop(0)
            self._pre_den.pop(0)

        now = time.time()
        rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(raw ** 2))) + 1e-9)

        if not self._capturing:
            if (triggered or rms_db > -28.0) and (now - self._last_save_ts) >= self.cooldown_sec:
                self._capturing = True
                self._cap_raw = list(self._pre_raw)
                self._cap_den = list(self._pre_den)
                self._cap_samples = sum(len(c) for c in self._cap_raw)
                self._cap_meta = dict(meta)
                self._cap_meta["trigger_rms_db"] = round(rms_db, 2)
                self._cap_meta["sr"] = sr
        else:
            self._cap_raw.append(raw.copy())
            self._cap_den.append(denoised.copy())
            self._cap_samples += len(raw)
            if self._cap_samples >= int(sr * self.clip_sec):
                raw_cat = np.concatenate(self._cap_raw)
                den_cat = np.concatenate(self._cap_den)
                self._capturing = False
                self._cap_raw.clear()
                self._cap_den.clear()
                self._last_save_ts = now
                if not self._q.full():
                    self._q.put_nowait((raw_cat, den_cat, self._cap_meta))

    def _write_wav(self, path: str, data: np.ndarray, sr: int):
        pcm = (np.clip(data, -1.0, 1.0) * 32767.0).astype(np.int16)
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

    def _writer_loop(self):
        while True:
            raw_cat, den_cat, meta = self._q.get()
            try:
                mode_slug = str(meta.get("family", "unknown")).replace("/", "_")
                out_dir = os.path.join(self.base_dir, mode_slug)
                os.makedirs(out_dir, exist_ok=True)
                stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%SZ")
                stem = os.path.join(out_dir, f"{stamp}_{mode_slug}")
                sr = int(meta.get("sr", 12000))
                self._write_wav(stem + "_raw.wav", raw_cat, sr)
                self._write_wav(stem + "_denoised.wav", den_cat, sr)
                meta["utc"] = stamp
                meta["duration_sec"] = round(len(raw_cat) / float(sr), 2)
                with open(stem + "_meta.json", "w", encoding="utf-8") as f:
                    json.dump(meta, f, indent=2)
                self.saved_count += 1
            except Exception:
                pass
