"""Parallel cycle decoders for overlapping FT8/FT4/FT2 and all JS8Call speed variants."""
from __future__ import annotations
import numpy as np
from shack.weak_sig import run_jt9_decode

# (label, jt9_mode_flag, cycle_seconds)
FT_PARALLEL_SPECS: list[tuple[str, str, float]] = [
    ("FT8", "FT8", 15.0),
    ("FT4", "FT4", 7.5),
    ("FT2", "FT4", 3.8),  # FT2 shares short-frame GFSK slot timing when available
]

# (label, cycle_seconds)
JS8_PARALLEL_SPECS: list[tuple[str, float]] = [
    ("JS8-Normal", 15.0),
    ("JS8-Fast",   10.0),
    ("JS8-Turbo",   6.0),
    ("JS8-Slow",   30.0),
    ("JS8-Ultra",   4.0),
]


class ParallelWeakSigBank:
    """Feeds one audio stream into multiple UTC-aligned weak-signal decoders simultaneously."""

    def __init__(self, sr: int = 12000, specs: list[tuple[str, str, float]] | None = None):
        self.sr = int(sr)
        self.specs = specs or list(FT_PARALLEL_SPECS)
        self._bufs: dict[str, np.ndarray] = {label: np.zeros(0, dtype=np.float32) for label, _, _ in self.specs}
        self._seen: set[tuple[str, str, int]] = set()

    def feed(self, audio: np.ndarray, force_flush: bool = False) -> list[dict]:
        if len(audio) == 0 and not force_flush:
            return []
        a = audio.astype(np.float32, copy=False)
        results: list[dict] = []

        for label, jt9_mode, cyc_s in self.specs:
            buf = np.concatenate([self._bufs[label], a]) if len(a) else self._bufs[label]
            cyc_len = int(round(self.sr * cyc_s))
            if len(buf) >= cyc_len or (force_flush and len(buf) >= int(self.sr * 1.5)):
                seg = buf[:cyc_len] if len(buf) >= cyc_len else buf
                self._bufs[label] = buf[cyc_len:] if len(buf) >= cyc_len else np.zeros(0, dtype=np.float32)
                try:
                    decs = run_jt9_decode(seg, self.sr, mode=jt9_mode)
                except Exception:
                    decs = []
                for d in decs:
                    key = (label, str(d.get("msg", "")).strip(), int(d.get("hz", 0)) // 10)
                    if key in self._seen:
                        continue
                    self._seen.add(key)
                    d["submode"] = label
                    results.append(d)
            else:
                self._bufs[label] = buf

        if len(self._seen) > 2000:
            self._seen.clear()
        return results
