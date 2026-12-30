from shack.hw_accel import select_stt_device
import datetime
import json
import os
import queue
import re
import threading
import wave
import numpy as np

PHONETIC_TO_CHAR = {
    "alpha": "A", "alfa": "A", "able": "A",
    "bravo": "B", "baker": "B",
    "charlie": "C",
    "delta": "D", "dog": "D",
    "echo": "E", "easy": "E",
    "foxtrot": "F", "fox": "F",
    "golf": "G", "george": "G",
    "hotel": "H", "honolulu": "H",
    "india": "I", "item": "I",
    "juliet": "J", "juliett": "J", "japan": "J",
    "kilo": "K", "king": "K",
    "lima": "L", "love": "L",
    "mike": "M", "mexico": "M",
    "november": "N", "nancy": "N", "norway": "N",
    "oscar": "O", "ocean": "O",
    "papa": "P", "peter": "P",
    "quebec": "Q", "queen": "Q",
    "romeo": "R", "radio": "R",
    "sierra": "S", "sugar": "S",
    "tango": "T",
    "uniform": "U", "uncle": "U",
    "victor": "V",
    "whiskey": "W", "william": "W",
    "xray": "X", "x-ray": "X",
    "yankee": "Y", "yellow": "Y",
    "zulu": "Z", "zebra": "Z",
    "zero": "0", "oh": "0",
    "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8",
    "nine": "9", "niner": "9",
    "stroke": "/", "slash": "/",
}

CALL_RE = re.compile(r"\b([A-Z0-9]{1,2}[0-9][A-Z]{1,3}(?:/[A-Z0-9]{1,4})?)\b")
GRID_RE = re.compile(r"\b([A-R]{2}[0-9]{2}(?:[A-X]{2})?)\b", re.IGNORECASE)
REF_RE = re.compile(r"\b((?:US|K|VE|DL|G|JA|VK)-\d{4,5}|[A-Z0-9]{1,3}/[A-Z]{2}-\d{3})\b", re.IGNORECASE)
RST_NUM_RE = re.compile(r"\b([1-5][1-9][1-9]?)\b")
STOP_WORDS = {"CQ", "DE", "QRZ", "QSL", "QTH", "POTA", "SOTA", "NAME", "OVER", "BACK", "FIVE", "NINE"}


def _resample_linear(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(audio) < 2:
        return audio.astype(np.float32)
    new_n = max(1, int(round(len(audio) * (dst_sr / float(src_sr)))))
    return np.interp(
        np.linspace(0.0, len(audio) - 1.0, new_n),
        np.arange(len(audio), dtype=np.float64),
        audio.astype(np.float64),
    ).astype(np.float32)


def extract_voice_metadata(text: str) -> dict:
    """Extract callsigns (direct + ITU phonetics), RST reports, grids & POTA/SOTA refs."""
    up = text.upper()
    calls: list[str] = []
    for c in CALL_RE.findall(up):
        if c not in STOP_WORDS and c not in calls:
            calls.append(c)

    # Convert consecutive phonetic tokens into callsigns (e.g. 'kilo quebec four victor quebec charlie')
    tokens = re.findall(r"[a-zA-Z0-9-]+", text.lower())
    run: list[str] = []
    def _flush_run():
        if len(run) >= 3:
            joined = "".join(run).upper()
            for c in CALL_RE.findall(joined):
                if c not in STOP_WORDS and c not in calls:
                    calls.append(c)
        run.clear()

    for tok in tokens:
        if tok in PHONETIC_TO_CHAR:
            run.append(PHONETIC_TO_CHAR[tok])
        elif len(tok) == 1 and tok.isdigit():
            run.append(tok)
        else:
            _flush_run()
    _flush_run()

    # RST extraction ("five nine", "five by seven", "59", "57")
    rsts: list[str] = []
    for m in re.finditer(r"\b(one|two|three|four|five)\s+(?:by\s+)?(one|two|three|four|five|six|seven|eight|nine|niner)\b", text.lower()):
        r = PHONETIC_TO_CHAR.get(m.group(1), "")
        s = PHONETIC_TO_CHAR.get(m.group(2), "")
        if r and s and (r + s) not in rsts:
            rsts.append(r + s)
    for m in RST_NUM_RE.findall(up):
        if m in ("59", "58", "57", "56", "55", "54", "53", "44", "45", "599", "579") and m not in rsts:
            rsts.append(m)

    grids = [g.upper() for g in GRID_RE.findall(up)]
    refs = [r.upper() for r in REF_RE.findall(up)]
    for m in re.finditer(r"\bpark\s+(\d{4,5})\b", text.lower()):
        refs.append(f"POTA-{m.group(1)}")

    return {"calls": calls[:5], "rst": rsts[:3], "grids": grids[:2], "refs": refs[:2]}


class SSBTranscriptLogger:
    """Offline Speech-to-Text SSB/Voice QSO logger with Energy-VAD & JSONL/TXT archiving."""

    def __init__(self, base_dir: str = "transcripts", on_entry=None, on_status=None):
        self.base_dir = base_dir
        self.clip_dir = os.path.join(base_dir, "clips")
        self.jsonl_path = os.path.join(base_dir, "ssb_qso_transcripts.jsonl")
        self.txt_path = os.path.join(base_dir, "ssb_qso_transcripts.txt")
        os.makedirs(self.clip_dir, exist_ok=True)

        self.on_entry = on_entry or (lambda _e: None)
        self.on_status = on_status or (lambda _m: None)

        self.enabled = False
        self.save_clips = True
        self.backend_pref = "auto"  # auto | faster-whisper | vosk | vad-only
        self.model_size = "tiny.en"
        self.active_backend = "uninitialized"
        self._whisper_model = None
        self._vosk_model = None

        # Energy-VAD state (audio thread)
        self._sr = 12000
        self._noise_rms = 0.012
        self._in_speech = False
        self._silence_samples = 0
        self._utt_samples = 0
        self._utt_chunks: list[np.ndarray] = []
        self._utt_meta: dict = {}

        self.entries: list[dict] = []
        self._load_existing()

        self._q: queue.Queue = queue.Queue(maxsize=24)
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def _load_existing(self):
        if not os.path.exists(self.jsonl_path):
            return
        try:
            with open(self.jsonl_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        self.entries.append(json.loads(line))
            self.entries = self.entries[-500:]
        except Exception:
            pass

    def configure(self, enabled: bool, backend_pref: str = "auto", model_size: str = "tiny.en", save_clips: bool = True):
        reinit = (backend_pref != self.backend_pref or model_size != self.model_size)
        self.enabled = bool(enabled)
        self.backend_pref = backend_pref
        self.model_size = model_size
        self.save_clips = bool(save_clips)
        if reinit:
            self.active_backend = "uninitialized"
            self._whisper_model = None
            self._vosk_model = None
        if self.enabled and self.active_backend == "uninitialized":
            threading.Thread(target=self._init_backend, daemon=True).start()

    def _init_backend(self):
        pref = self.backend_pref
        if pref in ("auto", "faster-whisper"):
            try:
                from faster_whisper import WhisperModel
                dev, ctype, cthreads = select_stt_device()
                try:
                    self._whisper_model = WhisperModel(self.model_size, device=dev, compute_type=ctype, cpu_threads=cthreads)
                except Exception:
                    self._whisper_model = WhisperModel(self.model_size, device="cpu", compute_type="int8", cpu_threads=cthreads)
                self.active_backend = f"faster-whisper ({self.model_size}, {dev}/{ctype}, {cthreads}t)"
                self.on_status(f"STT ready: {self.active_backend}")
                return
            except Exception:
                if pref == "faster-whisper":
                    self.active_backend = "vad-only (faster-whisper not installed)"
                    self.on_status("STT: faster-whisper missing — pip install faster-whisper")
                    return

        if pref in ("auto", "vosk"):
            try:
                import vosk
                vosk_dir = os.environ.get("VOSK_MODEL_PATH", "models/vosk-model-small-en-us-0.15")
                if os.path.isdir(vosk_dir):
                    vosk.SetLogLevel(-1)
                    self._vosk_model = vosk.Model(vosk_dir)
                    self.active_backend = "vosk (offline)"
                    self.on_status(f"STT ready: {self.active_backend}")
                    return
            except Exception:
                pass

        self.active_backend = "vad-only (no STT lib — saving WAV clips)"
        self.on_status("STT in VAD-only clip mode (optional: pip install faster-whisper)")

    def feed(self, audio: np.ndarray, sr: int, side: str = "RX", meta: dict | None = None):
        """Non-blocking Energy-VAD voice segmenter called from the audio callback."""
        if not self.enabled or len(audio) < 64:
            return
        if sr != self._sr:
            self._sr = sr
            self._in_speech = False
            self._utt_chunks.clear()
            self._utt_samples = 0
            self._silence_samples = 0

        rms = float(np.sqrt(np.mean(audio ** 2)) + 1e-9)
        if not self._in_speech:
            self._noise_rms = min(max(0.004, rms * 1.15), 0.97 * self._noise_rms + 0.03 * rms)
        thresh = max(0.018, self._noise_rms * 2.8)
        is_voiced = rms > thresh

        if is_voiced:
            if not self._in_speech:
                self._in_speech = True
                self._utt_chunks = [audio.copy()]
                self._utt_samples = len(audio)
                self._silence_samples = 0
                self._utt_meta = dict(meta or {})
                self._utt_meta["side"] = side
                self._utt_meta["sr"] = sr
            else:
                self._utt_chunks.append(audio.copy())
                self._utt_samples += len(audio)
                self._silence_samples = 0
        elif self._in_speech:
            self._utt_chunks.append(audio.copy())
            self._utt_samples += len(audio)
            self._silence_samples += len(audio)

        # Flush after ~0.9s silence or 18s continuous speech
        if self._in_speech and (self._silence_samples >= int(sr * 0.9) or self._utt_samples >= int(sr * 18.0)):
            min_len = int(sr * 0.45)
            if self._utt_samples >= min_len and not self._q.full():
                wav = np.concatenate(self._utt_chunks)
                self._q.put_nowait((wav, dict(self._utt_meta)))
            self._in_speech = False
            self._utt_chunks.clear()
            self._utt_samples = 0
            self._silence_samples = 0

    def _transcribe(self, wav: np.ndarray, sr: int) -> str:
        wav16 = _resample_linear(wav, sr, 16000)
        if self._whisper_model is not None:
            try:
                segs, _ = self._whisper_model.transcribe(wav16, language="en", beam_size=1, vad_filter=False)
                return " ".join(s.text.strip() for s in segs if s.text.strip())
            except Exception as e:
                err_s = str(e)
                if any(tok in err_s.lower() for tok in ("cublas", "cudnn", "cuda", "libcud")):
                    try:
                        from faster_whisper import WhisperModel
                        import os
                        cthreads = max(1, min(4, os.cpu_count() or 2))
                        self._whisper_model = WhisperModel(self.model_size, device="cpu", compute_type="int8", cpu_threads=cthreads)
                        self.active_backend = f"faster-whisper ({self.model_size}, cpu/int8, {cthreads}t — CUDA libs missing)"
                        self.on_status("STT fell back to CPU int8 (libcublas.so.12 unavailable).")
                        segs, _ = self._whisper_model.transcribe(wav16, language="en", beam_size=1, vad_filter=False)
                        return " ".join(s.text.strip() for s in segs if s.text.strip())
                    except Exception as e2:
                        return f"[STT CPU fallback error: {e2}]"
                return f"[STT error: {e}]"
        if self._vosk_model is not None:
            try:
                import vosk
                rec = vosk.KaldiRecognizer(self._vosk_model, 16000)
                pcm = (np.clip(wav16, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
                rec.AcceptWaveform(pcm)
                obj = json.loads(rec.FinalResult())
                return str(obj.get("text", "")).strip()
            except Exception as e:
                return f"[Vosk error: {e}]"
        return ""

    def _write_entry(self, entry: dict):
        os.makedirs(self.base_dir, exist_ok=True)
        with open(self.jsonl_path, "a", encoding="utf-8") as fj:
            fj.write(json.dumps(entry) + "\n")
        calls_s = ",".join(entry.get("calls", [])) or "--"
        rst_s = ",".join(entry.get("rst", [])) or "--"
        freq_s = f"{float(entry.get('freq_hz', 0.0)) / 1e6:.4f} MHz"
        with open(self.txt_path, "a", encoding="utf-8") as ft:
            ft.write(
                f"[{entry['utc']}] {entry['side']} | {freq_s} {entry.get('band', '')} {entry.get('mode', '')} "
                f"| Call:{calls_s} RST:{rst_s} | {entry['text']}\n"
            )
        self.entries.append(entry)
        self.entries = self.entries[-500:]
        self.on_entry(entry)

    def log_manual_or_tx(self, text: str, side: str = "TX", freq_hz: float = 14_300_000.0, band: str = "20m", mode: str = "SSB", call_hint: str = ""):
        txt = (text or "").strip()
        if not txt:
            return
        parsed = extract_voice_metadata(txt)
        if call_hint and call_hint.upper() not in parsed["calls"]:
            parsed["calls"].insert(0, call_hint.upper())
        entry = {
            "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "side": side,
            "freq_hz": float(freq_hz),
            "band": band,
            "mode": mode,
            "text": txt,
            "calls": parsed["calls"],
            "rst": parsed["rst"],
            "grids": parsed["grids"],
            "refs": parsed["refs"],
            "clip": "",
            "backend": "manual/dvk",
        }
        self._write_entry(entry)

    def _worker_loop(self):
        while True:
            wav, meta = self._q.get()
            try:
                if self.active_backend == "uninitialized":
                    self._init_backend()
                sr = int(meta.get("sr", 12000))
                clip_rel = ""
                if self.save_clips:
                    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S_%f")[:19]
                    clip_rel = os.path.join(self.clip_dir, f"{stamp}_{meta.get('side', 'RX')}.wav")
                    pcm = (np.clip(wav, -1.0, 1.0) * 32767.0).astype(np.int16)
                    with wave.open(clip_rel, "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(sr)
                        wf.writeframes(pcm.tobytes())

                text = self._transcribe(wav, sr)
                if not text:
                    if self.active_backend.startswith("vad-only"):
                        text = f"[Voice clip saved: {os.path.basename(clip_rel)} ({len(wav)/sr:.1f}s) — install faster-whisper for auto-text]"
                    else:
                        continue
                parsed = extract_voice_metadata(text)
                entry = {
                    "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "side": str(meta.get("side", "RX")),
                    "freq_hz": float(meta.get("freq_hz", 0.0)),
                    "band": str(meta.get("band", "")),
                    "mode": str(meta.get("mode", "SSB")),
                    "text": text,
                    "calls": parsed["calls"],
                    "rst": parsed["rst"],
                    "grids": parsed["grids"],
                    "refs": parsed["refs"],
                    "clip": clip_rel,
                    "backend": self.active_backend,
                }
                self._write_entry(entry)
            except Exception:
                pass

    def search(self, query: str) -> list[dict]:
        q = (query or "").strip().lower()
        if not q:
            return list(self.entries)
        return [
            e for e in self.entries
            if q in e.get("text", "").lower() or any(q in c.lower() for c in e.get("calls", []))
        ]

    def export_qso_transcript(self, callsign: str, out_path: str) -> int:
        c = callsign.strip().upper()
        matches = [e for e in self.entries if not c or c in e.get("calls", []) or c in e.get("text", "").upper()]
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(f"# SSB Voice QSO Transcript Export ({c or 'ALL'})\n")
            for e in matches:
                f.write(f"[{e['utc']}] {e['side']} {float(e.get('freq_hz',0))/1e6:.4f} MHz | {e['text']}\n")
        return len(matches)
