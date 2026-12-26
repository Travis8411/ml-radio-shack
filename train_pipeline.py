import argparse
import datetime
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import onnxruntime as ort

from train_light_all import LIGHT_SPECS

STATE_FILE = "training_state.json"
BACKUP_DIR = ".train_backups"
LOG_DIR = "logs"

# Ordered fastest-first based on RTX 3050 (4 GB VRAM) runtime profile
LIGHT_BACKPORT_MODES = ["ft8_js8", "ft4_ft2", "wspr", "msk144", "hell", "mode_classifier"]
LIGHT_LEGACY_MODES = ["ifk", "mfsk16", "psk31", "winlink", "ssb_voice", "olivia", "mt63", "cw", "rtty", "hf300", "vhf1200", "pkt9600"]

# (mode_key, heavy_onnx_filename, vram_safe_batch_size, baseline_est_sec_at_4000_steps)
HEAVY_FAST_QUEUE = [
    ("ifk",       "ifk_v3_heavy.onnx",       4, 380),
    ("mfsk16",    "mfsk16_v3_heavy.onnx",    4, 380),
    ("psk31",     "psk31_v3_heavy.onnx",     4, 380),
    ("winlink",   "winlink_v3_heavy.onnx",   4, 400),
    ("ssb_voice", "ssb_voice_v3_heavy.onnx", 4, 420),
    ("msk144",    "msk144_v3_heavy.onnx",    4, 380),
    ("cw",        "cw_v3_heavy.onnx",        4, 460),
    ("rtty",      "rtty_v3_heavy.onnx",      4, 460),
    ("hf300",     "hf300_v3_heavy.onnx",     4, 460),
    ("vhf1200",   "vhf1200_v3_heavy.onnx",   4, 460),
    ("hell",      "hell_v3_heavy.onnx",      4, 460),
    ("sstv",      "sstv_v3_heavy.onnx",      4, 520),
    ("wefax",     "wefax_v3_heavy.onnx",     4, 520),
]

HEAVY_HIGHRES_QUEUE = [
    ("ft4_ft2",   "ft4_ft2_v3_heavy.onnx",   2, 760),
    ("olivia",    "olivia_v3_heavy.onnx",    2, 820),
    ("mt63",      "mt63_v3_heavy.onnx",      2, 820),
    ("ft8_js8",   "ft8_js8_v3_heavy.onnx",   2, 980),
    ("wspr",      "wspr_v3_heavy.onnx",      2, 980),
    ("pkt9600",   "pkt9600_v3_heavy.onnx",   2, 960),
    ("mode_classifier", "mode_classifier_v3_heavy.onnx", 4, 720),
]

_ACTIVE_PROC: subprocess.Popen | None = None
_INTERRUPT_COUNT = 0


def _fmt_dur(sec: float) -> str:
    sec = max(0, int(round(sec)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


def _load_state() -> dict:
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"jobs": {}, "history_sec": {}}


def _save_state_atomic(state: dict):
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, STATE_FILE)


def _seed_timings_from_logs(state: dict):
    """Harvest any previously logged heavy training durations to calibrate ETA automatically."""
    hist = state.setdefault("history_sec", {})
    for log_path in glob.glob("*.log") + glob.glob(os.path.join(LOG_DIR, "*.log")):
        try:
            with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read()
            for m in re.finditer(r"\[(?:HEAVY|LIGHT)\s+(\w+)\].*?step\s+(\d+)/(\d+).*?\|\s*([0-9.]+)s", txt):
                mode, cur_s, tot_s, sec = m.group(1), int(m.group(2)), int(m.group(3)), float(m.group(4))
                if cur_s == tot_s and tot_s >= 500:
                    hist[f"heavy:{mode}"] = sec
        except Exception:
            pass


def _verify_onnx_file(path: str) -> bool:
    if not os.path.exists(path):
        return False
    try:
        ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        return True
    except Exception:
        return False


def _backup_target(onnx_path: str) -> str | None:
    if not os.path.exists(onnx_path):
        return None
    os.makedirs(BACKUP_DIR, exist_ok=True)
    bpath = os.path.join(BACKUP_DIR, os.path.basename(onnx_path))
    shutil.copy2(onnx_path, bpath)
    if os.path.exists(onnx_path + ".data"):
        shutil.copy2(onnx_path + ".data", bpath + ".data")
    return bpath


def _restore_backup(onnx_path: str, bpath: str | None):
    if not bpath or not os.path.exists(bpath):
        return
    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)
    shutil.copy2(bpath, onnx_path)
    if os.path.exists(bpath + ".data"):
        shutil.copy2(bpath + ".data", onnx_path + ".data")
    print(f"  [SAFE] Restored last verified model -> {onnx_path}", flush=True)


def _cleanup_backup(bpath: str | None):
    if not bpath:
        return
    for p in (bpath, bpath + ".data"):
        if os.path.exists(p):
            try:
                os.remove(p)
            except Exception:
                pass


def _handle_sigint(_signum, _frame):
    global _INTERRUPT_COUNT
    _INTERRUPT_COUNT += 1
    if _INTERRUPT_COUNT == 1:
        print("\n[CTRL+C] Graceful stop requested — forwarding SIGINT to active trainer so checkpoint saves cleanly...", flush=True)
        print("         (Press Ctrl+C a second time to force-terminate immediately.)", flush=True)
        if _ACTIVE_PROC is not None and _ACTIVE_PROC.poll() is None:
            try:
                _ACTIVE_PROC.send_signal(signal.SIGINT)
            except Exception:
                pass
    else:
        print("\n[CTRL+C x2] Force-stopping active trainer and rolling back any unfinished export...", flush=True)
        if _ACTIVE_PROC is not None and _ACTIVE_PROC.poll() is None:
            try:
                _ACTIVE_PROC.terminate()
            except Exception:
                pass


def _build_queue(args, state: dict) -> list[dict]:
    hist = state.get("history_sec", {})
    jobs = []

    if not args.heavy_only and not args.bench_only:
        light_modes = list(LIGHT_BACKPORT_MODES)
        if args.slim_all_light:
            light_modes += LIGHT_LEGACY_MODES
        for m in light_modes:
            _, fname, _, _ = LIGHT_SPECS[m]
            jid = f"light:{m}"
            est = float(hist.get(jid, 45.0 * (args.light_steps / 1500.0)))
            jobs.append({
                "id": jid, "tier": "light", "mode": m,
                "steps": args.light_steps, "batch_size": args.light_batch, "lr": "1e-3",
                "quantize": args.quantize_light,
                "onnx": os.path.join("exports", "light", fname),
                "est_sec": est,
            })

    if not args.light_only and not args.bench_only:
        for m, fname, default_bs, base_sec in HEAVY_FAST_QUEUE + HEAVY_HIGHRES_QUEUE:
            jid = f"heavy:{m}"
            bs = args.heavy_batch if args.heavy_batch else default_bs
            est = float(hist.get(jid, base_sec * (args.heavy_steps / 4000.0)))
            jobs.append({
                "id": jid, "tier": "heavy", "mode": m,
                "steps": args.heavy_steps, "batch_size": bs, "lr": "3e-4",
                "quantize": False,
                "onnx": os.path.join("exports", "heavy", fname),
                "est_sec": est,
            })

    return jobs


def _run_subprocess_streaming(cmd: list[str], env: dict, log_fh) -> int:
    global _ACTIVE_PROC
    _ACTIVE_PROC = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, env=env, bufsize=1,
    )
    assert _ACTIVE_PROC.stdout is not None
    try:
        for line in _ACTIVE_PROC.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if log_fh:
                log_fh.write(line)
                log_fh.flush()
    except KeyboardInterrupt:
        pass
    rc = _ACTIVE_PROC.wait()
    _ACTIVE_PROC = None
    return rc


def _run_verify_and_benchmark(env: dict, log_fh):
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    bench_report = os.path.join(LOG_DIR, f"benchmark_{stamp}.txt")
    print("\n" + "=" * 72, flush=True)
    print("STAGE: VERIFYING ALL EXPORTED ONNX MODELS (verify_onnx.py)", flush=True)
    print("=" * 72, flush=True)
    _run_subprocess_streaming([sys.executable, "-u", "verify_onnx.py"], env, log_fh)

    if _INTERRUPT_COUNT > 0:
        return

    print("\n" + "=" * 72, flush=True)
    print(f"STAGE: RUNNING BENCHMARKS (benchmark_heavy.py -> {bench_report})", flush=True)
    print("=" * 72, flush=True)
    with open(bench_report, "w", encoding="utf-8") as bf:
        rc = _run_subprocess_streaming([sys.executable, "-u", "benchmark_heavy.py"], env, bf)
    if rc == 0:
        print(f"[BENCHMARK] Saved report -> {bench_report}", flush=True)


def _print_disk_summary():
    print("\n=== Exported Model Disk Footprint ===", flush=True)
    for folder in ("exports/light", "exports/heavy"):
        tot = 0
        cnt = 0
        for p in sorted(glob.glob(f"{folder}/*.onnx")):
            cnt += 1
            tot += os.path.getsize(p)
            if os.path.exists(p + ".data"):
                tot += os.path.getsize(p + ".data")
        print(f"  {folder:15s}: {cnt:2d} models | {tot / (1024 * 1024):6.2f} MB total", flush=True)


def main():
    signal.signal(signal.SIGINT, _handle_sigint)
    signal.signal(signal.SIGTERM, _handle_sigint)

    parser = argparse.ArgumentParser(description="Interruptible & Resumable Full ML Radio Training + Benchmark Pipeline")
    parser.add_argument("--light-steps", type=int, default=1500)
    parser.add_argument("--light-batch", type=int, default=8)
    parser.add_argument("--heavy-steps", type=int, default=4000)
    parser.add_argument("--heavy-batch", type=int, default=0, help="Override VRAM-safe per-mode heavy batch size")
    parser.add_argument("--slim-all-light", action="store_true", help="Also rebuild older 4.6 MB V1 light models into ~0.4 MB single-file ONNX")
    parser.add_argument("--quantize-light", action="store_true", help="Dynamic INT8 quantize light ONNX exports")
    parser.add_argument("--light-only", action="store_true")
    parser.add_argument("--heavy-only", action="store_true")
    parser.add_argument("--bench-only", action="store_true")
    parser.add_argument("--reset", action="store_true", help="Clear training_state.json and run all jobs from scratch")
    parser.add_argument("--dry-run", action="store_true", help="Show ordered schedule & estimated times without training")
    args = parser.parse_args()

    os.makedirs(LOG_DIR, exist_ok=True)
    if args.reset and os.path.exists(STATE_FILE):
        os.remove(STATE_FILE)
        print("[RESET] Cleared training_state.json.", flush=True)

    state = _load_state()
    _seed_timings_from_logs(state)
    jobs = _build_queue(args, state)

    pending = [j for j in jobs if state["jobs"].get(j["id"], {}).get("status") != "completed"]
    total_est = sum(j["est_sec"] for j in pending)

    print("=" * 72, flush=True)
    print(f"ML RADIO TRAINING PIPELINE | Pending: {len(pending)}/{len(jobs)} jobs | Est. Remaining: {_fmt_dur(total_est)}", flush=True)
    print("Safe Ctrl+C: Press once to pause cleanly & preserve all checkpoints/exports.", flush=True)
    print("=" * 72, flush=True)

    for idx, j in enumerate(jobs, 1):
        st = state["jobs"].get(j["id"], {}).get("status", "pending")
        tag = "SKIP (done)" if st == "completed" else st.upper()
        print(f"  {idx:2d}. [{tag:11s}] {j['id']:22s} | steps={j['steps']:4d} bs={j['batch_size']} | est={_fmt_dur(j['est_sec'])}", flush=True)

    if args.dry_run:
        return

    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONPATH"] = "."

    run_log_path = os.path.join(LOG_DIR, f"pipeline_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    t_all = time.time()

    with open(run_log_path, "w", encoding="utf-8") as log_fh:
        for i, j in enumerate(pending, 1):
            if _INTERRUPT_COUNT > 0:
                break

            rem_est = sum(x["est_sec"] for x in pending[i - 1:])
            print(f"\n>>> [{i}/{len(pending)}] Starting {j['id']} (steps={j['steps']}, bs={j['batch_size']}) | Est. Remaining: {_fmt_dur(rem_est)}", flush=True)

            bpath = _backup_target(j["onnx"])
            if j["tier"] == "light":
                cmd = [
                    sys.executable, "-u", "train_light_all.py",
                    "--modes", j["mode"],
                    "--steps", str(j["steps"]),
                    "--batch-size", str(j["batch_size"]),
                    "--lr", j["lr"],
                    "--resume",
                ]
                if j["quantize"]:
                    cmd.append("--quantize")
            else:
                cmd = [
                    sys.executable, "-u", "train_heavy_all.py",
                    "--modes", j["mode"],
                    "--steps", str(j["steps"]),
                    "--batch-size", str(j["batch_size"]),
                    "--lr", j["lr"],
                    "--resume",
                ]

            t0 = time.time()
            rc = _run_subprocess_streaming(cmd, env, log_fh)
            elapsed = time.time() - t0

            if rc == 0 and _INTERRUPT_COUNT == 0 and _verify_onnx_file(j["onnx"]):
                _cleanup_backup(bpath)
                state["jobs"][j["id"]] = {
                    "status": "completed",
                    "elapsed_sec": round(elapsed, 1),
                    "steps": j["steps"],
                    "finished_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                state.setdefault("history_sec", {})[j["id"]] = round(elapsed, 1)
                _save_state_atomic(state)
                print(f"<<< [DONE] {j['id']} verified OK in {_fmt_dur(elapsed)}", flush=True)
            else:
                # Guarantee zero broken ONNX models on Ctrl+C or error
                if not _verify_onnx_file(j["onnx"]):
                    _restore_backup(j["onnx"], bpath)
                _cleanup_backup(bpath)
                status = "interrupted" if (_INTERRUPT_COUNT > 0 or rc in (130, -2)) else f"failed (rc={rc})"
                state["jobs"][j["id"]] = {
                    "status": status,
                    "elapsed_sec": round(elapsed, 1),
                    "steps": j["steps"],
                }
                _save_state_atomic(state)
                print(f"<<< [{status.upper()}] {j['id']} after {_fmt_dur(elapsed)} — all existing exports intact.", flush=True)
                if _INTERRUPT_COUNT > 0:
                    break

        if _INTERRUPT_COUNT == 0:
            _run_verify_and_benchmark(env, log_fh)
            _print_disk_summary()
            print(f"\n[COMPLETE] Full pipeline finished cleanly in {_fmt_dur(time.time() - t_all)}. Log: {run_log_path}", flush=True)
        else:
            print(f"\n[PAUSED] Safely stopped. Re-run `./train_all` anytime to resume right where you left off. Log: {run_log_path}", flush=True)
            sys.exit(130)


if __name__ == "__main__":
    main()
