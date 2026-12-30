# Copyright (C) 2026 Travis Rodriguez
# SPDX-License-Identifier: GPL-3.0-or-later
from shack.hw_accel import TORCH_DEVICE_CHOICES, AMP_CHOICES, format_hw_summary, detect_hardware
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
# Well-trained Light denoisers (kept on disk, removed from default training pool):
#   cw, rtty, hf300, vhf1200, pkt9600, hell, olivia, ifk, mfsk16, ssb_voice, sstv, wefax
LIGHT_BACKPORT_MODES = [
    "jtty", "ifk", "mfsk16", "olivia", "mt63", "psk31",
    "hf300", "pkt9600", "cw", "rtty", "vhf1200", "hell", "mode_classifier",
]
LIGHT_LEGACY_MODES = []

# (mode_key, heavy_onnx_filename, vram_safe_batch_size, baseline_est_sec_at_4000_steps)
# Round 14 pre-ship refresh: all new/updated submode families & 24-class classifier (bs=2 safe for 4 GB VRAM).
# Already converged Heavy models retained on disk: ssb_voice, cw, rtty, sstv, wefax.
HEAVY_FAST_QUEUE = [
    ("jtty",    "jtty_v3_heavy.onnx",    2, 240),
    ("ifk",     "ifk_v3_heavy.onnx",     2, 240),
    ("mfsk16",  "mfsk16_v3_heavy.onnx",  2, 240),
    ("psk31",   "psk31_v3_heavy.onnx",   2, 240),
    ("hf300",   "hf300_v3_heavy.onnx",   2, 180),
    ("vhf1200", "vhf1200_v3_heavy.onnx", 2, 180),
    ("hell",    "hell_v3_heavy.onnx",    2, 180),
]

HEAVY_HIGHRES_QUEUE = [
    ("olivia",          "olivia_v3_heavy.onnx",          2, 460),
    ("mt63",            "mt63_v3_heavy.onnx",            2, 320),
    ("pkt9600",         "pkt9600_v3_heavy.onnx",         2, 900),
    ("mode_classifier", "mode_classifier_v3_heavy.onnx", 4, 800),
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
                data = json.load(f)
            data.setdefault("jobs", {})
            data.setdefault("history_sec", {})
            data.setdefault("target_steps", {})
            data.setdefault("round", 1)
            return data
        except Exception:
            pass
    return {"round": 1, "jobs": {}, "target_steps": {}, "history_sec": {}}


def _save_state_atomic(state: dict):
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, STATE_FILE)


def _detect_heavy_steps_mode(requested: str) -> str:
    if requested in ("cumulative", "delta"):
        return requested
    if not os.path.exists("train_heavy_all.py"):
        return "cumulative"
    try:
        with open("train_heavy_all.py", "r", encoding="utf-8", errors="ignore") as f:
            txt = f.read()
        patterns = (
            r"range\(\s*start_step\b",
            r"while\s+(?:global_)?step\s*<\s*(?:total_)?steps",
            r"if\s+start_step\s*>=\s*(?:total_)?steps",
            r"start_step\s*\+\s*1\s*,\s*(?:total_)?steps",
        )
        if any(re.search(pat, txt) for pat in patterns):
            return "cumulative"
    except Exception:
        pass
    return "delta"


def _read_ckpt_step(tier: str, mode: str) -> int:
    """Safely inspect the latest saved checkpoint step for a given tier/mode."""
    if tier == "light":
        candidates = [os.path.join("checkpoints", "light", f"{mode}.pt")]
    else:
        candidates = (
            glob.glob(os.path.join("checkpoints", f"{mode}.pt"))
            + glob.glob(os.path.join("checkpoints", f"{mode}_*.pt"))
            + glob.glob(os.path.join("checkpoints", "heavy", f"{mode}*.pt"))
            + glob.glob(os.path.join("checkpoints", "**", f"{mode}*.pt"), recursive=True)
        )
    existing = [p for p in dict.fromkeys(candidates) if os.path.isfile(p) and "light" not in (p if tier == "heavy" else "")]
    if not existing:
        return 0
    latest = max(existing, key=os.path.getmtime)
    try:
        import torch
        ck = torch.load(latest, map_location="cpu", weights_only=True)
        if isinstance(ck, dict):
            for key in ("step", "global_step", "iter", "iteration"):
                if key in ck and isinstance(ck[key], (int, float)):
                    return int(ck[key])
    except Exception:
        pass
    return 0


def _seed_timings_from_logs(state: dict):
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
        print("\n[CTRL+C] Graceful stop requested — forwarding single SIGINT so checkpoint saves cleanly...", flush=True)
        print("         (Press Ctrl+C again to force-terminate immediately.)", flush=True)
        if _ACTIVE_PROC is not None and _ACTIVE_PROC.poll() is None:
            try:
                _ACTIVE_PROC.send_signal(signal.SIGINT if os.name == "posix" else signal.CTRL_BREAK_EVENT)
            except Exception:
                pass
    else:
        print("\n[CTRL+C x2] Force-stopping active trainer and rolling back any unfinished export...", flush=True)
        if _ACTIVE_PROC is not None and _ACTIVE_PROC.poll() is None:
            try:
                _ACTIVE_PROC.terminate()
            except Exception:
                pass


def _sleep_interruptible(seconds: float):
    end = time.time() + max(0.0, seconds)
    while time.time() < end and _INTERRUPT_COUNT == 0:
        time.sleep(min(0.5, max(0.05, end - time.time())))


def _build_queue(args, state: dict, heavy_steps_mode: str) -> list[dict]:
    hist = state.get("history_sec", {})
    targets = state.setdefault("target_steps", {})
    jobs = []

    if not args.heavy_only and not args.bench_only:
        light_modes = list(LIGHT_BACKPORT_MODES)
        if args.slim_all_light:
            light_modes += LIGHT_LEGACY_MODES
        for m in light_modes:
            _, fname, _, _ = LIGHT_SPECS[m]
            jid = f"light:{m}"
            est = float(hist.get(jid, 45.0 * (args.light_steps / 1500.0)))
            t_steps = int(targets.get(jid, args.light_steps))
            jobs.append({
                "id": jid, "tier": "light", "mode": m,
                "steps": t_steps, "delta": args.light_steps, "cumulative": True,
                "batch_size": args.light_batch, "lr": args.light_lr,
                "quantize": args.quantize_light,
                "onnx": os.path.join("exports", "light", fname),
                "est_sec": est,
            })

    if not args.light_only and not args.bench_only:
        is_cum = (heavy_steps_mode == "cumulative")
        for m, fname, default_bs, base_sec in HEAVY_FAST_QUEUE + HEAVY_HIGHRES_QUEUE:
            jid = f"heavy:{m}"
            bs = args.heavy_batch if args.heavy_batch else default_bs
            est = float(hist.get(jid, base_sec * (args.heavy_steps / 4000.0)))
            t_steps = int(targets.get(jid, args.heavy_steps)) if is_cum else args.heavy_steps
            jobs.append({
                "id": jid, "tier": "heavy", "mode": m,
                "steps": t_steps, "delta": args.heavy_steps, "cumulative": is_cum,
                "batch_size": bs, "lr": args.heavy_lr,
                "quantize": False,
                "onnx": os.path.join("exports", "heavy", fname),
                "est_sec": est,
            })

    return jobs


def _advance_round(jobs: list[dict], state: dict):
    """Advance round counter and bump cumulative target steps so resumed trainers run a fresh batch."""
    state["round"] = int(state.get("round", 1)) + 1
    targets = state.setdefault("target_steps", {})
    for j in jobs:
        jid = j["id"]
        prev_info = state["jobs"].get(jid, {})
        prev_steps = int(prev_info.get("steps", 0))
        if j["cumulative"]:
            ckpt_step = _read_ckpt_step(j["tier"], j["mode"])
            base = max(prev_steps, ckpt_step, int(targets.get(jid, 0)))
            targets[jid] = base + int(j["delta"])
        else:
            targets[jid] = int(j["delta"])
        state["jobs"][jid] = {
            "status": "pending",
            "steps": prev_steps,
            "target_steps": targets[jid],
        }
    _save_state_atomic(state)


def _run_subprocess_streaming(cmd: list[str], env: dict, log_fh) -> int:
    global _ACTIVE_PROC
    # start_new_session=True isolates the child from terminal Ctrl+C so only this orchestrator sends one clean SIGINT
    _ACTIVE_PROC = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, env=env, bufsize=1,
        **({"start_new_session": True} if os.name == "posix" else {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}),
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


def _run_verify_and_benchmark(env: dict, log_fh, round_num: int):
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    bench_report = os.path.join(LOG_DIR, f"benchmark_r{round_num}_{stamp}.txt")
    print("\n" + "=" * 72, flush=True)
    print(f"STAGE (ROUND {round_num}): VERIFYING ALL EXPORTED ONNX MODELS (verify_onnx.py)", flush=True)
    print("=" * 72, flush=True)
    _run_subprocess_streaming([sys.executable, "-u", "verify_onnx.py"], env, log_fh)

    if _INTERRUPT_COUNT > 0:
        return

    print("\n" + "=" * 72, flush=True)
    print(f"STAGE (ROUND {round_num}): BENCHMARKING (benchmark_heavy.py -> {bench_report})", flush=True)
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

    parser = argparse.ArgumentParser(description="Interruptible, Resumable & Indefinite ML Radio Training Pipeline")
    parser.add_argument("--light-steps", type=int, default=1500, help="Light steps per round")
    parser.add_argument("--light-batch", type=int, default=8)
    parser.add_argument("--light-lr", default="1e-3")
    parser.add_argument("--heavy-steps", type=int, default=3000, help="Heavy steps per round")
    parser.add_argument("--heavy-batch", type=int, default=0, help="Override VRAM-safe per-mode heavy batch size")
    parser.add_argument("--heavy-lr", default="2e-4")
    parser.add_argument("--heavy-steps-mode", choices=["auto", "cumulative", "delta"], default="auto",
                        help="Whether train_heavy_all.py treats --steps as cumulative target or per-run delta")
    parser.add_argument("--slim-all-light", action="store_true", help="Also train/rebuild legacy V1 light models")
    parser.add_argument("--quantize-light", action="store_true", help="Dynamic INT8 quantize light ONNX exports")
    parser.add_argument("--light-only", action="store_true")
    parser.add_argument("--heavy-only", action="store_true")
    parser.add_argument("--bench-only", action="store_true")
    parser.add_argument("--loop", action="store_true", help="Keep looping indefinitely across rounds until Ctrl+C")
    parser.add_argument("--max-rounds", type=int, default=0, help="With --loop, stop after N rounds (0 = infinite)")
    parser.add_argument("--cooldown", type=int, default=15, help="Seconds to pause between rounds when looping")
    parser.add_argument("--skip-bench-loop", action="store_true", help="Skip benchmark_heavy.py between loop rounds")
    parser.add_argument("--reset", action="store_true", help="Clear training_state.json and start from Round 1")
    parser.add_argument("--device", choices=TORCH_DEVICE_CHOICES, default="auto")
    parser.add_argument("--amp", choices=AMP_CHOICES, default="auto")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="Show ordered schedule & estimated times without training")
    args = parser.parse_args()

    os.makedirs(LOG_DIR, exist_ok=True)
    if args.reset and os.path.exists(STATE_FILE):
        os.remove(STATE_FILE)
        print("[RESET] Cleared training_state.json.", flush=True)

    heavy_steps_mode = _detect_heavy_steps_mode(args.heavy_steps_mode)
    state = _load_state()
    _seed_timings_from_logs(state)

    if args.dry_run:
        jobs = _build_queue(args, state, heavy_steps_mode)
        pending = [j for j in jobs if state["jobs"].get(j["id"], {}).get("status") != "completed"]
        total_est = sum(j["est_sec"] for j in pending)
        print("=" * 72, flush=True)
        print(format_hw_summary())
        print(f"ROUND {state['round']} | Pending: {len(pending)}/{len(jobs)} | Est: {_fmt_dur(total_est)} | heavy --steps mode: {heavy_steps_mode} | loop: {args.loop}", flush=True)
        print("Safe Ctrl+C: Press once to pause cleanly & preserve all checkpoints/exports.", flush=True)
        print("=" * 72, flush=True)
        for idx, j in enumerate(jobs, 1):
            st = state["jobs"].get(j["id"], {}).get("status", "pending")
            tag = "SKIP (done)" if st == "completed" else st.upper()
            print(f"  {idx:2d}. [{tag:11s}] {j['id']:22s} | target={j['steps']:6d} bs={j['batch_size']} | est={_fmt_dur(j['est_sec'])}", flush=True)
        if args.loop and not pending:
            print("\n(Current round is complete — launching with --loop will immediately start Round "
                  f"{int(state['round']) + 1} with incremented target steps.)", flush=True)
        return

    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONPATH"] = "."

    run_log_path = os.path.join(LOG_DIR, f"pipeline_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    t_all = time.time()
    rounds_completed_this_session = 0

    with open(run_log_path, "w", encoding="utf-8") as log_fh:
        while True:
            if _INTERRUPT_COUNT > 0:
                break

            jobs = _build_queue(args, state, heavy_steps_mode)
            pending = [j for j in jobs if state["jobs"].get(j["id"], {}).get("status") != "completed"]

            if args.loop and not args.bench_only and not pending:
                _advance_round(jobs, state)
                jobs = _build_queue(args, state, heavy_steps_mode)
                pending = jobs

            round_num = int(state.get("round", 1))
            total_est = sum(j["est_sec"] for j in pending)
            print("\n" + "=" * 72, flush=True)
            print(f"ROUND {round_num} | Pending: {len(pending)}/{len(jobs)} jobs | Est: {_fmt_dur(total_est)} | heavy_steps={heavy_steps_mode} | loop={args.loop}", flush=True)
            print("Safe Ctrl+C: Press once to pause cleanly & preserve all checkpoints/exports.", flush=True)
            print("=" * 72, flush=True)

            fast_hits = 0
            for i, j in enumerate(pending, 1):
                if _INTERRUPT_COUNT > 0:
                    break

                rem_est = sum(x["est_sec"] for x in pending[i - 1:])
                print(f"\n>>> [R{round_num} {i}/{len(pending)}] {j['id']} (target_steps={j['steps']}, bs={j['batch_size']}, lr={j['lr']}) | Est. Remaining: {_fmt_dur(rem_est)}", flush=True)

                bpath = _backup_target(j["onnx"])
                if j["tier"] == "light":
                    cmd = [
                        sys.executable, "-u", "train_light_all.py",
                        "--modes", j["mode"],
                        "--steps", str(j["steps"]),
                        "--batch-size", str(j["batch_size"]),
                        "--lr", str(j["lr"]),
                        "--resume",
                    ]
                    if j["quantize"]:
                        cmd.append("--quantize")
                    cmd += ["--device", args.device, "--amp", args.amp, "--threads", str(args.threads)]
                else:
                    cmd = [
                        sys.executable, "-u", "train_heavy_all.py",
                        "--modes", j["mode"],
                        "--steps", str(j["steps"]),
                        "--batch-size", str(j["batch_size"]),
                        "--lr", str(j["lr"]),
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
                        "round": round_num,
                        "finished_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    }
                    state.setdefault("target_steps", {})[j["id"]] = j["steps"]
                    if elapsed >= 5.0:
                        state.setdefault("history_sec", {})[j["id"]] = round(elapsed, 1)
                    else:
                        fast_hits += 1
                    _save_state_atomic(state)
                    print(f"<<< [DONE R{round_num}] {j['id']} verified OK in {_fmt_dur(elapsed)}", flush=True)
                else:
                    if not _verify_onnx_file(j["onnx"]):
                        _restore_backup(j["onnx"], bpath)
                    _cleanup_backup(bpath)
                    interrupted = (_INTERRUPT_COUNT > 0 or rc in (130, -2))
                    status = "interrupted" if interrupted else f"failed (rc={rc})"
                    state["jobs"][j["id"]] = {
                        "status": status,
                        "elapsed_sec": round(elapsed, 1),
                        "steps": j["steps"],
                        "round": round_num,
                    }
                    _save_state_atomic(state)
                    print(f"<<< [{status.upper()} R{round_num}] {j['id']} after {_fmt_dur(elapsed)} — existing exports intact.", flush=True)
                    if interrupted:
                        break
                    if args.loop:
                        print("  [LOOP] Continuing to next mode after brief 10s backoff...", flush=True)
                        _sleep_interruptible(10.0)

            if _INTERRUPT_COUNT > 0:
                print(f"\n[PAUSED] Safely stopped in Round {round_num}. Re-run your `./train_all` command anytime to resume. Log: {run_log_path}", flush=True)
                sys.exit(130)

            if not args.loop or not args.skip_bench_loop or args.bench_only:
                _run_verify_and_benchmark(env, log_fh, round_num)
                _print_disk_summary()

            rounds_completed_this_session += 1
            if not args.loop or args.bench_only:
                print(f"\n[COMPLETE] Pipeline finished in {_fmt_dur(time.time() - t_all)}. Log: {run_log_path}", flush=True)
                break

            if args.max_rounds > 0 and rounds_completed_this_session >= args.max_rounds:
                print(f"\n[COMPLETE] Reached --max-rounds={args.max_rounds} in {_fmt_dur(time.time() - t_all)}. Log: {run_log_path}", flush=True)
                break

            # Spin-loop guard: if almost every job completed in <5s, pause longer so we don't busy-spin the CPU/GPU
            wait_sec = args.cooldown
            if pending and fast_hits >= max(1, len(pending) // 2):
                print(f"  [WARN] {fast_hits}/{len(pending)} jobs finished in <5s. Check --heavy-steps-mode (currently '{heavy_steps_mode}'). Backing off 30s.", flush=True)
                wait_sec = max(wait_sec, 30)

            _advance_round(jobs, state)
            print(f"\n[LOOP] Round {round_num} complete. Cooling down {wait_sec}s before Round {state['round']} (Ctrl+C to stop)...", flush=True)
            _sleep_interruptible(wait_sec)


if __name__ == "__main__":
    main()
