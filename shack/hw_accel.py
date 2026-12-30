"""Cross-platform hardware acceleration, EP fallback factory & bounded thread-pool manager.

Supports x86_64, ARM64/aarch64 (Raspberry Pi, Apple Silicon, Snapdragon), ARMv7, and other
architectures across Linux, Windows, and macOS with zero mandatory extra dependencies.
"""
from __future__ import annotations

import atexit
from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass, field
import os
import platform
import re
import subprocess
import threading
import time
from typing import Any, Callable, Iterable, TypeVar

T = TypeVar("T")
R = TypeVar("R")

EP_CHOICES = ["auto", "cpu", "cuda", "rocm", "migraphx", "dml", "coreml", "openvino", "qnn", "tensorrt"]
TORCH_DEVICE_CHOICES = ["auto", "cuda", "xpu", "mps", "dml", "cpu"]
AMP_CHOICES = ["auto", "bf16", "fp16", "off"]

EP_PREF_MAP = {
    "cpu": "CPUExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "rocm": "ROCMExecutionProvider",
    "migraphx": "MIGraphXExecutionProvider",
    "dml": "DmlExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
    "openvino": "OpenVINOExecutionProvider",
    "qnn": "QNNExecutionProvider",
    "tensorrt": "TensorrtExecutionProvider",
}

# TensorRT is intentionally omitted from automatic selection because first-run engine
# builds can pause startup substantially; users can still select "tensorrt" explicitly.
AUTO_EP_ORDER = (
    "CUDAExecutionProvider",
    "ROCMExecutionProvider",
    "MIGraphXExecutionProvider",
    "DmlExecutionProvider",
    "CoreMLExecutionProvider",
    "OpenVINOExecutionProvider",
    "QNNExecutionProvider",
    "CPUExecutionProvider",
)

_CFG_LOCK = threading.Lock()
_HW_CFG: dict[str, Any] = {
    "ep": "auto",
    "gpu_id": 0,
    "intra_threads": 0,      # 0 = auto
    "inter_threads": 0,      # 0 = auto
    "worker_threads": 0,     # 0 = auto
    "allow_spin": False,     # False saves laptop/Pi power & heat
    "dedicated_dsp_thread": True,
    "async_decoders": True,
    "parallel_multi": True,
    "torch_device": "auto",
    "torch_amp": "auto",
}

_POOL_LOCK = threading.Lock()
_POOL: ThreadPoolExecutor | None = None
_POOL_WORKERS: int = 0
_LAST_ACTIVE_EP: str = "CPUExecutionProvider"


@dataclass
class HardwareProfile:
    os_name: str
    arch: str
    is_arm: bool
    is_low_power: bool
    logical_cores: int
    physical_cores: int
    ram_gb: float
    simd_flags: list[str] = field(default_factory=list)
    ort_providers: list[str] = field(default_factory=list)
    torch_device: str = "cpu"
    torch_backend: str = "unavailable"
    torch_amp_dtype: str = "off"
    recommended_intra_threads: int = 2
    recommended_workers: int = 2


def get_logical_core_count() -> int:
    try:
        if hasattr(os, "sched_getaffinity"):
            return max(1, len(os.sched_getaffinity(0)))
    except Exception:
        pass
    return max(1, int(os.cpu_count() or 1))


def get_physical_core_count(logical: int | None = None) -> int:
    logical = logical or get_logical_core_count()
    sys_name = platform.system().lower()
    if sys_name == "linux" and os.path.exists("/proc/cpuinfo"):
        try:
            pairs = set()
            phys_id = "0"
            core_id = None
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if ":" not in line:
                        if core_id is not None:
                            pairs.add((phys_id, core_id))
                            core_id = None
                        continue
                    k, v = [p.strip() for p in line.split(":", 1)]
                    if k == "physical id":
                        phys_id = v
                    elif k == "core id":
                        core_id = v
            if core_id is not None:
                pairs.add((phys_id, core_id))
            if pairs:
                return max(1, min(logical, len(pairs)))
        except Exception:
            pass
    elif sys_name == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"], text=True, stderr=subprocess.DEVNULL, timeout=1.5).strip()
            if out.isdigit():
                return max(1, int(out))
        except Exception:
            pass
    # Conservative heuristic on Windows/unknown CPUs (assume SMT if >= 4 logical x86 threads)
    arch = platform.machine().lower()
    if any(a in arch for a in ("x86_64", "amd64")) and logical >= 4:
        return max(1, logical // 2)
    return logical


def get_ram_gb() -> float:
    sys_name = platform.system().lower()
    try:
        if sys_name == "linux" and os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = float(line.split()[1])
                        return round(kb / (1024.0 * 1024.0), 1)
        elif sys_name == "darwin":
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, stderr=subprocess.DEVNULL, timeout=1.5).strip()
            if out.isdigit():
                return round(int(out) / (1024.0 ** 3), 1)
        elif sys_name == "windows":
            class _MEMSTAT(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            ms = _MEMSTAT()
            ms.dwLength = ctypes.sizeof(_MEMSTAT)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                return round(ms.ullTotalPhys / (1024.0 ** 3), 1)
    except Exception:
        pass
    return 0.0


def get_simd_flags() -> list[str]:
    sys_name = platform.system().lower()
    found: set[str] = set()
    wanted_x86 = ("avx512f", "avx512_vnni", "avx2", "avx", "fma", "sse4_2")
    wanted_arm = ("neon", "asimd", "asimddp", "asimdhp", "fp16", "sve", "sve2", "i8mm")

    if sys_name == "linux" and os.path.exists("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read().lower()
            for m in re.finditer(r"^(?:flags|features)\s*:\s*(.+)$", txt, flags=re.M):
                toks = set(m.group(1).split())
                for fl in wanted_x86 + wanted_arm:
                    if fl in toks:
                        found.add("neon" if fl == "asimd" else fl)
                break
        except Exception:
            pass
    elif sys_name == "darwin":
        arch = platform.machine().lower()
        if "arm64" in arch:
            found.add("neon")
        else:
            for key, label in (("hw.optional.avx2_0", "avx2"), ("hw.optional.avx512f", "avx512f")):
                try:
                    out = subprocess.check_output(["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL, timeout=1.0).strip()
                    if out == "1":
                        found.add(label)
                except Exception:
                    pass
    elif sys_name == "windows":
        arch = platform.machine().lower()
        if "arm" in arch or "aarch64" in arch:
            found.add("neon")
        else:
            # Best-effort probe via ctypes IsProcessorFeaturePresent
            try:
                ipf = ctypes.windll.kernel32.IsProcessorFeaturePresent
                if ipf(40):  # PF_AVX2_INSTRUCTIONS_AVAILABLE
                    found.add("avx2")
                if ipf(10):  # PF_XMMI64_INSTRUCTIONS_AVAILABLE (SSE2 baseline)
                    found.add("sse2")
            except Exception:
                pass
    return sorted(found)


def get_available_ort_providers() -> list[str]:
    try:
        import onnxruntime as ort
        return list(ort.get_available_providers())
    except Exception:
        return []


def select_torch_backend(pref: str | None = None) -> tuple[str, str, str]:
    """Return (device_str, backend_label, recommended_amp_dtype) without crashing if torch is absent."""
    pref = (pref or get_runtime_hw_config().get("torch_device", "auto")).strip().lower()
    try:
        import torch
    except Exception:
        return "cpu", "torch not installed", "off"

    def _cuda_info() -> tuple[str, str, str]:
        hip = getattr(torch.version, "hip", None)
        label = f"ROCm ({torch.cuda.get_device_name(0)})" if hip else f"CUDA ({torch.cuda.get_device_name(0)})"
        amp = "bf16" if (hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()) else "fp16"
        return "cuda", label, amp

    if pref == "cpu":
        return "cpu", "CPU", "off"
    if pref == "cuda" and torch.cuda.is_available():
        return _cuda_info()
    if pref == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu", "Intel XPU", "bf16"
    if pref == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", "Apple Metal (MPS)", "fp16"
    if pref == "dml":
        try:
            import torch_directml
            return str(torch_directml.device()), "DirectML", "off"
        except Exception:
            pass

    # Auto ranking
    if torch.cuda.is_available():
        return _cuda_info()
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu", "Intel XPU", "bf16"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", "Apple Metal (MPS)", "fp16"
    try:
        import torch_directml
        return str(torch_directml.device()), "DirectML", "off"
    except Exception:
        pass
    return "cpu", "CPU", "off"


def select_torch_device(pref: str | None = None):
    import torch
    dev_str, _, _ = select_torch_backend(pref)
    if dev_str.startswith("privateuseone"):
        import torch_directml
        return torch_directml.device()
    return torch.device(dev_str)


def resolve_amp_dtype(device_str: str, amp_pref: str | None = None) -> tuple[Any, bool]:
    """Return (torch.dtype | None, use_grad_scaler) safe for the chosen PyTorch device."""
    import torch
    pref = (amp_pref or get_runtime_hw_config().get("torch_amp", "auto")).strip().lower()
    if pref == "off" or device_str.startswith("privateuseone"):
        return None, False
    if pref == "auto":
        if device_str == "cuda":
            if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
                return torch.bfloat16, False
            return torch.float16, True
        if device_str == "xpu":
            return torch.bfloat16, False
        if device_str == "mps":
            return torch.float16, False
        return None, False
    if pref == "bf16":
        return torch.bfloat16, False
    if pref == "fp16":
        return torch.float16, (device_str == "cuda")
    return None, False


def detect_hardware(force_refresh: bool = False) -> HardwareProfile:
    global _CACHED_HW
    if not force_refresh and _CACHED_HW is not None:
        return _CACHED_HW

    os_name = platform.system() or os.name
    arch = platform.machine() or "unknown"
    is_arm = any(tok in arch.lower() for tok in ("arm", "aarch64"))
    logical = get_logical_core_count()
    physical = get_physical_core_count(logical)
    ram_gb = get_ram_gb()
    is_low_power = (is_arm and ram_gb > 0 and ram_gb <= 8.5) or physical <= 4 or "armv7" in arch.lower()
    simd = get_simd_flags()
    ort_eps = get_available_ort_providers()
    t_dev, t_backend, t_amp = select_torch_backend("auto")

    # Conservative defaults for real-time audio so DSP, GUI & decoders don't fight over threads
    if is_low_power:
        rec_intra = max(1, min(2, physical))
        rec_workers = max(1, min(2, physical))
    else:
        rec_intra = max(1, min(4, max(1, physical // 2)))
        rec_workers = max(2, min(6, max(2, physical - 1)))

    _CACHED_HW = HardwareProfile(
        os_name=os_name,
        arch=arch,
        is_arm=is_arm,
        is_low_power=is_low_power,
        logical_cores=logical,
        physical_cores=physical,
        ram_gb=ram_gb,
        simd_flags=simd,
        ort_providers=ort_eps,
        torch_device=t_dev,
        torch_backend=t_backend,
        torch_amp_dtype=t_amp,
        recommended_intra_threads=rec_intra,
        recommended_workers=rec_workers,
    )
    return _CACHED_HW


_CACHED_HW: HardwareProfile | None = None


def get_runtime_hw_config() -> dict[str, Any]:
    with _CFG_LOCK:
        return dict(_HW_CFG)


def set_runtime_hw_config(updates: dict[str, Any]):
    global _POOL, _POOL_WORKERS
    recreate_pool = False
    with _CFG_LOCK:
        old_w = int(_HW_CFG.get("worker_threads", 0) or 0)
        for k, v in updates.items():
            if k in _HW_CFG:
                _HW_CFG[k] = v
        new_w = int(_HW_CFG.get("worker_threads", 0) or 0)
        if new_w != old_w:
            recreate_pool = True

    if recreate_pool:
        shutdown_worker_pool(wait=False)


def configure_math_env_defaults(max_threads: int | None = None):
    """Avoid BLAS/OpenMP oversubscription when running audio DSP alongside worker threads."""
    hw = detect_hardware()
    cap = str(max(1, int(max_threads if max_threads else hw.recommended_intra_threads)))
    for env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(env_k, cap)


def configure_torch_threads(threads: int | None = None):
    try:
        import torch
    except Exception:
        return
    hw = detect_hardware()
    n = int(threads) if (threads and int(threads) > 0) else max(1, hw.physical_cores)
    try:
        torch.set_num_threads(n)
    except Exception:
        pass
    try:
        torch.set_num_interop_threads(max(1, min(4, n // 2)))
    except Exception:
        pass


def _has_cublas12() -> bool:
    """Return True only if cuBLAS 12 can actually be loaded by the dynamic linker."""
    import ctypes
    import glob
    import site

    if os.name == "nt":
        for name in ("cublas64_12.dll", "cublasLt64_12.dll"):
            try:
                ctypes.WinDLL(name)
                return True
            except OSError:
                pass
        return False

    try:
        ctypes.CDLL("libcublas.so.12")
        return True
    except OSError:
        pass

    # Check pip-installed nvidia/cublas/lib directories (only usable if LD_LIBRARY_PATH or preloaded)
    roots = list(site.getsitepackages()) + [site.getusersitepackages()]
    for root in roots:
        for hit in glob.glob(os.path.join(root, "nvidia", "cublas", "lib", "libcublas.so.12*")):
            try:
                ctypes.CDLL(hit, mode=ctypes.RTLD_GLOBAL)
                return True
            except OSError:
                continue
    return False


def select_stt_device() -> tuple[str, str, int]:
    """Return (device, compute_type, cpu_threads) for faster-whisper (CTranslate2)."""
    hw = detect_hardware()
    cfg = get_runtime_hw_config()
    cpu_threads = int(cfg["intra_threads"]) if int(cfg["intra_threads"] or 0) > 0 else max(1, min(4, hw.physical_cores))
    ep_pref = str(cfg.get("ep", "auto")).lower()
    if ep_pref in ("auto", "cuda", "tensorrt"):
        try:
            import ctranslate2
            if ctranslate2.get_cuda_device_count() > 0 and _has_cublas12():
                return "cuda", "int8_float16", cpu_threads
        except Exception:
            pass
    return "cpu", "int8", cpu_threads


def get_last_active_ep() -> str:
    return _LAST_ACTIVE_EP


def short_ep_name(ep: str) -> str:
    return ep.replace("ExecutionProvider", "") or "CPU"


def _build_provider_entry(ep: str, gpu_id: int = 0) -> tuple[str, dict[str, Any]]:
    if ep == "CUDAExecutionProvider":
        return ep, {
            "device_id": int(gpu_id),
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
        }
    if ep == "ROCMExecutionProvider":
        return ep, {"device_id": int(gpu_id)}
    if ep == "DmlExecutionProvider":
        return ep, {"device_id": int(gpu_id)}
    if ep == "MIGraphXExecutionProvider":
        return ep, {"device_id": int(gpu_id)}
    return ep, {}


def _candidate_eps(ep_pref: str, available: list[str]) -> list[str]:
    pref = (ep_pref or "auto").strip().lower()
    if pref != "auto":
        target = EP_PREF_MAP.get(pref, pref)
        cands = [e for e in (target, "CPUExecutionProvider") if e in available]
        return cands if cands else ["CPUExecutionProvider"]
    cands = [e for e in AUTO_EP_ORDER if e in available]
    if "CPUExecutionProvider" not in cands:
        cands.append("CPUExecutionProvider")
    return cands


def _make_ort_session_for_ep(
    model_path: str,
    ep: str,
    intra_threads: int,
    inter_threads: int,
    allow_spin: bool,
    gpu_id: int,
    with_options: bool = True,
):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = max(1, int(intra_threads))
    so.inter_op_num_threads = max(1, int(inter_threads))

    if ep == "DmlExecutionProvider":
        # DirectML requires sequential execution & disabled memory pattern to avoid crashes
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    else:
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL if inter_threads <= 1 else ort.ExecutionMode.ORT_PARALLEL

    if ep == "CPUExecutionProvider" and not allow_spin:
        try:
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")
            so.add_session_config_entry("session.inter_op.allow_spinning", "0")
        except Exception:
            pass

    if ep == "CPUExecutionProvider":
        providers = ["CPUExecutionProvider"]
    elif with_options:
        ep_name, opts = _build_provider_entry(ep, gpu_id=gpu_id)
        providers = [(ep_name, opts), "CPUExecutionProvider"] if opts else [ep_name, "CPUExecutionProvider"]
    else:
        providers = [ep, "CPUExecutionProvider"]

    return ort.InferenceSession(model_path, sess_options=so, providers=providers)


def create_accelerated_ort_session(
    model_path: str,
    ep_pref: str | None = None,
    intra_threads: int | None = None,
    inter_threads: int | None = None,
    allow_spin: bool | None = None,
    gpu_id: int | None = None,
):
    """Create an ONNX Runtime session using the best working EP, returning (session, active_ep)."""
    global _LAST_ACTIVE_EP
    import onnxruntime as ort

    hw = detect_hardware()
    cfg = get_runtime_hw_config()
    eff_pref = ep_pref if ep_pref is not None else str(cfg.get("ep", "auto"))
    eff_gpu = int(gpu_id if gpu_id is not None else cfg.get("gpu_id", 0))
    cfg_intra = int(intra_threads if intra_threads is not None else cfg.get("intra_threads", 0) or 0)
    cfg_inter = int(inter_threads if inter_threads is not None else cfg.get("inter_threads", 0) or 0)
    eff_intra = cfg_intra if cfg_intra > 0 else hw.recommended_intra_threads
    eff_inter = cfg_inter if cfg_inter > 0 else 1
    eff_spin = bool(allow_spin if allow_spin is not None else cfg.get("allow_spin", False))

    available = list(ort.get_available_providers())
    candidates = _candidate_eps(eff_pref, available)
    last_err: Exception | None = None

    for ep in candidates:
        for try_opts in ((True, False) if ep != "CPUExecutionProvider" else (False,)):
            try:
                sess = _make_ort_session_for_ep(
                    model_path, ep, eff_intra, eff_inter, eff_spin, eff_gpu, with_options=try_opts
                )
                active_list = sess.get_providers()
                active_ep = active_list[0] if active_list else ep
                _LAST_ACTIVE_EP = active_ep
                return sess, active_ep
            except Exception as e:
                last_err = e
                continue

    if last_err is not None:
        raise last_err
    raise RuntimeError(f"Could not create ONNX Runtime session for {model_path}")


def _dummy_shape_for_input(inp) -> list[int]:
    name = (inp.name or "").lower()
    shape = []
    for idx, dim in enumerate(inp.shape):
        if isinstance(dim, int) and dim > 0:
            shape.append(dim)
        elif idx == 0:
            shape.append(1)
        elif "frame" in name or (idx == 3 and "spec_ri" in name):
            shape.append(24)
        elif "sample" in name or "time" in name or "wav" in name or "iq" in name:
            shape.append(2048)
        else:
            shape.append(128)
    return shape


def benchmark_ort_providers(model_path: str, warmup: int = 3, runs: int = 12) -> list[dict[str, Any]]:
    """Micro-benchmark every available ONNX Runtime EP against model_path."""
    import numpy as np
    import onnxruntime as ort

    hw = detect_hardware()
    cfg = get_runtime_hw_config()
    eff_intra = int(cfg.get("intra_threads", 0) or 0) or hw.recommended_intra_threads
    eff_spin = bool(cfg.get("allow_spin", False))
    eff_gpu = int(cfg.get("gpu_id", 0))
    results: list[dict[str, Any]] = []

    for ep in ort.get_available_providers():
        try:
            sess = _make_ort_session_for_ep(model_path, ep, eff_intra, 1, eff_spin, eff_gpu, with_options=True)
            active = sess.get_providers()[0]
            if ep != "CPUExecutionProvider" and active != ep:
                results.append({"ep": ep, "active": active, "ok": False, "avg_ms": 9999.0, "p95_ms": 9999.0, "error": "fell back to CPU"})
                continue
            feeds = {}
            for inp in sess.get_inputs():
                dt = np.float32 if "float" in (inp.type or "float") else np.int64
                feeds[inp.name] = np.zeros(_dummy_shape_for_input(inp), dtype=dt)
            for _ in range(warmup):
                sess.run(None, feeds)
            times = []
            for _ in range(runs):
                t0 = time.perf_counter()
                sess.run(None, feeds)
                times.append((time.perf_counter() - t0) * 1000.0)
            arr = np.array(times, dtype=np.float64)
            results.append({
                "ep": ep,
                "active": active,
                "ok": True,
                "avg_ms": round(float(arr.mean()), 2),
                "p95_ms": round(float(np.percentile(arr, 95)), 2),
                "error": "",
            })
        except Exception as e:
            results.append({"ep": ep, "active": "", "ok": False, "avg_ms": 9999.0, "p95_ms": 9999.0, "error": str(e)[:80]})

    results.sort(key=lambda r: (0 if r["ok"] else 1, r["avg_ms"]))
    return results


def get_worker_pool() -> ThreadPoolExecutor:
    """Return the shared bounded ThreadPoolExecutor sized to current hardware settings."""
    global _POOL, _POOL_WORKERS
    hw = detect_hardware()
    cfg_w = int(get_runtime_hw_config().get("worker_threads", 0) or 0)
    want = cfg_w if cfg_w > 0 else hw.recommended_workers
    with _POOL_LOCK:
        if _POOL is None or _POOL_WORKERS != want:
            old = _POOL
            _POOL = ThreadPoolExecutor(max_workers=want, thread_name_prefix="mlradio")
            _POOL_WORKERS = want
            if old is not None:
                old.shutdown(wait=False)
        return _POOL


def submit_bg(fn: Callable[..., R], *args, **kwargs):
    """Submit a background job safely; returns None if the interpreter/pool is shutting down."""
    try:
        return get_worker_pool().submit(fn, *args, **kwargs)
    except RuntimeError:
        return None


def parallel_map(fn: Callable[[T], R], items: Iterable[T], min_parallel: int = 3) -> list[R]:
    """Map fn over items in parallel only when len(items) justifies thread handoff."""
    seq = list(items)
    if not seq:
        return []
    if not get_runtime_hw_config().get("parallel_multi", True) or len(seq) < min_parallel:
        return [fn(x) for x in seq]
    try:
        return list(get_worker_pool().map(fn, seq))
    except RuntimeError:
        return [fn(x) for x in seq]


def shutdown_worker_pool(wait: bool = False):
    global _POOL
    with _POOL_LOCK:
        pool = _POOL
        _POOL = None
    if pool is not None:
        try:
            pool.shutdown(wait=wait, cancel_futures=not wait)
        except TypeError:
            pool.shutdown(wait=wait)


atexit.register(shutdown_worker_pool, False)


def format_hw_summary(hw: HardwareProfile | None = None) -> str:
    hw = hw or detect_hardware()
    simd_s = ", ".join(hw.simd_flags) if hw.simd_flags else "generic"
    eps = ", ".join(short_ep_name(e) for e in hw.ort_providers) or "none"
    ram_s = f"{hw.ram_gb:.1f} GB" if hw.ram_gb > 0 else "unknown"
    return (
        f"OS: {hw.os_name} | Arch: {hw.arch} | Cores: {hw.physical_cores} phys / {hw.logical_cores} log | "
        f"RAM: {ram_s} | SIMD: {simd_s}\n"
        f"ONNX EPs: {eps} | PyTorch: {hw.torch_backend} (AMP: {hw.torch_amp_dtype}) | "
        f"Auto Threads: {hw.recommended_intra_threads} intra / {hw.recommended_workers} workers"
    )
