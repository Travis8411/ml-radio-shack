import ctypes
import glob
import os
import shutil
import subprocess
import sys

IS_WINDOWS = sys.platform.startswith("win")
IS_LINUX = sys.platform.startswith("linux")

PERF_PROFILES = {
    "ECO (Low CPU / Battery)":    {"wf_fps": 10, "osc_fps": 10, "ort_threads": 2, "pool_workers": 1},
    "Balanced (Recommended)":     {"wf_fps": 16, "osc_fps": 16, "ort_threads": 0, "pool_workers": 0},
    "Turbo (Max Cores / Smooth)": {"wf_fps": 28, "osc_fps": 28, "ort_threads": 8, "pool_workers": 0},
}


def configure_dpi():
    """Enable crisp per-monitor HiDPI scaling on Windows without affecting Linux."""
    if IS_WINDOWS:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass


def ui_font(size: int = 9, bold: bool = False) -> tuple:
    fam = "Segoe UI" if IS_WINDOWS else "TkDefaultFont"
    return (fam, size, "bold") if bold else (fam, size)


def mono_font(size: int = 9, bold: bool = False) -> tuple:
    fam = "Consolas" if IS_WINDOWS else "Monospace"
    return (fam, size, "bold") if bold else (fam, size)


def subprocess_kwargs() -> dict:
    """Prevent flashing black console windows when spawning helper EXEs on Windows."""
    if IS_WINDOWS and hasattr(subprocess, "CREATE_NO_WINDOW"):
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}


def resolve_threads(configured: int = 0) -> int:
    if configured and configured > 0:
        return int(configured)
    cnt = os.cpu_count() or 4
    return max(1, min(8, cnt // 2 if cnt >= 4 else cnt))


def get_ort_providers(pref: str = "auto") -> list[str]:
    """Return validated ONNX Runtime execution providers (zero warnings on Linux & Windows)."""
    try:
        import onnxruntime as ort
        avail = set(ort.get_available_providers())
    except Exception:
        return ["CPUExecutionProvider"]

    p = (pref or "auto").strip().lower()
    ordered: list[str] = []
    if p == "cpu":
        return ["CPUExecutionProvider"]
    if p == "cuda" and "CUDAExecutionProvider" in avail:
        ordered.append("CUDAExecutionProvider")
    elif p == "directml" and "DmlExecutionProvider" in avail:
        ordered.append("DmlExecutionProvider")
    elif p == "openvino" and "OpenVINOExecutionProvider" in avail:
        ordered.append("OpenVINOExecutionProvider")
    elif p == "rocm" and "ROCMExecutionProvider" in avail:
        ordered.append("ROCMExecutionProvider")
    elif p == "auto":
        for cand in (
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "ROCMExecutionProvider",
            "OpenVINOExecutionProvider",
        ):
            if cand in avail:
                ordered.append(cand)

    if "CPUExecutionProvider" in avail or not ordered:
        ordered.append("CPUExecutionProvider")
    return ordered


def list_ort_provider_choices() -> list[str]:
    """Human-friendly list of hardware acceleration options for Settings."""
    choices = ["auto", "cpu"]
    try:
        import onnxruntime as ort
        avail = set(ort.get_available_providers())
        mapping = [
            ("CUDAExecutionProvider", "cuda"),
            ("DmlExecutionProvider", "directml"),
            ("ROCMExecutionProvider", "rocm"),
            ("OpenVINOExecutionProvider", "openvino"),
        ]
        for ep, label in mapping:
            if ep in avail:
                choices.append(label)
    except Exception:
        pass
    return choices


def list_serial_ports_xplat() -> list[str]:
    """Discover serial CAT/rotor ports on Linux (/dev/tty*) and Windows (COM*)."""
    ports: list[str] = []
    if IS_WINDOWS:
        # 1. pyserial if available (best descriptions & USB detection)
        try:
            from serial.tools import list_ports
            for p in sorted(list_ports.comports(), key=lambda x: x.device):
                ports.append(p.device)
        except Exception:
            pass
        # 2. Zero-dependency Windows Registry fallback
        if not ports:
            try:
                import winreg
                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DEVICEMAP\SERIALCOMM") as key:
                    i = 0
                    while True:
                        try:
                            _, val, _ = winreg.EnumValue(key, i)
                            if val and str(val) not in ports:
                                ports.append(str(val))
                            i += 1
                        except OSError:
                            break
                ports.sort(key=lambda s: int(s[3:]) if s.upper().startswith("COM") and s[3:].isdigit() else 999)
            except Exception:
                pass
        return ports if ports else ["COM1", "COM3", "COM4"]

    for pat in ("/dev/serial/by-id/*", "/dev/ttyUSB*", "/dev/ttyACM*", "/dev/rfcomm*"):
        ports.extend(sorted(glob.glob(pat)))
    return ports if ports else ["/dev/ttyUSB0", "/dev/ttyACM0"]


def find_executable(name: str, extra_win_globs: tuple[str, ...] = ()) -> str | None:
    """Locate Hamlib/WSJT-X binaries across PATH and common Windows install directories."""
    exe = shutil.which(name)
    if exe:
        return exe
    if IS_WINDOWS:
        target = name if name.lower().endswith(".exe") else f"{name}.exe"
        exe = shutil.which(target)
        if exe:
            return exe
        default_globs = (
            r"C:\Program Files\hamlib*\bin",
            r"C:\Program Files (x86)\hamlib*\bin",
            r"C:\hamlib*\bin",
            r"C:\WSJT\wsjtx\bin",
            r"C:\Program Files\WSJT\wsjtx\bin",
            r"C:\Program Files\WSJT\bin",
        )
        for pat in default_globs + extra_win_globs:
            for d in sorted(glob.glob(pat), reverse=True):
                cand = os.path.join(d, target)
                if os.path.isfile(cand):
                    return cand
    return None
