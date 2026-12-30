# Copyright (C) 2026 Travis Rodriguez
# SPDX-License-Identifier: GPL-3.0-or-later
import argparse
import os
import shutil
import sys
import tkinter as tk
from shack import __version__


def _bundle_dir() -> str:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return sys._MEIPASS
    return os.path.dirname(os.path.abspath(__file__))


def _default_data_dir() -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def _prepare_workspace(data_dir: str):
    """Ensure writable external folders exist beside the executable so models & images stay updatable."""
    os.makedirs(data_dir, exist_ok=True)
    for sub in (
        "exports/light",
        "exports/heavy",
        "exports/custom",
        "sstv_images",
        "sstv_templates",
        "captures",
        "recordings",
        "training_captures",
    ):
        os.makedirs(os.path.join(data_dir, sub), exist_ok=True)

    # Seed USER_MANUAL.md from internal bundle if missing in a fresh folder
    bdir = _bundle_dir()
    dst_man = os.path.join(data_dir, "USER_MANUAL.md")
    src_man = os.path.join(bdir, "USER_MANUAL.md")
    if not os.path.exists(dst_man) and os.path.exists(src_man):
        try:
            shutil.copy2(src_man, dst_man)
        except Exception:
            pass

    os.chdir(data_dir)
    os.environ["ML_RADIO_DATA_DIR"] = data_dir


def main():
    parser = argparse.ArgumentParser(
        prog="ml-radio-shack",
        description="ML Radio Shack Console — Unified Standalone Executable",
        add_help=True,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--console", action="store_true", help="Launch full Shack Console GUI (default)")
    mode_grp.add_argument("--compact", action="store_true", help="Launch compact PipeWire prefilter GUI")
    mode_grp.add_argument("--cli", action="store_true", help="Run headless CLI prefilter (pass remaining flags to CLI)")
    parser.add_argument(
        "--data-dir",
        default="",
        help="External writable folder for exports/, sstv_images/, logs & config (default: executable folder)",
    )
    parser.add_argument(
        "--repo-dir",
        default="",
        help="Optional path to source repo for in-app ML Studio training scripts",
    )

    args, remainder = parser.parse_known_args()
    if args.repo_dir:
        os.environ["ML_RADIO_REPO"] = os.path.abspath(args.repo_dir)

    data_dir = os.path.abspath(args.data_dir) if args.data_dir else _default_data_dir()
    _prepare_workspace(data_dir)

    if args.cli:
        import cli_prefilter
        sys.argv = [sys.argv[0]] + remainder
        cli_prefilter.main()
        return

    if args.compact:
        import live_prefilter_gui
        if hasattr(live_prefilter_gui, "main"):
            live_prefilter_gui.main()
        else:
            root = tk.Tk()
            live_prefilter_gui.LivePrefilterGUI(root)
            root.mainloop()
        return

    import shack_console_gui
    root = tk.Tk()
    shack_console_gui.ShackConsoleGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
