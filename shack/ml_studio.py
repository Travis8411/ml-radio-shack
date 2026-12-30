from shack.hw_accel import parallel_map, get_runtime_hw_config, format_hw_summary
import glob
import os
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import ttk, scrolledtext, filedialog, messagebox
import onnxruntime as ort

from common.profiles import PROFILES
from shack.theme import PALETTE

TRAINABLE_MODES = [
    "hell", "ifk", "mfsk16", "olivia", "pkt9600", "mode_classifier",
    "ssb_voice", "cw", "rtty", "hf300", "vhf1200", "sstv", "wefax",
]


class MLStudioWindow:
    """In-software ML Model Manager, Trainer, Quantizer, Benchmark & OTA Dataset Studio."""

    def __init__(self, parent_gui):
        self.gui = parent_gui
        self.win = tk.Toplevel(parent_gui.root)
        self.win.title("ML Studio — Model Manager • Live Trainer • INT8 Quantizer • Benchmarks")
        self.win.geometry("1040x680")
        self.win.configure(bg=PALETTE["bg"])

        self._proc: subprocess.Popen | None = None
        self.win.protocol("WM_DELETE_WINDOW", self._on_close)

        nb = ttk.Notebook(self.win)
        nb.pack(fill="both", expand=True, padx=8, pady=8)

        self._build_models_tab(nb)
        self._build_trainer_tab(nb)
        self._build_bench_data_tab(nb)
        self._refresh_models()
        self._refresh_dataset()

    def _on_close(self):
        if self._proc is not None and self._proc.poll() is None:
            if not messagebox.askyesno("Training Active", "A training/benchmark job is running. Terminate it and close?", parent=self.win):
                return
            self._stop_proc()
        self.win.destroy()

    def _stop_proc(self):
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except Exception:
                pass

    # --- TAB 1: MODEL INVENTORY, CUSTOM OVERRIDE & INT8 QUANTIZER ---

    def _build_models_tab(self, nb: ttk.Notebook):
        tab = ttk.Frame(nb, style="Card.TFrame", padding=8)
        nb.add(tab, text="Models & Quantization")

        top = ttk.Frame(tab, style="Card.TFrame")
        top.pack(fill="x", pady=(0, 6))
        ttk.Button(top, text="Refresh", command=self._refresh_models).pack(side="left", padx=2)
        ttk.Button(top, text="Verify All ONNX", style="Sage.TButton", command=self._verify_all).pack(side="left", padx=2)
        ttk.Button(top, text="Quantize Selected -> INT8", style="Accent.TButton", command=self._quantize_selected).pack(side="left", padx=4)
        ttk.Button(top, text="Import .onnx...", style="Accent.TButton", command=self._import_onnx_model).pack(side="left", padx=3)
        ttk.Button(top, text="Reload Live Sessions", command=self._reload_sessions).pack(side="left", padx=2)
        ttk.Button(top, text="Delete Selected", style="Danger.TButton", command=self._delete_selected).pack(side="right", padx=2)

        cols = ("tier", "file", "mb", "inputs", "status")
        self.mod_tree = ttk.Treeview(tab, columns=cols, show="headings", height=15)
        for c, txt, w in [("tier", "Tier", 70), ("file", "ONNX Filename", 260), ("mb", "Size MB", 75), ("inputs", "Input Signature", 280), ("status", "Status", 95)]:
            self.mod_tree.heading(c, text=txt)
            self.mod_tree.column(c, width=w, anchor="w" if c in ("file", "inputs") else "center")
        self.mod_tree.pack(fill="both", expand=True, pady=(0, 8))

        # Custom Model Override bar (live A/B testing of any .onnx file)
        ov = ttk.LabelFrame(tab, text="LIVE CUSTOM MODEL OVERRIDE (A/B Test Any .onnx on Active Profile)")
        ov.pack(fill="x", pady=(0, 4))
        row = ttk.Frame(ov, style="Card.TFrame", padding=6)
        row.pack(fill="x")
        self.ov_prof_var = tk.StringVar(value=list(PROFILES.keys())[0])
        ttk.Label(row, text="Profile:", style="Muted.TLabel").pack(side="left")
        ttk.Combobox(row, textvariable=self.ov_prof_var, values=list(PROFILES.keys()), state="readonly", width=26).pack(side="left", padx=4)
        ttk.Button(row, text="Bind Selected Model", style="Accent.TButton", command=self._bind_selected_override).pack(side="left", padx=3)
        ttk.Button(row, text="Pick External .onnx...", command=self._pick_external_override).pack(side="left", padx=3)
        ttk.Button(row, text="Clear Override", command=self._clear_override).pack(side="left", padx=3)
        self.ov_status = ttk.Label(row, text="No custom overrides active.", style="Muted.TLabel")
        self.ov_status.pack(side="right", padx=4)

    def _refresh_models(self):
        for i in self.mod_tree.get_children():
            self.mod_tree.delete(i)
        self._model_paths: dict[str, str] = {}
        os.makedirs("exports/custom", exist_ok=True)
        items = []
        for tier in ("light", "heavy", "custom"):
            for path in sorted(glob.glob(f"exports/{tier}/*.onnx")):
                items.append((tier, path))

        def _probe(entry):
            tier, path = entry
            sz = os.path.getsize(path)
            dp = path + ".data"
            if os.path.exists(dp):
                sz += os.path.getsize(dp)
            mb = f"{sz / (1024 * 1024):.2f}"
            try:
                sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
                ins = ", ".join(f"{i.name}{i.shape}" for i in sess.get_inputs())
                st = "OK"
            except Exception as e:
                ins = str(e)[:48]
                st = "FAIL"
            return tier, path, mb, ins, st

        for tier, path, mb, ins, st in parallel_map(_probe, items, min_parallel=2):
            iid = self.mod_tree.insert("", "end", values=(tier, os.path.basename(path), mb, ins, st))
            self._model_paths[iid] = path

    def _selected_model_path(self) -> str | None:
        sel = self.mod_tree.selection()
        return self._model_paths.get(sel[0]) if sel else None

    def _verify_all(self):
        self._refresh_models()
        fails = sum(1 for i in self.mod_tree.get_children() if self.mod_tree.item(i, "values")[4] != "OK")
        total = len(self.mod_tree.get_children())
        messagebox.showinfo("ONNX Verification", f"Checked {total} model(s): {total - fails} OK, {fails} failed.", parent=self.win)

    def _quantize_selected(self):
        src_path = self._selected_model_path()
        if not src_path:
            messagebox.showwarning("Select Model", "Select an ONNX model from the table first.", parent=self.win)
            return
        try:
            from onnxruntime.quantization import quantize_dynamic, QuantType
        except Exception as e:
            messagebox.showerror("Quantizer Unavailable", f"onnxruntime.quantization not available: {e}", parent=self.win)
            return
        os.makedirs("exports/custom", exist_ok=True)
        stem = os.path.splitext(os.path.basename(src_path))[0]
        dst = os.path.join("exports", "custom", f"{stem}_int8.onnx")

        def _work():
            try:
                quantize_dynamic(src_path, dst, weight_type=QuantType.QInt8)
                self.win.after(0, lambda: (self._refresh_models(), messagebox.showinfo("Quantization Done", f"Saved INT8 model:\n{dst}", parent=self.win)))
            except Exception as exc:
                self.win.after(0, lambda: messagebox.showerror("Quantization Error", str(exc), parent=self.win))

        threading.Thread(target=_work, daemon=True).start()

    def _import_onnx_model(self):
        paths = filedialog.askopenfilenames(
            title="Import ONNX Model(s) into Active Tier",
            filetypes=[("ONNX Models", "*.onnx")],
            parent=self.win,
        )
        if not paths:
            return
        tier = self.gui.tier_var.get() if hasattr(self.gui, "tier_var") else "heavy"
        if tier not in ("light", "heavy", "custom"):
            tier = "custom"
        dest_dir = os.path.join("exports", tier)
        os.makedirs(dest_dir, exist_ok=True)
        imported = 0
        for src in paths:
            try:
                ort.InferenceSession(src, providers=["CPUExecutionProvider"])
                dst = os.path.join(dest_dir, os.path.basename(src))
                shutil.copy2(src, dst)
                if os.path.exists(src + ".data"):
                    shutil.copy2(src + ".data", dst + ".data")
                elif os.path.exists(dst + ".data"):
                    os.remove(dst + ".data")
                imported += 1
            except Exception as e:
                messagebox.showerror("Invalid ONNX", f"Skipped {os.path.basename(src)}:\n{e}", parent=self.win)
        if imported:
            self._reload_sessions()
            self._refresh_models()
            messagebox.showinfo("Models Imported", f"Imported {imported} model(s) into {dest_dir}/ and reloaded sessions.", parent=self.win)

    def _resolve_external_trainer(self, script_name: str) -> tuple[str, str, str] | None:
        """Resolve (python_executable, script_path, repo_dir) cleanly whether unfrozen or PyInstaller-frozen."""
        if not getattr(sys, "frozen", False):
            return sys.executable, script_name, os.getcwd()

        # Locate external Python interpreter with PyTorch
        py_candidates = [
            os.environ.get("ML_RADIO_PYTHON", ""),
            os.path.expanduser("~/Projects/ml-sstv/.venv/bin/python3"),
            os.path.expanduser("~/Projects/ml-sstv/.venv/Scripts/python.exe"),
            os.path.expanduser("~/Projects/ML-radio-prefilter-heavy/.venv/Scripts/python.exe"),
            os.path.expanduser("~/Projects/ML-radio-prefilter-heavy/.venv/bin/python3"),
            os.path.abspath(os.path.join(os.getcwd(), "..", ".venv", "bin", "python3")),
            shutil.which("python3") or "",
        ]
        py_exe = next((p for p in py_candidates if p and os.path.isfile(p)), None)

        # Locate repo containing training scripts
        repo_candidates = [
            os.environ.get("ML_RADIO_REPO", ""),
            os.getcwd(),
            os.path.abspath(os.path.join(os.getcwd(), "..")),
            os.path.expanduser("~/Projects/ML-radio-prefilter-heavy"),
        ]
        repo_dir = next((d for d in repo_candidates if d and os.path.isfile(os.path.join(d, script_name))), None)
        if not py_exe or not repo_dir:
            messagebox.showwarning(
                "External Trainer Needed",
                f"To run {script_name} from the standalone executable, keep the source repo accessible or launch with --repo-dir <path>.\n"
                "You can still import, quantize, verify, and hot-swap .onnx models directly without PyTorch!",
                parent=self.win,
            )
            return None
        return py_exe, os.path.join(repo_dir, script_name), repo_dir

    def _reload_sessions(self):
        self.gui.sessions.clear()
        self.gui.session_tiers.clear()
        self.gui.status_var.set("Cleared ONNX session cache — next audio chunk will load fresh weights.")

    def _delete_selected(self):
        path = self._selected_model_path()
        if not path:
            return
        if not messagebox.askyesno("Delete Model", f"Delete {path}?", parent=self.win):
            return
        try:
            os.remove(path)
            if os.path.exists(path + ".data"):
                os.remove(path + ".data")
            self._reload_sessions()
            self._refresh_models()
        except Exception as e:
            messagebox.showerror("Delete Failed", str(e), parent=self.win)

    def _bind_selected_override(self):
        path = self._selected_model_path()
        if not path:
            return
        prof = self.ov_prof_var.get()
        self.gui.custom_model_overrides[prof] = path
        self._reload_sessions()
        self.ov_status.config(text=f"{prof} -> {os.path.basename(path)}")

    def _pick_external_override(self):
        path = filedialog.askopenfilename(title="Select Custom ONNX Model", filetypes=[("ONNX Models", "*.onnx")], parent=self.win)
        if path:
            prof = self.ov_prof_var.get()
            self.gui.custom_model_overrides[prof] = path
            self._reload_sessions()
            self.ov_status.config(text=f"{prof} -> {os.path.basename(path)}")

    def _clear_override(self):
        prof = self.ov_prof_var.get()
        self.gui.custom_model_overrides.pop(prof, None)
        self._reload_sessions()
        self.ov_status.config(text=f"Cleared override for {prof}")

    # --- TAB 2: IN-APP MODEL TRAINER ---

    def _build_trainer_tab(self, nb: ttk.Notebook):
        tab = ttk.Frame(nb, style="Card.TFrame", padding=8)
        nb.add(tab, text="Train Models")

        sel_lf = ttk.LabelFrame(tab, text="SELECT TARGET MODES TO TRAIN")
        sel_lf.pack(fill="x", pady=(0, 6))
        grid = ttk.Frame(sel_lf, style="Card.TFrame", padding=6)
        grid.pack(fill="x")
        self.mode_vars: dict[str, tk.BooleanVar] = {}
        for idx, m in enumerate(TRAINABLE_MODES):
            v = tk.BooleanVar(value=(m in ("hell", "ifk", "mfsk16", "olivia", "pkt9600", "mode_classifier")))
            self.mode_vars[m] = v
            ttk.Checkbutton(grid, text=m, variable=v).grid(row=idx // 7, column=idx % 7, sticky="w", padx=6, pady=2)

        presets = ttk.Frame(sel_lf, style="Card.TFrame", padding=(6, 0, 6, 6))
        presets.pack(fill="x")
        ttk.Button(presets, text="Select All (13)", command=lambda: [v.set(True) for v in self.mode_vars.values()]).pack(side="left", padx=2)
        ttk.Button(presets, text="Clear All", command=lambda: [v.set(False) for v in self.mode_vars.values()]).pack(side="left", padx=2)
        ttk.Button(presets, text="New Modes Only", command=lambda: [v.set(k in ("ft8_js8", "ft4_ft2", "hell", "wspr", "msk144", "mode_classifier")) for k, v in self.mode_vars.items()]).pack(side="left", padx=2)

        cfg = ttk.Frame(tab, style="Card.TFrame")
        cfg.pack(fill="x", pady=(0, 6))
        self.train_tier_var = tk.StringVar(value="heavy")
        self.steps_var = tk.StringVar(value="4000")
        self.bs_var = tk.StringVar(value="4")
        self.lr_var = tk.StringVar(value="3e-4")
        self.resume_var = tk.BooleanVar(value=True)
        self.quant_var = tk.BooleanVar(value=False)

        ttk.Label(cfg, text="Tier:", style="Muted.TLabel").pack(side="left")
        ttk.Combobox(cfg, textvariable=self.train_tier_var, values=["heavy", "light"], state="readonly", width=7).pack(side="left", padx=(2, 8))
        ttk.Label(cfg, text="Steps:", style="Muted.TLabel").pack(side="left")
        ttk.Entry(cfg, textvariable=self.steps_var, width=7).pack(side="left", padx=(2, 8))
        ttk.Label(cfg, text="Batch Size:", style="Muted.TLabel").pack(side="left")
        ttk.Entry(cfg, textvariable=self.bs_var, width=4).pack(side="left", padx=(2, 8))
        ttk.Label(cfg, text="LR:", style="Muted.TLabel").pack(side="left")
        ttk.Entry(cfg, textvariable=self.lr_var, width=7).pack(side="left", padx=(2, 8))
        ttk.Checkbutton(cfg, text="Resume", variable=self.resume_var).pack(side="left", padx=3)
        ttk.Checkbutton(cfg, text="INT8 (Light)", variable=self.quant_var).pack(side="left", padx=3)

        self.train_btn = ttk.Button(cfg, text="Start Training", style="Sage.TButton", command=self._start_training)
        self.train_btn.pack(side="right", padx=3)
        ttk.Button(cfg, text="Stop", style="Danger.TButton", command=self._stop_proc).pack(side="right", padx=3)

        self.train_log = scrolledtext.ScrolledText(tab, height=18, bg=PALETTE["input"], fg="#9ae6b4", font=("Monospace", 9), relief="flat")
        self.train_log.pack(fill="both", expand=True)

    def _run_subprocess(self, cmd: list[str], log_widget: scrolledtext.ScrolledText, on_done=None):
        if self._proc is not None and self._proc.poll() is None:
            messagebox.showwarning("Job Running", "Stop the current job before starting another.", parent=self.win)
            return
        env = os.environ.copy()
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        extra_pp = os.path.dirname(os.path.abspath(cmd[2])) if len(cmd) >= 3 and os.path.isfile(cmd[2]) else "."
        env["PYTHONPATH"] = f"{extra_pp}{os.pathsep}."
        log_widget.insert(tk.END, f"\n$ {' '.join(cmd)}\n")
        log_widget.see(tk.END)

        def _worker():
            try:
                self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, bufsize=1)
                assert self._proc.stdout is not None
                for line in self._proc.stdout:
                    self.win.after(0, lambda ln=line: (log_widget.insert(tk.END, ln), log_widget.see(tk.END)))
                rc = self._proc.wait()
                self.win.after(0, lambda: (log_widget.insert(tk.END, f"\n[DONE] Exit code {rc}\n"), log_widget.see(tk.END)))
                if on_done:
                    self.win.after(0, on_done)
            except Exception as e:
                self.win.after(0, lambda: log_widget.insert(tk.END, f"\n[ERROR] {e}\n"))

        threading.Thread(target=_worker, daemon=True).start()

    def _start_training(self):
        chosen = [m for m, v in self.mode_vars.items() if v.get()]
        if not chosen:
            messagebox.showwarning("No Modes Selected", "Check at least one mode to train.", parent=self.win)
            return
        if self.train_tier_var.get() == "light":
            resolved = self._resolve_external_trainer("train_light_all.py")
            if not resolved:
                return
            py_exe, script_path, _ = resolved
            light_ok = [m for m in chosen if m not in ("sstv", "wefax")]
            cmd = [
                py_exe, "-u", script_path,
                "--modes", *light_ok,
                "--steps", self.steps_var.get().strip() or "1500",
                "--batch-size", self.bs_var.get().strip() or "8",
                "--lr", self.lr_var.get().strip() or "1e-3",
            ]
            if self.resume_var.get():
                cmd.append("--resume")
            if self.quant_var.get():
                cmd.append("--quantize")
            hwc = get_runtime_hw_config()
            cmd += ["--device", str(hwc.get("torch_device", "auto")), "--amp", str(hwc.get("torch_amp", "auto"))]
        else:
            resolved = self._resolve_external_trainer("train_heavy_all.py")
            if not resolved:
                return
            py_exe, script_path, _ = resolved
            cmd = [
                py_exe, "-u", script_path,
                "--modes", *chosen,
                "--steps", self.steps_var.get().strip() or "100",
                "--batch-size", self.bs_var.get().strip() or "4",
                "--lr", self.lr_var.get().strip() or "3e-4",
            ]
            if self.resume_var.get():
                cmd.append("--resume")
        self._run_subprocess(cmd, self.train_log, on_done=lambda: (self._refresh_models(), self._reload_sessions()))

    # --- TAB 3: BENCHMARKS & OTA TRAINING CAPTURES ---

    def _build_bench_data_tab(self, nb: ttk.Notebook):
        tab = ttk.Frame(nb, style="Card.TFrame", padding=8)
        nb.add(tab, text="Benchmarks & OTA Dataset")

        top = ttk.Frame(tab, style="Card.TFrame")
        top.pack(fill="x", pady=(0, 6))
        ttk.Button(top, text="Run Light vs Heavy Benchmark", style="Accent.TButton", command=self._run_bench).pack(side="left", padx=2)
        ttk.Button(top, text="Refresh OTA Captures", command=self._refresh_dataset).pack(side="left", padx=4)
        ttk.Button(top, text="Stop", style="Danger.TButton", command=self._stop_proc).pack(side="right", padx=2)

        split = ttk.PanedWindow(tab, orient="horizontal")
        split.pack(fill="both", expand=True)

        lf_d = ttk.LabelFrame(split, text="CAPTURED OTA TRAINING CLIPS (training_captures/)")
        self.data_tree = ttk.Treeview(lf_d, columns=("mode", "clips", "mb"), show="headings", height=14)
        for c, txt, w in [("mode", "Mode Folder", 130), ("clips", "Raw Clips", 75), ("mb", "Size MB", 75)]:
            self.data_tree.heading(c, text=txt)
            self.data_tree.column(c, width=w, anchor="center")
        self.data_tree.pack(fill="both", expand=True, padx=4, pady=4)
        split.add(lf_d, weight=1)

        lf_b = ttk.LabelFrame(split, text="BENCHMARK OUTPUT")
        self.bench_log = scrolledtext.ScrolledText(lf_b, height=14, bg=PALETTE["input"], fg=PALETTE["fg"], font=("Monospace", 9), relief="flat")
        self.bench_log.pack(fill="both", expand=True, padx=4, pady=4)
        split.add(lf_b, weight=2)

    def _run_bench(self):
        resolved = self._resolve_external_trainer("benchmark_heavy.py")
        if not resolved:
            return
        py_exe, script_path, _ = resolved
        self._run_subprocess([py_exe, "-u", script_path], self.bench_log)

    def _refresh_dataset(self):
        for i in self.data_tree.get_children():
            self.data_tree.delete(i)
        base = "training_captures"
        if not os.path.isdir(base):
            return
        for d in sorted(os.listdir(base)):
            dp = os.path.join(base, d)
            if not os.path.isdir(dp):
                continue
            raws = glob.glob(os.path.join(dp, "*_raw.wav"))
            total_b = sum(os.path.getsize(f) for f in glob.glob(os.path.join(dp, "*")))
            self.data_tree.insert("", "end", values=(d, str(len(raws)), f"{total_b / (1024 * 1024):.2f}"))
