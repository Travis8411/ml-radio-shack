import glob
import threading
from tkinter import scrolledtext
from shack.hw_accel import (
    EP_CHOICES, TORCH_DEVICE_CHOICES, AMP_CHOICES,
    detect_hardware, format_hw_summary, get_runtime_hw_config,
    set_runtime_hw_config, benchmark_ort_providers,
)
import tkinter as tk
from tkinter import ttk, messagebox

from shack.theme import PALETTE
from shack.rig_rotor import BAND_PLAN, list_hamlib_models, list_serial_ports, grid_to_latlon
from shack.gpsd_client import latlon_to_grid, poll_gpsd_once, geocode_place_nominatim


class QuickLocationDialog:
    """Fast popup to update station grid/location via Grid, Lat/Lon, City Lookup, or gpsd."""

    def __init__(self, gui):
        self.gui = gui
        self.win = tk.Toplevel(gui.root)
        self.win.title("Update Station Location / Locator")
        self.win.geometry("430x290")
        self.win.configure(bg=PALETTE["bg"])

        frm = ttk.Frame(self.win, style="Card.TFrame", padding=12)
        frm.pack(fill="both", expand=True, padx=8, pady=8)

        cur_grid = gui.my_grid_var.get().strip().upper() or "EL96"
        ll = (gui.my_lat, gui.my_lon) if (getattr(gui, "my_lat", None) is not None and getattr(gui, "my_lon", None) is not None) else (grid_to_latlon(cur_grid) or (26.5, -81.0))
        self.grid_var = tk.StringVar(value=cur_grid)
        self.lat_var = tk.StringVar(value=f"{ll[0]:.5f}")
        self.lon_var = tk.StringVar(value=f"{ll[1]:.5f}")
        self.place_var = tk.StringVar()
        self.msg_var = tk.StringVar(value="Enter grid, decimal Lat/Lon, city name, or poll gpsd.")

        ttk.Label(frm, text="Maidenhead Grid:", style="Muted.TLabel").grid(row=0, column=0, sticky="w", pady=4)
        ttk.Entry(frm, textvariable=self.grid_var, width=14).grid(row=0, column=1, sticky="w", padx=4, pady=4)
        ttk.Button(frm, text="Grid -> Lat/Lon", command=self._grid_to_ll).grid(row=0, column=2, padx=2)

        ttk.Label(frm, text="Latitude:", style="Muted.TLabel").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(frm, textvariable=self.lat_var, width=14).grid(row=1, column=1, sticky="w", padx=4, pady=4)
        ttk.Label(frm, text="Longitude:", style="Muted.TLabel").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Entry(frm, textvariable=self.lon_var, width=14).grid(row=2, column=1, sticky="w", padx=4, pady=4)
        ttk.Button(frm, text="Lat/Lon -> Grid", command=self._ll_to_grid).grid(row=1, column=2, rowspan=2, padx=2)

        ttk.Label(frm, text="City / Address:", style="Muted.TLabel").grid(row=3, column=0, sticky="w", pady=4)
        ttk.Entry(frm, textvariable=self.place_var, width=20).grid(row=3, column=1, sticky="ew", padx=4, pady=4)
        ttk.Button(frm, text="Lookup", command=self._lookup_place).grid(row=3, column=2, padx=2)

        ttk.Label(frm, textvariable=self.msg_var, style="Muted.TLabel", wraplength=390).grid(row=4, column=0, columnspan=3, sticky="w", pady=(8, 8))

        btns = ttk.Frame(frm, style="Card.TFrame")
        btns.grid(row=5, column=0, columnspan=3, sticky="ew")
        ttk.Button(btns, text="Sync from GPSD Now", style="Sage.TButton", command=self._sync_gpsd).pack(side="left", padx=2)
        ttk.Button(btns, text="Apply", style="Accent.TButton", command=self._apply).pack(side="right", padx=2)
        ttk.Button(btns, text="Cancel", command=self.win.destroy).pack(side="right", padx=2)
        frm.columnconfigure(1, weight=1)

    def _grid_to_ll(self):
        ll = grid_to_latlon(self.grid_var.get())
        if ll:
            self.lat_var.set(f"{ll[0]:.5f}")
            self.lon_var.set(f"{ll[1]:.5f}")
            self.msg_var.set("Updated decimal coordinates from grid.")
        else:
            self.msg_var.set("Invalid grid locator (need 4 or 6 characters).")

    def _ll_to_grid(self):
        try:
            g = latlon_to_grid(float(self.lat_var.get()), float(self.lon_var.get()), 6)
            self.grid_var.set(g)
            self.msg_var.set(f"Computed 6-character Maidenhead grid: {g}")
        except Exception:
            self.msg_var.set("Invalid latitude/longitude numbers.")

    def _lookup_place(self):
        res = geocode_place_nominatim(self.place_var.get())
        if res:
            lat, lon, disp = res
            self.lat_var.set(f"{lat:.5f}")
            self.lon_var.set(f"{lon:.5f}")
            self.grid_var.set(latlon_to_grid(lat, lon, 6))
            self.msg_var.set(f"Found: {disp[:68]}")
        else:
            self.msg_var.set("Lookup failed or offline.")

    def _sync_gpsd(self):
        fix = poll_gpsd_once(self.gui.gpsd_host_var.get(), int(self.gui.gpsd_port_var.get() or 2947), timeout=2.5)
        if fix:
            self.lat_var.set(f"{fix['lat']:.5f}")
            self.lon_var.set(f"{fix['lon']:.5f}")
            self.grid_var.set(fix["grid"])
            self.msg_var.set(f"GPSD {fix['mode']}D fix -> {fix['grid']} (alt {fix['alt_m']:.0f} m)")
        else:
            self.msg_var.set("No GPSD fix available (check gpsd service & host:port).")

    def _apply(self):
        g = self.grid_var.get().strip().upper()
        if grid_to_latlon(g) is None:
            messagebox.showwarning("Invalid Grid", "Enter a valid 4- or 6-character Maidenhead locator.", parent=self.win)
            return
        self.gui.my_grid_var.set(g)
        try:
            self.gui.my_lat = float(self.lat_var.get())
            self.gui.my_lon = float(self.lon_var.get())
        except Exception:
            self.gui.my_lat, self.gui.my_lon = None, None
        self.gui._on_location_updated(recenter=True)
        self.win.destroy()


class SettingsDialog:
    """Comprehensive Settings Window: Station/GPSD, Enabled Bands & Allocations, Hamlib Radio, Winlink/XARA."""

    def __init__(self, gui):
        self.gui = gui
        self.win = tk.Toplevel(gui.root)
        self.win.title("Settings — Station • Bands • Hamlib • Winlink/XARA • GPSD")
        self.win.geometry("760x600")
        self.win.configure(bg=PALETTE["bg"])

        nb = ttk.Notebook(self.win)
        nb.pack(fill="both", expand=True, padx=8, pady=(8, 4))

        self._build_station_gpsd_tab(nb)
        self._build_bands_tab(nb)
        self._build_radio_tab(nb)
        self._build_winlink_tab(nb)
        self._build_hw_tab(nb)

        bar = ttk.Frame(self.win, style="Card.TFrame", padding=8)
        bar.pack(fill="x", padx=8, pady=(0, 8))
        ttk.Button(bar, text="Cancel", command=self.win.destroy).pack(side="right", padx=4)
        ttk.Button(bar, text="Save & Apply Settings", style="Sage.TButton", command=self._save_apply).pack(side="right", padx=4)

    def _build_station_gpsd_tab(self, nb: ttk.Notebook):
        tab = ttk.Frame(nb, style="Card.TFrame", padding=12)
        nb.add(tab, text="Station & GPSD")

        self.s_call = tk.StringVar(value=self.gui.my_call_var.get())
        self.s_grid = tk.StringVar(value=self.gui.my_grid_var.get())
        self.s_fd_class = tk.StringVar(value=self.gui.fd_class_var.get())
        self.s_fd_sect = tk.StringVar(value=self.gui.fd_sect_var.get())
        self.s_gpsd_en = tk.BooleanVar(value=self.gui.gpsd_enabled_var.get())
        self.s_gpsd_host = tk.StringVar(value=self.gui.gpsd_host_var.get())
        self.s_gpsd_port = tk.StringVar(value=self.gui.gpsd_port_var.get())
        self.s_auto_qsy = tk.BooleanVar(value=self.gui.auto_qsy_var.get())
        self.s_eot = tk.BooleanVar(value=self.gui.stop_tx_eot_var.get())

        fields = [
            ("Station Callsign:", self.s_call),
            ("Maidenhead Grid:", self.s_grid),
            ("Field Day / WFD Class:", self.s_fd_class),
            ("ARRL/RAC Section:", self.s_fd_sect),
            ("gpsd Host:", self.s_gpsd_host),
            ("gpsd Port:", self.s_gpsd_port),
        ]
        for r, (lbl, var) in enumerate(fields):
            ttk.Label(tab, text=lbl, style="Muted.TLabel").grid(row=r, column=0, sticky="w", pady=4)
            ttk.Entry(tab, textvariable=var, width=22).grid(row=r, column=1, sticky="w", padx=6, pady=4)

        ttk.Checkbutton(tab, text="Auto-poll gpsd daemon to update Locator & QTH", variable=self.s_gpsd_en).grid(row=6, column=0, columnspan=2, sticky="w", pady=4)
        ttk.Checkbutton(tab, text="Auto-QSY to calling frequency when changing modes/bands", variable=self.s_auto_qsy).grid(row=7, column=0, columnspan=2, sticky="w", pady=4)
        ttk.Checkbutton(tab, text="Stop transmitting automatically when message completes (EOT)", variable=self.s_eot).grid(row=8, column=0, columnspan=2, sticky="w", pady=4)

    def _build_bands_tab(self, nb: ttk.Notebook):
        tab = ttk.Frame(nb, style="Card.TFrame", padding=10)
        nb.add(tab, text="Bands & Allocations")

        ttk.Label(tab, text="Enable/disable bands shown in the Quick Band Bar and edit frequency allocations (MHz):", style="Muted.TLabel").pack(anchor="w", pady=(0, 6))

        hdr = ttk.Frame(tab, style="Card.TFrame")
        hdr.pack(fill="x", pady=(0, 2))
        ttk.Label(hdr, text="On / Band", width=11, style="Muted.TLabel").pack(side="left", padx=4)
        ttk.Label(hdr, text="Low MHz", width=13, style="Muted.TLabel").pack(side="left", padx=4)
        ttk.Label(hdr, text="High MHz", width=13, style="Muted.TLabel").pack(side="left", padx=4)
        ttk.Label(hdr, text="Default Calling MHz", width=18, style="Muted.TLabel").pack(side="left", padx=4)

        self.band_vars = {}
        custom = self.gui.custom_band_allocs
        enabled_set = set(self.gui.enabled_bands)

        wrap = ttk.Frame(tab, style="Card.TFrame")
        wrap.pack(fill="both", expand=True)
        for name, lo, hi, call_hz in BAND_PLAN:
            cur_lo, cur_hi, cur_c = custom.get(name, (lo, hi, call_hz))
            en_v = tk.BooleanVar(value=(name in enabled_set))
            lo_v = tk.StringVar(value=f"{cur_lo / 1e6:.4f}")
            hi_v = tk.StringVar(value=f"{cur_hi / 1e6:.4f}")
            ca_v = tk.StringVar(value=f"{cur_c / 1e6:.4f}")
            self.band_vars[name] = (en_v, lo_v, hi_v, ca_v)

            row = ttk.Frame(wrap, style="Card.TFrame")
            row.pack(fill="x", pady=1)
            ttk.Checkbutton(row, text=(".70m" if name == "70cm" else name), variable=en_v, width=10).pack(side="left", padx=4)
            ttk.Entry(row, textvariable=lo_v, width=12).pack(side="left", padx=4)
            ttk.Entry(row, textvariable=hi_v, width=12).pack(side="left", padx=4)
            ttk.Entry(row, textvariable=ca_v, width=14).pack(side="left", padx=4)

    def _build_radio_tab(self, nb: ttk.Notebook):
        tab = ttk.Frame(nb, style="Card.TFrame", padding=12)
        nb.add(tab, text="Radio & Hamlib")

        models = list_hamlib_models()
        ports = list_serial_ports()
        self._hl_labels = [lbl for _, lbl in models]

        self.r_backend = tk.StringVar(value=self.gui.rig_backend_var.get())
        self.r_addr = tk.StringVar(value=self.gui.rig_addr_var.get())
        self.r_rot_addr = tk.StringVar(value=self.gui.rot_addr_var.get())
        self.r_filter = tk.StringVar()
        self.r_model = tk.StringVar(value=self._hl_labels[0] if self._hl_labels else "1: Hamlib Dummy")
        self.r_port = tk.StringVar(value=ports[0] if ports else "/dev/ttyUSB0")
        self.r_baud = tk.StringVar(value="19200")
        self.r_ptt = tk.StringVar(value="RIG")
        self.r_dcd = tk.StringVar(value="NONE")
        self.r_civ = tk.StringVar()
        self.r_conf = tk.StringVar()

        rows = [
            ("CAT Backend:", ttk.Combobox(tab, textvariable=self.r_backend, values=["hamlib", "rigctld", "flrig", "offline"], state="readonly")),
            ("rigctld / flrig Addr:", ttk.Entry(tab, textvariable=self.r_addr)),
            ("rotctld Addr:", ttk.Entry(tab, textvariable=self.r_rot_addr)),
            ("Filter Radio:", ttk.Entry(tab, textvariable=self.r_filter)),
        ]
        for idx, (lbl, widget) in enumerate(rows):
            ttk.Label(tab, text=lbl, style="Muted.TLabel").grid(row=idx, column=0, sticky="w", pady=3)
            widget.grid(row=idx, column=1, sticky="ew", padx=6, pady=3)

        mcb = ttk.Combobox(tab, textvariable=self.r_model, values=self._hl_labels, state="readonly")
        ttk.Label(tab, text="Hamlib Model:", style="Muted.TLabel").grid(row=4, column=0, sticky="w", pady=3)
        mcb.grid(row=4, column=1, sticky="ew", padx=6, pady=3)

        def _filt(*_):
            q = self.r_filter.get().strip().lower()
            vals = [l for l in self._hl_labels if q in l.lower()] if q else self._hl_labels
            mcb["values"] = vals
            if vals:
                self.r_model.set(vals[0])
        self.r_filter.trace_add("write", _filt)

        more = [
            ("Serial Port:", ttk.Combobox(tab, textvariable=self.r_port, values=ports)),
            ("Baud Rate:", ttk.Combobox(tab, textvariable=self.r_baud, values=["4800", "9600", "19200", "38400", "57600", "115200"])),
            ("PTT Type (-P):", ttk.Combobox(tab, textvariable=self.r_ptt, values=["RIG", "DTR", "RTS", "CM108", "GPIO", "NONE"], state="readonly")),
            ("DCD Type (-D):", ttk.Combobox(tab, textvariable=self.r_dcd, values=["NONE", "RIG", "DSR", "CTS", "CD"], state="readonly")),
            ("CI-V Addr (-c):", ttk.Entry(tab, textvariable=self.r_civ)),
            ("Extra -C Opts:", ttk.Entry(tab, textvariable=self.r_conf)),
        ]
        for idx, (lbl, w) in enumerate(more, start=5):
            ttk.Label(tab, text=lbl, style="Muted.TLabel").grid(row=idx, column=0, sticky="w", pady=3)
            w.grid(row=idx, column=1, sticky="ew", padx=6, pady=3)

        ttk.Button(tab, text="Connect Selected Hamlib Radio Now", style="Accent.TButton", command=self._connect_hl).grid(row=11, column=1, sticky="e", padx=6, pady=8)
        tab.columnconfigure(1, weight=1)

    def _connect_hl(self):
        mid = int(self.r_model.get().split(":", 1)[0])
        ok, msg = self.gui.rig.connect_hamlib_direct(
            model_id=mid, rig_file=self.r_port.get(), serial_speed=int(self.r_baud.get() or 19200),
            ptt_type=self.r_ptt.get(), dcd_type=self.r_dcd.get(), civ_addr=self.r_civ.get(), extra_conf=self.r_conf.get(),
        )
        self.gui.rig_backend_var.set("hamlib")
        self.gui.rig_btn.config(text="Disconnect CAT" if ok else "Connect CAT")
        self.gui.status_var.set(msg)
        if not ok:
            messagebox.showerror("Hamlib Error", msg, parent=self.win)

    def _build_winlink_tab(self, nb: ttk.Notebook):
        tab = ttk.Frame(nb, style="Card.TFrame", padding=12)
        nb.add(tab, text="Winlink / XARA / Modems")

        self.w_api_url = tk.StringVar(value=self.gui.wl_api_url_var.get())
        self.w_api_key = tk.StringVar(value=self.gui.wl_api_key_var.get())
        self.w_xara_host = tk.StringVar(value=self.gui.xara_host_var.get())
        self.w_xara_port = tk.StringVar(value=self.gui.xara_port_var.get())
        self.w_dx_host = tk.StringVar(value=self.gui.dx_host_var.get())

        items = [
            ("Winlink Node API URL:", self.w_api_url),
            ("Winlink API Key (optional/own):", self.w_api_key),
            ("XARA / VARA Host:", self.w_xara_host),
            ("XARA / VARA Cmd Port:", self.w_xara_port),
            ("DX Cluster Host:Port:", self.w_dx_host),
        ]
        for idx, (lbl, var) in enumerate(items):
            ttk.Label(tab, text=lbl, style="Muted.TLabel").grid(row=idx, column=0, sticky="w", pady=5)
            ttk.Entry(tab, textvariable=var, width=42, show="*" if "Key" in lbl else "").grid(row=idx, column=1, sticky="ew", padx=6, pady=5)
        ttk.Label(
            tab,
            text="XARA note: xara-streisand / opennmsmodem & VARA HF 4.9.3 / FM 4.4.3 use TCP 8300 (command) and 8301 (data).",
            style="Muted.TLabel", wraplength=660,
        ).grid(row=5, column=0, columnspan=2, sticky="w", pady=(10, 4))
        tab.columnconfigure(1, weight=1)

    def _build_hw_tab(self, nb: ttk.Notebook):
        tab = ttk.Frame(nb, style="Card.TFrame", padding=12)
        nb.add(tab, text="Hardware & Threads")

        hw = detect_hardware()
        cfg = get_runtime_hw_config()

        info = ttk.LabelFrame(tab, text="DETECTED HARDWARE & ACCELERATORS")
        info.pack(fill="x", pady=(0, 8))
        ttk.Label(info, text=format_hw_summary(hw), style="Card.TLabel", font=("Monospace", 8), justify="left").pack(anchor="w", padx=8, pady=6)

        grid = ttk.Frame(tab, style="Card.TFrame")
        grid.pack(fill="x", pady=(0, 6))

        self.hw_ep_var = tk.StringVar(value=str(cfg.get("ep", "auto")))
        self.hw_gpu_id_var = tk.StringVar(value=str(cfg.get("gpu_id", 0)))
        self.hw_intra_var = tk.StringVar(value=str(cfg.get("intra_threads", 0)))
        self.hw_inter_var = tk.StringVar(value=str(cfg.get("inter_threads", 0)))
        self.hw_workers_var = tk.StringVar(value=str(cfg.get("worker_threads", 0)))
        self.hw_torch_dev_var = tk.StringVar(value=str(cfg.get("torch_device", "auto")))
        self.hw_amp_var = tk.StringVar(value=str(cfg.get("torch_amp", "auto")))
        self.hw_spin_var = tk.BooleanVar(value=bool(cfg.get("allow_spin", False)))
        self.hw_dsp_thr_var = tk.BooleanVar(value=bool(cfg.get("dedicated_dsp_thread", True)))
        self.hw_async_dec_var = tk.BooleanVar(value=bool(cfg.get("async_decoders", True)))
        self.hw_par_multi_var = tk.BooleanVar(value=bool(cfg.get("parallel_multi", True)))

        rows = [
            ("ONNX Execution Provider:", ttk.Combobox(grid, textvariable=self.hw_ep_var, values=EP_CHOICES, state="readonly")),
            ("GPU Device ID:", ttk.Spinbox(grid, from_=0, to=7, textvariable=self.hw_gpu_id_var)),
            ("ORT Intra-op Threads (0=auto):", ttk.Spinbox(grid, from_=0, to=64, textvariable=self.hw_intra_var)),
            ("ORT Inter-op Threads (0=auto):", ttk.Spinbox(grid, from_=0, to=16, textvariable=self.hw_inter_var)),
            ("Background Workers (0=auto):", ttk.Spinbox(grid, from_=0, to=32, textvariable=self.hw_workers_var)),
            ("PyTorch Trainer Device:", ttk.Combobox(grid, textvariable=self.hw_torch_dev_var, values=TORCH_DEVICE_CHOICES, state="readonly")),
            ("Trainer AMP Precision:", ttk.Combobox(grid, textvariable=self.hw_amp_var, values=AMP_CHOICES, state="readonly")),
        ]
        for idx, (lbl, w) in enumerate(rows):
            ttk.Label(grid, text=lbl, style="Muted.TLabel").grid(row=idx, column=0, sticky="w", pady=2)
            w.grid(row=idx, column=1, sticky="ew", padx=8, pady=2)
        grid.columnconfigure(1, weight=1)

        cbs = ttk.Frame(tab, style="Card.TFrame")
        cbs.pack(fill="x", pady=(4, 6))
        ttk.Checkbutton(cbs, text="Dedicated RX DSP Thread (recommended)", variable=self.hw_dsp_thr_var).grid(row=0, column=0, sticky="w", padx=4, pady=2)
        ttk.Checkbutton(cbs, text="Async Cycle Decoders (jt9 / wsprd)", variable=self.hw_async_dec_var).grid(row=0, column=1, sticky="w", padx=4, pady=2)
        ttk.Checkbutton(cbs, text="Parallel Multi-Stream Pool", variable=self.hw_par_multi_var).grid(row=1, column=0, sticky="w", padx=4, pady=2)
        ttk.Checkbutton(cbs, text="CPU Spin-Wait (lower latency, higher heat)", variable=self.hw_spin_var).grid(row=1, column=1, sticky="w", padx=4, pady=2)

        bbar = ttk.Frame(tab, style="Card.TFrame")
        bbar.pack(fill="x", pady=(2, 4))
        ttk.Button(bbar, text="Benchmark Available EPs", style="Accent.TButton", command=self._run_ep_bench).pack(side="left")
        ttk.Label(bbar, text="Tests a live ONNX graph against every installed Execution Provider.", style="Muted.TLabel").pack(side="left", padx=8)

        self.hw_bench_out = scrolledtext.ScrolledText(tab, height=6, bg=PALETTE["input"], fg=PALETTE["fg"], font=("Monospace", 8), relief="flat")
        self.hw_bench_out.pack(fill="both", expand=True)

    def _run_ep_bench(self):
        candidates = sorted(glob.glob("exports/heavy/*.onnx")) + sorted(glob.glob("exports/light/*.onnx"))
        if not candidates:
            self.hw_bench_out.insert(tk.END, "No .onnx files found in exports/heavy or exports/light.\n")
            return
        sample = candidates[0]
        self.hw_bench_out.delete("1.0", tk.END)
        self.hw_bench_out.insert(tk.END, f"Benchmarking EPs on {sample} ...\n")

        def _work():
            res = benchmark_ort_providers(sample, warmup=3, runs=10)
            def _show():
                if not self.win.winfo_exists():
                    return
                for r in res:
                    if r["ok"]:
                        self.hw_bench_out.insert(tk.END, f"  [OK]   {r['ep']:28s}  avg={r['avg_ms']:6.2f} ms  p95={r['p95_ms']:6.2f} ms\n")
                    else:
                        self.hw_bench_out.insert(tk.END, f"  [SKIP] {r['ep']:28s}  ({r['error']})\n")
            try:
                self.win.after(0, _show)
            except tk.TclError:
                pass

        threading.Thread(target=_work, daemon=True).start()

    def _save_apply(self):
        self.gui.my_call_var.set(self.s_call.get().strip().upper() or "N0CALL")
        new_g = self.s_grid.get().strip().upper() or "FN31"
        if new_g != self.gui.my_grid_var.get().strip().upper():
            self.gui.my_lat, self.gui.my_lon = None, None
        self.gui.my_grid_var.set(new_g)
        self.gui.fd_class_var.set(self.s_fd_class.get().strip().upper() or "1D")
        self.gui.fd_sect_var.set(self.s_fd_sect.get().strip().upper() or "NFL")
        self.gui.gpsd_enabled_var.set(bool(self.s_gpsd_en.get()))
        self.gui.gpsd_host_var.set(self.s_gpsd_host.get().strip() or "127.0.0.1")
        self.gui.gpsd_port_var.set(self.s_gpsd_port.get().strip() or "2947")
        self.gui.auto_qsy_var.set(bool(self.s_auto_qsy.get()))
        self.gui.stop_tx_eot_var.set(bool(self.s_eot.get()))

        new_enabled = []
        for name, (en_v, lo_v, hi_v, ca_v) in self.band_vars.items():
            if en_v.get():
                new_enabled.append(name)
            try:
                lo_hz = int(round(float(lo_v.get()) * 1e6))
                hi_hz = int(round(float(hi_v.get()) * 1e6))
                ca_hz = int(round(float(ca_v.get()) * 1e6))
                if hi_hz > lo_hz > 0:
                    self.gui.custom_band_allocs[name] = (lo_hz, hi_hz, ca_hz)
            except Exception:
                pass
        if new_enabled:
            self.gui.enabled_bands = new_enabled

        self.gui.rig_backend_var.set(self.r_backend.get())
        self.gui.rig_addr_var.set(self.r_addr.get().strip())
        self.gui.rot_addr_var.set(self.r_rot_addr.get().strip())
        self.gui.wl_api_url_var.set(self.w_api_url.get().strip())
        self.gui.wl_api_key_var.set(self.w_api_key.get().strip())
        self.gui.xara_host_var.set(self.w_xara_host.get().strip())
        self.gui.xara_port_var.set(self.w_xara_port.get().strip() or "8300")
        self.gui.dx_host_var.set(self.w_dx_host.get().strip())

        self.gui._rebuild_band_bar()
        self.gui._on_location_updated()
        self.gui.gpsd.configure(self.gui.gpsd_enabled_var.get(), self.gui.gpsd_host_var.get(), int(self.gui.gpsd_port_var.get() or 2947))
        if hasattr(self, "hw_ep_var"):
            set_runtime_hw_config({
                "ep": self.hw_ep_var.get(),
                "gpu_id": int(self.hw_gpu_id_var.get() or 0),
                "intra_threads": int(self.hw_intra_var.get() or 0),
                "inter_threads": int(self.hw_inter_var.get() or 0),
                "worker_threads": int(self.hw_workers_var.get() or 0),
                "torch_device": self.hw_torch_dev_var.get(),
                "torch_amp": self.hw_amp_var.get(),
                "allow_spin": bool(self.hw_spin_var.get()),
                "dedicated_dsp_thread": bool(self.hw_dsp_thr_var.get()),
                "async_decoders": bool(self.hw_async_dec_var.get()),
                "parallel_multi": bool(self.hw_par_multi_var.get()),
            })
            self.gui.sessions.clear()
            self.gui.session_tiers.clear()
        self.gui._save_config()
        self.gui.status_var.set("Settings saved & applied.")
        self.win.destroy()
