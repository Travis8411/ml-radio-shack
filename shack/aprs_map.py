import io
import math
import os
import re
import threading
import time
import urllib.request
import tkinter as tk
from tkinter import ttk

from shack.theme import PALETTE
from shack.rig_rotor import grid_to_latlon, grid_bounds

try:
    from PIL import Image, ImageTk
    HAS_PIL = True
except Exception:
    HAS_PIL = False

# Uncompressed APRS position regex: !4903.50N/07201.75W-comment (also /, =, @ with optional timestamp)
UNCOMP_POS_RE = re.compile(
    r"[!=/@](?:\d{6}[zh/])?(\d{2})(\d{2}\.\d{2})([NSns])(.)(\d{3})(\d{2}\.\d{2})([EWew])(.)(.*)"
)


def _mic_e_decode(dest: str, info: str) -> tuple[float, float, str] | None:
    """Decode APRS Mic-E position from destination address + info field (APRS 1.0.1 §10)."""
    d = dest.split("-")[0].upper()
    if len(d) < 6 or len(info) < 9 or info[0] not in ("'", "`", "\x1c", "\x1d"):
        return None
    digits = []
    ns = 1.0
    lon_offset = 0.0
    ew = 1.0
    for idx, ch in enumerate(d[:6]):
        if "0" <= ch <= "9":
            dig, flag = ord(ch) - ord("0"), False
        elif "A" <= ch <= "J":
            dig, flag = ord(ch) - ord("A"), False
        elif "P" <= ch <= "Y":
            dig, flag = ord(ch) - ord("P"), True
        elif ch in ("K", "L", "Z"):
            dig, flag = 0, (ch == "Z")
        else:
            return None
        digits.append(dig)
        if idx == 3:
            ns = 1.0 if flag else -1.0
        elif idx == 4:
            lon_offset = 100.0 if flag else 0.0
        elif idx == 5:
            ew = -1.0 if flag else 1.0

    lat_deg = digits[0] * 10 + digits[1]
    lat_min = digits[2] * 10 + digits[3] + (digits[4] * 10 + digits[5]) / 100.0
    lat = ns * (lat_deg + lat_min / 60.0)

    d_val = ord(info[1]) - 28 + int(lon_offset)
    if 180 <= d_val <= 189:
        d_val -= 80
    elif 190 <= d_val <= 199:
        d_val -= 190
    m_val = ord(info[2]) - 28
    if m_val >= 60:
        m_val -= 60
    h_val = ord(info[3]) - 28
    lon = ew * (d_val + (m_val + h_val / 100.0) / 60.0)
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    sym = info[8] + info[7]
    return lat, lon, sym


def parse_aprs_position(dest: str, info: str) -> dict | None:
    """Extract (lat, lon, symbol, comment) from uncompressed or Mic-E APRS payloads."""
    m = UNCOMP_POS_RE.search(info)
    if m:
        lat = int(m.group(1)) + float(m.group(2)) / 60.0
        if m.group(3).upper() == "S":
            lat = -lat
        lon = int(m.group(5)) + float(m.group(6)) / 60.0
        if m.group(7).upper() == "W":
            lon = -lon
        sym = m.group(4) + m.group(8)
        return {"lat": lat, "lon": lon, "symbol": sym, "comment": m.group(9).strip()}

    me = _mic_e_decode(dest, info)
    if me:
        return {"lat": me[0], "lon": me[1], "symbol": me[2], "comment": info[9:].strip()}
    return None


def _latlon_to_world_px(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    lat = max(-85.0511, min(85.0511, lat))
    n = 2.0 ** zoom
    x = (lon + 180.0) / 360.0 * n * 256.0
    lat_r = math.radians(lat)
    y = (1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) / 2.0 * n * 256.0
    return x, y


def _haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


class APRSMapWidget(ttk.Frame):
    """Live interactive APRS map with exact QTH lat/lon, Maidenhead grid box, OSM tiles & radar fallback."""

    def __init__(self, parent, qth_grid: str = "EL96", qth_latlon: tuple[float, float] | None = None):
        super().__init__(parent, style="Card.TFrame")
        self.qth_grid = (qth_grid or "EL96").strip().upper()
        qth = qth_latlon if qth_latlon is not None else (grid_to_latlon(self.qth_grid) or (26.5, -81.0))
        self.qth_lat, self.qth_lon = float(qth[0]), float(qth[1])
        self.qth_is_exact = qth_latlon is not None
        self.center_lat, self.center_lon = self.qth_lat, self.qth_lon
        self.zoom = 9
        self.use_tiles = tk.BooleanVar(value=HAS_PIL)
        self.stations: dict[str, dict] = {}
        self._tile_imgs: dict[tuple[int, int, int], object] = {}
        self._tile_pending: set[tuple[int, int, int]] = set()
        self._drag_last = None

        bar = ttk.Frame(self, style="Card.TFrame")
        bar.pack(fill="x", padx=4, pady=(2, 2))
        ttk.Button(bar, text="+", width=3, command=lambda: self._zoom(1)).pack(side="left", padx=1)
        ttk.Button(bar, text="-", width=3, command=lambda: self._zoom(-1)).pack(side="left", padx=1)
        ttk.Button(bar, text="Center QTH", command=self.center_on_qth).pack(side="left", padx=4)
        ttk.Checkbutton(bar, text="OSM Tiles", variable=self.use_tiles, command=self.redraw).pack(side="left", padx=4)
        mode_tag = "exact" if self.qth_is_exact else "grid center"
        self.info_lbl = ttk.Label(
            bar,
            text=f"QTH {self.qth_grid} ({self.qth_lat:.4f}, {self.qth_lon:.4f}) [{mode_tag}]",
            style="Muted.TLabel",
        )
        self.info_lbl.pack(side="right", padx=4)

        self.canvas = tk.Canvas(
            self, bg="#0c1118", highlightthickness=1, highlightbackground=PALETTE["border"], cursor="fleur"
        )
        self.canvas.pack(fill="both", expand=True, padx=4, pady=(0, 4))
        self.canvas.bind("<Configure>", lambda _e: self.redraw())
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<MouseWheel>", lambda e: self._zoom(1 if e.delta > 0 else -1))
        self.canvas.bind("<Button-4>", lambda _e: self._zoom(1))
        self.canvas.bind("<Button-5>", lambda _e: self._zoom(-1))

    def set_qth(self, grid: str, latlon: tuple[float, float] | None = None, recenter: bool = False):
        self.qth_grid = (grid or self.qth_grid).strip().upper()
        ll = latlon if latlon is not None else grid_to_latlon(self.qth_grid)
        if ll:
            self.qth_lat, self.qth_lon = float(ll[0]), float(ll[1])
            self.qth_is_exact = latlon is not None
            if recenter:
                self.center_lat, self.center_lon = self.qth_lat, self.qth_lon
            mode_tag = "exact" if self.qth_is_exact else "grid center"
            if self.info_lbl.winfo_exists():
                self.info_lbl.config(text=f"QTH {self.qth_grid} ({self.qth_lat:.4f}, {self.qth_lon:.4f}) [{mode_tag}]")
            self.redraw()

    def set_qth_grid(self, grid: str):
        self.set_qth(grid, latlon=None, recenter=False)

    def center_on_qth(self):
        self.center_lat, self.center_lon = self.qth_lat, self.qth_lon
        self.redraw()

    def add_station(self, call: str, lat: float, lon: float, symbol: str = "/-", comment: str = ""):
        self.stations[call.upper()] = {
            "call": call.upper(),
            "lat": lat,
            "lon": lon,
            "symbol": symbol,
            "comment": comment,
            "utc": time.strftime("%H:%M:%S", time.gmtime()),
        }
        if self.info_lbl.winfo_exists():
            self.info_lbl.config(text=f"{len(self.stations)} station(s) | Last: {call.upper()}")
        self.redraw()

    def _zoom(self, delta: int):
        self.zoom = max(3, min(15, self.zoom + delta))
        self.redraw()

    def _on_press(self, event):
        self._drag_last = (event.x, event.y)
        w = max(1, self.canvas.winfo_width())
        h = max(1, self.canvas.winfo_height())
        cx, cy = _latlon_to_world_px(self.center_lat, self.center_lon, self.zoom)
        for st in self.stations.values():
            sx, sy = _latlon_to_world_px(st["lat"], st["lon"], self.zoom)
            px, py = w / 2.0 + (sx - cx), h / 2.0 + (sy - cy)
            if math.hypot(event.x - px, event.y - py) <= 12:
                dist = _haversine_km(self.qth_lat, self.qth_lon, st["lat"], st["lon"])
                if self.info_lbl.winfo_exists():
                    self.info_lbl.config(
                        text=f"{st['call']} ({st['lat']:.3f}, {st['lon']:.3f}) • {dist:.1f} km • {st['comment'][:30]}"
                    )
                break

    def _on_drag(self, event):
        if not self._drag_last:
            return
        dx, dy = event.x - self._drag_last[0], event.y - self._drag_last[1]
        self._drag_last = (event.x, event.y)
        cx, cy = _latlon_to_world_px(self.center_lat, self.center_lon, self.zoom)
        nx, ny = cx - dx, cy - dy
        n = 2.0 ** self.zoom * 256.0
        self.center_lon = ((nx / n) * 360.0 - 180.0 + 180.0) % 360.0 - 180.0
        lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * ny / n)))
        self.center_lat = max(-84.0, min(84.0, math.degrees(lat_rad)))
        self.redraw()

    def _request_tile(self, z: int, tx: int, ty: int):
        key = (z, tx, ty)
        if not HAS_PIL or key in self._tile_imgs or key in self._tile_pending:
            return
        self._tile_pending.add(key)

        def _fetch():
            os.makedirs("map_cache", exist_ok=True)
            cache_file = f"map_cache/{z}_{tx}_{ty}.png"
            try:
                if os.path.exists(cache_file):
                    with open(cache_file, "rb") as f:
                        data = f.read()
                else:
                    url = f"https://tile.openstreetmap.org/{z}/{tx}/{ty}.png"
                    req = urllib.request.Request(url, headers={"User-Agent": "MLRadioShackConsole/1.1"})
                    with urllib.request.urlopen(req, timeout=4.0) as resp:
                        data = resp.read()
                    with open(cache_file, "wb") as f:
                        f.write(data)
                im = Image.open(io.BytesIO(data)).convert("RGB")
                im = im.point(lambda p: int(p * 0.55))

                def _store():
                    if not self.winfo_exists():
                        return
                    self._tile_imgs[key] = ImageTk.PhotoImage(im)
                    self._tile_pending.discard(key)
                    self.redraw()

                self.after(0, _store)
            except Exception:
                self._tile_pending.discard(key)

        threading.Thread(target=_fetch, daemon=True).start()

    def redraw(self):
        if not self.canvas.winfo_exists():
            return
        self.canvas.delete("all")
        w = max(200, self.canvas.winfo_width())
        h = max(120, self.canvas.winfo_height())
        cx, cy = _latlon_to_world_px(self.center_lat, self.center_lon, self.zoom)

        # 1. Background OSM Tiles
        if self.use_tiles.get() and HAS_PIL:
            max_t = 1 << self.zoom
            x0, y0 = int((cx - w / 2.0) // 256), int((cy - h / 2.0) // 256)
            x1, y1 = int((cx + w / 2.0) // 256), int((cy + h / 2.0) // 256)
            for tx in range(x0, x1 + 1):
                for ty in range(max(0, y0), min(max_t, y1 + 1)):
                    tx_w = tx % max_t
                    key = (self.zoom, tx_w, ty)
                    px = w / 2.0 + (tx * 256.0 - cx)
                    py = h / 2.0 + (ty * 256.0 - cy)
                    if key in self._tile_imgs:
                        self.canvas.create_image(px, py, anchor="nw", image=self._tile_imgs[key])
                    else:
                        self._request_tile(*key)

        # 2. Tactical Lat/Lon Grid + QTH Range Rings
        for gx in range(0, w, 64):
            self.canvas.create_line(gx, 0, gx, h, fill="#1b2430", dash=(2, 4))
        for gy in range(0, h, 64):
            self.canvas.create_line(0, gy, w, gy, fill="#1b2430", dash=(2, 4))

        qx, qy = _latlon_to_world_px(self.qth_lat, self.qth_lon, self.zoom)
        qpx, qpy = w / 2.0 + (qx - cx), h / 2.0 + (qy - cy)
        km_per_px = 156543.03 * math.cos(math.radians(self.qth_lat)) / (2.0 ** self.zoom) / 1000.0
        for ring_km in (10, 25, 50, 100):
            rr = ring_km / max(1e-6, km_per_px)
            if 15 < rr < max(w, h) * 1.5:
                self.canvas.create_oval(qpx - rr, qpy - rr, qpx + rr, qpy + rr, outline="#2b3a4d", dash=(3, 3))
                self.canvas.create_text(qpx + 4, qpy - rr + 8, text=f"{ring_km}km", fill="#566a82", font=("TkDefaultFont", 7), anchor="w")

        # 3. Maidenhead QTH Grid Square Boundary
        gb = grid_bounds(self.qth_grid)
        if gb is not None:
            g_lat0, g_lat1, g_lon0, g_lon1 = gb
            gx0, gy1 = _latlon_to_world_px(g_lat0, g_lon0, self.zoom)
            gx1, gy0 = _latlon_to_world_px(g_lat1, g_lon1, self.zoom)
            rx0, ry0 = w / 2.0 + (gx0 - cx), h / 2.0 + (gy0 - cy)
            rx1, ry1 = w / 2.0 + (gx1 - cx), h / 2.0 + (gy1 - cy)
            if (rx1 - rx0) >= 6 and (ry1 - ry0) >= 6:
                self.canvas.create_rectangle(rx0, ry0, rx1, ry1, outline=PALETTE["amber"], width=1, dash=(4, 2))
                self.canvas.create_text(rx0 + 3, ry0 + 2, text=self.qth_grid, fill=PALETTE["amber"], font=("Monospace", 7), anchor="nw")

        # 4. QTH Crosshair
        self.canvas.create_line(qpx - 7, qpy, qpx + 7, qpy, fill=PALETTE["amber"], width=2)
        self.canvas.create_line(qpx, qpy - 7, qpx, qpy + 7, fill=PALETTE["amber"], width=2)
        self.canvas.create_text(qpx + 8, qpy - 8, text="QTH", fill=PALETTE["amber"], font=("TkDefaultFont", 8, "bold"), anchor="w")

        # 5. Heard APRS Station Pins
        for st in self.stations.values():
            sx, sy = _latlon_to_world_px(st["lat"], st["lon"], self.zoom)
            px, py = w / 2.0 + (sx - cx), h / 2.0 + (sy - cy)
            if -20 <= px <= w + 20 and -20 <= py <= h + 20:
                self.canvas.create_oval(px - 5, py - 5, px + 5, py + 5, fill=PALETTE["sage"], outline="#ffffff", width=1)
                self.canvas.create_text(px + 8, py, text=st["call"], fill="#f0f4f8", font=("Monospace", 8, "bold"), anchor="w")

        # 6. Mandatory OpenStreetMap ODbL attribution when tiles enabled
        if self.use_tiles.get() and HAS_PIL:
            self.canvas.create_rectangle(w - 178, h - 16, w - 2, h - 2, fill="#0b0f14", outline="")
            self.canvas.create_text(w - 6, h - 9, text="© OpenStreetMap contributors", fill="#9aa8bc", font=("TkDefaultFont", 7), anchor="e")
