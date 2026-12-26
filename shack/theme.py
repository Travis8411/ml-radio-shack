import tkinter as tk
from tkinter import ttk

PALETTE = {
    "bg": "#12151a",
    "panel": "#181d24",
    "card": "#212832",
    "card_hover": "#2b3442",
    "input": "#0e1116",
    "border": "#2e3746",
    "fg": "#e5e9f0",
    "muted": "#8f9bad",
    "accent": "#58a6ff",
    "sage": "#68b684",
    "amber": "#e0a458",
    "red": "#d9534f",
}


def build_waterfall_lut() -> list[str]:
    """Smooth dark-slate -> teal -> sage -> amber -> white RF waterfall LUT."""
    stops = [
        (0,   (11,  15,  22)),
        (50,  (18,  44,  72)),
        (110, (28,  104, 122)),
        (165, (86,  176, 126)),
        (215, (224, 168, 86)),
        (242, (235, 112, 68)),
        (255, (250, 246, 238)),
    ]
    lut = []
    for i in range(256):
        for k in range(len(stops) - 1):
            x0, c0 = stops[k]
            x1, c1 = stops[k + 1]
            if x0 <= i <= x1:
                t = (i - x0) / max(1, (x1 - x0))
                r = int(c0[0] + t * (c1[0] - c0[0]))
                g = int(c0[1] + t * (c1[1] - c0[1]))
                b = int(c0[2] + t * (c1[2] - c0[2]))
                lut.append(f"#{r:02x}{g:02x}{b:02x}")
                break
    return lut


WF_LUT = build_waterfall_lut()


def apply_dark_theme(root: tk.Tk) -> ttk.Style:
    root.configure(bg=PALETTE["bg"])

    # Style Tk dropdown listboxes (Combobox popups) cleanly in dark mode
    root.option_add("*TCombobox*Listbox.background", PALETTE["card"])
    root.option_add("*TCombobox*Listbox.foreground", PALETTE["fg"])
    root.option_add("*TCombobox*Listbox.selectBackground", "#2d4f7c")
    root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
    root.option_add("*TCombobox*Listbox.font", ("TkDefaultFont", 9))

    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except Exception:
        pass

    style.configure(
        ".",
        background=PALETTE["bg"],
        foreground=PALETTE["fg"],
        fieldbackground=PALETTE["input"],
        bordercolor=PALETTE["border"],
        darkcolor=PALETTE["border"],
        lightcolor=PALETTE["border"],
        troughcolor=PALETTE["input"],
        font=("TkDefaultFont", 9),
    )
    style.configure("TFrame", background=PALETTE["bg"])
    style.configure("Card.TFrame", background=PALETTE["panel"])
    style.configure("Sub.TFrame", background=PALETTE["card"])
    style.configure(
        "TLabelframe",
        background=PALETTE["panel"],
        foreground=PALETTE["muted"],
        bordercolor=PALETTE["border"],
        borderwidth=1,
        relief="solid",
    )
    style.configure(
        "TLabelframe.Label",
        background=PALETTE["panel"],
        foreground=PALETTE["amber"],
        font=("TkDefaultFont", 8, "bold"),
    )
    style.configure("TLabel", background=PALETTE["bg"], foreground=PALETTE["fg"])
    style.configure("Card.TLabel", background=PALETTE["panel"], foreground=PALETTE["fg"])
    style.configure("Muted.TLabel", background=PALETTE["panel"], foreground=PALETTE["muted"])
    style.configure(
        "VFO.TLabel",
        background=PALETTE["input"],
        foreground=PALETTE["amber"],
        font=("Monospace", 17, "bold"),
        bordercolor=PALETTE["border"],
        relief="solid",
        borderwidth=1,
    )
    style.configure(
        "TButton",
        background=PALETTE["card"],
        foreground=PALETTE["fg"],
        bordercolor=PALETTE["border"],
        relief="flat",
        padding=(8, 4),
    )
    style.map(
        "TButton",
        background=[("active", PALETTE["card_hover"]), ("pressed", "#1c222b")],
        foreground=[("disabled", PALETTE["muted"])],
    )
    style.configure(
        "Accent.TButton",
        background="#2b6cb0",
        foreground="#f7fafc",
        font=("TkDefaultFont", 9, "bold"),
        relief="flat",
        padding=(10, 4),
    )
    style.map("Accent.TButton", background=[("active", "#3b82c4"), ("pressed", "#23578f")])
    style.configure(
        "Sage.TButton",
        background="#2f6f4e",
        foreground="#f7fafc",
        font=("TkDefaultFont", 9, "bold"),
        relief="flat",
        padding=(10, 4),
    )
    style.map("Sage.TButton", background=[("active", "#3b8760")])
    style.configure(
        "Danger.TButton",
        background="#9b2c2c",
        foreground="#ffffff",
        font=("TkDefaultFont", 9, "bold"),
        relief="flat",
        padding=(10, 4),
    )
    style.map("Danger.TButton", background=[("active", "#c53030")])

    # Clean dark checkbuttons (no glaring white boxes)
    style.configure(
        "TCheckbutton",
        background=PALETTE["panel"],
        foreground=PALETTE["fg"],
        indicatorcolor=PALETTE["input"],
        indicatorrelief="flat",
        indicatormargin=3,
    )
    style.map(
        "TCheckbutton",
        background=[("active", PALETTE["panel"])],
        indicatorcolor=[("selected", PALETTE["sage"]), ("active", PALETTE["card_hover"])],
    )

    # Fix clam readonly Combobox white-box bug
    style.configure(
        "TCombobox",
        fieldbackground=PALETTE["input"],
        background=PALETTE["card"],
        foreground=PALETTE["fg"],
        arrowcolor=PALETTE["muted"],
        bordercolor=PALETTE["border"],
        selectbackground=PALETTE["input"],
        selectforeground=PALETTE["fg"],
        padding=(4, 3),
    )
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", PALETTE["input"]), ("disabled", PALETTE["panel"])],
        foreground=[("readonly", PALETTE["fg"]), ("disabled", PALETTE["muted"])],
        background=[("readonly", PALETTE["card"]), ("active", PALETTE["card_hover"])],
        selectbackground=[("readonly", PALETTE["input"])],
        selectforeground=[("readonly", PALETTE["fg"])],
        arrowcolor=[("active", PALETTE["accent"])],
    )

    style.configure(
        "TEntry",
        fieldbackground=PALETTE["input"],
        foreground=PALETTE["fg"],
        insertcolor=PALETTE["amber"],
        bordercolor=PALETTE["border"],
        padding=(4, 3),
    )
    style.configure(
        "TSpinbox",
        fieldbackground=PALETTE["input"],
        background=PALETTE["card"],
        foreground=PALETTE["fg"],
        arrowcolor=PALETTE["muted"],
        bordercolor=PALETTE["border"],
    )
    style.configure("TNotebook", background=PALETTE["bg"], borderwidth=0)
    style.configure(
        "TNotebook.Tab",
        background=PALETTE["card"],
        foreground=PALETTE["muted"],
        padding=(10, 5),
        borderwidth=0,
    )
    style.map(
        "TNotebook.Tab",
        background=[("selected", PALETTE["panel"]), ("active", PALETTE["card_hover"])],
        foreground=[("selected", PALETTE["amber"])],
    )
    style.configure(
        "Treeview",
        background=PALETTE["input"],
        fieldbackground=PALETTE["input"],
        foreground=PALETTE["fg"],
        bordercolor=PALETTE["border"],
        rowheight=23,
    )
    style.configure(
        "Treeview.Heading",
        background=PALETTE["card"],
        foreground=PALETTE["muted"],
        relief="flat",
        font=("TkDefaultFont", 8, "bold"),
    )
    style.map("Treeview", background=[("selected", "#243b55")], foreground=[("selected", "#ffffff")])
    style.configure("Horizontal.TScale", background=PALETTE["panel"], troughcolor=PALETTE["input"], sliderthickness=14)
    style.configure("Vertical.TScrollbar", background=PALETTE["card"], troughcolor=PALETTE["input"], bordercolor=PALETTE["border"], arrowcolor=PALETTE["muted"])
    style.configure("TPanedwindow", background=PALETTE["bg"])
    return style


class ToolTip:
    def __init__(self, widget, text: str, delay_ms: int = 320):
        self.widget = widget
        self.text = text
        self.delay_ms = delay_ms
        self._after_id = None
        self._tip = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _e=None):
        self._cancel()
        self._after_id = self.widget.after(self.delay_ms, self._show)

    def _cancel(self):
        if self._after_id is not None:
            self.widget.after_cancel(self._after_id)
            self._after_id = None

    def _show(self):
        if self._tip or not self.widget.winfo_exists():
            return
        x = self.widget.winfo_rootx() + 10
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        self._tip = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        tk.Label(
            tw, text=self.text, justify="left",
            background="#212832", foreground="#e5e9f0",
            relief="solid", borderwidth=1, padx=8, pady=5,
            wraplength=310, font=("TkDefaultFont", 9),
        ).pack()

    def _hide(self, _e=None):
        self._cancel()
        if self._tip is not None:
            self._tip.destroy()
            self._tip = None
