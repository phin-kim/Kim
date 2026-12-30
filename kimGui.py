from __future__ import annotations

import codecs
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path

import customtkinter as ctk
from dotenv import dotenv_values

BASE_DIR = Path(__file__).parent.resolve()
KIM_SCRIPT = BASE_DIR / "kim.py"
ENV_PATH = BASE_DIR / ".env"

# Obsidian black + crimson red / burnt orange tactical palette
BG_VOID = "#050506"
BG_PANEL = "#0B0C0E"
BG_INSET = "#070709"
BG_CHIP = "#131010"
BORDER_DIM = "#291815"
BORDER_HOT = "#7A2316"
TEXT_PRIMARY = "#F4F4F5"
TEXT_MUTED = "#8A8280"
TEXT_DIM = "#574E4C"

RED_CORE = "#FF2A1F"
RED_DARK = "#8F1410"
ORANGE_CORE = "#FF6A1A"
ORANGE_DARK = "#7D3008"
AMBER_HOT = "#FF9B42"
EMERALD_OK = "#22C55E"

DISPLAY_FONT_CANDIDATES = (
    "Orbitron",
    "Michroma",
    "Audiowide",
    "Oxanium",
    "Bahnschrift SemiBold",
    "Bahnschrift",
    "Segoe UI",
)

STATE_META: dict[str, tuple[str, str, float]] = {
    # state_key -> (accent_hex, short_label, angular_speed_deg_per_tick)
    "STANDBY": ("#6E6563", "STANDBY", 0.0),
    "BOOTING": (AMBER_HOT, "BOOTING", 4.5),
    "STOPPING": (AMBER_HOT, "STOPPING", 3.5),
    "READY": (ORANGE_CORE, "READY", 1.4),
    "LISTENING": (RED_CORE, "LISTENING", 6.5),
    "TRANSCRIBING": (AMBER_HOT, "STT RUN", 8.0),
    "REASONING": (ORANGE_CORE, "REASONING", 9.0),
    "TOOL EXEC": (RED_CORE, "TOOL EXEC", 11.0),
    "SPEAKING": (AMBER_HOT, "SPEAKING", 5.5),
    "ERROR": (RED_CORE, "FAULT", 0.0),
}

# Verified capabilities matching tools.py
CAPABILITY_GROUPS: list[tuple[str, str, str, set[str]]] = [
    ("app", "APP LAUNCHER", "11 native Windows apps", {"open_app"}),
    (
        "files",
        "FILE ENGINE",
        "Desktop / Docs / Downloads",
        {"list_folder", "create_folder", "create_text_file", "read_text_file", "move_or_rename"},
    ),
    ("trash", "RECYCLE GUARD", "send2trash + confirm gate", {"trash_item"}),
    ("win", "WINDOW CTRL", "focus / min / max / close", {"control_window"}),
    ("web", "WEB SEARCH", "DDGS · DDG / Bing / Yahoo / Wiki", {"web_search"}),
    ("voice", "VOICE PIPELINE", "Whisper STT · Ollama · Piper", set()),
]

ALLOWLISTED_APPS: list[tuple[str, str, tuple[str, ...]]] = [
    ("notepad", "NOTEPAD", ("notepad", "note")),
    ("calc", "CALC", ("calculator", "calc")),
    ("explorer", "EXPLORER", ("explorer", "file explorer", "files")),
    ("vscode", "VS CODE", ("vscode", "vs code", "code", "visual studio code")),
    ("chrome", "CHROME", ("chrome", "google chrome")),
    ("brave", "BRAVE", ("brave", "brave browser")),
    ("word", "WORD 2016", ("word", "microsoft word", "ms word", "winword")),
    ("excel", "EXCEL 2016", ("excel", "microsoft excel", "ms excel")),
    ("github", "GITHUB", ("github desktop", "github")),
    ("netflix", "NETFLIX", ("netflix",)),
    ("loggy3", "LOGGY3", ("loggy 3", "loggy3", "loggy", "logi 3", "logi3", "logy 3")),
]


def pick_display_font(override: str) -> str:
    """Picks an installed wide/geometric sci-fi font, falling back to Bahnschrift."""
    installed = set(tkfont.families())
    if override and override in installed:
        return override
    for candidate in DISPLAY_FONT_CANDIDATES:
        if candidate in installed:
            return candidate
    return "Segoe UI"


def load_env_config() -> dict[str, str]:
    raw = dotenv_values(ENV_PATH) if ENV_PATH.is_file() else {}
    ollama_url = (raw.get("OLLAMA_URL") or "").strip().rstrip("/")
    ollama_model = (raw.get("OLLAMA_MODEL") or "qwen3.5:2b-q4_K_M").strip()
    whisper_model = (raw.get("WHISPER_MODEL") or "small.en").strip()
    piper_voice = (
        raw.get("PIPER_VOICE") or "voices/en_GB-northern_english_male-medium.onnx"
    ).strip()
    display_font = (raw.get("KIM_DISPLAY_FONT") or "").strip()
    default_think = (raw.get("KIM_THINK") or "0").strip().lower() in {"1", "true", "yes"}

    voice_path = Path(piper_voice)
    if not voice_path.is_absolute():
        voice_path = BASE_DIR / voice_path

    return {
        "ollama_url": ollama_url,
        "ollama_model": ollama_model,
        "whisper_model": whisper_model,
        "piper_voice_name": voice_path.name,
        "piper_voice_ok": "OK" if voice_path.is_file() else "MISSING",
        "display_font": display_font,
        "default_think": "1" if default_think else "0",
    }


def format_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"


def match_app_key(args_text: str) -> str | None:
    low = args_text.lower()
    for app_key, _label, aliases in ALLOWLISTED_APPS:
        if any(alias in low for alias in aliases):
            return app_key
    return None


def infer_fallback_state(line: str) -> tuple[str, str] | None:
    low = line.strip().lower()
    if not low:
        return None
    if any(k in low for k in ("traceback", "exception:", "error:", "failed to")):
        return "ERROR", line.strip()[:96]
    if any(k in low for k in ("recording", "listening", "speak now")):
        return "LISTENING", "CAPTURING MIC STREAM"
    if "transcrib" in low:
        return "TRANSCRIBING", "WHISPER DECODING AUDIO"
    if any(
        k in low
        for k in (
            "open_app",
            "web_search",
            "trash_item",
            "list_folder",
            "control_window",
            "create_folder",
            "create_text_file",
            "read_text_file",
            "move_or_rename",
        )
    ):
        return "TOOL EXEC", line.strip()[:96]
    if any(k in low for k in ("thinking", "generating", "ollama", "you:")):
        return "REASONING", "QWEN DISPATCHING RESPONSE"
    if any(k in low for k in ("speaking", "piper", "kim:")):
        return "SPEAKING", "PIPER TTS OUTPUT ACTIVE"
    if any(k in low for k in ("press enter", "enter to", "ready")):
        return "READY", "AWAITING COMMAND TRIGGER"
    return None


class KimHudPanel(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        self._env_cfg = load_env_config()
        self._display_family = pick_display_font(self._env_cfg["display_font"])
        self._think_enabled = self._env_cfg["default_think"] == "1"

        self.title("KIMBOT // TACTICAL CORE")
        self.geometry("1200x700")
        self.minsize(980, 620)
        self.configure(fg_color=BG_VOID)

        self._proc: subprocess.Popen[bytes] | None = None
        self._started_at: float | None = None
        self._stopping = False
        self._closing = False
        self._events: queue.Queue[tuple[str, str]] = queue.Queue()
        self._line_buf = ""

        self._state = "STANDBY"
        self._activity_text = "OFFLINE // PRESS START KIM TO BOOT PIPELINE"
        self._angle = 0.0
        self._pulse_phase = 0.0

        # Telemetry activity ring (28 bars, value 0..10 and peak kind)
        self._bar_values: deque[tuple[float, str]] = deque([(0.4, "idle")] * 28, maxlen=28)
        self._bucket_score = 0.0
        self._bucket_kind = "idle"
        self._last_bucket_at = time.monotonic()

        # Capability and app highlight timers
        self._cap_widgets: dict[str, tuple[ctk.CTkFrame, ctk.CTkLabel, ctk.CTkLabel]] = {}
        self._cap_flash_until: dict[str, float] = {}
        self._app_widgets: dict[str, tuple[ctk.CTkFrame, ctk.CTkLabel]] = {}
        self._app_flash_until: dict[str, float] = {}
        self._tool_calls_count = 0
        self._turns_count = 0

        # Fonts
        self._f_brand = ctk.CTkFont(family=self._display_family, size=22, weight="bold")
        self._f_head = ctk.CTkFont(family=self._display_family, size=11, weight="bold")
        self._f_btn = ctk.CTkFont(family=self._display_family, size=12, weight="bold")
        self._f_timer = ctk.CTkFont(family="Consolas", size=17, weight="bold")
        self._f_mono_sm = ctk.CTkFont(family="Consolas", size=10)
        self._f_mono = ctk.CTkFont(family="Consolas", size=11)
        self._f_mono_bold = ctk.CTkFont(family="Consolas", size=11, weight="bold")
        self._f_chip = ctk.CTkFont(family="Consolas", size=9, weight="bold")

        # Canvas item handles
        self._core_arc_outer = 0
        self._core_arc_mid = 0
        self._core_ring_pulse = 0
        self._core_dot = 0
        self._core_lbl_state = 0
        self._core_lbl_timer = 0
        self._core_lbl_sub = 0
        self._donut_arc_tools = 0
        self._donut_arc_apps = 0
        self._donut_val_lbl = 0

        self._build_ui()
        self._apply_env_specs()
        self._log_reasoning(
            f"[BOOT] UI ready · font={self._display_family} · think={'ON' if self._think_enabled else 'OFF'}\n",
            "meta",
        )
        self._log_reasoning(
            "[INFO] Start Kim to stream live Qwen tool decisions, args, and results.\n",
            "dim",
        )
        self._ping_ollama_async()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(70, self._drain_events)
        self.after(100, self._tick_visuals)

    # ---------- UI construction ----------

    def _panel(self, parent: tk.Misc, border: str = BORDER_DIM) -> ctk.CTkFrame:
        return ctk.CTkFrame(
            parent,
            fg_color=BG_PANEL,
            corner_radius=0,
            border_width=1,
            border_color=border,
        )

    def _section_bar(
        self, parent: ctk.CTkFrame, title: str, right_text: str = ""
    ) -> ctk.CTkFrame:
        bar = ctk.CTkFrame(parent, fg_color="#120B0A", corner_radius=0, height=24)
        bar.grid_columnconfigure(1, weight=1)
        ctk.CTkFrame(bar, fg_color=RED_CORE, width=3, height=16, corner_radius=0).grid(
            row=0, column=0, padx=(6, 6), pady=4, sticky="w"
        )
        ctk.CTkLabel(
            bar, text=title, font=self._f_head, text_color=TEXT_PRIMARY, anchor="w"
        ).grid(row=0, column=1, pady=3, sticky="w")
        if right_text:
            ctk.CTkLabel(
                bar, text=right_text, font=self._f_mono_sm, text_color=ORANGE_CORE, anchor="e"
            ).grid(row=0, column=2, padx=(0, 8), pady=3, sticky="e")
        return bar

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        self._build_header()
        self._build_body()
        self._build_bottom_deck()

    def _build_header(self) -> None:
        header = self._panel(self, border=BORDER_HOT)
        header.grid(row=0, column=0, padx=10, pady=(10, 6), sticky="ew")
        header.grid_columnconfigure(1, weight=1)

        # Left brand mark + logo title
        brand = ctk.CTkFrame(header, fg_color="transparent")
        brand.grid(row=0, column=0, padx=(12, 8), pady=8, sticky="w")

        ctk.CTkFrame(brand, fg_color=RED_CORE, width=5, height=34, corner_radius=0).grid(
            row=0, column=0, rowspan=2, padx=(0, 10)
        )
        ctk.CTkLabel(
            brand, text="KIMBOT // CORE", font=self._f_brand, text_color=TEXT_PRIMARY
        ).grid(row=0, column=1, sticky="w")
        self._header_sub = ctk.CTkLabel(
            brand,
            text=self._activity_text,
            font=self._f_mono_sm,
            text_color=ORANGE_CORE,
        )
        self._header_sub.grid(row=1, column=1, sticky="w")

        # Center status + uptime
        status_wrap = ctk.CTkFrame(header, fg_color="transparent")
        status_wrap.grid(row=0, column=1, padx=8, pady=8, sticky="e")

        self._badge_frame = ctk.CTkFrame(
            status_wrap,
            fg_color="#1A1110",
            corner_radius=0,
            border_width=1,
            border_color="#6E6563",
        )
        self._badge_frame.grid(row=0, column=0, padx=(0, 12))
        self._badge_dot = ctk.CTkLabel(
            self._badge_frame, text="●", font=self._f_mono_bold, text_color="#6E6563"
        )
        self._badge_dot.grid(row=0, column=0, padx=(8, 4), pady=4)
        self._badge_text = ctk.CTkLabel(
            self._badge_frame, text="STANDBY", font=self._f_head, text_color=TEXT_PRIMARY
        )
        self._badge_text.grid(row=0, column=1, padx=(0, 10), pady=4)

        self._timer_label = ctk.CTkLabel(
            status_wrap, text="00:00:00", font=self._f_timer, text_color=AMBER_HOT
        )
        self._timer_label.grid(row=0, column=1, padx=(0, 8))

        # Right control cluster
        controls = ctk.CTkFrame(header, fg_color="transparent")
        controls.grid(row=0, column=2, padx=(4, 12), pady=8, sticky="e")

        self._think_btn = ctk.CTkButton(
            controls,
            text="THINK: ON" if self._think_enabled else "THINK: OFF",
            font=self._f_chip,
            width=84,
            height=34,
            corner_radius=0,
            border_width=1,
            border_color=ORANGE_CORE if self._think_enabled else BORDER_DIM,
            fg_color="#2A120A" if self._think_enabled else BG_CHIP,
            hover_color="#3B180B",
            text_color=AMBER_HOT if self._think_enabled else TEXT_MUTED,
            command=self._toggle_think_mode,
        )
        self._think_btn.grid(row=0, column=0, padx=(0, 6))

        self._refresh_btn = ctk.CTkButton(
            controls,
            text="PING",
            font=self._f_chip,
            width=58,
            height=34,
            corner_radius=0,
            border_width=1,
            border_color=BORDER_DIM,
            fg_color=BG_CHIP,
            hover_color="#241412",
            text_color=TEXT_PRIMARY,
            command=self._refresh_details,
        )
        self._refresh_btn.grid(row=0, column=1, padx=(0, 6))

        self._talk_btn = ctk.CTkButton(
            controls,
            text="TALK / DONE",
            font=self._f_btn,
            width=116,
            height=34,
            corner_radius=0,
            border_width=1,
            border_color=ORANGE_DARK,
            fg_color="#241108",
            hover_color="#3D1C0B",
            text_color=AMBER_HOT,
            text_color_disabled=TEXT_DIM,
            state="disabled",
            command=self._send_enter,
        )
        self._talk_btn.grid(row=0, column=2, padx=(0, 6))

        self._toggle_btn = ctk.CTkButton(
            controls,
            text="START KIM",
            font=self._f_btn,
            width=126,
            height=36,
            corner_radius=0,
            border_width=1,
            border_color=ORANGE_CORE,
            fg_color=RED_CORE,
            hover_color="#CC1E14",
            text_color="#FFFFFF",
            command=self._toggle_kim,
        )
        self._toggle_btn.grid(row=0, column=3)

    def _build_body(self) -> None:
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.grid(row=1, column=0, padx=10, pady=(0, 6), sticky="nsew")
        body.grid_columnconfigure(0, weight=0, minsize=292)
        body.grid_columnconfigure(1, weight=0, minsize=272)
        body.grid_columnconfigure(2, weight=1, minsize=400)
        body.grid_rowconfigure(0, weight=1)

        self._build_left_column(body)
        self._build_center_column(body)
        self._build_right_column(body)

    def _build_left_column(self, parent: ctk.CTkFrame) -> None:
        left = ctk.CTkFrame(parent, fg_color="transparent")
        left.grid(row=0, column=0, padx=(0, 6), sticky="nsew")
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(1, weight=1)

        # Specs & ring card
        specs_card = self._panel(left)
        specs_card.grid(row=0, column=0, pady=(0, 6), sticky="ew")
        specs_card.grid_columnconfigure(0, weight=1)
        self._section_bar(specs_card, "SYSTEM SPECS", "LOCAL + TAILSCALE").grid(
            row=0, column=0, sticky="ew"
        )

        spec_inner = ctk.CTkFrame(specs_card, fg_color="transparent")
        spec_inner.grid(row=1, column=0, padx=8, pady=6, sticky="ew")
        spec_inner.grid_columnconfigure(1, weight=1)

        self._donut_canvas = tk.Canvas(
            spec_inner, width=82, height=82, bg=BG_PANEL, highlightthickness=0, bd=0
        )
        self._donut_canvas.grid(row=0, column=0, rowspan=5, padx=(0, 8), pady=2)
        self._init_donut_gauge()

        self._spec_llm = self._spec_row(spec_inner, 0, "LLM")
        self._spec_link = self._spec_row(spec_inner, 1, "LINK")
        self._spec_stt = self._spec_row(spec_inner, 2, "STT")
        self._spec_tts = self._spec_row(spec_inner, 3, "TTS")
        self._spec_pid = self._spec_row(spec_inner, 4, "PROC")

        # Capabilities inventory
        cap_card = self._panel(left)
        cap_card.grid(row=1, column=0, sticky="nsew")
        cap_card.grid_columnconfigure(0, weight=1)
        self._section_bar(cap_card, "CAPABILITIES", "9 TOOLS").grid(
            row=0, column=0, sticky="ew"
        )

        cap_list = ctk.CTkFrame(cap_card, fg_color="transparent")
        cap_list.grid(row=1, column=0, padx=8, pady=6, sticky="nsew")
        cap_list.grid_columnconfigure(0, weight=1)

        for idx, (cap_key, title, desc, _tools) in enumerate(CAPABILITY_GROUPS):
            row_frame = ctk.CTkFrame(
                cap_list,
                fg_color=BG_INSET,
                corner_radius=0,
                border_width=1,
                border_color=BORDER_DIM,
            )
            row_frame.grid(row=idx, column=0, pady=(0, 4), sticky="ew")
            row_frame.grid_columnconfigure(1, weight=1)

            bar_lbl = ctk.CTkLabel(
                row_frame, text="▍", font=self._f_mono_bold, text_color=RED_DARK
            )
            bar_lbl.grid(row=0, column=0, rowspan=2, padx=(5, 4), pady=2)

            title_lbl = ctk.CTkLabel(
                row_frame,
                text=title,
                font=self._f_mono_bold,
                text_color=TEXT_PRIMARY,
                anchor="w",
            )
            title_lbl.grid(row=0, column=1, pady=(2, 0), sticky="ew")

            ctk.CTkLabel(
                row_frame,
                text=desc,
                font=self._f_mono_sm,
                text_color=TEXT_MUTED,
                anchor="w",
            ).grid(row=1, column=1, pady=(0, 3), sticky="ew")

            self._cap_widgets[cap_key] = (row_frame, bar_lbl, title_lbl)

    def _spec_row(self, parent: ctk.CTkFrame, row: int, label: str) -> ctk.CTkLabel:
        cell = ctk.CTkFrame(parent, fg_color="transparent")
        cell.grid(row=row, column=1, sticky="ew", pady=1)
        cell.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(
            cell, text=f"{label:<4}", font=self._f_mono_sm, text_color=ORANGE_CORE, width=34, anchor="w"
        ).grid(row=0, column=0, sticky="w")
        val = ctk.CTkLabel(
            cell, text="—", font=self._f_mono_sm, text_color=TEXT_PRIMARY, anchor="w"
        )
        val.grid(row=0, column=1, sticky="ew")
        return val

    def _build_center_column(self, parent: ctk.CTkFrame) -> None:
        center = self._panel(parent, border=BORDER_HOT)
        center.grid(row=0, column=1, padx=(0, 6), sticky="nsew")
        center.grid_columnconfigure(0, weight=1)
        center.grid_rowconfigure(1, weight=1)

        self._section_bar(center, "NEURAL CORE", "LIVE").grid(row=0, column=0, sticky="ew")

        self._hud_canvas = tk.Canvas(
            center, width=250, height=236, bg=BG_PANEL, highlightthickness=0, bd=0
        )
        self._hud_canvas.grid(row=1, column=0, padx=6, pady=(6, 2))
        self._init_hud_core()

        # Quick counters bar under core
        counters = ctk.CTkFrame(center, fg_color=BG_INSET, corner_radius=0, border_width=1, border_color=BORDER_DIM)
        counters.grid(row=2, column=0, padx=8, pady=(0, 6), sticky="ew")
        counters.grid_columnconfigure((0, 1, 2), weight=1)

        self._cnt_turns = self._mini_stat(counters, 0, "TURNS", "0")
        self._cnt_tools = self._mini_stat(counters, 1, "TOOLS", "0")
        self._cnt_apps = self._mini_stat(counters, 2, "APPS", str(len(ALLOWLISTED_APPS)))

        # 11-App Allowlist Grid
        app_wrap = ctk.CTkFrame(center, fg_color="transparent")
        app_wrap.grid(row=3, column=0, padx=8, pady=(0, 8), sticky="ew")
        app_wrap.grid_columnconfigure((0, 1, 2), weight=1, uniform="apps")

        for idx, (app_key, app_label, _aliases) in enumerate(ALLOWLISTED_APPS):
            r, c = divmod(idx, 3)
            chip = ctk.CTkFrame(
                app_wrap,
                fg_color=BG_INSET,
                corner_radius=0,
                border_width=1,
                border_color=BORDER_DIM,
            )
            chip.grid(row=r, column=c, padx=2, pady=2, sticky="ew")
            lbl = ctk.CTkLabel(chip, text=app_label, font=self._f_chip, text_color=TEXT_MUTED)
            lbl.pack(padx=3, pady=3)
            self._app_widgets[app_key] = (chip, lbl)

        # Last cell shows safe scope tag so the 3x4 grid stays balanced
        guard = ctk.CTkFrame(
            app_wrap, fg_color="#1A0C09", corner_radius=0, border_width=1, border_color=RED_DARK
        )
        guard.grid(row=3, column=2, padx=2, pady=2, sticky="ew")
        ctk.CTkLabel(guard, text="SAFE MODE", font=self._f_chip, text_color=ORANGE_CORE).pack(
            padx=3, pady=3
        )

    def _mini_stat(self, parent: ctk.CTkFrame, col: int, label: str, initial: str) -> ctk.CTkLabel:
        box = ctk.CTkFrame(parent, fg_color="transparent")
        box.grid(row=0, column=col, pady=4, sticky="ew")
        ctk.CTkLabel(box, text=label, font=self._f_chip, text_color=TEXT_MUTED).pack()
        val = ctk.CTkLabel(box, text=initial, font=self._f_mono_bold, text_color=AMBER_HOT)
        val.pack()
        return val

    def _build_right_column(self, parent: ctk.CTkFrame) -> None:
        right = ctk.CTkFrame(parent, fg_color="transparent")
        right.grid(row=0, column=2, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(0, weight=1)

        # Dedicated Qwen reasoning & decision trace panel
        trace_card = self._panel(right, border=BORDER_HOT)
        trace_card.grid(row=0, column=0, pady=(0, 6), sticky="nsew")
        trace_card.grid_columnconfigure(0, weight=1)
        trace_card.grid_rowconfigure(1, weight=1)

        t_bar = self._section_bar(trace_card, "QWEN REASONING & DECISION TRACE")
        t_bar.grid(row=0, column=0, sticky="ew")
        ctk.CTkButton(
            t_bar,
            text="CLEAR",
            font=self._f_chip,
            width=54,
            height=18,
            corner_radius=0,
            border_width=1,
            border_color=BORDER_DIM,
            fg_color=BG_INSET,
            hover_color="#2A120E",
            text_color=TEXT_MUTED,
            command=self._clear_reasoning,
        ).grid(row=0, column=2, padx=(0, 6), pady=3, sticky="e")

        self._reasoning_box = ctk.CTkTextbox(
            trace_card,
            font=self._f_mono,
            fg_color=BG_INSET,
            text_color=TEXT_PRIMARY,
            corner_radius=0,
            border_width=0,
            wrap="word",
            state="disabled",
        )
        self._reasoning_box.grid(row=1, column=0, padx=6, pady=6, sticky="nsew")
        self._reasoning_box.tag_config("prompt", foreground="#FFFFFF")
        self._reasoning_box.tag_config("think", foreground=AMBER_HOT)
        self._reasoning_box.tag_config("tool", foreground=ORANGE_CORE)
        self._reasoning_box.tag_config("result", foreground="#D6CFCB")
        self._reasoning_box.tag_config("meta", foreground="#E06D44")
        self._reasoning_box.tag_config("err", foreground=RED_CORE)
        self._reasoning_box.tag_config("dim", foreground=TEXT_MUTED)

        # Activity telemetry bar chart
        chart_card = self._panel(right)
        chart_card.grid(row=1, column=0, sticky="ew")
        chart_card.grid_columnconfigure(0, weight=1)
        self._section_bar(chart_card, "PIPELINE TELEMETRY", "RED=TOOL/ERR · ORANGE=LLM/STT").grid(
            row=0, column=0, sticky="ew"
        )
        self._chart_canvas = tk.Canvas(
            chart_card, height=82, bg=BG_INSET, highlightthickness=0, bd=0
        )
        self._chart_canvas.grid(row=1, column=0, padx=6, pady=6, sticky="ew")

    def _build_bottom_deck(self) -> None:
        deck = self._panel(self)
        deck.grid(row=2, column=0, padx=10, pady=(0, 10), sticky="ew")
        deck.grid_columnconfigure(0, weight=1)

        l_bar = self._section_bar(deck, "LIVE SESSION LOG (kim.py)")
        l_bar.grid(row=0, column=0, sticky="ew")
        ctk.CTkButton(
            l_bar,
            text="CLEAR",
            font=self._f_chip,
            width=54,
            height=18,
            corner_radius=0,
            border_width=1,
            border_color=BORDER_DIM,
            fg_color=BG_INSET,
            hover_color="#2A120E",
            text_color=TEXT_MUTED,
            command=self._clear_session_log,
        ).grid(row=0, column=2, padx=(0, 6), pady=3, sticky="e")

        self._session_box = ctk.CTkTextbox(
            deck,
            height=110,
            font=self._f_mono_sm,
            fg_color=BG_INSET,
            text_color="#C9C2BF",
            corner_radius=0,
            border_width=0,
            wrap="word",
            state="disabled",
        )
        self._session_box.grid(row=1, column=0, padx=6, pady=(4, 6), sticky="ew")

        footer = ctk.CTkFrame(deck, fg_color="#0E0908", corner_radius=0, height=20)
        footer.grid(row=2, column=0, sticky="ew")
        footer.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            footer,
            text=f"ROOT: {BASE_DIR}  |  SAFETY: RECYCLE BIN ONLY · .ENV BLOCKED",
            font=self._f_mono_sm,
            text_color=TEXT_DIM,
            anchor="w",
        ).grid(row=0, column=0, padx=8, pady=2, sticky="w")
        self._footer_mode = ctk.CTkLabel(
            footer,
            text=f"FONT: {self._display_family}  |  THINK: {'ON' if self._think_enabled else 'OFF'}",
            font=self._f_mono_sm,
            text_color=TEXT_MUTED,
            anchor="e",
        )
        self._footer_mode.grid(row=0, column=1, padx=8, pady=2, sticky="e")

    # ---------- Canvas HUD primitives ----------

    def _init_donut_gauge(self) -> None:
        c = self._donut_canvas
        cx, cy = 41, 41
        c.create_oval(cx - 33, cy - 33, cx + 33, cy + 33, outline=BORDER_DIM, width=6)
        self._donut_arc_tools = c.create_arc(
            cx - 33, cy - 33, cx + 33, cy + 33, start=90, extent=-165, outline=RED_CORE, width=6, style=tk.ARC
        )
        self._donut_arc_apps = c.create_arc(
            cx - 33, cy - 33, cx + 33, cy + 33, start=-82, extent=-120, outline=ORANGE_CORE, width=6, style=tk.ARC
        )
        self._donut_val_lbl = c.create_text(
            cx, cy - 6, text="9 / 11", fill=TEXT_PRIMARY, font=("Consolas", 10, "bold")
        )
        c.create_text(cx, cy + 10, text="TOOLS/APPS", fill=TEXT_MUTED, font=("Consolas", 6))

    def _init_hud_core(self) -> None:
        c = self._hud_canvas
        cx, cy = 125, 118

        # Subtle crosshair reticle
        c.create_line(cx - 114, cy, cx - 72, cy, fill=BORDER_DIM, width=1)
        c.create_line(cx + 72, cy, cx + 114, cy, fill=BORDER_DIM, width=1)
        c.create_line(cx, cy - 110, cx, cy - 72, fill=BORDER_DIM, width=1)
        c.create_line(cx, cy + 72, cx, cy + 110, fill=BORDER_DIM, width=1)

        # Degree ticks around outer perimeter
        for deg in range(0, 360, 10):
            rad = math.radians(deg)
            major = deg % 30 == 0
            r_in = 98 if major else 102
            r_out = 109 if major else 106
            x1 = cx + math.cos(rad) * r_in
            y1 = cy + math.sin(rad) * r_in
            x2 = cx + math.cos(rad) * r_out
            y2 = cy + math.sin(rad) * r_out
            color = ORANGE_CORE if deg % 90 == 0 else (BORDER_HOT if major else BORDER_DIM)
            c.create_line(x1, y1, x2, y2, fill=color, width=2 if major else 1)

        # Corner framing ticks (DataV HUD style)
        for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            px, py = cx + sx * 116, cy + sy * 108
            c.create_line(px, py, px - sx * 12, py, fill=RED_CORE, width=2)
            c.create_line(px, py, px, py - sy * 12, fill=RED_CORE, width=2)

        # Static inner backing ring + rotating segments
        c.create_oval(cx - 91, cy - 91, cx + 91, cy + 91, outline="#1F1210", width=2)
        self._core_arc_outer = c.create_arc(
            cx - 91, cy - 91, cx + 91, cy + 91, start=0, extent=115, outline=RED_CORE, width=4, style=tk.ARC
        )
        self._core_arc_mid = c.create_arc(
            cx - 78, cy - 78, cx + 78, cy + 78, start=180, extent=150, outline=ORANGE_CORE, width=2, style=tk.ARC
        )
        self._core_ring_pulse = c.create_oval(
            cx - 60, cy - 60, cx + 60, cy + 60, outline=RED_DARK, width=2
        )
        self._core_dot = c.create_oval(cx + 87, cy - 4, cx + 95, cy + 4, fill=AMBER_HOT, outline="")

        self._core_lbl_state = c.create_text(
            cx, cy - 12, text="STANDBY", fill=TEXT_PRIMARY, font=(self._display_family, 13, "bold")
        )
        self._core_lbl_timer = c.create_text(
            cx, cy + 10, text="00:00:00", fill=AMBER_HOT, font=("Consolas", 11, "bold")
        )
        self._core_lbl_sub = c.create_text(
            cx, cy + 28, text="QWEN // IDLE", fill=TEXT_MUTED, font=("Consolas", 8)
        )

    def _draw_telemetry_chart(self) -> None:
        c = self._chart_canvas
        w = max(c.winfo_width(), 320)
        h = max(c.winfo_height(), 82)
        c.delete("all")

        # Horizontal hairline grid
        for frac in (0.25, 0.5, 0.75):
            y = int(h * frac)
            c.create_line(0, y, w, y, fill="#1B1211", width=1)

        n = len(self._bar_values)
        gap = 3
        bar_w = max(4, (w - gap * (n + 1)) / n)
        for idx, (val, kind) in enumerate(self._bar_values):
            x0 = gap + idx * (bar_w + gap)
            x1 = x0 + bar_w
            height = max(3, (min(val, 10.0) / 10.0) * (h - 14))
            y0 = h - 4 - height
            y1 = h - 4
            if kind == "tool":
                color = RED_CORE
            elif kind == "llm":
                color = ORANGE_CORE
            elif kind == "stt":
                color = AMBER_HOT
            else:
                color = "#321A17"
            c.create_rectangle(x0, y0, x1, y1, fill=color, outline="")

    # ---------- Visual ticks & highlights ----------

    def _push_metric(self, amount: float, kind: str) -> None:
        self._bucket_score = min(10.0, self._bucket_score + amount)
        priority = {"idle": 0, "stt": 1, "llm": 2, "tool": 3}
        if priority.get(kind, 0) >= priority.get(self._bucket_kind, 0):
            self._bucket_kind = kind

    def _flash_capability(self, cap_key: str, seconds: float = 2.6) -> None:
        self._cap_flash_until[cap_key] = time.monotonic() + seconds

    def _flash_app(self, app_key: str, seconds: float = 3.2) -> None:
        self._app_flash_until[app_key] = time.monotonic() + seconds

    def _tick_visuals(self) -> None:
        now = time.monotonic()
        color, short_lbl, speed = STATE_META.get(self._state, STATE_META["STANDBY"])
        running = self._proc is not None and not self._stopping

        # Advance rotating orbital arcs
        self._angle = (self._angle + speed) % 360.0
        self._pulse_phase = (self._pulse_phase + (0.28 if running else 0.08)) % (2 * math.pi)
        pulse_r = 60 + (math.sin(self._pulse_phase) * 4.5 if running else 0.0)
        cx, cy = 125, 118

        self._hud_canvas.itemconfigure(self._core_arc_outer, start=self._angle, outline=color)
        self._hud_canvas.itemconfigure(
            self._core_arc_mid, start=(-self._angle * 1.4) % 360.0, outline=ORANGE_CORE if running else BORDER_DIM
        )
        self._hud_canvas.coords(
            self._core_ring_pulse, cx - pulse_r, cy - pulse_r, cx + pulse_r, cy + pulse_r
        )
        self._hud_canvas.itemconfigure(
            self._core_ring_pulse, outline=color if running else RED_DARK
        )

        rad = math.radians(-self._angle)
        dx = cx + math.cos(rad) * 91
        dy = cy + math.sin(rad) * 91
        self._hud_canvas.coords(self._core_dot, dx - 3.5, dy - 3.5, dx + 3.5, dy + 3.5)
        self._hud_canvas.itemconfigure(self._core_dot, fill=AMBER_HOT if running else TEXT_DIM)

        self._hud_canvas.itemconfigure(self._core_lbl_state, text=short_lbl, fill=TEXT_PRIMARY if running else TEXT_MUTED)
        if self._started_at is not None and running:
            dur = format_duration(now - self._started_at)
            self._timer_label.configure(text=dur)
            self._hud_canvas.itemconfigure(self._core_lbl_timer, text=dur)
        else:
            self._hud_canvas.itemconfigure(self._core_lbl_timer, text="00:00:00")

        sub = f"{'THINK:ON' if self._think_enabled else 'THINK:OFF'} · {self._state}" if running else "QWEN // IDLE"
        self._hud_canvas.itemconfigure(self._core_lbl_sub, text=sub)

        # Roll telemetry bar every 1.2s
        if (now - self._last_bucket_at) >= 1.2:
            idle_floor = 1.0 + 0.6 * abs(math.sin(self._pulse_phase)) if running else 0.35
            val = max(self._bucket_score, idle_floor)
            self._bar_values.append((val, self._bucket_kind))
            self._bucket_score = 0.0
            self._bucket_kind = "idle"
            self._last_bucket_at = now
            self._draw_telemetry_chart()

        # Refresh capability & app highlight flashes
        for cap_key, (frame, bar_lbl, title_lbl) in self._cap_widgets.items():
            active = now < self._cap_flash_until.get(cap_key, 0.0)
            frame.configure(
                fg_color="#26100C" if active else BG_INSET,
                border_color=RED_CORE if active else BORDER_DIM,
            )
            bar_lbl.configure(text_color=AMBER_HOT if active else RED_DARK)
            title_lbl.configure(text_color=AMBER_HOT if active else TEXT_PRIMARY)

        for app_key, (chip, lbl) in self._app_widgets.items():
            active = now < self._app_flash_until.get(app_key, 0.0)
            chip.configure(
                fg_color="#2A1109" if active else BG_INSET,
                border_color=ORANGE_CORE if active else BORDER_DIM,
            )
            lbl.configure(text_color=AMBER_HOT if active else TEXT_MUTED)

        if not self._closing:
            delay = 100 if running else 250
            self.after(delay, self._tick_visuals)

    # ---------- Env + Ollama status ----------

    def _apply_env_specs(self) -> None:
        model = self._env_cfg["ollama_model"]
        self._spec_llm.configure(text=model[:24] + (".." if len(model) > 24 else ""))
        self._spec_stt.configure(text=self._env_cfg["whisper_model"])
        voice_name = self._env_cfg["piper_voice_name"]
        short_voice = voice_name[:17] + ".." if len(voice_name) > 19 else voice_name
        tts_ok = self._env_cfg["piper_voice_ok"] == "OK"
        self._spec_tts.configure(
            text=f"{short_voice} [{self._env_cfg['piper_voice_ok']}]",
            text_color=TEXT_PRIMARY if tts_ok else RED_CORE,
        )
        if not self._env_cfg["ollama_url"]:
            self._spec_link.configure(text="NO OLLAMA_URL", text_color=RED_CORE)
        else:
            self._spec_link.configure(text="PINGING...", text_color=AMBER_HOT)
        self._spec_pid.configure(
            text=f"PID {self._proc.pid}" if self._proc is not None else "IDLE"
        )

    def _refresh_details(self) -> None:
        self._env_cfg = load_env_config()
        self._apply_env_specs()
        self._ping_ollama_async()

    def _ping_ollama_async(self) -> None:
        url = self._env_cfg["ollama_url"]
        if not url:
            return

        def _worker() -> None:
            try:
                req = urllib.request.Request(f"{url}/api/tags", method="GET")
                with urllib.request.urlopen(req, timeout=2.5) as resp:
                    ok = resp.status == 200
            except (urllib.error.URLError, TimeoutError, OSError):
                ok = False
            host = url.replace("http://", "").replace("https://", "")
            self._events.put(("ollama", f"{int(ok)}|{host}"))

        threading.Thread(target=_worker, daemon=True).start()

    # ---------- State & logging helpers ----------

    def _set_state(self, state: str, detail: str | None = None) -> None:
        self._state = state if state in STATE_META else "READY"
        color, short_lbl, _speed = STATE_META[self._state]
        self._badge_frame.configure(border_color=color)
        self._badge_dot.configure(text_color=color)
        self._badge_text.configure(text=short_lbl)
        if detail is not None:
            self._activity_text = detail.upper()[:72]
            self._header_sub.configure(text=self._activity_text)

    def _log_reasoning(self, text: str, tag: str = "dim") -> None:
        self._reasoning_box.configure(state="normal")
        self._reasoning_box.insert("end", text, tag)
        self._reasoning_box.see("end")
        self._reasoning_box.configure(state="disabled")

    def _log_session(self, text: str) -> None:
        self._session_box.configure(state="normal")
        self._session_box.insert("end", text)
        self._session_box.see("end")
        self._session_box.configure(state="disabled")

    def _clear_reasoning(self) -> None:
        self._reasoning_box.configure(state="normal")
        self._reasoning_box.delete("1.0", "end")
        self._reasoning_box.configure(state="disabled")

    def _clear_session_log(self) -> None:
        self._session_box.configure(state="normal")
        self._session_box.delete("1.0", "end")
        self._session_box.configure(state="disabled")

    def _update_footer_mode(self) -> None:
        self._footer_mode.configure(
            text=f"FONT: {self._display_family}  |  THINK: {'ON' if self._think_enabled else 'OFF'}"
        )

    def _toggle_think_mode(self) -> None:
        self._think_enabled = not self._think_enabled
        if self._think_enabled:
            self._think_btn.configure(
                text="THINK: ON",
                border_color=ORANGE_CORE,
                fg_color="#2A120A",
                text_color=AMBER_HOT,
            )
        else:
            self._think_btn.configure(
                text="THINK: OFF",
                border_color=BORDER_DIM,
                fg_color=BG_CHIP,
                text_color=TEXT_MUTED,
            )
        self._update_footer_mode()
        if self._proc is not None:
            self._log_reasoning(
                f"[META] THINK set to {'ON' if self._think_enabled else 'OFF'} — restart Kim to apply.\n",
                "meta",
            )
        else:
            self._log_reasoning(
                f"[META] Next boot will launch with KIM_THINK={'1' if self._think_enabled else '0'}.\n",
                "meta",
            )

    # ---------- Subprocess control ----------

    def _toggle_kim(self) -> None:
        if self._stopping:
            return
        if self._proc is None:
            self._start_kim()
        else:
            self._stop_kim()

    def _start_kim(self) -> None:
        if not KIM_SCRIPT.is_file():
            self._set_state("ERROR", f"MISSING {KIM_SCRIPT.name}")
            self._log_reasoning(f"[ERR] Could not find {KIM_SCRIPT}\n", "err")
            return

        self._refresh_details()
        self._line_buf = ""
        self._tool_calls_count = 0
        self._turns_count = 0
        self._cnt_turns.configure(text="0")
        self._cnt_tools.configure(text="0")

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["KIM_THINK"] = "1" if self._think_enabled else "0"

        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            self._proc = subprocess.Popen(
                [sys.executable, "-u", str(KIM_SCRIPT)],
                cwd=str(BASE_DIR),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=0,
                env=env,
                creationflags=flags,
            )
        except Exception as exc:
            self._proc = None
            self._set_state("ERROR", f"BOOT FAILED: {exc}")
            self._log_reasoning(f"[ERR] Failed to start kim.py: {exc}\n", "err")
            return

        self._started_at = time.monotonic()
        self._spec_pid.configure(text=f"PID {self._proc.pid}", text_color=EMERALD_OK)
        self._toggle_btn.configure(
            text="STOP KIM",
            border_color=RED_CORE,
            fg_color="#2A0908",
            hover_color="#47100E",
            text_color=RED_CORE,
            state="normal",
        )
        self._talk_btn.configure(state="normal")
        self._set_state("BOOTING", "LOADING WHISPER / PIPER / OLLAMA")
        self._push_metric(4.0, "llm")
        self._log_session(f"\n=== SESSION START (PID {self._proc.pid}) ===\n")
        self._log_reasoning(
            f"[BOOT] kim.py PID {self._proc.pid} · model={self._env_cfg['ollama_model']} · "
            f"think={'ON' if self._think_enabled else 'OFF'}\n",
            "meta",
        )
        threading.Thread(target=self._read_stdout, args=(self._proc,), daemon=True).start()

    def _read_stdout(self, proc: subprocess.Popen[bytes]) -> None:
        stream = proc.stdout
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        try:
            if stream is not None:
                while True:
                    raw = stream.read(1024)
                    if not raw:
                        break
                    text = decoder.decode(raw)
                    if text:
                        self._events.put(("stdout", text.replace("\r\n", "\n").replace("\r", "\n")))
            tail = decoder.decode(b"", final=True)
            if tail:
                self._events.put(("stdout", tail.replace("\r\n", "\n").replace("\r", "\n")))
        except (OSError, ValueError):
            pass
        finally:
            code = proc.wait()
            self._events.put(("exit", str(code)))

    def _stop_kim(self) -> None:
        proc = self._proc
        if proc is None or self._stopping:
            return
        self._stopping = True
        self._set_state("STOPPING", "TERMINATING KIM.PY (LAUNCHED APPS KEPT OPEN)")
        self._toggle_btn.configure(text="STOPPING", state="disabled")
        self._talk_btn.configure(state="disabled")

        def _killer() -> None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except OSError:
                pass
            # Only terminates kim.py — never kills Word/Chrome/Loggy3/Netflix opened by Kim
            try:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
            except OSError:
                pass

        threading.Thread(target=_killer, daemon=True).start()

    def _send_enter(self) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            return
        try:
            proc.stdin.write(b"\n")
            proc.stdin.flush()
            self._log_session("[UI] ↵ ENTER\n")
            self._push_metric(2.0, "stt")
        except (BrokenPipeError, OSError) as exc:
            self._log_reasoning(f"[ERR] stdin write failed: {exc}\n", "err")

    # ---------- Structured event & reasoning parser ----------

    def _process_line(self, raw_line: str) -> None:
        line = raw_line.strip()
        if not line:
            return

        # Structured tags emitted by llm.py / kim.py
        if line.startswith("[STATE]"):
            payload = line[7:].strip()
            stage, detail = (
                (p.strip() for p in payload.split("|", 1))
                if "|" in payload
                else (payload, payload)
            )
            self._set_state(stage.upper(), detail)
            if stage.upper() in {"LISTENING", "TRANSCRIBING", "SPEAKING"}:
                self._flash_capability("voice")
                self._push_metric(3.0, "stt")
            return

        if line.startswith("[PROMPT]"):
            msg = line[8:].strip()
            self._turns_count += 1
            self._cnt_turns.configure(text=str(self._turns_count))
            self._set_state("REASONING", f"QWEN RECEIVED: {msg[:44]}")
            self._flash_capability("voice")
            self._push_metric(4.5, "llm")
            self._log_reasoning(f"\n▸ [PROMPT] {msg}\n", "prompt")
            return

        if line.startswith("[THINK]"):
            thought = line[7:].strip()
            if thought:
                self._set_state("REASONING", "QWEN INTERNAL THINKING")
                self._push_metric(1.6, "llm")
                self._log_reasoning(f"  [THINK] {thought}\n", "think")
            return

        if line.startswith("[TOOL_CALL]"):
            payload = line[11:].strip()
            tool_name, args_raw = (
                (p.strip() for p in payload.split("|", 1))
                if "|" in payload
                else (payload, "{}")
            )
            self._tool_calls_count += 1
            self._cnt_tools.configure(text=str(self._tool_calls_count))
            self._set_state("TOOL EXEC", f"RUNNING {tool_name}")
            self._push_metric(7.5, "tool")

            for cap_key, _title, _desc, tool_set in CAPABILITY_GROUPS:
                if tool_name in tool_set:
                    self._flash_capability(cap_key)
                    break

            if tool_name == "open_app":
                app_hit = match_app_key(args_raw)
                if app_hit is not None:
                    self._flash_app(app_hit)

            # Pretty-compact JSON arguments if valid
            try:
                args_fmt = json.dumps(json.loads(args_raw), ensure_ascii=False)
            except (json.JSONDecodeError, TypeError):
                args_fmt = args_raw
            self._log_reasoning(f"  [TOOL] {tool_name}({args_fmt})\n", "tool")
            return

        if line.startswith("[TOOL_RESULT]"):
            payload = line[13:].strip()
            self._push_metric(4.0, "tool")
            self._log_reasoning(f"  [RESULT] {payload[:240]}\n", "result")
            return

        if line.startswith("[LLM_STATS]"):
            self._log_reasoning(f"  [META] {line[11:].strip()}\n", "meta")
            return

        # Fallback: parse normal kim.py console lines without requiring edits first
        self._log_session(raw_line + "\n")
        low = line.lower()
        if low.startswith("you:"):
            self._turns_count += 1
            self._cnt_turns.configure(text=str(self._turns_count))
            self._log_reasoning(f"\n▸ [PROMPT] {line[4:].strip()}\n", "prompt")
            self._push_metric(4.0, "llm")
        elif low.startswith("kim:"):
            self._log_reasoning(f"  [REPLY] {line[4:].strip()}\n", "result")
            self._push_metric(3.0, "stt")
        elif "traceback" in low or "error:" in low or "exception:" in low:
            self._log_reasoning(f"  [ERR] {line}\n", "err")
            self._push_metric(8.0, "tool")

        inferred = infer_fallback_state(line)
        if inferred is not None:
            st, detail = inferred
            self._set_state(st, detail)
            if st in {"LISTENING", "TRANSCRIBING", "SPEAKING"}:
                self._flash_capability("voice")
            elif st == "TOOL EXEC":
                for cap_key, _title, _desc, tool_set in CAPABILITY_GROUPS:
                    if any(t in low for t in tool_set):
                        self._flash_capability(cap_key)
                app_hit = match_app_key(low)
                if app_hit is not None:
                    self._flash_app(app_hit)

    def _drain_events(self) -> None:
        try:
            while True:
                kind, payload = self._events.get_nowait()
                if kind == "ollama":
                    ok_flag, host = payload.split("|", 1)
                    if ok_flag == "1":
                        self._spec_link.configure(text=f"ONLINE · {host}", text_color=EMERALD_OK)
                    else:
                        self._spec_link.configure(text=f"OFFLINE · {host}", text_color=RED_CORE)
                elif kind == "stdout":
                    self._line_buf += payload
                    while "\n" in self._line_buf:
                        full_line, self._line_buf = self._line_buf.split("\n", 1)
                        self._process_line(full_line)
                    # Handle input("Press Enter...") prompts that lack a trailing newline
                    if self._line_buf.strip() and not self._line_buf.lstrip().startswith("["):
                        inferred = infer_fallback_state(self._line_buf)
                        if inferred is not None:
                            self._log_session(self._line_buf)
                            self._set_state(*inferred)
                            self._line_buf = ""
                elif kind == "exit":
                    self._handle_exit(payload)
        except queue.Empty:
            pass
        if not self._closing:
            self.after(70, self._drain_events)

    def _handle_exit(self, code: str) -> None:
        was_stopping = self._stopping
        self._proc = None
        self._started_at = None
        self._stopping = False

        self._spec_pid.configure(text="IDLE", text_color=TEXT_PRIMARY)
        self._toggle_btn.configure(
            text="START KIM",
            border_color=ORANGE_CORE,
            fg_color=RED_CORE,
            hover_color="#CC1E14",
            text_color="#FFFFFF",
            state="normal",
        )
        self._talk_btn.configure(state="disabled")
        self._timer_label.configure(text="00:00:00")

        if was_stopping or code == "0":
            self._set_state("STANDBY", "OFFLINE // PRESS START KIM TO BOOT PIPELINE")
            self._log_session("=== SESSION STOPPED ===\n")
            self._log_reasoning("[BOOT] Session terminated cleanly.\n", "dim")
        else:
            self._set_state("ERROR", f"EXITED WITH CODE {code}")
            self._log_session(f"=== EXITED WITH CODE {code} ===\n")
            self._log_reasoning(f"[ERR] kim.py exited unexpectedly (code {code}).\n", "err")

        if self._closing:
            self.destroy()

    def _on_close(self) -> None:
        if self._proc is None:
            self._closing = True
            self.destroy()
            return
        self._closing = True
        self._stop_kim()


if __name__ == "__main__":
    app = KimHudPanel()
    app.mainloop()
