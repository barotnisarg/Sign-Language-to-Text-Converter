"""
gui_app.py
----------
Full-featured GUI for the ASL Sign Language → Text Conversion System.
Built with Tkinter (built into Python — no extra install needed).

Run:
    python gui_app.py
"""

import tkinter as tk
from tkinter import ttk, font as tkfont
import cv2
import numpy as np
from PIL import Image, ImageTk
import threading
import time
import os
import sys
import queue

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.hand_detector import HandDetector
from src.predictor import GesturePredictor, LABELS

# ── Color Palette ─────────────────────────────────────────────────────────────
BG_DARK      = "#0A0E1A"
BG_CARD      = "#111827"
BG_CARD2     = "#1A2235"
ACCENT_CYAN  = "#00D4FF"
ACCENT_GREEN = "#00FF88"
ACCENT_AMBER = "#FFB800"
ACCENT_RED   = "#FF4757"
TEXT_PRIMARY = "#F0F4FF"
TEXT_MUTED   = "#6B7A99"
TEXT_DIM     = "#3D4F6E"
BORDER       = "#1E2D45"
HIGHLIGHT    = "#0D2137"


class ASLApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("ASL Sign Language → Text  |  AI Vision System")
        self.root.configure(bg=BG_DARK)
        self.root.minsize(1100, 700)

        # ── State ─────────────────────────────────────────────────────
        self.sentence       = tk.StringVar(value="")
        self.current_letter = tk.StringVar(value="—")
        self.confidence_var = tk.DoubleVar(value=0.0)
        self.fps_var        = tk.StringVar(value="0.0")
        self.status_var     = tk.StringVar(value="Initializing…")
        self.camera_on      = False
        self.stable_count   = 0
        self.stable_needed  = 18
        self.last_letter    = ""
        self.history        = []       # list of completed words/letters
        self.top3           = []

        self.conf_threshold = tk.DoubleVar(value=0.70)
        self.camera_index   = tk.IntVar(value=0)
        self.auto_add       = tk.BooleanVar(value=False)

        self.frame_queue    = queue.Queue(maxsize=2)
        self._cap           = None
        self._thread        = None

        # ── Load model ────────────────────────────────────────────────
        self._build_ui()
        self.root.after(300, self._load_model_async)

    # ══════════════════════════════════════════════════════════════════
    #  UI CONSTRUCTION
    # ══════════════════════════════════════════════════════════════════
    def _build_ui(self):
        self.root.columnconfigure(0, weight=3)
        self.root.columnconfigure(1, weight=2)
        self.root.rowconfigure(1, weight=1)

        self._build_header()
        self._build_camera_panel()
        self._build_right_panel()
        self._build_status_bar()

    # ── Header ────────────────────────────────────────────────────────
    def _build_header(self):
        hdr = tk.Frame(self.root, bg=BG_CARD, height=64)
        hdr.grid(row=0, column=0, columnspan=2, sticky="ew")
        hdr.grid_propagate(False)

        # Left: logo + title
        left = tk.Frame(hdr, bg=BG_CARD)
        left.pack(side="left", padx=20, pady=10)

        canvas = tk.Canvas(left, width=36, height=36, bg=BG_CARD,
                           highlightthickness=0)
        canvas.pack(side="left", padx=(0, 12))
        canvas.create_oval(2, 2, 34, 34, fill=ACCENT_CYAN, outline="")
        canvas.create_text(18, 18, text="✋", font=("Segoe UI Emoji", 14))

        tk.Label(left, text="SignVision", font=("Georgia", 18, "bold"),
                 fg=TEXT_PRIMARY, bg=BG_CARD).pack(side="left")
        tk.Label(left, text="  ASL Real-Time Recognition",
                 font=("Courier New", 10), fg=TEXT_MUTED,
                 bg=BG_CARD).pack(side="left", pady=(4, 0))

        # Right: controls
        right = tk.Frame(hdr, bg=BG_CARD)
        right.pack(side="right", padx=20)

        self._cam_btn = self._make_btn(
            right, "▶  Start Camera", self._toggle_camera,
            bg=ACCENT_GREEN, fg=BG_DARK, width=16
        )
        self._cam_btn.pack(side="right", padx=6)

        self._make_btn(right, "⚙  Settings", self._open_settings,
                       bg=BG_CARD2, fg=TEXT_PRIMARY, width=12).pack(
            side="right", padx=6)

    # ── Camera panel (left) ───────────────────────────────────────────
    def _build_camera_panel(self):
        left = tk.Frame(self.root, bg=BG_DARK)
        left.grid(row=1, column=0, sticky="nsew", padx=(12, 6), pady=12)
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)

        # Camera feed card
        cam_card = tk.Frame(left, bg=BG_CARD, bd=0,
                            highlightbackground=BORDER, highlightthickness=1)
        cam_card.grid(row=0, column=0, sticky="nsew")
        cam_card.rowconfigure(1, weight=1)
        cam_card.columnconfigure(0, weight=1)

        # Card header
        cam_hdr = tk.Frame(cam_card, bg=BG_CARD2, height=36)
        cam_hdr.grid(row=0, column=0, sticky="ew")
        cam_hdr.grid_propagate(False)

        self._dot = tk.Label(cam_hdr, text="●", fg=TEXT_DIM,
                             font=("Courier", 10), bg=BG_CARD2)
        self._dot.pack(side="left", padx=(14, 6), pady=8)
        tk.Label(cam_hdr, text="LIVE FEED", font=("Courier New", 9, "bold"),
                 fg=TEXT_MUTED, bg=BG_CARD2).pack(side="left")

        self.fps_lbl = tk.Label(cam_hdr, textvariable=self.fps_var,
                                font=("Courier New", 9), fg=ACCENT_CYAN,
                                bg=BG_CARD2)
        self.fps_lbl.pack(side="right", padx=14)
        tk.Label(cam_hdr, text="FPS:", font=("Courier New", 9),
                 fg=TEXT_MUTED, bg=BG_CARD2).pack(side="right")

        # Video canvas
        self.video_canvas = tk.Canvas(cam_card, bg="#050810",
                                      highlightthickness=0)
        self.video_canvas.grid(row=1, column=0, sticky="nsew",
                               padx=2, pady=2)
        self._placeholder()

        # Sentence output below camera
        sent_frame = tk.Frame(left, bg=BG_CARD,
                              highlightbackground=BORDER, highlightthickness=1)
        sent_frame.grid(row=1, column=0, sticky="ew", pady=(8, 0))

        tk.Label(sent_frame, text="OUTPUT TEXT",
                 font=("Courier New", 8, "bold"),
                 fg=TEXT_MUTED, bg=BG_CARD).pack(anchor="w", padx=14, pady=(10, 2))

        self.sentence_lbl = tk.Label(
            sent_frame, textvariable=self.sentence,
            font=("Georgia", 22, "bold"),
            fg=TEXT_PRIMARY, bg=BG_CARD,
            anchor="w", wraplength=580, justify="left",
            pady=8
        )
        self.sentence_lbl.pack(fill="x", padx=14)

        # Keyboard row
        kb = tk.Frame(sent_frame, bg=BG_CARD)
        kb.pack(fill="x", padx=10, pady=(6, 12))

        btns = [
            ("＋ Add Letter", self._add_letter, ACCENT_CYAN, BG_DARK),
            ("⎵  Space",     self._add_space,  BG_CARD2,   TEXT_PRIMARY),
            ("⌫  Delete",    self._delete_char, BG_CARD2,   TEXT_PRIMARY),
            ("✕  Clear",     self._clear_all,   ACCENT_RED,  TEXT_PRIMARY),
            ("📋 Copy",      self._copy_text,   BG_CARD2,   TEXT_PRIMARY),
        ]
        for txt, cmd, bg, fg in btns:
            self._make_btn(kb, txt, cmd, bg=bg, fg=fg,
                           width=11).pack(side="left", padx=4)

    # ── Right panel ───────────────────────────────────────────────────
    def _build_right_panel(self):
        right = tk.Frame(self.root, bg=BG_DARK)
        right.grid(row=1, column=1, sticky="nsew", padx=(6, 12), pady=12)
        right.columnconfigure(0, weight=1)

        # ── Big letter card ───────────────────────────────────────────
        letter_card = tk.Frame(right, bg=BG_CARD,
                               highlightbackground=BORDER, highlightthickness=1)
        letter_card.grid(row=0, column=0, sticky="ew", pady=(0, 8))

        tk.Label(letter_card, text="DETECTED SIGN",
                 font=("Courier New", 8, "bold"),
                 fg=TEXT_MUTED, bg=BG_CARD).pack(pady=(12, 0))

        self.big_letter = tk.Label(
            letter_card, textvariable=self.current_letter,
            font=("Georgia", 96, "bold"),
            fg=ACCENT_CYAN, bg=BG_CARD
        )
        self.big_letter.pack()

        # Confidence bar
        conf_frame = tk.Frame(letter_card, bg=BG_CARD)
        conf_frame.pack(fill="x", padx=20, pady=(0, 6))

        tk.Label(conf_frame, text="Confidence",
                 font=("Courier New", 8), fg=TEXT_MUTED,
                 bg=BG_CARD).pack(anchor="w")

        self.conf_canvas = tk.Canvas(conf_frame, height=8, bg=TEXT_DIM,
                                     highlightthickness=0)
        self.conf_canvas.pack(fill="x", pady=(2, 0))
        self._conf_rect = self.conf_canvas.create_rectangle(
            0, 0, 0, 8, fill=ACCENT_CYAN, outline="")

        self.conf_pct = tk.Label(conf_frame, text="0%",
                                 font=("Courier New", 9, "bold"),
                                 fg=ACCENT_CYAN, bg=BG_CARD)
        self.conf_pct.pack(anchor="e")

        # Stability bar
        stab_frame = tk.Frame(letter_card, bg=BG_CARD)
        stab_frame.pack(fill="x", padx=20, pady=(0, 14))

        tk.Label(stab_frame, text="Stability",
                 font=("Courier New", 8), fg=TEXT_MUTED,
                 bg=BG_CARD).pack(anchor="w")

        self.stab_canvas = tk.Canvas(stab_frame, height=8, bg=TEXT_DIM,
                                     highlightthickness=0)
        self.stab_canvas.pack(fill="x", pady=(2, 0))
        self._stab_rect = self.stab_canvas.create_rectangle(
            0, 0, 0, 8, fill=ACCENT_GREEN, outline="")

        # ── Top-3 predictions ─────────────────────────────────────────
        top3_card = tk.Frame(right, bg=BG_CARD,
                             highlightbackground=BORDER, highlightthickness=1)
        top3_card.grid(row=1, column=0, sticky="ew", pady=(0, 8))

        tk.Label(top3_card, text="TOP PREDICTIONS",
                 font=("Courier New", 8, "bold"),
                 fg=TEXT_MUTED, bg=BG_CARD).pack(anchor="w",
                                                  padx=14, pady=(10, 6))

        self.top3_bars = []
        colors = [ACCENT_CYAN, ACCENT_GREEN, ACCENT_AMBER]
        for i in range(3):
            row = tk.Frame(top3_card, bg=BG_CARD)
            row.pack(fill="x", padx=14, pady=3)

            lbl = tk.Label(row, text="—", width=3,
                           font=("Courier New", 12, "bold"),
                           fg=colors[i], bg=BG_CARD, anchor="w")
            lbl.pack(side="left")

            bar_bg = tk.Canvas(row, height=18, bg=BG_CARD2,
                               highlightthickness=0)
            bar_bg.pack(side="left", fill="x", expand=True, padx=(6, 0))
            bar_rect = bar_bg.create_rectangle(0, 0, 0, 18,
                                               fill=colors[i], outline="")
            pct_lbl = tk.Label(row, text="0%", width=5,
                               font=("Courier New", 9),
                               fg=colors[i], bg=BG_CARD, anchor="e")
            pct_lbl.pack(side="right")

            self.top3_bars.append((lbl, bar_bg, bar_rect, pct_lbl))

        tk.Frame(top3_card, bg=BG_CARD, height=8).pack()

        # ── History / word log ────────────────────────────────────────
        hist_card = tk.Frame(right, bg=BG_CARD,
                             highlightbackground=BORDER, highlightthickness=1)
        hist_card.grid(row=2, column=0, sticky="nsew", pady=(0, 0))
        right.rowconfigure(2, weight=1)

        hdr_row = tk.Frame(hist_card, bg=BG_CARD)
        hdr_row.pack(fill="x", padx=14, pady=(10, 4))

        tk.Label(hdr_row, text="LETTER HISTORY",
                 font=("Courier New", 8, "bold"),
                 fg=TEXT_MUTED, bg=BG_CARD).pack(side="left")

        self._make_btn(hdr_row, "Clear", self._clear_history,
                       bg=BG_CARD2, fg=TEXT_MUTED, width=6,
                       padx=6, pady=2).pack(side="right")

        self.history_text = tk.Text(
            hist_card, bg=BG_DARK, fg=TEXT_PRIMARY,
            font=("Courier New", 10), relief="flat",
            state="disabled", wrap="word",
            insertbackground=ACCENT_CYAN,
            selectbackground=HIGHLIGHT,
            highlightthickness=0
        )
        self.history_text.pack(fill="both", expand=True,
                               padx=10, pady=(0, 10))

        # Tag styles for history
        self.history_text.tag_configure("letter",
                                        foreground=ACCENT_CYAN,
                                        font=("Courier New", 11, "bold"))
        self.history_text.tag_configure("time",
                                        foreground=TEXT_DIM,
                                        font=("Courier New", 8))

    # ── Status bar ────────────────────────────────────────────────────
    def _build_status_bar(self):
        bar = tk.Frame(self.root, bg=BG_CARD2, height=28)
        bar.grid(row=2, column=0, columnspan=2, sticky="ew")
        bar.grid_propagate(False)

        self._status_dot = tk.Label(bar, text="●", fg=ACCENT_AMBER,
                                    font=("Courier", 9), bg=BG_CARD2)
        self._status_dot.pack(side="left", padx=(14, 4), pady=6)

        tk.Label(bar, textvariable=self.status_var,
                 font=("Courier New", 9), fg=TEXT_MUTED,
                 bg=BG_CARD2).pack(side="left")

        tk.Label(bar, text="SPACE = Add  |  BACKSPACE = Delete  |  ENTER = Clear",
                 font=("Courier New", 8), fg=TEXT_DIM,
                 bg=BG_CARD2).pack(side="right", padx=14)

    # ══════════════════════════════════════════════════════════════════
    #  MODEL LOADING
    # ══════════════════════════════════════════════════════════════════
    def _load_model_async(self):
        self.status_var.set("Loading AI model…")

        def _load():
            try:
                self.detector = HandDetector(
                    static_image_mode=False,
                    max_num_hands=1,
                    min_detection_confidence=0.7,
                )
                self.predictor = GesturePredictor(
                    confidence_threshold=self.conf_threshold.get()
                )
                self.root.after(0, self._on_model_ready)
            except Exception as e:
                self.root.after(0, lambda: self._on_model_error(str(e)))

        threading.Thread(target=_load, daemon=True).start()

    def _on_model_ready(self):
        self.status_var.set("Model loaded — ready. Click ▶ Start Camera.")
        self._status_dot.config(fg=ACCENT_GREEN)
        self._cam_btn.config(state="normal")
        self.root.bind("<space>",     lambda e: self._add_letter())
        self.root.bind("<BackSpace>", lambda e: self._delete_char())
        self.root.bind("<Return>",    lambda e: self._clear_all())

    def _on_model_error(self, msg):
        self.status_var.set(f"⚠ Model error: {msg[:80]}")
        self._status_dot.config(fg=ACCENT_RED)

    # ══════════════════════════════════════════════════════════════════
    #  CAMERA
    # ══════════════════════════════════════════════════════════════════
    def _toggle_camera(self):
        if not self.camera_on:
            self._start_camera()
        else:
            self._stop_camera()

    def _start_camera(self):
        self._cap = cv2.VideoCapture(self.camera_index.get())
        if not self._cap.isOpened():
            self.status_var.set("⚠ Cannot open camera. Check index in Settings.")
            return

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.camera_on = True
        self._cam_btn.config(text="⏹  Stop Camera", bg=ACCENT_RED)
        self._dot.config(fg=ACCENT_GREEN)
        self.status_var.set("Camera running — show your hand sign!")
        self._status_dot.config(fg=ACCENT_GREEN)

        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        self._update_frame()

    def _stop_camera(self):
        self.camera_on = False
        if self._cap:
            self._cap.release()
        self._cam_btn.config(text="▶  Start Camera", bg=ACCENT_GREEN,
                             fg=BG_DARK)
        self._dot.config(fg=TEXT_DIM)
        self.status_var.set("Camera stopped.")
        self.current_letter.set("—")
        self.confidence_var.set(0)
        self._placeholder()

    def _capture_loop(self):
        """Runs in background thread: reads frames and does inference."""
        prev = time.time()
        while self.camera_on:
            ret, frame = self._cap.read()
            if not ret:
                continue

            frame = cv2.flip(frame, 1)
            frame, results = self.detector.find_hands(frame, draw=True)
            landmarks = self.detector.extract_landmarks(results, frame.shape)

            letter, conf, top3 = "—", 0.0, []

            if landmarks is not None:
                letter, conf = self.predictor.predict(landmarks)
                top3 = self.predictor.top_k(landmarks, k=3)

                # Stability tracking
                if letter == self.last_letter and letter != "?":
                    self.stable_count = min(self.stable_count + 1,
                                            self.stable_needed)
                else:
                    self.stable_count = 0
                    self.last_letter = letter

                # Auto-add
                if (self.auto_add.get()
                        and self.stable_count >= self.stable_needed
                        and letter not in ("?", "—")):
                    self.root.after(0, self._add_letter)
                    self.stable_count = 0

                # Draw bbox
                bbox = self.detector.get_bounding_box(results, frame.shape)
                if bbox:
                    x1, y1, x2, y2 = bbox
                    col = (0, 220, 80) if conf > 0.75 else (0, 200, 255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                    cv2.putText(frame, f"{letter}  {conf*100:.0f}%",
                                (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                                0.9, col, 2)

                # Stability bar overlay
                prog = self.stable_count / self.stable_needed
                bar_w = int(frame.shape[1] * prog)
                cv2.rectangle(frame, (0, frame.shape[0] - 8),
                              (bar_w, frame.shape[0]),
                              (0, 255, 136), -1)

            now = time.time()
            fps = 1.0 / max(now - prev, 1e-6)
            prev = now

            # Put data into queue for UI thread
            if not self.frame_queue.full():
                self.frame_queue.put((frame, letter, conf, top3, fps))

        # Clear queue on stop
        while not self.frame_queue.empty():
            self.frame_queue.get_nowait()

    def _update_frame(self):
        """Called on UI thread to pull latest frame from queue."""
        if not self.camera_on:
            return

        try:
            frame, letter, conf, top3, fps = self.frame_queue.get_nowait()

            # Resize to canvas
            cw = self.video_canvas.winfo_width() or 580
            ch = self.video_canvas.winfo_height() or 400
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb).resize(
                (cw, ch), Image.LANCZOS)
            photo = ImageTk.PhotoImage(pil_img)

            self.video_canvas.create_image(0, 0, anchor="nw", image=photo)
            self.video_canvas._photo = photo   # prevent GC

            # Update widgets
            self.current_letter.set(letter if letter not in ("?", "") else "?")
            self._update_conf_bar(conf)
            self._update_stab_bar(self.stable_count / self.stable_needed)
            self._update_top3(top3)
            self.fps_var.set(f"{fps:.1f}")

            # Letter colour by confidence
            if conf > 0.8:
                self.big_letter.config(fg=ACCENT_GREEN)
            elif conf > 0.6:
                self.big_letter.config(fg=ACCENT_CYAN)
            else:
                self.big_letter.config(fg=ACCENT_AMBER)

        except queue.Empty:
            pass

        self.root.after(16, self._update_frame)   # ~60 Hz UI refresh

    # ══════════════════════════════════════════════════════════════════
    #  BAR UPDATES
    # ══════════════════════════════════════════════════════════════════
    def _update_conf_bar(self, conf: float):
        self.conf_canvas.update_idletasks()
        w = self.conf_canvas.winfo_width()
        bar_w = int(w * conf)
        color = (ACCENT_GREEN if conf > 0.8
                 else ACCENT_AMBER if conf > 0.6
                 else ACCENT_RED)
        self.conf_canvas.coords(self._conf_rect, 0, 0, bar_w, 8)
        self.conf_canvas.itemconfig(self._conf_rect, fill=color)
        self.conf_pct.config(text=f"{conf*100:.0f}%", fg=color)

    def _update_stab_bar(self, progress: float):
        self.stab_canvas.update_idletasks()
        w = self.stab_canvas.winfo_width()
        bar_w = int(w * min(progress, 1.0))
        color = ACCENT_GREEN if progress >= 1.0 else ACCENT_CYAN
        self.stab_canvas.coords(self._stab_rect, 0, 0, bar_w, 8)
        self.stab_canvas.itemconfig(self._stab_rect, fill=color)

    def _update_top3(self, top3: list):
        for i, (lbl_w, bar_bg, bar_rect, pct_w) in enumerate(self.top3_bars):
            if i < len(top3):
                letter, prob = top3[i]
                lbl_w.config(text=letter)
                bar_bg.update_idletasks()
                bw = bar_bg.winfo_width()
                bar_bg.coords(bar_rect, 0, 0, int(bw * prob), 18)
                pct_w.config(text=f"{prob*100:.0f}%")
            else:
                lbl_w.config(text="—")
                bar_bg.coords(bar_rect, 0, 0, 0, 18)
                pct_w.config(text="0%")

    # ══════════════════════════════════════════════════════════════════
    #  TEXT ACTIONS
    # ══════════════════════════════════════════════════════════════════
    def _add_letter(self):
        letter = self.current_letter.get()
        if letter and letter not in ("—", "?"):
            self.sentence.set(self.sentence.get() + letter)
            self._log_history(letter)
            self.stable_count = 0

    def _add_space(self):
        self.sentence.set(self.sentence.get() + " ")

    def _delete_char(self):
        s = self.sentence.get()
        if s:
            self.sentence.set(s[:-1])

    def _clear_all(self):
        self.sentence.set("")

    def _copy_text(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.sentence.get())
        self.status_var.set("✓ Copied to clipboard!")
        self.root.after(2000, lambda: self.status_var.set("Camera running"))

    def _log_history(self, letter: str):
        ts = time.strftime("%H:%M:%S")
        self.history_text.config(state="normal")
        self.history_text.insert("end", f"[{ts}]  ", "time")
        self.history_text.insert("end", f"{letter}\n", "letter")
        self.history_text.see("end")
        self.history_text.config(state="disabled")

    def _clear_history(self):
        self.history_text.config(state="normal")
        self.history_text.delete("1.0", "end")
        self.history_text.config(state="disabled")

    # ══════════════════════════════════════════════════════════════════
    #  SETTINGS WINDOW
    # ══════════════════════════════════════════════════════════════════
    def _open_settings(self):
        win = tk.Toplevel(self.root)
        win.title("Settings")
        win.configure(bg=BG_DARK)
        win.resizable(False, False)
        win.grab_set()

        tk.Label(win, text="⚙  Settings", font=("Georgia", 14, "bold"),
                 fg=TEXT_PRIMARY, bg=BG_DARK).pack(padx=30, pady=(20, 14))

        def row(label, widget_fn):
            f = tk.Frame(win, bg=BG_DARK)
            f.pack(fill="x", padx=30, pady=6)
            tk.Label(f, text=label, width=22, anchor="w",
                     font=("Courier New", 10), fg=TEXT_MUTED,
                     bg=BG_DARK).pack(side="left")
            widget_fn(f)

        def make_scale(parent, var, from_, to, fmt):
            tk.Scale(parent, variable=var, from_=from_, to=to,
                     resolution=0.05, orient="horizontal",
                     bg=BG_DARK, fg=TEXT_PRIMARY, troughcolor=BG_CARD2,
                     highlightthickness=0, activebackground=ACCENT_CYAN,
                     length=180).pack(side="left")
            tk.Label(parent, textvariable=var, width=5,
                     font=("Courier New", 9), fg=ACCENT_CYAN,
                     bg=BG_DARK).pack(side="left", padx=6)

        row("Confidence threshold",
            lambda p: make_scale(p, self.conf_threshold, 0.3, 1.0, ".2f"))

        def cam_row(parent):
            tk.Spinbox(parent, from_=0, to=5,
                       textvariable=self.camera_index, width=4,
                       bg=BG_CARD2, fg=TEXT_PRIMARY,
                       buttonbackground=BG_CARD2,
                       highlightthickness=0,
                       font=("Courier New", 11)).pack(side="left")

        row("Camera index", cam_row)

        def auto_row(parent):
            tk.Checkbutton(parent, variable=self.auto_add,
                           text="Auto-add letter when stable",
                           bg=BG_DARK, fg=TEXT_MUTED,
                           selectcolor=BG_CARD2,
                           activebackground=BG_DARK,
                           font=("Courier New", 9)).pack(side="left")

        row("Auto-add mode", auto_row)

        tk.Frame(win, bg=BORDER, height=1).pack(fill="x",
                                                padx=30, pady=14)

        self._make_btn(win, "Apply & Close", win.destroy,
                       bg=ACCENT_CYAN, fg=BG_DARK,
                       width=20).pack(pady=(0, 20))

    # ══════════════════════════════════════════════════════════════════
    #  HELPERS
    # ══════════════════════════════════════════════════════════════════
    def _make_btn(self, parent, text, command, bg=BG_CARD2,
                  fg=TEXT_PRIMARY, width=14, padx=10, pady=6):
        btn = tk.Button(
            parent, text=text, command=command,
            bg=bg, fg=fg, activebackground=bg,
            activeforeground=fg, relief="flat",
            font=("Courier New", 9, "bold"),
            cursor="hand2", padx=padx, pady=pady,
            width=width, bd=0
        )
        btn.bind("<Enter>", lambda e: btn.config(bg=self._lighten(bg)))
        btn.bind("<Leave>", lambda e: btn.config(bg=bg))
        return btn

    @staticmethod
    def _lighten(hex_color: str) -> str:
        """Lighten a hex color slightly for hover effect."""
        try:
            r = min(255, int(hex_color[1:3], 16) + 25)
            g = min(255, int(hex_color[3:5], 16) + 25)
            b = min(255, int(hex_color[5:7], 16) + 25)
            return f"#{r:02x}{g:02x}{b:02x}"
        except Exception:
            return hex_color

    def _placeholder(self):
        """Show placeholder when camera is off."""
        self.video_canvas.delete("all")
        w = self.video_canvas.winfo_width() or 580
        h = self.video_canvas.winfo_height() or 400
        self.video_canvas.create_rectangle(0, 0, w, h, fill="#050810")
        self.video_canvas.create_text(
            w // 2, h // 2 - 20, text="📷",
            font=("Segoe UI Emoji", 40), fill=TEXT_DIM)
        self.video_canvas.create_text(
            w // 2, h // 2 + 36,
            text="Click ▶ Start Camera to begin",
            font=("Courier New", 12), fill=TEXT_DIM)

    def on_close(self):
        self.camera_on = False
        if self._cap:
            self._cap.release()
        self.root.destroy()


# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    root = tk.Tk()
    root.geometry("1150x750")

    app = ASLApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()


if __name__ == "__main__":
    main()