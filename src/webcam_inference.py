"""
webcam_inference.py
-------------------
Real-time ASL sign language → text conversion using webcam.

Controls
--------
  SPACE  : Add current letter to sentence
  BACK   : Delete last character
  ENTER  : Clear sentence / start new
  Q / ESC: Quit
"""

import cv2
import numpy as np
import time
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.hand_detector import HandDetector
from src.predictor import GesturePredictor, LABELS


# ── Visual constants ──────────────────────────────────────────────────────────
FONT = cv2.FONT_HERSHEY_SIMPLEX
COLOR_GREEN  = (0, 220, 80)
COLOR_BLUE   = (255, 160, 0)
COLOR_WHITE  = (255, 255, 255)
COLOR_BLACK  = (0, 0, 0)
COLOR_RED    = (0, 60, 220)
COLOR_YELLOW = (0, 210, 255)
COLOR_PANEL  = (30, 30, 30)


# ── Helper: draw rounded rectangle ───────────────────────────────────────────
def draw_panel(img, x1, y1, x2, y2, color, alpha=0.7):
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


# ── Helper: confidence bar ────────────────────────────────────────────────────
def draw_confidence_bar(img, x, y, w, h, confidence, label):
    cv2.rectangle(img, (x, y), (x + w, y + h), (60, 60, 60), -1)
    bar_w = int(w * confidence)
    color = COLOR_GREEN if confidence > 0.75 else COLOR_YELLOW if confidence > 0.5 else COLOR_RED
    cv2.rectangle(img, (x, y), (x + bar_w, y + h), color, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), COLOR_WHITE, 1)
    cv2.putText(img, f"{label}  {confidence*100:.0f}%", (x + 5, y + h - 5),
                FONT, 0.45, COLOR_WHITE, 1)


# ── Main inference loop ───────────────────────────────────────────────────────
class WebcamInference:
    def __init__(
        self,
        camera_id: int = 0,
        confidence_threshold: float = 0.70,
        stable_frames: int = 15,       # frames a prediction must be stable before auto-adding
        auto_add: bool = False,        # set True to auto-type without pressing SPACE
    ):
        self.cam_id = camera_id
        self.stable_frames = stable_frames
        self.auto_add = auto_add

        print("[WebcamInference] Loading model …")
        self.detector = HandDetector(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
        )
        self.predictor = GesturePredictor(confidence_threshold=confidence_threshold)
        print("[WebcamInference] Ready.\n")

        # State
        self.sentence: str = ""
        self.current_letter: str = ""
        self.current_conf: float = 0.0
        self.stable_count: int = 0
        self.last_added_letter: str = ""
        self.fps: float = 0.0

    # ------------------------------------------------------------------
    def run(self):
        cap = cv2.VideoCapture(self.cam_id)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open camera {self.cam_id}")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        prev_time = time.time()

        print("Press  SPACE=add letter  BACKSPACE=delete  ENTER=clear  Q=quit")

        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Frame capture failed, retrying …")
                continue

            frame = cv2.flip(frame, 1)           # mirror for natural feel
            h, w = frame.shape[:2]

            # ── Detect & predict ─────────────────────────────────────
            frame, results = self.detector.find_hands(frame, draw=True)
            landmarks = self.detector.extract_landmarks(results, frame.shape)

            if landmarks is not None:
                letter, conf = self.predictor.predict(landmarks)
                top3 = self.predictor.top_k(landmarks, k=3)

                if letter == self.current_letter and letter != "?":
                    self.stable_count += 1
                else:
                    self.stable_count = 0
                    self.current_letter = letter

                self.current_conf = conf

                # Auto-add after stable_frames (optional)
                if (
                    self.auto_add
                    and self.stable_count >= self.stable_frames
                    and letter != self.last_added_letter
                    and letter != "?"
                ):
                    self.sentence += letter
                    self.last_added_letter = letter
                    self.stable_count = 0

                # Draw bounding box
                bbox = self.detector.get_bounding_box(results, frame.shape)
                if bbox:
                    x1, y1, x2, y2 = bbox
                    color = COLOR_GREEN if conf > 0.75 else COLOR_YELLOW
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"{letter} {conf*100:.0f}%",
                                (x1, y1 - 10), FONT, 0.9, color, 2)

                # Top-3 predictions panel (bottom-right)
                panel_x = w - 200
                draw_panel(frame, panel_x - 10, h - 120, w - 5, h - 5, COLOR_PANEL)
                cv2.putText(frame, "Top predictions:", (panel_x, h - 100),
                            FONT, 0.45, (180, 180, 180), 1)
                for i, (lbl, prob) in enumerate(top3):
                    draw_confidence_bar(frame, panel_x, h - 85 + i * 28,
                                        180, 22, prob, lbl)

                # Stability progress bar (shows fill as gesture held)
                progress = min(self.stable_count / self.stable_frames, 1.0)
                bar_len = int(w * 0.4 * progress)
                cv2.rectangle(frame, (10, h - 15), (10 + int(w * 0.4), h - 5),
                              (60, 60, 60), -1)
                cv2.rectangle(frame, (10, h - 15), (10 + bar_len, h - 5),
                              COLOR_BLUE, -1)
                cv2.putText(frame, "Hold steady …" if progress < 1.0 else "Stable!",
                            (15, h - 18), FONT, 0.45, COLOR_WHITE, 1)

            else:
                self.current_letter = ""
                self.current_conf = 0.0
                self.stable_count = 0
                cv2.putText(frame, "No hand detected", (20, h - 20),
                            FONT, 0.6, COLOR_RED, 2)

            # ── Top panel: sentence output ────────────────────────
            draw_panel(frame, 0, 0, w, 65, COLOR_PANEL)
            cv2.putText(frame, "ASL Sign Language → Text", (10, 20),
                        FONT, 0.55, (140, 140, 140), 1)

            # Show sentence (scroll if too long)
            display_sentence = self.sentence[-35:] if len(self.sentence) > 35 else self.sentence
            cv2.putText(frame, display_sentence + "|", (10, 52),
                        FONT, 1.1, COLOR_WHITE, 2)

            # ── FPS counter ───────────────────────────────────────
            now = time.time()
            self.fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            cv2.putText(frame, f"FPS: {self.fps:.1f}", (w - 90, 20),
                        FONT, 0.5, (140, 140, 140), 1)

            # ── Controls hint ─────────────────────────────────────
            hint = "SPACE=add  BKSP=del  ENTER=clear  Q=quit"
            cv2.putText(frame, hint, (10, h - 38), FONT, 0.42, (130, 130, 130), 1)

            cv2.imshow("Sign Language to Text", frame)

            # ── Keyboard handling ─────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):           # Q or ESC
                break
            elif key == 32:                     # SPACE → add current letter
                if self.current_letter and self.current_letter != "?":
                    self.sentence += self.current_letter
                    self.last_added_letter = self.current_letter
                    self.stable_count = 0
            elif key == 8:                      # BACKSPACE → delete last char
                self.sentence = self.sentence[:-1]
            elif key == 13:                     # ENTER → clear sentence
                self.sentence = ""
                self.last_added_letter = ""
            elif key == ord(" "):
                self.sentence += " "

        cap.release()
        cv2.destroyAllWindows()
        print(f"\n[WebcamInference] Final sentence: {self.sentence!r}")
