"""
hand_detector.py
----------------
Handles hand detection and landmark extraction using MediaPipe.
Returns 21 hand landmarks (x, y, z) per hand for gesture recognition.
"""

import cv2
import mediapipe as mp
import numpy as np


class HandDetector:
    """
    Detects hands in a frame and extracts 21 3D landmarks per hand.

    Landmarks index reference (MediaPipe):
      0  = WRIST
      1-4  = THUMB (CMC → TIP)
      5-8  = INDEX FINGER
      9-12 = MIDDLE FINGER
      13-16 = RING FINGER
      17-20 = PINKY
    """

    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.5,
    ):
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_draw_styles = mp.solutions.drawing_styles

        self.hands = self.mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def find_hands(self, frame: np.ndarray, draw: bool = True):
        """
        Process a BGR frame, detect hands, optionally draw landmarks.

        Returns
        -------
        frame : np.ndarray
            Annotated frame (or original if draw=False).
        results : mediapipe results object
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.hands.process(rgb)
        rgb.flags.writeable = True

        if draw and results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_draw_styles.get_default_hand_landmarks_style(),
                    self.mp_draw_styles.get_default_hand_connections_style(),
                )
        return frame, results

    def extract_landmarks(self, results, frame_shape) -> np.ndarray | None:
        """
        Extract normalised landmark coordinates from MediaPipe results.

        Returns a flat numpy array of shape (63,) → 21 landmarks × (x, y, z)
        Coordinates are normalised relative to the bounding box of the hand
        so the feature vector is position-invariant.

        Returns None if no hand is detected.
        """
        if not results.multi_hand_landmarks:
            return None

        hand_landmarks = results.multi_hand_landmarks[0]
        h, w, _ = frame_shape

        # Collect raw pixel positions
        points = []
        for lm in hand_landmarks.landmark:
            points.append([lm.x * w, lm.y * h, lm.z * w])

        points = np.array(points, dtype=np.float32)

        # Normalize: translate so wrist (index 0) is origin
        points -= points[0]

        # Scale: divide by the max absolute value to bring into [-1, 1]
        scale = np.max(np.abs(points)) + 1e-6
        points /= scale

        return points.flatten()  # shape (63,)

    def get_bounding_box(self, results, frame_shape, padding: int = 20):
        """
        Return (x1, y1, x2, y2) bounding box around the detected hand.
        Returns None if no hand detected.
        """
        if not results.multi_hand_landmarks:
            return None

        h, w, _ = frame_shape
        hand_landmarks = results.multi_hand_landmarks[0]

        xs = [lm.x * w for lm in hand_landmarks.landmark]
        ys = [lm.y * h for lm in hand_landmarks.landmark]

        x1 = max(0, int(min(xs)) - padding)
        y1 = max(0, int(min(ys)) - padding)
        x2 = min(w, int(max(xs)) + padding)
        y2 = min(h, int(max(ys)) + padding)

        return x1, y1, x2, y2
