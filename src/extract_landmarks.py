"""
extract_landmarks.py
--------------------
Converts the ASL Alphabet image dataset into a compact landmark feature file
(model/landmark_data.npz), then trains and saves the MLP model.

Dataset layout expected:
    dataset/
        asl_alphabet_train/
            asl_alphabet_train/
                A/  *.jpg
                B/  *.jpg
                …
                Z/  *.jpg

Run once before webcam inference:
    python src/extract_landmarks.py
"""

import os
import sys
import numpy as np
import cv2

# Allow imports from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.hand_detector import HandDetector  # noqa: E402

# ── Config ────────────────────────────────────────────────────────────────────
_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_DIR = os.path.join(
    _BASE, "dataset", "asl_alphabet_train", "asl_alphabet_train"
)
OUTPUT_NPZ = os.path.join(_BASE, "model", "landmark_data.npz")
MODEL_PATH = os.path.join(_BASE, "model", "asl_landmark_model.keras")

LABELS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
MAX_IMAGES_PER_CLASS = 500   # Increase for better accuracy; keep low for speed


# ── Extraction ────────────────────────────────────────────────────────────────
def extract():
    if not os.path.isdir(DATASET_DIR):
        print(
            f"\n[ERROR] Dataset not found at:\n  {DATASET_DIR}\n"
            "Please download and unzip the ASL Alphabet dataset from Kaggle.\n"
            "See README.md → Step 4 for instructions.\n"
        )
        sys.exit(1)

    detector = HandDetector(static_image_mode=True, min_detection_confidence=0.5)

    X, y = [], []
    total_processed = 0
    total_skipped = 0

    for class_idx, letter in enumerate(LABELS):
        class_dir = os.path.join(DATASET_DIR, letter)
        if not os.path.isdir(class_dir):
            print(f"  [WARN] Missing folder for class '{letter}', skipping.")
            continue

        image_files = [
            f for f in os.listdir(class_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ][:MAX_IMAGES_PER_CLASS]

        class_ok = 0
        for fname in image_files:
            img_path = os.path.join(class_dir, fname)
            frame = cv2.imread(img_path)
            if frame is None:
                continue

            _, results = detector.find_hands(frame, draw=False)
            landmarks = detector.extract_landmarks(results, frame.shape)

            if landmarks is not None:
                X.append(landmarks)
                y.append(class_idx)
                class_ok += 1
            else:
                total_skipped += 1

        total_processed += class_ok
        print(f"  {letter}: {class_ok}/{len(image_files)} images extracted")

    print(f"\nTotal extracted : {total_processed}")
    print(f"Total skipped   : {total_skipped} (no hand detected)")

    if total_processed == 0:
        print("[ERROR] No landmarks extracted. Check your dataset path.")
        sys.exit(1)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)

    os.makedirs(os.path.dirname(OUTPUT_NPZ), exist_ok=True)
    np.savez_compressed(OUTPUT_NPZ, X=X, y=y)
    print(f"\nSaved landmark data → {OUTPUT_NPZ}  (shape X={X.shape})")
    return OUTPUT_NPZ


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Step 1: Extract landmarks
    data_path = extract()

    # Step 2: Train model
    from src.predictor import train_and_save  # noqa: E402
    train_and_save(data_path, MODEL_PATH)

    print("\n✅  Done!  You can now run:  python run.py")
