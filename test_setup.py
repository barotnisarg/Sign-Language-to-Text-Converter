"""
test_setup.py
-------------
Run this after installing dependencies to verify everything is working.

    python test_setup.py
"""

import sys
import os

print("=" * 50)
print("  ASL Project — Setup Verification")
print("=" * 50)

errors = []

# Python version
pv = sys.version_info
print(f"\n[1] Python version: {pv.major}.{pv.minor}.{pv.micro}", end="  ")
if pv.major == 3 and 9 <= pv.minor <= 11:
    print("✅")
else:
    print("⚠️  Recommended: Python 3.10")

# OpenCV
try:
    import cv2
    print(f"[2] OpenCV      : {cv2.__version__}  ✅")
except ImportError as e:
    print(f"[2] OpenCV      : ❌  {e}")
    errors.append("opencv-python")

# MediaPipe
try:
    import mediapipe as mp
    print(f"[3] MediaPipe   : {mp.__version__}  ✅")
except ImportError as e:
    print(f"[3] MediaPipe   : ❌  {e}")
    errors.append("mediapipe")

# TensorFlow
try:
    import tensorflow as tf
    print(f"[4] TensorFlow  : {tf.__version__}  ✅")
    # Check it runs on CPU
    x = tf.constant([[1.0, 2.0]])
    print(f"     TF CPU test : {x.numpy()}  ✅")
except ImportError as e:
    print(f"[4] TensorFlow  : ❌  {e}")
    errors.append("tensorflow")

# NumPy
try:
    import numpy as np
    print(f"[5] NumPy       : {np.__version__}  ✅")
except ImportError as e:
    print(f"[5] NumPy       : ❌  {e}")
    errors.append("numpy")

# scikit-learn
try:
    import sklearn
    print(f"[6] scikit-learn: {sklearn.__version__}  ✅")
except ImportError as e:
    print(f"[6] scikit-learn: ❌  {e}")
    errors.append("scikit-learn")

# Camera test (optional)
print("\n[7] Camera test …", end=" ")
try:
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        ret, _ = cap.read()
        cap.release()
        print("✅  Camera 0 accessible")
    else:
        print("⚠️  Camera 0 not found (OK if running headless)")
except Exception as e:
    print(f"⚠️  {e}")

# Dataset check
dataset_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "dataset", "asl_alphabet_train", "asl_alphabet_train"
)
print(f"\n[8] Dataset path: {dataset_path}")
if os.path.isdir(dataset_path):
    found = [d for d in os.listdir(dataset_path) if len(d) == 1 and d.isupper()]
    print(f"     Found {len(found)}/26 class folders  {'✅' if len(found) == 26 else '⚠️  Run: python download_dataset.py'}")
else:
    print("     ⚠️  Not found. Run:  python download_dataset.py")

# Model check
model_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "model", "asl_landmark_model.keras"
)
npz_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "model", "landmark_data.npz"
)
print(f"\n[9] Model file  : {model_path}")
if os.path.exists(model_path):
    print("     ✅  Model ready")
elif os.path.exists(npz_path):
    print("     ⚠️  Landmark data found but model not trained yet.")
    print("         Run:  python run.py --extract")
else:
    print("     ⚠️  Not found. Run:  python run.py --extract")

print("\n" + "=" * 50)
if errors:
    print(f"❌  Missing packages: {', '.join(errors)}")
    print("    Fix:  pip install -r requirements.txt")
else:
    print("✅  All dependencies OK!")
    print("\nNext steps:")
    print("  1. python download_dataset.py    ← download dataset")
    print("  2. python run.py --extract       ← train model")
    print("  3. python run.py                 ← start webcam")
print("=" * 50)
