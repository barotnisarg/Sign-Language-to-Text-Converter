"""
run.py
------
Entry point for the ASL Sign Language → Text Conversion System.

Usage
-----
  python run.py              # start webcam inference (default)
  python run.py --extract    # extract landmarks + train model first
  python run.py --camera 1   # use a different camera index
  python run.py --auto       # auto-type letters without pressing SPACE
  python run.py --help       # show help
"""

import argparse
import os
import sys


def main():
    parser = argparse.ArgumentParser(
        description="ASL Sign Language to Text — Real-time Webcam System"
    )
    parser.add_argument(
        "--extract", action="store_true",
        help="Run landmark extraction + model training before inference"
    )
    parser.add_argument(
        "--camera", type=int, default=0,
        help="Camera device index (default: 0)"
    )
    parser.add_argument(
        "--confidence", type=float, default=0.70,
        help="Minimum confidence threshold for predictions (default: 0.70)"
    )
    parser.add_argument(
        "--auto", action="store_true",
        help="Auto-add letters after holding gesture steady (no SPACE needed)"
    )
    args = parser.parse_args()

    # ── Optional: extract landmarks & train ──────────────────────────
    if args.extract:
        print("=" * 55)
        print("  Step 1/2 — Extracting landmarks from dataset …")
        print("=" * 55)
        from src.extract_landmarks import extract
        from src.predictor import train_and_save, MODEL_PATH

        data_path = extract()
        train_and_save(data_path, MODEL_PATH)
        print("\n✅  Model trained and saved.")

    # ── Check model exists ────────────────────────────────────────────
    model_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "model", "asl_landmark_model.keras"
    )
    data_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "model", "landmark_data.npz"
    )

    if not os.path.exists(model_path) and not os.path.exists(data_path):
        print(
            "\n⚠️  No trained model found!\n"
            "  Please run:  python run.py --extract\n"
            "  This will process your dataset and train the model.\n"
        )
        sys.exit(1)

    # ── Start webcam inference ────────────────────────────────────────
    print("\n" + "=" * 55)
    print("  ASL Sign Language to Text  —  Starting camera …")
    print("=" * 55)
    print(f"  Camera index : {args.camera}")
    print(f"  Confidence   : {args.confidence}")
    print(f"  Auto-add     : {args.auto}")
    print()
    print("  Controls:")
    print("    SPACE     → add current letter to sentence")
    print("    BACKSPACE → delete last character")
    print("    ENTER     → clear sentence")
    print("    Q / ESC   → quit")
    print("=" * 55 + "\n")

    from src.webcam_inference import WebcamInference
    app = WebcamInference(
        camera_id=args.camera,
        confidence_threshold=args.confidence,
        auto_add=args.auto,
    )
    app.run()


if __name__ == "__main__":
    main()
