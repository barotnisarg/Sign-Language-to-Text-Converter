"""
download_dataset.py
-------------------
Downloads the ASL Alphabet dataset from Kaggle automatically.

Prerequisites
-------------
1. A Kaggle account  →  https://www.kaggle.com
2. A Kaggle API token:
     a. Go to https://www.kaggle.com/settings → Account → API → "Create New Token"
     b. A file  kaggle.json  is downloaded.
     c. Place it at:
          Linux/Mac :  ~/.kaggle/kaggle.json
          Windows   :  C:\\Users\\<YourName>\\.kaggle\\kaggle.json
     d. Set permissions (Linux/Mac):
          chmod 600 ~/.kaggle/kaggle.json

Then run:
    python download_dataset.py
"""

import os
import sys
import zipfile

DATASET_SLUG = "grassknoted/asl-alphabet"
DOWNLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")


def download():
    try:
        import kaggle  # noqa: F401
    except ImportError:
        print("[ERROR] kaggle package not installed. Run:  pip install kaggle")
        sys.exit(1)

    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    print(f"[Downloader] Downloading '{DATASET_SLUG}' to {DOWNLOAD_DIR} …")

    os.system(
        f'kaggle datasets download -d "{DATASET_SLUG}" -p "{DOWNLOAD_DIR}" --unzip'
    )

    print(f"\n✅  Dataset extracted to:  {DOWNLOAD_DIR}")
    print("    Expected structure:")
    print("      dataset/asl_alphabet_train/asl_alphabet_train/A/*.jpg")
    print("                                                     B/*.jpg …\n")


if __name__ == "__main__":
    download()
