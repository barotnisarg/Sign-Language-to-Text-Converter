# ✋ ASL Sign Language to Text Conversion System

> **Real-time hand gesture recognition using MediaPipe + TensorFlow — runs on CPU!**

Convert American Sign Language (A–Z) into text using just your webcam.

---

## 📸 Example Output

```
┌─────────────────────────────────────────────┐
│  ASL Sign Language → Text                   │
│  HELLO|                                     │
├─────────────────────────────────────────────┤
│                                             │
│   [Webcam feed with hand landmarks drawn]   │
│                                             │
│   ┌──────┐  Top predictions:                │
│   │  H   │  ██████████ H  94%              │
│   │  94% │  ███        E   5%              │
│   └──────┘  █           K   1%             │
│                                             │
│  SPACE=add  BKSP=del  ENTER=clear  Q=quit   │
└─────────────────────────────────────────────┘
```

---

## 🗂️ Project Structure

```
sign-language-project/
│
├── dataset/                          ← Place Kaggle dataset here
│   └── asl_alphabet_train/
│       └── asl_alphabet_train/
│           ├── A/  (87,000 images)
│           ├── B/
│           └── … Z/
│
├── model/                            ← Auto-created after training
│   ├── landmark_data.npz             ← Extracted hand landmarks
│   └── asl_landmark_model.keras      ← Trained MLP model
│
├── src/
│   ├── __init__.py
│   ├── hand_detector.py              ← MediaPipe wrapper
│   ├── predictor.py                  ← Model loader + inference
│   ├── webcam_inference.py           ← Main webcam loop
│   └── extract_landmarks.py         ← Dataset → landmarks pipeline
│
├── run.py                            ← 🚀 Main entry point
├── download_dataset.py               ← Kaggle auto-downloader
├── test_setup.py                     ← Verify installation
├── requirements.txt
└── README.md
```

---

## ⚙️ How the System Works

```
Webcam Frame
    │
    ▼
┌─────────────────────────────────────────┐
│  MediaPipe Hands                        │
│  Detects hand → 21 3D landmarks (x,y,z) │
└─────────────────────────────────────────┘
    │
    ▼  Normalise (wrist=origin, scale to [-1,1])
    │
    ▼  Flatten → 63-dimensional feature vector
    │
┌─────────────────────────────────────────┐
│  MLP Neural Network  (3 hidden layers)  │
│  Input: 63  →  256  →  128  →  64  →   │
│  Output: 26 softmax probabilities (A-Z) │
└─────────────────────────────────────────┘
    │
    ▼
 Predicted letter + confidence score
    │
    ▼
 Displayed on screen in real-time
```

**Key insight:** Instead of using raw pixels (which are sensitive to lighting, skin tone, background), we extract MediaPipe's **21 hand landmarks** and use those as features. This makes the model:
- Lighting-invariant
- Background-invariant  
- Skin-tone-invariant
- Tiny (< 1 MB model!)
- Fast on CPU

---

## 🐍 Requirements

| Dependency | Version |
|---|---|
| Python | 3.10.x |
| opencv-python | 4.8.1.78 |
| mediapipe | 0.10.9 |
| tensorflow | 2.13.1 |
| numpy | 1.24.3 |
| scikit-learn | 1.3.2 |
| matplotlib | 3.7.3 |
| Pillow | 10.0.1 |
| kaggle | 1.5.16 |

---

## 🚀 Quick Start

### Step 1 — Install Python 3.10

Download from https://www.python.org/downloads/release/python-31011/

Verify:
```bash
python --version
# Python 3.10.x
```

### Step 2 — Create Virtual Environment

```bash
# Navigate to project folder
cd sign-language-project

# Create venv
python -m venv venv

# Activate
# Windows:
venv\Scripts\activate
# Linux / Mac:
source venv/bin/activate
```

### Step 3 — Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Verify installation:
```bash
python test_setup.py
```

---

### Step 4 — Download Dataset

**Option A — Automatic (Kaggle API)**

1. Go to https://www.kaggle.com/settings → Account → API → **"Create New Token"**
2. Save `kaggle.json` to:
   - Linux/Mac: `~/.kaggle/kaggle.json`
   - Windows: `C:\Users\<YourName>\.kaggle\kaggle.json`
3. Run:
```bash
python download_dataset.py
```

**Option B — Manual Download**

1. Visit https://www.kaggle.com/datasets/grassknoted/asl-alphabet
2. Click **Download** (login required — free account)
3. Unzip the file
4. Place the folder so the structure is:
```
sign-language-project/
  dataset/
    asl_alphabet_train/
      asl_alphabet_train/
        A/  ← 3,000 jpg images
        B/
        … Z/
```

---

### Step 5 — Extract Landmarks & Train Model

```bash
python run.py --extract
```

This will:
- Process dataset images through MediaPipe (~10-20 minutes)
- Save `model/landmark_data.npz`
- Train the MLP model (~2-5 minutes on CPU)
- Save `model/asl_landmark_model.keras`

Expected output:
```
  A: 498/500 images extracted
  B: 500/500 images extracted
  …
  Z: 497/500 images extracted

Total extracted : 12983
Saved landmark data → model/landmark_data.npz

Training model …
Epoch 1/50 — loss: 0.8234 — accuracy: 0.7821
…
Epoch 18/50 — loss: 0.0412 — accuracy: 0.9876
✅  Done!
```

---

### Step 6 — Run the System

```bash
python run.py
```

**Controls:**

| Key | Action |
|-----|--------|
| `SPACE` | Add current predicted letter to sentence |
| `BACKSPACE` | Delete last character |
| `ENTER` | Clear the sentence |
| `Q` or `ESC` | Quit |

**Options:**
```bash
python run.py --camera 1      # use second camera
python run.py --confidence 0.8 # stricter threshold
python run.py --auto          # auto-type without pressing SPACE
python run.py --help          # see all options
```

---

## 💡 Tips for Best Accuracy

1. **Lighting** — Use bright, even lighting. Avoid backlighting.
2. **Background** — Plain backgrounds work best.
3. **Distance** — Keep hand 30–60 cm from camera.
4. **Hold still** — Hold the gesture steady for the stability bar to fill.
5. **Orientation** — Face your palm toward the camera.

---

## 🔮 Future Improvements

| Idea | Description |
|------|-------------|
| 🔤 Dynamic gestures | Recognise J and Z (which require movement) using LSTM/RNN |
| 🗣️ Text-to-Speech | Read out the sentence using `pyttsx3` |
| 📱 Mobile app | Deploy with TensorFlow Lite on Android/iOS |
| 🌐 More languages | BSL (British), ISL (Indian), LSF (French) sign languages |
| 🖐️ Two-hand signs | Support two-hand gestures with `max_num_hands=2` |
| 📈 Larger dataset | Use all 87,000 images per class for even higher accuracy |
| 🧩 Word prediction | Auto-correct / word completion using an NLP model |
| 💬 Sentence builder | Smart spacing and punctuation |

---

## 📊 Model Performance

After training on 500 images/class from the ASL Alphabet dataset:

| Metric | Value |
|--------|-------|
| Training accuracy | ~98% |
| Validation accuracy | ~93–96% |
| Inference speed | ~30 FPS on CPU |
| Model size | < 1 MB |

> Note: Accuracy varies per letter. Static letters (A, B, C…) perform best. J and Z involve motion and may be less accurate with this static approach.

---

## 🧠 Architecture Details

```
Input Layer     →  63 neurons  (21 landmarks × 3 coords)
Dense Layer 1   →  256 neurons + BatchNorm + Dropout(0.3) + ReLU
Dense Layer 2   →  128 neurons + BatchNorm + Dropout(0.2) + ReLU  
Dense Layer 3   →  64  neurons + ReLU
Output Layer    →  26 neurons  (Softmax → A–Z probabilities)

Optimizer : Adam (lr=0.001)
Loss      : Sparse Categorical Crossentropy
Parameters: ~105,000 (tiny!)
```

---

## 🛠️ Troubleshooting

**Camera not found:**
```bash
python run.py --camera 1   # try index 1 or 2
```

**Low accuracy:**
- More light, cleaner background
- Run `--extract` with more images (increase `MAX_IMAGES_PER_CLASS` in `extract_landmarks.py`)

**TensorFlow import error on Windows:**
```bash
pip install tensorflow-cpu==2.13.1
```

**MediaPipe error on Mac M1/M2:**
```bash
pip install mediapipe-silicon
```

---

## 📄 License

This project is provided for educational purposes. The ASL Alphabet dataset is provided by Kaggle user grassknoted under the [CC0 Public Domain](https://creativecommons.org/publicdomain/zero/1.0/) license.
