"""
predictor.py
------------
Loads a trained Keras model (or builds + trains a lightweight MLP on-the-fly
from extracted landmark CSVs) and predicts ASL letters A-Z.

Strategy
--------
1. If  model/asl_landmark_model.keras  exists → load it directly.
2. Else if  model/landmark_data.npz  exists  → train a small MLP and save it.
3. Else                                       → raise a clear error with instructions.

The model input is the 63-dimensional normalised landmark vector produced by
HandDetector.extract_landmarks().
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras

# ── Labels ────────────────────────────────────────────────────────────────────
LABELS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
NUM_CLASSES = len(LABELS)  # 26

# ── Paths ─────────────────────────────────────────────────────────────────────
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(_BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "asl_landmark_model.keras")
DATA_PATH = os.path.join(MODEL_DIR, "landmark_data.npz")


# ── Model architecture ────────────────────────────────────────────────────────
def _build_model(input_dim: int = 63, num_classes: int = NUM_CLASSES) -> keras.Model:
    """Lightweight MLP that runs comfortably on CPU."""
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(input_dim,)),
            keras.layers.Dense(256, activation="relu"),
            keras.layers.BatchNormalization(),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(128, activation="relu"),
            keras.layers.BatchNormalization(),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="asl_mlp",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ── Training helper ───────────────────────────────────────────────────────────
def train_and_save(data_path: str = DATA_PATH, model_path: str = MODEL_PATH):
    """
    Train the MLP on landmark data stored in an .npz file.

    The .npz must contain:
        X  : float32 array of shape (N, 63)
        y  : int32   array of shape (N,)   — class indices 0-25
    """
    print("[Predictor] Loading training data …")
    data = np.load(data_path)
    X, y = data["X"].astype(np.float32), data["y"].astype(np.int32)

    # Shuffle
    idx = np.random.permutation(len(X))
    X, y = X[idx], y[idx]

    # Train/val split (90/10)
    split = int(0.9 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    model = _build_model()
    callbacks = [
        keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5),
    ]

    print("[Predictor] Training model …")
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=50,
        batch_size=64,
        callbacks=callbacks,
        verbose=1,
    )

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model.save(model_path)
    print(f"[Predictor] Model saved → {model_path}")
    return model


# ── Predictor class ───────────────────────────────────────────────────────────
class GesturePredictor:
    """
    Wraps model loading and single-sample inference.

    Usage
    -----
    predictor = GesturePredictor()
    letter, confidence = predictor.predict(landmark_vector)   # (63,) float32
    """

    def __init__(self, model_path: str = MODEL_PATH, confidence_threshold: float = 0.6):
        self.confidence_threshold = confidence_threshold
        self.model = self._load_model(model_path)

    # ------------------------------------------------------------------
    def _load_model(self, model_path: str) -> keras.Model:
        if os.path.exists(model_path):
            print(f"[Predictor] Loading model from {model_path}")
            return keras.models.load_model(model_path)

        if os.path.exists(DATA_PATH):
            print("[Predictor] Pre-trained model not found. Training from landmark data …")
            return train_and_save(DATA_PATH, model_path)

        raise FileNotFoundError(
            "\n"
            "─────────────────────────────────────────────────────\n"
            "  Model file not found!\n"
            "  Expected:  model/asl_landmark_model.keras\n"
            "\n"
            "  Quick fix — run the landmark extractor first:\n"
            "      python src/extract_landmarks.py\n"
            "  This will build landmark_data.npz and train the\n"
            "  model automatically on the next run.\n"
            "─────────────────────────────────────────────────────"
        )

    # ------------------------------------------------------------------
    def predict(self, landmark_vector: np.ndarray) -> tuple[str, float]:
        """
        Parameters
        ----------
        landmark_vector : np.ndarray, shape (63,)

        Returns
        -------
        (letter, confidence)  e.g. ('A', 0.97)
        Returns ('?', 0.0) when confidence is below threshold.
        """
        x = landmark_vector.reshape(1, -1).astype(np.float32)
        probs = self.model.predict(x, verbose=0)[0]
        idx = int(np.argmax(probs))
        conf = float(probs[idx])

        if conf < self.confidence_threshold:
            return "?", conf

        return LABELS[idx], conf

    # ------------------------------------------------------------------
    def top_k(self, landmark_vector: np.ndarray, k: int = 3) -> list[tuple[str, float]]:
        """Return top-k (letter, probability) pairs."""
        x = landmark_vector.reshape(1, -1).astype(np.float32)
        probs = self.model.predict(x, verbose=0)[0]
        top_idx = np.argsort(probs)[::-1][:k]
        return [(LABELS[i], float(probs[i])) for i in top_idx]
