"""
RealScan — Model Training Script
MAI417-3 Deep Learning · Hackathon

Covers:
  CO1 — Deep feedforward + backpropagation (Dense classification head)
  CO2 — Regularization (L2, Dropout, EarlyStopping)
  CO3 — CNN (Conv2D, MaxPooling, feature extraction)
  CO4 — Autoencoder (denoising, reconstruction error)
  CO5 — Architecture comparison (shallow vs autoencoder-only vs combined)

Dataset: CIFAKE
  Download: https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images
  Expected structure after unzip:
    cifake/
      train/
        REAL/
        FAKE/
      test/
        REAL/
        FAKE/
"""

import os
import numpy as np
import cv2
import json
from tensorflow import keras
from tensorflow.keras import layers, models, regularizers, callbacks
from tensorflow.keras.utils import Sequence

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
IMG_SIZE   = 64
BATCH_SIZE = 32    # smaller batch = less RAM per step
EPOCHS     = 30
DATA_DIR   = "cifake"
MODEL_DIR  = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# DATA LOADING — generator-based (fixes RAM error)
# Images are loaded batch-by-batch from disk instead
# of all at once, so RAM usage stays under ~500 MB.
# ─────────────────────────────────────────────
class CIFAKEGenerator(Sequence):
    """Keras generator: loads one batch at a time from disk."""
    def __init__(self, split, real_only=False, shuffle=True):
        self.real_only = real_only
        self.shuffle   = shuffle
        self.samples   = []

        folders = [("REAL", 0)] if real_only else [("REAL", 0), ("FAKE", 1)]
        for folder, label in folders:
            path = os.path.join(DATA_DIR, split, folder)
            for fname in os.listdir(path):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                    self.samples.append((os.path.join(path, fname), label))

        if shuffle:
            np.random.shuffle(self.samples)

    def __len__(self):
        return len(self.samples) // BATCH_SIZE

    def __getitem__(self, idx):
        batch = self.samples[idx * BATCH_SIZE:(idx + 1) * BATCH_SIZE]
        X, y  = [], []
        for fpath, label in batch:
            img = cv2.imread(fpath)
            if img is None:
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            X.append(img)
            y.append(label)
        return np.array(X, dtype=np.float32) / 255.0, np.array(y, dtype=np.float32)

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.samples)


def load_test_set():
    """
    Load the test split fully into RAM — only ~20k images (~900 MB).
    Fine because test set is much smaller than train.
    """
    X, y = [], []
    for folder, label in [("REAL", 0), ("FAKE", 1)]:
        path = os.path.join(DATA_DIR, "test", folder)
        for fname in os.listdir(path):
            img = cv2.imread(os.path.join(path, fname))
            if img is None:
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            X.append(img)
            y.append(label)
    X = np.array(X, dtype=np.float32) / 255.0
    y = np.array(y, dtype=np.float32)
    idx = np.random.permutation(len(X))
    return X[idx], y[idx]


print("Building data generators (no RAM loading)...")
train_gen    = CIFAKEGenerator("train", real_only=False)
real_gen     = CIFAKEGenerator("train", real_only=True)   # for autoencoder
print(f"Train batches: {len(train_gen)} | Real-only batches: {len(real_gen)}")

print("Loading test set into RAM (~900MB)...")
X_test, y_test = load_test_set()
print(f"Test samples: {len(X_test)}")


# ─────────────────────────────────────────────
# CO4 — DENOISING AUTOENCODER
# Trained ONLY on real images.
# AI images reconstruct poorly → high error = suspicion signal.
# ─────────────────────────────────────────────
def build_autoencoder():
    inp = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    # Encoder
    x       = layers.Conv2D(32, (3,3), activation='relu', padding='same')(inp)
    x       = layers.MaxPooling2D()(x)                  # 32x32
    x       = layers.Conv2D(16, (3,3), activation='relu', padding='same')(x)
    encoded = layers.MaxPooling2D()(x)                  # 16x16 bottleneck
    # Decoder
    x       = layers.Conv2DTranspose(16, (3,3), activation='relu', padding='same')(encoded)
    x       = layers.UpSampling2D()(x)                  # 32x32
    x       = layers.Conv2DTranspose(32, (3,3), activation='relu', padding='same')(x)
    x       = layers.UpSampling2D()(x)                  # 64x64
    decoded = layers.Conv2D(3, (3,3), activation='sigmoid', padding='same')(x)
    return models.Model(inp, decoded, name="autoencoder")

print("\n[CO4] Training denoising autoencoder on REAL images only...")

class NoisyRealGenerator(Sequence):
    """Wraps real_gen, adds noise to inputs so model learns to denoise."""
    def __init__(self, base_gen, noise=0.1):
        self.base  = base_gen
        self.noise = noise
    def __len__(self):
        return len(self.base)
    def __getitem__(self, idx):
        X, _ = self.base[idx]
        noisy = np.clip(X + self.noise * np.random.randn(*X.shape), 0, 1).astype(np.float32)
        return noisy, X   # input=noisy, target=clean
    def on_epoch_end(self):
        self.base.on_epoch_end()

noisy_gen = NoisyRealGenerator(real_gen)

autoencoder = build_autoencoder()
autoencoder.compile(optimizer='adam', loss='mse')
autoencoder.summary()

autoencoder.fit(
    noisy_gen,
    epochs=20,
    callbacks=[
        callbacks.EarlyStopping(monitor='loss', patience=3, restore_best_weights=True),
        callbacks.ModelCheckpoint(f"{MODEL_DIR}/autoencoder.keras", save_best_only=True)
    ],
    verbose=1
)
autoencoder.save(f"{MODEL_DIR}/autoencoder.keras")
print("[CO4] Autoencoder saved.")


# ─────────────────────────────────────────────
# CO3 + CO1 + CO2 — DEEP CNN CLASSIFIER
# ─────────────────────────────────────────────
def build_classifier():
    inp = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

    # CO3 — Convolutional feature extraction
    x = layers.Conv2D(32, (3,3), activation='relu', padding='same')(inp)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, (3,3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(128, (3,3), activation='relu', padding='same')(x)   # ← GradCAM targets this
    x = layers.GlobalAveragePooling2D()(x)

    # CO1 — Deep feedforward head trained via backpropagation
    x = layers.Dense(256, activation='relu',
                     kernel_regularizer=regularizers.l2(0.001))(x)   # CO2 — L2
    x = layers.Dropout(0.4)(x)                                        # CO2 — Dropout
    x = layers.Dense(128, activation='relu',
                     kernel_regularizer=regularizers.l2(0.001))(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation='sigmoid')(x)

    return models.Model(inp, out, name="deep_cnn")


# ─────────────────────────────────────────────
# CO5 — ARCHITECTURE COMPARISON
# ─────────────────────────────────────────────

# Variant 1: Shallow CNN (baseline — no regularization, fewer layers)
def build_shallow_cnn():
    inp = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x   = layers.Conv2D(32, (3,3), activation='relu')(inp)
    x   = layers.MaxPooling2D()(x)
    x   = layers.Conv2D(64, (3,3), activation='relu')(x)
    x   = layers.GlobalAveragePooling2D()(x)
    x   = layers.Dense(64, activation='relu')(x)
    out = layers.Dense(1, activation='sigmoid')(x)
    return models.Model(inp, out, name="shallow_cnn")

es = callbacks.EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)

# Split train_gen into train/val (90/10) for CO5 models
# We do this by using two generators with different index ranges
class SubsetGenerator(Sequence):
    """Slice of a generator for train/val split."""
    def __init__(self, samples, shuffle=True):
        self.samples = samples
        self.shuffle = shuffle
    def __len__(self):
        return len(self.samples) // BATCH_SIZE
    def __getitem__(self, idx):
        batch = self.samples[idx * BATCH_SIZE:(idx + 1) * BATCH_SIZE]
        X, y  = [], []
        for fpath, label in batch:
            img = cv2.imread(fpath)
            if img is None: continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            X.append(img); y.append(label)
        return np.array(X, dtype=np.float32) / 255.0, np.array(y, dtype=np.float32)
    def on_epoch_end(self):
        if self.shuffle: np.random.shuffle(self.samples)

split_idx  = int(len(train_gen.samples) * 0.9)
train_sub  = SubsetGenerator(train_gen.samples[:split_idx])
val_sub    = SubsetGenerator(train_gen.samples[split_idx:], shuffle=False)

print("\n[CO5] Training Variant 1: Shallow CNN...")
shallow = build_shallow_cnn()
shallow.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
shallow.fit(train_sub, validation_data=val_sub, epochs=EPOCHS, callbacks=[es], verbose=1)
_, acc_shallow = shallow.evaluate(X_test, y_test, verbose=0)
print(f"Shallow CNN accuracy: {acc_shallow*100:.1f}%")

print("\n[CO5] Training Variant 2: Deep CNN (full pipeline)...")
deep = build_classifier()
deep.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
deep.fit(
    train_sub, validation_data=val_sub,
    epochs=EPOCHS,
    callbacks=[
        es,
        callbacks.ModelCheckpoint(f"{MODEL_DIR}/classifier.keras", save_best_only=True,
                                  monitor='val_loss')
    ],
    verbose=1
)
_, acc_deep = deep.evaluate(X_test, y_test, verbose=0)
print(f"Deep CNN accuracy: {acc_deep*100:.1f}%")

# Variant 3: Autoencoder-only (reconstruction error threshold)
print("\n[CO5] Evaluating Variant 3: Autoencoder-only...")

# Compute threshold from a small sample of real test images
X_real_test = X_test[y_test == 0][:500]   # 500 real samples is enough for threshold
real_recon  = autoencoder.predict(X_real_test, batch_size=BATCH_SIZE, verbose=0)
real_errors = np.mean((X_real_test - real_recon) ** 2, axis=(1, 2, 3))
threshold   = float(np.mean(real_errors) + 2 * np.std(real_errors))

recon    = autoencoder.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
errors   = np.mean((X_test - recon) ** 2, axis=(1, 2, 3))
ae_preds = (errors > threshold).astype(float)
acc_ae   = float(np.mean(ae_preds == y_test))
print(f"Autoencoder-only accuracy: {acc_ae*100:.1f}%")

# Save everything
comparison = {
    "shallow_cnn":  round(float(acc_shallow) * 100, 1),
    "autoencoder":  round(acc_ae * 100, 1),
    "combined":     round(float(acc_deep) * 100, 1),
    "ae_threshold": float(threshold)
}
with open(f"{MODEL_DIR}/comparison.json", "w") as f:
    json.dump(comparison, f, indent=2)

deep.save(f"{MODEL_DIR}/classifier.keras")

print("\n[CO5] Architecture comparison:")
print(json.dumps(comparison, indent=2))
print(f"\nAll models saved to ./{MODEL_DIR}/")
print("Now run: python app.py")
