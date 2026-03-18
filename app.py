"""
RealScan — AI-Generated Image Detection API
MAI417-3 Deep Learning · Hackathon

This Flask server exposes a REST API that accepts an image and returns:
  - A label: "Real" or "AI-Generated"
  - A confidence score (0-100%)
  - Individual signal scores from the CNN and Autoencoder
  - A GradCAM heatmap showing which regions influenced the decision

Architecture overview:
  Signal 1 — CNN Classifier (85% weight)
    A deep convolutional neural network trained on CIFAKE to classify
    images as real or AI-generated. Uses Conv2D layers to extract
    spatial features, followed by a Dense feedforward head (CO1, CO3).

  Signal 2 — Denoising Autoencoder (15% weight)
    Trained only on real images. Measures how well it can reconstruct
    an input image — high reconstruction error suggests the image is
    AI-generated (the autoencoder has never seen AI patterns) (CO4).

  Explainability — GradCAM
    Produces a heatmap by backpropagating the CNN prediction through
    the last Conv2D layer. Highlights which pixels drove the decision.
    Red = suspicious regions, Blue = ignored regions.

Run with:
    conda activate realscan
    python app.py
"""

import os, json, base64
import numpy as np
import cv2
from flask import Flask, request, jsonify, make_response
from flask_cors import CORS
from tensorflow.keras.models import load_model
import tensorflow as tf


# ─────────────────────────────────────────────
# Flask app setup
# CORS is enabled so the frontend HTML file can
# call this API from the browser without being
# blocked by the browser's same-origin policy
# ─────────────────────────────────────────────
app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})


@app.after_request
def add_cors_headers(response):
    """
    Manually attach CORS headers to every response as a backup.
    This handles cases where flask-cors misses a route.
    """
    response.headers["Access-Control-Allow-Origin"]  = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


@app.route("/", methods=["OPTIONS"])
@app.route("/<path:path>", methods=["OPTIONS"])
def options_handler(path=""):
    """
    Handle browser preflight OPTIONS requests.
    Browsers send this before POST requests to check CORS permissions.
    Without this handler the browser would block the actual request.
    """
    return make_response("", 204)


# ─────────────────────────────────────────────
# Model loading
# Both models are loaded once at server startup
# and kept in memory for fast inference.
# MODEL_DIR points to the folder containing the
# trained .keras files and comparison.json
# ─────────────────────────────────────────────
MODEL_DIR = "models_gpu"
IMG_SIZE  = 64      # all images are resized to 64x64 before inference

print("Loading models...")

# CO3 — Deep CNN classifier trained on CIFAKE
# Predicts P(AI-generated) as a value between 0 and 1
classifier = load_model(f"{MODEL_DIR}/classifier.keras")

# CO4 — Denoising autoencoder trained only on real images
# Used to measure reconstruction error as a second detection signal
autoencoder = load_model(f"{MODEL_DIR}/autoencoder.keras")

# CO5 — Architecture comparison results saved during training
# Contains accuracy numbers for shallow CNN, autoencoder-only, and combined
with open(f"{MODEL_DIR}/comparison.json") as f:
    comparison_data = json.load(f)

# Threshold used to normalize autoencoder reconstruction error to [0, 1]
# Computed during training as mean + 2*std of real image errors
AE_THRESHOLD = comparison_data.get("ae_threshold", 0.01)

# GradCAM setup — find the last Conv2D layer in the classifier
# GradCAM hooks into this layer because it contains the deepest
# spatial feature maps before GlobalAveragePooling collapses them
last_conv_layer = next(
    l for l in reversed(classifier.layers)
    if isinstance(l, tf.keras.layers.Conv2D)
)
print(f"GradCAM target layer: {last_conv_layer.name}")

# Build a sub-model that outputs both:
#   1. The last conv layer's feature maps (for GradCAM)
#   2. The final prediction score (for gradient computation)
grad_model = tf.keras.Model(
    inputs=classifier.input,
    outputs=[last_conv_layer.output, classifier.output]
)

print("Models loaded. Server ready.")


# ─────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────

def decode_image(b64_string: str) -> np.ndarray:
    """
    Decode a base64-encoded image string into a normalized numpy array.

    Steps:
      1. Decode base64 string to raw bytes
      2. Decode bytes to a numpy image array using OpenCV
      3. Resize to 64x64 (model input size)
      4. Convert BGR (OpenCV default) to RGB
      5. Normalize pixel values from [0, 255] to [0.0, 1.0]
      6. Reshape to (1, 64, 64, 3) — batch dimension required by Keras

    The frontend resizes images to 32x32 before sending, which mimics
    the CIFAR-10 training distribution that CIFAKE is based on.
    """
    img_bytes = base64.b64decode(b64_string)
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image.")
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return (img.astype(np.float32) / 255.0).reshape(1, IMG_SIZE, IMG_SIZE, 3)


def normalize_ae_error(error: float) -> float:
    """
    Convert raw MSE reconstruction error to a normalized [0, 1] suspicion score.

    The threshold (AE_THRESHOLD) was computed during training as
    mean + 2*std of reconstruction errors on real images.

    Score interpretation:
      ~0.0 = reconstructed cleanly = likely real
      ~1.0 = reconstruction failed = likely AI-generated

    Formula: ae_score = min(MSE / (2 * threshold), 1.0)
    """
    return float(min(error / (AE_THRESHOLD * 2), 1.0))


def make_gradcam_heatmap(img_array: np.ndarray) -> np.ndarray:
    """
    Compute a GradCAM heatmap for the given image.

    GradCAM (Gradient-weighted Class Activation Mapping) explains
    which regions of the image most influenced the CNN's decision.

    Algorithm (CO1 — backpropagation, CO3 — CNN feature maps):
      1. Forward pass through grad_model to get conv feature maps
         and the final prediction score simultaneously
      2. Compute gradients of the prediction score with respect to
         the last conv layer's activations using GradientTape
         (automatic differentiation via backpropagation)
      3. Global average pool the gradients → one importance weight
         per feature map channel (α_k)
      4. Weighted sum of feature maps: H = Σ_k (α_k * A_k)
      5. Apply ReLU — keep only regions that increase AI probability
      6. Normalize to [0, 1]

    Returns a (h, w) float32 array:
      high values = regions CNN focused on as AI-suspicious
      low values  = regions CNN ignored
    """
    with tf.GradientTape() as tape:
        img_tensor = tf.cast(img_array, tf.float32)
        # Forward pass — records operations for gradient computation
        conv_outputs, predictions = grad_model(img_tensor)
        # Score for AI-generated class (index 0 of sigmoid output)
        pred_score = predictions[:, 0]

    # Backpropagate — compute dScore/dActivations
    grads = tape.gradient(pred_score, conv_outputs)   # shape: (1, h, w, C)

    # Global average pool → importance weight per channel (C,)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weighted sum of feature maps to produce raw heatmap
    conv_out = conv_outputs[0]                              # (h, w, C)
    heatmap  = conv_out @ pooled_grads[..., tf.newaxis]     # (h, w, 1)
    heatmap  = tf.squeeze(heatmap).numpy()                  # (h, w)

    # ReLU — discard regions that reduce AI probability
    heatmap = np.maximum(heatmap, 0)

    # Normalize to [0, 1]
    if heatmap.max() > 0:
        heatmap /= heatmap.max()

    return heatmap.astype(np.float32)


def overlay_heatmap(original_b64: str, heatmap: np.ndarray) -> str:
    """
    Blend the GradCAM heatmap onto the original image for visualization.

    Process:
      1. Decode the original image from base64
      2. Resize both image and heatmap to 256x256 for display
      3. Apply jet colormap to heatmap (blue=low, red=high)
      4. Alpha-blend: 55% original + 45% heatmap
      5. Encode result back to base64 PNG for the frontend

    Color legend in the output:
      Blue  = CNN largely ignored this region (low activation)
      Red   = CNN flagged this region as AI-suspicious (high activation)
    """
    DISPLAY    = 256
    raw        = base64.b64decode(original_b64)
    arr        = np.frombuffer(raw, dtype=np.uint8)
    orig       = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    orig       = cv2.resize(orig, (DISPLAY, DISPLAY))
    hm_uint8   = np.uint8(255 * heatmap)
    hm_resized = cv2.resize(hm_uint8, (DISPLAY, DISPLAY), interpolation=cv2.INTER_LINEAR)
    colored    = cv2.applyColorMap(hm_resized, cv2.COLORMAP_JET)
    overlay    = cv2.addWeighted(orig, 0.55, colored, 0.45, 0)
    _, buf     = cv2.imencode(".png", overlay)
    return base64.b64encode(buf).decode("utf-8")


# ─────────────────────────────────────────────
# API Routes
# ─────────────────────────────────────────────

@app.route("/health")
def health():
    """
    Health check endpoint.
    The frontend polls this on load to confirm the server is running.
    Returns 200 OK with a list of loaded models.
    """
    return jsonify({"status": "ok", "models": ["classifier", "autoencoder", "gradcam"]})


@app.route("/compare")
def compare():
    """
    Returns CO5 architecture comparison accuracy numbers.
    These were computed during training and saved to comparison.json.
    The frontend displays these in the architecture comparison panel.

    Returns:
      shallow_cnn  — accuracy of 2-layer CNN without regularization
      autoencoder  — accuracy of reconstruction error threshold only
      combined     — accuracy of full deep CNN + autoencoder pipeline
    """
    return jsonify({
        "shallow_cnn": comparison_data["shallow_cnn"],
        "autoencoder": comparison_data["autoencoder"],
        "combined":    comparison_data["combined"]
    })


@app.route("/predict", methods=["POST"])
def predict():
    """
    Main inference endpoint. Accepts a base64 image and returns
    detection results including GradCAM heatmap.

    Request body (JSON):
      { "image": "<base64 encoded image string>" }

    Response (JSON):
      label       — "Real" or "AI-Generated"
      confidence  — combined score as percentage (0-100)
      cnn_score   — CNN classifier score as percentage
      ae_error    — autoencoder reconstruction error as percentage
      combined    — raw weighted combination score (0-1)
      reasoning   — dominant signal explanation string
      gradcam     — base64 PNG of heatmap overlaid on original image

    Scoring formula (CO2 — mathematical modeling):
      combined = (cnn_prob * 0.85) + (ae_score * 0.15)
      label    = "AI-Generated" if combined > 0.5 else "Real"

    Weightage rationale:
      CNN gets 85% because it achieved 95.1% standalone accuracy.
      Autoencoder gets 15% because it only achieved 49.4% standalone,
      but still provides a useful independent second opinion.
    """
    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"error": "Missing 'image' field"}), 400

    try:
        img = decode_image(data["image"])
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    # ── Signal 1: CNN classifier (CO3 + CO1) ──────────────────────────────
    # Forward pass through the deep CNN
    # Output: P(AI-generated) ∈ [0, 1] via sigmoid activation
    cnn_prob = float(classifier.predict(img, verbose=0)[0][0])

    # ── Signal 2: Autoencoder reconstruction error (CO4) ──────────────────
    # Reconstruct the image through the autoencoder
    # High MSE = autoencoder struggled = likely AI-generated
    recon     = autoencoder.predict(img, verbose=0)
    raw_error = float(np.mean((img - recon) ** 2))
    ae_score  = normalize_ae_error(raw_error)

    # ── Weighted combination ───────────────────────────────────────────────
    # CNN carries more weight (85%) due to higher standalone accuracy
    # Autoencoder provides a secondary independent signal (15%)
    combined = (cnn_prob * 0.85) + (ae_score * 0.15)
    label    = "AI-Generated" if combined > 0.5 else "Real"

    # Reasoning — explain which signal was dominant
    reasoning = ("CNN flagged unusual texture patterns."
                 if cnn_prob >= ae_score
                 else "Autoencoder struggled to reconstruct this image.")

    # Print to server terminal for debugging and monitoring
    print(f"cnn={cnn_prob:.3f} | ae={ae_score:.3f} | combined={combined:.3f} | {label}")

    # ── GradCAM explainability ─────────────────────────────────────────────
    # Generate spatial heatmap showing which regions influenced the decision
    heatmap     = make_gradcam_heatmap(img)
    gradcam_b64 = overlay_heatmap(data["image"], heatmap)

    return jsonify({
        "label":      label,
        "confidence": round(combined * 100, 1),
        "cnn_score":  round(cnn_prob * 100, 1),
        "ae_error":   round(ae_score * 100, 1),
        "combined":   round(combined, 4),
        "reasoning":  reasoning,
        "gradcam":    gradcam_b64
    })


# ─────────────────────────────────────────────
# Entry point
# debug=False — prevents Flask from loading
#   models twice on startup
# host="0.0.0.0" — makes server accessible
#   from any network interface, not just localhost
# ─────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=False, port=5000, host="0.0.0.0")
