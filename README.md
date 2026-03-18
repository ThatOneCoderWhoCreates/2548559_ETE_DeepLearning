# RealScan — AI Generated Image Detector
### MAI417-3 Deep Learning · Hackathon · 2548559

A web-based system that detects whether an image is AI-generated or real using a dual-signal deep learning pipeline with GradCAM explainability.

---

## Demo

Upload any image → get a verdict, confidence score, and a heatmap showing exactly which pixels triggered the decision.

---

## Architecture

| Component | Role | Accuracy |
|---|---|---|
| Deep CNN Classifier | Learns visual patterns of AI-generated images | 95.1% |
| Denoising Autoencoder | Flags images it cannot reconstruct (trained on real images only) | 49.4% |
| GradCAM | Highlights which regions influenced the CNN decision | — |

Final score = (CNN × 0.85) + (Autoencoder error × 0.15)
Threshold = 0.5 → above = AI-Generated, below = Real

---

## Course Outcomes Covered

- CO1 — Deep feedforward network (Dense classification head with backpropagation)
- CO2 — Regularization (L2, Dropout 0.4/0.3, EarlyStopping)
- CO3 — CNN (Conv2D × 3, MaxPooling, GlobalAveragePooling)
- CO4 — Autoencoder (Encoder-Bottleneck-Decoder, denoising objective)
- CO5 — Architecture comparison (Shallow CNN vs AE-only vs Full pipeline)

---

## Dataset

CIFAKE — Real and AI-Generated Synthetic Images
120,000 images — 60,000 real (CIFAR-10) + 60,000 AI-generated equivalents
Download: https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images

After downloading, unzip into the project folder:

realscan/
  cifake/
    train/
      REAL/
      FAKE/
    test/
      REAL/
      FAKE/

---

## Project Structure

realscan/
  app.py           — Flask REST API backend
  index.html       — Frontend web interface
  train.py         — Full training script
  retrain.py       — Improved training with BatchNorm and augmentation
  requirements.txt — Python dependencies
  models_gpu/      — Trained model files (not included — generate by running train.py)
  cifake/          — Dataset (not included — download from Kaggle link above)

---

## How to Run

1. Clone the repo
git clone https://github.com/ThatOneCoderWhoCreates/2548559_ETE_DeepLearning.git
cd 2548559_ETE_DeepLearning

2. Create environment and install dependencies
conda create -n realscan python=3.10 -y
conda activate realscan
pip install -r requirements.txt

3. Download dataset from Kaggle link above and unzip into the project folder

4. Train the models
python train.py
This saves classifier.keras, autoencoder.keras, and comparison.json to models_gpu/

5. Start the server
python app.py

6. Open index.html in your browser
Click CHECK — green dot confirms server is running
Drag an image in and click Analyze

---

## Tech Stack

TensorFlow + Keras — model training and inference
Flask + flask-cors — REST API backend
OpenCV — image preprocessing and heatmap blending
HTML + CSS + JavaScript — frontend UI
Conda — environment management

---

## Results

| Architecture | Test Accuracy |
|---|---|
| Shallow CNN (2 layers, no regularization) | 94.3% |
| Autoencoder-only (reconstruction threshold) | 49.4% |
| Deep CNN + Autoencoder (full pipeline) | 95.1% |
