# Key Frame Detection using Deep Learning

This repository contains the implementation of two deep learning models for unsupervised and semi-supervised key frame detection from videos. The project aims to extract a small, representative subset of frames that summarize a video's content.

## Models Implemented

This project explores two distinct approaches for identifying key frames:

### 1. CNN Autoencoder (Unsupervised)
This model learns to reconstruct input frames. The core idea is that frames representing significant scene changes or novel content will have a higher reconstruction error.

**Architecture:**
```
Input Frame → CNN Encoder → Latent Space → CNN Decoder → Reconstructed Frame
```
**Key Frame Logic:** Scene boundaries are detected by finding large temporal changes in frame-by-frame reconstruction error. The frame with the highest reconstruction error within each detected scene is selected as the key frame.

### 2. CNN + LSTM (Temporal Model)
This model combines a pre-trained CNN for spatial feature extraction with an LSTM for temporal sequence modeling. It learns to predict an "importance score" for each frame within a sequence.

**Architecture:**
```
Frame Sequence → CNN (TimeDistributed ResNet50) → Feature Sequence → LSTM → Importance Score Sequence
```
**Key Frame Logic:** Similar to the autoencoder method, scene boundaries are identified based on sharp changes in the predicted importance scores. The frame with the highest importance score within each scene is chosen as the key frame.

## Project Structure
```
.
├── data/
│   ├── SumMe/
│   └── test/
├── diagrams/
│   └── block_diagrams.txt
├── evaluation/
│   └── metrics.py
├── inference/
│   ├── detect_keyframes_ae.py
│   └── detect_keyframes_lstm.py
├── models/
│   ├── autoencoder.py
│   └── cnn_lstm.py
├── preprocessing/
│   ├── dataset_loader.py
│   └── extract_frames.py
├── training/
│   ├── train_autoencoder.py
│   └── train_cnn_lstm.py
├── main.py
└── requirements.txt
```

## Getting Started

### Prerequisites
The project is built using Python and the following libraries:
- TensorFlow
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn

### Installation
1. Clone the repository:
   ```sh
   git clone https://github.com/abdelrahmann-abdelrassoul/deep-learning-project.git
   cd deep-learning-project
   ```
2. Install the required packages:
   ```sh
   pip install -r requirements.txt
   ```

### Dataset
The models are trained on the [SumMe](https://zenodo.org/records/4884870) video summarization dataset.

1.  Download the dataset and place the videos in the `data/SumMe/videos` directory.
2.  Place your own test videos in the `data/test/video` directory.

## Usage

The `main.py` script serves as the central pipeline for running all stages of the project. You can uncomment the desired steps within the script to execute them.

### 1. Data Preprocessing

First, extract frames from the videos at a specified frames-per-second (FPS) rate. This step is required before any training or inference.

Uncomment the frame extraction step in `main.py`:
```python
# In main.py:
SUMME_VIDEO_DIR = "data/SumMe/videos"
SUMME_FRAMES_DIR = "data/SumMe/frames"
FPS = 2

# ...

print("[STEP 1] Extracting frames from SumMe videos...")
extract_summe_dataset(SUMME_VIDEO_DIR, SUMME_FRAMES_DIR, fps=FPS)
```
The script will create a `frames` subdirectory for each video containing the extracted JPG frames.

### 2. Training the Models

You can train the models by uncommenting the corresponding sections in `main.py`. The trained model weights will be saved in the `models/` directory.

#### Train the Autoencoder
```python
# In main.py:
print("[STEP 2] Loading frames dataset for training...")
frames_dataset = load_frames_dataset(SUMME_FRAMES_DIR, img_size=IMG_SIZE)

print("[STEP 3] Training Autoencoder (auto-tuned)...")
ae_model, ae_history = train_autoencoder(
    frames=frames_dataset,
    img_size=IMG_SIZE,
    batch_size=BATCH_SIZE_AE,
    max_epochs=50,
    save_path="models/autoencoder.h5"
)
```

#### Train the CNN + LSTM Model
```python
# In main.py:
print("[STEP 4] Training CNN + LSTM...")
train_cnn_lstm(
    frames_dataset,
    seq_len=SEQ_LEN,
    batch_size=BATCH_SIZE_LSTM,
    max_epochs=EPOCHS_LSTM,
    save_path="models/cnn_lstm.h5"
)
```

### 3. Key Frame Detection (Inference)

After training, you can run inference to detect key frames from a directory of test frames. Ensure you have extracted frames for your test video first.

#### Using the Autoencoder
```python
# In main.py:
print("[STEP 5] Detecting keyframes using Autoencoder...")
keyframes_ae, errors_ae = detect_keyframes_autoencoder(
    frames_dir="data/test/frames",
    model_path="models/autoencoder.h5",
    img_size=IMG_SIZE,
    diff_percentile=90,
    visualize=True,
    save_keyframes=True,
    output_dir="results/autoencoder_keyframes"
)
```

#### Using the CNN + LSTM Model
```python
# In main.py:
print("[STEP 5] Detecting keyframes using CNN+LSTM...")
keyframes, scores = detect_keyframes_cnn_lstm(
    frames_dir="data/test/frames",
    model_path="models/cnn_lstm.h5",
    img_size=(224, 224),
    seq_len=20,
    diff_percentile=85,
    visualize=True,
    save_keyframes=True,
    output_dir="results/cnn_lstm_keyframes"
)
```

The selected key frame images and a visualization plot (reconstruction error or importance scores) will be saved to the specified `output_dir`.
