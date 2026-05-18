# Pet Image Segmentation with U-Net/Xception

## Overview

This is an academic computer vision project for semantic segmentation using the Oxford-IIIT Pet dataset. The project trains a TensorFlow/Keras U-Net/Xception-style model to predict a pixel-level segmentation mask for pet images.

The repository is intended to contain source code and setup instructions only. The full dataset, generated figures, trained models, checkpoints, and local outputs are excluded because they are large or reproducible artifacts.

## Problem Statement

Given a pet image, predict a segmentation mask that assigns each pixel to one of the dataset mask classes. The goal is to compare the model prediction with the ground-truth trimap annotation and evaluate segmentation quality using pixel accuracy and Mean IoU.

## Dataset Note

The project uses the Oxford-IIIT Pet dataset because it provides pet images and trimap segmentation masks. The script can download the dataset archives from the official Oxford VGG URLs when the expected folders are missing.

Expected local dataset layout after download/extraction:

```text
data/
  images/
  annotations/
    trimaps/
  downloads/
    images.tar.gz
    annotations.tar.gz
```

The dataset is not committed to this repository. The local coursework copy contains thousands of image and annotation files plus large compressed archives, so it should remain untracked.

## Features

- Downloads the Oxford-IIIT Pet image and annotation archives if local data is missing.
- Pairs each image with its matching trimap segmentation mask.
- Resizes images and masks to `160x160`.
- Normalizes image pixels to `[0, 1]`.
- Converts trimap mask labels to integer class IDs.
- Creates train, validation, and test splits.
- Applies random horizontal flip augmentation during training.
- Builds and trains a U-Net/Xception-style semantic segmentation model.
- Saves local visualizations for image/mask examples, training curves, and predicted masks.
- Evaluates test loss, pixel accuracy, and Mean IoU.

## Technologies Used

- Python 3.11
- TensorFlow / Keras
- NumPy
- Matplotlib

## Segmentation Pipeline

1. Set random seeds for reproducibility.
2. Download and extract the Oxford-IIIT Pet images and annotations if needed.
3. Match `.jpg` image files with trimap `.png` mask files.
4. Split image/mask pairs into train, validation, and test sets.
5. Load images with TensorFlow I/O, resize them to `160x160`, and normalize pixels.
6. Load masks, resize them with nearest-neighbor interpolation, and convert labels to class IDs.
7. Build `tf.data.Dataset` pipelines with batching and prefetching.
8. Train the segmentation model with callbacks for checkpointing, early stopping, and learning-rate reduction.
9. Evaluate the best saved model on the test set.
10. Generate local prediction visualizations comparing input image, ground-truth mask, and predicted mask.

## Model Architecture Summary

The model is implemented in `build_unet_xception()` and follows an encoder-decoder segmentation design:

- Input: `160x160x3` RGB image.
- Encoder: convolution, batch normalization, ReLU activation, separable convolutions, max pooling, and residual connections.
- Decoder: transposed convolutions, batch normalization, ReLU activation, upsampling, and residual connections.
- Output: `Conv2D` layer with `softmax` activation for 3 segmentation classes.

The training setup uses Adam optimizer, sparse categorical cross-entropy loss, and sparse categorical pixel accuracy as the main training metric.

## Project Structure

```text
pet-image-segmentation-unet/
  README.md
  requirements.txt
  .gitignore
  lab5_unet_xception_segmentation.py
  data/
    README.md
```

Local-only files and folders that should not be committed:

```text
Lab_5.ipynb                    # Executed notebook copy; commit only after stripping outputs
data/images/
data/annotations/
data/downloads/
models/
outputs/
__pycache__/
```

## How to Run

Create and activate a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
py -3.11 -m pip install -r requirements.txt
```

Run the segmentation pipeline:

```powershell
py -3.11 .\lab5_unet_xception_segmentation.py
```

The script downloads the dataset if needed, trains the model, evaluates it, and writes local outputs to `outputs/` and `models/`.

## Results / Sample Output

Running the script generates local artifacts such as:

- `outputs/00_dataset_summary.txt`
- `outputs/01_images_and_masks.png`
- `outputs/02_training_history.png`
- `outputs/03_test_predictions.png`
- `outputs/04_test_metrics.txt`
- `models/best_unet_xception.keras`

These files are intentionally excluded from GitHub. The trained model checkpoint and generated figures can be recreated locally by running the script.

## Limitations

- The full Oxford-IIIT Pet dataset is not included in the repository.
- Trained models and checkpoints are not included.
- The notebook currently contains executed outputs and should only be committed after stripping outputs.
- Full training can take time depending on hardware.
- The model is designed for this academic pet segmentation dataset and is not a general-purpose segmentation system.

## What I Learned

- How semantic segmentation differs from image classification.
- How to prepare image/mask pairs for supervised segmentation.
- How to build a TensorFlow `tf.data` input pipeline.
- How encoder-decoder networks preserve spatial information for pixel-level prediction.
- How to evaluate segmentation using pixel accuracy and Mean IoU.
- Why datasets, checkpoints, generated figures, and local outputs should be excluded from a clean public repository.

## Future Improvements

- Add command-line arguments for dataset path, image size, batch size, and epochs.
- Add lightweight unit tests for mask loading and image/mask pairing.
- Add a small CI workflow for syntax checks.
- Add output-free notebook documentation for walkthrough purposes.
- Add additional segmentation metrics such as per-class IoU.
