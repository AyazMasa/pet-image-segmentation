"""Lab 5: Advanced image segmentation with a U-Net Xception-style model.

Dataset:
    Oxford-IIIT Pet dataset with trimap segmentation masks.

This script covers the full assignment workflow:
1. Download a public dataset with masks.
2. Prepare and normalize the data.
3. Visualize images and masks.
4. Build a U-Net Xception-style model.
5. Train the model and save the best checkpoint.
6. Predict masks on test data and compare them with ground-truth masks.
"""

from __future__ import annotations

import random
import tarfile
from pathlib import Path
from typing import List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"
MODEL_DIR = ROOT_DIR / "models"

SEED = 42
IMG_SIZE = (160, 160)
BATCH_SIZE = 16
NUM_CLASSES = 3
EPOCHS = 15

IMAGES_URL = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz"
ANNOTATIONS_URL = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz"

Pair = Tuple[Path, Path]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def download_archive(url: str, data_dir: Path) -> Path:
    ensure_dir(data_dir)
    archive_path = keras.utils.get_file(
        fname=url.rsplit("/", maxsplit=1)[-1],
        origin=url,
        cache_dir=str(data_dir),
        cache_subdir="downloads",
    )
    return Path(archive_path)


def extract_archive(archive_path: Path, target_dir: Path) -> None:
    with tarfile.open(archive_path) as archive:
        archive.extractall(path=target_dir)


def prepare_dataset_files(data_dir: Path = DATA_DIR) -> List[Pair]:
    ensure_dir(data_dir)

    images_dir = data_dir / "images"
    trimaps_dir = data_dir / "annotations" / "trimaps"

    if not images_dir.exists():
        images_archive = download_archive(IMAGES_URL, data_dir)
        extract_archive(images_archive, data_dir)

    if not trimaps_dir.exists():
        annotations_archive = download_archive(ANNOTATIONS_URL, data_dir)
        extract_archive(annotations_archive, data_dir)

    pairs: List[Pair] = []
    for image_path in sorted(images_dir.glob("*.jpg")):
        mask_path = trimaps_dir / f"{image_path.stem}.png"
        if mask_path.exists():
            pairs.append((image_path, mask_path))

    if not pairs:
        raise FileNotFoundError("No image-mask pairs were found in the dataset folders.")

    return pairs


def split_dataset_pairs(
    pairs: Sequence[Pair],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = SEED,
) -> Tuple[List[Pair], List[Pair], List[Pair]]:
    shuffled_pairs = list(pairs)
    random.Random(seed).shuffle(shuffled_pairs)

    total = len(shuffled_pairs)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    train_pairs = shuffled_pairs[:train_end]
    val_pairs = shuffled_pairs[train_end:val_end]
    test_pairs = shuffled_pairs[val_end:]
    return train_pairs, val_pairs, test_pairs


def load_image_tensor(image_path: tf.Tensor) -> tf.Tensor:
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.cast(image, tf.float32) / 255.0
    return image


def load_mask_tensor(mask_path: tf.Tensor) -> tf.Tensor:
    mask = tf.io.read_file(mask_path)
    mask = tf.image.decode_png(mask, channels=1)
    mask = tf.image.resize(mask, IMG_SIZE, method="nearest")
    mask = tf.cast(mask, tf.int32) - 1
    mask = tf.clip_by_value(mask, 0, NUM_CLASSES - 1)
    return mask


def load_sample(image_path: tf.Tensor, mask_path: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    image = load_image_tensor(image_path)
    mask = load_mask_tensor(mask_path)
    return image, mask


def augment_sample(image: tf.Tensor, mask: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    should_flip = tf.random.uniform(()) > 0.5
    image = tf.cond(
        should_flip,
        lambda: tf.image.flip_left_right(image),
        lambda: image,
    )
    mask = tf.cond(
        should_flip,
        lambda: tf.image.flip_left_right(mask),
        lambda: mask,
    )
    return image, mask


def build_dataset(
    pairs: Sequence[Pair],
    batch_size: int = BATCH_SIZE,
    training: bool = False,
) -> tf.data.Dataset:
    image_paths = [str(image_path) for image_path, _ in pairs]
    mask_paths = [str(mask_path) for _, mask_path in pairs]

    dataset = tf.data.Dataset.from_tensor_slices((image_paths, mask_paths))
    if training:
        dataset = dataset.shuffle(len(image_paths), seed=SEED, reshuffle_each_iteration=True)

    dataset = dataset.map(load_sample, num_parallel_calls=tf.data.AUTOTUNE)

    if training:
        dataset = dataset.map(augment_sample, num_parallel_calls=tf.data.AUTOTUNE)

    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset


def pair_to_numpy(pair: Pair) -> Tuple[np.ndarray, np.ndarray]:
    image_path, mask_path = pair
    image = load_image_tensor(tf.constant(str(image_path))).numpy()
    mask = load_mask_tensor(tf.constant(str(mask_path))).numpy().squeeze(-1)
    return image, mask


def visualize_dataset_samples(
    pairs: Sequence[Pair],
    output_path: Path,
    max_samples: int = 4,
):
    sample_pairs = list(pairs[:max_samples])
    fig, axes = plt.subplots(len(sample_pairs), 2, figsize=(9, 3.5 * len(sample_pairs)))

    if len(sample_pairs) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_index, pair in enumerate(sample_pairs):
        image, mask = pair_to_numpy(pair)

        axes[row_index, 0].imshow(image)
        axes[row_index, 0].set_title(f"Input image {row_index + 1}")
        axes[row_index, 0].axis("off")

        axes[row_index, 1].imshow(mask, cmap="viridis", vmin=0, vmax=NUM_CLASSES - 1)
        axes[row_index, 1].set_title(f"Ground-truth mask {row_index + 1}")
        axes[row_index, 1].axis("off")

    fig.suptitle("Oxford-IIIT Pet samples: images and segmentation masks")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    ensure_dir(output_path.parent)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    return fig


def build_unet_xception(
    input_shape: Tuple[int, int, int] = IMG_SIZE + (3,),
    num_classes: int = NUM_CLASSES,
) -> keras.Model:
    inputs = keras.Input(shape=input_shape)

    x = keras.layers.Conv2D(32, 3, strides=2, padding="same")(inputs)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Activation("relu")(x)
    previous_block_activation = x

    for filters in [64, 128, 256]:
        x = keras.layers.Activation("relu")(x)
        x = keras.layers.SeparableConv2D(filters, 3, padding="same")(x)
        x = keras.layers.BatchNormalization()(x)

        x = keras.layers.Activation("relu")(x)
        x = keras.layers.SeparableConv2D(filters, 3, padding="same")(x)
        x = keras.layers.BatchNormalization()(x)

        x = keras.layers.MaxPooling2D(3, strides=2, padding="same")(x)

        residual = keras.layers.Conv2D(filters, 1, strides=2, padding="same")(
            previous_block_activation
        )
        x = keras.layers.Add()([x, residual])
        previous_block_activation = x

    for filters in [256, 128, 64, 32]:
        x = keras.layers.Activation("relu")(x)
        x = keras.layers.Conv2DTranspose(filters, 3, padding="same")(x)
        x = keras.layers.BatchNormalization()(x)

        x = keras.layers.Activation("relu")(x)
        x = keras.layers.Conv2DTranspose(filters, 3, padding="same")(x)
        x = keras.layers.BatchNormalization()(x)

        x = keras.layers.UpSampling2D(2)(x)

        residual = keras.layers.UpSampling2D(2)(previous_block_activation)
        residual = keras.layers.Conv2D(filters, 1, padding="same")(residual)
        x = keras.layers.Add()([x, residual])
        previous_block_activation = x

    outputs = keras.layers.Conv2D(num_classes, 3, activation="softmax", padding="same")(x)
    return keras.Model(inputs, outputs, name="unet_xception_style")


def compile_model(model: keras.Model, learning_rate: float = 1e-3) -> keras.Model:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="pixel_accuracy")],
    )
    return model


def train_model(
    model: keras.Model,
    train_dataset: tf.data.Dataset,
    val_dataset: tf.data.Dataset,
    model_dir: Path = MODEL_DIR,
    epochs: int = EPOCHS,
):
    ensure_dir(model_dir)
    best_model_path = model_dir / "best_unet_xception.keras"

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(best_model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=epochs,
        callbacks=callbacks,
    )
    return history, best_model_path


def plot_training_history(history, output_path: Path):
    history_dict = history.history

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(history_dict["loss"], label="Train loss")
    axes[0].plot(history_dict["val_loss"], label="Validation loss")
    axes[0].set_title("Loss per epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history_dict["pixel_accuracy"], label="Train accuracy")
    axes[1].plot(history_dict["val_pixel_accuracy"], label="Validation accuracy")
    axes[1].set_title("Pixel accuracy per epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    ensure_dir(output_path.parent)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    return fig


def evaluate_test_metrics(model: keras.Model, test_dataset: tf.data.Dataset) -> dict:
    test_loss, test_pixel_accuracy = model.evaluate(test_dataset, verbose=1)

    mean_iou = keras.metrics.MeanIoU(num_classes=NUM_CLASSES)
    for images, true_masks in test_dataset:
        predicted_logits = model(images, training=False)
        predicted_masks = tf.argmax(predicted_logits, axis=-1, output_type=tf.int32)
        true_masks = tf.squeeze(true_masks, axis=-1)
        mean_iou.update_state(true_masks, predicted_masks)

    return {
        "test_loss": float(test_loss),
        "test_pixel_accuracy": float(test_pixel_accuracy),
        "test_mean_iou": float(mean_iou.result().numpy()),
    }


def visualize_predictions(
    model: keras.Model,
    pairs: Sequence[Pair],
    output_path: Path,
    max_samples: int = 6,
):
    sample_pairs = list(pairs[:max_samples])
    fig, axes = plt.subplots(len(sample_pairs), 3, figsize=(12, 3.5 * len(sample_pairs)))

    if len(sample_pairs) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_index, pair in enumerate(sample_pairs):
        image, true_mask = pair_to_numpy(pair)
        predicted_logits = model.predict(np.expand_dims(image, axis=0), verbose=0)
        predicted_mask = np.argmax(predicted_logits[0], axis=-1)

        axes[row_index, 0].imshow(image)
        axes[row_index, 0].set_title(f"Test image {row_index + 1}")
        axes[row_index, 0].axis("off")

        axes[row_index, 1].imshow(true_mask, cmap="viridis", vmin=0, vmax=NUM_CLASSES - 1)
        axes[row_index, 1].set_title("Ground-truth mask")
        axes[row_index, 1].axis("off")

        axes[row_index, 2].imshow(
            predicted_mask,
            cmap="viridis",
            vmin=0,
            vmax=NUM_CLASSES - 1,
        )
        axes[row_index, 2].set_title("Predicted mask")
        axes[row_index, 2].axis("off")

    fig.suptitle("Ground-truth vs predicted segmentation masks")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    ensure_dir(output_path.parent)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    return fig


def save_text_report(lines: Sequence[str], output_path: Path) -> None:
    ensure_dir(output_path.parent)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    set_seed(SEED)

    ensure_dir(DATA_DIR)
    ensure_dir(OUTPUT_DIR)
    ensure_dir(MODEL_DIR)

    pairs = prepare_dataset_files(DATA_DIR)
    train_pairs, val_pairs, test_pairs = split_dataset_pairs(pairs)

    dataset_report = [
        "Lab 5 dataset summary",
        f"Total pairs: {len(pairs)}",
        f"Training pairs: {len(train_pairs)}",
        f"Validation pairs: {len(val_pairs)}",
        f"Test pairs: {len(test_pairs)}",
        f"Image size: {IMG_SIZE[0]}x{IMG_SIZE[1]}",
        f"Number of classes: {NUM_CLASSES}",
        f"Batch size: {BATCH_SIZE}",
        f"Epochs: {EPOCHS}",
    ]
    save_text_report(dataset_report, OUTPUT_DIR / "00_dataset_summary.txt")

    samples_figure = visualize_dataset_samples(
        train_pairs,
        OUTPUT_DIR / "01_images_and_masks.png",
        max_samples=4,
    )
    plt.close(samples_figure)

    train_dataset = build_dataset(train_pairs, batch_size=BATCH_SIZE, training=True)
    val_dataset = build_dataset(val_pairs, batch_size=BATCH_SIZE, training=False)
    test_dataset = build_dataset(test_pairs, batch_size=BATCH_SIZE, training=False)

    model = build_unet_xception(input_shape=IMG_SIZE + (3,), num_classes=NUM_CLASSES)
    compile_model(model, learning_rate=1e-3)
    model.summary()

    history, best_model_path = train_model(
        model,
        train_dataset,
        val_dataset,
        model_dir=MODEL_DIR,
        epochs=EPOCHS,
    )

    history_figure = plot_training_history(history, OUTPUT_DIR / "02_training_history.png")
    plt.close(history_figure)

    best_model = keras.models.load_model(best_model_path)
    metrics = evaluate_test_metrics(best_model, test_dataset)

    metric_report = [
        "Lab 5 test metrics",
        f"Test loss: {metrics['test_loss']:.4f}",
        f"Test pixel accuracy: {metrics['test_pixel_accuracy']:.4f}",
        f"Test mean IoU: {metrics['test_mean_iou']:.4f}",
        f"Best model: {best_model_path}",
    ]
    save_text_report(metric_report, OUTPUT_DIR / "04_test_metrics.txt")

    predictions_figure = visualize_predictions(
        best_model,
        test_pairs,
        OUTPUT_DIR / "03_test_predictions.png",
        max_samples=6,
    )
    plt.close(predictions_figure)

    print("\n".join(dataset_report))
    print()
    print("\n".join(metric_report))


if __name__ == "__main__":
    main()
