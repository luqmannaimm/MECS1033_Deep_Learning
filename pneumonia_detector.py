# Subject       : MECS1033 Advanced Artificial Intelligence
# Task          : Assignment 3 - Optimization
# Script name   : optimization.py
# Description   : Optimization using Ant Colony Optimization
# Author        : MEC255017 - luqmannaim@graduate.utm.my

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import tensorflow as tf


@dataclass
class Settings:
    """Edit these values to fine-tune training.

    Kid version: these are the knobs you can turn.
    Change them, then run the script again.
    """

    # Where your dataset lives. If None, the script will try ./chest_xray
    data_dir: Optional[str] = None

    # Where to save the trained model and result images
    out_dir: str = "outputs"

    # Image + training settings
    img_size: int = 224
    batch_size: int = 32
    seed: int = 42

    # Training schedule
    epochs_head: int = 5
    epochs_finetune: int = 5
    finetune_layers: int = 30

    # Model tuning
    dropout: float = 0.2
    lr_head: float = 1e-3
    lr_finetune: float = 1e-5

    # If True, skip training and only test a saved model
    eval_only: bool = False

    # Optional path to a saved .keras model file (used when eval_only=True)
    model_path: Optional[str] = None


def step(title: str) -> None:
    """Print a big, friendly step header."""

    print(f"\n=== {title} ===")


def set_seeds(seed: int) -> None:
    """Make results more repeatable.

    Kid version: we try to make the computer 'roll the dice' the same way each time.
    """

    tf.keras.utils.set_random_seed(seed)
    try:
        # Tries to make GPU/CPU math more deterministic.
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def require_dataset_folders(data_dir: str) -> Tuple[str, str, str]:
    """Check that train/ val/ test/ folders exist."""

    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    test_dir = os.path.join(data_dir, "test")
    for folder in (train_dir, val_dir, test_dir):
        if not os.path.isdir(folder):
            raise FileNotFoundError(
                f"Missing folder: {folder}\n"
                "Expected: train/, val/, test/ inside your data folder."
            )
    return train_dir, val_dir, test_dir


def load_datasets(
    data_dir: str,
    img_size: int,
    batch_size: int,
    seed: int,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, Dict[str, int]]:
    """Load images from folders and turn them into TensorFlow datasets.

    Kid version: we pick up image files from folders and pack them into neat batches.
    """

    train_dir, val_dir, test_dir = require_dataset_folders(data_dir)

    common = dict(
        image_size=(img_size, img_size),
        batch_size=batch_size,
        seed=seed,
        label_mode="binary",  # labels are 0/1
    )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir, shuffle=True, **common
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir, shuffle=False, **common
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir, shuffle=False, **common
    )

    # This tells us which folder name became label 0 vs label 1.
    class_names = train_ds.class_names
    class_to_index = {name: i for i, name in enumerate(class_names)}

    # MobileNetV2 wants images in a special numeric format.
    preprocess = tf.keras.applications.mobilenet_v2.preprocess_input

    def prep(x, y):
        x = tf.cast(x, tf.float32)
        x = preprocess(x)
        return x, y

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(prep, num_parallel_calls=autotune).prefetch(autotune)
    val_ds = val_ds.map(prep, num_parallel_calls=autotune).prefetch(autotune)
    test_ds = test_ds.map(prep, num_parallel_calls=autotune).prefetch(autotune)

    return train_ds, val_ds, test_ds, class_to_index


def compute_class_weights(train_dir: str, class_to_index: Dict[str, int]) -> Dict[int, float]:
    """Compute simple weights so the model pays attention to rare classes.

    Kid version: if we have fewer pneumonia pictures than normal pictures,
    we 'turn up the volume' on pneumonia examples.
    """

    counts: Dict[int, int] = {}
    for class_name, idx in class_to_index.items():
        class_folder = os.path.join(train_dir, class_name)
        num_images = 0
        for _, _, files in os.walk(class_folder):
            for name in files:
                if name.lower().endswith((".png", ".jpg", ".jpeg")):
                    num_images += 1
        counts[idx] = num_images

    total = sum(counts.values())
    if total == 0:
        return {0: 1.0, 1: 1.0}

    num_classes = len(counts)
    # weight_i = total / (num_classes * count_i)
    weights = {
        i: (total / (num_classes * c)) if c > 0 else 1.0
        for i, c in counts.items()
    }
    return weights


def compile_model(model: tf.keras.Model, learning_rate: float) -> None:
    """Compile sets the optimizer, loss, and metrics."""

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )


def build_model(img_size: int, dropout: float, lr_head: float) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """Build the transfer-learning model.

    Kid version:
    - We take a smart 'eye' that already knows general picture patterns (MobileNetV2)
    - We add a small decision layer that learns our 2 choices
    """

    base_model = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=(img_size, img_size, 3),
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(img_size, img_size, 3))
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs, name="pneumonia_mobilenetv2")

    compile_model(model, learning_rate=lr_head)
    return model, base_model


def prepare_finetune(base_model: tf.keras.Model, finetune_layers: int) -> None:
    """Unfreeze only the last N layers of the base model.

    Kid version: let the model change a little bit of its old knowledge,
    but not *all* of it, so it doesn't forget everything.
    """

    base_model.trainable = True

    if finetune_layers > 0:
        for layer in base_model.layers[:-finetune_layers]:
            layer.trainable = False

    # BatchNorm layers can get unstable when fine-tuning, so keep them frozen.
    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False


def plot_training_curves(history_a: tf.keras.callbacks.History, history_b: tf.keras.callbacks.History, out_dir: str) -> None:
    """Save loss/accuracy curves as images."""

    import matplotlib.pyplot as plt

    def merge(a: Dict[str, list], b: Dict[str, list]) -> Dict[str, list]:
        merged: Dict[str, list] = {k: list(v) for k, v in a.items()}
        for k, v in b.items():
            merged.setdefault(k, [])
            merged[k].extend(list(v))
        return merged

    hist = merge(history_a.history, history_b.history)
    keys = set(hist.keys())

    loss_png = os.path.join(out_dir, "training_curves_loss.png")
    acc_png = os.path.join(out_dir, "training_curves_acc.png")

    fig = plt.figure()
    if "loss" in keys:
        plt.plot(hist["loss"], label="loss")
    if "val_loss" in keys:
        plt.plot(hist["val_loss"], label="val_loss")
    plt.title("Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    fig.savefig(loss_png, dpi=150)
    plt.close(fig)

    fig = plt.figure()
    if "accuracy" in keys:
        plt.plot(hist["accuracy"], label="accuracy")
    if "val_accuracy" in keys:
        plt.plot(hist["val_accuracy"], label="val_accuracy")
    plt.title("Accuracy Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    fig.savefig(acc_png, dpi=150)
    plt.close(fig)


def save_confusion_matrix(y_true: np.ndarray, y_prob: np.ndarray, out_path: str, threshold: float = 0.5) -> Dict[str, int]:
    """Save a simple confusion matrix picture."""

    import matplotlib.pyplot as plt

    y_pred = (y_prob >= threshold).astype(np.int32)

    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))

    cm = np.array([[tn, fp], [fn, tp]], dtype=np.int32)

    fig = plt.figure()
    plt.imshow(cm)
    plt.title(f"Confusion Matrix (threshold={threshold:.2f})")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    for (i, j), val in np.ndenumerate(cm):
        plt.text(j, i, str(val), ha="center", va="center")
    plt.xticks([0, 1], ["NORMAL(0)", "PNEUMONIA(1)"])
    plt.yticks([0, 1], ["NORMAL(0)", "PNEUMONIA(1)"])
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def evaluate_model(model: tf.keras.Model, test_ds: tf.data.Dataset, out_dir: str) -> Dict[str, Any]:
    """Evaluate on the test set and save confusion matrix."""

    step("Final exam (test set)")
    results = model.evaluate(test_ds, verbose=1)
    metrics: Dict[str, Any] = dict(zip(model.metrics_names, [float(x) for x in results]))

    # Gather predictions so we can build a confusion matrix.
    y_true_list = []
    y_prob_list = []
    for x_batch, y_batch in test_ds:
        probs = model.predict(x_batch, verbose=0).reshape(-1)
        y_prob_list.append(probs)
        y_true_list.append(y_batch.numpy().reshape(-1))

    y_true = np.concatenate(y_true_list).astype(np.int32)
    y_prob = np.concatenate(y_prob_list).astype(np.float32)

    cm_path = os.path.join(out_dir, "confusion_matrix.png")
    metrics["confusion_matrix@0.5"] = save_confusion_matrix(y_true, y_prob, cm_path, threshold=0.5)
    return metrics


def pick_default_data_dir(value: Optional[str]) -> str:
    """Pick a nice default dataset folder."""

    if value:
        return value

    candidate = os.path.join(os.getcwd(), "chest_xray")
    if os.path.isdir(candidate):
        return candidate

    raise SystemExit(
        "Could not find a dataset folder. Either:\n"
        "- Put the dataset in './chest_xray', or\n"
        "- Run: python pneumonia_detector.py --data_dir .\\chest_xray"
    )


def pick_model_path(out_dir: str, value: Optional[str]) -> str:
    """Pick a model path for eval-only mode."""

    if value:
        return value
    best = os.path.join(out_dir, "best_model.keras")
    final = os.path.join(out_dir, "final_model.keras")
    return best if os.path.isfile(best) else final


def main() -> None:
    # Change values in Settings() above to fine tune.
    cfg = Settings()

    # Step 0: choose folders
    data_dir = pick_default_data_dir(cfg.data_dir)
    out_dir = cfg.out_dir
    os.makedirs(out_dir, exist_ok=True)

    step("Step 1: Get ready")
    print("Dataset folder:", data_dir)
    print("Output folder:", out_dir)
    set_seeds(cfg.seed)

    step("Step 2: Load pictures")
    train_ds, val_ds, test_ds, class_to_index = load_datasets(
        data_dir=data_dir,
        img_size=cfg.img_size,
        batch_size=cfg.batch_size,
        seed=cfg.seed,
    )
    print("Class mapping (folder -> label):", class_to_index)

    if cfg.eval_only:
        step("Step 3: Load a saved model")
        model_path = pick_model_path(out_dir, cfg.model_path)
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"Model file not found: {model_path}\n"
                "Train first, or pass --model_path to an existing .keras file."
            )
        print("Loading model:", model_path)
        model = tf.keras.models.load_model(model_path)

        metrics = evaluate_model(model, test_ds, out_dir)
        metrics_path = os.path.join(out_dir, "test_metrics.json")
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print("Saved metrics to:", metrics_path)
        print("Test metrics:", json.dumps(metrics, indent=2))
        return

    step("Step 3: Balance the classes")
    train_dir = os.path.join(data_dir, "train")
    class_weights = compute_class_weights(train_dir, class_to_index)
    print("Class weights (label -> weight):", class_weights)

    step("Step 4: Build the model")
    model, base_model = build_model(img_size=cfg.img_size, dropout=cfg.dropout, lr_head=cfg.lr_head)
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(out_dir, "best_model.keras"),
            monitor="val_auc",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc",
            mode="max",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    step("Step 5: Train the new top layer (base frozen)")
    hist_a = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=cfg.epochs_head,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    step("Step 6: Fine-tune a little bit")
    prepare_finetune(base_model, finetune_layers=cfg.finetune_layers)
    compile_model(model, learning_rate=cfg.lr_finetune)
    hist_b = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=cfg.epochs_finetune,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    step("Step 7: Save results")
    final_path = os.path.join(out_dir, "final_model.keras")
    model.save(final_path)
    print("Saved final model to:", final_path)

    plot_training_curves(hist_a, hist_b, out_dir)

    metrics = evaluate_model(model, test_ds, out_dir)
    metrics_path = os.path.join(out_dir, "test_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print("Saved metrics to:", metrics_path)
    print("Test metrics:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
