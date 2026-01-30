# Subject       : MECS1033 Advanced Artificial Intelligence
# Task          : Assignment 4 - Deep Learning
# Script name   : pneumonia_detector.py
# Description   : Pneumonia detection from chest x-ray images using transfer learning
# Author        : MEC255017 - luqmannaim@graduate.utm.my

# Import necessary libraries
import os
import json
from dataclasses import dataclass
from typing import Any, Dict, Tuple

# Numpy library
import numpy as np

# TensorFlow library
import tensorflow as tf

# Matplotlib library for plotting
import matplotlib.pyplot as plt

@dataclass
class Settings:
    """Settings class for model hyperparameters and paths"""

    # Dataset directory
    data_dir: str = "chest_xray"

    # Output directory
    out_dir: str = "outputs"

    # Image settings
    img_size: int = 224             # 224 most common imagenet input (smaller is faster but less accurate, bigger is slower but more accurate)
    batch_size: int = 32            # Images per training step (smaller to save RAM, bigger to go faster but consumes more RAM)
    seed: int = 42                  # Randomness control. Keep it fixed at random number 42 for repeatable results

    # Training schedule
    epochs_head: int = 5            # Start with 5 epochs for new head (<5 may underfit, >5 might overfit)
    epochs_finetune: int = 5        # Fine tune the model with 5 epochs (0 skips tuning, >5 might overfit)
    finetune_layers: int = 30       # How many of the last base layers to unfreeze (0 means none, >30 might overfit)

    # Model tuning parameters
    dropout: float = 0.2            # 20% neuron dropout to help reduce overfitting (0.0 means no dropout, 1.0 means drop all)
    lr_head: float = 1e-3           # Learning rate for the new top layer (1e-4 is slower but safer, 1e-2 is faster can be unstable)
    lr_finetune: float = 1e-5       # Learning rate for fine-tuning. 1e-5 is a safe default (1e-4 to make it faster, 1e-6 to make it slower)

def step(title: str) -> None:
    """Helper function to print progress steps"""
    print(f"\n=== {title} ===")


def set_seeds(seed: int) -> None:
    """Set seeds to make results deterministic"""

    # Set TensorFlow random seed
    tf.keras.utils.set_random_seed(seed)

    try:

        # Tries to make math more deterministic
        tf.config.experimental.enable_op_determinism()

    except Exception:

        # Pass if determinism not supported
        pass

def load_datasets(
    data_dir: str,
    img_size: int,
    batch_size: int,
    seed: int,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, Dict[str, int]]:
    """Load datasets to tensorlow"""

    # Create paths to dataset
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    test_dir = os.path.join(data_dir, "test")

    # Common dataset parameters
    common = dict(
        image_size=(img_size, img_size),
        batch_size=batch_size,
        seed=seed,
        label_mode="binary",  # Binary labeling (pneumonia=1, normal=0)
    )

    # Build training dataset. Shuffle enabled for training
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir, shuffle=True, **common
    )

    # Build validation dataset. Shuffle disabled for consistency
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir, shuffle=False, **common
    )

    # Build test dataset. Shuffle disabled for consistency
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir, shuffle=False, **common
    )

    # Map class names to integers (pneumonia=1, normal=0)
    class_names = train_ds.class_names
    class_to_index = {name: i for i, name in enumerate(class_names)}

    # Subfunction to preprocess images using mobilenet
    def prep(x, y):
        x = tf.cast(x, tf.float32)
        x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
        return x, y

    # Allow tensorflow to choose good tuning parameters based on hardware
    autotune = tf.data.AUTOTUNE

    # Preprocess and tune training set
    train_ds = train_ds.map(prep, num_parallel_calls=autotune).prefetch(autotune)

    # Preprocess and tune validation set
    val_ds = val_ds.map(prep, num_parallel_calls=autotune).prefetch(autotune)

    # Preprocess and tune test set
    test_ds = test_ds.map(prep, num_parallel_calls=autotune).prefetch(autotune)

    # Return datasets and class mapping
    return train_ds, val_ds, test_ds, class_to_index

def compute_class_weights(train_dir: str, class_to_index: Dict[str, int]) -> Dict[int, float]:
    """Create class weights from the training folder"""

    # Count images per class
    image_counts: Dict[int, int] = {}
    for class_name, class_index in class_to_index.items():

        # Path to class folder
        class_folder = os.path.join(train_dir, class_name)

        # Count how many jpeg files are in the folder
        count = 0
        if os.path.isdir(class_folder):
            for filename in os.listdir(class_folder):
                if filename.lower().endswith(".jpeg"):
                    count += 1

        # Store count
        image_counts[class_index] = count

    # Get total image count
    total_images = sum(image_counts.values())
        
    # Get number of classes
    num_classes = len(image_counts)

    # Compute class weights
    class_weights: Dict[int, float] = {}
    for class_index, count in image_counts.items():

        # Avoid division by zero
        if count == 0: class_weights[class_index] = 1.0

        # Compute weight with formula
        else: class_weights[class_index] = total_images / (num_classes * count)

    # Return wieghts
    return class_weights


def compile_model(model: tf.keras.Model, learning_rate: float) -> None:
    """Compile sets the optimizer, loss, and metrics."""

    # Compile model with given learning rate
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),    # Use adam optimizer for better results
        loss=tf.keras.losses.BinaryCrossentropy(),                          # Binary crossentropy for binary classification problems
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),               # Accuracy metric
            tf.keras.metrics.Precision(name="precision"),                   # Precision metric
            tf.keras.metrics.Recall(name="recall"),                         # Recall metric
            tf.keras.metrics.AUC(name="auc"),                               # Area Under Curve (AUC) metric
        ],
    )

def build_model(img_size: int, dropout: float, lr_head: float) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """Build transfer learning model"""

    # Pretrained feature extractor for base model
    base_model = tf.keras.applications.MobileNetV2(
        include_top=False,                              # Exclude final classification layer because we will add our own
        weights="imagenet",                             # Load weights pretrained from imagenet
        input_shape=(img_size, img_size, 3),            # Input shape for chest x-ray images
    )

    # Do not train the base model initially
    base_model.trainable = False

    # Build new classification head
    inputs = tf.keras.Input(shape=(img_size, img_size, 3))

    # Pass inputs through base model
    x = base_model(inputs, training=False)

    # Convert image features into a list using global average pooling
    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    # Dropout to reduce overfitting
    x = tf.keras.layers.Dropout(dropout)(x)

    # Final output layer with sigmoid activation for binary classification
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)

    # Create the full model
    model = tf.keras.Model(inputs, outputs, name="pneumonia_mobilenetv2")

    # Compile full model for training
    compile_model(model, learning_rate=lr_head)

    # Return full model and base model
    return model, base_model


def prepare_finetune(base_model: tf.keras.Model, finetune_layers: int) -> None:
    """Prepare model for fine tuning"""

    # Now we can train the base model :)
    base_model.trainable = True

    # Freeze all layers except the last N layers
    if finetune_layers > 0:
        for layer in base_model.layers[:-finetune_layers]:
            layer.trainable = False

    # Freeze all batch normalization layers to avoid unstable training
    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

def plot_training_curves(history_a: tf.keras.callbacks.History, history_b: tf.keras.callbacks.History, out_dir: str) -> Tuple[str, str]:
    """Save metric plots"""

    # Combine the two training histories into one timeline
    hist: Dict[str, list] = {k: list(v) for k, v in history_a.history.items()}
    for key, values in history_b.history.items():
        if key not in hist:
            hist[key] = []
        hist[key].extend(list(values))

    # Get available metric keys
    keys = set(hist.keys())

    # Plot loss curve
    loss_png = os.path.join(out_dir, "training_curves_loss.png")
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

    # Plot accuracy curve
    acc_png = os.path.join(out_dir, "training_curves_acc.png")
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

    return loss_png, acc_png

def plot_confusion_matrix(y_true: np.ndarray, y_prob: np.ndarray, out_path: str, threshold: float = 0.5) -> Dict[str, int]:
    """Plot confusion matrix"""

    # Convert probabilities into classes using threshold
    y_pred = (y_prob >= threshold).astype(np.int32)

    # Compute confusion matrix
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))     # True Negative
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))     # False Positive
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))     # False Negative
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))     # True Positive
    cm = np.array([[tn, fp], [fn, tp]], dtype=np.int32) # Confusion matrix

    # Plot confusion matrix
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

    # Return confusion matrix values
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute metrics"""

    # Get flattened true labels and predicted probabilities
    y_true_i = y_true.astype(np.int32).reshape(-1)
    y_prob_f = y_prob.astype(np.float32).reshape(-1)

    # Confusion matrix at threshold
    y_pred_i = (y_prob_f >= threshold).astype(np.int32)

    # Compute confusion matrix values
    tn = int(np.sum((y_true_i == 0) & (y_pred_i == 0))) # True Negative
    fp = int(np.sum((y_true_i == 0) & (y_pred_i == 1))) # False Positive
    fn = int(np.sum((y_true_i == 1) & (y_pred_i == 0))) # False Negative
    tp = int(np.sum((y_true_i == 1) & (y_pred_i == 1))) # True Positive

    # Compute metrics
    total = tn + fp + fn + tp
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0.0

    # Compute Area Under Curve (AUC) using Receiver Operating Characteristic (ROC)
    auc_metric = tf.keras.metrics.AUC(curve="ROC")
    auc_metric.update_state(y_true_i, y_prob_f)
    auc_roc = float(auc_metric.result().numpy())

    # Return metrics
    return {
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "auc_roc": auc_roc,
    }

def evaluate_model(model: tf.keras.Model, test_ds: tf.data.Dataset, out_dir: str) -> Dict[str, Any]:
    """Evaluate on the test set and save confusion matrix"""

    # Default sigmoid cutoff threshold
    thresh = 0.5

    # Run keras evaluation
    results = model.evaluate(test_ds, verbose=0)

    # Map metric names to their values
    metrics: Dict[str, Any] = dict(zip(model.metrics_names, [float(x) for x in results]))

    # Gather predictions for confusion matrix
    y_true_list = []
    y_prob_list = []
    for x_batch, y_batch in test_ds:

        # Predict probabilities for each batch
        probs = model.predict(x_batch, verbose=0).reshape(-1)
        y_prob_list.append(probs)
        y_true_list.append(y_batch.numpy().reshape(-1))

    # True labels
    y_true = np.concatenate(y_true_list).astype(np.int32)

    # Predicted probabilities
    y_prob = np.concatenate(y_prob_list).astype(np.float32)

    # Save confusion matrix at threshold
    cm_path = os.path.join(out_dir, "confusion_matrix.png")
    metrics[f"confusion_matrix@{thresh}"] = plot_confusion_matrix(y_true, y_prob, cm_path, threshold=thresh)

    # Compute metrics
    metrics_thresh = compute_metrics(y_true, y_prob, threshold=thresh)
    metrics[f"accuracy@{thresh}"] = metrics_thresh["accuracy"]
    metrics[f"precision@{thresh}"] = metrics_thresh["precision"]
    metrics[f"recall@{thresh}"] = metrics_thresh["recall"]
    metrics[f"specificity@{thresh}"] = metrics_thresh["specificity"]
    metrics[f"f1@{thresh}"] = metrics_thresh["f1"]
    metrics[f"auc_roc@{thresh}"] = metrics_thresh["auc_roc"]

    # Return metrics
    return metrics

def main() -> None:
    """Main function to orchestrate pipeline"""

    #######################
    # STEP 1: PREPARATION #
    #######################

    # Print step title
    step("STEP 1: PREPARATION")

    # Load settings
    cfg = Settings()

    # Get dataset folder
    data_dir = cfg.data_dir
    print(f"Loaded dataset folder: {data_dir}")

    # Create output folder
    out_dir = cfg.out_dir
    os.makedirs(out_dir, exist_ok=True)
    print(f"Created output folder: {out_dir}")

    # Set random seeds
    set_seeds(cfg.seed)
    print(f"Set random seed to: {cfg.seed}")

    #########################################
    # STEP 2: TRAIN, VALIDATION, TEST SPLIT #
    #########################################

    # Print step title
    step("STEP 2: TRAIN, VALIDATION, TEST SPLIT")

    # Build tensorlflow objects from dataset
    print("Loading datasets...")
    train_ds, val_ds, test_ds, class_to_index = load_datasets(
        data_dir=data_dir,
        img_size=cfg.img_size,
        batch_size=cfg.batch_size,
        seed=cfg.seed,
    )
    print(f"Class mapping [folder: label]: {class_to_index}")

    #################################
    # STEP 3: COMPUTE CLASS WEIGHTS #
    #################################

    # Print step title
    step("STEP 3: COMPUTE CLASS WEIGHTS")

    # Get training path
    train_dir = os.path.join(data_dir, "train")

    # Compute class weights
    print("Computing class weights...")
    class_weights = compute_class_weights(train_dir, class_to_index)
    print(f"Class weights [label: weight]: {class_weights}")

    #######################
    # STEP 4: BUILD MODEL #
    #######################

    # Print step title
    step("STEP 4: BUILD MODEL")

    # Build transfer learning model with hyperparameters from settings
    print("Building model...")
    model, base_model = build_model(img_size=cfg.img_size, dropout=cfg.dropout, lr_head=cfg.lr_head)

    # Print model summary
    model.summary()

    # Training callbacks
    print("Setting up callbacks...")
    callbacks = [

        # Save the best model based on AUC score
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(out_dir, "best_model.keras"),     # Model file path
            monitor="val_auc",                                      # Monitor AUC score
            mode="max",                                             # Maximize AUC score  
            save_best_only=True,                                    # Save only the best model
            verbose=1,                                              # Verbose output
        ),

        # Stop training early if AUC score doesn't improve after 3 epochs
        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc",                                      # Monitor AUC score
            mode="max",                                             # Maximize AUC score
            patience=3,                                             # Number of epochs with no improvement
            restore_best_weights=True,                              # Restore best weights after stopping
            verbose=1,                                              # Verbose output
        ),
    ]

    #######################
    # STEP 5: TRAIN MODEL #
    #######################

    # Print step title
    step("STEP 5: TRAIN MODEL")

    # Train only the classification head first
    print("Starting head training...")
    hist_a = model.fit(
        train_ds,                       # Training dataset
        validation_data=val_ds,         # Validation dataset
        epochs=cfg.epochs_head,         # Number of epochs for head training from settings
        class_weight=class_weights,     # Computed class weights
        callbacks=callbacks,            # Training callbacks
        verbose=2,                      # One line per epoch
    )

    ###########################
    # STEP 6: FINE-TUNE MODEL #
    ###########################

    # Print step title
    step("STEP 6: FINE-TUNE MODEL")

    # Prepare mode for fine tuning
    print("Preparing model...")
    prepare_finetune(base_model, finetune_layers=cfg.finetune_layers)

    # Compile model with a lower learning rate
    print("Compiling model...")
    compile_model(model, learning_rate=cfg.lr_finetune)

    # Start model fine tuning
    print("Starting fine tuning...")
    hist_b = model.fit(
        train_ds,                       # Training dataset
        validation_data=val_ds,         # Validation dataset
        epochs=cfg.epochs_finetune,     # Number of epochs for fine tuning from settings
        class_weight=class_weights,     # Computed class weights
        callbacks=callbacks,            # Training callbacks
        verbose=2,                      # One line per epoch
    )

    ########################
    # STEP 7: PLOT RESULTS #
    ########################

    # Print step title
    step("STEP 7: PLOT RESULTS")

    # Save model
    final_path = os.path.join(out_dir, "final_model.keras")
    model.save(final_path)
    print(f"Saved final model to: {final_path}")

    # Plot training curves
    loss_png, acc_png = plot_training_curves(hist_a, hist_b, out_dir)
    print(f"Saved loss curves to: {loss_png}")
    print(f"Saved accuracy curves to: {acc_png}")

    ##########################
    # STEP 8: EVALUATE MODEL #
    ##########################

    # Print step title
    step("STEP 8: EVALUATE MODEL")

    # Evaluate model on the test set
    print("Evaluating model on test set...")
    metrics = evaluate_model(model, test_ds, out_dir)

    # Save metrics to JSON file
    metrics_path = os.path.join(out_dir, "test_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Test metrics: {json.dumps(metrics, indent=2)}")
    print(f"Saved metrics to: {metrics_path}")
    
    # Done!
    step("ALL DONE")

if __name__ == "__main__":
    main()
