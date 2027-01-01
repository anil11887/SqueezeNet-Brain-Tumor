from pathlib import Path

import json
import numpy as np

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.dataset import CLASS_TO_IDX

def compute_metrics(y_true, y_pred):

    labels = list(CLASS_TO_IDX.values())

    class_names = list(CLASS_TO_IDX.keys())

    metrics = {

        "accuracy": accuracy_score(
            y_true,
            y_pred
        ),

        "macro_precision": precision_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "weighted_f1": f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="weighted",
            zero_division=0
        ),

        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=class_names,
            output_dict=True,
            zero_division=0
        ),

        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=labels
        ).tolist()
    }

    return metrics

def plot_confusion_matrix(
    y_true,
    y_pred,
    output_path
):

    class_names = list(CLASS_TO_IDX.keys())

    labels = list(CLASS_TO_IDX.values())

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.xlabel("Predicted class")

    plt.ylabel("Actual class")

    plt.title("SqueezeNet Confusion Matrix")

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

def plot_training_curves(
    history_path,
    output_dir
):

    history_path = Path(history_path)

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(history_path, "r", encoding="utf-8") as file:
        history = json.load(file)

    epochs = [
        row["epoch"]
        for row in history
    ]

    train_loss = [
        row["train_loss"]
        for row in history
    ]

    val_loss = [
        row["val_loss"]
        for row in history
    ]

    train_accuracy = [
        row["train_accuracy"]
        for row in history
    ]

    val_accuracy = [
        row["val_accuracy"]
        for row in history
    ]

    # Loss curves
    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        train_loss,
        label="Training Loss"
    )

    plt.plot(
        epochs,
        val_loss,
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        output_dir / "loss_curve.png",
        dpi=300
    )

    plt.close()

    # Accuracy curves
    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        train_accuracy,
        label="Training Accuracy"
    )

    plt.plot(
        epochs,
        val_accuracy,
        label="Validation Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        output_dir / "accuracy_curve.png",
        dpi=300
    )

    plt.close()

