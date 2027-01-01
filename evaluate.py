import argparse
import json

from pathlib import Path

import torch

from torch.utils.data import DataLoader

from sklearn.metrics import classification_report

from models.squeezenet import SqueezeNet

from src.dataset import (
    CLASS_TO_IDX,
    MRIDataset,
    load_manifest,
    get_transforms
)

from src.metrics import (
    compute_metrics,
    plot_confusion_matrix,
    plot_training_curves
)

from src.utils import load_checkpoint

# command line arguments

def parse_args():

    parser = argparse.ArgumentParser(
        description="Evaluate trained SqueezeNet model"
    )

    parser.add_argument(
        "--data-dir",
        type=str,
        default="data"
    )

    parser.add_argument(
        "--manifest-dir",
        type=str,
        default="results/task2"
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/best.pth"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto"
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=0
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/evaluation"
    )

    return parser.parse_args()
# configure device

def get_device(device_name):

    if device_name == "auto":

        device_name = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    if (
        device_name == "cuda"
        and not torch.cuda.is_available()
    ):

        raise RuntimeError(
            "CUDA is not available."
        )

    return torch.device(device_name)

# create offical test loader

def create_test_dataloader(
    data_dir,
    manifest_dir,
    batch_size,
    num_workers
):

    test_records = load_manifest(
        Path(manifest_dir) / "test.csv"
    )

    data_transforms = get_transforms()

    test_dataset = MRIDataset(
        records=test_records,
        data_dir=data_dir,
        transform=data_transforms["test"]
    )

    # Ensure all test images belong to official Testing
    testing_root = (
        Path(data_dir) / "Testing"
    ).resolve()

    for path, _ in test_dataset.samples:

        if not path.resolve().is_relative_to(testing_root):

            raise ValueError(
                f"Non-testing image detected: {path}"
            )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return test_loader

# generate predictions

@torch.inference_mode()
def evaluate_model(
    model,
    dataloader,
    device
):

    model.eval()

    y_true = []

    y_pred = []

    for images, labels in dataloader:

        images = images.to(device)

        outputs = model(images)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        y_true.extend(
            labels.cpu().tolist()
        )

        y_pred.extend(
            predictions.cpu().tolist()
        )

    if not y_true:

        raise ValueError(
            "Testing DataLoader is empty."
        )

    return y_true, y_pred

def main():

    # 1. Parse arguments
    args = parse_args()

    # 2. Configure device
    device = get_device(args.device)

    # 3. Create output directory
    output_dir = Path(args.output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Using device:", device)

    # 4. Load checkpoint
    checkpoint = load_checkpoint(
        args.checkpoint,
        device=device
    )

    # Do not evaluate synthetic smoke-test weights
    if checkpoint.get("config", {}).get("smoke_test", False):

        raise ValueError(
            "Cannot use smoke-test checkpoint "
            "for MRI evaluation."
        )

    # 5. Verify class mapping
    if checkpoint["class_to_idx"] != CLASS_TO_IDX:

        raise ValueError(
            "Checkpoint class mapping does not match dataset."
        )

    # 6. Initialize model
    model = SqueezeNet(
        num_classes=len(CLASS_TO_IDX)
    ).to(device)

    # 7. Load trained weights
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print(
        "Loaded checkpoint:",
        args.checkpoint
    )

    print(
        "Checkpoint epoch:",
        checkpoint["epoch"]
    )

    # 8. Create test DataLoader
    test_loader = create_test_dataloader(
        data_dir=args.data_dir,
        manifest_dir=args.manifest_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )

    print(
        "Testing images:",
        len(test_loader.dataset)
    )

    # 9. Generate predictions
    y_true, y_pred = evaluate_model(
        model,
        test_loader,
        device
    )

    # 10. Calculate metrics
    metrics = compute_metrics(
        y_true,
        y_pred
    )

    # 11. Display results
    print("\nEvaluation Results")

    print("-" * 40)

    print(
        f"Accuracy: "
        f"{metrics['accuracy'] * 100:.2f}%"
    )

    print(
        f"Macro Precision: "
        f"{metrics['macro_precision'] * 100:.2f}%"
    )

    print(
        f"Macro Recall: "
        f"{metrics['macro_recall'] * 100:.2f}%"
    )

    print(
        f"Macro F1-score: "
        f"{metrics['macro_f1'] * 100:.2f}%"
    )

    print(
        f"Weighted F1-score: "
        f"{metrics['weighted_f1'] * 100:.2f}%"
    )

    # 12. Generate classification report
    report = classification_report(
        y_true,
        y_pred,
        labels=list(CLASS_TO_IDX.values()),
        target_names=list(CLASS_TO_IDX.keys()),
        digits=4,
        zero_division=0
    )

    print("\nClassification Report")

    print(report)

    # 13. Save classification report
    with open(
        output_dir / "classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    # 14. Save evaluation metrics
    with open(
        output_dir / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    # 15. Save confusion matrix
    plot_confusion_matrix(
        y_true,
        y_pred,
        output_dir / "confusion_matrix.png"
    )

    # 16. Save training and validation curves
    history_path = (
        Path(args.checkpoint).parent
        / "history.json"
    )

    if history_path.exists():

        plot_training_curves(
            history_path,
            output_dir
        )

    else:

        print("Training history not found. Skipping curves.")

    print("\nEvaluation completed successfully.")

    print("Results saved to:", output_dir)


if __name__ == "__main__":

    main()