import argparse
import json
import random
from src.utils import EarlyStopping
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from models.squeezenet import SqueezeNet

from src.dataset import (
    CLASS_TO_IDX,
    create_dataloaders
)

from src.engine import (
    train_one_epoch,
    validate_one_epoch
)

def parse_args():

    parser = argparse.ArgumentParser(
        description="Train SqueezeNet on Brain MRI dataset"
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
        "--epochs",
        type=int,
        default=10
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.001
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=0
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="checkpoints"
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )
    parser.add_argument(
    "--patience",
    type=int,
    default=10,
    help="Stop training after consecutive epochs without improvement"
    )
    args = parser.parse_args()
    if args.patience < 1:
        parser.error("--patience must be at least 1")

    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    if args.lr <= 0:
        parser.error("--lr must be positive")

    if args.num_workers < 0:
        parser.error("--num-workers cannot be negative")

    return args

# configure random seeds

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False

# configure CPU or GPU 

def get_device(device_name):

    if device_name == "auto":

        device_name = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    if device_name == "cuda":

        if not torch.cuda.is_available():

            raise RuntimeError(
                "CUDA requested but GPU is unavailable."
            )

    return torch.device(device_name)

# Smoke Test loaders

def create_smoke_dataloaders(
    batch_size=4,
    seed=42
):

    generator = torch.Generator()

    generator.manual_seed(seed)

    # Synthetic training images
    train_images = torch.randn(
        8, 3, 64, 64,
        generator=generator
    )

    train_labels = torch.tensor([
        0, 1, 2, 3,
        0, 1, 2, 3
    ])

    # Synthetic validation images
    val_images = torch.randn(
        4, 3, 64, 64,
        generator=generator
    )

    val_labels = torch.tensor([
        0, 1, 2, 3
    ])

    train_dataset = TensorDataset(
        train_images,
        train_labels
    )

    val_dataset = TensorDataset(
        val_images,
        val_labels
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader

# Implement check point saving

def save_checkpoint(
    model,
    optimizer,
    epoch,
    train_metrics,
    val_metrics,
    args,
    checkpoint_path
):

    checkpoint = {

        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "train_metrics": train_metrics,

        "val_metrics": val_metrics,

        "num_classes": len(CLASS_TO_IDX),

        "class_to_idx": CLASS_TO_IDX,

        "config": vars(args)
    }

    torch.save(
        checkpoint,
        checkpoint_path
    )

def main():

    # 1. Parse arguments
    args = parse_args()

    # 2. Configure reproducibility
    set_seed(args.seed)

    # 3. Configure device
    device = get_device(args.device)

    print("Using device:", device)

    # 4. Create DataLoaders
    if args.smoke_test:

        print("Running synthetic smoke test")

        args.epochs = 1

        args.batch_size = min(args.batch_size, 4)

        train_loader, val_loader = (
            create_smoke_dataloaders(
                batch_size=args.batch_size,
                seed=args.seed
            )
        )

        output_dir = Path(args.output_dir) / "smoke"

    else:

        train_loader, val_loader, _ = (
            create_dataloaders(
                data_dir=args.data_dir,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                seed=args.seed,
                manifest_dir=args.manifest_dir
            )
        )

        output_dir = Path(args.output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # 5. Initialize model
    model = SqueezeNet(
        num_classes=len(CLASS_TO_IDX)
    ).to(device)

    # 6. Configure loss
    criterion = nn.CrossEntropyLoss()

    # 7. Configure optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr
    )

    print("Training samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))

    # 8. Initialize training history
    history = []

    best_val_accuracy = -1.0
    early_stopping = EarlyStopping(
    patience=args.patience,
    min_delta=0.0
    )
    # 9. Training loop
    for epoch in range(1, args.epochs + 1):

        print(f"\nEpoch [{epoch}/{args.epochs}]")

        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device
        )

        val_metrics = validate_one_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device
        )

        # Display training metrics
        print(
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"Train Accuracy: {train_metrics['accuracy']:.2f}%"
        )

        print(
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Accuracy: {val_metrics['accuracy']:.2f}%"
        )

        # Store epoch metrics
        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"]
        })

        # Save latest checkpoint
        save_checkpoint(
            model,
            optimizer,
            epoch,
            train_metrics,
            val_metrics,
            args,
            output_dir / "last.pth"
        )

        # Save best checkpoint
        if val_metrics["accuracy"] > best_val_accuracy:

            best_val_accuracy = val_metrics["accuracy"]

            save_checkpoint(
                model,
                optimizer,
                epoch,
                train_metrics,
                val_metrics,
                args,
                output_dir / "best.pth"
            )

            print("Best checkpoint saved.")

        # Save training history
        with open(
            output_dir / "history.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                history,
                file,
                indent=4
            )
        # Check early stopping
        if early_stopping(val_metrics["accuracy"]):

            print(
                f"\nEarly stopping triggered at epoch {epoch}."
            )

            print(
                f"No validation accuracy improvement "
                f"for {args.patience} consecutive epochs."
            )

            break

    print("\nTraining completed.")

    print(
        f"Best validation accuracy: "
        f"{best_val_accuracy:.2f}%"
    )

    print("Results saved to:", output_dir)


if __name__ == "__main__":

    main()