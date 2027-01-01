import argparse
import csv
import json
import shutil
import time
import statistics
import platform

from pathlib import Path

import torch

from models.squeezenet import SqueezeNet

from src.utils import load_checkpoint

from src.metrics import plot_training_curves

# calculate model parameters and size

def calculate_model_complexity(
    model,
    checkpoint_path
):

    trainable_params = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    total_params = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    parameter_size_bytes = sum(

        parameter.numel()
        * parameter.element_size()

        for parameter in model.parameters()
    )

    model_size_mb = (
        parameter_size_bytes / 1_000_000
    )

    checkpoint_size_mb = (
        Path(checkpoint_path).stat().st_size
        / 1_000_000
    )

    return {

        "trainable_parameters": trainable_params,

        "total_parameters": total_params,

        "parameter_size_mb": model_size_mb,

        "checkpoint_size_mb": checkpoint_size_mb
    }

# calculate inference Latency

@torch.inference_mode()
def measure_inference_latency(
    model,
    device,
    warmup_iterations=20,
    iterations=100
):

    model.eval()

    # Batch size = 1
    dummy_input = torch.randn(
        1, 3, 224, 224,
        device=device
    )

    timings = []

    # Warmup
    for _ in range(warmup_iterations):

        model(dummy_input)

    if device.type == "cuda":

        torch.cuda.synchronize(device)

    # Benchmark inference
    for _ in range(iterations):

        if device.type == "cuda":

            torch.cuda.synchronize(device)

        start_time = time.perf_counter()

        model(dummy_input)

        if device.type == "cuda":

            torch.cuda.synchronize(device)

        end_time = time.perf_counter()

        latency_ms = (
            end_time - start_time
        ) * 1000

        timings.append(latency_ms)

    mean_latency = statistics.mean(timings)

    median_latency = statistics.median(timings)

    return {

        "mean_latency_ms": mean_latency,

        "median_latency_ms": median_latency,

        "std_latency_ms": statistics.pstdev(timings),

        "throughput_images_per_second": (
            1000 / mean_latency
        ),

        "batch_size": 1,

        "input_size": [3, 224, 224],

        "warmup_iterations": warmup_iterations,

        "benchmark_iterations": iterations,

        "device": str(device),

        "hardware": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else platform.processor() or platform.machine()
        ),

        "cpu_threads": torch.get_num_threads(),

        "pytorch_version": str(torch.__version__)
    }

# Training history to csv

def save_training_history_csv(
    history_path,
    output_path
):

    with open(
        history_path,
        "r",
        encoding="utf-8"
    ) as file:

        history = json.load(file)

    if not history:

        raise ValueError(
            "Training history is empty."
        )

    fieldnames = list(history[0].keys())

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(history)

    return history

# Organize evaluation files

def organize_evaluation_results(
    evaluation_dir,
    output_dir
):

    evaluation_dir = Path(evaluation_dir)

    output_dir = Path(output_dir)

    files = [

        "confusion_matrix.png",

        "classification_report.txt",

        "metrics.json"
    ]

    for filename in files:

        source = evaluation_dir / filename

        destination = output_dir / filename

        if not source.exists():

            raise FileNotFoundError(
                f"Evaluation file missing: {source}"
            )

        if source.resolve() != destination.resolve():

            shutil.copy2(
                source,
                destination
            )

# Implement command line arguments

def parse_args():

    parser = argparse.ArgumentParser(
        description="Finalize SqueezeNet research results"
    )

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/best.pth"
    )

    parser.add_argument(
        "--evaluation-dir",
        default="results/evaluation"
    )

    parser.add_argument(
        "--output-dir",
        default="results"
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu"
    )

    return parser.parse_args()

def main():

    args = parse_args()

    # Configure device
    if (
        args.device == "cuda"
        and not torch.cuda.is_available()
    ):

        raise RuntimeError(
            "CUDA GPU is unavailable."
        )

    device = torch.device(args.device)

    output_dir = Path(args.output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load best checkpoint
    checkpoint = load_checkpoint(
        args.checkpoint,
        device="cpu"
    )

    if checkpoint.get("config", {}).get(
        "smoke_test", False
    ):

        raise ValueError(
            "Use a real training checkpoint."
        )

    # Initialize SqueezeNet
    model = SqueezeNet(
        num_classes=checkpoint.get("num_classes", 4)
    )

    # Restore trained weights
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)

    model.eval()

    # Calculate model complexity
    complexity = calculate_model_complexity(
        model,
        args.checkpoint
    )

    # Measure inference latency
    benchmark = measure_inference_latency(
        model,
        device
    )

    # Read training history
    history_path = (
        Path(args.checkpoint).parent
        / "history.json"
    )

    history = save_training_history_csv(
        history_path,
        output_dir / "training_history.csv"
    )

    # Extract metrics from the best checkpoint epoch
    best_epoch = checkpoint["epoch"]

    best_epoch_record = next(
        (
            row for row in history
            if row["epoch"] == best_epoch
        ),
        None
    )

    if best_epoch_record is None:

        raise ValueError(
            "Best checkpoint epoch not found in history."
        )

    # Generate loss and accuracy curves
    plot_training_curves(
        history_path,
        output_dir
    )

    # Organize evaluation files
    organize_evaluation_results(
        args.evaluation_dir,
        output_dir
    )

    # Load test metrics
    with open(
        output_dir / "metrics.json",
        "r",
        encoding="utf-8"
    ) as file:

        metrics = json.load(file)

    # Final experimental results
    results = {

        "model": "SqueezeNet 1.1",

        "best_epoch": best_epoch,

        "training_accuracy_percent":
            best_epoch_record["train_accuracy"],

        "validation_accuracy_percent":
            best_epoch_record["val_accuracy"],

        "test_accuracy_percent":
            metrics["accuracy"] * 100,

        "macro_precision_percent":
            metrics["macro_precision"] * 100,

        "macro_recall_percent":
            metrics["macro_recall"] * 100,

        "macro_f1_percent":
            metrics["macro_f1"] * 100,

        **complexity,

        **benchmark
    }

    # Save experiment summary
    with open(
        output_dir / "experiment_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    # Save comparison table
    with open(
        output_dir / "experimental_results.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Metric",
            "SqueezeNet 1.1"
        ])

        for key, value in results.items():

            writer.writerow([
                key,
                value
            ])

    # Display final results
    print("\nFINAL EXPERIMENTAL RESULTS")

    print("=" * 55)

    for key, value in results.items():

        if isinstance(value, float):

            print(f"{key:35s}: {value:.4f}")

        else:

            print(f"{key:35s}: {value}")

    print("\nResults saved to:", output_dir)


if __name__ == "__main__":

    main()

    