from pathlib import Path
from collections import Counter
import hashlib
import json
import csv

from PIL import Image
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split


CLASS_TO_IDX = {
    "glioma": 0,
    "meningioma": 1,
    "notumor": 2,
    "pituitary": 3
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# Inspect the dataset

def inspect_dataset(directory):
    directory = Path(directory)

    records = []
    corrupted = []

    for class_name, label in CLASS_TO_IDX.items():

        class_dir = directory / class_name

        if not class_dir.is_dir():
            raise FileNotFoundError(
                f"Missing directory: {class_dir}"
            )

        for image_path in sorted(class_dir.iterdir()):

            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            try:
                with Image.open(image_path) as image:
                    image.verify()

                with Image.open(image_path) as image:
                    image.load()

                    width, height = image.size
                    channels = len(image.getbands())
                    mode = image.mode

                    rgb = image.convert("RGB")

                    hasher = hashlib.sha256()
                    hasher.update(f"{width}x{height}".encode())
                    hasher.update(rgb.tobytes())

                    image_hash = hasher.hexdigest()

                records.append({
                    "path": image_path.as_posix(),
                    "class_name": class_name,
                    "label": label,
                    "width": width,
                    "height": height,
                    "channels": channels,
                    "mode": mode,
                    "hash": image_hash
                })

            except (OSError, ValueError) as error:

                corrupted.append({
                    "path": image_path.as_posix(),
                    "error": str(error)
                })

    return records, corrupted

# calculate class distribution

def class_distribution(records):

    counts = Counter(
        record["class_name"]
        for record in records
    )

    return {
        class_name: counts[class_name]
        for class_name in CLASS_TO_IDX
    }
# print the distribution

def print_distribution(records, name):

    print(f"\n{name} distribution")

    counts = class_distribution(records)

    for class_name, count in counts.items():
        print(f"{class_name:15s}: {count}")

    print(f"Total images: {len(records)}")

# visualize the four sample images

def display_samples(records, output_path=None):

    fig, axes = plt.subplots(1, 4, figsize=(12, 4))

    for ax, class_name in zip(axes, CLASS_TO_IDX):

        sample = next(
            (
                record for record in records
                if record["class_name"] == class_name
            ),
            None
        )

        if sample is not None:

            with Image.open(sample["path"]) as image:
                ax.imshow(image.convert("RGB"))

            ax.set_title(class_name)

        ax.axis("off")

    plt.tight_layout()

    if output_path is not None:
        fig.savefig(output_path, dpi=150)

    plt.show()
    plt.close(fig)

# check for duplicate images

def find_duplicates(first_records, second_records):

    second_hashes = {}

    for record in second_records:

        second_hashes.setdefault(
            record["hash"], []
        ).append(record["path"])

    duplicates = []

    for record in first_records:

        for matching_path in second_hashes.get(
            record["hash"], []
        ):

            duplicates.append({
                "first_image": record["path"],
                "second_image": matching_path
            })

    return duplicates

# remove the training duplicates

def clean_training_data(train_records, test_records):

    test_hashes = {
        record["hash"]
        for record in test_records
    }

    groups = {}

    for record in train_records:
        groups.setdefault(record["hash"], []).append(record)

    clean_records = []

    for image_hash, records in groups.items():

        # Prevent training-testing leakage
        if image_hash in test_hashes:
            continue

        # Exclude contradictory class annotations
        labels = {record["label"] for record in records}

        if len(labels) > 1:
            continue

        # Keep one copy of each unique image
        clean_records.append(records[0])

    return clean_records

# create a validation split

def create_split(records, val_size=0.2, seed=42):

    indices = list(range(len(records)))

    labels = [
        record["label"]
        for record in records
    ]

    train_indices, val_indices = train_test_split(
        indices,
        test_size=val_size,
        random_state=seed,
        stratify=labels
    )

    train_records = [
        records[i] for i in train_indices
    ]

    val_records = [
        records[i] for i in val_indices
    ]

    return (
        train_records,
        val_records,
        train_indices,
        val_indices
    )

# save records into csv file

def save_csv(records, output_path):

    fields = [
        "path",
        "class_name",
        "label",
        "width",
        "height",
        "channels",
        "mode",
        "hash"
    ]

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(records)

def main():

    data_dir = Path("data")
    output_dir = Path("results/task2")

    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Inspect original partitions
    training, train_corrupted = inspect_dataset(
        data_dir / "Training"
    )

    testing, test_corrupted = inspect_dataset(
        data_dir / "Testing"
    )

    # 2. Original class distribution
    print_distribution(training, "Original Training")
    print_distribution(testing, "Official Testing")

    # 3. Report corrupted images
    print("\nCorrupted training images:", len(train_corrupted))
    print("Corrupted testing images:", len(test_corrupted))

    # 4. Check training-testing duplicates
    duplicates = find_duplicates(training, testing)

    print("\nDuplicate image pairs:", len(duplicates))

    # Save inspection reports before splitting
    with open(output_dir / "inspection.json", "w") as file:

        json.dump({
            "training_distribution": class_distribution(training),
            "testing_distribution": class_distribution(testing),
            "corrupted_training": train_corrupted,
            "corrupted_testing": test_corrupted,
            "duplicates": duplicates
        }, file, indent=4)

    if test_corrupted:
        raise ValueError(
            "Replace corrupted testing images before evaluation."
        )

    # 5. Remove duplicate training images
    clean_training = clean_training_data(
        training,
        testing
    )

    print(
        "Excluded training images:",
        len(training) - len(clean_training)
    )

    # 6. Display sample images
    display_samples(
        clean_training,
        output_dir / "samples.png"
    )

    # 7. Create stratified split
    train, val, train_indices, val_indices = create_split(
        clean_training,
        val_size=0.2,
        seed=42
    )

    # 8. Print final distributions
    print_distribution(train, "Final Training")
    print_distribution(val, "Validation")
    print_distribution(testing, "Testing")

    # 9. Verify no exact duplicate leakage
    assert not find_duplicates(train, val)
    assert not find_duplicates(train, testing)
    assert not find_duplicates(val, testing)

    # 10. Save dataset manifests
    save_csv(clean_training, output_dir / "clean_training.csv")
    save_csv(train, output_dir / "train.csv")
    save_csv(val, output_dir / "val.csv")
    save_csv(testing, output_dir / "test.csv")

    # 11. Save indices and class mapping
    with open(output_dir / "split_indices.json", "w") as file:

        json.dump({
            "index_reference": "clean_training.csv",
            "train_indices": train_indices,
            "val_indices": val_indices,
            "class_to_idx": CLASS_TO_IDX,
            "random_state": 42,
            "split_method": "image-level stratified"
        }, file, indent=4)

    print("\nDataset exploration completed successfully.")


if __name__ == "__main__":
    main()