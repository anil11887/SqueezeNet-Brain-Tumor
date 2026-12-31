from pathlib import Path
from collections import Counter
import hashlib
import json
import csv
import torch

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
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

# Transform data

def get_transforms():

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),

        transforms.RandomRotation(degrees=10),

        transforms.ColorJitter(
            brightness=0.1,
            contrast=0.1
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=mean,
            std=std
        )
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=mean,
            std=std
        )
    ])

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=mean,
            std=std
        )
    ])

    return {
        "train": train_transform,
        "val": val_transform,
        "test": test_transform
    }

# Read csv Manifest

def load_manifest(csv_path):

    csv_path = Path(csv_path)

    if not csv_path.exists():

        raise FileNotFoundError(
            f"Manifest not found: {csv_path}"
        )

    with open(
        csv_path,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        records = list(csv.DictReader(file))

    if not records:
        raise ValueError(f"Empty manifest: {csv_path}")

    return records

# Implement MRI dataset

class MRIDataset(Dataset):

    def __init__(
        self,
        records,
        data_dir,
        transform=None
    ):

        self.records = records
        self.data_dir = Path(data_dir)
        self.transform = transform

        self.class_to_idx = CLASS_TO_IDX.copy()

        self.classes = list(CLASS_TO_IDX.keys())

        self.samples = []

        for record in records:

            path = Path(record["path"])

            # Supports paths such as:
            # data/Training/glioma/image.jpg
            # Training/glioma/image.jpg

            parts = path.parts

            partition = next(
                (
                    part for part in parts
                    if part in ("Training", "Testing")
                ),
                None
            )

            if partition is None:
                raise ValueError(
                    f"Invalid image path: {path}"
                )

            start = parts.index(partition)

            relative_path = Path(*parts[start:])

            image_path = self.data_dir / relative_path

            label = int(record["label"])

            if label not in CLASS_TO_IDX.values():
                raise ValueError(f"Invalid label: {label}")

            class_name = parts[start + 1]

            if CLASS_TO_IDX.get(class_name) != label:
                raise ValueError(
                    f"Inconsistent label for {image_path}"
                )

            self.samples.append(
                (image_path, label)
            )

        self.targets = [
            label for _, label in self.samples
        ]

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        with Image.open(image_path) as image:

            image = image.convert("RGB")

        if self.transform is not None:

            image = self.transform(image)

        return image, label

# Create dataloaders

def create_dataloaders(
    data_dir,
    batch_size=32,
    num_workers=0,
    seed=42,
    manifest_dir="results/task2"
):

    manifest_dir = Path(manifest_dir)

    # 1. Load manifests
    train_records = load_manifest(
        manifest_dir / "train.csv"
    )

    val_records = load_manifest(
        manifest_dir / "val.csv"
    )

    test_records = load_manifest(
        manifest_dir / "test.csv"
    )

    # 2. Get transformations
    data_transforms = get_transforms()

    # 3. Create Dataset objects
    train_dataset = MRIDataset(
        records=train_records,
        data_dir=data_dir,
        transform=data_transforms["train"]
    )

    val_dataset = MRIDataset(
        records=val_records,
        data_dir=data_dir,
        transform=data_transforms["val"]
    )

    test_dataset = MRIDataset(
        records=test_records,
        data_dir=data_dir,
        transform=data_transforms["test"]
    )

    # 4. Verify partition separation
    train_paths = {
        path.resolve()
        for path, _ in train_dataset.samples
    }

    val_paths = {
        path.resolve()
        for path, _ in val_dataset.samples
    }

    test_paths = {
        path.resolve()
        for path, _ in test_dataset.samples
    }

    if train_paths & val_paths:
        raise ValueError("Training-validation overlap")

    if train_paths & test_paths:
        raise ValueError("Training-testing overlap")

    if val_paths & test_paths:
        raise ValueError("Validation-testing overlap")

    # 5. Set random generator
    generator = torch.Generator()
    generator.manual_seed(seed)

    # 6. Training DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator
    )

    # 7. Validation DataLoader
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    # 8. Testing DataLoader
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, val_loader, test_loader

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