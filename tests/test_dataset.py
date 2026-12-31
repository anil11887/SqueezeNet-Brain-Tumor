from src.dataset import (
    CLASS_TO_IDX,
    class_distribution,
    create_split,
    find_duplicates,
    clean_training_data,
    inspect_dataset
)
import csv
import pytest
import torch

from PIL import Image

from src.dataset import (
    CLASS_TO_IDX,
    MRIDataset,
    get_transforms,
    create_dataloaders
)
from PIL import Image


def test_class_mapping():

    assert len(CLASS_TO_IDX) == 4

    assert CLASS_TO_IDX["glioma"] == 0
    assert CLASS_TO_IDX["meningioma"] == 1
    assert CLASS_TO_IDX["notumor"] == 2
    assert CLASS_TO_IDX["pituitary"] == 3

# create synthetic dataset

def create_dummy_records():

    records = []

    for class_name, label in CLASS_TO_IDX.items():

        for i in range(10):

            records.append({
                "path": f"{class_name}/{i}.jpg",
                "class_name": class_name,
                "label": label,
                "hash": f"{class_name}_{i}"
            })

    return records

# verify class distribution

def test_class_distribution():

    records = create_dummy_records()

    counts = class_distribution(records)

    assert counts["glioma"] == 10
    assert counts["meningioma"] == 10
    assert counts["notumor"] == 10
    assert counts["pituitary"] == 10

def test_dataset_split():

    records = create_dummy_records()

    train, val, train_idx, val_idx = create_split(
        records
    )

    assert len(train) == 32
    assert len(val) == 8

    assert len(set(train_idx) & set(val_idx)) == 0

    assert len(train) + len(val) == len(records)


def test_stratification():

    records = create_dummy_records()

    train, val, _, _ = create_split(records)

    train_counts = class_distribution(train)
    val_counts = class_distribution(val)

    for class_name in CLASS_TO_IDX:

        assert train_counts[class_name] == 8
        assert val_counts[class_name] == 2

def test_reproducibility():

    records = create_dummy_records()

    split1 = create_split(records, seed=42)
    split2 = create_split(records, seed=42)

    assert split1[2] == split2[2]
    assert split1[3] == split2[3]

def test_duplicate_detection():

    train = create_dummy_records()

    test = [train[0].copy()]

    test[0]["path"] = "Testing/duplicate.jpg"

    duplicates = find_duplicates(train, test)

    assert len(duplicates) == 1

    clean_train = clean_training_data(train, test)

    assert len(clean_train) == 39

    assert not find_duplicates(clean_train, test)

def test_corrupted_image(tmp_path):

    for class_name in CLASS_TO_IDX:
        (tmp_path / class_name).mkdir()

    # Create valid image
    image = Image.new("RGB", (32, 32))

    image.save(
        tmp_path / "glioma" / "valid.png"
    )

    # Create corrupted image
    corrupted_path = tmp_path / "glioma" / "bad.jpg"

    corrupted_path.write_text("Invalid image")

    records, corrupted = inspect_dataset(tmp_path)

    assert len(records) == 1
    assert len(corrupted) == 1


@pytest.fixture
def dummy_dataset(tmp_path):

    data_dir = tmp_path / "data"

    manifest_dir = tmp_path / "manifests"

    manifest_dir.mkdir()

    records = {
        "train": [],
        "val": [],
        "test": []
    }

    for class_name, label in CLASS_TO_IDX.items():

        for partition in ["Training", "Testing"]:

            class_dir = data_dir / partition / class_name

            class_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            count = 10 if partition == "Training" else 2

            for i in range(count):

                image_path = class_dir / f"image_{i}.png"

                # Create a synthetic grayscale MRI-like image
                color = label * 50 + i

                if partition == "Testing":
                    color += 20

                image = Image.new(
                    mode="L",
                    size=(128, 128),
                    color=color
                )

                image.save(image_path)

                record = {
                    "path": image_path.as_posix(),
                    "class_name": class_name,
                    "label": label
                }

                if partition == "Testing":

                    records["test"].append(record)

                elif i < 8:

                    records["train"].append(record)

                else:

                    records["val"].append(record)

    # Save CSV manifests
    for split_name, split_records in records.items():

        csv_path = manifest_dir / f"{split_name}.csv"

        with open(csv_path, "w", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "path",
                    "class_name",
                    "label"
                ]
            )

            writer.writeheader()
            writer.writerows(split_records)

    return data_dir, manifest_dir

@pytest.fixture
def loaders(dummy_dataset):

    data_dir, manifest_dir = dummy_dataset

    return create_dataloaders(
        data_dir=data_dir,
        batch_size=4,
        num_workers=0,
        seed=42,
        manifest_dir=manifest_dir
    )

def test_class_mapping():

    expected = {
        "glioma": 0,
        "meningioma": 1,
        "notumor": 2,
        "pituitary": 3
    }

    assert CLASS_TO_IDX == expected
    assert len(CLASS_TO_IDX) == 4

def test_image_shape(loaders):

    train_loader, _, _ = loaders

    image, label = train_loader.dataset[0]

    assert image.shape == (3, 224, 224)

def test_image_dtype(loaders):

    train_loader, _, _ = loaders

    image, label = train_loader.dataset[0]

    assert image.dtype == torch.float32

def test_label_range(loaders):

    for loader in loaders:

        for label in loader.dataset.targets:

            assert 0 <= label <= 3
def test_batch_shape(loaders):

    train_loader, _, _ = loaders

    images, labels = next(iter(train_loader))

    assert images.shape == (4, 3, 224, 224)

    assert labels.shape == (4,)

    assert labels.dtype == torch.int64

def test_split_disjoint(loaders):

    train_loader, val_loader, test_loader = loaders

    train_paths = {
        path for path, _
        in train_loader.dataset.samples
    }

    val_paths = {
        path for path, _
        in val_loader.dataset.samples
    }

    test_paths = {
        path for path, _
        in test_loader.dataset.samples
    }

    assert not train_paths.intersection(val_paths)

    assert not train_paths.intersection(test_paths)

    assert not val_paths.intersection(test_paths)

def test_deterministic_transforms(loaders):

    _, val_loader, test_loader = loaders

    for loader in [val_loader, test_loader]:

        image1, _ = loader.dataset[0]

        image2, _ = loader.dataset[0]

        assert torch.equal(image1, image2)

def test_dataset_sizes(loaders):

    train_loader, val_loader, test_loader = loaders

    assert len(train_loader.dataset) == 32

    assert len(val_loader.dataset) == 8

    assert len(test_loader.dataset) == 8


from torch.utils.data import RandomSampler
from torch.utils.data import SequentialSampler


def test_dataloader_shuffle(loaders):

    train_loader, val_loader, test_loader = loaders

    assert isinstance(
        train_loader.sampler,
        RandomSampler
    )

    assert isinstance(
        val_loader.sampler,
        SequentialSampler
    )

    assert isinstance(
        test_loader.sampler,
        SequentialSampler
    )

