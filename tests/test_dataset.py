from src.dataset import (
    CLASS_TO_IDX,
    class_distribution,
    create_split,
    find_duplicates,
    clean_training_data,
    inspect_dataset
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


