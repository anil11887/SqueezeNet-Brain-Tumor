import pytest

from src.metrics import (
    compute_metrics,
    plot_confusion_matrix
)


def test_accuracy():

    y_true = [0, 1, 2, 3]

    y_pred = [0, 1, 2, 2]

    metrics = compute_metrics(
        y_true,
        y_pred
    )

    assert metrics["accuracy"] == pytest.approx(0.75)


def test_macro_f1():

    y_true = [0, 1, 2, 3]

    y_pred = [0, 1, 2, 2]

    metrics = compute_metrics(
        y_true,
        y_pred
    )

    assert metrics["macro_f1"] == pytest.approx(
        2 / 3
    )


def test_perfect_predictions():

    y_true = [0, 1, 2, 3]

    y_pred = [0, 1, 2, 3]

    metrics = compute_metrics(
        y_true,
        y_pred
    )

    assert metrics["accuracy"] == 1.0

    assert metrics["macro_f1"] == 1.0

    assert metrics["macro_precision"] == 1.0

    assert metrics["macro_recall"] == 1.0


def test_confusion_matrix_shape():

    y_true = [0, 1, 2, 3]

    y_pred = [0, 1, 2, 2]

    metrics = compute_metrics(
        y_true,
        y_pred
    )

    cm = metrics["confusion_matrix"]

    assert len(cm) == 4

    assert all(
        len(row) == 4
        for row in cm
    )


def test_confusion_matrix_saved(tmp_path):

    output_path = (
        tmp_path / "confusion_matrix.png"
    )

    plot_confusion_matrix(
        [0, 1, 2, 3],
        [0, 1, 2, 2],
        output_path
    )

    assert output_path.exists()

    assert output_path.stat().st_size > 0