import math

import pytest
import torch
import torch.nn as nn

from torch.utils.data import (
    DataLoader,
    TensorDataset
)

from src.engine import (
    train_one_epoch,
    validate_one_epoch
)

@pytest.fixture
def model():

    torch.manual_seed(42)

    return nn.Sequential(

        nn.Flatten(),

        nn.Linear(3 * 8 * 8, 4)
    )


@pytest.fixture
def dataloader():

    generator = torch.Generator()

    generator.manual_seed(42)

    images = torch.randn(
        8, 3, 8, 8,
        generator=generator
    )

    labels = torch.tensor([
        0, 1, 2, 3,
        0, 1, 2, 3
    ])

    dataset = TensorDataset(
        images,
        labels
    )

    return DataLoader(
        dataset,
        batch_size=4,
        shuffle=False
    )


@pytest.fixture
def criterion():

    return nn.CrossEntropyLoss()


@pytest.fixture
def optimizer(model):

    return torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )


@pytest.fixture
def device():

    return torch.device("cpu")

def test_training_loss_is_finite(
    model,
    dataloader,
    criterion,
    optimizer,
    device
):

    metrics = train_one_epoch(
        model,
        dataloader,
        criterion,
        optimizer,
        device
    )

    assert math.isfinite(metrics["loss"])

    assert metrics["loss"] >= 0

    assert 0 <= metrics["accuracy"] <= 100

def test_optimizer_updates_parameters(
    model,
    dataloader,
    criterion,
    optimizer,
    device
):

    # Save original parameters
    before = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    # Execute training
    train_one_epoch(
        model,
        dataloader,
        criterion,
        optimizer,
        device
    )

    # Compare updated parameters
    parameters_changed = any(

        not torch.equal(old, new.detach())

        for old, new in zip(
            before,
            model.parameters()
        )
    )

    assert parameters_changed

def test_validation_returns_metrics(
    model,
    dataloader,
    criterion,
    device
):

    metrics = validate_one_epoch(
        model,
        dataloader,
        criterion,
        device
    )

    assert "loss" in metrics

    assert "accuracy" in metrics

    assert math.isfinite(metrics["loss"])

    assert metrics["loss"] >= 0

    assert 0 <= metrics["accuracy"] <= 100

    assert model.training is False

def test_validation_does_not_update_weights(
    model,
    dataloader,
    criterion,
    device
):

    # Save original parameters
    before = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    # Validation
    validate_one_epoch(
        model,
        dataloader,
        criterion,
        device
    )

    # Verify model parameters are unchanged
    for old, new in zip(
        before,
        model.parameters()
    ):

        assert torch.equal(
            old,
            new.detach()
        )

        assert new.grad is None


