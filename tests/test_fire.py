import pytest
import torch

from models.fire import Fire

@pytest.fixture
def fire_model():

    return Fire(
        in_channels=64,
        squeeze_channels=16,
        expand1x1_channels=64,
        expand3x3_channels=64
    )

def test_fire_output_shape(fire_model):

    x = torch.randn(2, 64, 56, 56)

    output = fire_model(x)

    assert output.shape == (2, 128, 56, 56)

def test_fire_spatial_dimensions(fire_model):

    x = torch.randn(1, 64, 32, 48)

    output = fire_model(x)

    assert output.shape[2] == x.shape[2]

    assert output.shape[3] == x.shape[3]

def test_fire_parameter_count(fire_model):

    total_params = sum(
        p.numel()
        for p in fire_model.parameters()
        if p.requires_grad
    )

    assert total_params == 11408

def test_fire_backward(fire_model):

    x = torch.randn(
        2, 64, 16, 16,
        requires_grad=True
    )

    # Forward pass
    output = fire_model(x)

    # Scalar dummy loss
    loss = output.mean()

    # Backward pass
    loss.backward()

    # Verify input gradients
    assert x.grad is not None

    assert torch.isfinite(x.grad).all()

    # Verify parameter gradients
    for parameter in fire_model.parameters():

        assert parameter.grad is not None

        assert torch.isfinite(parameter.grad).all()

def test_fire_non_negative_output(fire_model):

    x = torch.randn(2, 64, 16, 16)

    output = fire_model(x)

    assert torch.all(output >= 0)


