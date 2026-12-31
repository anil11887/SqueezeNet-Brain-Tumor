import pytest
import torch
import torch.nn as nn

from models.squeezenet import SqueezeNet

@pytest.fixture
def model():

    return SqueezeNet(num_classes=4)

def test_model_output_shape(model):

    x = torch.randn(2, 3, 224, 224)

    model.eval()

    with torch.no_grad():

        output = model(x)

    assert output.shape == (2, 4)

@pytest.mark.parametrize(
    "num_classes",
    [2, 4, 10]
)
def test_model_custom_num_classes(num_classes):

    model = SqueezeNet(
        num_classes=num_classes
    )

    model.eval()

    x = torch.randn(1, 3, 64, 64)

    with torch.no_grad():

        output = model(x)

    assert output.shape == (1, num_classes)

def test_model_forward_pass(model):

    model.eval()

    x = torch.randn(2, 3, 64, 64)

    with torch.no_grad():

        output = model(x)

    assert output is not None

    assert output.dtype == torch.float32

    assert torch.isfinite(output).all()

    assert output.shape == (2, 4)

def test_model_backward_pass(model):

    model.train()

    # Synthetic input
    x = torch.randn(2, 3, 64, 64)

    # Synthetic class labels
    labels = torch.tensor(
        [0, 1],
        dtype=torch.long
    )

    # Loss function
    criterion = nn.CrossEntropyLoss()

    # Clear existing gradients
    model.zero_grad()

    # Forward propagation
    outputs = model(x)

    # Calculate loss
    loss = criterion(outputs, labels)

    # Backward propagation
    loss.backward()

    assert torch.isfinite(loss)

    # Verify parameter gradients
    for parameter in model.parameters():

        assert parameter.grad is not None

        assert torch.isfinite(
            parameter.grad
        ).all()
def test_model_parameter_count(model):

    total_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert total_params == 724548

def test_model_feature_shape(model):

    model.eval()

    x = torch.randn(1, 3, 224, 224)

    with torch.no_grad():

        features = model.features(x)

    assert features.shape == (
        1, 512, 13, 13
    )
