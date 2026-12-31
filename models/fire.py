import torch
import torch.nn as nn


class Fire(nn.Module):

    def __init__(
        self,
        in_channels,
        squeeze_channels,
        expand1x1_channels,
        expand3x3_channels
    ):

        super().__init__()

        # Squeeze layer
        self.squeeze = nn.Conv2d(
            in_channels=in_channels,
            out_channels=squeeze_channels,
            kernel_size=1,
            stride=1,
            padding=0
        )

        # Expand 1x1 layer
        self.expand1x1 = nn.Conv2d(
            in_channels=squeeze_channels,
            out_channels=expand1x1_channels,
            kernel_size=1,
            stride=1,
            padding=0
        )

        # Expand 3x3 layer
        self.expand3x3 = nn.Conv2d(
            in_channels=squeeze_channels,
            out_channels=expand3x3_channels,
            kernel_size=3,
            stride=1,
            padding=1
        )

        # Activation function
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):

        # 1. Squeeze operation
        x = self.relu(self.squeeze(x))

        # 2. Parallel expand operations
        expand1 = self.relu(self.expand1x1(x))

        expand3 = self.relu(self.expand3x3(x))

        # 3. Concatenate along channel dimension
        output = torch.cat(
            [expand1, expand3],
            dim=1
        )

        return output

if __name__ == "__main__":

    # Create synthetic input
    x = torch.randn(2, 64, 56, 56)

    # Initialize Fire module
    model = Fire(
        in_channels=64,
        squeeze_channels=16,
        expand1x1_channels=64,
        expand3x3_channels=64
    )

    # Forward propagation
    output = model(x)

    # Count trainable parameters
    total_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Input shape:", x.shape)

    print("Output shape:", output.shape)

    print("Trainable parameters:", total_params)

