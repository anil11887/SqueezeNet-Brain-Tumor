import torch
import torch.nn as nn

from .fire import Fire


class SqueezeNet(nn.Module):

    def __init__(self, num_classes=4):

        super().__init__()

        self.num_classes = num_classes

        # Feature extraction network
        self.features = nn.Sequential(

            # Initial convolution
            nn.Conv2d(
                in_channels=3,
                out_channels=64,
                kernel_size=3,
                stride=2,
                padding=0
            ),

            nn.ReLU(inplace=True),

            nn.MaxPool2d(
                kernel_size=3,
                stride=2,
                ceil_mode=True
            ),

            # Fire 2
            Fire(64, 16, 64, 64),

            # Fire 3
            Fire(128, 16, 64, 64),

            nn.MaxPool2d(
                kernel_size=3,
                stride=2,
                ceil_mode=True
            ),

            # Fire 4
            Fire(128, 32, 128, 128),

            # Fire 5
            Fire(256, 32, 128, 128),

            nn.MaxPool2d(
                kernel_size=3,
                stride=2,
                ceil_mode=True
            ),

            # Fire 6
            Fire(256, 48, 192, 192),

            # Fire 7
            Fire(384, 48, 192, 192),

            # Fire 8
            Fire(384, 64, 256, 256),

            # Fire 9
            Fire(512, 64, 256, 256)
        )

        # Classification head
        self.classifier = nn.Sequential(

            nn.Dropout(p=0.5),

            nn.Conv2d(
                in_channels=512,
                out_channels=num_classes,
                kernel_size=1
            ),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        # Initialize model weights
        self._initialize_weights()

    def _initialize_weights(self):

        final_conv = self.classifier[1]

        for module in self.modules():

            if isinstance(module, nn.Conv2d):

                if module is final_conv:

                    nn.init.normal_(
                        module.weight,
                        mean=0.0,
                        std=0.01
                    )

                else:

                    nn.init.kaiming_uniform_(
                        module.weight,
                        nonlinearity="relu"
                    )

                if module.bias is not None:

                    nn.init.zeros_(module.bias)

    def forward(self, x):

        # Extract features
        x = self.features(x)

        # Classification
        x = self.classifier(x)

        # Flatten (B, C, 1, 1) to (B, C)
        x = torch.flatten(x, start_dim=1)

        return x


if __name__ == "__main__":

    # Initialize model
    model = SqueezeNet(num_classes=4)

    # Create dummy input
    x = torch.randn(2, 3, 224, 224)

    # Evaluation mode
    model.eval()

    # Forward propagation
    with torch.no_grad():

        features = model.features(x)

        output = model(x)

    # Count trainable parameters
    total_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Input shape:", x.shape)

    print("Feature shape:", features.shape)

    print("Output shape:", output.shape)

    print("Trainable parameters:", total_params)

    print("Output logits:\n", output)

    assert output.shape == (2, 4)