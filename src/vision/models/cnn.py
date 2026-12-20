import torch
import torch.nn as nn
from vision.models.blocks import ConvBlock

class CNNClassifier(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()

        if num_classes <= 0:
            raise ValueError("Number of classes must be positive.")

        self.cnn = nn.Sequential(
            ConvBlock(in_channels=3, out_channels=16),
            ConvBlock(in_channels=16, out_channels=32),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(in_features=32, out_features=num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the CNN classifier."""
        return self.cnn(x)