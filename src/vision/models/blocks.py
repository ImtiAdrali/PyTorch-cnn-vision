
import torch
from torch import nn


class ConvBlock(nn.Module):
    """A reusable CNN block containing two convolutions, ReLU activations,
    and a max-pooling operation.

    Args:
        in_channels: Number of channels in the input tensor.
        out_channels: Number of feature maps produced by each convolution.

    Input shape:
        (N, in_channels, H, W)

    Output shape:
        (N, out_channels, H // 2, W // 2)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()

        if in_channels <= 0:
            raise ValueError("in_channels must be positive.")

        if out_channels <= 0:
            raise ValueError("out_channels must be positive.")

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )




    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply convolutions, activations, and max pooling."""
        return self.block(x)
