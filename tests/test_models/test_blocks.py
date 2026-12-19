
import pytest
import torch

from vision.models.blocks import ConvBlock


@pytest.mark.parametrize(
    "batch_size, in_channels, out_channels, height, width, expected_shape",
    [
        (64, 3, 16, 32, 32, (64, 16, 16, 16)),
        (8, 16, 32, 24, 24, (8, 32, 12, 12)),
        (4, 3, 8, 64, 48, (4, 8, 32, 24)),
    ],
)
def test_conv_block_output_shape(
    batch_size,
    in_channels,
    out_channels,
    height,
    width,
    expected_shape,
):
    block = ConvBlock(
        in_channels=in_channels,
        out_channels=out_channels,
    )

    x = torch.randn(batch_size, in_channels, height, width)

    output = block(x)

    assert output.shape == expected_shape


def test_conv_block_output_type():
    block = ConvBlock(in_channels=3, out_channels=16)

    x = torch.randn(8, 3, 32, 32)

    output = block(x)

    assert isinstance(output, torch.Tensor)


def test_conv_block_parameter_count():
    block = ConvBlock(in_channels=3, out_channels=16)

    expected_parameters = (
        (16 * 3 * 3 * 3) + 16
        + (16 * 16 * 3 * 3) + 16
    )

    actual_parameters = sum(
        parameter.numel()
        for parameter in block.parameters()
        if parameter.requires_grad
    )

    assert actual_parameters == expected_parameters


@pytest.mark.parametrize(
    "in_channels, out_channels",
    [
        (0, 16),
        (-1, 16),
        (3, 0),
        (3, -1),
        (0, 0),
        (-1, -1),
    ],
)
def test_conv_block_rejects_invalid_channels(
    in_channels,
    out_channels,
):
    with pytest.raises(ValueError):
        ConvBlock(
            in_channels=in_channels,
            out_channels=out_channels,
        )
