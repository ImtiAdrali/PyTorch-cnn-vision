import pytest

from vision.models.cnn import CNNClassifier
import torch

def test_cnn_logits_output_shape_with_default_num_classes():
    cnn = CNNClassifier()
    image_tensor = torch.rand(8, 3, 32, 32)
    output = cnn(image_tensor)

    assert output.shape == (8, 10)

def test_cnn_logits_output_shape_with_custom_num_classes():
    cnn = CNNClassifier(5)
    image_tensor = torch.rand(8, 3, 32, 32)
    output = cnn(image_tensor)

    assert output.shape == (8, 5)

@pytest.mark.parametrize(
    "num_classes",
    [
        0,
        -1,
        -5
    ]
)
def test_cnn_invalid_num_classes(num_classes: int):
    with pytest.raises(ValueError):
        CNNClassifier(num_classes=0)


def test_cnn_gradients_propagation():
    cnn = CNNClassifier()
    image_tensor = torch.rand(8, 3, 32, 32)
    output = cnn(image_tensor)

    loss = output.sum()
    loss.backward()

    for param in cnn.parameters():
        assert param.grad is not None
        assert param.requires_grad
        assert torch.isfinite(param.grad).all()
