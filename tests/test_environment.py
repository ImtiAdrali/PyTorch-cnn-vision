import torch
import torchvision
import numpy

def test_pytorch_import():
    assert hasattr(torch, "__version__")

def test_torchvision_import():
    assert hasattr(torchvision, "__version__")

def test_numpy_import():
    assert hasattr(numpy, "__version__")

def test_pytorch_creates_tensor_with_expected_values():
    expected = [1.0, 2.0, 3.0]
    tensor = torch.tensor(expected, dtype=torch.float)

    assert isinstance(tensor, torch.Tensor)
    assert tensor.tolist() == expected