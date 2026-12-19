import pytest
import torch
from torch.utils.data import TensorDataset
from vision.data.datamodule import CIFAR10DataModule

def create_synthetic_dataset():
    samples =  torch.arange(100, dtype=torch.float32)
    samples = samples.view(100, 1, 1, 1).expand(100, 3, 32, 32)
    labels = torch.arange(100)
    return TensorDataset(samples, labels)



def test_creating_dataloader_before_setup():
    data_module = CIFAR10DataModule()

    with pytest.raises(RuntimeError):
        data_module.train_dataloader()


def test_setup_creates_correct_dataset_and_dataloaders(monkeypatch):
    dataset = create_synthetic_dataset()

    monkeypatch.setattr(
        "vision.data.datamodule.load_cifar10",
        lambda **kwargs: dataset
    )

    monkeypatch.setattr(
        "vision.data.datamodule.CIFAR10_TRAIN_SIZE",
        len(dataset)
    )

    data_module = CIFAR10DataModule(
        train_size=80,
        val_size=20,
        download=False
    )

    data_module.setup()

    assert len(data_module.train_dataset) == 80
    assert len(data_module.val_dataset) == 20
    assert len(data_module.test_dataset) == 100

    train_loader = data_module.train_dataloader()
    val_loader = data_module.val_dataloader()
    test_loader = data_module.test_dataloader()

    images_train, labels_train = next(iter(train_loader))
    images_val, labels_val = next(iter(val_loader))
    images_test, labels_test = next(iter(test_loader))

    assert images_train.shape == (64, 3, 32, 32)
    assert images_val.shape == (20, 3, 32, 32)
    assert images_test.shape == (64, 3, 32, 32)

    assert labels_train.shape == (64, )
    assert labels_val.shape == (20, )
    assert labels_test.shape == (64, )

    assert torch.equal(images_train[:, 0, 0, 0].long(), labels_train)
    assert torch.equal(images_val[:, 0, 0, 0].long(), labels_val)
    assert torch.equal(images_test[:, 0, 0, 0].long(), labels_test)

@pytest.mark.parametrize(
    "train_size, val_size",
    [
        (0, 50000),
        (45000, 0),
        (-10, 50010),
        (50010, -10),
        (45000, 4000),
    ]
)
def test_invalid_dataset_split_configuration(train_size, val_size):
    with pytest.raises(ValueError):
        CIFAR10DataModule(train_size=train_size, val_size=val_size)


def test_valid_dataset_split_configuration():
    data_module = CIFAR10DataModule(
        train_size=45000,
        val_size=5000,
    )

    assert data_module.train_size == 45000
    assert data_module.val_size == 5000
    assert data_module.train_size + data_module.val_size == 50000

@pytest.mark.parametrize(
    "batch_size, num_workers",
    [
        (-1, -1),
        (0, -1),
        (32, -1),
        (-1, 4),
        (0, 4),
    ]
)
def test_invalid_batch_size_num_workers(batch_size, num_workers):
    with pytest.raises(ValueError):
        CIFAR10DataModule(batch_size=batch_size, num_workers=num_workers)

def test_valid_batch_size_num_workers():
    data_module = CIFAR10DataModule(batch_size=32, num_workers=4)

    assert data_module.batch_size == 32
    assert data_module.num_workers == 4

def test_dataloaders_batch_size_and_num_workers(monkeypatch):
    dataset = create_synthetic_dataset()


    monkeypatch.setattr(
        "vision.data.datamodule.load_cifar10",
        lambda **kwargs: dataset
    )

    monkeypatch.setattr(
        "vision.data.datamodule.CIFAR10_TRAIN_SIZE",
        len(dataset)
    )

    data_module = CIFAR10DataModule(
        batch_size=16,
        num_workers=0,
        val_size=80,
        train_size=20,
    )

    data_module.setup()

    train_loader = data_module.train_dataloader()
    val_loader = data_module.val_dataloader()
    test_loader = data_module.test_dataloader()

    assert train_loader.batch_size == 16
    assert val_loader.batch_size == 16
    assert test_loader.batch_size == 16
    assert train_loader.num_workers == 0
    assert val_loader.num_workers == 0
    assert test_loader.num_workers == 0



