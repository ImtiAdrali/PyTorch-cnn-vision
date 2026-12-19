import torch
from torch.utils.data import random_split, Subset, DataLoader
from .datasets import load_cifar10
from .transforms import get_train_transforms, get_eval_transforms

CIFAR10_TRAIN_SIZE = 50_000

def create_train_val_split(dataset, train_size=45000, val_size=5000, seed=42):

    if not (train_size + val_size == len(dataset)):
        raise ValueError("Combine total size of train and validation datasets must equal the length of the dataset.")

    if train_size <= 0 or val_size <= 0:
        raise ValueError("train_size and val_size must be positive.")

    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(dataset, [train_size, val_size], generator=generator)
    return train_set, val_set


class CIFAR10DataModule:
    def __init__(self, root="data",
                 batch_size=64,
                 num_workers=0,
                 pin_memory=False,
                 seed=42,
                 train_size=45000,
                 val_size=5000,
                 download=False):


        if train_size <= 0:
            raise ValueError("train_size must be positive.")

        if val_size <= 0:
            raise ValueError("val_size must be positive.")

        if train_size + val_size != CIFAR10_TRAIN_SIZE:
            raise ValueError(
                f"train_size + val_size must equal {CIFAR10_TRAIN_SIZE}"
            )
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        if num_workers < 0:
            raise ValueError("num_workers must be positive.")


        self.root = root
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.seed = seed
        self.train_size = train_size
        self.val_size = val_size
        self.download = download

    def setup(self):
        train_dataset = load_cifar10(root=self.root,
                                     train=True,
                                     download=self.download,
                                     transform=get_train_transforms())

        val_dataset = load_cifar10(root=self.root,
                                   train=True,
                                   download=self.download,
                                   transform=get_eval_transforms())

        train_subset, val_subset = create_train_val_split(train_dataset, train_size=self.train_size, val_size=self.val_size, seed=self.seed)
        train_indices, val_indices = train_subset.indices, val_subset.indices
        self.train_dataset = Subset(train_dataset, train_indices)
        self.val_dataset = Subset(val_dataset, val_indices)

        self.test_dataset = load_cifar10(root=self.root,
                                    train=False,
                                    download=self.download,
                                    transform=get_eval_transforms())


    def _check_setup(self):

        required_datasets = ("train_dataset", "val_dataset", "test_dataset")

        if any(not hasattr(self, name) for name in required_datasets):
            raise RuntimeError("DataModule has not been set up. Call setup() before accessing datasets.")


    def train_dataloader(self):
        self._check_setup()
        return DataLoader(self.train_dataset,
                          batch_size=self.batch_size,
                          num_workers=self.num_workers,
                          pin_memory=self.pin_memory,
                          shuffle=True)


    def val_dataloader(self):
        self._check_setup()
        return DataLoader(self.val_dataset,
                          batch_size=self.batch_size,
                          num_workers=self.num_workers,
                          pin_memory=self.pin_memory,
                          shuffle=False)

    def test_dataloader(self):
        self._check_setup()
        return DataLoader(self.test_dataset,
                          batch_size=self.batch_size,
                          num_workers=self.num_workers,
                          pin_memory=self.pin_memory,
                          shuffle=False)
