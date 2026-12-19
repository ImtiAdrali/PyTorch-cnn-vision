from torchvision.datasets import CIFAR10

def load_cifar10(root, train=True, download=False, transform=None):
    return CIFAR10(
        root=root,
        train=train,
        download=download,
        transform=transform
    )