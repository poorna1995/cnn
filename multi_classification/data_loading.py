from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from config import BATCH_SIZE, DATASET_PATH


def get_dataloaders():
    transform = transforms.ToTensor()

    train_dataset = datasets.MNIST(
        root=DATASET_PATH, train=True, download=True, transform=transform
    )

    test_dataset = datasets.MNIST(
        root=DATASET_PATH, train=False, download=True, transform=transform
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )

    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False
    )

    return train_loader, test_loader
