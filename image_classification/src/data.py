# src/data.py
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset, random_split
import torch

def get_transforms(input_size=32):
    # CIFAR-10 sized transforms. Use augmentation for training.
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.4914, 0.4822, 0.4465],
                             std=[0.2470, 0.2435, 0.2616])
    ])
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.4914, 0.4822, 0.4465],
                             std=[0.2470, 0.2435, 0.2616])
    ])
    return train_transform, val_transform

def get_datasets_and_loaders(data_dir='./data', batch_size=128, val_split=0.1, num_workers=4, seed=42):
    train_transform, val_transform = get_transforms()
    full_train = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_transform)
    test = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=val_transform)

    # create train/val split from training set
    n = len(full_train)
    val_len = int(n * val_split)
    train_len = n - val_len
    train_set, val_set = random_split(full_train, [train_len, val_len], generator=torch.Generator().manual_seed(seed))
    # For val_set, ensure we use the validation transforms (not augmentation)
    val_set.dataset.transform = val_transform

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    classes = full_train.classes
    return train_loader, val_loader, test_loader, classes
