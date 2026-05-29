from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from config import DATA_DIR, BATCH_SIZE, NUM_WORKERS


def get_transform():
    return transforms.Compose([
        transforms.Pad(2),
        transforms.ToTensor(),
    ])


def get_dataset(dataset_name):
    dataset_name = dataset_name.lower()

    if dataset_name == "fashionmnist":
        return datasets.FashionMNIST(
            root=DATA_DIR,
            train=True,
            download=True,
            transform=get_transform()
        )

    if dataset_name == "kmnist":
        return datasets.KMNIST(
            root=DATA_DIR,
            train=True,
            download=True,
            transform=get_transform()
        )

    raise ValueError(f"Unknown dataset: {dataset_name}")


def get_dataloader(dataset_name):
    dataset = get_dataset(dataset_name)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        drop_last=True
    )
