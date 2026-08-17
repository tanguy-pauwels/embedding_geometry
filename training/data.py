from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import CIFAR10

CIFAR10_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def sample_id(split: str, index: int) -> str:
    return f"cifar10:{split}:{index:05d}"


class GaussianBlur:
    def __init__(self, probability: float):
        self.probability = probability

    def __call__(self, image: Image.Image) -> Image.Image:
        if torch.rand(()) >= self.probability:
            return image
        sigma = float(torch.empty(1).uniform_(0.1, 2.0).item())
        return transforms.functional.gaussian_blur(image, kernel_size=3, sigma=sigma)


class TwoViews:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, image):
        return self.transform(image), self.transform(image)


def simclr_transform(config: dict):
    aug = config["augmentations"]
    strength = float(aug["color_jitter_strength"])
    jitter = transforms.ColorJitter(0.8 * strength, 0.8 * strength, 0.8 * strength, 0.2 * strength)
    return transforms.Compose([
        transforms.RandomResizedCrop(32, scale=tuple(aug["crop_scale"])),
        transforms.RandomHorizontalFlip(float(aug["horizontal_flip_probability"])),
        transforms.RandomApply([jitter], p=float(aug["color_jitter_probability"])),
        transforms.RandomGrayscale(float(aug["grayscale_probability"])),
        GaussianBlur(float(aug["gaussian_blur_probability"])),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def evaluation_transform():
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)])


class IndexedDataset(Dataset):
    def __init__(self, dataset: Dataset, split: str):
        self.dataset = dataset
        self.split = split

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, label = self.dataset[index]
        return image, label, sample_id(self.split, index), index


def cifar_dataset(config: dict, split: str, contrastive: bool = False) -> IndexedDataset:
    root = Path(config["dataset"]["root"])
    train = split == "train"
    transform = TwoViews(simclr_transform(config)) if contrastive else evaluation_transform()
    dataset = CIFAR10(root=root, train=train, download=bool(config["dataset"]["download"]), transform=transform)
    return IndexedDataset(dataset, split)


def training_loader(config: dict, device: torch.device) -> DataLoader:
    dataset = cifar_dataset(config, "train", contrastive=True)
    generator = torch.Generator().manual_seed(int(config["seed"]))
    return DataLoader(
        dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=True,
        drop_last=True,
        num_workers=int(config["training"]["num_workers"]),
        pin_memory=device.type == "cuda",
        persistent_workers=int(config["training"]["num_workers"]) > 0,
        generator=generator,
    )
