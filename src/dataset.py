import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image


# 基于训练集统计
TRAIN_MEAN = [0.4880462, 0.47832382, 0.44115368]
TRAIN_STD = [0.24264936, 0.2386702, 0.25600073]


class CIFAR10Dataset(Dataset):
    def __init__(self, images, labels=None, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.fromarray(self.images[idx])
        if self.transform is not None:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)
        if self.labels is not None:
            return img, int(self.labels[idx])
        return img, idx


def get_transforms(train=True, use_augment=False):
    normalize = transforms.Normalize(mean=TRAIN_MEAN, std=TRAIN_STD)

    if train and use_augment:
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
            transforms.RandomErasing(p=0.5),
        ])
    return transforms.Compose([
        transforms.ToTensor(),
        normalize,
    ])


def load_data(data_dir="data"):
    train = np.load(f"{data_dir}/train.npz")
    val = np.load(f"{data_dir}/val.npz")
    test = np.load(f"{data_dir}/test_images.npy")
    return train["images"], train["labels"], val["images"], val["labels"], test