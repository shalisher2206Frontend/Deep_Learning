"""Shared pieces used by every script: class names, seeds, image loading, transforms.

Read this file first. Everything else imports from here.
"""
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

# The 6 classes. The folder names in data/ must match these exactly.
# Order matters: class index 0 is "200", index 1 is "500", and so on.
CLASSES = ["200", "500", "1000", "2000", "5000", "10000"]

IMAGE_SIZE = 224                      # ResNet18 was trained on 224x224 images
IMAGENET_MEAN = [0.485, 0.456, 0.406]  # the colour statistics ResNet18 expects
IMAGENET_STD = [0.229, 0.224, 0.225]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

ROOT = Path(__file__).resolve().parent.parent  # the repository folder


def set_seed(seed: int) -> None:
    """Make a run repeatable: same seed -> same weights at start, same shuffling."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Slower but repeatable convolutions on GPU.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_image(path) -> Image.Image:
    """Open a photo the way the phone meant it to look.

    Phones often save the picture sideways and store "rotate me" in the EXIF
    metadata. exif_transpose applies that rotation so the model sees it upright.
    """
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def get_transforms(train: bool, augment: bool):
    """Turn a photo into a 3x224x224 tensor.

    augment=True (training only) changes every photo a little each epoch:
    small rotation, small zoom/shift, different brightness and colour.
    We do NOT flip horizontally: a mirrored banknote never happens in real life.
    """
    steps = []
    if train and augment:
        steps += [
            transforms.Resize((IMAGE_SIZE + 32, IMAGE_SIZE + 32)),
            transforms.RandomRotation(15),
            transforms.RandomCrop(IMAGE_SIZE),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.02),
        ]
    else:
        steps += [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
    steps += [
        transforms.ToTensor(),                              # pixels 0..255 -> 0.0..1.0
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),  # centre the colours around 0
    ]
    return transforms.Compose(steps)


class BanknoteDataset(Dataset):
    """Reads one split file (splits/train.csv, val.csv or test.csv).

    Each row has: path (relative to the repo), label (class name), group.
    """

    def __init__(self, csv_path, transform):
        self.df = pd.read_csv(csv_path, dtype=str)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = load_image(ROOT / row["path"])
        x = self.transform(img)
        y = CLASSES.index(row["label"])
        return x, y


def list_images(folder: Path):
    """All image files inside a folder (not hidden files like .gitkeep)."""
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
