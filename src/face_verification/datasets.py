"""Datasets for face classification and verification.

Classification data is laid out as ``<root>/labels.txt`` (lines of
``<relative_image_path> <label>``) plus an ``images/`` folder. Verification
pairs files contain whitespace-separated ``image1 image2 [match]`` lines,
where ``match`` is omitted for unlabeled test pairs.
"""
from __future__ import annotations

import os
from typing import Optional

from PIL import Image
from torch.utils.data import Dataset
from tqdm.auto import tqdm


class ImageDataset(Dataset):
    """Labeled image dataset for the classification task."""

    def __init__(self, root: str, transform, num_classes: Optional[int] = None):
        self.root = root
        self.transform = transform
        self.image_paths = []
        self.labels = []
        self.classes = set()

        labels_file = os.path.join(root, "labels.txt")
        with open(labels_file, "r") as f:
            lines = f.readlines()
        lines = sorted(lines, key=lambda x: int(x.strip().split(" ")[-1]))

        all_labels = sorted(set(int(line.strip().split(" ")[1]) for line in lines))
        selected_classes = set(all_labels[:num_classes]) if num_classes is not None else set(all_labels)

        for line in tqdm(lines, desc=f"Loading {os.path.basename(root)}"):
            img_path, label = line.strip().split(" ")
            label = int(label)
            if label in selected_classes:
                self.image_paths.append(os.path.join(root, "images", img_path))
                self.labels.append(label)
                self.classes.add(label)

        if len(self.image_paths) != len(self.labels):
            raise ValueError("Image and label counts do not match.")

        # Remap original labels to a contiguous 0..N-1 range.
        unique_labels = sorted(self.classes)
        label_to_idx = {lbl: idx for idx, lbl in enumerate(unique_labels)}
        self.labels = [label_to_idx[lbl] for lbl in self.labels]
        self.classes = unique_labels

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        return self.transform(image), self.labels[idx]


class ImagePairDataset(Dataset):
    """Labeled image-pair dataset for verification validation."""

    def __init__(self, root: str, pairs_file: str, transform):
        self.root = root
        self.transform = transform
        self.image1_paths, self.image2_paths, self.matches = [], [], []

        with open(pairs_file, "r") as f:
            lines = f.readlines()
        for line in tqdm(lines, desc="Loading verification pairs"):
            img1, img2, match = line.strip().split(" ")
            self.image1_paths.append(os.path.join(root, img1))
            self.image2_paths.append(os.path.join(root, img2))
            self.matches.append(int(match))

        if not (len(self.image1_paths) == len(self.image2_paths) == len(self.matches)):
            raise ValueError("Mismatched verification pair counts.")

    def __len__(self) -> int:
        return len(self.image1_paths)

    def __getitem__(self, idx: int):
        img1 = Image.open(self.image1_paths[idx]).convert("RGB")
        img2 = Image.open(self.image2_paths[idx]).convert("RGB")
        return self.transform(img1), self.transform(img2), self.matches[idx]


class TestImagePairDataset(Dataset):
    """Unlabeled image-pair dataset for verification inference."""

    def __init__(self, root: str, pairs_file: str, transform):
        self.root = root
        self.transform = transform
        self.image1_paths, self.image2_paths = [], []

        with open(pairs_file, "r") as f:
            lines = f.readlines()
        for line in tqdm(lines, desc="Loading test pairs"):
            img1, img2 = line.strip().split(" ")
            self.image1_paths.append(os.path.join(root, img1))
            self.image2_paths.append(os.path.join(root, img2))

        if len(self.image1_paths) != len(self.image2_paths):
            raise ValueError("Mismatched test pair counts.")

    def __len__(self) -> int:
        return len(self.image1_paths)

    def __getitem__(self, idx: int):
        img1 = Image.open(self.image1_paths[idx]).convert("RGB")
        img2 = Image.open(self.image2_paths[idx]).convert("RGB")
        return self.transform(img1), self.transform(img2)
