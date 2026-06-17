"""Image preprocessing and augmentation pipelines."""
from __future__ import annotations

from typing import List

import torch
import torchvision.transforms.v2 as T


def build_transforms(
    image_size: int = 112,
    augment: bool = True,
    horizontal_flip_prob: float = 0.5,
    color_jitter: List[float] = (0.2, 0.2, 0.2, 0.1),
    rotation_degrees: float = 10.0,
    normalize_mean: List[float] = (0.5, 0.5, 0.5),
    normalize_std: List[float] = (0.5, 0.5, 0.5),
) -> T.Compose:
    """Build the transform pipeline used for training or evaluation.

    Augmentation (flip / color jitter / small rotation) is applied only when
    ``augment=True``; evaluation pipelines should pass ``augment=False``.
    """
    steps = [
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.ToDtype(torch.float32, scale=True),
    ]

    if augment:
        brightness, contrast, saturation, hue = color_jitter
        steps += [
            T.RandomHorizontalFlip(p=horizontal_flip_prob),
            T.ColorJitter(brightness=brightness, contrast=contrast, saturation=saturation, hue=hue),
            T.RandomRotation(degrees=rotation_degrees),
        ]

    steps.append(T.Normalize(list(normalize_mean), list(normalize_std)))
    return T.Compose(steps)
