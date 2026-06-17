"""Typed configuration objects loaded from YAML files."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml


@dataclass
class DataConfig:
    cls_data_dir: str = "data/cls_data"
    ver_data_dir: str = "data/ver_data"
    val_pairs_file: str = "data/val_pairs.txt"
    test_pairs_file: str = "data/test_pairs.txt"
    image_size: int = 112
    num_classes: int = 8631


@dataclass
class AugmentationConfig:
    enabled: bool = True
    horizontal_flip_prob: float = 0.5
    color_jitter: List[float] = field(default_factory=lambda: [0.2, 0.2, 0.2, 0.1])
    rotation_degrees: float = 10.0
    normalize_mean: List[float] = field(default_factory=lambda: [0.5, 0.5, 0.5])
    normalize_std: List[float] = field(default_factory=lambda: [0.5, 0.5, 0.5])


@dataclass
class TrainConfig:
    epochs: int = 40
    batch_size: int = 64
    learning_rate: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 0.0005
    label_smoothing: float = 0.1
    num_workers: int = 4
    checkpoint_dir: str = "checkpoints"


@dataclass
class SchedulerConfig:
    name: str = "multistep"
    milestones: List[int] = field(default_factory=lambda: [10, 15])
    gamma: float = 0.1


@dataclass
class VerificationConfig:
    fprs: List[str] = field(default_factory=lambda: ["1e-4", "5e-4", "1e-3", "5e-3", "5e-2"])


@dataclass
class LoggingConfig:
    use_wandb: bool = False
    wandb_project: str = "face-verification"
    wandb_entity: Optional[str] = None
    run_name: Optional[str] = None


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    verification: VerificationConfig = field(default_factory=VerificationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def _merge(base: dict, override: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: Optional[str] = None) -> ExperimentConfig:
    """Build an ExperimentConfig, optionally overriding defaults from a YAML file."""
    cfg = ExperimentConfig()
    if path is None:
        return cfg

    with open(Path(path), "r") as f:
        overrides = yaml.safe_load(f) or {}

    as_dict = {
        "data": cfg.data.__dict__,
        "augmentation": cfg.augmentation.__dict__,
        "train": cfg.train.__dict__,
        "scheduler": cfg.scheduler.__dict__,
        "verification": cfg.verification.__dict__,
        "logging": cfg.logging.__dict__,
    }
    merged = _merge(as_dict, overrides)

    return ExperimentConfig(
        data=DataConfig(**merged["data"]),
        augmentation=AugmentationConfig(**merged["augmentation"]),
        train=TrainConfig(**merged["train"]),
        scheduler=SchedulerConfig(**merged["scheduler"]),
        verification=VerificationConfig(**merged["verification"]),
        logging=LoggingConfig(**merged["logging"]),
    )
