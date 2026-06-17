#!/usr/bin/env python
"""Train the face classification/verification model.

Example:
    python scripts/train.py --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from face_verification.checkpoint import save_checkpoint
from face_verification.config import load_config
from face_verification.datasets import ImageDataset, ImagePairDataset
from face_verification.engine import compute_verification_scores, evaluate_classification, train_one_epoch
from face_verification.metrics import verification_metrics
from face_verification.model import FaceNetwork
from face_verification.transforms import build_transforms
from face_verification.utils import get_device, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="Override train.epochs from the config.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def build_scheduler(optimizer: torch.optim.Optimizer, cfg) -> torch.optim.lr_scheduler._LRScheduler:
    if cfg.scheduler.name == "multistep":
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=cfg.scheduler.milestones, gamma=cfg.scheduler.gamma
        )
    raise ValueError(f"Unknown scheduler '{cfg.scheduler.name}'.")


def maybe_init_wandb(cfg):
    """Initialize a Weights & Biases run if explicitly enabled and configured.

    Requires the WANDB_API_KEY environment variable; credentials are never
    read from the config file or committed to source control.
    """
    if not cfg.logging.use_wandb:
        return None
    if "WANDB_API_KEY" not in os.environ:
        print("logging.use_wandb is true but WANDB_API_KEY is not set; skipping W&B logging.")
        return None

    import wandb

    return wandb.init(
        project=cfg.logging.wandb_project,
        entity=cfg.logging.wandb_entity,
        name=cfg.logging.run_name,
    )


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.epochs:
        cfg.train.epochs = args.epochs

    set_seed(args.seed)
    device = get_device()
    print(f"Using device: {device}")

    train_transforms = build_transforms(
        image_size=cfg.data.image_size,
        augment=cfg.augmentation.enabled,
        horizontal_flip_prob=cfg.augmentation.horizontal_flip_prob,
        color_jitter=cfg.augmentation.color_jitter,
        rotation_degrees=cfg.augmentation.rotation_degrees,
        normalize_mean=cfg.augmentation.normalize_mean,
        normalize_std=cfg.augmentation.normalize_std,
    )
    eval_transforms = build_transforms(image_size=cfg.data.image_size, augment=False)

    train_dataset = ImageDataset(
        os.path.join(cfg.data.cls_data_dir, "train"), train_transforms, cfg.data.num_classes
    )
    val_dataset = ImageDataset(os.path.join(cfg.data.cls_data_dir, "dev"), eval_transforms, None)
    ver_val_dataset = ImagePairDataset(cfg.data.ver_data_dir, cfg.data.val_pairs_file, eval_transforms)

    train_loader = DataLoader(
        train_dataset, batch_size=cfg.train.batch_size, shuffle=True,
        num_workers=cfg.train.num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=cfg.train.batch_size, shuffle=False,
        num_workers=cfg.train.num_workers, pin_memory=True,
    )
    ver_val_loader = DataLoader(
        ver_val_dataset, batch_size=cfg.train.batch_size, shuffle=False,
        num_workers=cfg.train.num_workers, pin_memory=True,
    )

    model = FaceNetwork(num_classes=cfg.data.num_classes).to(device)
    print(f"Model parameters: {model.num_parameters():,}")

    criterion = torch.nn.CrossEntropyLoss(label_smoothing=cfg.train.label_smoothing)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=cfg.train.learning_rate,
        momentum=cfg.train.momentum, weight_decay=cfg.train.weight_decay,
    )
    scheduler = build_scheduler(optimizer, cfg)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))

    run = maybe_init_wandb(cfg)

    best_val_acc = 0.0
    best_ver_acc = 0.0

    for epoch in range(cfg.train.epochs):
        train_acc, train_loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler, device)
        scheduler.step()
        val_acc, val_loss = evaluate_classification(model, val_loader, criterion, device)
        scores, labels = compute_verification_scores(model, ver_val_loader, device, has_labels=True)
        ver_metrics = verification_metrics(labels, scores, cfg.verification.fprs)

        print(
            f"epoch {epoch + 1}/{cfg.train.epochs} | "
            f"train_acc {train_acc:.2f}% train_loss {train_loss:.4f} | "
            f"val_acc {val_acc:.2f}% val_loss {val_loss:.4f} | "
            f"ver_acc {ver_metrics['ACC']:.2f}% ver_eer {ver_metrics['EER']:.2f}%"
        )

        metrics = {
            "train_cls_acc": train_acc, "train_loss": train_loss,
            "valid_cls_acc": val_acc, "valid_loss": val_loss,
            "valid_ret_acc": ver_metrics["ACC"], "valid_eer": ver_metrics["EER"],
        }
        if run is not None:
            run.log(metrics)

        save_checkpoint(
            os.path.join(cfg.train.checkpoint_dir, "last.pth"), model, optimizer, scheduler, epoch, metrics
        )
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                os.path.join(cfg.train.checkpoint_dir, "best_cls.pth"), model, optimizer, scheduler, epoch, metrics
            )
        if ver_metrics["ACC"] >= best_ver_acc:
            best_ver_acc = ver_metrics["ACC"]
            save_checkpoint(
                os.path.join(cfg.train.checkpoint_dir, "best_ver.pth"), model, optimizer, scheduler, epoch, metrics
            )

    print(f"Training complete. Best val_acc={best_val_acc:.2f}% best_ver_acc={best_ver_acc:.2f}%")
    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
