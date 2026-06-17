"""Epoch-level training, evaluation, and verification inference loops."""
from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .metrics import AverageMeter, topk_accuracy


def train_one_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    scaler: torch.cuda.amp.GradScaler,
    device: str,
) -> Tuple[float, float]:
    model.train()
    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    progress = tqdm(dataloader, desc="train", leave=False)

    for images, labels in progress:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
            outputs = model(images)
            loss = criterion(outputs["out"], labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        acc = topk_accuracy(outputs["out"], labels)[0].item()
        loss_meter.update(loss.item())
        acc_meter.update(acc)
        progress.set_postfix(loss=f"{loss_meter.avg:.4f}", acc=f"{acc_meter.avg:.2f}%")

    return acc_meter.avg, loss_meter.avg


@torch.inference_mode()
def evaluate_classification(
    model: torch.nn.Module,
    dataloader: DataLoader,
    criterion: torch.nn.Module,
    device: str,
) -> Tuple[float, float]:
    model.eval()
    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    progress = tqdm(dataloader, desc="val-cls", leave=False)

    for images, labels in progress:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs["out"], labels)

        acc = topk_accuracy(outputs["out"], labels)[0].item()
        loss_meter.update(loss.item())
        acc_meter.update(acc)
        progress.set_postfix(loss=f"{loss_meter.avg:.4f}", acc=f"{acc_meter.avg:.2f}%")

    return acc_meter.avg, loss_meter.avg


@torch.inference_mode()
def compute_verification_scores(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: str,
    has_labels: bool = True,
) -> Tuple[List[float], List[int]]:
    """Cosine-similarity scores for each image pair in the dataloader."""
    model.eval()
    scores: List[float] = []
    labels: List[int] = []
    progress = tqdm(dataloader, desc="verification", leave=False)

    for batch in progress:
        if has_labels:
            images1, images2, match = batch
            labels.extend(match.cpu().numpy().tolist() if torch.is_tensor(match) else list(match))
        else:
            images1, images2 = batch

        images = torch.cat([images1, images2], dim=0).to(device)
        outputs = model(images)
        feats = F.normalize(outputs["feats"], dim=1)
        feats1, feats2 = feats.chunk(2)
        similarity = F.cosine_similarity(feats1, feats2)
        scores.extend(similarity.cpu().numpy().tolist())

    return scores, labels
