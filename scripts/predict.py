#!/usr/bin/env python
"""Run face-verification inference on test pairs and write a scores CSV.

Example:
    python scripts/predict.py --checkpoint checkpoints/best_ver.pth \
        --output predictions.csv
"""
from __future__ import annotations

import argparse
import os
import sys

from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from face_verification.checkpoint import load_checkpoint
from face_verification.config import load_config
from face_verification.datasets import TestImagePairDataset
from face_verification.engine import compute_verification_scores
from face_verification.model import FaceNetwork
from face_verification.transforms import build_transforms
from face_verification.utils import get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True, help="Path to a saved model checkpoint (.pth).")
    parser.add_argument("--output", default="predictions.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    device = get_device()

    eval_transforms = build_transforms(image_size=cfg.data.image_size, augment=False)
    test_dataset = TestImagePairDataset(cfg.data.ver_data_dir, cfg.data.test_pairs_file, eval_transforms)
    test_loader = DataLoader(test_dataset, batch_size=cfg.train.batch_size, shuffle=False)

    model = FaceNetwork(num_classes=cfg.data.num_classes).to(device)
    checkpoint = load_checkpoint(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', '?')}")

    scores, _ = compute_verification_scores(model, test_loader, device, has_labels=False)

    with open(args.output, "w") as f:
        f.write("ID,Label\n")
        for i, score in enumerate(scores):
            f.write(f"{i},{score}\n")
    print(f"Wrote {len(scores)} verification scores to {args.output}")


if __name__ == "__main__":
    main()
