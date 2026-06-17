import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from face_verification.config import load_config
from face_verification.metrics import topk_accuracy, verification_metrics
from face_verification.model import FaceNetwork


def test_forward_pass_shapes():
    cfg = load_config()
    model = FaceNetwork(num_classes=cfg.data.num_classes)
    dummy_input = torch.randn(2, 3, cfg.data.image_size, cfg.data.image_size)

    outputs = model(dummy_input)

    assert outputs["feats"].shape == (2, 512)
    assert outputs["out"].shape == (2, cfg.data.num_classes)


def test_topk_accuracy_perfect_predictions():
    logits = torch.tensor([[10.0, 0.0], [0.0, 10.0]])
    labels = torch.tensor([0, 1])

    (acc,) = topk_accuracy(logits, labels, topk=(1,))

    assert acc.item() == 100.0


def test_verification_metrics_separable_scores():
    rng = np.random.default_rng(0)
    labels = [1] * 50 + [0] * 50
    scores = list(rng.normal(loc=1.0, scale=0.1, size=50)) + list(rng.normal(loc=-1.0, scale=0.1, size=50))

    result = verification_metrics(labels, scores, fprs=["1e-2"])

    assert result["AUC"] > 95.0
    assert result["EER"] < 5.0
