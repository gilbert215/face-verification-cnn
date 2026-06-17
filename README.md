# Face Verification CNN

A VGG-style convolutional network trained for face identity classification,
then reused without retraining to perform face verification (deciding
whether two photos are the same person) via embedding similarity.

## Overview

The model is trained as a closed-set classifier over a fixed identity set
using cross-entropy loss. Its second-to-last layer (a 512-dimensional
embedding, pooled from the convolutional backbone) doubles as a face
representation: for verification, two images are embedded, L2-normalized,
and compared with cosine similarity. A similarity threshold then separates
"same person" from "different person" pairs. This is the standard recipe
for getting verification out of a classification-trained CNN without a
dedicated metric-learning loss (triplet loss, ArcFace, etc., are natural
extensions but not required to get a working system).

Verification quality is reported with the metrics standard for this task:
Equal Error Rate (EER, the point where false-accept and false-reject rates
are equal — lower is better), ROC AUC, and true-positive rate at fixed
false-positive-rate operating points.

## Results

Training the default architecture and config (5-block CNN backbone, 512-d
embedding, SGD with momentum + a step-decay schedule, label smoothing,
mixed precision, light geometric/color augmentation) for 40 epochs gives:

| Metric                          | Value              |
|-----------------------------------|--------------------|
| Model size                        | ~28.7M parameters  |
| Private leaderboard score         | 2.719              |

The leaderboard score is this project's held-out verification metric,
computed on pairs never seen during training or validation.

## Project layout

```
.
├── configs/
│   └── default.yaml          # all hyperparameters
├── src/face_verification/
│   ├── config.py              # typed config loading
│   ├── transforms.py           # image preprocessing/augmentation
│   ├── datasets.py              # ImageDataset / ImagePairDataset / TestImagePairDataset
│   ├── model.py                  # FaceNetwork (CNN backbone + classifier head)
│   ├── metrics.py                 # accuracy, EER/AUC/TPR@FPR
│   ├── engine.py                   # train/eval/verification loops
│   ├── checkpoint.py                # save/load helpers
│   └── utils.py                      # seeding, device selection
├── scripts/
│   ├── train.py                # training entry point
│   └── predict.py              # verification inference entry point
└── tests/
    └── test_model.py
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# or, for an editable install of the package itself:
pip install -e .
```

## Data

Point the paths in `configs/default.yaml` (or override via CLI flags) at
your data:

```
<cls_data_dir>/
├── train/
│   ├── labels.txt        # lines: "<relative_image_path> <label>"
│   └── images/
├── dev/
│   ├── labels.txt
│   └── images/
└── test/
    ├── labels.txt
    └── images/

<ver_data_dir>/            # image root referenced by the pairs files below
val_pairs.txt              # lines: "<img1_path> <img2_path> <0_or_1>"
test_pairs.txt             # lines: "<img1_path> <img2_path>" (no label)
```

This repository does not include or download any dataset.

## Training

```bash
python scripts/train.py --config configs/default.yaml
```

Each epoch runs classification training, then classification validation,
then verification validation (EER/AUC/ACC on `val_pairs.txt`). Checkpoints
are written to `train.checkpoint_dir`: `last.pth` every epoch, plus
`best_cls.pth` and `best_ver.pth` whenever validation classification
accuracy or verification accuracy improves.

### Optional experiment tracking

To log metrics with Weights & Biases, set `logging.use_wandb: true` in the
config and export your API key as an environment variable — it is never
read from a config file or committed to the repo:

```bash
export WANDB_API_KEY=your_key_here
python scripts/train.py --config configs/default.yaml
```

## Inference

```bash
python scripts/predict.py --checkpoint checkpoints/best_ver.pth --output predictions.csv
```

Writes a CSV with `ID,Label` columns, where `Label` is the cosine
similarity score for each pair in `test_pairs.txt`.

## Tests

```bash
pytest tests/
```

## Notes on the model

The backbone is five convolutional blocks (channel widths 64, 128, 256,
512, 512; each block ends in a 2x2 max-pool) followed by global average
pooling to a 512-d embedding, then a `Linear -> ReLU -> Dropout -> Linear`
classification head. Both the embedding and the classification logits are
exposed by the model's forward pass, since the two downstream tasks
(verification, classification) use different parts of the network.
