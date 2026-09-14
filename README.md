# HAM10000 Skin Lesion Classification

A deep learning pipeline for classifying skin lesion images into 7 diagnostic
categories using the [HAM10000 dataset](https://doi.org/10.7910/DVN/DBW86T).
Built from scratch as a hands-on project to move from AI-theory knowledge to
independent implementation every component (data pipeline, PyTorch
`Dataset`, training loop, transfer learning, class-imbalance handling) was
written, debugged, and understood end to end rather than generated.

## Problem

HAM10000 contains 10,015 dermatoscopic images across 7 diagnoses (`akiec`,
`bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`). The dataset is heavily imbalanced —
`nv` (melanocytic nevi) alone accounts for ~67% of images — which makes
naive accuracy a misleading metric and makes minority-class detection
(including `mel`, melanoma) genuinely hard. This project explores that
problem directly rather than reporting a single inflated accuracy number.

## Dataset

Download HAM10000 from the
[Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T) (or
[Kaggle mirror](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)).
The raw data is not included in this repository (10k+ images, several GB) —
place it locally as:

```
data/
├── HAM10000_metadata.csv
├── ham10000_images_part_1/
└── ham10000_images_part_2/
```

## Project structure

| File                  | Responsibility                                                        |
|------------------------|-------------------------------------------------------------------------|
| `prepare_data.py`      | Load metadata, map image paths, lesion-level train/val/test split (leakage-safe) |
| `Ham10000Dataset.py`   | PyTorch `Dataset`: opens images, applies transforms, encodes labels    |
| `dataLoader.py`        | Builds `DataLoader`s (batching, shuffling) from the datasets           |
| `model.py`             | `SimpleCNN` — a small CNN built from scratch, used as a baseline       |
| `model_resnet.py`      | ResNet18 with transfer learning (ImageNet-pretrained)                  |
| `train.py`             | Training loop, evaluation, checkpointing, and metrics reporting        |
| `trainv2.py`           | Alternative training script (v2 variant)                              |
| `train_rasnet.py`      | RASnET model training variant                                         |
| `train_rasnetFF.py`    | RASnET with Feed Forward layer variant                                |
| `train_rasnetv2.py`    | RASnET v2 model training variant                                      |
| `train_rasnetv2FF.py`  | RASnET v2 with Feed Forward layer variant                             |
| `main.py`              | Entry point or experiment orchestrator                                |
| `requirements.txt`     | Python dependencies and package versions                              |
| `RESULTS.md`           | Detailed results, per-class breakdown, and experimental findings      |

## Setup

```bash
pip install -r requirements.txt
```

Download the dataset (see above), place it under `data/` as shown, then:

```bash
python train.py
```

## Results

Six model variants were compared to study the effect of transfer learning,
partial fine-tuning, and class-weighted loss on this imbalanced dataset:

| Model                                            | Accuracy | Macro Avg Recall |
|-----------------------------------------------------|---------:|-------------------:|
| SimpleCNN (baseline)                                 |   68.99% |                0.28 |
| SimpleCNN + weighted loss                            |   54.05% |                0.43 |
| ResNet18, feature extraction                         |   75.26% |                0.39 |
| ResNet18, feature extraction + weighted loss         |   66.78% |                0.55 |
| ResNet18, partial fine-tuning (`layer4`)             |   74.61% |                0.37 |
| **ResNet18, partial fine-tuning + weighted loss**    | **63.90%** |            **0.56** |

Raw accuracy is dominated by the majority class and is misleading here.
Notably, fine-tuning alone *without* weighting actually hurt minority-class
recall — it only paid off once combined with weighted loss. See
[`RESULTS.md`](RESULTS.md) for the full per-class breakdown and this
finding in detail.

## Future work

- Data augmentation targeted at minority classes.
- Confusion matrix analysis to identify systematic misclassifications.
- Fine-tuning `layer3` + `layer4` together with weighted loss.
- Packaging inference as a simple API.
