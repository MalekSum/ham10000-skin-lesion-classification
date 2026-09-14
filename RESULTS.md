# Model Comparison Results — HAM10000 Skin Lesion Classification

## Summary

Six model variants were trained and evaluated on the same validation split
(1532 images, lesion-level split to prevent leakage) to study the effect of
transfer learning, partial fine-tuning, and class weighting on a highly
imbalanced 7-class dataset (HAM10000: `nv` alone accounts for ~67% of
samples).

| Model                                             | Accuracy | Macro Avg Recall    | `nv` Recall | `mel` Recall | `df` Recall | `akiec` Recall  |
|---------------------------------------------------|---------:|--------------------:|------------:|-------------:|------------:|----------------:|
| SimpleCNN (baseline)                              |   68.99% |                0.28 |        0.96 |         0.12 |        0.08 |             0.11|
| SimpleCNN + weighted loss                         |   54.05% |                0.43 |        0.58 |         0.42 |        0.08 |             0.21|
| ResNet18, feature extraction                      |   75.26% |                0.39 |        0.95 |         0.34 |        0.04 |            0.26 |
| ResNet18, feature extraction + weighted loss      |   66.78% |                0.55 |        0.72 |         0.71 |        0.46 |            0.47 |
| ResNet18, partial fine-tuning (layer4 unfrozen)   |   74.61% |                0.37 |        0.97 |         0.18 |        0.04 |            0.25 |
| **ResNet18, partial fine-tuning + weighted loss** |   63.90% |            **0.56** |        0.71 |         0.36 |    **0.62** |        **0.60** |

## Why accuracy alone is misleading here

Overall accuracy is dominated by the majority class (`nv`, 1018/1532 val
samples). A model that predicts `nv` almost every time scores high on
accuracy while being clinically useless for detecting minority classes such
as `mel` (melanoma) or `df` (dermatofibroma). The SimpleCNN baseline
illustrates this clearly: 68.99% accuracy looks strong, but its recall on
`mel` is only 0.12 — it misses 88% of actual melanoma cases.

## Why macro average recall is the more honest metric

Macro avg recall treats every class equally regardless of its size, so it
reflects whether the model can distinguish *all* 7 diagnoses, not just the
majority one. Using this metric, **ResNet18 with partial fine-tuning +
weighted loss** is the best model tested (0.56), despite having one of the
lower raw accuracy scores (63.90%).

## Key finding: fine-tuning alone did not help — it needed weighting to pay off

The most interesting result in this comparison is the interaction between
partial fine-tuning and class weighting, tested independently:

- **Fine-tuning without weighting** (unfreezing `layer4`, standard loss)
  performed *worse* on minority classes than plain feature extraction:
  `mel` recall dropped from 0.34 to 0.18, and macro avg recall dropped
  from 0.39 to 0.37. With more trainable capacity but no signal telling the
  model minority classes matter, fine-tuning simply let the model fit the
  majority class (`nv`) even more tightly (recall 0.97, the highest
  observed).
- **Fine-tuning combined with weighting**, however, produced the best
  result overall: `df` recall jumped from 0.46 (feature extraction +
  weighting) to 0.62, and `akiec` recall from 0.47 to 0.60. The extra
  trainable capacity from unfreezing `layer4` was only useful once the
  loss function was actually directing it toward the underrepresented
  classes.

This suggests that adding model capacity (fine-tuning) and addressing class
imbalance (weighting) are not independent levers — increasing capacity
without correcting for imbalance can make the imbalance problem worse, not
better.

## Trade-off observed

Across all weighted-loss variants, improving minority-class recall
consistently costs some `nv` recall and overall accuracy. This is an
expected and acceptable trade-off for this problem: in a medical screening
context, failing to flag a minority-class lesion (false negative) is
generally more costly than a false positive on the majority class.

## Setup notes

- Lesion-level train/val/test split (70/15/15) with leakage assertions
  (no `lesion_id` shared across splits).
- Class weights computed as `total_samples / (num_classes * class_count)`,
  applied via `CrossEntropyLoss(weight=...)`.
- ResNet18: ImageNet-pretrained. Feature extraction = all layers frozen
  except the replaced final `fc` layer. Partial fine-tuning = `layer4`
  additionally unfrozen.
- All models trained for 10 epochs, Adam optimizer (only on parameters with
  `requires_grad=True`), lr=0.001, batch size 32, images resized to 224x224.

## Next steps

- Data augmentation targeted at minority classes, as an alternative/
  complement to loss weighting.
- Confusion matrix analysis to identify systematic misclassifications
  (e.g. is `akiec` being confused with `bkl`?).
- Try fine-tuning `layer3` + `layer4` together with weighted loss.
- Packaging inference as a simple API.