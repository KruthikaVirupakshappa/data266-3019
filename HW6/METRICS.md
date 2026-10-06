# METRICS — Homework 6: Self-Supervised and Contrastive Representation Learning (STL-10)

All numbers come from one run of `Virupakshappa_Kruthika_HW6.ipynb` on Google Colab (NVIDIA L4), single seed. The full console output is in `RUN_LOG.txt`.

## 0. Personal Parameters

| Parameter | Value | Used in HW6 |
|---|---|---|
| SID4 | 3019 | — |
| SEED | 3019 | Python `random`, NumPy, PyTorch seeds; labeled-subset sampling; query selection |
| SLICE | 19 | Start index of the 20,000-image SimCLR subset: `unlabeled[19:20019]` |
| HP_ID | 1 | Not used. HW6 allows skipping the second hyperparameter model, since it already trains three models |
| CLS_A / CLS_B | 9 (truck) / 4 (deer) | Two of the four Part D query images; marked in the per-class table |

## 1. Environment

| Item | Value |
|---|---|
| Platform | Google Colab (high-RAM) |
| GPU | NVIDIA L4 (CUDA), fp16 mixed precision |
| PyTorch / torchvision | 2.11.0+cu130 / 0.26.0+cu130 |
| Backbone (all parts) | ResNet-18, `weights=None`, `fc` replaced by `Identity` → 512-d embedding, 11,176,512 parameters |

## 2. Data (STL-10, 96×96, 10 classes)

| Split | Size | Used for |
|---|---|---|
| train (labeled) | 5,000 | **500 images (10%)**, 50 per class, sampled with SEED. Same 500 for Part A training and both linear probes |
| unlabeled | 100,000 | Part B: all 100,000. Part C: 20,000 (`unlabeled[19:20019]`) |
| test | 8,000 | All test accuracies, Part D embeddings and neighbors |

## 3. Configuration

| | Part A: Supervised | Part B: Rotation pretext | Part C: SimCLR | Linear probe (B and C) |
|---|---|---|---|---|
| Data | 500 labeled | 100,000 unlabeled | 20,000 unlabeled | same 500 labeled |
| Head | Linear(512, 10) | Linear(512, 4), removed after | MLP 512→512→128, removed after | Linear(512, 10) on fixed-standardized features |
| Trainable params | 11,181,642 (end to end) | encoder + head | encoder + 328,320 head | **5,130** (encoder frozen) |
| Epochs | 15 | 15 | 20 | 20 |
| Batch size | 32 | 256 | 256 (512 views) | 32 |
| Optimizer, LR | Adam, 1e-3, wd 5e-4 | Adam, 1e-3, wd 1e-4 | Adam, 1e-3, wd 1e-6 | Adam, 1e-3 |
| LR schedule | cosine | cosine | cosine | cosine |
| Augmentation | crop (12 px pad) + flip | crop + flip, then rotation 0/90/180/270° | 2 views: random resized crop (0.6–1.0), flip, color jitter (0.4, 0.4, 0.4, 0.1), grayscale p=0.2 | crop + flip |
| Loss | cross-entropy | cross-entropy (4-way) | NT-Xent, cosine similarity, **τ = 0.2** | cross-entropy |

Frozen-encoder check: every encoder weight and BatchNorm buffer was compared before and after each linear probe. Result: `encoder unchanged after linear probe: True` for both Part B and Part C.

## 4. Main Results — Test Accuracy (8,000 test images)

| Model | Pretraining | Training on 500 labels | **Test accuracy** | Training time |
|---|---|---|---|---|
| **SimCLR (C)** | 20,000 unlabeled, 20 ep | frozen + linear, 20 ep | **0.4798** | 2.3 min (pretraining) |
| Supervised (A) | none | end-to-end, 15 ep | 0.4385 | 0.3 min (training) |
| Rotation SSL (B) | 100,000 unlabeled, 15 ep | frozen + linear, 20 ep | 0.4151 | 3.8 min (pretraining) |

Chance accuracy is 0.100.

## 5. Pretext-Task Metrics

| Metric | Value |
|---|---|
| Rotation: final training rotation accuracy (epoch 15) | 0.859 |
| Rotation: accuracy on test images, all 4 angles | 0.902 |
| Rotation: accuracy by angle on test images | 0°: 0.903, 90°: 0.896, 180°: 0.905, 270°: 0.905 |
| SimCLR: NT-Xent, first step → final epoch mean | 6.1494 → 2.1313 (chance ln 511 = 6.236) |
| SimCLR: positive view ranked top-1 of 511 (final epoch) | 0.986 |

## 6. Representation Quality (Part D and whole test set)

Embeddings: 512-d encoder output, L2-normalized; similarity is cosine. Neighbors exclude the query itself.

| Model | Top-5 NN label agreement (all 8,000 test images) | 5-NN classifier accuracy (500 labeled images as the bank) |
|---|---|---|
| Supervised (A) | 0.3862 | 0.4336 |
| Rotation SSL (B) | 0.3385 | 0.3285 |
| SimCLR (C) | 0.4078 | 0.4190 |

Same-class neighbors among the top 5, for the four Part D queries (identical queries for all encoders):

| Query (test index) | Class | Supervised | Rotation SSL | SimCLR |
|---|---|---|---|---|
| #5343 | truck | 3/5 | 2/5 | 3/5 |
| #433 | deer | 0/5 | 1/5 | 0/5 |
| #4921 | car | 1/5 | 0/5 | 2/5 |
| #7066 | bird | 1/5 | 3/5 | 2/5 |
| **Total** | | **5/20** | **6/20** | **7/20** |

## 7. Per-Class Test Accuracy

| Class | Supervised | Rotation SSL | SimCLR |
|---|---|---|---|
| airplane | **0.718** | 0.590 | 0.639 |
| bird | 0.319 | **0.336** | 0.294 |
| car | 0.552 | **0.666** | 0.620 |
| cat | 0.371 | **0.376** | 0.237 |
| deer (focus) | 0.396 | 0.290 | **0.529** |
| dog | 0.211 | 0.147 | **0.220** |
| horse | 0.511 | 0.525 | **0.584** |
| monkey | 0.364 | **0.521** | 0.519 |
| ship | 0.546 | 0.600 | **0.716** |
| truck (focus) | 0.396 | 0.099 | **0.440** |

Bold marks the best model for each class.

## 8. Training Logs

### Part A — Supervised (500 labeled images)

| Epoch | Loss | Train acc | Elapsed (s) |
|---|---|---|---|
| 1 | 2.2731 | 0.174 | 12 |
| 2 | 1.9134 | 0.284 | 13 |
| 3 | 1.6892 | 0.364 | 13 |
| 4 | 1.5866 | 0.404 | 13 |
| 5 | 1.4938 | 0.408 | 14 |
| 6 | 1.4413 | 0.492 | 14 |
| 7 | 1.4987 | 0.404 | 14 |
| 8 | 1.3939 | 0.474 | 14 |
| 9 | 1.2350 | 0.532 | 15 |
| 10 | 1.0609 | 0.604 | 15 |
| 11 | 0.9848 | 0.632 | 15 |
| 12 | 0.9499 | 0.666 | 15 |
| 13 | 0.8736 | 0.698 | 16 |
| 14 | 0.7839 | 0.710 | 16 |
| 15 | 0.7585 | 0.716 | 16 |

Final train accuracy 0.716 vs test accuracy 0.4385: a gap of 0.278 (as printed by the notebook from unrounded values).

### Part B — Rotation pretext (100,000 unlabeled images)

| Epoch | Loss | Rotation acc | Elapsed (s) |
|---|---|---|---|
| 1 | 1.0307 | 0.560 | 17 |
| 2 | 0.8334 | 0.660 | 32 |
| 3 | 0.7534 | 0.697 | 46 |
| 4 | 0.6975 | 0.722 | 61 |
| 5 | 0.6447 | 0.744 | 76 |
| 6 | 0.6048 | 0.763 | 91 |
| 7 | 0.5623 | 0.781 | 106 |
| 8 | 0.5296 | 0.795 | 121 |
| 9 | 0.4959 | 0.807 | 137 |
| 10 | 0.4664 | 0.821 | 152 |
| 11 | 0.4365 | 0.833 | 167 |
| 12 | 0.4117 | 0.843 | 182 |
| 13 | 0.3914 | 0.851 | 197 |
| 14 | 0.3786 | 0.857 | 212 |
| 15 | 0.3725 | 0.859 | 227 |

### Part C — SimCLR (20,000 unlabeled images, τ = 0.2)

| Epoch | NT-Xent | Positive top-1 | Elapsed (s) |
|---|---|---|---|
| 1 | 4.8788 | 0.152 | 7 |
| 2 | 3.8989 | 0.350 | 14 |
| 3 | 3.2086 | 0.624 | 20 |
| 4 | 2.8559 | 0.789 | 27 |
| 5 | 2.6668 | 0.861 | 34 |
| 6 | 2.5515 | 0.903 | 41 |
| 7 | 2.4682 | 0.922 | 47 |
| 8 | 2.4021 | 0.941 | 54 |
| 9 | 2.3470 | 0.954 | 61 |
| 10 | 2.3104 | 0.961 | 68 |
| 11 | 2.2702 | 0.970 | 74 |
| 12 | 2.2415 | 0.973 | 81 |
| 13 | 2.2132 | 0.977 | 88 |
| 14 | 2.1960 | 0.979 | 95 |
| 15 | 2.1783 | 0.983 | 101 |
| 16 | 2.1624 | 0.985 | 108 |
| 17 | 2.1472 | 0.985 | 115 |
| 18 | 2.1346 | 0.986 | 122 |
| 19 | 2.1381 | 0.986 | 128 |
| 20 | 2.1313 | 0.986 | 135 |

### Linear probes (frozen encoders, 500 labeled images; printed every 5 epochs)

| Epoch | Rotation SSL loss | Rotation SSL train acc | SimCLR loss | SimCLR train acc |
|---|---|---|---|---|
| 1 | 2.2477 | 0.194 | 1.9593 | 0.302 |
| 5 | 1.8699 | 0.364 | 1.3766 | 0.532 |
| 10 | 1.7183 | 0.410 | 1.2478 | 0.568 |
| 15 | 1.6542 | 0.436 | 1.1920 | 0.594 |
| 20 | 1.6322 | 0.446 | 1.1743 | 0.600 |

## Summary

SimCLR had the best test accuracy (0.480), 4.1 points above the supervised baseline (0.439) and 6.5 points above rotation prediction (0.415). It also had the best whole-test-set neighbor agreement (0.408) and the most same-class neighbors on the Part D queries (7 of 20). The supervised model scored slightly higher on 5-NN accuracy (0.434 vs 0.419). That metric votes among the same 500 images the supervised encoder was trained on. Rotation prediction solved its pretext task (0.902 on test images), but its features gave the weakest linear probe, and its truck accuracy was only 0.099. Single seed, so differences of one or two points should not be over-read.
