# HW6 — Self-Supervised and Contrastive Representation Learning (STL-10)

**DATA 266 · Kruthika Virupakshappa**

This homework trains three ResNet-18 encoders from random weights on STL-10. It compares how useful their representations are when only 500 labeled images (10% of the labeled train split) are available:

- **Supervised (Part A):** trained end to end on the 500 labeled images.
- **Rotation SSL (Part B):** pretrained to predict 0°/90°/180°/270° rotations on all 100,000 unlabeled images, then frozen and evaluated with a linear classifier.
- **SimCLR (Part C):** pretrained with a contrastive loss on 20,000 unlabeled images (two augmented views, cosine similarity, τ = 0.2, MLP projection head), then frozen and evaluated with a linear classifier.
- **Part D** compares the top-5 cosine nearest neighbors of the same test images across all three encoders.

**Personal parameters:** SID4 = 3019 · SEED = 3019 · SLICE = 19 · HP_ID = 1 · CLS_A = 9 (truck) · CLS_B = 4 (deer)

## Results at a glance

| Model | Pretraining | Test accuracy | 5-NN accuracy | Top-5 NN label agreement |
|---|---|---|---|---|
| Supervised (A) | none | 0.439 | **0.434** | 0.386 |
| Rotation SSL (B) | 100,000 unlabeled, 15 epochs | 0.415 | 0.329 | 0.339 |
| **SimCLR (C)** | 20,000 unlabeled, 20 epochs | **0.480** | 0.419 | **0.408** |

*Test accuracy is on all 8,000 STL-10 test images. Chance is 0.100. Single run on a Colab NVIDIA L4, seed 3019.*

- **SimCLR performed best**, 4.1 points above the supervised baseline. Matching two heavily augmented views of the same image forced the encoder to learn object shape instead of color or background. The nearest neighbors show this: a blue truck query retrieved red, green, and black trucks.
- **Supervised** overfit its 500 images, with 71.6% train accuracy against 43.9% test. Its neighbors often matched on background, for example a bird on green grass retrieved deer and dogs on grass. It scored highest on 5-NN accuracy, which votes among the same 500 images it was trained on.
- **Rotation SSL** solved its pretext task (90.2% on test images), but those features transferred the least. They describe orientation and layout, so they could not tell trucks from cars: truck accuracy was 9.9%.

## Files

| File | Contents |
|---|---|
| `Virupakshappa_Kruthika_HW6.ipynb` | The submission notebook with all outputs: Parts A–D, results, and the Discussion |
| `METRICS.md` | All measurement tables: configuration, test accuracy, pretext metrics, neighbor metrics, per-class accuracy, per-epoch training logs |
| `RUN_LOG.txt` | Console output of every code cell from the Colab run |
| `AI_USE.md` | How an AI assistant was used, and one error it made and how it was fixed |
| `outputs/` | Figures (augmentations, the four nearest-neighbor comparisons, accuracy charts, training curves) and CSV/JSON files of the results |
| `Demo_6_Self_Supervised_Learning.ipynb` | The course demo that the notebook builds on |
| `Homework 6.pdf` | The assignment |

## How to run

1. Open the notebook in Google Colab.
2. Select **Runtime → Change runtime type → GPU**. The reported run used an L4. A T4 also works.
3. Select **Runtime → Run all**. The notebook downloads STL-10 (about 2.6 GB) to `./data` and needs no extra packages.

On the L4, training took about 6.5 minutes in total. The STL-10 download took another 6 minutes.
