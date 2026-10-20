# METRICS — Homework 7: FC-AE vs VAE on FashionMNIST


## 0. Personal Parameters

| Parameter | Value | Used in HW7 |
|---|---|---|
| SID4 | 3019 | — |
| SEED | 3019 | Python `random`, NumPy, PyTorch seeds; train/validation split; latent sampling |
| SLICE | 19 | Start index of the 10 test images in the reconstruction figure: `test[19:29]` |
| HP_ID | 1 (Capacity-high) | Not used. HW7 allows skipping the second hyperparameter model, since it already trains two models |
| CLS_A / CLS_B | 9 (Ankle boot) / 4 (Coat) | Focus-class reconstruction figures, highlighted in the per-class chart, endpoints of the latent interpolation |

## 1. Environment

| Item | Value |
|---|---|
| Platform | Google Colab |
| GPU | Tesla T4 (CUDA), fp32 |
| PyTorch / torchvision | 2.11.0+cu130 / 0.26.0+cu130 |

## 2. Data (FashionMNIST, 28×28 grayscale, 10 classes)

| Split | Size | Used for |
|---|---|---|
| train | 55,000 | Training both autoencoders and the evaluation CNN |
| validation | 5,000 | Held out from the 60,000 training images with SEED; per-epoch validation loss |
| test | 10,000 | All reported test metrics |

Pixels scaled to [0, 1] and flattened to 784-d. Train class counts range from 5,477 to 5,530.

## 3. Configuration

| | FC-AE | VAE |
|---|---|---|
| Encoder | 784 → 512 → 256 → 16 (ReLU) | 784 → 512 → 256 (ReLU) → μ (16), log σ² (16) |
| Decoder | 16 → 256 → 512 → 784 (ReLU, logits) | same |
| Bottleneck | deterministic | z = μ + σ·ε, ε ~ N(0, I) |
| Loss | BCE summed over 784 pixels | BCE + β·KL, β = 1 (negative ELBO) |
| Parameters | 1,075,488 | 1,079,600 |
| Epochs / batch size | 30 / 128 | 30 / 128 |
| Optimizer | Adam, lr 1e-3 | Adam, lr 1e-3 |
| Training time (T4) | 0.48 min | 0.64 min |

Evaluation CNN (independent judge, trained on real images only): Conv(32)–Pool–Conv(64)–Pool–FC(128)–FC(10), 5 epochs, Adam 1e-3. Validation accuracy 0.8998, **test accuracy 0.8984**.

## 4. Main Results — Test Reconstruction (10,000 test images)

| Metric | FC-AE | VAE |
|---|---|---|
| Recon BCE (nats / image, z = code / μ) | **213.53** | 224.61 |
| MSE per pixel | **0.0098** | 0.0148 |
| PSNR (dB) | **21.17** | 19.20 |
| KL (nats / image) | — | 12.12 |
| Negative ELBO (nats / image, 10 samples of z) | — | 239.73 |
| Classifier accuracy on reconstructions | **0.8367** | 0.7971 |
| Fréchet distance of reconstructions to real test | **20.65** | 44.67 |

Classifier accuracy on the original test images: 0.8984.

## 5. Per-Class Test MSE

| Class | FC-AE | VAE | VAE / FC-AE |
|---|---|---|---|
| T-shirt/top | 0.0091 | 0.0143 | 1.57 |
| Trouser | **0.0044** | **0.0075** | 1.69 |
| Pullover | 0.0091 | 0.0145 | 1.60 |
| Dress | 0.0090 | 0.0136 | 1.51 |
| Coat (CLS_B) | 0.0085 | 0.0134 | 1.57 |
| Sandal | 0.0155 | 0.0220 | 1.42 |
| Shirt | 0.0100 | 0.0145 | 1.46 |
| Sneaker | 0.0075 | 0.0117 | 1.56 |
| Bag | 0.0158 | 0.0220 | 1.39 |
| Ankle boot (CLS_A) | 0.0094 | 0.0145 | 1.54 |

Bold marks the lowest error. Sandal and Bag are the hardest classes for both models.

## 6. Latent Space

| Metric | FC-AE | VAE (μ) |
|---|---|---|
| Linear-probe test accuracy (logistic regression, 10,000 train codes) | **0.8050** | 0.7698 |
| Active units, Var(μ) > 0.01 (of 16) | 16 | **6** |
| Mean of codes | −0.4146 | 0.0021 |
| Mean per-dimension std | 2.0734 | 0.3856 |
| Min / max per-dimension std | 1.5714 / 2.8579 | 0.0181 / 1.0306 |

VAE KL per latent dimension (nats): dims 0, 1, 2, 4, 8, 13 carry 2.02, 1.73, 2.60, 2.60, 2.09, 1.07. The other ten carry 0.000–0.001, so they are unused.

## 7. Generation (10,000 samples each)

| Generator | Fréchet dist. to real test ↓ | IS-style score ↑ (max 10) | Mean classifier confidence | Classes covered (≥1%) |
|---|---|---|---|---|
| FC-AE, z ~ N(0, I) | 291.71 | 2.74 | 0.595 | 9 |
| FC-AE, z ~ Gaussian fitted to its train codes | 102.57 | 4.76 | 0.737 | 10 |
| **VAE, z ~ N(0, I)** | **99.92** | **5.24** | **0.779** | 10 |
| Real train images (reference) | 0.48 | 7.93 | 0.915 | 10 |

The Fréchet distance and IS-style score use the evaluation CNN's 128-d features and softmax, not Inception-v3. They are only comparable within this notebook. SciPy warned that the feature covariance is singular (likely always-zero ReLU features), so the Fréchet values are approximate.

Predicted-class shares that stand out (real test ≈ 0.10 per class): FC-AE N(0, I) gives 30% T-shirt, 20% Sneaker, 1% Coat, 2% Trouser. VAE gives 15.5% Pullover and 1.9% Shirt.

## 8. Interpolation — Ankle boot (CLS_A) → Coat (CLS_B)

Classifier confidence (max softmax) on each decoded frame:

| α | 0.00 | 0.11 | 0.22 | 0.33 | 0.44 | 0.56 | 0.67 | 0.78 | 0.89 | 1.00 |
|---|---|---|---|---|---|---|---|---|---|---|
| FC-AE | 0.980 | 0.872 | 0.495 | 0.874 | 0.838 | 0.367 | 0.528 | 0.944 | 0.911 | 0.794 |
| VAE | 0.982 | 0.928 | 0.594 | 0.635 | 0.607 | 0.514 | 0.899 | 0.576 | 0.755 | 0.793 |

Minimum confidence: FC-AE 0.367, VAE 0.514.

## 9. Training Logs (selected epochs; all 30 are in `RUN_LOG.txt`)

### FC-AE (reconstruction BCE, nats / image)

| Epoch | Train | Val | Elapsed (s) |
|---|---|---|---|
| 1 | 266.25 | 238.76 | 1 |
| 5 | 220.43 | 221.02 | 5 |
| 10 | 214.82 | 216.42 | 10 |
| 15 | 212.86 | 214.77 | 15 |
| 20 | 211.83 | 214.15 | 19 |
| 25 | 211.16 | 213.68 | 24 |
| 30 | 210.67 | 213.38 | 29 |

### VAE (negative ELBO = reconstruction + KL)

| Epoch | Train −ELBO | Val −ELBO | Train rec | Val rec | Train KL | Val KL | Elapsed (s) |
|---|---|---|---|---|---|---|---|
| 1 | 290.94 | 260.47 | 280.61 | 249.59 | 10.33 | 10.88 | 1 |
| 5 | 245.31 | 246.59 | 234.46 | 235.67 | 10.86 | 10.92 | 6 |
| 10 | 241.03 | 242.55 | 229.28 | 230.74 | 11.74 | 11.82 | 13 |
| 15 | 239.18 | 241.05 | 227.16 | 229.09 | 12.02 | 11.96 | 19 |
| 20 | 238.30 | 240.21 | 226.17 | 228.10 | 12.13 | 12.12 | 26 |
| 25 | 237.58 | 240.32 | 225.41 | 228.31 | 12.17 | 12.01 | 32 |
| 30 | 237.12 | 239.52 | 224.89 | 227.37 | 12.23 | 12.14 | 39 |

### Evaluation CNN

| Epoch | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Val accuracy | 0.8592 | 0.8812 | 0.8896 | 0.8992 | 0.8998 |

## Summary

The FC-AE reconstructs better (MSE 0.0098 vs 0.0148, PSNR 21.2 vs 19.2 dB, classifier accuracy on reconstructions 0.837 vs 0.797) and gives a slightly more linearly separable latent space (probe 0.805 vs 0.770). The VAE is the better generator: sampling N(0, I) gives a Fréchet distance of 99.9 vs 291.7 and an IS-style score of 5.24 vs 2.74. Sampling the FC-AE from a Gaussian fitted to its own codes closes most of the Fréchet gap (102.6), but the VAE still scores higher on the IS-style score and classifier confidence. The VAE uses only 6 of its 16 latent dimensions. Single seed, so small differences should not be over-read.
