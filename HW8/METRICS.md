# METRICS — Homework 8: Mini Diffusion Model (DDPM → DDIM) on MNIST


## 0. Personal Parameters

| Parameter | Value | Used in HW8 |
|---|---|---|
| SID4 | 3019 | — |
| SEED | 3019 | Python `random`, NumPy, PyTorch seeds; generator seeds for training shuffles, starting noise and sampler noise |
| SLICE | 19 | Test image `test[19]` (a 4) in the forward-diffusion and one-step-denoising figures |
| HP_ID | 1 | Not used. This homework has one fixed configuration |
| CLS_A / CLS_B | 9 / 1 | Extra rows of the forward-diffusion figure; endpoints of the DDIM interpolation |

## 1. Environment

| Item | Value |
|---|---|
| Platform | Google Colab |
| GPU | Tesla T4 (CUDA). Training fp16 autocast; sampling and evaluation fp32 |
| PyTorch / torchvision | 2.11.0+cu130 / 0.26.0+cu130 |

## 2. Data (MNIST, 28×28 grayscale, 10 digits)

| Split | Size | Used for |
|---|---|---|
| train | 60,000 | Training the noise network and the evaluation classifier; per-pixel statistics for the matched prior |
| test | 10,000 | Per-epoch test loss, loss per timestep, reference features for the Fréchet distance |

Pixels scaled to [−1, 1].

## 3. Configuration

| Item | Value |
|---|---|
| Diffusion steps T | 100 |
| β schedule | linear, 0.0001 → 0.02 |
| ᾱ_T / √ᾱ_T / √(1−ᾱ_T) | 0.3636 / 0.603 / 0.798 |
| Noise network | U-Net: 28×28 (64 ch) → 14×14 (128) → 7×7 (128) and back with skip connections; residual blocks GroupNorm–ReLU–Conv with the timestep embedding added; 21 conv layers |
| Parameters | 2.26 M |
| Timestep conditioning | sinusoidal embedding (64) → MLP → 256-d, projected into every residual block |
| Loss | MSE(ε, ε_θ(x_t, t)), t ~ Uniform{1..T} |
| Epochs / batch size | 50 / 128 |
| Optimizer | Adam, lr 2e-4, gradient clipping 1.0 |
| EMA of weights | decay 0.999 (all samples use the EMA weights) |
| DDPM variance | σ_t² = β̃_t (posterior variance) |
| x̂₀ clipping during sampling | on, [−1, 1] |
| DDIM timesteps | S evenly spaced from t = 100 to t = 1 |
| Training time (T4) | 28.7 min (≈ 34.4 s / epoch) |

Evaluation CNN (trained on real images only): Conv(32)–Conv(64)–Pool–Conv(128)–Pool–FC(128)–FC(10), 3 epochs, Adam 1e-3. **Test accuracy 0.9927.** The Fréchet distance uses its 128-d penultimate features.

## 4. Forward Process Checks

| Check | Result |
|---|---|
| max over t of \|std(chain residual) − √(1−ᾱ_t)\|, 2,000 images | 0.0006 |
| x_T pixel mean / std (true q(x_T)) | −0.457 / 0.875 |
| Mean pixel value of starting noise: standard / matched | −0.001 / −0.446 |

| t | 1 | 10 | 25 | 50 | 75 | 100 |
|---|---|---|---|---|---|---|
| ᾱ_t | 0.9999 | 0.9900 | 0.9390 | 0.7772 | 0.5666 | 0.3636 |
| SNR ᾱ_t / (1−ᾱ_t) | 9997 | 99.0 | 15.4 | 3.49 | 1.31 | 0.571 |

## 5. Training

| Epoch | Train loss | Test loss (EMA, fixed t and ε) | Elapsed (s) |
|---|---|---|---|
| 1 | 0.1284 | 0.4201 | 36 |
| 5 | 0.0608 | 0.0723 | 173 |
| 10 | 0.0575 | 0.0562 | 345 |
| 20 | 0.0549 | 0.0535 | 689 |
| 30 | 0.0537 | 0.0526 | 1033 |
| 40 | 0.0532 | 0.0521 | 1378 |
| 50 | **0.0524** | **0.0517** | 1722 |

Mean loss over the first 100 batches: 0.2754. Best test loss at epoch 50. All 50 epochs are in `RUN_LOG.txt`.

**Test loss per timestep (EMA model, 2,000 test images):**

| t | 1 | 5 | 10 | 25 | 50 | 75 | 100 |
|---|---|---|---|---|---|---|---|
| MSE | 0.1484 | 0.1175 | 0.0991 | 0.0646 | 0.0397 | 0.0293 | 0.0240 |

## 6. Sampler Checks (64 samples, matched prior)

| Check | max \|difference\| |
|---|---|
| DDPM vs DDIM (η = 1, S = 100), same x_T and generator seed | 2.0 × 10⁻⁴ |
| DDIM (η = 0, S = 50), two different generator seeds | 0 |
| DDPM, two different generator seeds | 2.0 |

## 7. Main Comparison (5,000 samples per row, same starting noises)

| Prior | Sampler | NFE | FD ↓ | Mean conf. ↑ | % conf > 0.9 ↑ | Class entropy (bits) | s / 1000 imgs |
|---|---|---|---|---|---|---|---|
| standard N(0, I) | DDPM | 100 | 656.1 | 0.859 | 59.5 | 2.890 | 30.00 |
| standard N(0, I) | DDIM | 50 | 793.5 | 0.836 | 52.2 | 2.726 | 14.88 |
| standard N(0, I) | DDIM | 20 | 785.0 | 0.835 | 51.9 | 2.726 | 6.00 |
| matched | **DDPM** | 100 | **310.3** | **0.891** | **68.7** | **2.995** | 29.93 |
| matched | DDIM | 50 | 497.6 | 0.859 | 60.2 | 2.867 | 14.98 |
| matched | DDIM | 20 | 501.2 | 0.857 | 60.0 | 2.869 | 5.95 |
| — | real test images | — | 5.33* | 0.989 | 97.0 | 3.318 | — |

\*FD of 5,000 real training images vs the test set: the floor for 5,000 samples. Uniform class entropy = 3.32 bits. SciPy warned that the feature covariance is singular (some ReLU features are always zero), so FD values are approximate and only comparable within this notebook.

Predicted-digit shares that stand out (matched prior; real ≈ 10% each): 8 → 25% (DDPM) / 31% (DDIM), 3 → 17–18%, 1 → ≈1%, 0 → ≈3%, 6 and 7 → ≈5%.

## 8. Agreement Between Samplers (same 5,000 starting noises)

| Prior | Pair | Mean pixel RMSE ([−1, 1]) | Same predicted digit (%) |
|---|---|---|---|
| standard | DDIM-50 vs DDIM-20 | 0.018 | 98.4 |
| standard | DDPM vs DDIM-50 | 0.569 | 48.1 |
| standard | DDPM vs DDIM-20 | 0.562 | 48.6 |
| matched | DDIM-50 vs DDIM-20 | **0.012** | **98.1** |
| matched | DDPM vs DDIM-50 | 0.362 | 52.8 |
| matched | DDPM vs DDIM-20 | 0.360 | 53.2 |

Two unrelated samples with the matched-prior digit mix would agree ≈15% of the time.

## 9. Ablation — Steps, η and Clipping (FD ↓ / % conf > 0.9)

| Prior | η | 100 steps | 50 | 20 | 10 | 5 |
|---|---|---|---|---|---|---|
| matched | 0 (DDIM) | 496.4 / 60.3 | 497.6 / 60.2 | 501.2 / 60.0 | 510.3 / 59.4 | 531.4 / 58.1 |
| matched | 1 (DDPM-style) | **310.2** / 68.7 | 317.9 / 67.8 | 329.7 / 68.2 | 348.0 / 66.2 | 406.6 / 63.5 |
| standard | 0 (DDIM) | 796.6 / 52.6 | 793.5 / 52.2 | 785.0 / 51.9 | 770.6 / 51.7 | 743.9 / 50.7 |
| standard | 1 (DDPM-style) | 656.3 / 59.5 | 662.7 / 60.3 | 659.3 / 59.0 | 643.1 / 58.5 | 625.3 / 54.7 |

Time per 1,000 images: 29.9 / 14.9 / 5.95 / 2.98 / 1.49 s for 100 / 50 / 20 / 10 / 5 steps (same for both η).

| Clipping x̂₀ (matched prior) | clipped | not clipped |
|---|---|---|
| DDPM, 100 steps | 310.2 | 309.8 |
| DDIM, 20 steps | 501.2 | 500.8 |

## 10. DDIM Interpolation — generated 9 (CLS_A) → generated 1 (CLS_B), DDIM-50, slerp in z

| w | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| predicted digit | 9 | 9 | 9 | 9 | 9 | 2 | 2 | 4 | 2 | 2 | 1 |

## Summary

DDPM with 100 steps and the matched prior gives the best samples (FD 310, 68.7% confident). DDIM is 2× / 5× faster with 50 / 20 steps, but it produces scratchier digits (FD ≈ 500), and its output barely depends on the number of steps (98% same digit for DDIM-50 vs DDIM-20). The stochastic sampler on a 20-step strided schedule nearly matches DDPM-100 (FD 330) at DDIM-20's cost. With T = 100, ᾱ_T = 0.36, so the choice of starting distribution affects the results more than the choice of sampler: N(0, I) roughly doubles FD for DDPM. Single seed, so small differences should not be over-read.
