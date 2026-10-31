# METRICS — Homework 9: Latent Diffusion with Classifier-Free Guidance on FashionMNIST


## 0. Personal Parameters

| Parameter | Value | Used in HW9 |
|---|---|---|
| SID4 | 3019 | — |
| SEED | 3019 | Python `random`, NumPy, PyTorch seeds; generator seeds for latent draws, training shuffles, test-loss draws, starting noise and sampler noise |
| SLICE | 19 | Test image `test[19]` (a T-shirt/top), first in the reconstruction and forward-diffusion figures |
| HP_ID | 1 | Not used. The assignment waives the second hyperparameter configuration |
| CLS_A / CLS_B | 9 (Ankle boot) / 4 (Coat) | Extra rows of the forward-diffusion figure; CLS_A also in the latent-channel figure |

## 1. Environment

| Item | Value |
|---|---|
| Platform | Google Colab |
| GPU | NVIDIA A100-SXM4-80GB (CUDA). U-Net training bf16 autocast; VAE, test losses, sampling and evaluation fp32 (TF32) |
| PyTorch / torchvision / diffusers | 2.11.0+cu130 / 0.26.0+cu130 / 0.42.1 |

## 2. Data (FashionMNIST, 28×28 grayscale, 10 classes)

| Split | Size | Used for |
|---|---|---|
| train | 60,000 | Training the U-Net (as cached latents) and the evaluation classifier; 1,000 images (100 per class) as the real/VAE reference sets |
| test | 10,000 | Reconstruction MSE, per-epoch test loss, loss by timestep, reference features for the Fréchet distance |

VAE input: bicubic resize to 128×128, clamped to [0, 1], scaled to [−1, 1], gray copied to 3 channels.

## 3. Configuration

| Item | Value |
|---|---|
| VAE | `stabilityai/sd-vae-ft-mse`, frozen, 83.7 M parameters |
| Latent | 4 × 16 × 16 (1,024 values vs 49,152 in the image: 48× compression) |
| Latent scaling factor s | 0.18215; z₀ = s · (μ + σ ⊙ ξ), decoded with D(z₀ / s) |
| Latent cache | posterior μ and σ of all 70,000 images, encoded once in 76 s; a fresh z₀ is drawn for every batch |
| Diffusion steps T | 1000 |
| β schedule | linear, 0.0001 → 0.02 |
| U-Net | 16×16 (64 ch) → 8×8 (128) → 4×4 (256), two residual blocks per level, mirrored decoder with skip connections; stride-2 conv downsampling, nearest + conv upsampling |
| Residual block | GroupNorm(32) → SiLU → Conv3×3 → + embedding projection → GroupNorm → SiLU → Dropout(0.1) → Conv3×3, plus 1×1 skip when channels change |
| Self-attention | 4 heads, GroupNorm, residual; at 16×16 (encoder and decoder) and in the 4×4 bottleneck |
| Time embedding | sinusoidal (64) → Linear → SiLU → Linear, 256-d |
| Label embedding | `nn.Embedding(11, 256)` (classes 0–9 + null = 10), added to the time embedding |
| Parameters | 11.29 M |
| Label dropout | per sample, p = 0.1 (measured: 0.1013 of one pass over the training labels) |
| Loss | MSE(ε, ε_θ(z_t, t, y)), t ~ Uniform{1..T} |
| Epochs / batch size / updates | 50 / 128 / 23,450 |
| Optimizer | Adam, lr 2e-5, gradient clipping 1.0 |
| EMA of weights | decay 0.999 (all samples and test losses use the EMA weights) |
| Sampler | DDPM ancestral, 1000 steps, σ_t² = β̃_t, no clipping of ẑ₀ |
| Guidance | ε̂ = (1 + w)·ε_cond − w·ε_uncond, w = 3 (= `guidance_scale` 4 in diffusers' convention) |
| Training time (A100) | 17.3 min (≈ 20.7 s / epoch) |

Evaluation CNN (trained on real 28×28 images only): 2×Conv(32)–Pool–2×Conv(64)–Pool–FC(128)–FC(10), BatchNorm, 5 epochs, Adam 1e-3. **Test accuracy 0.9198.** The Fréchet distance uses its 128-d penultimate features. Generated and reconstructed images are converted to gray and resized 128 → 28 (antialiased) before classification.

## 4. VAE Reconstruction (10,000 test images)

| Measure | Value |
|---|---|
| MSE, RGB, [−1, 1], vs 128×128 VAE input | 0.00062 |
| MSE, gray, [0, 1], vs 128×128 VAE input | 0.00015 |
| PSNR, gray, 128×128 | 38.67 dB |
| MSE, gray, [0, 1], 28×28 vs original image | 0.00285 |
| MSE of the resize round trip 28 → 128 → 28 alone (no VAE) | 0.00256 |

| Class | Mean MSE (gray, 128×128) | Max |
|---|---|---|
| T-shirt/top | 0.00014 | 0.00076 |
| Trouser | 0.00012 | 0.00066 |
| Pullover | 0.00016 | 0.00110 |
| Dress | 0.00015 | 0.00138 |
| Coat | 0.00015 | 0.00062 |
| Sandal | 0.00018 | 0.00087 |
| Shirt | 0.00018 | 0.00139 |
| Sneaker | 0.00013 | 0.00040 |
| Bag | 0.00016 | 0.00088 |
| Ankle boot | 0.00014 | 0.00051 |

## 5. Latent Statistics (scaled latents z₀ = s·z, training set)

| | Mean | Std | Min | Max |
|---|---|---|---|---|
| overall | −0.037 | 1.269 | — | — |
| channel 0 | −0.111 | 1.158 | −3.264 | 6.011 |
| channel 1 | −1.253 | 1.381 | −4.237 | 4.560 |
| channel 2 | 0.641 | 0.605 | −4.382 | 2.475 |
| channel 3 | 0.574 | 0.713 | −2.336 | 3.034 |

Unscaled latent std 6.965; a factor of 0.1436 would give unit variance. Mean posterior σ (unscaled) 0.0006 vs mean |μ| 5.73, so sampling from the posterior barely differs from using its mean.

## 6. Forward Process

| t | 1 | 200 | 500 | 800 | 1000 |
|---|---|---|---|---|---|
| ᾱ_t | 0.99990 | 0.65904 | 0.07859 | 0.00153 | 0.00004 |
| √ᾱ_t (signal coef.) | 0.9999 | 0.8118 | 0.2803 | 0.0391 | 0.0064 |
| SNR ᾱ_t / (1−ᾱ_t) | 9997 | 1.933 | 0.0853 | 0.0015 | 0.0000 |
| SNR × latent variance (1.269²) | 16091 | 3.111 | 0.1373 | 0.0025 | 0.0001 |
| std of z_t (SLICE image; t = 0 is z₀) | 1.217 (t = 0) | 1.137 | 0.998 | 0.980 | 0.980 |

## 7. Training

| Epoch | Train loss | Test loss, EMA, true labels | Test loss, EMA, null label | Elapsed (s) |
|---|---|---|---|---|
| 0 (untrained) | — | 1.0000 | 1.0000 | — |
| 1 | 0.6864 | 0.8995 | 0.8998 | 22 |
| 5 | 0.1377 | 0.1742 | 0.1754 | 104 |
| 10 | 0.1214 | 0.1173 | 0.1186 | 207 |
| 20 | 0.1106 | 0.1061 | 0.1072 | 411 |
| 30 | 0.1051 | 0.1012 | 0.1022 | 618 |
| 40 | 0.1028 | 0.0981 | 0.0990 | 827 |
| 50 | **0.0993** | **0.0958** | **0.0966** | 1036 |

Test loss uses a fixed draw of z₀, t and ε over the 10,000 test latents. Best test loss at epoch 50, still decreasing. All 50 epochs are in `RUN_LOG.txt`.

**Test loss by timestep (EMA model, 10,000 test latents):**

| t | 1 | 51 | 201 | 401 | 601 | 701 | 801 | 901 | 1000 |
|---|---|---|---|---|---|---|---|---|---|
| true label | 0.9553 | 0.4742 | 0.1539 | 0.0417 | 0.00885 | 0.00358 | 0.00159 | 0.00107 | 0.00103 |
| null label | 0.9562 | 0.4756 | 0.1550 | 0.0427 | 0.01005 | 0.00454 | 0.00193 | 0.00113 | 0.00101 |
| label's reduction | 0.1% | 0.3% | 0.7% | 2.2% | 11.9% | 21.1% | 17.5% | 5.7% | −2.4% |

## 8. Sampling and Guidance Comparison

Same starting noise and step noise for every guidance setting (seed 3019 + 6); 100 samples per class per row.

| Set | n | Label acc. (%) ↑ | % conf > 0.9 | FD ↓ | Within-class spread | s / 1000 imgs |
|---|---|---|---|---|---|---|
| real (train, 1k) | 1000 | 92.2 | 73.9 | 42.46* | 22.03 | — |
| VAE recon (train, 1k) | 1000 | 91.9 | 73.8 | 49.01 | 21.87 | — |
| LDM, w = 0 | 1000 | 84.4 | 65.1 | 102.87 | 19.89 | 32.14 |
| LDM, w = 1 | 1000 | 97.5 | 86.6 | **72.92** | 17.29 | 60.93 |
| **LDM, w = 3** | 1000 | **100.0** | 96.8 | 80.91 | 15.88 | 61.00 |
| LDM, w = 5 | 1000 | 100.0 | 98.6 | 94.11 | 15.51 | 61.14 |
| LDM, unconditional | 1000 | — | 51.1 | 165.84 | — | 32.11 |

\*FD of 1,000 real training images vs the test set: the floor for 1,000 samples. Within-class spread is the mean pairwise distance between classifier features of samples of the same class. SciPy warned that the feature covariance is singular, so FD values are approximate and only comparable within this table.

**Label accuracy by class (%) and the class mix of unconditional samples:**

| Class | w = 0 | w = 1 | w = 3 | w = 5 | uncond: % of samples |
|---|---|---|---|---|---|
| T-shirt/top | 84 | 100 | 100 | 100 | 8.6 |
| Trouser | 99 | 100 | 100 | 100 | 7.0 |
| Pullover | 93 | 100 | 100 | 100 | 17.2 |
| Dress | 90 | 100 | 100 | 100 | 12.4 |
| Coat | 65 | 93 | 100 | 100 | 7.1 |
| Sandal | 84 | 100 | 100 | 100 | 6.6 |
| Shirt | 55 | 83 | 100 | 100 | 7.1 |
| Sneaker | 79 | 99 | 100 | 100 | 8.0 |
| Bag | 96 | 100 | 100 | 100 | 9.8 |
| Ankle boot | 99 | 100 | 100 | 100 | 16.2 |

**Required 64-image grid (w = 3, labels 0–9 repeated):** sampled in 10.2 s; final latent std 1.267 (real latents 1.269); `outputs/cfg_grid_w3.png`.

## Summary

The frozen SD VAE reconstructs FashionMNIST almost perfectly (PSNR 38.7 dB; it adds ≈0.0003 MSE to the resize round trip), so all remaining error comes from the diffusion model. The latent U-Net trained to a test noise-prediction loss of 0.0958 in 17.3 min and was still improving. With CFG at w = 3, all 1,000 evaluation samples are classified as their target class (real images: 92.2%), but within-class diversity falls from 19.9 (w = 0) to 15.9 (real: 22.0). The Fréchet distance is lowest at w = 1 (72.9 vs 80.9 at w = 3). The unconditional model, trained on only 10% of examples, is the weakest (FD 166). The standard scaling factor gives latent std 1.27 on this data, not 1. Single seed, so small differences should not be over-read.
