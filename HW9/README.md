# HW9 — Latent Diffusion with Classifier-Free Guidance on FashionMNIST

**DATA 266 · Kruthika Virupakshappa**

A Latent Diffusion Model (LDM) in the style of Stable Diffusion. FashionMNIST images are compressed by the pretrained, frozen Stable Diffusion VAE (`stabilityai/sd-vae-ft-mse`) into 4×16×16 latents. A class-conditional U-Net (11.29 M parameters) is trained from scratch to predict the noise in those latents, and samples are generated with classifier-free guidance. The notebook covers:

- **1. VAE compression:** encode, scale by s = 0.18215, decode, and measure the reconstruction MSE; latent statistics.
- **2. Forward diffusion in latent space:** T = 1000, β linear from 10⁻⁴ to 0.02; decoded noisy latents at t = 0, 200, 500, 800, 1000.
- **3. U-Net:** base 64 channels, multipliers (1, 2, 4); sinusoidal time embedding + MLP; residual blocks with GroupNorm + SiLU; self-attention at 16×16 and in the bottleneck; label embedding with 10 classes + null, added to the time embedding.
- **4. Training:** 50 epochs, LR 2·10⁻⁵, noise prediction, labels dropped with p = 0.1.
- **5. Sampling:** ε = (1 + w)·ε_cond − w·ε_uncond with w = 3, the required 64-image grid, and a guidance-scale comparison scored with a FashionMNIST classifier.

**Personal parameters:** SID4 = 3019 · SEED = 3019 · SLICE = 19 · CLS_A = 9 (Ankle boot) · CLS_B = 4 (Coat) (HP_ID = 1 not used)

**Design choices not fixed by the assignment:**
- **Images are resized to 128×128** so that the latent is 16×16. The demo's 64×64 input would give 8×8 latents, and the required self-attention at 16×16 would not exist.
- **Label conditioning is additive, not cross-attention.** The detailed specification asks for label embeddings combined with the time embedding. With a single label token, cross-attention reduces to a constant bias, so it would add nothing. This is explained in part 3 of the notebook.
- **Training details:** batch size 128, EMA weights (0.999), dropout 0.1, gradient clipping 1.0, bf16 autocast.

## Results at a glance

The required 64-sample grid (w = 3, labels 0–9 repeated) is in [`outputs/cfg_grid_w3.png`](outputs/cfg_grid_w3.png).

| | VAE reconstruction (test set) |
|---|---|
| MSE, RGB [−1, 1], vs 128×128 VAE input | 0.00062 |
| MSE, gray [0, 1], vs 128×128 VAE input (PSNR) | 0.00015 (38.7 dB) |
| MSE, gray [0, 1], vs original 28×28 image | 0.00285 (resize alone: 0.00256) |

| Samples (1,000 each) | Label accuracy ↑ | % confident (> 0.9) | Fréchet distance ↓ | Within-class spread | s / 1000 images (A100) |
|---|---|---|---|---|---|
| *real images* | 92.2 | 73.9 | 42.5 | 22.0 | — |
| *VAE reconstructions* | 91.9 | 73.8 | 49.0 | 21.9 | — |
| w = 0 | 84.4 | 65.1 | 102.9 | 19.9 | 32 |
| w = 1 | 97.5 | 86.6 | **72.9** | 17.3 | 61 |
| **w = 3 (assignment)** | **100.0** | 96.8 | 80.9 | 15.9 | 61 |
| w = 5 | 100.0 | 98.6 | 94.1 | 15.5 | 61 |
| unconditional | — | 51.1 | 165.8 | — | 32 |

*Single run on a Colab NVIDIA A100-SXM4-80GB, seed 3019. Label accuracy and the Fréchet distance use a small FashionMNIST CNN (92.0% test accuracy), not Inception-v3, so the values are only comparable within this table.*

- **The VAE is almost lossless here.** It adds only ≈0.0003 MSE on top of the 28 → 128 → 28 resize. Its reconstructions score nearly like real images.
- **Training:** 17.3 min, 23,450 updates. Final train loss 0.0993; EMA test loss 0.0958 with labels and 0.0966 with the null label. The loss was still falling slowly at epoch 50.
- **CFG trades diversity for class fidelity.** At w = 3 every sample is classified as its target class, more often than for real images. Within-class diversity falls, however, and the Fréchet distance is lowest at w = 1, not at w = 3.
- **The label matters most at high noise.** It lowers the test loss by only 0.8% on average, but by about 21% at t ≈ 700–750, where the reverse process sets the item's layout.
- **The unconditional model is the weakest** (FD 166, uneven class mix). The null label was seen in only 10% of training examples.
- **s = 0.18215 gives latent std 1.27, not 1,** on these mostly black images.

## Files

| File | Contents |
|---|---|
| `Virupakshappa_Kruthika_HW9.ipynb` | Executed notebook, with code, outputs and the Discussion |
| `METRICS.md` | All configuration values and numeric results |
| `RUN_LOG.txt` | Cell-by-cell stdout/stderr of the run, generated from the notebook |
| `AI_USE.md` | How an AI assistant was used |
| `outputs/` | Figures (14 PNGs) and `metrics.json` |

The checkpoint `ldm_cfg_fashionmnist.pt` (U-Net and EMA weights, about 90 MB) is not tracked in git. To reproduce, open the notebook in Colab with a GPU runtime and run all cells. With the checkpoint in `./outputs/` and `LOAD_CHECKPOINT = True`, training is skipped.
