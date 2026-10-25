# HW8 — Mini Diffusion Model (DDPM → DDIM) on MNIST

**DATA 266 · Kruthika Virupakshappa**

A small U-Net (21 conv layers, ReLU, sinusoidal timestep embedding, 2.26 M parameters) is trained to predict the noise in noisy MNIST digits, using the assignment's configuration: T = 100, β linear from 0.0001 to 0.02, batch size 128, 50 epochs. The notebook covers:

- **(a)** closed-form forward diffusion, checked against the step-by-step chain, and visualized on one digit;
- **(b)** training, with the loss plotted per batch, per epoch and per timestep;
- **(c)** DDPM sampling (100 steps);
- **(d)** DDIM sampling (50 and 20 steps), compared with DDPM using images, timing and classifier-based metrics.

**Personal parameters:** SID4 = 3019 · SEED = 3019 · SLICE = 19 · CLS_A = 9 · CLS_B = 1 (HP_ID = 1 not used)

## Results at a glance (matched prior, 5,000 samples each)

| Sampler | NFE | Fréchet distance ↓ | % confident (> 0.9) ↑ | s / 1000 images (T4) |
|---|---|---|---|---|
| **DDPM** | 100 | **310** | **68.7** | 29.9 |
| DDIM, η = 0 | 50 | 498 | 60.2 | 15.0 |
| DDIM, η = 0 | 20 | 501 | 60.0 | 5.95 |
| *strided DDPM (DDIM η = 1), extra* | 20 | 330 | 68.2 | 5.95 |
| *real test images* | — | 5.3 | 97.0 | — |

*Single run on a Colab Tesla T4, seed 3019. The Fréchet distance uses the features of an MNIST CNN (99.27% test accuracy), not Inception-v3.*

- **The schedule never reaches pure noise.** With T = 100, ᾱ_T = 0.36, so x_T is still 0.60·x₀ + 0.80·ε. Starting the samplers from N(0, I), as Algorithm 2 does, gives frame-filling scribbles (FD 656 / 793 / 785). Starting from a Gaussian with the same per-pixel mean and variance as q(x_T), which is still pure noise, roughly halves FD for DDPM. All samplers are run from both starting distributions.
- **DDPM-100 gives the best samples.** DDIM is 2× (50 steps) or 5× (20 steps) faster, but its digits are thinner and scratchier.
- **DDIM is deterministic, and its step count barely matters here.** DDIM-50 and DDIM-20 give the same digit for 98.1% of starting noises (pixel RMSE 0.012), so DDIM-50 gains nothing over DDIM-20.
- **Checks:**
  - DDIM with η = 1 and 100 steps reproduces DDPM to 2·10⁻⁴.
  - DDIM with η = 0 gives identical outputs with different noise seeds.
- **Best quality per second** in this run: the stochastic sampler on a 20-step strided schedule (FD 330 at 6 s per 1,000 images).


