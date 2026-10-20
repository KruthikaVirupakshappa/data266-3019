# HW7 — GANs (theory) and AutoEncoders on FashionMNIST

**DATA 266 · Kruthika Virupakshappa**

This homework has two parts:

- **Parts 1–3 :** how a GAN works, what mode collapse is and how to reduce it, and three GAN variants (DCGAN, StyleGAN, CycleGAN).
- **Part 4 :** a Fully Connected AutoEncoder (FC-AE) and a Variational AutoEncoder (VAE) trained on FashionMNIST in PyTorch. Both use the same 784 → 512 → 256 → 16 encoder, a mirrored decoder, and the same training settings, so the only difference is the VAE's sampled bottleneck and KL term.

**Personal parameters:** SID4 = 3019 · SEED = 3019 · SLICE = 19 · HP_ID = 1 · CLS_A = 9 (Ankle boot) · CLS_B = 4 (Coat)

## Results at a glance

| Metric | FC-AE | VAE |
|---|---|---|
| Test MSE per pixel ↓ | **0.0098** | 0.0148 |
| Test PSNR (dB) ↑ | **21.2** | 19.2 |
| Classifier accuracy on reconstructions ↑ (real images: 0.898) | **0.837** | 0.797 |
| Linear-probe accuracy on 16-d codes ↑ | **0.805** | 0.770 |
| Active latent units (of 16) | 16 | 6 |
| Samples from N(0, I): Fréchet distance ↓ | 291.7 | **99.9** |
| Samples from N(0, I): IS-style score ↑ | 2.74 | **5.24** |

*Single run on a Colab Tesla T4, seed 3019. The Fréchet distance and IS-style score are computed with a FashionMNIST CNN, not Inception-v3.*

- **The FC-AE is the better compressor.** It has lower reconstruction error on every class and keeps the clothing type more often. The VAE's KL term (12.1 nats per image) and noisy training make its reconstructions blurrier.
- **The VAE is the better generator.** Its codes follow N(0, I), so random samples decode into recognizable clothing. The FC-AE's samples from N(0, I) are mostly faint shapes. Sampling the FC-AE from a Gaussian fitted to its own codes brings its Fréchet distance down to 102.6, close to the VAE.
- **The VAE switched off 10 of its 16 latent dimensions.** Their KL is about 0.001 nats, so the decoder ignores them.
- **Focus classes:** Ankle boot sits at about the average error. Coat has a low pixel error (0.0085 / 0.0134), but both models turn coats into generic long-sleeved tops and mix them with pullovers in the latent space.

