# HW9 — Latent Diffusion with Classifier-Free Guidance on FashionMNIST

**DATA 266 · Kruthika Virupakshappa**

**Personal parameters:** SID4 = 3019 · SEED = 3019 · SLICE = 19 · CLS_A = 9 (Ankle boot) · CLS_B = 4 (Coat) (HP_ID = 1 not used)

---

> I built a small version of **Stable Diffusion** from its parts. A pretrained VAE compresses each FashionMNIST image
> into a 4×16×16 latent, 48× fewer numbers than the 3×128×128 image. I trained a class-conditional U-Net (11.3 M
> parameters) to remove noise from those latents. At generation time I used **classifier-free guidance** to steer it
> toward a requested class. With guidance scale w = 3, all 1,000 evaluation samples were classified as the class I
> asked for. The guidance sweep showed the classic trade-off: more guidance means more class fidelity but less
> diversity. Overall sample quality (Fréchet distance) was best at w = 1, not at w = 3.

The required 64-image grid is in [`outputs/cfg_grid_w3.png`](outputs/cfg_grid_w3.png).

---

## 1. Why latent diffusion? (the problem)

**Diffusion models** generate images by learning to reverse a gradual noising process. They give excellent quality,
but sampling is **slow**. The network runs once per denoising step, often 1000 times per image. If it works directly
on pixels, every one of those passes processes the full image.

**Most pixels carry little meaning.** A large share of an image's bits are imperceptible high-frequency detail. Latent
diffusion (Rombach et al., 2022, the paper behind Stable Diffusion) splits the work in two:

| Stage | Model | Job | Trained when |
|---|---|---|---|
| **Perceptual compression** | Autoencoder (VAE) | Throw away imperceptible detail; map image ↔ small latent | Once, then frozen |
| **Semantic generation** | Diffusion U-Net | Learn the distribution of *latents* | Per task (this homework) |

The diffusion model then works in a space that is about 48× smaller here (64× for SD at 512×512), so training and
sampling are much cheaper. The decoder runs **only once**, at the end.

---

## 2. The pipeline, with shapes

```
TRAINING
FashionMNIST 28×28 gray
  └─ resize 128×128, copy to 3 channels, scale to [-1, 1]          x  : [B, 3, 128, 128]
      └─ VAE encoder (frozen) → μ, σ ; z = μ + σ·ξ ; z₀ = 0.18215·z  z₀ : [B, 4, 16, 16]
          └─ pick t ~ U{1..1000}, ε ~ N(0, I)
              z_t = √ᾱ_t · z₀ + √(1−ᾱ_t) · ε                        z_t: [B, 4, 16, 16]
              y   = class label, replaced by "null" (10) with p = 0.1
              loss = ‖ ε − U-Net(z_t, t, y) ‖²

SAMPLING
z_T ~ N(0, I) [64, 4, 16, 16],  y = 0,1,…,9,0,1,…
for t = 1000 … 1:
    ε̂ = (1 + w)·U-Net(z_t, t, y) − w·U-Net(z_t, t, ∅)      ← classifier-free guidance, w = 3
    z_{t-1} = DDPM update(z_t, ε̂)
image = VAE decoder(z₀ / 0.18215)  →  [64, 3, 128, 128]
```

**Why 128×128?** The SD VAE downsamples by 8. A 64×64 image gives an 8×8 latent, so the "self-attention at 16×16"
the assignment requires could not exist. 128×128 gives 16×16.

---

## 3. Concepts, one by one

Each concept follows the same pattern: **what it is → why it is used → what it looked like in this project.**

### 3.1 VAE (Variational Autoencoder) and the latent space
- **What:** an encoder maps an image to a Gaussian *distribution* $q(z \mid x) = \mathcal{N}(\mu, \sigma^2)$ over latents.
  A decoder maps latents back to images. It is trained with reconstruction loss plus a KL term that keeps latents
  close to $\mathcal{N}(0, I)$. SD's VAE also uses perceptual and adversarial losses, so reconstructions stay sharp.
- **Why a VAE and not a plain autoencoder:** the KL term keeps the latent space smooth and bounded. A diffusion
  model needs a well-behaved space to model.
- **Here:** `sd-vae-ft-mse` (83.7 M parameters, frozen) reconstructs FashionMNIST almost perfectly: PSNR 38.7 dB,
  MSE 0.00015 in [0, 1]. Against the original 28×28 images the MSE is 0.00285, but 0.00256 of that comes from the
  resize round trip alone. **Takeaway: the VAE was not the bottleneck. Any quality gap comes from the diffusion
  model.**

### 3.2 The latent scaling factor s = 0.18215
- **What:** latents are multiplied by s before diffusion and divided by s before decoding.
- **Why:** the diffusion process assumes data with roughly unit variance, because its endpoint is
  $\mathcal{N}(0, I)$. Raw SD latents have std ≈ 5, and s was calibrated by Stable Diffusion's authors on natural
  images to fix that.
- **Here:** FashionMNIST (mostly black background) gave scaled latents with **std 1.27, not 1**, and channel means
  between −1.25 and +0.64. It still works, but the effective signal-to-noise ratio is about 1.6× higher than the
  schedule assumes. *Interview point:* this is why SDXL and SD3 ship different scaling factors (and shift terms) for
  different VAEs. The factor depends on the data and the autoencoder.

### 3.3 Forward diffusion (the noising process)
- **What:** add a little Gaussian noise at each of T steps, using a schedule $\beta_t$. The closed form lets you jump
  straight to any t:
  $$z_t = \sqrt{\bar\alpha_t}\,z_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\quad \bar\alpha_t = \prod_{s \le t}(1-\beta_s)$$
- **Why the closed form matters:** training can pick a random t for every example, with no need to simulate the chain.
- **Here:** T = 1000, β linear from 1e-4 to 0.02. ᾱ goes from 0.9999 to 0.00004, so z_1000 is essentially pure
  noise. Decoded, the item is still visible at t = 200 and gone by t = 500. Decoded latent noise looks like **blobby
  textures, not pixel grain**, because each latent position corresponds to an 8×8 pixel patch.

### 3.4 Why the network predicts the noise ε
- **What:** the loss is $\lVert \epsilon - \epsilon_\theta(z_t, t) \rVert^2$. The network is not asked for the clean image.
- **Why:**
  1. It is equivalent to **denoising score matching**: $\epsilon_\theta \approx -\sqrt{1-\bar\alpha_t}\,\nabla_z \log p(z_t)$, so the network learns the score.
  2. The target always has unit variance, at every t, which makes the loss well scaled.
  3. Ho et al. (DDPM, 2020) found that this simple loss gives better samples than the full variational bound.
- **Here:** the test loss fell from 1.0 to 0.096. It is about 1.0 at t = 1, where a tiny noise is hard to separate
  from fine detail, and about 0.001 at t ≥ 900, where z_t is almost entirely ε.

### 3.5 The U-Net denoiser and its parts

| Part | What it does | Why it is there |
|---|---|---|
| **Encoder–decoder with skip connections** | Downsample 16→8→4, then upsample back, concatenating encoder features | Deep layers capture global shape; skips carry fine detail directly to the output |
| **Channel multipliers (1, 2, 4)** | 64 → 128 → 256 channels as resolution halves | Keep capacity as spatial size shrinks |
| **Sinusoidal time embedding + MLP** | Encodes t as sin/cos at many frequencies, then an MLP | One network handles all 1000 noise levels; it needs to know which one it is denoising |
| **Residual blocks** | output = F(x) + x | Stable gradients in a deep network |
| **GroupNorm** (not BatchNorm) | Normalizes over channel groups within each sample | Independent of batch size and of the random mix of timesteps in a batch |
| **SiLU** activation | x · sigmoid(x) | Smooth, works better than ReLU in diffusion U-Nets |
| **Self-attention at 16×16 and bottleneck** | Every position attends to every other | Convolutions are local; attention gives global consistency (e.g., sleeves match). Used only at low resolution because its cost is O(N²): 256 tokens at 16×16 vs 16,384 at 128×128 pixels |

Model size: **11.29 M parameters**.

### 3.6 Conditioning: how the label gets in
- **Here:** `nn.Embedding(11, 256)`, with 10 classes plus a **null** label, **added to the time embedding**. The sum
  then shifts the features of every residual block.
- **Stable Diffusion uses cross-attention instead.** Image positions are queries; keys and values come from the
  77 CLIP text tokens. This lets different words affect different image regions.
- **Why not cross-attention here (a good interview point):** with a *single* label token, softmax over one key is
  always 1. Cross-attention then outputs the same vector at every position, which is just a learned per-class bias,
  the same thing the additive embedding already provides. Cross-attention pays off only with a *sequence* of
  conditioning tokens.

### 3.7 Classifier-free guidance (CFG), the key concept
- **The problem:** a conditional model often produces samples that only loosely match the condition.
- **Older fix, classifier guidance:** train a separate classifier on *noisy* images and add its gradient during
  sampling. It needs an extra model, and the classifier must work at every noise level.
- **CFG (Ho & Salimans, 2022):** train **one** model both conditionally and unconditionally, by dropping the label
  10% of the time. At sampling time, extrapolate away from the unconditional prediction:
  $$\hat\epsilon = (1+w)\,\epsilon_\text{cond} - w\,\epsilon_\text{uncond} = \epsilon_\text{cond} + w\,(\epsilon_\text{cond} - \epsilon_\text{uncond})$$
- **Why it works (the score view):** by Bayes, $\nabla \log p(z \mid y) = \nabla \log p(z) + \nabla \log p(y \mid z)$. The difference
  $\epsilon_\text{cond} - \epsilon_\text{uncond}$ is proportional to $-\nabla \log p(y \mid z)$, the gradient of an **implicit classifier**.
  Scaling it by $(1+w)$ samples from roughly $p(z)\,p(y \mid z)^{1+w}$, a distribution sharpened toward images that are
  unmistakably class y.
- **The cost:** two U-Net passes per step. Here that was 61 s per 1,000 images instead of 32 s.
- **Convention trap:** this assignment's w = 3 equals `guidance_scale = 4` in Hugging Face diffusers, which uses
  $\epsilon_u + s(\epsilon_c - \epsilon_u)$. SD's default 7.5 is in that convention.

### 3.8 Sampling (DDPM) and EMA
- **DDPM ancestral sampling:** each step computes the mean from ε̂ and adds fresh noise with variance
  $\tilde\beta_t$, the posterior variance. 1000 steps here. DDIM (HW8) can skip steps deterministically.
- **EMA weights:** samples use an exponential moving average of the weights (decay 0.999). It smooths out
  step-to-step optimizer noise and is standard in diffusion training.

### 3.9 How the samples were evaluated
- **Label accuracy:** a separately trained FashionMNIST CNN (92.0% test accuracy) checks whether each sample looks
  like the class requested.
- **Fréchet distance (FD):** the FID formula, using that CNN's features instead of Inception-v3. It compares the
  mean and covariance of real vs generated features, so it penalizes both wrong content and missing variety.
- **Within-class spread:** the average feature distance between samples of the same class. This is the diversity
  measure.
- **Reference rows:** real images and VAE reconstructions give the best achievable values.

---

## 4. Results and what they mean

| Samples (1,000 each) | Label acc. ↑ | % confident | FD ↓ | Within-class spread | s / 1000 imgs |
|---|---|---|---|---|---|
| *real images* | 92.2 | 73.9 | 42.5 | 22.0 | — |
| *VAE reconstructions* | 91.9 | 73.8 | 49.0 | 21.9 | — |
| w = 0 (no guidance) | 84.4 | 65.1 | 102.9 | 19.9 | 32 |
| w = 1 | 97.5 | 86.6 | **72.9** | 17.3 | 61 |
| **w = 3 (assignment)** | **100.0** | 96.8 | 80.9 | 15.9 | 61 |
| w = 5 | 100.0 | 98.6 | 94.1 | 15.5 | 61 |
| unconditional | — | 51.1 | 165.8 | — | 32 |

*Single run on a Colab A100, seed 3019. FD uses a small FashionMNIST CNN, so values are only comparable within
this table.*

**Five findings:**
1. **CFG trades diversity for fidelity.** Accuracy rises 84 → 97.5 → 100% while diversity falls 19.9 → 17.3 → 15.9.
   At w = 3 the samples are *more* recognizable than real images (100% vs 92.2%). They have become prototypes, and
   the sneakers, for example, are nearly all the same side view.
2. **Best overall quality is at w = 1, not w = 3.** FD is lowest at w = 1 (72.9) and rises again at w = 3 and w = 5
   as variety is lost. This is why real systems tune w.
3. **Guidance fixes the confusable classes.** Without it, Shirt is right only 55% of the time and Coat 65%. With
   w = 3, both reach 100%.
4. **The label matters most at high noise.** On average it lowers the noise-prediction loss by only 0.8%, but by
   about 21% at t ≈ 700–750. That is where the reverse process decides the item's layout. Later steps only refine
   details.
5. **The unconditional model is weak** (FD 166, uneven class mix), because the null label was seen in only 10% of
   examples. CFG still works because it only uses the *difference* ε_cond − ε_uncond.

**Training:** 50 epochs, 23,450 updates, 17.3 min on an A100. Final test loss 0.0958 with labels and 0.0966 with the
null label. It was still improving at epoch 50, because LR 2e-5 is small.

---

## 5. Short answers

**Q: What is the difference between a diffusion model and a latent diffusion model?**
The same algorithm, run in a VAE's compressed latent space instead of pixel space. Training and sampling are far
cheaper, and quality stays close to pixel space because the VAE keeps the perceptually important content.

**Q: Why not just use a GAN?**
GANs sample in one step but are unstable to train and prone to mode collapse. Diffusion trains with a simple,
stable regression loss and covers the data distribution better. The price is slower sampling.

**Q: Why does the model predict noise instead of the image?**
The noise target has unit variance at every timestep, and predicting it is equivalent to learning the score
∇ log p. It also gave better samples than the alternatives in the DDPM paper.

**Q: What does the timestep embedding do?**
It tells the single shared network how noisy its input is. Removing noise at t = 900 is a very different job from
t = 10.

**Q: Why GroupNorm instead of BatchNorm?**
Each batch mixes very different noise levels and is often small, so batch statistics are unreliable. GroupNorm
normalizes each sample on its own.

**Q: Why put attention only at low resolution?**
Attention is quadratic in the number of positions. 16×16 is 256 tokens, which is cheap. Full resolution would be
too expensive, and convolutions already handle local detail.

**Q: Explain classifier-free guidance in one sentence.**
Train one model with and without the condition, then push each denoising step further in the direction where the
conditional prediction differs from the unconditional one.

**Q: What happens if w is too high?**
Samples become over-saturated, less diverse and stereotyped, and eventually show artifacts. Here FD got worse
beyond w = 1 even though class accuracy kept rising.

**Q: Why drop labels during training?**
So the same network learns the unconditional prediction that CFG needs. Without dropout there is no ε_uncond.

**Q: What is the VAE scaling factor for?**
It brings latents to roughly unit variance, which is what the noise schedule assumes. It depends on the data. Here
it gave std 1.27 instead of 1.

**Q: How would you make this text-to-image (real Stable Diffusion)?**
Replace the label embedding with a text encoder (CLIP), and add cross-attention layers so image features attend to
the text tokens. For CFG, use the empty prompt as the null condition.

**Q: How would you speed up sampling?**
Use DDIM or DPM-Solver (20–50 steps instead of 1000), distillation (consistency models, few-step samplers), or a
smaller latent.

**Q: How do you evaluate generative models?**
FID for overall realism and diversity, a classifier or CLIP score for condition fidelity, a diversity measure, and
looking at samples. No single number is enough, as finding 2 shows.

---

## 6. Design decisions and trade-offs 

| Decision | Why | Trade-off |
|---|---|---|
| Resize 28 → 128 | Needed a 16×16 latent for the required attention level | The VAE spends capacity on interpolated pixels; the resize adds most of the reconstruction error |
| Cache VAE latents once | The VAE is frozen, so re-encoding every epoch is wasted work (70k images encoded in 76 s, once) | Uses about 0.5 GB of GPU memory |
| Additive label conditioning | Matches the spec; equivalent to single-token cross-attention | Would not scale to text prompts |
| Per-sample label dropout | What the CFG paper does (the demo dropped whole batches) | — |
| Batch 128 (spec fixes only LR and epochs) | 23k updates instead of 3k with batch 1000 at LR 2e-5 | Longer epochs |
| EMA, dropout, grad clipping, bf16 | Standard DDPM training practice | — |
| Classifier-based FD instead of FID | Inception features fit 28×28 grayscale poorly | Only comparable within this project |

**What I would try next:** a data-specific scaling factor (≈0.144) or per-channel normalization, longer training or
a higher LR, a cosine noise schedule, and DDIM to cut sampling to about 50 steps.

---

## Files

| File | Contents |
|---|---|
| `Virupakshappa_Kruthika_HW9.ipynb` | Executed notebook: code, outputs and the Discussion |
| `METRICS.md` | All configuration values and numeric results |
| `RUN_LOG.txt` | Cell-by-cell stdout/stderr of the run, generated from the notebook |
| `AI_USE.md` | How an AI assistant was used |
| `outputs/` | 14 figures and `metrics.json` |

**Key figures:**
- [64-sample grid, w = 3](outputs/cfg_grid_w3.png)
- [same noise, different w](outputs/guidance_comparison.png)
- [guidance sweep](outputs/guidance_sweep.png)
- [forward diffusion](outputs/forward_diffusion.png)
- [reverse trajectory](outputs/reverse_trajectory.png)
- [VAE reconstruction](outputs/vae_reconstruction.png)

**Reproduce:** open the notebook in Colab with a GPU and run all cells (about 30 min on an A100). The checkpoint
`ldm_cfg_fashionmnist.pt` (about 90 MB) is kept out of git. With it in `./outputs/` and `LOAD_CHECKPOINT = True`,
training is skipped.
