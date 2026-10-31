# AI_USE.md — Homework 9: Latent Diffusion with Classifier-Free Guidance on FashionMNIST

## 1. Which parts did you use an assistant for, and which did you write yourself?

**Used AI for:**
- Explaining the assignment before writing any code: the problem, the full data and model pipeline, what each required component does, the tensor shapes, and the ambiguities in the specification.
- Generating the notebook structure and code: VAE encoding and the latent cache, the reconstruction check, the noise schedule and forward process, the conditional U-Net with self-attention, label dropout, the training loop with EMA, the CFG sampler, the evaluation classifier and metrics, and the figures.

**Did myself:**
- Understood the assignment requirements and converted them into an implementation checklist before running the notebook.
- Made the design decision to resize FashionMNIST images to 128×128 so that the VAE produces 16×16 latent representations, satisfying the required attention resolution.
- Chose additive label conditioning because it matched the detailed U-Net specification, and documented the difference between that requirement and the broader mention of cross-attention.
- Ran the notebook from beginning to end and monitored the execution, training progress, checkpoint creation, sample generation, and evaluation outputs.
- Verified that the latent cache was created correctly and reused during diffusion training.
- Checked tensor shapes at the main stages, including the VAE input, latent representation, noisy latent, U-Net output, and decoded samples.
- Inspected the reconstruction images and generated sample grids rather than relying only on numerical metrics.
- Performed a requirement-by-requirement review of the assignment before execution.
- Identified that the original reconstruction MSE calculation compared against the resized VAE input instead of the original 28×28 FashionMNIST image.
- Documented the limitation that the implementation uses additive conditioning and explained why an additional cross-attention block was not included.

## 2. Give one specific thing it produced that was wrong — paste the wrong output

The first version of the reconstruction check did not measure what the assignment asks for. The assignment says to verify reconstruction "by passing scaled latents back through the decoder and measuring the mean squared error (MSE) relative to the original inputs". The generated cell compared the reconstruction only with the VAE input, which is the 128×128, 3-channel, resized copy of the image:

```
Each test image is encoded, a latent is sampled and scaled by $s$, the scaled latent is divided by $s$ and decoded,
and the result is compared with the VAE input. The MSE is reported on two scales:
```

```python
for i in range(0, len(U8_test), VAE_BS):
    x = to_vae_input(U8_test[i:i + VAE_BS])
    xr = vae_decode(z0_test[i:i + VAE_BS])
    mse_rgb.append(((xr - x) ** 2).flatten(1).mean(1))
    g, gr = denorm(x).mean(1), denorm(xr).mean(1)
    mse_gray.append(((gr - g) ** 2).flatten(1).mean(1))
```

## 3. How did you find out? What did the failure look like?

Comparing the cell with the wording "relative to the original inputs" showed that `x` is not the original input. It is the output of `to_vae_input`, which upsamples the 28×28 image to 128×128 with bicubic interpolation and copies it to 3 channels. The original FashionMNIST image never appeared in the comparison.

My run shows how much this matters:

```
  MSE  gray [0, 1],  128x128 vs VAE input        : 0.00015
  MSE  gray [0, 1],  28x28 vs original image     : 0.00285
  (resize 28->128->28 alone, no VAE)             : 0.00256
```

The first version would only have reported the first line. That number is about 19 times smaller than the error against the original image. It also hides where most of the error comes from: the resize round trip, not the VAE.

## 4. What did you change, and why does your version work?

The reconstruction cell now reports three measurements. The two comparisons with the VAE input are kept, because they measure the autoencoder in its own space. A third compares with the original image: the reconstruction is converted to gray, resized back to 28×28 with antialiasing, and compared with the untouched 28×28 test image in [0, 1]. A baseline row runs the same resize round trip without the VAE.

This measures what the assignment asks for, because it uses the original inputs. It also separates the two sources of error: the round trip alone gives 0.00256, so the VAE adds only about 0.0003. The Discussion uses this to argue that the VAE is not what limits sample quality.
