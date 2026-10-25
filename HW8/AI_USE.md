# AI_USE.md — Homework 8: Mini Diffusion Model (DDPM → DDIM) on MNIST

## 1. Which parts did you use an assistant for, and which did you write yourself?

**Used AI for:**
- Generating the notebook structure and code: the noise schedule and forward process, the U-Net noise network, the training loop with EMA, the DDPM and DDIM samplers, the equivalence checks, the evaluation classifier and metrics, the ablation, and the figures.
- Explaining the math behind DDPM and DDIM (the posterior mean and variance, the DDIM update, and the role of η).
- Drafting the Discussion, README and METRICS from the outputs of my run.

**Did myself:**
- **Used AI to understand the concepts.** How the forward process and the closed form work, why the model predicts noise, why DDIM can reuse a DDPM-trained network, and what deterministic sampling changes.
- **Ran the notebook myself on Colab (T4)** from top to bottom and brought the executed notebook back. All reported numbers come from that run.
- **Kept the write-up grounded in my results.** The Discussion was written after the run from its actual outputs and figures, not from what the pre-run draft expected. During that step the wrong claim described below was found and removed.

## 2. Give one specific thing it produced that was wrong — paste the wrong output

Before the run, the Discussion template predicted how often DDPM and DDIM would produce the same digit from the same starting noise:

```
DDIM-50 and DDIM-20 started from the same noise give [nearly the same image / ...]: the same predicted digit for [__]%
of the 5,000 starting noises, with mean pixel RMSE [__]. DDPM agrees with DDIM-50 for only [__]%, which is close to
what two independent samples would give.
```

A markdown cell written before the run made the same kind of claim about the trajectories:

```
With only 20 steps, each step removes much more noise, and because no noise is added back,
$x_t$ is visibly cleaner than at the same $t$ in the DDPM trajectory.
```

## 3. How did you find out? What did the failure look like?

The agreement table from my run did not match:

```
                                                mean pixel RMSE ([-1,1] scale)  same predicted digit (%)
prior    pair
matched  DDIM (50 steps)  vs  DDIM (20 steps)                            0.012                     98.10
         DDPM (100 steps)  vs  DDIM (50 steps)                           0.362                     52.80
         DDPM (100 steps)  vs  DDIM (20 steps)                           0.360                     53.22
```

Two independent samples agree on the digit with probability Σ p_DDPM(k)·p_DDIM(k) over the ten digits. From the predicted-digit histogram of my run, that is about 15%. DDPM and DDIM agreed 52.8% of the time, more than three times the chance level. The template would have stated the opposite of the result.

The trajectory figures did not match the second claim either. In the DDIM-20 trajectory, x_t at t = 58 and t = 17 is about as noisy as DDPM's x_t at t = 60 and t = 20. Both samplers follow the same noise level √(1 − ᾱ_t), so x_t cannot be much cleaner for DDIM at the same t.

## 4. What did you change, and why does your version work?

Both claims were rewritten from the actual outputs. The agreement paragraph now gives the 52.8% figure next to the ≈15% chance level, and explains it with the schedule. With T = 100, ᾱ_T = 0.36, so x_T still contains a lot of structure, and the starting noise largely decides the digit even for the stochastic sampler. That fits the rest of the notebook: in the trajectory figures, DDPM's x̂₀ settles on its final digit early, and some columns of the side-by-side figure show the same digit shape for DDPM and DDIM. The trajectory markdown now describes what the figure shows. The difference between the samplers is in x̂₀: for DDIM it already has the final digit's layout at t = 100, while for DDPM it often changes along the way. x_t itself stays noisy for both until the last few steps.
