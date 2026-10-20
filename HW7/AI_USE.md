# AI_USE.md — Homework 7: GANs (theory) and AutoEncoders on FashionMNIST

## 1. Which parts did you use an assistant for, and which did you write yourself?

**Used AI for:**
- Rephrasing and fact checking the written answers to Parts 1–3 (GAN architecture, mode collapse, and the DCGAN / StyleGAN / CycleGAN variants).
- Generating the notebook structure and code for Part 4: the FC-AE and VAE models, the shared training loop, the evaluation CNN, the reconstruction / latent-space / generation metrics, and the figures.

**Did myself:**
- **Wrote initial draft of Part 1-3 and used AI to rephrase and fact check it** 
- **Used AI to understand the concepts.** I used the assistant to understand the concepts behind the homework: how GANs train, mode collapse, the reparameterization trick, the KL term in the VAE, and how each evaluation metric works.
- **Reviewed and ran every cell myself.** I reviewed each cell of the notebook and executed it myself on Colab (T4), one cell at a time, monitoring each execution and checking its output before moving to the next. I made sure all outputs were saved in the notebook and brought the executed notebook back. All reported numbers come from my run.
- **Kept the write-up grounded in my results.** The Discussion was written only after the run, from its actual outputs and figures, instead of from what the pre-run draft expected. During that step the wrong claim described below was found and removed.

## 2. Give one specific thing it produced that was wrong — paste the wrong output

Before the run, the Discussion template predicted which classes would be hardest to reconstruct:

```
**Focus classes.** Ankle boot (CLS_A) MSE is [__] (FC-AE) / [__] (VAE), and Coat (CLS_B) is [__] / [__].
[Compare with the other classes: classes with fine detail and high intra-class variety (shirts, coats, bags with
prints) are usually the hardest; trousers and sneakers are the easiest.]
```

## 3. How did you find out? What did the failure look like?

The per-class table from my run did not match. Coat, one of my focus classes, had one of the *lowest* errors, not one of the highest:

```
         class  FC-AE MSE  VAE MSE  VAE / FC-AE
0  T-shirt/top     0.0091   0.0143       1.5683
1      Trouser     0.0044   0.0075       1.6933
...
4         Coat     0.0085   0.0134       1.5689
5       Sandal     0.0155   0.0220       1.4163
6        Shirt     0.0100   0.0145       1.4552
...
8          Bag     0.0158   0.0220       1.3899
```

Coat ranked 3rd-easiest for the FC-AE (only Trouser and Sneaker were lower). The hardest classes were Sandal and Bag. If the template's claim had been kept, the Discussion would have said the opposite of what the results show for one of my focus classes.

## 4. What did you change, and why does your version work?

The claim was removed, and the focus-class paragraph was rewritten from the actual numbers and the CLS_B reconstruction figure. The figure explains the result. Both models turn every coat into a generic long-sleeved top and lose the zippers, buttons and patterns. The pixel error is still low because coats are large, mostly uniform shapes, so matching the outline is enough. The latent-space plots support this: coats overlap with pullovers and shirts in both models. The final Discussion now says that a low MSE for Coat does not mean the coat details were kept, which matches every piece of evidence in the notebook. Sandals (thin straps with gaps) and bags (very varied shapes) are named as the hardest classes, also from the table.
