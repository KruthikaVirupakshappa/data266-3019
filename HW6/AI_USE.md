# AI_USE.md — Homework 6: Self-Supervised and Contrastive Representation Learning (STL-10)

## 1. Which parts did you use an assistant for, and which did you write yourself?

**Used AI (Claude Code) for:**
- Generating the notebook structure and code for Parts A–D, using `Demo_6_Self_Supervised_Learning.ipynb` as the reference pattern. This includes the 500-image labeled subset, the ResNet-18 encoder, the rotation pretext training, SimCLR with the demo's NT-Xent loss, the linear probes with a frozen-encoder check, the nearest-neighbor figures, and the results plots.
- Adapting the demo to this assignment. The demo uses CIFAR-10 (32×32) and a tiny CNN. This homework uses STL-10 (96×96) and ResNet-18. The assistant rewrote the demo's four SimCLR augmentations as batched GPU operations, because PIL transforms on Colab's two CPU cores would be too slow for 100,000 images.

**Did myself:**
- **Ran the full experiment.** I ran the notebook end to end on Colab, made sure the outputs were saved in the notebook, and brought the executed notebook back. All reported numbers come from my run.
- **Audited the work against the assignment.** I asked for a requirement-by-requirement check of the notebook against the homework before running it. This confirmed every part was covered, and showed that the Discussion still had to be filled in from my results.
- **Kept the write-up grounded in my results.** The Discussion, `METRICS.md`, and `README.md` were finalized only after my run, from its actual outputs, instead of being kept from the pre-run draft. During that update, the wrong 5-NN claim described below was found and removed.

## 2. Give one specific thing it produced that was wrong — paste the wrong output

The first version of the **linear probe** fed the frozen encoder's raw 512-d features straight into `nn.Linear(512, 10)`.
The code ran without errors, and the frozen-encoder check passed. But the Rotation SSL probe scored **below chance**,
because it predicted the same class for every test image.

This output is from the assistant's shortened test run: 1 rotation epoch, 2 SimCLR epochs, 2 probe epochs, and 800 test images.

```
[Rotation SSL linear probe] trainable params: 5,130 (Linear 512x10 + bias) | frozen encoder params: 11,176,512
  epoch  1/2 | loss 2.3317 | train acc 0.110
  encoder unchanged after linear probe: True
  ==> Rotation SSL linear-probe TEST accuracy: 0.0925
```

Per-class accuracy for the same run:

```
class         Supervised (A)  Rotation SSL (B)        SimCLR (C)
airplane               0.852             0.000             0.198
bird                   0.063             0.000             0.147
car                    0.397             0.000             0.027
cat                    0.000             0.000             0.034
deer *                 0.395             0.000             0.099
dog                    0.046             0.000             0.034
horse                  0.414             0.000             0.257
monkey                 0.243             1.000             0.027
ship                   0.111             0.000             0.543
truck *                0.188             0.000             0.072
```

## 3. How did you find out? What did the failure look like?

The headline number looked plausible but could not be right. Chance on STL-10's 10 balanced classes is 0.100.
A linear classifier fit to 500 balanced images should not score *below* chance on the test set.
That points to a classifier that has collapsed, not one that is merely weak.

The per-class table confirmed it. The rotation probe labeled **every** test image "monkey": monkey 1.000, all other classes 0.000.
Its training loss stayed near ln 10 ≈ 2.30, so the linear layer was barely learning.

The cause showed up after the notebook printed the scale of each encoder's frozen features on the labeled set:

```
[Rotation SSL] frozen feature scale on labeled set: mean |h| = 0.4983, mean per-dim std = 0.1313
[SimCLR] frozen feature scale on labeled set: mean |h| = 1.1748, mean per-dim std = 1.2097
```

The rotation encoder's features varied about ten times less from image to image than SimCLR's. Every probe gets the same
learning rate (Adam, 1e-3) and the same small budget of steps. With such small feature differences, the rotation probe
could not move its logits apart in time, so it fell back to predicting one class. That is a property of the feature
*scale*, not of how much class information the features contain. The comparison between encoders was therefore unfair.

## 4. What did you change, and why does your version work?

A fixed feature standardization was added in front of the linear layer:

```python
class Standardize(nn.Module):
    # (h - mu) / sd with fixed buffers: no parameters, nothing here is trained
    def __init__(self, mu, sd):
        super().__init__()
        self.register_buffer("mu", mu); self.register_buffer("sd", sd)
    def forward(self, h):
        return (h - self.mu) / self.sd

# inside linear_eval: mu, sd come from the frozen features of the 500 labeled images
head = nn.Sequential(Standardize(mu, sd), nn.Linear(EMB_DIM, 10))
```

In the same shortened configuration, the Rotation SSL probe went from **0.0925 to 0.2013**, and the SimCLR probe from
0.1437 to 0.1825. In the full Colab run, both probes trained normally. The rotation probe reached 0.4151 and the
SimCLR probe 0.4798, and neither collapsed to a single class.

