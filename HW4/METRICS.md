# METRICS — Homework 4: Building a Mini GPT from Scratch


## 1. Dataset

| Metric | Value |
|---|---|
| Source file | `shakespeare.txt` |
| Total characters in corpus | 1,738 |
| Vocabulary size (unique characters) | 49 |
| Sequence length (sliding window) | 128 |
| Number of training examples | 1,609 |
| Batch size | 32 |

## 2. Model Architecture

| Metric | Value |
|---|---|
| Total parameter count | 822,321 |
| Hidden dimension (d_model) | 128 |
| Number of attention heads | 4 |
| Number of decoder layers/blocks | 4 |
| Feed-forward expansion | 4 × d_model (512), GELU activation |
| Positional encoding | Learnable embedding |
| Causal masking | Yes |

## 3. Training

| Optimizer | Learning Rate | Batch Size | Epochs |
|---|---|---|---|
| Adam | 3e-4 | 32 | 8 |

| Epoch | Training Loss |
|---|---|
| 1 | 2.9826 |
| 2 | 2.4175 |
| 3 | 2.2538 |
| 4 | 2.1675 |
| 5 | 2.0856 |
| 6 | 1.9914 |
| 7 | 1.8787 |
| 8 | 1.7416 |

Loss decreased monotonically across all 8 epochs (Δ = −1.2410, no divergence,
no NaNs).

## 4. Sampling / Decoding (Part 4)

| Method | Parameter | Prompt | Characters generated |
|---|---|---|---|
| Greedy | — | "ROMEO:" | 200 |
| Temperature | T = 0.5 | "ROMEO:" | 200 |
| Temperature | T = 1.0 | "ROMEO:" | 200 |
| Temperature | T = 1.5 | "ROMEO:" | 200 |
| Top-k | k = 3 | "ROMEO:" | 200 |
| Top-k | k = 15 | "ROMEO:" | 200 |

### Qualitative diversity/coherence ranking 

| Method | Coherence | Diversity |
|---|---|---|
| Greedy | Highest (but degenerates into short repetitive loops, e.g. "O:" / "but but but") | Lowest (fully deterministic) |
| Temperature T=0.5 | High | Low |
| Temperature T=1.0 | Medium | Medium |
| Temperature T=1.5 | Lowest | Highest |
| Top-k k=3 | High | Low |
| Top-k k=15 | Medium | Medium-high |

**Most coherent:** Greedy decoding (and low-temperature / small-k sampling).
**Most diverse:** Temperature sampling at T=1.5.

