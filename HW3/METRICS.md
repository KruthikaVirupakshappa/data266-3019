# METRICS

SID4 = 3019

## Part A — Prompt Engineering Techniques (`HW3.ipynb`)

Model: `gemini-flash-lite-latest` via `langchain-google-genai`, `temperature=0`,
`max_tokens=512` (Zero-Shot / Few-Shot / CoT / Zero-Shot CoT / Meta-Prompting) or `700`
(Tree of Thoughts).

### A.1 Per-example outcome

| # | Technique | Example | Correct answer | Model output | Correct? | Completed within token budget? |
|---|---|---|---|---|:---:|:---:|
| 1A | Zero-Shot | Notebook/pen cost | 22 | 22 | Yes | Yes |
| 1B | Zero-Shot | Bird syllogism validity | Valid | Valid | Yes | Yes |
| 2A | Few-Shot | Basket/box quantity pattern | 13 | 13 | Yes | Yes |
| 2B | Few-Shot | Antonym analogy | light | light | Yes | Yes |
| 3A | Chain-of-Thought | Tank volume, worked exemplar | 210 | 210 (full reasoning shown) | Yes | Yes |
| 3B | Chain-of-Thought | Dog/mammal syllogism, worked exemplar | Yes | Yes (full reasoning shown) | Yes | Yes |
| 4A | Zero-Shot CoT | Pencil word problem | 17 | 17 (full reasoning shown) | Yes | Yes |
| 4B | Zero-Shot CoT | Sam/sister age algebra | Sam=10 | Correct algebra through `(1/4)S = 2.5`; final line never printed | Reasoning correct | **No — truncated** |
| 5A | Meta-Prompting | Car average speed | 62 mph | 62 mph (avoided naive-average trap) | Yes | Yes |
| 5B | Meta-Prompting | Alice/Bob truth-teller puzzle | Alice | Reasoning in progress, visible self-correction, no final answer line | Inconclusive | **No — truncated** |
| 6A | Tree of Thoughts | 65-cent coin combination | 4 coins (2Q+1D+1N) | 4 coins (2Q+1D+1N), 3 branches compared | Yes | Yes |
| 6B | Tree of Thoughts | 3-person bridge crossing | 8 minutes | 8 minutes, 2 branches compared | Yes | Yes |


---

## Part 1 — Scaled Dot-Product Self-Attention on a Text Dataset (`HW3.ipynb`)

### 1.1 Dataset / tokenization

| Metric | Value |
|---|:---:|
| Total word-level tokens | 46 |
| Vocabulary size | 39 |
| SEED | 3019 |
| Device | CUDA (T4) |

### 1.2 Model / training configuration

| Hyperparameter | Value |
|---|:---:|
| `d_model` | 64 |
| `d_k` | 64 |
| Optimizer | Adam, lr=0.005 |
| Epochs | 800 |
| Objective | Next-token cross-entropy, unmasked self-attention |

### 1.3 Training loss

| Epoch | Loss |
|---:|---:|
| 100 | 0.4247 |
| 200 | 0.3097 |
| 300 | 0.3088 |
| 400 | 0.3085 |
| 500 | 0.3084 |
| 600 | 0.3083 |
| 700 | 0.3082 |
| 800 | 0.3082 |

**Loss reduction: 0.4247 → 0.3082 (27.4% decrease)**, plateaued by ~epoch 400.


---

## Part 2 — Causal Masking for Autoregressive Attention (`HW3.ipynb`)

### 2.1 Model / training configuration

Same architecture and hyperparameters as Part 1, retrained from a fresh initialization
with the causal mask applied on every forward pass during training.

### 2.2 Training loss

| Epoch | Loss |
|---:|---:|
| 100 | 0.3561 |
| 200 | 0.2608 |
| 300 | 0.2602 |
| 400 | 0.2600 |
| 500 | 0.5052 |
| 600 | 0.4511 |
| 700 | 0.4506 |
| 800 | 0.4505 |

**Loss reduction: 0.3561 → 0.4505 at epoch 800**, though the true minimum (0.2600) was
reached at epoch 400 before the loss rose and re-settled higher — attributed to the
small single-batch dataset combined with a learning rate that is relatively high for
the more constrained causal-masked objective.




