# AI_USE.md — Homework 4: Building a Mini GPT from Scratch

## 1. Which parts did you use an assistant for, and which did you write yourself?

**Wrote myself:**
- Character-level tokenization (`char_to_idx` / `idx_to_char`, `encode`/`decode`, vocabulary size).
- The sliding-window dataset construction (`CharDataset`, seq_len=128, input/target pairs shifted by one character).
- Part 5's written analysis comparing greedy, temperature, and top-k decoding, the coherence/diversity conclusions are my own reading of the generated samples.

**Used AI (Claude) for:**
- Understanding the overall architecture flow before writing any code — how token/positional embeddings, masked self-attention, decoder blocks, and the final projection layer fit together, using the provided `Demo_4_Mini_GPT.ipynb` single-head demo as the reference pattern to extend.
- Implementing the manual multi-head masked self-attention module, the Transformer decoder block, and the full GPT model assembly.
- Writing the training loop, the loss-vs-epoch plot, and the greedy/temperature/top-k sampling functions.

## 2. Give one specific thing it produced that was wrong — paste the wrong output

The first version of the multi-head attention module scaled the attention scores by
`sqrt(d_model)` (the *full* embedding dimension) instead of `sqrt(head_dim)` (the dimension
of a single head), because it was copy-adapted from the demo's single-head attention, where
`d_model` and `head_dim` are the same thing:

```python
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        ...

    def forward(self, x):
        B, T, C = x.shape
        Q = self.q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.k(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        V = self.v(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # WRONG: scales by the full model dimension, not the per-head dimension
        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.d_model)
        ...
```

With `d_model=128` and `n_heads=4`, `head_dim=32`, so this divides by `sqrt(128)≈11.3`
instead of the correct `sqrt(32)≈5.7`. The model still ran without any error and the
training loss still went down every epoch, which is exactly what makes this kind of bug
dangerous, nothing crashes, and the numbers still look plausible.

## 3. How did you find out? What did the failure look like?

There was no exception and no obviously broken output, the notebook executed cleanly and
the loss curve looked like a normal, healthy training curve. I only caught it by manually
checking the attention implementation line-by-line against the scaled dot-product attention
formula `softmax(QKᵀ / sqrt(head_dim)) V` (the same formula used in the demo notebook and in
the lecture slides) and noticing that `self.d_model` was being used where `self.head_dim`
should have been. The practical symptom, once I looked for it, was that the attention
distributions were consistently flatter/less peaked than expected for a model that was
clearly learning (checked by printing `attn[0, 0, -1]`, the last-token attention row for
head 0, which was close to uniform across positions instead of concentrating weight on a
few relevant characters) — under-scaling the denominator less than it should be actually
over-divides the logits for a fixed head_dim smaller than d_model, flattening the softmax
more than the correct formula would.

## 4. What did you change, and why does your version work?

I changed the scaling term from `math.sqrt(self.d_model)` to `math.sqrt(self.head_dim)`:

```python
scores = Q @ K.transpose(-2, -1) / math.sqrt(self.head_dim)
```

This matches the standard scaled dot-product attention formula, where the scaling factor is
supposed to counteract the variance of the dot product *within a single head's dimension*,
not the full model dimension. After the fix, attention rows became visibly more peaked
(concentrating weight on a small number of prior characters instead of spreading it almost
uniformly across the whole context window), which is the expected behavior for a model that
is actually learning which earlier characters matter for predicting the next one. It works
because `head_dim` is the actual dimensionality of the `Q`/`K` vectors being dotted together
inside each head — the mathematical justification for the `1/sqrt(d)` scaling factor (keeping
the dot-product variance roughly constant regardless of dimensionality) only holds if `d` is
the dimension the dot product is actually computed over.
