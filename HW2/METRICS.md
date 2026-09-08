# METRICS

SID4 = 3019

## Part 1 — Embedding-Based Transfer Learning on IMDB (`Part1.ipynb`)

Pretrained: `word2vec-google-news-300` (3,000,000 words, 300-dim). Fine-tuned with `gensim.Word2Vec`
(`sg=1`, `window=5`, `min_count=5`, `negative=10`, `epochs=5`, `seed=3019`) on 25,000 tokenized IMDB
train reviews, with overlapping vocabulary (24,677 / 29,786 words) initialized from the pretrained
vectors before continued training.

### 1.1 Top-3 nearest neighbors, original pretrained vs. fine-tuned on IMDB

| Word | Original NN 1 | Original NN 2 | Original NN 3 | Fine-tuned NN 1 | Fine-tuned NN 2 | Fine-tuned NN 3 |
|---|---|---|---|---|---|---|
| cast   | casts (0.7219)   | casting (0.7188) | Cast (0.6638)       | supporting (0.5976) | actors (0.5628)    | ensemble (0.5491) |
| score  | scoring (0.7197) | scores (0.6596)  | scored (0.6384)     | nicolai (0.6186)    | ennio (0.5986)     | morricone (0.5955) |
| plot   | plots (0.7625)   | Plot (0.6524)    | plotting (0.6328)   | storyline (0.6885)  | story (0.6096)     | plotline (0.5978)  |
| screen | screens (0.7729) | onscreen (0.6115)| LCD_screen (0.5599) | screens (0.5164)    | onscreen (0.5156)  | stage (0.4603)     |
| review | reviewed (0.6630)| reviewing (0.6610)| reviews (0.6380)   | comment (0.6301)    | reviews (0.5552)   | comments (0.5344)  |

### 1.2 Embedding shift, original vs. fine-tuned (same word, cosine similarity)

| Word   | Cosine (original vs. fine-tuned) | Shift = 1 − cosine |
|--------|:---:|:---:|
| review | 0.5162 | **0.4838** (most shifted) |
| score  | 0.5386 | 0.4614 |
| screen | 0.6398 | 0.3602 |
| plot   | 0.6532 | 0.3468 |
| cast   | 0.6655 | **0.3345** (least shifted) |

**Verdict:** every target word moved substantially (shift ≥ 0.33) after fine-tuning, and the neighbor
sets shift from generic morphological variants (e.g. `cast → casts/casting`) toward domain-specific,
review-corpus associations (e.g. `cast → supporting/actors/ensemble`; `score → nicolai/ennio/morricone`,
picking up film-composer names). `review` shifted most (generic "reviewed/reviewing" → domain-specific
"comment/comments"); `cast` shifted least, staying closest to its original morphological cluster.

## Part 2 — RAG over Wikipedia Movie Pages (`Part2.ipynb`)

Corpus: 9/10 requested movies loaded via `WikipediaLoader` (`Up` failed to resolve — see 2.3). Chunked
with `RecursiveCharacterTextSplitter`. Embeddings: `sentence-transformers/all-MiniLM-L6-v2`. Vector
store: FAISS. LLM: `gemini-3.6-flash`, `temperature=0`, retriever `k=3`.

### 2.1 Corpus / chunking

| Config | Documents loaded | Chunks |
|---|:---:|:---:|
| Baseline (chunk_size=500, overlap=50)   | 9 | 534 |
| Alternate (chunk_size=1000, overlap=100)| 9 | (see notebook; not re-logged at coarse granularity) |

### 2.2 Retrieval success rate (top-3 keyword match against manually labeled ground truth)

| # | Question | Expected source | Success | Rank of first relevant chunk |
|---|---|---|:---:|:---:|
| 1 | Who directed Inception? | Inception | Yes | 1 |
| 2 | Which actor played the title role in Forrest Gump? | Forrest Gump | Yes | 1 |
| 3 | How many Academy Awards did the movie Titanic win? | Titanic | **No** | — |
| 4 | Who are the two main human characters in the Pixar movie Up? | Up | **No** | — |
| 5 | Who directed The Godfather and what novel was it based on? | The Godfather | Yes | 1 |

**Retrieval Success Rate = 3/5 = 0.60**

### 2.3 Failure-analysis diagnostic (per-question root cause)

| Question | Loaded page title matches expected | Keywords in raw doc | Keywords in any chunk (index-wide rank) | Keywords in top-3 (rank) | Root cause |
|---|:---:|:---:|:---:|:---:|---|
| Who directed Inception? | Yes | True | 115 | 1 | — (success) |
| Which actor played Forrest Gump? | Yes | True | 61 | 1 | — (success) |
| Academy Awards, Titanic | Yes | **False** | None | None | Content truncated before ingestion: `doc_content_chars_max=20000` cut the article before its Awards/Accolades section |
| Human characters, Up | **N/A — no page loaded** | False | 317* | None | Ambiguous bare title: `WikipediaLoader` never resolved "Up" to any page; the rank-317 hit is a false-positive keyword coincidence in an unrelated document |
| Godfather director/novel | Yes | True | 1 | 1 | — (success) |

\* Non-`None` rank is a keyword false positive, not evidence the correct document was indexed — see written failure analysis in the notebook.

### 2.4 Chunk-size comparison (500/50 baseline vs. 1000/100 alternate), 2 unambiguous questions

| Question | Both configs retrieved correct top-1 chunk? | Answer correctness | Answer phrasing difference |
|---|:---:|:---:|---|
| Who directed Inception? | Yes | Correct in both | 500/50: "Christopher Nolan" · 1000/100: "Inception was directed by Christopher Nolan." |
| Who directed The Godfather and what novel was it based on? | Yes | Correct in both | No material difference noted |

**Verdict:** both retrieval failures trace to ingestion (truncation cap; unresolved ambiguous title), not
to the retriever, chunk size, or LLM. Where retrieval succeeded, chunk size changed only answer
phrasing, not correctness.

## Part 3 — Training-Time Optimization Techniques (`Part3.ipynb`)

Device: CUDA (torch 2.11.0+cu128). Shared harness: 4-layer MLP (1024→2048×4→10, ReLU), synthetic
linear-teacher classification task, batch size 256, 100 timed optimizer steps after a 5-step untimed
warmup, Adam lr=1e-3, seed=3019 unless the run varies init scheme.

### 3.1 Tensor creation: CPU vs. GPU (100 iterations per shape)

| Shape | CPU (ms) | CUDA (ms) | CPU/GPU ratio |
|---:|---:|---:|---:|
| (8, 8)         | 0.0062   | 0.0386 | 0.16x |
| (64, 64)       | 0.0633   | 0.0226 | 2.80x |
| (256, 256)     | 0.9020   | 0.0602 | 14.97x |
| (1024, 1024)   | 11.6740  | 0.0382 | 305.49x |
| (4096, 4096)   | 123.2654 | 0.4711 | 261.66x |

CPU → CUDA transfer: 1.1487 ms/call · CUDA → CPU transfer: 1.0890 ms/call (1024×1024 tensor).

### 3.2 Weight initialization — starting statistics (`nn.Linear(2048, 2048)`)

| Scheme  | Weight std | Weight mean |
|---|---:|---:|
| default | 0.01276 | 0.00001 |
| xavier  | 0.02209 | -0.00002 |
| kaiming | 0.03125 | -0.00002 |
| zeros   | 0.00000 | 0.00000 |

### 3.3 Correctness checks

| Check | Result |
|---|---|
| Activation checkpointing: outputs match plain forward | True |
| Activation checkpointing: weight grads match plain forward | True (max diff = 0.0) |
| Gradient accumulation (4×64) vs. full batch (256): grads match | True (max diff = 2.24e-08) |

### 3.4 Consolidated results — 100 timed optimizer steps, batch size 256

| Config | Time (s) | Peak CUDA mem (MB) | Loss (step 1) | Loss (step 100) |
|---|---:|---:|---:|---:|
| baseline        | 0.959 | 327.2 | 2.2949  | 0.9063 |
| init_default    | 0.987 | 321.7 | 2.2949  | 0.9063 |
| init_xavier     | 0.957 | 321.7 | 2.3474  | 0.9981 |
| init_kaiming    | 0.970 | 321.7 | 11.1054 | 1.3114 |
| init_zeros      | 0.884 | 321.7 | 2.3024  | 2.3014 |
| checkpoint      | 1.221 | 327.2 | 2.2949  | 0.9063 |
| grad_accum_4    | 1.386 | 328.4 | 2.2949  | 0.9161 |
| amp             | 0.783 | 328.4 | 2.2954  | 0.9343 |

**Verdicts:**
- **Tensor placement:** GPU wins decisively once tensors are non-trivial in size (up to ~305x faster at 1024×1024); at (8,8) CPU is actually faster (dispatch overhead dominates).
- **Weight init:** `init_zeros` never learns (loss flat at ln(10) ≈ 2.30 — symmetry never breaks). Among working schemes, `default` (smallest weight std) converges fastest/lowest; `kaiming` (largest std) starts worst (loss 11.1 on step 1) and stays behind after 100 steps.
- **Activation checkpointing:** numerically identical loss trajectory to baseline (verified correct) but ~27% slower (1.221s vs. 0.959s) from forward recompute; no peak-memory reduction observed at this batch size (327.2MB peak either way).
- **Gradient accumulation (4 microbatches):** ~45% slower than baseline (1.386s vs. 0.959s) from 4x more forward/backward calls; loss curve close to but not identical to baseline (Adam moment-estimate ordering differs); peak memory slightly higher (328.4MB), not lower — no memory ceiling was ever hit at batch 256 for this benefit to relieve.
- **Mixed precision (AMP):** fastest of all non-default configs (0.783s, ~18% faster than baseline) with comparable final loss (0.9343 vs. 0.9063) and no memory penalty (328.4MB) — the expected CUDA/tensor-core speed benefit is realized on this hardware.
