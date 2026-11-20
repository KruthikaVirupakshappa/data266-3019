# METRICS — Homework 12: GPTQ Quantization and Knowledge Distillation

All values come from the printed outputs of the executed `Virupakshappa_Kruthika_HW12.ipynb` (single run, Colab A100).

## 1. Environment

| Item | Value |
|---|---|
| Platform | Google Colab, GPU runtime |
| GPU | NVIDIA A100-SXM4-40GB (CUDA) |
| torch | 2.14.1+cu130 |
| transformers / datasets | 5.22.1 / 5.2.0 |
| gptqmodel / optimum | 7.10.0 / 2.3.0 (Triton 3.8.0) |
| Personal parameters | SID4 = 3019, SEED = 3019, HP_ID = 1 (recorded; adds no temperature) |

## 2. Part 1 — GPTQ

### 2.1 Setup

| Item | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-1.5B-Instruct`, revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, fp16 |
| Architecture | 28 layers, hidden 1536, MLP 8960, 12 heads / 2 KV heads, vocab 151,936, tied embeddings |
| Parameters | 1.31 B in 196 linear layers (quantized) + 233.4 M embedding / LM head (kept fp16) |
| Dataset | `Salesforce/wikitext`, `wikitext-2-raw-v1` |
| Calibration | 128 random windows × 512 tokens from the **train** split (2,518,423 tokens), `np.random.default_rng(3019)` |
| Evaluation | **test** split, 299,078 tokens; sliding window 2,048, stride 512; every token scored once |
| GPTQ config | bits 4, group size 128, `desc_act=False`, symmetric |
| Kernels | packing: `TritonV2Linear`; inference after reload: `MarlinLinear` |
| Quantization time / peak memory | 3.5 min / 4.76 GB |
| Latency protocol | batch 1, 128-token prompt (fixed slice of the test text), 64 new tokens (greedy, forced length), 5 warm-up + 30 timed runs; prefill = one 512-token forward pass |

### 2.2 Table HW12.1

| Configuration | Wikitext-2 PPL | Eval loss (nats/token) | p50 / p95 latency (ms) | Peak memory (GB) | Size on disk (MB) |
|---|---|---|---|---|---|
| Base LLM (fp16) | 8.539 | 2.1446 | 2134.0 / 2160.8 | 3.27 | 3,087.5 |
| GPTQ-quantized LLM | 9.051 | 2.2029 | 2992.2 / 3041.0 | 1.32 | 1,149.9 |

### 2.3 Detail

| Metric | Base fp16 | GPTQ 4-bit | GPTQ / base |
|---|---|---|---|
| ms per generated token (p50) | 33.343 | 46.753 | 1.402 |
| Prefill-512 p50 / p95 (ms) | 33.419 / 33.914 | 47.479 / 48.393 | 1.421 (p50) |
| Weights in GPU memory (GB) | 3.087 | 1.151 | 0.373 |
| Peak memory, load + generation (GB) | 3.268 | 1.323 | 0.405 |
| Peak memory, perplexity eval with 2,048-token windows (GB) | 6.206 | 4.262 | 0.687 |
| Weight files on disk (MB) | 3,087.5 | 1,149.9 | 0.372 |
| Whole saved folder (MB) | 3,098.9 | 1,161.3 | 0.375 |
| Perplexity change | — | — | +6.003 % |

Size check from the architecture: 1.31 B × 4 bit + group scales/zeros ≈ 681 MB, plus the 467 MB fp16 embedding = ≈1,147 MB (measured 1,150 MB).
The embedding is 41 % of the GPTQ file; the linear layers alone shrink 3.85×.

Sample continuation of the latency prompt (Du Fu article):
* fp16: *"has been felt throughout all subsequent dynasties and across all major literary genres." He is regarded as one of the greatest poets in China, …*
* GPTQ: *"has been felt throughout the world" ; he is known in Japan, Korea, Vietnam, Tibet, Mongolia, …*

## 3. Part 2 — Knowledge distillation

### 3.1 Setup

| Item | Value |
|---|---|
| Teacher | Provided `teacher_model` (BertForSequenceClassification, 12 layers, hidden 768, 109.5 M params, uncased), loaded from `teacher_model.7z` |
| Teacher label order | `{0: WORLD, 1: SPORTS, 2: BUSINESS, 3: SCI/TECH}`, identity with the dataset |
| Student | `distilbert/distilbert-base-uncased` @ `12040accade4e8a0f71eabdb258fecc2e7e948be`, 6 layers, 67.0 M params |
| Data | `fancyzhx/ag_news`: 120,000 train (30,000 per class), 7,600 test (1,900 per class) |
| Split | 114,000 train / 6,000 validation (1,500 per class, seed 3019) / 7,600 test |
| Max length | 128 tokens (0.71 % of test items truncated by the teacher tokenizer; student tokens mean 52.8, p99 124) |
| Teacher logits | all 120,000 training samples, fp32, 75 s; teacher train accuracy 98.95 % |
| Loss | α·CE(y, s) + (1 − α)·T²·KL(softmax(t/T) ‖ softmax(s/T)) |
| Fixed training settings | 2 epochs (3,564 steps), batch 64, AdamW lr 5e-5, weight decay 0.01, linear schedule with 6 % warm-up, grad clip 1.0, bf16 autocast, seed 3019 for model init and data order |
| Training time | 2.0–2.1 min per run |

Teacher targets softened by temperature (mean over the training set):

| T | 1 | 2 | 5 | 10 |
|---|---|---|---|---|
| entropy (nats; max ln 4 = 1.386) | 0.019 | 0.228 | 1.007 | 1.290 |
| top-1 probability | 0.995 | 0.949 | 0.654 | 0.446 |

### 3.2 All training runs

| Run | T | α | final loss | final CE | final T²·KL | val acc | test acc | train (min) |
|---|---|---|---|---|---|---|---|---|
| T1_a0.5 | 1 | 0.50 | 0.0921 | 0.1112 | 0.0730 | 0.9548 | 0.9487 | 2.01 |
| T2_a0.5 | 2 | 0.50 | 0.1660 | 0.1278 | 0.2042 | 0.9550 | 0.9472 | 2.08 |
| T5_a0.5 | 5 | 0.50 | 0.2419 | 0.1533 | 0.3305 | 0.9570 | 0.9499 | 2.00 |
| **T10_a0.5** | **10** | **0.50** | 0.2169 | 0.1416 | 0.2921 | **0.9580** | 0.9449 | 2.11 |
| T10_a0.25 | 10 | 0.25 | 0.2750 | 0.1662 | 0.3113 | 0.9560 | 0.9471 | 2.14 |
| T10_a0.75 | 10 | 0.75 | 0.1809 | 0.1305 | 0.3321 | 0.9568 | 0.9475 | 2.03 |
| CE_only (extension) | – | 1.00 | 0.1150 | 0.1150 | (0.0805) | 0.9562 | 0.9470 | 2.02 |

Final losses are running means over the last 14 steps. Selection is by validation accuracy: best T = 10 (temperature sweep), then best α = 0.5 at T = 10.
One standard error of an accuracy near 95 % is ≈0.26 points for both the 6,000-item validation and the 7,600-item test set.

### 3.3 Table HW12.2

| Configuration | Accuracy | p50 / p95 latency (ms) | Peak memory (GB) | Size on disk (MB) |
|---|---|---|---|---|
| Teacher (BERT-base) | 0.9443 | 8.44 / 9.01 | 0.461 | 438.0 |
| Best distilled student (T = 10, α = 0.5) | 0.9449 | 4.19 / 4.52 | 0.291 | 267.8 |

| Extra | Teacher | Student |
|---|---|---|
| Parameters (M) | 109.485 | 66.957 |
| Weights in GPU memory (GB) | 0.456 | 0.286 |
| Peak memory, batched eval at bs 256 (GB) | 1.342 | 1.172 |
| Full test pass at bs 256 (s) | 4.528 | 2.433 |
| Throughput (samples/s) | 1,678.6 | 3,123.3 |

| Ratio | Value |
|---|---|
| Accuracy retained | 100.06 % (+0.05 points) |
| p50 speed-up (teacher / student) | 2.01× |
| Throughput speed-up | 1.86× |
| Parameters, disk (student / teacher) | 0.612, 0.612 |
| Peak memory (student / teacher) | 0.631 |

Latency: 300 fixed test items, one at a time, after 20 warm-up items; tokenization excluded; fp32.

### 3.4 Per-class accuracy (test)

| class | teacher | student | change (pts) | teacher right, student wrong | student right, teacher wrong |
|---|---|---|---|---|---|
| World | 0.9489 | 0.9574 | +0.84 | 11 | 27 |
| Sports | 0.9884 | 0.9879 | −0.05 | 4 | 3 |
| **Business** | 0.9137 | 0.9016 | **−1.21** | 57 | 34 |
| Sci/Tech | 0.9263 | 0.9326 | +0.63 | 33 | 45 |
| total | | | | 105 | 109 |

Confusion matrices (rows = true, columns = predicted: World, Sports, Business, Sci/Tech):

| true | teacher | student |
|---|---|---|
| World | 1803, 10, 50, 37 | 1819, 9, 38, 34 |
| Sports | 9, 1878, 6, 7 | 11, 1877, 4, 8 |
| Business | 33, 6, 1736, 125 | 40, 4, 1713, 143 |
| Sci/Tech | 28, 9, 103, 1760 | 31, 6, 91, 1772 |

Business precision: teacher 1736/1895 = 0.916, student 1713/1846 = 0.928.

### 3.5 Business: teacher right, student wrong (57 items)

Student predictions: Sci/Tech 42, World 15. Mean length 36.3 words (all Business test items: 37.6). Mean P(true): teacher 0.900, student 0.216.

Abridged; the AG News HTML artifact `#39;` is shown as an apostrophe. Full texts are in the notebook output of section 2.11.

| # | Student prediction (P) | Teacher P(true) | Text (start) |
|---|---|---|---|
| 1 | Sci/Tech (0.75) | 0.97 | Wal-Mart Anchors Windows Media Mall — the world's largest software company has teamed with the world's largest retailer … |
| 2 | World (1.00) | 0.92 | Chavez rejects CD as opposition — Venezuela's President Hugo Chavez has announced that he will no longer recognize … |
| 3 | Sci/Tech (0.68) | 0.79 | Nortel to Release Delayed Financial Results — … restated and delayed financial results dating back to 2001 … |
| 4 | World (0.81) | 1.00 | Summer Box Office Hits a High, Despite Lows — … sequels and low-budget comedies that resonated with movie audiences |
| 5 | Sci/Tech (1.00) | 0.90 | Nortel Downsizes Again — … to eliminate an additional 3,500 jobs and fire seven more senior executives … |
