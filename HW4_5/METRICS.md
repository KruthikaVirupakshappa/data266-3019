# METRICS — HW4.a (BERT on Twitter + vLLM) and HW4.5 (GPU Assignment II)

This file holds the HW4.a measurements (sections 0–8), which serve as the **HW4.5 baseline**, followed by the HW4.5
results (Parts A–E) and the **HW4.5 summary**. No number here is an HW5 baseline.

## 0. Personal Parameters

| Parameter | Value | Used for |
|---|---|---|
| SID4 | 3019 | — |
| SEED | 3019 | Python `random`, NumPy, PyTorch seeds; 70/15/15 split (`random_state`); training data order; classifier-head init |
| SLICE | 19 (= SID4 % 1000) | First row of the 5,000-row working subset |

## 1. Environment

| Item | Value |
|---|---|
| Platform | Kaggle notebook, accelerator **GPU T4 ×2**; HW4.a uses GPU 0 only (`CUDA_VISIBLE_DEVICES=0`) |
| GPU 0 (used) | Tesla T4, UUID `GPU-b79579af-7974-7223-b345-58dd31bcfdb4`, 15,360 MiB (14.56 GiB usable), compute capability 7.5 |
| GPU 1 (idle) | Tesla T4, UUID `GPU-edea99b0-f5ba-522d-7c8c-45f84d177401` |
| Driver / CUDA | 580.178.04 / CUDA 13.0 |
| Software | Python 3.13.15, PyTorch 2.13.0+cu130, transformers 5.16.1, datasets 4.8.5, vLLM 0.32.0 |
| UUID capture | `hw4a_outputs/nvidia_smi_GPU-b79579af-7974-7223-b345-58dd31bcfdb4.txt` |
| Run | 2026-10-27 23:47:50 → 2026-10-28 00:04:42 UTC (16.9 min, Run All, zero errors) |

## 2. Dataset

| Item | Value |
|---|---|
| Dataset | **`cardiffnlp/tweet_eval`, config `sentiment`** (Hugging Face) |
| Labels | `0 = negative`, `1 = neutral`, `2 = positive` (read from the dataset's `ClassLabel` feature) |
| Source split | `train` (45,615 rows); the official validation/test splits are not used |
| **Exact row range** | **`train[19:5019]` → rows 19–5018 inclusive (5,000 consecutive rows starting at SLICE = 19)** |
| Split | 70/15/15, `train_test_split(random_state=3019, stratify=label)`; row indices saved in `hw4a_outputs/split_indices.csv` |
| Data quality | 0 empty texts, 0 duplicate texts; 540 rows (10.8%) contain literal escape sequences such as `’` (left unchanged, so HW4.5 uses identical data) |

| Split | negative | neutral | positive | total |
|---|---|---|---|---|
| Subset | 771 | 2,292 | 1,937 | 5,000 |
| Train | 540 | 1,604 | 1,356 | 3,500 |
| Validation | 115 | 344 | 291 | 750 |
| Test | 116 | 344 | 290 | 750 |

| Tokenization (`BertTokenizer`, `bert-base-uncased`) | Value |
|---|---|
| Tokens per tweet (incl. `[CLS]`/`[SEP]`) | mean 29.8, p95 43, p99 52, max 89 |
| Max length | 128, padded to fixed length (0.00% truncated) |

## 3. HW4 Settings (the configuration HW4.5 starts from)

| Setting | Value |
|---|---|
| Model | `bert-base-uncased` + `BertForSequenceClassification` head, 109,484,547 parameters |
| Precision | FP32 (no AMP) |
| Batch size | 32 (110 steps/epoch, 440 total) |
| Epochs | 4 |
| Optimizer | `torch.optim.AdamW`, lr 2e-5, weight decay 0.01, gradient clip 1.0 |
| Schedule | Linear decay, 10% warm-up |

## 4. Training Curves (per epoch)

| Epoch | Train loss | Val loss | Val accuracy | Train time (s) | Train samples/s |
|---|---|---|---|---|---|
| 1 | 0.9672 | 0.7903 | 0.6493 | 65.3 | 53.6 |
| 2 | 0.6846 | **0.6993** | 0.6693 | 75.6 | 46.3 |
| 3 | 0.4719 | 0.7622 | **0.6893** | 76.8 | 45.6 |
| 4 | 0.3425 | 0.8022 | 0.6867 | 77.1 | 45.4 |

Figure: `hw4a_outputs/training_curves.png`

- **Validation loss stopped improving after epoch 2.** Validation accuracy peaked one epoch later (epoch 3).
- **Cost of training past it:** epochs 3–4 took **166.0 s of GPU time (52% of the 319.1 s run)**.
  - Validation loss rose 0.6993 → 0.8022 while training loss kept falling to 0.3425, which is overfitting: the model became more confident without becoming more correct.
  - Accuracy barely moved: validation 0.6693 → 0.6867, and test 0.6893 with the best-epoch weights vs 0.6933 with the final weights (+0.4 points, 3 of 750 tweets).
  - **Saved model:** the best-validation-loss (epoch 2) weights, used for all evaluation below.
- **Throughput drop after epoch 1 (not yet explained):** epoch 1 ran at 53.6 samples/s and epochs 2–4 at about 45.5 samples/s, 15% slower with the same work per epoch.
  - **Cause (supported by the HW4.5 clock logs):** clock throttling of the 70 W T4 once it heats up. See the GPU clock behaviour note under HW4.5 Environment and Data.

## 5. Baseline for HW4.5 — Peak Memory and Wall-Clock Time

| Measurement | Value |
|---|---|
| **Peak GPU memory, allocated** (`torch.cuda.max_memory_allocated`) | **3.73 GB** |
| Peak GPU memory, reserved (`torch.cuda.max_memory_reserved`) | 4.10 GB |
| **Wall-clock training time** (4 epochs, optimizer steps only) | **294.8 s** |
| Wall-clock incl. per-epoch validation | 319.1 s |
| Mean training throughput | 47.7 samples/s |
| Mean time per epoch (training only) | 73.7 s |

Memory counters were reset before the model was created, so they include weights, AdamW state, activations
and evaluation. Times are measured with `torch.cuda.synchronize()` around the loop.

## 6. Test-Set Evaluation (750 tweets, reloaded model)

**Test accuracy: 0.6893.** Accuracy before saving and after reloading is identical, and so are all predictions.

Confusion matrix (rows = true, columns = predicted); figure: `hw4a_outputs/confusion_matrix.png`

| true \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 56 | 52 | 8 |
| **neutral** | 26 | 242 | 76 |
| **positive** | 9 | 62 | 219 |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | 0.6154 | **0.4828** | 0.5411 | 116 |
| neutral | 0.6798 | 0.7035 | 0.6914 | 344 |
| positive | 0.7228 | 0.7552 | 0.7386 | 290 |
| macro avg | 0.6726 | 0.6471 | 0.6570 | 750 |

**Worst class: negative** (lowest recall, 0.483). 60 of its 116 tweets are misclassified, 52 as neutral and 8 as positive.

### Five misclassified negative tweets (highest-confidence errors)

| row_idx | Tweet | Predicted (conf.) | Diagnosis |
|---|---|---|---|
| 1551 | @user do you know if Iran has any plans to hang any Gays tomorrow, Christmas Day? #Presstv" | neutral (0.887) | Hostile sarcasm phrased as a polite question with a news hashtag; no negative words, so it reads as a neutral news query. |
| 546 | @user Is it normal that it takes hours to check the email name for creating an microsoft account? 2nd try! | neutral (0.873) | A complaint disguised as a question; the frustration is only implied by "hours" and "2nd try!". |
| 1781 | Happy Valentine’s Day is trending? ?? But... it’s not even February? | positive (0.866) | The literal phrase "Happy Valentine's Day" outweighs the irritated tone; the gold label is arguable (mild confusion). |
| 1768 | @user and please Little Things Vh1 premire only on or after sat. Coz where I’am right doesnt show up Vh1 on the TV! :( please sat. | neutral (0.845) | A plea whose only negative cues are ":(" and "doesnt show up"; the literal `’` escape also splits into noise tokens. |
| 4024 | @user \| Common knowledge! First, it is under development that aided the growth of Boko Haram. You may call it causality." | neutral (0.835) | A political argument with no sentiment words; negativity needs world knowledge and stance, and the gold label is debatable. |

Overall, the model needs explicit negative words: negativity carried by sarcasm, a question, an emoticon or world
knowledge is read as neutral. The zero-shot `Qwen2.5-1.5B-Instruct` prompt (Task 5) labels all five of these
tweets *negative*.

## 7. vLLM Inference — Model and Prompt

| Item | Value |
|---|---|
| Model | `Qwen/Qwen2.5-1.5B-Instruct` (decoder-only, Hugging Face Hub) |
| Precision | FP16 (`dtype="half"`); checkpoint is BF16, but the T4 (CC 7.5) has no BF16 support |
| vLLM engine | V2 model runner, **TRITON_ATTN** attention backend (FlashAttention-2 needs CC ≥ 8.0); `max_model_len=2048`, `gpu_memory_utilization=0.85`, prefix caching off |
| Memory | Weights 2.98 GiB; KV cache 8.3 GiB = **310,960 tokens** (151.8 concurrent 2,048-token requests) |
| Engine start-up | 61.2 s (torch.compile 18.5 s + CUDA graph capture) |
| My prompt | System: "You are a careful annotator of social-media sentiment." User: classify the tweet as negative/neutral/positive and answer as `Label: <label>. Reason: <one sentence>`. Output in `hw4a_outputs/vllm_prompt_demo.csv` |

## 8. Table HW4.1 — Serving Comparison

Workload: 128 new tokens per request, greedy decoding (`min_new_tokens=128` for HF, `ignore_eos=True` for vLLM).
Prompts are test-tweet prompts (mean 89 tokens), with 2 discarded warm-up calls per configuration. Per-request
latency is the wall-clock time of the batch call that contains the request, since all requests in a batch finish
on the same step.

| Configuration | Requests | Tokens/sec | p50 latency (ms) | p95 latency (ms) |
|---|---|---|---|---|
| HF pipeline, batch 1 | 16 | 24.6 | 5,196.9 | 5,246.2 |
| vLLM, batch 1 | 16 | 42.0 | 3,074.1 | 3,287.3 |
| vLLM, batch 8 | 64 | 440.5 | 2,325.8 | 2,332.3 |
| vLLM, batch 32 | 256 | 1,070.0 | 3,816.1 | 3,919.7 |

**Latency vs throughput:**
- **Against the HF baseline,** vLLM's per-request latency is lower at every batch size measured (HF p50 is 5,197 ms), so up to batch 32 it never becomes worse.
- **Against vLLM's own batch 1** (p50 3,074 ms), latency becomes worse at **batch 32** (p50 3,816 ms, +24%), while total throughput is still rising steeply: 42 → 440 → 1,070 tokens/s.
- **Batch 8 anomaly:** batch 8 (2,326 ms) was faster per request than batch 1, which is unexpected for memory-bound decoding. HW4.5 Part D traced it to a measurement flaw: batch 1 was measured on a hot, throttled card.
- **For an interactive application, per-request latency (especially p95) is the number that matters.** Total throughput matters for offline batch work and cost per token.

---

## HW4.5 — Environment and Data

| Item | Value |
|---|---|
| Notebook | `Virupakshappa_Kruthika_HW4_5.ipynb`. Run All, 23 code cells, zero errors, 2026-10-28 01:47:02 → 04:20:30 UTC (2 h 33 min) |
| Platform | Kaggle, accelerator **GPU T4 ×2**. Kaggle assigned different physical cards than in the HW4.a session |
| GPU 0 | Tesla T4, UUID `GPU-221249f1-43ad-ea2e-599d-cb0182694ae1`, 15,360 MiB (14.56 GiB usable), 70 W cap, max SM clock 1,590 MHz |
| GPU 1 | Tesla T4, UUID `GPU-4c4fa887-5558-9314-28cc-0cd89488df2f`, same specification |
| UUID captures | `hw45_outputs/nvidia_smi_GPU-221249f1-….txt`, `hw45_outputs/nvidia_smi_GPU-4c4fa887-….txt`, topology `hw45_outputs/nvidia_smi_topo.txt` |
| Software | Same as HW4.a: driver 580.178.04 / CUDA 13.0, PyTorch 2.13.0+cu130, transformers 5.16.1, vLLM 0.32.0, plus bitsandbytes 0.50.2 |
| **Dataset** | **`cardiffnlp/tweet_eval` (`sentiment`), exact row range `train[19:5019]` = rows 19–5018**, 70/15/15 split with SEED 3019 |
| Same data as HW4.a | Yes. The notebook rebuilt the split and its SHA-256 (`4283a1de…71f3`, over row index, split and label) matched HW4.a's `split_indices.csv`. No rows were re-picked or reshuffled |
| Method | Every measurement runs in its own process (clean memory counters). The SM clock, temperature and power are sampled once per second. Raw results are in `hw45_outputs/runs/*.json` and logs in `hw45_outputs/logs/*.log` |

**GPU clock behaviour.** Every training run held the T4 at about 65 W of its 70 W cap and 80–81 °C. The SM clock averaged 750–850 MHz, far below its 1,590 MHz maximum.
- **This explains the HW4.a epoch-1 speed-up.** The HW4.5 baseline re-run shows it again: 53.5 samples/s in epoch 1, then about 46.1. The run started on a GPU 0 that had been idle while Part A ran on GPU 1.
- **Runs that started on an already-hot card show no epoch-1 jump:** gradient checkpointing (33.6 → 34.0 samples/s) and the 8-bit optimizer (45.6 → 46.0).

## HW4.5 Part A — Batch Scaling to the Memory Wall

HW4.a fine-tune unchanged (FP32, AdamW, lr 2e-5, max length 128), 1 epoch per batch size. Figure: `hw45_outputs/partA_throughput_vs_batch.png`. Data: `partA_batch_scaling.csv`.

| Batch | GPU 0 samples/s | GPU 0 epoch (s) | GPU 1 samples/s | GPU 1 epoch (s) | Peak allocated (GB) | Peak reserved (GB) |
|---|---|---|---|---|---|---|
| 8 | 41.1 | 85.2 | 42.1 | 83.0 | 2.09 | 2.45 |
| 16 | 41.6 | 84.1 | 41.3 | 84.7 | 2.48 | 3.00 |
| 32 | 45.2 | 77.4 | 43.9 | 79.7 | 3.73 | 4.10 |
| 64 | 46.1 | 75.9 | 44.8 | 78.1 | 6.11 | 6.27 |
| 128 | 46.1 | 76.0 | 45.2 | 77.4 | 10.95 | 11.09 |
| 256 | OOM | — | OOM | — | (14.13 when it failed) | — |

- **Largest batch that runs: 128 on both cards.**
- **Knee: batch 32 on both cards.** Beyond it, each doubling adds at most 2%.
  - Across the whole 8 → 128 range, throughput rises only 12%.
  - **Why:** the throttled T4 is already compute-bound in FP32 at small batches (utilisation 99%).
- **Max-batch ratio** = 128 / 128 = **1.00**; **VRAM ratio** = 15,360 / 15,360 MiB = **1.00**.
  - They are equal here only because the two cards are identical.
  - In general the ratios differ because memory = fixed part + per-sample part. Here the fixed part is about 1.70 GB (weights, gradients, AdamW state, CUDA context) and the per-sample part is about 77 MB of activations.
  - So the max batch scales with *(VRAM − fixed memory)*, not with VRAM, and rounding down to a power of two widens the gap.
  - Example: the T4 could hold about (14.56 − 1.70) / 0.077 ≈ 167 samples, but only 128 is reachable by doubling.

## HW4.5 Part B — Memory Techniques, One at a Time

All runs are on GPU 0. Each is a full 4-epoch run at batch 32 with the same data, seed and schedule. Max batch comes from a separate doubling probe.
- **Accuracy:** test accuracy with the best-validation-loss epoch, which was epoch 2 in every 440-step run. With 750 test tweets, the standard error is about ±1.7 points.
- **Baseline re-run vs HW4.a:** 3.73 vs 3.73 GB, 47.8 vs 47.7 samples/s, accuracy 0.692 vs 0.689.

### Table HW4.5.1 — GPU 0 (Tesla T4)

| Technique | Max batch | Throughput (samp/s) | Peak memory (GB) | Eval accuracy | 4-epoch train time (s) |
|---|---|---|---|---|---|
| Baseline (HW4 settings) | 128 | 47.8 | 3.73 | 0.692 | 292.8 |
| Mixed precision (FP16 AMP) | 256 | 149.6 | 3.01 | 0.680 | 93.6 |
| Gradient checkpointing | 512 | 33.9 | 2.08 | 0.691 | 413.3 |
| Gradient accumulation | effective 256 (physical 32 × 8) | 47.9 | 4.17 | 0.563 † | 292.0 |
| 8-bit optimiser (bitsandbytes AdamW8bit) | 128 | 46.0 | 3.09 | 0.696 | 304.4 |
| Best combination (AMP + 8-bit AdamW) | 256 | **153.0** | 2.40 | 0.692 | **91.5** |

*Table HW4.5.1 is reported for GPU 0 only. The TA's clarification says one GPU is enough, and Part A shows the two
identical cards differ by no more than 3% in throughput and not at all in memory.*

† Accumulation to an effective batch of 256 leaves only 56 optimizer steps at the same learning rate. Validation loss was still falling at 0.909, so this run is under-trained. The fair comparison is below.

### Gradient accumulation — same effective batch, same number of optimizer steps

| Run | Effective batch | Optimizer steps | Wall-clock (s) | Peak memory (GB) | Eval accuracy |
|---|---|---|---|---|---|
| Physical batch 128 | 128 | 112 | 301.9 | 10.95 | 0.677 |
| 32 × 4 accumulation | 128 | 112 | 294.2 | 4.17 | 0.680 |
| 32 × 8 accumulation (beyond the wall) | 256 | 56 | 292.0 | 4.17 | 0.563 |

- **Mixed precision:**
  - **Speed:** 3.1× (FP16 runs on the T4's Tensor Cores).
  - **Max batch:** 2× (activation memory per sample 75 → 49 MB).
  - **Memory at batch 32:** only −0.72 GB, because weights, gradients and AdamW state stay FP32.
  - **Accuracy:** −1.2 points, which is within noise. Validation loss was 0.695 vs 0.702.
- **Gradient checkpointing:**
  - **Speed: −29.2%** throughput (an epoch takes 103 s instead of 75 s), because each layer's forward pass is recomputed during the backward pass.
  - **Memory:** −1.65 GB (−44%) and 4× the max batch, with activations per sample 75 → 12 MB.
  - **Accuracy:** unchanged.
- **Gradient accumulation:**
  - **Same effective batch:** reaches the effective batch of 128 at **38% of the memory** (4.17 vs 10.95 GB), with no time penalty (294 vs 302 s for the same 112 steps) and the same accuracy (0.680 vs 0.677).
  - **Beyond the wall:** it also reaches an effective batch of 256, which cannot fit physically, but that needs more steps or a higher learning rate to train well.
- **8-bit optimizer:**
  - **Memory:** −0.65 GB, matching theory (AdamW state 0.88 GB → about 0.22 GB).
  - **Speed:** −3.8%.
  - **Max batch:** unchanged, because activations dominate.
  - **Accuracy:** unchanged.

### Ranking — memory saved per 1% of throughput lost (`partB_ranking_gpu0.csv`)

| Rank | Technique | Compared with | Memory saved (GB) | Throughput change | GB saved per 1% lost |
|---|---|---|---|---|---|
| 1 | Gradient accumulation | physical batch 128 | 6.79 | +2.6% | no cost |
| 2 | Mixed precision | baseline, batch 32 | 0.72 | +212.8% | no cost (faster) |
| 3 | 8-bit optimiser | baseline, batch 32 | 0.65 | −3.8% | 0.17 |
| 4 | Gradient checkpointing | baseline, batch 32 | 1.65 | −29.2% | 0.06 |

- **Apply first: mixed precision.** It saves memory, triples throughput and costs no accuracy.
- **Not worth it on a 32 GB card: gradient checkpointing.**
  - BERT-base needs only about 11 GB even at batch 128, so its memory saving buys nothing there, while it costs 29% of the throughput.
  - The 8-bit optimizer saves only 0.65 GB at this model size, so it is marginal too.

Figure: `hw45_outputs/partB_techniques.png`.

## HW4.5 Part C — Two Cards at Once (DDP)

| Item | Value |
|---|---|
| Pairing | Kaggle GPU T4 ×2: **homogeneous** (2× Tesla T4), **single node** |
| Interconnect path | **PCIe through the CPU host bridge** (`nvidia-smi topo -m`: `PHB`, no NVLink); NCCL transport **`SHM/direct/direct`** (staged through host shared memory, no direct P2P) |
| Observed all-reduce bandwidth | **4.0 GB/s** (≥ 16 MB buffers; bus bandwidth = algorithm bandwidth for 2 ranks); full FP32 gradient, 438 MB: **109 ms** |

| Per-GPU batch | Global batch | 1 GPU (samp/s) | 2 GPUs DDP (samp/s) | Speedup | Scaling efficiency | Comm. overhead / step |
|---|---|---|---|---|---|---|
| 8 | 16 | 38.8 | 63.8 | 1.65× | 0.82 | 41 ms (16% of step) |
| 16 | 32 | 42.2 | 74.4 | 1.76× | 0.88 | 51 ms (12%) |
| 32 | 64 | 44.1 | 87.8 | 1.99× | 1.00 | 5 ms (1%) |
| 64 | 128 | 46.2 | 89.6 | 1.94× | 0.97 | 35 ms (2%) |
| 128 | 256 | 45.3 | 90.7 | 2.00× | 1.00 | ≈ 0 (−2 ms, noise) |

- **Definitions:**
  - **Scaling efficiency** = 2-GPU throughput ÷ (2 × 1-GPU throughput).
  - **Communication overhead** = DDP step time − DDP step time with gradient sync disabled (`no_sync`).
  - Figure: `hw45_outputs/partC_ddp_scaling.png`.
- **Computation dominates at every batch size:** 84% of the step even at per-GPU batch 8, and at least 97% from batch 32 up.
- **Why the overhead is low:**
  - The measured overhead (at most 51 ms) is well below the 109 ms a bare all-reduce of the full gradient takes.
  - DDP all-reduces about 25 MB gradient buckets while the backward pass is still running.
  - At per-GPU batch 8 the backward pass is too short to hide the transfer. From batch 32 up (a step of about 725 ms or more), the transfer is fully hidden.
  - Variations between 0.97 and 1.00 are within the run-to-run noise of the throttled clocks.
- **Multi-GPU is worth it from per-GPU batch 8** (1.65×, efficiency 0.82). It is near-perfect from per-GPU batch 32 (global 64).
- **Two FP32 T4s are still slower than one AMP T4:** 90.7 vs 153 samples/s.

## HW4.5 Part D — Serving, Revisited

Same protocol as Table HW4.1 (Qwen2.5-1.5B-Instruct, FP16, 128 new tokens, greedy, `ignore_eos`, 2 warm-up calls), run on both cards. Batch 1 is measured both first and last. Data: `partD_serving.csv`.

| Configuration | HW4.a (GPU 0) tok/s | p50 ms | p95 ms | HW4.5 GPU 0 tok/s | p50 ms | p95 ms | HW4.5 GPU 1 tok/s | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| vLLM, batch 1 (first) | 42.0 | 3,074 | 3,287 | 44.6 | 2,895 | 3,180 | 67.8 | 1,890 | 1,902 |
| vLLM, batch 8 | 440.5 | 2,326 | 2,332 | 440.7 | 2,323 | 2,336 | 468.2 | 2,187 | 2,207 |
| vLLM, batch 32 | 1,070.0 | 3,816 | 3,920 | 1,091.2 | 3,740 | 3,844 | 1,146.0 | 3,562 | 3,652 |
| vLLM, batch 1 (repeat, last) | — | — | — | 44.7 | 2,872 | 2,901 | 43.5 | 2,908 | 3,394 |

- **Compared with HW4.a: no substantial difference.**
  - On GPU 0: batch 8 is within 0.1%, batch 32 is 2% faster, and batch 1 is 6% faster.
  - Hardware model, precision (FP16), vLLM 0.32.0 and the KV pool (310,960 tokens, 8.3 GiB) are all unchanged.
  - GPU 1 is 5–6% faster at batch 8 and 32, because it was cooler at the start.
- **The HW4.a batch-1 vs batch-8 anomaly was a measurement flaw:** the GPU's thermal state was not controlled. The per-call latencies show this:
  - **GPU 1, batch 1 first (cool card, idle about 37 min):** steady at 1,873–1,907 ms. Batch 1 (1,890 ms) is then faster than batch 8 (2,187 ms), the expected order.
  - **GPU 1, batch 1 repeated after the larger batches:** climbs from 2,557 to 3,461 ms (+85%).
  - **GPU 0, batch 1 first (hot from Part C):** climbs from 2,452 to 3,189 ms.
  - In HW4.a, batch 1 was measured right after training, on a hot card.
  - **Limitation:** the vLLM runs did not log SM clocks. The link to clock speed is supported by the training runs' clock logs.

### KV cache vs context length (batch 8) — `partD_kv_cache.csv`, `partD_kv_cache.png`

KV cache per token is 2 (K, V) × 28 layers × 2 KV heads × 128 head dim × 2 bytes = **28,672 B (28 KiB)**.

| Context (tokens) | KV per request (GiB) | KV for batch 8 (GiB) | Share of 8.3 GiB pool | Status (both cards) | Time GPU 0 / GPU 1 (s) |
|---|---|---|---|---|---|
| 1,024 | 0.027 | 0.22 | 3% | ok | 3.9 / 3.9 |
| 2,048 | 0.055 | 0.44 | 5% | ok | 7.9 / 7.9 |
| 4,096 | 0.109 | 0.88 | 11% | ok | 26.0 / 26.2 |
| 8,192 | 0.219 | 1.75 | 21% | ok | 89.8 / 89.9 |
| 16,384 | 0.438 | 3.50 | 42% | ok | 339.8 / 340.8 |
| 32,768 | 0.875 | 7.00 | 84% | ok | 1,322.3 / 1,324.8 |

- **Longest context at batch 8: 32,768 tokens on both cards.**
  - The pool holds 310,960 tokens, so memory alone would allow 310,960 / 8 = 38,870 tokens per request.
  - The binding limit is the model's maximum position (32,768), not memory.
- **Time grows about 4× per doubling at long contexts.** Prefill attention is quadratic in context length, and the T4 (compute capability 7.5) runs Triton attention instead of FlashAttention-2.

## HW4.5 Part E — GPU-Hours and Recommendation

**GPU-hours for one full fine-tune.** A full fine-tune is the HW4 recipe (4 epochs) on the entire `tweet_eval` sentiment training split: 45,615 tweets × 4 = 182,460 samples. Data: `partE_gpu_hours.csv`.

GPU-hours = 182,460 samples ÷ throughput (samples/s) ÷ 3,600 × number of GPUs

| Configuration | Samples/s | Calculation | GPU-hours |
|---|---|---|---|
| Baseline (HW4 settings), 1× T4 | 47.8 | 182,460 / 47.8 = 3,816 s = 1.06 h × 1 | **1.06** |
| AMP + 8-bit AdamW, 1× T4 | 153.0 | 182,460 / 153.0 = 1,193 s = 0.33 h × 1 | **0.33** |
| DDP 2× T4, FP32, per-GPU batch 128 | 90.7 | 182,460 / 90.7 = 2,012 s = 0.56 h × 2 | **1.12** |

**Recommended configuration: AMP (FP16) + 8-bit AdamW, batch 32, one T4, about 0.33 GPU-hours.**
- **Speed:** it is the fastest configuration measured, 3.2× the baseline.
- **Memory:** 2.40 GB peak.
- **Accuracy:** it matches the baseline exactly (0.692).
- **No retuning:** it keeps the HW4 batch size, learning rate and schedule.
- **Why not a bigger batch:** batch 256 runs about 36% faster but takes 8× fewer optimizer steps, and fewer steps lowered accuracy in Parts A and B.
- **Why not DDP:** measured FP32 DDP costs more than three times as many GPU-hours. AMP combined with DDP was not measured.

## HW4.5 Summary

*Batch 32, 4 epochs, 3,500 training tweets, Tesla T4 (GPU 0). This is the HW4.5 summary only; it is not an HW5 baseline.*

| Category | Configuration | Value | HW4 baseline |
|---|---|---|---|
| **Best peak memory** | Gradient checkpointing | **2.08 GB** peak allocated (29% slower) | 3.73 GB |
| **Best throughput** | AMP + 8-bit AdamW | **153.0 samples/s** (207.6 at its max batch of 256) | 47.8 samples/s |
| **Best wall-clock** | AMP + 8-bit AdamW | **91.5 s** for 4 epochs (training only) | 292.8 s |
| Accuracy of the recommended configuration | AMP + 8-bit AdamW | 0.692 test accuracy | 0.692 |
| Full fine-tune cost (recommended configuration) | AMP + 8-bit AdamW | 0.33 GPU-hours | 1.06 GPU-hours |
