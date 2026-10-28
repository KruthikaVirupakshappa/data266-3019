# HW4.a + HW4.5 — BERT on Twitter, vLLM Serving, and GPU Memory/Throughput Engineering

**DATA 266 · Kruthika Virupakshappa** · GPU Assignment II

The assignment has two parts, which build on each other:

- **HW4.a** fine-tunes `bert-base-uncased` to label tweets as negative / neutral / positive. It records peak GPU memory and training time as the **baseline**. It also serves `Qwen/Qwen2.5-1.5B-Instruct` with vLLM and measures latency and throughput (Table HW4.1).
- **HW4.5** keeps that exact setup and measures how it changes:
  - **(A)** with batch size, up to the out-of-memory limit;
  - **(B)** with four memory techniques, each on its own: mixed precision, gradient checkpointing, gradient accumulation, an 8-bit optimizer;
  - **(C)** with two GPUs (DDP);
  - **(D)** with the vLLM benchmark re-run, plus KV-cache memory vs context length;
  - **(E)** as GPU-hours for a full fine-tune, plus a recommended configuration.

**Personal parameters:** SID4 = 3019 · SEED = 3019 · SLICE = 19
**Data (identical in HW4.a and HW4.5):** `cardiffnlp/tweet_eval`, config `sentiment`, rows **19–5018** of `train` (`train[19:5019]`), split 70/15/15 → 3,500 / 750 / 750, stratified, `random_state=3019`. Labels: 0 = negative, 1 = neutral, 2 = positive.
**Hardware:** Kaggle GPU T4 ×2 (Tesla T4, 16 GB, 70 W, no BF16, no FlashAttention-2).

## Results at a glance

**HW4.a baseline** (FP32, batch 32, AdamW lr 2e-5, 4 epochs, one T4):

| Peak memory | Training time | Throughput | Test accuracy | Worst class |
|---|---|---|---|---|
| 3.73 GB | 294.8 s | 47.7 samples/s | 0.689 | negative (recall 0.48) |

**HW4.5 Table HW4.5.1** (GPU 0, batch 32, 4 epochs):

| Technique | Max batch | Samples/s | Peak memory (GB) | Test accuracy |
|---|---|---|---|---|
| Baseline (HW4 settings) | 128 | 47.8 | 3.73 | 0.692 |
| Mixed precision (FP16) | 256 | 149.6 | 3.01 | 0.680 |
| Gradient checkpointing | 512 | 33.9 | **2.08** | 0.691 |
| Gradient accumulation (32 × 8) | effective 256 | 47.9 | 4.17 | 0.563* |
| 8-bit AdamW | 128 | 46.0 | 3.09 | 0.696 |
| **AMP + 8-bit AdamW** | 256 | **153.0** | 2.40 | 0.692 |

*\* Effective batch 256 leaves only 56 optimizer steps. At the same effective batch as a physical batch of 128, accumulation matches it (0.680 vs 0.677) and uses 38% of the memory.*

- **Part A:** max batch is 128 on both T4s; batch 256 runs out of memory. Throughput stops improving after batch 32.
- **Part B:**
  - Apply mixed precision first: it gives 3.1× the throughput and uses less memory.
  - Skip gradient checkpointing on a big card: it is 29% slower.
- **Part C:** two T4s run 1.65× faster than one at per-GPU batch 8, and 2.0× from batch 32 up. Communication goes over PCIe through host memory at 4.0 GB/s, and compute dominates the step time.
- **Part D:**
  - The serving numbers match HW4.a.
  - The HW4.a "batch 8 faster than batch 1" oddity came from GPU heat. Batch 1 was measured on a hot, throttled card.
  - The longest context at batch 8 is 32,768 tokens, limited by the model, not by memory.
- **Part E:** a full fine-tune (45,615 tweets × 4 epochs) costs **1.06 GPU-h** with the baseline settings and **0.33 GPU-h** with AMP + 8-bit AdamW. That combination is the recommended one.
- **Throttling:** the T4s sat at their 70 W power cap and 80–81 °C, at about 800 of 1,590 MHz. That explains the HW4.a epoch-1 speed-up.

Full numbers and explanations are in [`METRICS.md`](METRICS.md).

## What's in this folder

| File / folder | What it is |
|---|---|
| [`Virupakshappa_Kruthika_HW4a.ipynb`](Virupakshappa_Kruthika_HW4a.ipynb) | HW4.a notebook, executed on Kaggle: BERT training, evaluation, misclassified tweets, vLLM demo, serving benchmark |
| [`Virupakshappa_Kruthika_HW4_5.ipynb`](Virupakshappa_Kruthika_HW4_5.ipynb) | HW4.5 notebook, executed on Kaggle: Parts A–E, with an analysis cell after each part |
| [`hw45_bert.py`](hw45_bert.py) | HW4.5 training runner. Modes: `train` (full run), `probe` (does this batch fit?), `bench` (step timing), `allreduce` (GPU-to-GPU bandwidth). Flags: `--amp`, `--grad-ckpt`, `--accum N`, `--optim adamw8bit` |
| [`hw45_vllm.py`](hw45_vllm.py) | HW4.5 Part D runner. Modes: `bench` (Table HW4.1 protocol) and `kv` (KV-cache vs context length) |
| [`METRICS.md`](METRICS.md) | **Main write-up.** Sections 0–8 are HW4.a; then HW4.5 Parts A–E and the HW4.5 summary |
| [`RUN_LOG.txt`](RUN_LOG.txt) | Cell-by-cell log of both runs, generated from the notebooks' timestamps, plus the status of all 64 HW4.5 measurements |
| [`AI_USE.md`](AI_USE.md) | What AI did vs what I did, and two documented AI mistakes (torchaudio crash; impossible "92.7 GB/s" bandwidth) |
| [`GPU_HOURS.md`](GPU_HOURS.md) | GPU-hour record: both sessions, GPU UUIDs, quota used (3 h 23 min of 30 h) |
| [`kaggle_session_settings.png`](kaggle_session_settings.png) | Reservation record: Kaggle settings + quota screenshot |
| [`hw4a_outputs/`](hw4a_outputs/) | HW4.a results: training curves, confusion matrix, per-class metrics, misclassified tweets, serving CSV, split indices, GPU UUID capture |
| [`hw45_outputs/`](hw45_outputs/) | HW4.5 results: one CSV + PNG per part, Table HW4.5.1, both GPU UUID captures, `nvidia_smi_topo.txt`, `hw45_results.json` |
| `hw45_outputs/runs/`, `hw45_outputs/logs/` | Raw evidence: one JSON result + one full log per measurement process (64 each) |

**Figures:** `hw4a_outputs/training_curves.png`, `hw4a_outputs/confusion_matrix.png`, `hw45_outputs/partA_throughput_vs_batch.png`, `partB_techniques.png`, `partC_ddp_scaling.png`, `partD_kv_cache.png`.

**Install gotcha:** `pip install vllm` brings in a CUDA 13 PyTorch, which breaks Kaggle's preinstalled torchaudio (built for CUDA 12.8). The notebooks run `pip uninstall -y torchaudio` right after the install. The red pip "dependency conflicts" block is only a warning.


