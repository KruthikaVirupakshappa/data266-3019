# AI_USE.md — HW4.a (BERT on Twitter + vLLM) and HW4.5 (GPU Assignment II)

## 1. Which parts did you use an assistant for, and which did you write yourself?

### HW4.5

**Used AI (Claude Code) for:**
- Planning the HW4.5 notebook for Kaggle T4 ×2 against the PDF and the TA's clarifications: the same data as HW4.a, Part C optional, one GPU enough.
- Generating the notebook and its two runner scripts:
  - `hw45_bert.py`: training, batch probes, AMP, gradient checkpointing, accumulation, 8-bit AdamW, DDP, and the NCCL all-reduce benchmark.
  - `hw45_vllm.py`: the serving re-run and the KV-cache sweep.
- A beginner study guide for the assignment (concepts, checklist, interview preparation).

**Did myself:**
- **Requirements and data integrity:**
  - Brought in the TA's clarifications (Part C optional, same data for HW4.a and HW4.5, one GPU enough, record which GPU was used) and made sure the plan followed them.
  - Required that HW4.5 reuse exactly the HW4.a dataset, row range, SEED and split, with no new rows and no reshuffling.
- **Execution:**
  - Set up the Kaggle session myself: GPU T4 ×2, no persistence, environment pinned to the original so the software matched HW4.a, Internet on.
  - Ran every cell of the notebook in order to completion: 23 code cells, 64 separate measurement runs, about 2.5 hours of GPU time.
  - Watched the run throughout. When Part D's first cell went past 30 minutes, I checked whether it was still progressing, and kept the session running instead of interrupting it, so no results were lost.
- **Collecting and checking results:**
  - Downloaded the executed notebook and `hw45_outputs.zip` (using a download-link cell for the zip) and placed them in the repo.
  - Had every output file checked against the deliverables list *before* stopping the session, so anything missing could still be re-run.
- **Records:**
  - Read the GPU quota meter (3 h 23 min of 30 h) and took the session-settings screenshot used as the reservation record.
  - Kept the GPU-hour usage within the free quota.

### HW4.a

**Used AI (Claude Code) for:**
- Checking the course files for the Twitter dataset, SEED and SLICE. None of the PDFs define them. It found the convention I used in my earlier homeworks (SEED = SID4 = 3019, SLICE = SID4 % 1000 = 19) and asked me to confirm it before using it.
- Verifying the structure and label mapping of `cardiffnlp/tweet_eval` (`sentiment`) from the Hugging Face metadata and the downloaded train file before any code was written. This covered the columns, split sizes, `0 = negative / 1 = neutral / 2 = positive`, and the class balance of rows 19–5018.
- Generating the HW4.a notebook:
  - data slicing and the stratified 70/15/15 split
  - `BertTokenizer` → `TensorDataset`
  - the `BertForSequenceClassification` training loop with peak-memory and wall-clock measurement
  - best-epoch tracking, save/reload, and the confusion matrix and per-class metrics
  - the HF-pipeline vs vLLM serving benchmark
- Fixing the Kaggle install failure described below.
- Drafting the five misclassification diagnoses, the latency vs throughput answer, `METRICS.md` and `RUN_LOG.txt` from the outputs of my Kaggle run. `RUN_LOG.txt` is generated from the notebook's recorded cell timestamps and outputs.

**Did myself:**
- **Baseline model:** decided that the HW4.5 baseline must be the BERT Twitter sentiment model. The Shakespeare mini-GPT files in `HW4/` belong to a different assignment and are not used.
- **Dataset:**
  - Chose the dataset, `cardiffnlp/tweet_eval` with the `sentiment` configuration (negative / neutral / positive), since the course files do not name one.
  - Specified a fixed, consecutive 5,000-row slice of the training data.
- **Checks before any code was written:**
  - Required the label mapping and dataset structure to be verified first.
  - Did not let SEED or SLICE be assumed: confirmed SEED = 3019 and SLICE = 19 before they were used.
- **Running and debugging:**
  - Set up Kaggle (GPU T4 ×2, no persistence, environment pinned to the original) and ran the notebook there.
  - When the first attempt failed, captured the error and sent it back.
  - Re-ran the fixed version from the top until it finished with zero errors.
- **Results:** downloaded the executed notebook and all outputs from `/kaggle/working` into the repo.

## 2. Give one specific thing it produced that was wrong — paste the wrong output

The first version of the setup cell installed vLLM and then went straight to the imports:

```python
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

!pip install -q vllm
```

On Kaggle this crashed the very next cell, before any data was loaded:

```
RuntimeError: Detected that PyTorch and TorchAudio were compiled with different CUDA versions.
PyTorch has CUDA version 13.0 whereas TorchAudio has CUDA version 12.8. Please install the
TorchAudio version that matches your PyTorch version.

The above exception was the direct cause of the following exception:

ModuleNotFoundError: Could not import module 'BertForSequenceClassification'.
Are this object's requirements defined correctly?
```

## 3. How did you find out? What did the failure look like?

The first Kaggle run stopped at the import cell (`from transformers import BertForSequenceClassification, ...`)
with the error above, and nothing after it ran. The message blames `BertForSequenceClassification`, but the
traceback shows the real cause. `pip install vllm` had replaced Kaggle's PyTorch with a **CUDA 13.0** build
(2.13.0+cu130), but it left Kaggle's preinstalled **torchaudio**, built for CUDA 12.8, in place.
`transformers` imports torchaudio whenever it is installed, and torchaudio refuses to load against a
PyTorch built for a different CUDA version.

The long red block of pip "dependency conflicts" printed by the install cell was *not* the cause. It lists
Kaggle packages (RAPIDS, Google clients, gradio) that this notebook never imports.

## 4. What did you change, and why does your version work?

1. Right after the vLLM install, `!pip uninstall -y -q torchaudio` removes the mismatched package. No audio is
   used, so nothing needs it, and `transformers` simply skips its audio utilities when torchaudio is absent.
2. A post-install check cell runs in a separate Python process before the kernel imports `torch`. It prints the
   driver, the PyTorch, torchvision, transformers and vLLM versions, `torch.cuda.is_available()` and the arch
   list, and runs a matmul on the GPU. This confirmed the CUDA 13.0 build works on Kaggle's T4: driver
   580.178.04, `sm_75` in the arch list, and the matmul succeeded. If it had not worked, the problem would
   have shown up there instead of halfway through the notebook.

With these two changes, the full notebook ran top to bottom with zero errors (`RUN_LOG.txt`).

---

## HW4.5 — a second example of wrong AI output

### 2. What it produced that was wrong

The Part C code computed a per-step "communication overhead" (DDP step time minus the `no_sync` step time) and turned it
into an "exposed communication bandwidth" column. The executed notebook printed this:

```
   per_gpu_batch  ...  comm_overhead_ms  comm_share_of_step  exposed_comm_bw_gbs  allreduce_ms_microbench
2             32  ...             4.726               0.006               92.657                   108.99
4            128  ...            -1.840              -0.001                  NaN                   108.99
```

A 92.7 GB/s "bandwidth" over a PCIe link, and a negative communication overhead, cannot be real.

### 3. How did you find out?

I compared the numbers with the all-reduce microbenchmark in the cell above. It measured **4.0 GB/s** across the two T4s,
with NCCL routing through host shared memory (`SHM/direct/direct`). A bandwidth 23× the link's maximum, and an overhead
below zero, meant the column was not measuring the link.

**What the column measures instead:** DDP overlaps the gradient all-reduce with the backward pass. At per-GPU batch 32 or more, the step is
≥ 725 ms and the 109 ms all-reduce is almost completely hidden. So the "overhead" is only the few milliseconds that were
not hidden, plus run-to-run noise from the throttled T4 clocks. Dividing 438 MB by that leftover gives a meaningless
number.

### 4. What did you change, and why does that version work?

The executed notebook was left unchanged, so its outputs stay exactly as they were measured. The write-up was changed instead:
- **Bandwidth:** `METRICS.md` and the Part C analysis report the **microbenchmark (4.0 GB/s, 109 ms per full gradient)** as the observed communication bandwidth.
- **Overhead:** they report the per-step overhead only as time and share of the step.
- **Near-zero values:** values within a few ms of zero (32 and 128) are called "fully hidden / noise", and the exposed-bandwidth column is called not meaningful.

This works because the microbenchmark times an isolated all-reduce, with nothing to overlap with, so it measures the link
itself. The DDP-vs-`no_sync` difference answers a different question: how much communication is left uncovered in a
real step.
