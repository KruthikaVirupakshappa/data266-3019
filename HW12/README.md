# HW12 — Model Compression: GPTQ Quantization and Knowledge Distillation

**DATA 266 · Kruthika Virupakshappa**

---

> Two separate compression experiments on one NVIDIA A100-40GB. **Part 1:** `Qwen/Qwen2.5-1.5B-Instruct` (fp16) was quantized to 4-bit with
> GPTQ, calibrated on Wikitext-2 train. Wikitext-2 test perplexity rises from 8.54 to **9.05 (+6.0 %)**. Size on disk falls from 3,087 to **1,150 MB**
> and peak GPU memory from 3.27 to **1.32 GB**. At batch 1, generation is **1.40× slower** (33.3 → 46.8 ms per token), because this workload is limited
> by kernel-launch overhead, not memory bandwidth. **Part 2:** a fine-tuned BERT-base teacher (94.43 % on AG News) was distilled into
> `distilbert-base-uncased`. The best student (T = 10, α = 0.5, chosen on a held-out validation split) reaches **94.49 %** with 61 % of the parameters,
> **2.0× lower p50 latency** (8.44 → 4.19 ms) and 1.86× the throughput. Temperature and α change accuracy by less than ~2 standard errors, and a hard-label-only
> student also matches the teacher (94.70 %). **Business** is the class that degrades most (−1.21 points), mostly toward Sci/Tech.

---

## 1. The idea

Both techniques make a model cheaper to run, but they change different things:

```
GPTQ (post-training quantization)            Knowledge distillation
-------------------------------------        -------------------------------------------
same architecture, same 1.54 B params        new, smaller architecture (12 -> 6 layers)
weights fp16 -> 4-bit ints + fp16 scale       student trained to imitate the teacher:
  per group of 128                              loss = a*CE(y, s) + (1-a)*T^2*KL(t/T || s/T)
layer-by-layer error-compensating rounding    soft targets carry the teacher's class similarities
on a small calibration set; no training       needs training data + teacher logits
```

The assignment asks to keep the two comparisons **separate** (different models and tasks), so the base vs. GPTQ LLM is compared on Wikitext-2 and
the teacher vs. student on AG News. No accuracy values cross between the parts.

## 2. What the notebook does

| Section | Content |
|---|---|
| 0 Setup | Install `optimum==2.3.0` and `gptqmodel==7.10.0` (newest GPTQModel that supports Colab's torch 2.14); SID4 = 3019, SEED = 3019, HP_ID = 1 (recorded, not used) |
| 1.1 Data | Wikitext-2 raw: 299,078 test tokens for evaluation; 128 × 512-token calibration windows drawn from the **train** split |
| 1.2 Helpers | Sliding-window perplexity (2,048 context, stride 512, every token scored once); latency = 128-token prompt → 64 greedy tokens, batch 1, 5 warm-up + 30 timed runs |
| 1.3 Base | fp16 model at commit `989aa79…`: latency, peak memory, perplexity, saved size |
| 1.4 GPTQ | `GPTQConfig(bits=4, group_size=128, desc_act=False, sym=True)` → quantize → save → **reload from disk** → same measurements |
| 1.5 | Table HW12.1 plus detail table and plots |
| 2.1–2.3 | Locate and load the provided teacher (`.7z` from Drive), check its label order, compute logits for all 120,000 training samples (75 s) |
| 2.4–2.6 | 114,000 train / 6,000 validation split; distillation loss with T² scaling; training loop (fresh student and the same seed for every run) |
| 2.7–2.8 | Temperature sweep T ∈ {1, 2, 5, 10} at α = 0.5 → best T by validation; α ∈ {0.25, 0.5, 0.75} at that T |
| 2.9 | Extension: hard-label-only student (α = 1); sample training log, summary of all runs, loss curves |
| 2.10 | Table HW12.2: teacher vs. best student, both reloaded from saved checkpoints, fp32 |
| 2.11 | Per-class accuracy, confusion matrices, five teacher-right / student-wrong examples from the most-degraded class |
| 3 | Measurement and analysis: quantization vs. distillation |

## 3. Part 1 results — GPTQ on Qwen2.5-1.5B-Instruct

**Table HW12.1 — same LLM, same Wikitext-2 evaluation, same A100**

| Configuration | Quality metric: Wikitext-2 PPL (eval loss) | p50 / p95 latency (ms) | Peak memory (GB) | Size on disk (MB) |
|---|---|---|---|---|
| Base LLM (fp16) | 8.539 (2.1446) | 2134.0 / 2160.8 | 3.27 | 3,087.5 |
| GPTQ-quantized LLM (4-bit, g128) | 9.051 (2.2029) | 2992.2 / 3041.0 | 1.32 | 1,149.9 |

Latency = one request: a 128-token prompt plus 64 generated tokens at batch 1.

**Findings**

1. **The quality cost is small:** +6.0 % perplexity (+0.058 nats of eval loss per token), and the continuations stay fluent.
2. **2.7× smaller, not 4×.** The 196 quantized linear layers shrink 3.85×. Qwen2.5's **tied embedding / LM head (233 M parameters, 467 MB) stays fp16**
   and makes up about 41 % of the GPTQ file. An estimate from the architecture (681 MB of 4-bit linear layers + 467 MB embedding) matches the measured 1,150 MB.
3. **Slower at batch 1.** A 512-token prefill (33.4 ms) costs the same as one decode step (33.3 ms), and reading the weights would take only ≈2 ms. So
   each forward pass is limited by kernel-launch and Python overhead, not by memory bandwidth. 4-bit saves bandwidth that is not the bottleneck, while
   the Marlin kernel adds ≈13 ms of work per forward pass.
4. GPTQ took **3.5 minutes** (peak 4.76 GB) with no gradient training. Its speed advantage would need a bandwidth-bound setting (bigger model, batching,
   CUDA graphs or vLLM), which was not measured here.

## 4. Part 2 results — distilling BERT-base into DistilBERT on AG News

**Table HW12.2 — same AG News test set (7,600), same A100, fp32**

| Configuration | Accuracy | p50 / p95 latency (ms) | Peak memory (GB) | Size on disk (MB) |
|---|---|---|---|---|
| Teacher (BERT-base, 109.5 M params) | 0.9443 | 8.44 / 9.01 | 0.461 | 438.0 |
| Best distilled student (DistilBERT, 67.0 M; T = 10, α = 0.5) | 0.9449 | 4.19 / 4.52 | 0.291 | 267.8 |

Latency = one news item at batch 1 (300 fixed test items). Throughput over the full test set at batch 256: 1,679 vs 3,123 samples/s (1.86×).

**Sweeps (accuracy in %, one seed each; one standard error ≈ 0.26 points)**

| Run | T | α | validation | test |
|---|---|---|---|---|
| T sweep | 1 | 0.5 | 95.48 | 94.87 |
| | 2 | 0.5 | 95.50 | 94.72 |
| | 5 | 0.5 | 95.70 | **94.99** |
| | **10** | 0.5 | **95.80** | 94.49 |
| α sweep | 10 | 0.25 | 95.60 | 94.71 |
| | 10 | **0.5** | **95.80** | 94.49 |
| | 10 | 0.75 | 95.68 | 94.75 |
| Extension: CE only | — | 1.0 | 95.62 | 94.70 |

**Per-class test accuracy**

| class | teacher | student | change (pts) |
|---|---|---|---|
| World | 94.89 | 95.74 | +0.84 |
| Sports | 98.84 | 98.79 | −0.05 |
| **Business** | 91.37 | 90.16 | **−1.21** |
| Sci/Tech | 92.63 | 93.26 | +0.63 |

**Findings**

1. **The student matches the teacher** (94.49 vs 94.43 %) at 0.61× size, 2.0× lower latency and 0.63× peak memory.
2. **Temperature and α matter little here.** Validation accuracy rises steadily with T, so T = 10 is selected, but the test ranking differs (T = 5 is best on
   test). All runs fall within ~2 standard errors. The teacher is very confident (mean top-1 probability 0.995 at T = 1), so soft targets only carry
   extra information at T = 5–10.
3. **A hard-label-only student does just as well** (94.70 %). On this dataset the gain comes from the smaller pretrained architecture, not from the soft
   targets. The teacher (98.95 % train, 94.43 % test) is only slightly stronger than DistilBERT fine-tuned on its own.
4. **Business degrades most.** 42 of the 57 teacher-right / student-wrong Business items go to Sci/Tech and 15 to World. The five sampled examples are
   business *events* (results, layoffs, a retail partnership, box-office revenue) about **tech companies** (Nortel, Microsoft) or **politics or entertainment**
   (Chávez, Hollywood). The student follows the topic words, often with high confidence; the teacher follows the financial framing. The student's
   Business precision rises (0.928 vs 0.916), so the boundary moved rather than the class being lost.

## 5. Quantization vs. distillation (analysis Q5)

GPTQ needed no training. It cut the LLM's disk size 2.7× and peak memory 2.5× for +6 % perplexity, but made batch-1 generation 1.40× slower.
Distillation needed training runs and saved less memory (0.61× disk, 0.63× peak), but halved latency, because it removes sequential layers.
**Latency-bound deployment → try distillation first** (fewer layers help on any hardware; the speed benefit of quantization depends on the kernel
and on being bandwidth-bound). **Memory-bound deployment → try GPTQ first** (2.7× smaller in minutes, no labels needed). The two can be combined.

## 6. Design decisions

| Decision | Why |
|---|---|
| `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | The PDF does not name the LLM and the Demo 12 notebooks are about agents. Same model as HW4.5; quantizes in minutes on one GPU. The commit is pinned for both runs |
| Calibration on Wikitext-2 **train**, evaluation on **test** | Calibration never sees the evaluation text |
| GPTQ model saved and **reloaded** before measuring | Both models are measured from a clean load, the same way |
| `desc_act=False`, group size 128, symmetric | Standard GPTQ settings that keep the fast Marlin / ExLlama kernels usable |
| Latency as end-to-end generation (128 → 64 tokens), plus prefill | Covers a typical request; prefill vs. decode explains *why* GPTQ was slower |
| Validation split (1,500 per class) to choose T and α | The test set is only reported, never used for selection |
| KL term multiplied by T² | Standard (Hinton et al.): keeps the size of the KL gradient independent of T, so changing T does not silently re-weight α |
| Same seed, fresh pretrained student and identical data order for every run | Only T or α changes between runs, as the assignment requires |
| All evaluation in fp32, training in bf16 autocast | Accuracies in the sweeps and in Table HW12.2 are directly comparable |
| CE-only student as an extension | Separates "smaller architecture" from "distillation" as the source of the result |

## 7. Limitations

* One seed per configuration. Differences between temperatures and α values are within ~2 standard errors, so the "best" T and α are not reliably better than the others.
* GPTQ latency was measured only at batch 1 with Transformers `generate` on a 1.5 B model. Larger batches, larger models or an optimized serving stack could reverse the speed result.
* Peak memory is `torch.cuda.max_memory_allocated` (PyTorch tensors), not the total GPU memory reserved by the process.
* The HW12_outputs CSV / JSON files written by the notebook stayed in the Colab session. The figures in `HW12_outputs/` were extracted from the executed notebook, and every number above comes from its printed outputs.

## 8. Files

| File | Description |
|---|---|
| `Virupakshappa_Kruthika_HW12.ipynb` | Executed notebook (Colab A100) with findings and analysis |
| `HW12_outputs/` | Figures from the run |
| `METRICS.md` | All numbers in one place |
| `RUN_LOG.txt` | Environment and what happened before, during and after the run |
| `AI_USE.md` | How an AI assistant was used |
| `DEMO-12/` | Course demos for this week (agents / function calling; not used by HW12) |
