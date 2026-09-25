# METRICS — Homework 5: Fine-Tuning an LLM with LoRA (PEFT) on DialogSum

## 0. Personal Parameters

| Parameter | Value | Used in HW5 |
|---|---|---|
| SID4 | 3019 | — |
| SEED | 3019 | Python `random`, NumPy, PyTorch seeds; LoRA init; data order |
| SLICE | 19 | Start index of the training / validation subsets and the test dialogues |
| HP_ID | 1 | Not used (HW5 uses the fixed r=4 / r=16 sweep) |
| CLS_A / CLS_B | 9 / 4 | Not used |

## 1. Environment

| Item | Value |
|---|---|
| Platform | Google Colab |
| GPU | NVIDIA T4 (CUDA) |
| PyTorch | 2.11.0+cu128 |
| PEFT | 0.20.0 |
| Base model | `google/flan-t5-small` (encoder-decoder, 76,961,152 params) |

## 2. Dataset (`neil-code/dialogsum-test`)

| Split | Rows | Unique dialogues | Used |
|---|---|---|---|
| train | 1,999 | 1,999 | `train[19:1019]` → **1,000** training dialogues |
| validation | 499 | 499 | `validation[19:119]` → **100** for validation loss |
| test | 499 | **167** (3 references each; 1 dialogue has 1) | unique #19–20 → **2 demo dialogues**; unique #21–120 → **100 ROUGE dialogues** |

| Tokenization | Value |
|---|---|
| Prompt | `Summarize the following conversation.\n\n{dialogue}\n\nSummary:` |
| Input tokens (train subset) | mean 234, p95 429, max 980 |
| Target tokens (train subset) | mean 40, p95 72, max 155 |
| Max input / target length | 512 / 128 (2.2% of inputs truncated) |

## 3. LoRA Configuration

| Setting | Main run | Experiment run |
|---|---|---|
| rank `r` | 16 | 4 |
| `lora_alpha` | 32 | 8 |
| scaling α/r | 2 | 2 |
| `lora_dropout` | 0.05 | 0.05 |
| target modules | `q`, `v` (48 linear layers: encoder self-attention, decoder self-attention, cross-attention) | same |
| bias | none | none |
| Total parameters | 77,649,280 | 77,133,184 |
| **Trainable parameters** | **688,128 (0.8862%)** | **172,032 (0.2230%)** |
| Adapter file size | 2.77 MB | 0.70 MB |

## 4. Training

| Optimizer | LR | Schedule | Batch size | Epochs | Steps |
|---|---|---|---|---|---|
| AdamW (wd = 0) | 1e-3 | linear, 5% warmup | 8 | 3 | 375 |

Training loss (mean over each 25-step window):

| Step | r=16 | r=4 |
|---|---|---|
| 25 | 2.1722 | 2.3300 |
| 50 | 1.6417 | 1.7201 |
| 75 | 1.5754 | 1.6147 |
| 100 | 1.6624 | 1.6964 |
| 125 | 1.5725 | 1.6007 |
| 150 | 1.5159 | 1.5633 |
| 175 | 1.4994 | 1.5450 |
| 200 | 1.5245 | 1.5686 |
| 225 | 1.4983 | 1.5500 |
| 250 | 1.5336 | 1.5798 |
| 275 | 1.5137 | 1.5761 |
| 300 | 1.4538 | 1.5182 |
| 325 | 1.4845 | 1.5431 |
| 350 | 1.4404 | 1.4999 |
| 375 | **1.4240** | **1.4871** |

Validation loss (100 dialogues):

| Epoch | r=16 | r=4 |
|---|---|---|
| 0 (before training) | 2.6284 | 2.6284 |
| 1 | 1.3627 | 1.3776 |
| 2 | 1.3525 | 1.3730 |
| 3 | **1.3220** | **1.3498** |

| Wall-clock training time (T4) | r=16 | r=4 |
|---|---|---|
| 3 epochs | 111 s | 93 s |

## 5. Before vs After Fine-Tuning (2 demo dialogues, greedy decoding)

| Dialogue | Before (flan-t5-small) | After (LoRA r=16) |
|---|---|---|
| test_19_1 (buying a phone) | I'd like to buy a new phone with a camera and MP3 player. | #Person2# wants to buy a new mobile phone. #Person1# will help #Person2# buy a phone with camera and MP3 player. |
| test_20_1 (new job) | Judy, I'm going to be working for the Post Office. | Judy is working for the Post Office. Frank wants to work for the Post Office. Judy thinks it's a good job. |

| ROUGE (×100, multi-reference) on the 2 demo dialogues | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| Before | 40.06 | 21.97 | 32.37 |
| After (r=16) | **52.45** | **30.71** | **43.51** |

## 6. Rank Experiment: r=4 vs r=16 (100 held-out test dialogues)

| Model | Trainable params | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum | Avg. words |
|---|---|---|---|---|---|---|
| Base flan-t5-small (no FT) | 0 | 13.52 | 3.31 | 12.17 | 12.12 | 7.4 |
| LoRA r=4 (α=8) | 172,032 | **44.08** | **20.19** | **37.64** | **37.64** | 21.1 |
| LoRA r=16 (α=32) | 688,128 | 42.88 | 18.23 | 35.58 | 35.51 | 24.9 |
| Reference summaries | — | — | — | — | — | 18.7 |

**Summary:** LoRA fine-tuning raised ROUGE-L by about 24 points over the base model. r=16 reached a slightly lower loss (train −0.063, val −0.028) but did not produce better summaries: r=4 was about 2 ROUGE points higher, and its outputs were shorter and closer to the reference length. With this data size and model, r=4 is enough. Single seed, 100 dialogues.
