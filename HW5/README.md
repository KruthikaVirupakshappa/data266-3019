# HW5 — Fine-Tuning an LLM with LoRA (PEFT) on DialogSum

**DATA 266 · Kruthika Virupakshappa**

This homework fine-tunes `google/flan-t5-small` (77M parameters) to summarize dialogues from the DialogSum dataset (`neil-code/dialogsum-test`), using LoRA via Hugging Face PEFT. It compares the summaries before and after fine-tuning, then compares LoRA rank r=4 with r=16.

## Results at a glance

| Model | Trainable params | ROUGE-1 | ROUGE-2 | ROUGE-L | Final val loss |
|---|---|---|---|---|---|
| Base flan-t5-small (no fine-tuning) | 0 | 13.52 | 3.31 | 12.17 | — |
| LoRA r=4 (α=8) | 172,032 (0.22%) | **44.08** | **20.19** | **37.64** | 1.3498 |
| LoRA r=16 (α=32) | 688,128 (0.89%) | 42.88 | 18.23 | 35.58 | **1.3220** |

*ROUGE (×100) is measured on 100 held-out test dialogues, each scored against all 3 of its reference summaries.*

- **Fine-tuning:** LoRA raised ROUGE-L by about 24 points while training less than 1% of the model's parameters. The base model mostly copied a line of the dialogue in the first person. The fine-tuned model writes third-person summaries in the DialogSum style, with `#Person1#`/`#Person2#` tags.
- **Rank:** r=16 reached a slightly lower loss, but r=4 scored about 2 points higher on ROUGE. r=16's summaries were longer and more often added details that are not in the dialogue. For 1,000 training examples on a 77M model, r=4 is enough.

