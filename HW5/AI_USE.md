# AI_USE.md — Homework 5: Fine-Tuning an LLM with LoRA (PEFT) on DialogSum

## 1. Which parts did you use an assistant for, and which did you write yourself?

**Used AI (Claude Code) for:**
- Generating the notebook structure and code for all seven tasks, using the provided `Demo_5_LoRA.ipynb` as the reference pattern. This includes the data preparation with the instruction prompt, baseline inference, the `LoraConfig` / `get_peft_model` setup, the PyTorch training loop with per-step and per-epoch loss logging, reloading and merging the saved adapter, the ROUGE evaluation, and the r=4 vs r=16 experiment.
- Adapting the demo to this task. The demo fine-tunes a decoder-only model (Mistral-7B, 8-bit, `CAUSAL_LM`) on quotes. This homework uses an encoder-decoder model (`flan-t5-small`, `SEQ_2_SEQ_LM`), so the LoRA target modules are T5's `q`/`v` rather than `q_proj`/`v_proj`, and the collator is `DataCollatorForSeq2Seq` instead of a causal-LM collator.
- Drafting the written analysis for Tasks 6 and 7 from the outputs of my Colab run, and generating `METRICS.md` and `RUN_LOG.txt` from the notebook's saved outputs.

**Did myself:**
- Ran the full notebook on Google Colab (T4 GPU) and fixed the Colab-specific `torchao` import error that came up there (see below).
- Reviewed the generated summaries and ROUGE tables, and checked that the written conclusions match the printed numbers. For example, r=16 has the lower loss but r=4 has the higher ROUGE.

## 2. Give one specific thing it produced that was wrong — paste the wrong output

The first version of the data preparation picked the two "demo" dialogues and the 100 ROUGE dialogues by row index from the test split:

```python
demo_ds  = processed["test"].select(range(SLICE, SLICE + 2))
eval_ds  = processed["test"].select(range(SLICE + 2, SLICE + 2 + N_EVAL))
```

That looks reasonable, but in `neil-code/dialogsum-test` the **test split repeats every dialogue three times**, once per human-written reference summary (`test_k_1`, `test_k_2`, `test_k_3`). So the "two different dialogues" for Tasks 2, 5 and 6 were actually **the same conversation**:

```
=============== Demo dialogue 1  (id=test_6_2) ===============
#Person1#: What's wrong with you? Why are you scratching so much?
...
REFERENCE SUMMARY : #Person1# suspects that #Person2# has chicken pox and wants to keep away from #Person2#. #Person2# thinks #Person1# is exaggerating.
BASELINE (no FT)  : Talk to your doctor.

=============== Demo dialogue 2  (id=test_6_3) ===============
#Person1#: What's wrong with you? Why are you scratching so much?
...
REFERENCE SUMMARY : #Person1# thinks #Person2# has chicken pox and warns #Person2# about the possible hazards but #Person2# thinks it will be fine.
BASELINE (no FT)  : Talk to your doctor.
```

The same problem affected the Task 7 ROUGE set. Its "most different" examples were three copies of one dialogue with identical predictions:

```
--- held-out example 48 ... REFERENCE : #Person1# congratulates Tom for achieving the Nobel Prize.
--- held-out example 50 ... REFERENCE : #Person2# tells Tom he won the Nobel Prize.
--- held-out example 49 ... REFERENCE : #Person1# tells Tom that his novel has won the Nobel Prize.
    LoRA r=4  : Tom and #Person1# celebrate the Nobel Prize.   (identical for all three)
```

A second, smaller problem in the same run was that generation was capped at `max_new_tokens=80`, which cut the r=16 summary off mid-sentence: `"... #Person2# thinks #Person1# will go take an"`.

## 3. How did you find out? What did the failure look like?

Nothing crashed. The notebook ran from start to finish and every number looked plausible. The problem only showed up when reading the printed outputs: "Demo dialogue 1" and "Demo dialogue 2" had the same dialogue text and exactly the same generated summary, and their ids (`test_6_2`, `test_6_3`) differed only in the last digit. Counting unique dialogues per split confirmed it: `train` 1,999 → 1,999 unique, `validation` 499 → 499 unique, but `test` 499 → **167 unique**. This mattered for the results:
- The before/after comparison really covered only one dialogue.
- Each dialogue in the ROUGE set counted up to three times, each time against only one of its three references.

The truncation was visible in the same output: the r=16 summary ended with "take an".

## 4. What did you change, and why does your version work?

The fix (made with the assistant after the first run) groups the test split by dialogue text, so each conversation appears exactly once and keeps all of its reference summaries:

```python
test_unique = (test_df.groupby("dialogue", sort=False)
               .agg(id=("id", "first"), topic=("topic", "first"),
                    input=("input", "first"), refs=("summary", list))
               .reset_index())
demo_df = test_unique.iloc[SLICE:SLICE + 2]
eval_df = test_unique.iloc[SLICE + 2:SLICE + 2 + N_EVAL]
```

ROUGE is now computed with **multiple references**: `references` is a list of 3 summaries per prediction, and the `evaluate` ROUGE metric scores each prediction against its best-matching reference. `max_new_tokens` was also raised to 128 to match the 128-token target length used in training.

This works because the two demo dialogues are now genuinely different conversations (`test_19_1` buying a phone, `test_20_1` a new job). The 100 ROUGE dialogues are 100 distinct conversations that do not overlap with the demo pair. And no summary is judged against only one of several equally valid human summaries.

**Also: a Colab environment error.** On Colab, `get_peft_model` failed with `ImportError: Found an incompatible version of torchao. Found version 0.10.0, but only versions above 0.16.0 are supported`. Colab ships an old `torchao` that the latest PEFT rejects at import time, even though this notebook never uses `torchao`. I fixed it by adding `!pip uninstall -y torchao` before `!pip install -q peft evaluate rouge_score`, then restarting the session and re-running every cell from the top.
