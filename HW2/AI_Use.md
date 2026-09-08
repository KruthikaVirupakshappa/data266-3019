# AI-Use Appendix - Kruthika Virupakshappa

1. Which parts did you use an assistant for, and which did you write yourself?

I used Claude to help me understand and implement two things I hadn't worked with before: the
training-time optimization techniques in Part 3 (activation checkpointing, gradient accumulation,
mixed-precision/`autocast`, and how to correctly measure their speed/memory effects on CUDA vs.
Apple's MPS backend), and the RAG pipeline in Part 2 (wiring an explicit LangChain retriever →
prompt template → LLM pipeline over a FAISS index, instead of a single prebuilt chain). I wrote and
reasoned through the embedding fine-tuning and neighbor-shift analysis in Part 1 myself, and in
Part 2 I wrote the manually-labeled ground-truth keywords, the retrieval-success-rate scoring, and
the failure-diagnostic logic myself. I reviewed, ran, and understood every cell before treating it
as correct.

2. Give one specific thing it produced that was wrong

**Example A — deprecated LangChain import paths.** Claude's first version of the Part 2 RAG pipeline
imported `PromptTemplate` from `langchain.prompts` and `RecursiveCharacterTextSplitter` from
`langchain.text_splitter`, the old, pre-refactor import paths from `langchain`'s single monolithic
package. Running the import cell as originally written failed with:

```
ImportError: cannot import name 'PromptTemplate' from 'langchain.prompts'
ModuleNotFoundError: No module named 'langchain_text_splitters'
```

**Example B — hardcoded, now-retired Gemini model name.** Claude's first version also hardcoded
`GEMINI_MODEL = "gemini-2.5-flash"`. Calling `ChatGoogleGenerativeAI(model=GEMINI_MODEL)` with that
name against my Google AI Studio API key failed at the very first `llm.invoke(...)` call in Section 5
with a 404-style "model not found" response, because Google had already retired
`gemini-2.5-flash` for new API keys/projects by the time I ran this — it's simply not resolvable
anymore, even though it's the version most tutorials and training data reference.

3. How did you find out? What did the failure look like?

For Example A: the notebook's own package-install cell still carries the evidence of this —
`langchain-text-splitters` and `langchain-core` are listed with the trailing comments `# Added for
RecursiveCharacterTextSplitter` and `# Added for PromptTemplate` — they weren't in Claude's original
`required_packages` list at all. The first run installed only `langchain`, `langchain-community`,
`langchain-google-genai`, `langchain-huggingface`, `sentence-transformers`, `faiss-cpu`, and
`wikipedia`, and the very next cell crashed on import before any RAG logic ever ran. This is a
version-skew problem: recent LangChain releases split prompts and text splitters out of the core
`langchain` package into standalone `langchain-core` / `langchain-text-splitters` packages, so code
written against an older LangChain API (which is what a lot of the training data for this kind of
snippet looks like) breaks immediately on a current install.

For Example B: the very first call to the LLM in Section 5 errored out instead of returning an
answer, and the error message named the model as not found / not accessible for my API key. I
double-checked in the Google AI Studio model list and confirmed `gemini-2.5-flash` no longer
appeared as an option for new keys — Google had moved the recommended flash model forward to
`gemini-3.6-flash`.

4. What did you change, and why does your version work?

For Example A: I had Claude add `langchain-text-splitters` and `langchain-core` to the `pip install`
cell and switch the two imports to their current locations — `from langchain_text_splitters import
RecursiveCharacterTextSplitter` and `from langchain_core.prompts import PromptTemplate` (both are
still marked `# Updated import` in the final notebook as a reminder of the fix). I verified the fix by
re-running the cell end-to-end: the imports now succeed, and I could inspect that `RAG_PROMPT` and
`chunks_500_50`/`chunks_1000_100` construct correctly downstream (534 chunks from the baseline
500/50 split, matching the section-2 output).

For Example B: I changed `GEMINI_MODEL` to `"gemini-3.6-flash"`, the model Google's API currently
recommends in place of the retired one, and re-ran Section 5 — the LLM calls succeeded and returned
real answers for all five questions. I also had Claude leave a comment above the constant explaining
*why* the model name was changed and what to do if `gemini-3.6-flash` is itself retired by the time
this notebook is run again (swap in whatever current model name Google's docs list), so the fix
doesn't silently rot the same way the hardcoded `gemini-2.5-flash` did. Both fixes work for the same
underlying reason: they replace an assumption baked into Claude's training data (an older package
layout, an older model name) with whatever the live, currently-installed/currently-available API
surface actually is, verified by actually running the cell rather than trusting that the code looked
plausible.
