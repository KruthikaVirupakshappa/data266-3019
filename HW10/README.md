# HW10 — Improving RAG with Reranking, Chunking, and Conversational Memory

**DATA 266 · Kruthika Virupakshappa**

---

> I built a retrieval-augmented generation (RAG) pipeline over the first 100 full-text arXiv papers of
> `ccdv/arxiv-summarization` and measured three improvements to plain vector search. I tested two chunking strategies (fixed-size vs semantic),
> cross-encoder reranking, and conversational memory for follow-up questions. **Memory had the largest effect.** For follow-ups such as
> *"What extra resources does the scheme need?"*, it raised the share of relevant chunks found in the top 20 from 0.55 to 0.94.
> **Reranking** gave the most consistent precision gain (P@3 0.78 → 0.89). **Semantic chunking** gave the most consistent recall gain
> (R@5 0.49 → 0.60 with reranking). Two results went the wrong way, and both are documented: the reranker preferred a paper's reference list over its
> actual text (Q4), and one LLM rewrite added so much detail that retrieval got worse (C3).

Notebook: [`Virupakshappa_Kruthika_HW10.ipynb`](Virupakshappa_Kruthika_HW10.ipynb) · numbers: [`METRICS.md`](METRICS.md) ·
outputs: [`HW10_outputs/`](HW10_outputs/)

---

## 1. The problem

An LLM only knows what was in its training data. RAG adds **source knowledge** at question time: it finds passages relevant to the question in
an external collection and pastes them into the prompt. The Demo 10 notebooks built the basic version. They embedded short abstracts, stored
them in Pinecone or Chroma, took the top 3 by similarity, and sent them to Gemini.

This homework uses **full papers** (on average 31 k characters after cleaning, up to 155 k), which creates three new problems:

| Problem | Technique tested | Comparison |
|---|---|---|
| A paper is far too long to embed as one vector, so it must be cut into chunks, and *where* it is cut matters | Two chunking strategies | fixed-size vs semantic |
| A single similarity vector per chunk is a rough match, so the best chunk is often not ranked first | Cross-encoder reranking | without vs with |
| Follow-up questions ("Which topologies performed best?") do not say what they refer to | Conversational memory | raw follow-up vs history-aware query |

## 2. The pipeline

```
INGESTION (once)
  ccdv/arxiv-summarization, config "document", train[:100]
    └─ preprocess: remove @xmath / @xcite / [ sec : … ] artefacts, fix spacing          3.64 M → 3.10 M chars
        ├─ Strategy A: RecursiveCharacterTextSplitter, 1000 chars, 200 overlap            3,902 chunks
        └─ Strategy B: sentences → embeddings → cut where topic shifts (400–1500 chars)   3,274 chunks
            └─ embed with mixedbread-ai/mxbai-embed-large-v1 (1024-d, fp16 on T4)
                └─ ChromaDB PersistentClient, cosine: collections arxiv_fixed / arxiv_semantic

QUERY TIME
  user turn ─► ConversationMemory (LangChain InMemoryChatMessageHistory, last 3 turns)
            ─► query: none (raw) | concat (previous question + follow-up) | rewrite (Gemini standalone query)
            ─► vector search, top 20 ─► [optional] cross-encoder rerank (BAAI/bge-reranker-base)
            ─► top-K chunks ─► augmented prompt ─► Gemini (gemini-3.1-flash-lite) ─► answer stored in memory

EVALUATION
  16 queries (8 single-turn + 4 two-turn conversations), rule-based relevance + manual check
  P@K, R@K (K = 3, 5, 10), MRR, pool recall@20; grid {fixed, semantic} × {no rerank, rerank} × memory modes
```

## 3. Concepts, one by one

### 3.1 Preprocessing
The dataset's text is lower-cased and full of LaTeX conversion artefacts: `@xmath12` stands for a formula, `@xcite` for a citation, and
`[ sec : intro ]` for a cross-reference. There are also spaces before punctuation and around hyphens (`non - volatile`). None of this carries meaning, and it adds
noise to the embeddings and the keyword relevance rules, so it is removed. About 15% of the characters go. Reference lists were **not** removed.
That turned out to matter (§4.1).

### 3.2 Chunking
- **Fixed-size (A).** Cut every 1,000 characters at a space, with 200 characters of overlap so that a sentence split at a boundary also appears
  whole in the next chunk. It is simple and gives even sizes, but the boundaries ignore meaning: only 6.4% of chunks end at the end of a sentence.
- **Semantic (B).** Split the paper into sentences and embed each one. Average each sentence's embedding with its neighbours (window of 1) and
  measure the cosine distance between consecutive sentences. A new chunk starts where that distance is above the paper's 80th percentile,
  i.e. where the topic shifts. Chunks are kept to 400–1,500 characters so that average chunk length matches Strategy A. The comparison is then
  about *where* the cuts fall, not how long the chunks are. 98.5% of semantic chunks end on a sentence boundary.

### 3.3 Embeddings and the vector database
`mxbai-embed-large-v1` (the Demo 10 embedder) maps each chunk to a normalised 1,024-d vector. Queries get the model's instruction prefix
(*"Represent this sentence for searching relevant passages: "*). This is a **bi-encoder**: query and chunk are embedded separately and compared
by cosine similarity. That is fast enough to search thousands of chunks, but it only captures similarity roughly.
ChromaDB runs inside the Colab process (no server or API key), with one collection per chunking strategy.

### 3.4 Reranking
A **cross-encoder** (`BAAI/bge-reranker-base`) reads the query and a chunk *together* in one transformer pass and outputs a relevance score.
Because it can attend across both texts it matches more precisely, but it is too slow to run on every chunk. So the vector database returns a
candidate pool of 20 and the cross-encoder reorders only those. Reranking can only reorder the pool, so pool recall@20 is the upper limit on what it can achieve.

### 3.5 Conversational memory
`ConversationMemory` stores the dialogue in a LangChain `InMemoryChatMessageHistory` and uses the last 3 turns in two places:
- **Retrieval.** The follow-up is turned into a search query in one of three ways:
  - `none`: the raw follow-up;
  - `concat`: the previous user question plus the follow-up, with no LLM call;
  - `rewrite`: Gemini rewrites the follow-up into a standalone query, resolving words like "it" and "them" from the history.
- **Generation.** The history is placed before the augmented prompt so the answer stays consistent with earlier turns.

Only the user's question is saved to memory, not the long augmented prompt, so the history stays short.

### 3.6 Evaluation metrics
For a ranked list and the set *R* of relevant chunks:
- **Precision@K** = relevant chunks in the top K / K. *How much of what I show is useful?*
- **Recall@K** = relevant chunks in the top K / |R|. *How much of the useful text did I find?*
- **MRR** = mean of 1 / rank of the first relevant chunk (0 if none is in the top 10). *How soon does the first useful chunk appear?*
- **Pool recall@20** (diagnostic) = recall of the 20 vector-search candidates, the upper limit on what reranking can reach.

**Relevance.** Each query targets one *gold* paper. A chunk counts as relevant if it comes from the gold paper **and** contains at least one term
from every term group written for the query. For example, *"Which topologies performed best?"* requires `kautz` or `de-bruijn`, the topologies the paper
reports as best. A rule is used because the two strategies produce different chunks and Recall@K needs the total count of relevant chunks. Hand-labelling all ~7,000 chunks per query is not
practical, but a rule applies identically to both strategies. The rule's labels were then checked by hand (notebook §9.1), and one wrong
case was corrected (§4.1).

## 4. Results and what they mean

Full tables are in [`METRICS.md`](METRICS.md) and notebook §9–§11.

| Standalone (n = 12) | P@3 | P@5 | R@5 | R@10 | MRR | pool R@20 |
|---|---|---|---|---|---|---|
| fixed | 0.778 | 0.683 | 0.460 | 0.711 | 0.929 | 0.862 |
| fixed + rerank | 0.889 | 0.767 | 0.492 | 0.680 | 0.917 | 0.862 |
| semantic | 0.778 | 0.667 | 0.536 | 0.792 | 0.887 | 0.950 |
| semantic + rerank | 0.889 | 0.767 | 0.596 | 0.774 | 0.917 | 0.950 |

| Follow-ups (n = 4, mean of 4 configs) | P@5 | R@10 | MRR | pool R@20 |
|---|---|---|---|---|
| no memory | 0.400 | 0.482 | 0.583 | 0.554 |
| concat | 0.512 | 0.745 | 0.596 | 0.912 |
| Gemini rewrite | 0.525 | 0.743 | 0.660 | 0.936 |

### 4.1 Reranking
P@3 rises by 0.11 in both strategies, so more of the top results are relevant. MRR hardly changes because vector search already gets a relevant chunk to
rank 1 for 10–11 of the 12 queries. **Failure: Q4.** Paper 6's `article` in this dataset is mostly its reference list. The reranker scored
citation entries whose titles repeat the query (*"second-harmonic generation …"*, *"surface phonon-polariton excitation in silicon carbide"*)
above the one chunk that actually explains the result, and pushed that chunk out of the top 10. The same paper also exposed a wrong label: the
keyword rule had marked those citation chunks as relevant. That was corrected with `MANUAL_OVERRIDES` before the final run.

### 4.2 Chunking
Semantic chunking finds more of the relevant text (R@5 +0.08 to +0.10, pool recall 0.86 → 0.95). On precision the two strategies are about tied.
Part of the recall gap comes from how the chunks are built: fixed chunks overlap, so they contain near-duplicate relevant chunks, which helps
fixed's precision and hurts its recall. Semantic chunking also stores 16% fewer chunks, and nearly all of them end at a sentence. The cost is an extra embedding
pass over 23,504 sentences (67 s on a T4).

### 4.3 Memory
Without memory, *"What extra resources does the scheme need?"* found nothing relevant in the top 20 under any configuration. With memory it
was answered from the right paper at rank 1. Memory mostly fixes **which paper** is searched (pool recall 0.55 → 0.94). Two caveats came out of the run:
- **Rewriting needs reranking.** Without reranking, the long rewritten queries ranked worse than no memory (MRR 0.38–0.51 vs 0.58).
- **Rewrites can add too much.** In C3 the raw follow-up already said "travellers", which pointed to the right paper. Gemini's rewrite added details from its own
  previous answer, which pulled the search toward other sections.

### 4.4 Takeaway
Memory decides whether the search reaches the right paper, chunking decides how much of the answer is in the candidate pool, and reranking
decides the order within it. The recommended setup is semantic chunks → top-20 search → cross-encoder rerank, plus LLM query rewriting for follow-up
turns. Reference lists should be stripped first.

## 5. Design decisions and trade-offs

| Decision | Why |
|---|---|
| ChromaDB instead of Pinecone | Runs in-process in Colab with no API key; persistent client; cosine distance |
| Same embedder as the demos (mxbai, 1024-d) | Keeps the baseline comparable with Demo 10; fp16 on the T4 halves embedding time |
| Load only shard 0 of `document/train` | The first 100 rows of the train split are the first 100 rows of shard 0 (checked against streaming the split), so only 227 MB is downloaded instead of 3.4 GB |
| Semantic chunk bounds 400–1,500 chars | Mean chunk length (947) close to Strategy A (985), so the comparison is about where the boundaries fall |
| Rerank pool of 20 | Large enough that pool recall is 0.86–0.95; small enough to score quickly |
| Rule-based relevance + manual overrides | Same rule for both chunkings; enables Recall@K; hand check catches rule errors |
| Two memory variants | `concat` shows what plain history buffering gives without an LLM call; `rewrite` is the LLM-based version |
| Gemini outputs cached in `llm_cache.json` | Re-running the notebook makes no new API calls, and rewrites stay fixed across runs |


