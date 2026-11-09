# METRICS — Homework 10: Improving RAG with Reranking, Chunking, and Conversational Memory

All values come from the final run of `Virupakshappa_Kruthika_HW10.ipynb` and from `HW10_outputs/*.csv`.

## 1. Environment

| Item | Value |
|---|---|
| Platform | Google Colab, GPU runtime |
| GPU | Tesla T4 (CUDA); embedder in fp16, cross-encoder in fp32 |
| torch | 2.14.1+cu130 |
| sentence-transformers | 6.2.0 |
| chromadb | 1.5.9 |
| datasets | 5.1.0 |
| langchain-core / langchain-google-genai | 1.7.6 / 4.4.3 |
| Seed | 42 (Python `random`, NumPy, PyTorch); retrieval itself is deterministic, Gemini runs at temperature 0 and its outputs are cached |

## 2. Data

| Item | Value |
|---|---|
| Dataset | `ccdv/arxiv-summarization`, config `document` (full article text, not pre-chunked), split `train`, rows 0–99 |
| Source file | `document/train-00000-of-00015.parquet` (227 MB). Its first 100 rows are the same as the first 100 rows of the streamed split, checked row by row |
| Fields | `article` (paper body), `abstract` (used only to label papers in tables) |
| Characters, raw → clean | 3,637,064 → 3,100,932 (14.7% removed) |
| Clean length per paper | mean 31,009 · median 23,319 · min 2,619 · max 155,168 |
| Sentences (for Strategy B) | 23,504 (mean 131 characters) |

## 3. Configuration

| Item | Value |
|---|---|
| Embedding model | `mixedbread-ai/mxbai-embed-large-v1`, 1024-d, normalised, max 512 tokens; queries prefixed with `Represent this sentence for searching relevant passages: ` |
| Vector DB | ChromaDB `PersistentClient`, cosine space; collections `arxiv_fixed` (3,902) and `arxiv_semantic` (3,274) |
| Strategy A | `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, separators=[" ", ""])` |
| Strategy B | Regex sentence split (abbreviation-aware; sentences > 1,500 characters hard-split). Sentence embeddings smoothed over ±1 neighbour. Break where the cosine distance to the next sentence is ≥ the paper's 80th percentile and the chunk has ≥ 400 characters, or where adding the sentence would pass 1,500. A tail under 200 characters is merged into the previous chunk |
| Reranker | `BAAI/bge-reranker-base` cross-encoder, max length 512, over the top 20 vector candidates |
| Ranked list evaluated | top 10 (`TOP_N`) |
| LLM | `gemini-3.1-flash-lite` via `ChatGoogleGenerativeAI`, temperature 0 |
| Memory | `InMemoryChatMessageHistory`, window of the last 3 turns; modes `none` / `concat` / `rewrite` |
| Chatbot (demos and turn 1 of the memory experiment) | semantic + rerank, top 4 contexts |

## 4. Chunk statistics

| | A: fixed | B: semantic |
|---|---|---|
| Chunks | 3,902 | 3,274 |
| Chunks per paper (mean) | 39.0 | 32.7 |
| Characters: mean / median | 984.7 / 996.0 | 946.7 / 922.5 |
| Characters: std | 73.7 | 394.4 |
| Characters: min / max | 206 / 1,000 | 103 / 1,687 |
| % ending on a sentence boundary | 6.4 | 98.5 |
| Total characters indexed | 3,842,388 | 3,099,552 |
| Embedding + indexing time (T4) | 81 s | 62 s (+67 s for the sentence embeddings used to find breakpoints) |

## 5. Query set and relevance

8 single-turn queries (Q1–Q8) and 4 two-turn conversations (C1–C4). A chunk is relevant if it comes from the gold paper and contains at least
one term from every term group for that query (the query texts and terms are in notebook §6).
**Manual correction:** for Q4, five fixed and three semantic chunks that are reference-list entries were set to not relevant. The body chunks
`fixed-006-000/001/002` and `semantic-006-000/001` were set to relevant.

| qid | gold paper | relevant (fixed) | relevant (semantic) | chunks in paper (fixed) | chunks in paper (semantic) |
|---|---|---|---|---|---|
| Q1 | 7 | 14 | 9 | 22 | 16 |
| Q2 | 57 | 2 | 2 | 13 | 14 |
| Q3 | 72 | 21 | 15 | 39 | 29 |
| Q4 | 6 | 3 | 2 | 15 | 14 |
| Q5 | 37 | 4 | 3 | 6 | 6 |
| Q6 | 40 | 7 | 5 | 17 | 14 |
| Q7 | 27 | 20 | 14 | 41 | 35 |
| Q8 | 0 | 17 | 13 | 26 | 23 |
| C1-T1 / C1-T2 | 99 | 8 / 8 | 8 / 4 | 15 | 13 |
| C2-T1 / C2-T2 | 67 | 6 / 2 | 6 / 1 | 6 | 6 |
| C3-T1 / C3-T2 | 32 | 15 / 19 | 9 / 14 | 40 | 36 |
| C4-T1 / C4-T2 | 28 | 6 / 8 | 5 / 5 | 14 | 13 |

## 6. Standalone queries (n = 12): chunking × reranking

| strategy | rerank | P@3 | P@5 | P@10 | R@3 | R@5 | R@10 | MRR | pool R@20 |
|---|---|---|---|---|---|---|---|---|---|
| fixed | no | 0.778 | 0.683 | 0.575 | 0.334 | 0.460 | 0.711 | 0.929 | 0.862 |
| fixed | yes | 0.889 | 0.767 | 0.592 | 0.370 | 0.492 | 0.680 | 0.917 | 0.862 |
| semantic | no | 0.778 | 0.667 | 0.533 | 0.386 | 0.536 | 0.792 | 0.887 | 0.950 |
| semantic | yes | 0.889 | 0.767 | 0.558 | 0.449 | 0.596 | 0.774 | 0.917 | 0.950 |

**Marginal effects** (each averaged over the other factor):

| | P@3 | P@5 | P@10 | R@3 | R@5 | R@10 | MRR | pool R@20 |
|---|---|---|---|---|---|---|---|---|
| no rerank | 0.778 | 0.675 | 0.554 | 0.360 | 0.498 | 0.751 | 0.908 | 0.906 |
| rerank | 0.889 | 0.767 | 0.575 | 0.409 | 0.544 | 0.727 | 0.917 | 0.906 |
| fixed | 0.833 | 0.725 | 0.583 | 0.352 | 0.476 | 0.695 | 0.923 | 0.862 |
| semantic | 0.833 | 0.717 | 0.546 | 0.417 | 0.566 | 0.783 | 0.902 | 0.950 |

**Per-query reciprocal rank**

| qid | fixed | fixed + rerank | semantic | semantic + rerank |
|---|---|---|---|---|
| Q1 | 1.000 | 1.000 | 0.500 | 1.000 |
| Q2 | 1.000 | 1.000 | 1.000 | 1.000 |
| Q3 | 1.000 | 1.000 | 1.000 | 1.000 |
| Q4 | 0.143 | 0.000 | 0.143 | 0.000 |
| Q5 | 1.000 | 1.000 | 1.000 | 1.000 |
| Q6 | 1.000 | 1.000 | 1.000 | 1.000 |
| Q7 | 1.000 | 1.000 | 1.000 | 1.000 |
| Q8 | 1.000 | 1.000 | 1.000 | 1.000 |
| C1-T1 | 1.000 | 1.000 | 1.000 | 1.000 |
| C2-T1 | 1.000 | 1.000 | 1.000 | 1.000 |
| C3-T1 | 1.000 | 1.000 | 1.000 | 1.000 |
| C4-T1 | 1.000 | 1.000 | 1.000 | 1.000 |

**Per-query P@5**

| qid | fixed | fixed + rerank | semantic | semantic + rerank |
|---|---|---|---|---|
| Q1 | 0.8 | 0.8 | 0.6 | 0.6 |
| Q2 | 0.4 | 0.4 | 0.4 | 0.4 |
| Q3 | 0.8 | 0.8 | 0.6 | 1.0 |
| Q4 | 0.0 | 0.0 | 0.0 | 0.0 |
| Q5 | 0.8 | 0.8 | 0.6 | 0.6 |
| Q6 | 0.6 | 0.6 | 0.6 | 0.8 |
| Q7 | 0.4 | 1.0 | 0.6 | 0.8 |
| Q8 | 1.0 | 1.0 | 1.0 | 1.0 |
| C1-T1 | 1.0 | 1.0 | 1.0 | 1.0 |
| C2-T1 | 1.0 | 1.0 | 1.0 | 1.0 |
| C3-T1 | 0.8 | 1.0 | 0.8 | 1.0 |
| C4-T1 | 0.6 | 0.8 | 0.8 | 1.0 |

**Per-query R@10**

| qid | fixed | fixed + rerank | semantic | semantic + rerank |
|---|---|---|---|---|
| Q1 | 0.571 | 0.571 | 0.778 | 0.778 |
| Q2 | 1.000 | 1.000 | 1.000 | 1.000 |
| Q3 | 0.286 | 0.381 | 0.467 | 0.467 |
| Q4 | 0.667 | 0.000 | 0.500 | 0.000 |
| Q5 | 1.000 | 1.000 | 1.000 | 1.000 |
| Q6 | 0.714 | 0.857 | 1.000 | 1.000 |
| Q7 | 0.300 | 0.350 | 0.286 | 0.500 |
| Q8 | 0.529 | 0.529 | 0.692 | 0.769 |
| C1-T1 | 1.000 | 1.000 | 1.000 | 1.000 |
| C2-T1 | 1.000 | 1.000 | 1.000 | 1.000 |
| C3-T1 | 0.467 | 0.467 | 0.778 | 0.778 |
| C4-T1 | 1.000 | 1.000 | 1.000 | 1.000 |

## 7. Follow-up turns (n = 4): conversational memory

**Search queries used for turn 2**

| Follow-up | none | concat | rewrite (Gemini) |
|---|---|---|---|
| C1-T2 | Which topologies performed best? | *turn-1 question* + follow-up | Which network-on-chip (NoC) topologies perform best for flexible multi-ASIP turbo decoder architectures? |
| C2-T2 | Which filters are applied before detecting them? | *turn-1 question* + follow-up | What filters are applied to neural electron microscopy data before detecting axoplasmic reticula? |
| C3-T2 | What assumptions does the method make about the travellers? | *turn-1 question* + follow-up | What assumptions about travellers are made by the multivariate approach for estimating public transport origin-destination matrices using eigenvector-based parameter reduction and maximum likelihood estimation? |
| C4-T2 | What extra resources does the scheme need? | *turn-1 question* + follow-up | What extra resources are required for quantum error correction schemes that handle fully correlated noise using n-qubit codewords? |

**Mean over the 4 retrieval configurations**

| memory | P@3 | P@5 | P@10 | R@3 | R@5 | R@10 | MRR | pool R@20 |
|---|---|---|---|---|---|---|---|---|
| none | 0.458 | 0.400 | 0.300 | 0.320 | 0.418 | 0.482 | 0.583 | 0.554 |
| concat | 0.542 | 0.512 | 0.425 | 0.309 | 0.478 | 0.745 | 0.596 | 0.912 |
| rewrite | 0.521 | 0.525 | 0.412 | 0.315 | 0.528 | 0.743 | 0.660 | 0.936 |

**By configuration**

| memory | strategy | rerank | P@3 | P@5 | P@10 | R@3 | R@5 | R@10 | MRR | pool R@20 |
|---|---|---|---|---|---|---|---|---|---|---|
| none | fixed | no | 0.417 | 0.40 | 0.325 | 0.214 | 0.365 | 0.449 | 0.583 | 0.502 |
| none | fixed | yes | 0.500 | 0.45 | 0.350 | 0.227 | 0.396 | 0.462 | 0.583 | 0.502 |
| none | semantic | no | 0.417 | 0.35 | 0.250 | 0.411 | 0.446 | 0.500 | 0.583 | 0.607 |
| none | semantic | yes | 0.500 | 0.40 | 0.275 | 0.429 | 0.464 | 0.518 | 0.583 | 0.607 |
| concat | fixed | no | 0.500 | 0.50 | 0.425 | 0.169 | 0.370 | 0.646 | 0.633 | 0.895 |
| concat | fixed | yes | 0.583 | 0.65 | 0.550 | 0.294 | 0.539 | 0.748 | 0.542 | 0.895 |
| concat | semantic | no | 0.417 | 0.35 | 0.350 | 0.211 | 0.311 | 0.777 | 0.625 | 0.929 |
| concat | semantic | yes | 0.667 | 0.55 | 0.375 | 0.561 | 0.691 | 0.807 | 0.583 | 0.929 |
| rewrite | fixed | no | 0.417 | 0.45 | 0.425 | 0.138 | 0.339 | 0.646 | 0.508 | 0.908 |
| rewrite | fixed | yes | 0.750 | 0.75 | 0.475 | 0.433 | 0.584 | 0.691 | **1.000** | 0.908 |
| rewrite | semantic | no | 0.417 | 0.40 | 0.350 | 0.211 | 0.561 | 0.821 | 0.383 | 0.964 |
| rewrite | semantic | yes | 0.500 | 0.50 | 0.400 | 0.480 | 0.629 | 0.812 | 0.750 | 0.964 |

**Per follow-up reciprocal rank**

| qid | memory | fixed | fixed + rerank | semantic | semantic + rerank |
|---|---|---|---|---|---|
| C1-T2 | none | 1.000 | 1.000 | 1.000 | 1.000 |
| C1-T2 | concat | 1.000 | 0.500 | 1.000 | 0.500 |
| C1-T2 | rewrite | 1.000 | 1.000 | 0.500 | 0.500 |
| C2-T2 | none | 0.333 | 0.333 | 0.333 | 0.333 |
| C2-T2 | concat | 0.200 | 0.333 | 0.167 | 0.333 |
| C2-T2 | rewrite | 0.200 | 1.000 | 0.200 | 1.000 |
| C3-T2 | none | 1.000 | 1.000 | 1.000 | 1.000 |
| C3-T2 | concat | 0.333 | 0.333 | 1.000 | 0.500 |
| C3-T2 | rewrite | 0.500 | 1.000 | 0.500 | 0.500 |
| C4-T2 | none | 0.000 | 0.000 | 0.000 | 0.000 |
| C4-T2 | concat | 1.000 | 1.000 | 0.333 | 1.000 |
| C4-T2 | rewrite | 0.333 | 1.000 | 0.333 | 1.000 |

**Per follow-up pool recall@20** (identical with and without reranking)

| qid | memory | fixed | semantic |
|---|---|---|---|
| C1-T2 | none / concat / rewrite | 0.375 / 1.000 / 1.000 | 0.500 / 1.000 / 1.000 |
| C2-T2 | none / concat / rewrite | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| C3-T2 | none / concat / rewrite | 0.632 / 0.579 / 0.632 | 0.929 / 0.714 / 0.857 |
| C4-T2 | none / concat / rewrite | 0.000 / 1.000 / 1.000 | 0.000 / 1.000 / 1.000 |

## 8. Figures

| File | Shows |
|---|---|
| `HW10_outputs/chunk_length_hist.png` | Chunk length distributions, A vs B |
| `HW10_outputs/semantic_breakpoints_doc99.png` | Distance between neighbouring sentences, the threshold and the chosen boundaries for doc 99 |
| `HW10_outputs/metrics_grid.png` | P@3, P@5, R@5, R@10, MRR for the 4 standalone configurations |
| `HW10_outputs/rr_per_query.png` | Reciprocal-rank heatmap per query and configuration |
| `HW10_outputs/metrics_memory.png` | P@5, R@5, MRR for follow-ups by memory mode and configuration |
