# AI_USE.md — Homework 10: Improving RAG with Reranking, Chunking, and Conversational Memory

## 1. Which parts did you use an assistant for, and which did you write yourself?

**Used AI for:**
- Understanding the assignment requirements, RAG architecture, chunking, embeddings, reranking, conversational memory, and evaluation metrics.
- Brainstorming and comparing possible technical approaches for preprocessing, fixed-size chunking, semantic chunking, vector storage, reranking, and memory handling.
- Reviewing the first 100 papers and identifying abstracts, topics, and key terms that could be used to create queries grounded in the dataset.
- Receiving coding assistance for parts of the implementation, including preprocessing, the two chunking strategies, ChromaDB indexing, retrieval, reranking, the Gemini chatbot, conversational memory, and evaluation metrics.

**Did myself:**
- I interpreted the assignment and proposed the overall RAG architecture and experiment design.
- I selected the final technology stack after comparing the available options: Gemini for answer generation and query rewriting, ChromaDB for vector storage, mxbai-embed-large-v1 for embeddings, and BAAI/bge-reranker-base for reranking.
- I decided to compare fixed-size character chunks with semantic embedding-breakpoint chunks.
- I determined the main experiment settings, including chunk sizes, overlap, semantic breakpoint threshold, retrieval pool size, top-K values, and evaluation metrics.
- I checked the final metrics and compared the four retrieval configurations: fixed chunks with and without reranking, and semantic chunks with and without reranking.
- I interpreted the results, including the effects of reranking, semantic chunking, and conversational memory, and used those observations to write the final discussion.
- I verified that the final outputs were generated successfully and that the reported findings matched the executed notebook results.

## 2. Give one specific thing it produced that was wrong — paste the wrong output

The keyword relevance rule it wrote for Q4 (*"How do localized surface phonon polaritons enhance second harmonic generation in silicon
carbide nanostructures?"*) required `["second harmonic", "shg"]` and `["phonon", "polariton"]` in a chunk from paper 6. In run 1, the manual
check table (§9.1) marked a reference-list entry as relevant:

```
Q4 (gold 6): How do localized surface phonon polaritons enhance second harmonic generation in silicon carbide nanostructures?
   rank          chunk_id  doc relevant  snippet
0     1  semantic-006-008    6           _ j. opt b _ * 1987 *, _ 4 _, 105106 quail, j. c.; simon, h. j. second-harmonic generation from a silver grating wit...
1     2  semantic-006-004    6           critically coupled surface phonon-polariton excitation in silicon carbide. expr. _ * 2007 *, _ 34 _, 26672669 caldwe...
2     3  semantic-006-006    6        ✔  d.; lindsay, l.; giannini, v.; vurgaftman, i.; reinecke, t. l.; maier, s. a.; glembocki, o. j. low-loss, infrared an...
```

`semantic-006-006` is a list of citations. It matched only because the cited papers' titles contain the query's words. The same thing happened
for 5 fixed and 3 semantic chunks. Meanwhile the chunks that actually explain the result were labelled *not* relevant, because they use the
abbreviation "sphp" instead of "phonon polariton".

The assistant's first explanation of this was also wrong. It said reranking looked worse on Q4 because the reranker was "correctly moving
the real text up". After the relabel, the final run showed the opposite: the reranker ranks the citation entries highest and pushes the real
body chunk out of the top 10.

## 3. How did you find out? What did the failure look like?

The §9.1 table, which exists to check the rule by eye, showed that every top-5 result for Q4 was a bibliography entry (author lists, years,
journal names) and that one of them carried a ✔. Looking at all of paper 6's chunks showed why: in this dataset its `article` is a short supplementary
simulation section followed by the reference list. A scan of all 16 queries' relevant sets for bibliography-like chunks found the problem only in Q4.

The wrong labels changed the results: run 1 reported standalone MRR 0.958 and P@5 0.750 for fixed chunks without reranking. After the correction they are 0.929 and 0.683.

The wrong explanation was caught by the final run's per-query numbers: Q4's first relevant chunk is at rank 7 without reranking and outside the
top 10 with it (reciprocal rank 0.143 → 0).

## 4. What did you change, and why does your version work?

`MANUAL_OVERRIDES` in §6 now sets the 8 citation chunks to not relevant and the body chunks (`fixed-006-000/001/002`, `semantic-006-000/001`)
to relevant, with a comment saying why. The notebook was then re-run from the start. Only Q4's labels changed (relevant chunks: fixed 5 → 3, semantic 3 → 2),
and the chunks themselves were identical.

This works because relevance is now defined by whether a chunk helps answer the question, which is what the assignment asks for. The keyword
rule is still used for the other 15 queries, where the scan found no citation chunks in their relevant sets. The findings report the
reranker's Q4 failure as a real weakness rather than an artefact of wrong labels, and recommend stripping reference lists during preprocessing.
