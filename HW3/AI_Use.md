# AI-Use Appendix - Kruthika Virupakshappa

1. Which parts did you use an assistant for, and which did you write yourself?

I used Claude to help me understand what each part of the assignment was actually asking for —
what the six prompt-engineering techniques mean and how they differ, and what scaled dot-product
self-attention and causal masking are doing mathematically — before I let it draft any code, since
I wanted to be able to judge whether what it produced was actually correct rather than just taking
it on faith. Claude produced the first draft of the notebook code, but I drove every decision on
top of that: I insisted on real programmatic LangChain calls with no chat-UI screenshots per the
assignment's own instructions, chose my own math/logic examples for each technique, decided I
would run everything myself in my own Google Colab session under my own API key rather than hand
the key to the assistant, and asked for the notebook and findings to be consolidated into exactly
what the assignment asked for (one notebook, one document) after an earlier draft split them up.


2. Give one specific thing it produced that was wrong

Claude's `ask()` helper assumed `response.content` from `ChatGoogleGenerativeAI.invoke(...)` is
always a plain string, and passed it straight into `IPython.display.Markdown(...)`. When I ran the
very first Part A cell in Colab, it crashed instead of printing an answer:

```
TypeError: Markdown expects text, not [{'type': 'text', 'text': '22', 'extras':
{'signature': 'EqMFCqAFARFNMg/nk17hZX1PCI0beiFiYgMLcyuBx+hKM+ZYX2tx3rXYFkJD0UFvMw1kOtWmxyj2wNsXYD
pf11cjLX8rd+U9Zc055uaFUzUCas7JyLRD2617mOdSi1PJXMG1ctamHtSntVyGGWVC5Cscco/hnrYqgizAT1cs6e0io4YzKcr7
QTmoO02aPhNT/Od5mmtv4kb3DTmZqAUdzKPzB612+1Z9Tod8YXiaFNHvRq/yq4QH0sjvwkvi7Gqgcx/AYUfp4Ulm2pCeWUh7Srw
6YKUP35pHd4Nnb0TVVAeHDl7Eo4F4/iImXfqnzHPuvDbMJyywFoGwGJ7u1kt+s1z53TMJ0Urgq8szYXUImoiFPQnDd0a+JviD6D
VzaWYHG/WAySxS7X5CmyOCdL85FeM5kunCEQdyUCkIZAdKU0fzyNkpO/zPLBcPHi9C9wGEP2raB28SJe3HlkSdf13fW3Dydxczx
y5xZyWJoL5CVXUQ99ljvehr6dOhCIyG8wXwQ+2jxOwowwta2GWfFrjcMx5tgxbpZAwVDxLWjeJ4nwiMhw2LxMwCihYKQOUS0q8R
Xkc...'}}]
```

3. How did you find out? What did the failure look like?

I ran the cell in Colab and it crashed with the `TypeError` above instead of displaying an answer,
so Part A was completely blocked before it produced a single visible result. Looking at the
traceback myself, I could see the model had actually answered — "22" was sitting right there in
the raw content — so this wasn't a failed API call, it was something wrong in how the response was
being unpacked before display. I didn't know the internals of `langchain-google-genai` well enough
to know exactly why `.content` would come back in that shape, so I copy-pasted the full traceback
back to Claude to get the root cause rather than guessing at a workaround myself. It confirmed my
read (a display/parsing bug, not an API failure) and diagnosed that this version of
`langchain-google-genai` sometimes returns `.content` as a list of content blocks
(`[{'type': 'text', 'text': ..., 'extras': {...}}]`, with an internal "thinking" signature attached
as `extras`) instead of a plain string, and that `Markdown()` only accepts a plain string — the
list-of-blocks shape was never handled anywhere in the original code.

4. What did you change, and why does your version work?

Claude added an `extract_text()` helper that checks the type of `response.content`: if it's
already a string it's returned as-is, and if it's a list, it walks the list and concatenates the
`text` field out of every block with `"type": "text"`, discarding the `extras` metadata entirely.
`ask()` now calls `extract_text(response.content)` before ever touching `Markdown()`, and returns
that plain string instead of the raw `response.content`. 

Separately, while working through this same block of errors I also asked Claude to switch the
model itself, from `gemini-3.6-flash` to `gemini-flash-lite-latest`, after `gemini-3.6-flash` hit
its free-tier 20-requests/day quota partway through my troubleshooting (documented in
`RUN_LOG.txt`'s "Troubleshooting History" section) — retrying against the same model wasn't going
to help until the daily quota reset, so moving to a differently-quota'd model was the actual fix,
not a longer backoff.
