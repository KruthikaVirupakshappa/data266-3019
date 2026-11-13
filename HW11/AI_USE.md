# AI_USE.md — Homework 11: CLIP Caption–Image Similarity and Zero-Shot CIFAR-10

## 1. Which parts did you use an assistant for, and which did you write yourself?

**Used AI for:** Understanding the assignment and Demo 11 notebooks, explaining CLIP embeddings, cosine similarity, image–text retrieval, zero-shot classification, and evaluation metrics, as well as providing coding assistance for the embedding helpers, image sampling, caption design, similarity matrix, retrieval metrics, visualizations, prompt strategies, zero-shot predictions, per-class accuracy, confusion matrix, top-confusion analysis, and the ViT-L/14 extension. AI was also used to suggest a local smoke-test with a smaller CLIP model and fake images.

**My contribution:** I reviewed and directed the overall approach, selected CIFAR-10 for the experiments, chose the image classes and captions used in Part 1, decided to include the ViT-L/14 extension, and determined the comparison and evaluation structure. I ran the notebook cell by cell, first smoke-testing it locally and then executing the complete notebook on a Colab A100 GPU. I inspected the outputs, visualizations, accuracy results, confusion matrix, retrieval results, and generated files, checked that the reported findings matched the executed results, and made the final decisions about how to explain and present the conclusions.

## 2. Give one specific thing it produced that was wrong — paste the wrong output

The first version of the Part 1 ranking plot (`show_ranked`, top 20 and bottom 20 images for *"a photo of a dog."*) used
`figsize=(1.75 * ncols, 2.1 * nrows)`. The two-line titles of the second row (score + rank, true class) were drawn on top of the
images in the first row, so text like

```
0.102 (#11)
cat
```

overlapped the bottom edge of image #1–#10, and the score of every second-row image was unreadable.

## 3. How did you find out? What did the failure look like?

Before using GPU time, the whole notebook was run locally with a tiny randomly initialized CLIP and random 32×32 images. Every cell ran without
errors, but opening the saved `part1_top20.png` showed the second row's titles overlapping the first row's images. The code ran fine; the error
was only visible by looking at the figure.

## 4. What did you change, and why does your version work?

The row height was changed to `figsize=(1.75 * ncols, 2.6 * nrows)`, which leaves room above each row for its two-line title. The smoke test was
re-run and the new `part1_top20.png` was checked again: all 20 titles are readable and none overlap an image. The real A100 run used the fixed
version, and the final `HW11_outputs/part1_top20.png` / `part1_bottom20.png` render correctly.
