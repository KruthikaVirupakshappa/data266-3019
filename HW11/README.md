# HW11 — CLIP: Caption–Image Similarity and Zero-Shot CIFAR-10 Classification

**DATA 266 · Kruthika Virupakshappa**

---

> I used OpenAI's CLIP (`openai/clip-vit-base-patch32`, the Demo 11 checkpoint) with no training. **Part 1:** I scored the
> caption *"a photo of a dog."* against 1,000 CIFAR-10 test images (100 per class). Dog images score highest, but every cosine
> lies between 0.155 and 0.283. The ranking still works: ROC-AUC 0.961, and 74 of the top 100 images are dogs. The other 26 are all
> animals and none are vehicles. **Part 2:** zero-shot classification on all 10,000 test images reaches **89.83% top-1** with an
> 18-template prompt ensemble (87.36% with the bare class name). Per-class accuracy runs from 81.7% (frog) to 97.5% (horse). The most
> frequent errors stay within semantic groups: deer → horse (121), cat ↔ dog (80 + 63), automobile ↔ truck (52 + 49).
> **Extension:** CLIP ViT-L/14 reaches **95.57%** on the same setup, with the largest gains on the fine-grained animal classes.

---

## 1. The idea

CLIP was trained on 400 M (image, alt-text) pairs to place an image and its caption **close together in one shared 512-d space**.
Two encoders are trained jointly with a contrastive loss:

```
image ──► CLIPProcessor (resize, center-crop 224, normalize) ──► ViT-B/32 ──► projection ──► v ∈ R^512
text  ──► CLIPProcessor (BPE tokenize, pad)                  ──► Transformer ──► projection ──► t ∈ R^512

similarity(image, caption) = cos(v, t) = (v/‖v‖) · (t/‖t‖)
logit = exp(logit_scale) · cos     (exp(logit_scale) = 100 for this checkpoint)
```

This one similarity function is enough for both parts:

* **Caption vs. images:** fix a caption, compute its cosine with every image, then rank or visualize.
* **Zero-shot classification:** write one caption per class (*"a photo of a dog."*). Each image gets the class whose caption is most similar.
  The model never sees a CIFAR-10 label; labels are used only to score the predictions.

## 2. What the notebook does

| Section | Content |
|---|---|
| 1 Setup | A100 (CUDA), seed 3019, output folder |
| 2 Load CLIP | `CLIPModel` + `CLIPProcessor`; helpers that return **L2-normalized** image and text embeddings (fp16 autocast, normalized in fp32) |
| 3 Data | CIFAR-10 test split kept as PIL images. A sanity check confirms our `100·cos` equals `model(**inputs).logits_per_image` (same argmax for all 8 test images, max difference 0.014 from fp16) |
| **Part 1** | Seeded 100-per-class sample (1,000 images) → captions → preprocess → embed + normalize → 1,000 × 13 cosine matrix → 6 visualizations → retrieval metrics → findings |
| **Part 2** | All 10,000 test images × 3 prompt strategies → top-1/top-5 → per-class accuracy → confusion matrix (counts + row-normalized) → classification report → top confusions with examples |
| 2.5 Extension | Same evaluation with `openai/clip-vit-large-patch14` |

**Captions used in Part 1.** The main caption is `"a photo of a dog."`. For context it is compared with one caption per class
(`"a photo of a {class}."`), two super-category captions (`"a photo of an animal."`, `"a photo of a vehicle."`) and one caption about
image quality rather than content (`"a blurry low-resolution photo."`).

**Prompt strategies in Part 2.**

| Strategy | Text embedding for class *c* |
|---|---|
| class name only | `"dog"` |
| single template | `"a photo of a dog."` |
| 18-template ensemble | mean of the normalized embeddings of the 18 CIFAR-10 templates released with CLIP (`"a blurry photo of a {}."`, `"a low contrast photo of the {}."`, …), re-normalized |

## 3. Part 1 results — one caption vs. 1,000 images

Visualizations in `HW11_outputs/`:

| File | Shows |
|---|---|
| `part1_top20.png`, `part1_bottom20.png` | The 20 highest and 20 lowest scoring images, each labeled with score, rank and true class |
| `part1_grid_by_class.png` | 6 images per class with their scores; row label = class mean |
| `part1_boxplot_main_caption.png` | Score distribution of all 100 images in each class |
| `part1_heatmap_class_x_caption.png` | Mean cosine for every (true class, caption) pair, raw and row-z-scored |
| `part1_probability_panels.png` | Demo-style softmax bars over the 10 class captions next to individual images |

**Similarity to *"a photo of a dog."*, by true class (100 images each)**

| class | mean | std | min | max |
|---|---|---|---|---|
| **dog** | **0.2584** | 0.0131 | 0.1964 | 0.2828 |
| cat | 0.2380 | 0.0133 | 0.2035 | 0.2693 |
| deer | 0.2317 | 0.0134 | 0.1996 | 0.2774 |
| frog | 0.2263 | 0.0141 | 0.1832 | 0.2583 |
| bird | 0.2223 | 0.0148 | 0.1926 | 0.2627 |
| horse | 0.2184 | 0.0145 | 0.1786 | 0.2661 |
| airplane | 0.1998 | 0.0114 | 0.1673 | 0.2328 |
| automobile | 0.1938 | 0.0111 | 0.1589 | 0.2225 |
| truck | 0.1936 | 0.0117 | 0.1621 | 0.2284 |
| ship | 0.1913 | 0.0134 | 0.1548 | 0.2198 |

**Findings**

1. **Cosines are compressed; the ranking carries the signal.** All 1,000 scores fall in [0.155, 0.283] (std 0.025). Dogs beat the next class,
   cat, by only 0.02 on average. CLIP's ×100 logit scale turns these small gaps into confident probabilities. The top dog image has cosine 0.283
   and p(dog) = 0.97 among the 10 class captions. A raw cosine is only meaningful relative to other images or captions.
2. **Retrieval is strong.** For the dog caption, Precision@100 = 0.74 and ROC-AUC = 0.961. The top 100 contain 74 dogs, 13 cats, 6 deer, 4 birds,
   2 horses and 1 frog. **No vehicle** appears.
3. **Similarity follows meaning.** Mean score falls in order: dog → cat → other animals (0.218–0.232) → vehicles (0.191–0.200). The #2 image overall
   is a deer seen from behind (brown fur, standing on grass), which looks dog-like at 32×32. #15 is a dark cat.
4. **All 10 class captions work.** For every caption, its own class has the highest mean similarity. ROC-AUC runs from 0.958 (*cat*) and 0.961 (*dog*),
   which compete with each other, to 0.994 (*ship*, *airplane*), which have distinctive water and sky backgrounds. *Automobile* has the smallest margin over
   its runner-up, *truck* (0.020).
5. **CLIP understands super-categories.** *"a photo of an animal."* scores animal images 0.242 vs vehicles 0.208. *"a photo of a vehicle."* scores vehicles 0.232 vs
   animals 0.205. Neither word is a CIFAR-10 label.
6. **CLIP notices image quality.** *"a blurry low-resolution photo."* averages 0.245, almost as high as the matching class caption (0.258). Upsampled 32×32 images
   really are blurry to CLIP, and the lost detail explains why cats and dogs overlap.

## 4. Part 2 results — zero-shot classification on CIFAR-10

**Overall accuracy (10,000 test images; random guessing = 10%)**

| Model | Prompt strategy | Top-1 | Top-5 |
|---|---|---|---|
| ViT-B/32 | class name only | 87.36% | 99.15% |
| ViT-B/32 | single template | 88.33% | 99.25% |
| ViT-B/32 | **18-template ensemble** | **89.83%** | **99.63%** |
| ViT-L/14 | class name only | 91.43% | 99.22% |
| ViT-L/14 | single template | 95.17% | 99.53% |
| ViT-L/14 | **18-template ensemble** | **95.57%** | **99.63%** |

**Per-class accuracy (= recall). B/32 columns compare prompt strategies; the last column is L/14 with the ensemble**

| class | name only | single template | 18-template ensemble | L/14 ensemble |
|---|---|---|---|---|
| airplane | 81.1% | 89.1% | 91.5% | 95.5% |
| automobile | 89.8% | 93.3% | 94.3% | 97.5% |
| bird | 91.7% | 89.7% | 89.1% | 95.9% |
| cat | 79.2% | 85.7% | 85.2% | 93.2% |
| deer | 82.0% | 76.9% | 82.4% | 94.6% |
| dog | 85.2% | 89.1% | 87.4% | 96.5% |
| frog | 76.9% | 71.5% | **81.7%** (lowest) | 90.4% |
| horse | 97.1% | 97.1% | **97.5%** (highest) | 98.7% |
| ship | 96.4% | 95.9% | 95.4% | 96.2% |
| truck | 94.2% | 95.0% | 93.8% | 97.2% |
| **overall** | **87.36%** | **88.33%** | **89.83%** | **95.57%** |

**Confusion matrix:** `HW11_outputs/part2_confusion_matrix.png` (counts and row-normalized) and `part2_confusion_matrix_counts.csv`.
The full 10×10 matrix is in [`METRICS.md`](METRICS.md). Most frequent errors (B/32, ensemble):

| true → predicted | count |
|---|---|
| deer → horse | 121 |
| cat → dog | 80 |
| dog → cat | 63 |
| frog → cat | 60 |
| automobile → truck | 52 |
| frog → bird | 51 |
| airplane → bird | 51 |
| truck → automobile | 49 |

**Findings**

1. **Strong accuracy with no training.** 89.83% with ViT-B/32 and 95.57% with ViT-L/14, close to the figures in the CLIP paper. The only task input is
   the list of 10 class names.
2. **Prompt engineering helps overall, but not for every class.** The template gains +0.97 points and the ensemble +2.47 (+4.14 on L/14). The single template
   *hurts* deer (−5.1), frog (−5.4) and bird (−2.0). The ensemble recovers deer and frog by averaging away the bias of one wording.
3. **Errors are semantic.** The confusion matrix is block-structured. Animals are confused with animals and vehicles with vehicles. The only common cross-group
   errors share a background: airplane → bird (sky) and ship ↔ airplane (water/sky). Animal ↔ ground-vehicle confusions are almost zero.
4. **Precision and recall disagree for some classes.** *Horse* has 97.5% recall but only 83.4% precision, because it absorbs the deer errors. *Frog* has the
   lowest recall (81.7%) but 95.8% precision.
5. **A larger model fixes the fine-grained classes.** ViT-L/14 improves every class. The gains are largest on deer (+12.2), dog (+9.1), frog (+8.7) and cat (+8.0),
   and deer → horse falls from 12% to 3%. A bigger encoder with 14-px patches recovers more of the detail lost when 32 px is upsampled to 224 px.

## 5. Design decisions

| Decision | Why |
|---|---|
| CIFAR-10 for both parts | The assignment does not name a dataset for Part 1. Using the same 10 classes lets Part 1's similarity analysis explain Part 2's errors |
| 100 images per class, seeded | Meets the "at least 100 of each class" requirement; class-balanced so per-class means are comparable |
| Own embeddings + cosine, not just `logits_per_image` | The assignment asks to extract and normalize embeddings. A sanity cell shows both routes give the same result |
| Raw cosine for Part 1, softmax for the probability panels | Cosine is independent of which other captions are present; softmax is only meaningful within a fixed caption set |
| CLIP's own 18 CIFAR-10 templates | A published, fixed list, so the ensemble is not tuned on the test set |
| Full 10,000-image test set for Part 2 | Gives 1,000 images per class, so per-class accuracy is stable; takes 8.6 s on an A100 |
| ViT-L/14 as an extension | Separates "model is too small" from "images are too small"; 19.7 s on an A100 |

## 6. Limitations

* The class-caption template follows CLIP's published form `"a photo of a {}."`, so two prompts read "a airplane" / "a automobile". It is kept
  for comparability with the CLIP paper's templates. The ensemble includes "the {}" variants that avoid the issue.
* Part 1 uses one seeded sample of 100 images per class. Means are stable (std ≈ 0.013 per class), but individual top-20 rankings would change with a different sample.
* Only CIFAR-10's 32×32 images are used. Accuracy on higher-resolution images would be higher.

## 7. Files

| File | Description |
|---|---|
| `Virupakshappa_Kruthika_HW11.ipynb` | Executed notebook (Colab A100) |
| `HW11_outputs/` | All plots, CSVs, findings text and `metrics.json` written by the notebook |
| `METRICS.md` | All numbers in one place |
| `RUN_LOG.txt` | Environment and what happened during the run |
| `AI_USE.md` | How an AI assistant was used |
| `Demo_11_CLIP.ipynb`, `Demo_11_Knowledge_Distillation.ipynb` | Course demos (CLIP demo was the starting point) |
