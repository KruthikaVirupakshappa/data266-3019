# METRICS — Homework 11: CLIP Caption–Image Similarity and Zero-Shot CIFAR-10

All values come from the executed `Virupakshappa_Kruthika_HW11.ipynb` and from `HW11_outputs/*.csv` / `metrics.json`.

## 1. Environment

| Item | Value |
|---|---|
| Platform | Google Colab, GPU runtime |
| GPU | NVIDIA A100-SXM4-40GB (CUDA); encoders run under fp16 autocast, embeddings normalized in fp32 |
| torch / torchvision | 2.14.1+cu130 / 0.29.1+cu130 |
| transformers | 5.22.1 |
| scikit-learn | 1.6.1 |
| Seed | 3019 (Python `random`, NumPy, PyTorch); inference is deterministic |

## 2. Models

| Item | ViT-B/32 (main) | ViT-L/14 (extension) |
|---|---|---|
| Checkpoint | `openai/clip-vit-base-patch32` | `openai/clip-vit-large-patch14` |
| Parameters | 151.3 M | ~428 M |
| Embedding dim | 512 | 768 |
| Input size | 224 × 224 | 224 × 224 |
| exp(logit_scale) | 100.0 | 100.0 |
| Time to embed 10,000 test images | 8.6 s | 19.7 s |

Sanity check (8 images × 10 captions): `100·cos` from our normalized embeddings vs `model(**inputs).logits_per_image`:
max |difference| = 0.0138 logits (fp16 vs fp32), same argmax for all 8 images.

## 3. Data

| Item | Value |
|---|---|
| Dataset | CIFAR-10 test split (torchvision), 10,000 RGB images, 32 × 32, 1,000 per class |
| Part 1 sample | 100 per class, drawn with `np.random.default_rng(3019)` without replacement → 1,000 images |
| Part 2 | all 10,000 test images |
| Preprocessing | `CLIPProcessor`: bicubic resize to 224, center crop 224, CLIP mean/std normalization |

## 4. Part 1 — caption vs. images

Main caption: `"a photo of a dog."`. Cosine over all 1,000 images: min 0.1548, max 0.2828, mean 0.2174, std 0.0250.

### 4.1 Per-class similarity to the main caption

| class | mean | std | min | max |
|---|---|---|---|---|
| dog | 0.2584 | 0.0131 | 0.1964 | 0.2828 |
| cat | 0.2380 | 0.0133 | 0.2035 | 0.2693 |
| deer | 0.2317 | 0.0134 | 0.1996 | 0.2774 |
| frog | 0.2263 | 0.0141 | 0.1832 | 0.2583 |
| bird | 0.2223 | 0.0148 | 0.1926 | 0.2627 |
| horse | 0.2184 | 0.0145 | 0.1786 | 0.2661 |
| airplane | 0.1998 | 0.0114 | 0.1673 | 0.2328 |
| automobile | 0.1938 | 0.0111 | 0.1589 | 0.2225 |
| truck | 0.1936 | 0.0117 | 0.1621 | 0.2284 |
| ship | 0.1913 | 0.0134 | 0.1548 | 0.2198 |

Top-100 images by score: dog 74, cat 13, deer 6, bird 4, horse 2, frog 1 (no vehicles).

### 4.2 Retrieval quality of every class caption (`part1_retrieval_metrics.csv`)

Precision@100 = share of the caption's 100 highest-scoring images that belong to its class. Margin = mean cosine of the true class minus the best other class.

| caption | Precision@100 | ROC-AUC | mean cos (own class) | best other class | mean cos (best other) | margin |
|---|---|---|---|---|---|---|
| a photo of a ship. | 0.88 | 0.9936 | 0.2540 | airplane | 0.2192 | 0.0348 |
| a photo of a airplane. | 0.87 | 0.9936 | 0.2558 | bird | 0.2061 | 0.0497 |
| a photo of a automobile. | 0.84 | 0.9852 | 0.2481 | truck | 0.2282 | 0.0199 |
| a photo of a truck. | 0.85 | 0.9847 | 0.2538 | automobile | 0.2190 | 0.0348 |
| a photo of a deer. | 0.81 | 0.9804 | 0.2664 | cat | 0.2116 | 0.0548 |
| a photo of a bird. | 0.87 | 0.9775 | 0.2677 | frog | 0.2301 | 0.0376 |
| a photo of a horse. | 0.80 | 0.9753 | 0.2669 | deer | 0.2374 | 0.0295 |
| a photo of a frog. | 0.77 | 0.9630 | 0.2489 | bird | 0.2129 | 0.0360 |
| a photo of a dog. | 0.74 | 0.9609 | 0.2584 | cat | 0.2380 | 0.0204 |
| a photo of a cat. | 0.75 | 0.9584 | 0.2581 | dog | 0.2267 | 0.0314 |

### 4.3 Extra captions (mean cosine)

| caption | animal images (6 classes) | vehicle images (4 classes) | all images |
|---|---|---|---|
| a photo of an animal. | 0.242 | 0.208 | — |
| a photo of a vehicle. | 0.205 | 0.232 | — |
| a blurry low-resolution photo. | — | — | 0.245 (vs 0.258 for the matching class caption) |

Full class × caption means: `HW11_outputs/part1_mean_similarity_class_x_caption.csv`.

## 5. Part 2 — zero-shot classification (10,000 test images)

### 5.1 Overall accuracy

| model | prompt strategy | templates | top-1 | top-5 |
|---|---|---|---|---|
| ViT-B/32 | class name only | 1 | 87.36% | 99.15% |
| ViT-B/32 | single template | 1 | 88.33% | 99.25% |
| ViT-B/32 | 18-template ensemble | 18 | **89.83%** | 99.63% |
| ViT-L/14 | class name only | 1 | 91.43% | 99.22% |
| ViT-L/14 | single template | 1 | 95.17% | 99.53% |
| ViT-L/14 | 18-template ensemble | 18 | **95.57%** | 99.63% |

### 5.2 Per-class accuracy (`part2_per_class_accuracy.csv`)

| class | B/32 name only | B/32 single template | B/32 ensemble | L/14 ensemble | L/14 − B/32 (ensemble) |
|---|---|---|---|---|---|
| airplane | 81.1% | 89.1% | 91.5% | 95.5% | +4.0 |
| automobile | 89.8% | 93.3% | 94.3% | 97.5% | +3.2 |
| bird | 91.7% | 89.7% | 89.1% | 95.9% | +6.8 |
| cat | 79.2% | 85.7% | 85.2% | 93.2% | +8.0 |
| deer | 82.0% | 76.9% | 82.4% | 94.6% | +12.2 |
| dog | 85.2% | 89.1% | 87.4% | 96.5% | +9.1 |
| frog | 76.9% | 71.5% | 81.7% | 90.4% | +8.7 |
| horse | 97.1% | 97.1% | 97.5% | 98.7% | +1.2 |
| ship | 96.4% | 95.9% | 95.4% | 96.2% | +0.8 |
| truck | 94.2% | 95.0% | 93.8% | 97.2% | +3.4 |
| overall | 87.36% | 88.33% | 89.83% | 95.57% | +5.74 |

### 5.3 Confusion matrix — ViT-B/32, 18-template ensemble (rows = true, columns = predicted)

| | airplane | automobile | bird | cat | deer | dog | frog | horse | ship | truck |
|---|---|---|---|---|---|---|---|---|---|---|
| **airplane** | **915** | 6 | 51 | 0 | 0 | 1 | 1 | 0 | 21 | 5 |
| **automobile** | 2 | **943** | 0 | 0 | 0 | 0 | 0 | 1 | 2 | 52 |
| **bird** | 10 | 1 | **891** | 16 | 35 | 6 | 10 | 30 | 1 | 0 |
| **cat** | 2 | 5 | 22 | **852** | 12 | 80 | 11 | 13 | 3 | 0 |
| **deer** | 3 | 0 | 21 | 9 | **824** | 10 | 9 | 121 | 2 | 1 |
| **dog** | 0 | 1 | 19 | 63 | 15 | **874** | 5 | 20 | 3 | 0 |
| **frog** | 1 | 3 | 51 | 60 | 26 | 24 | **817** | 9 | 9 | 0 |
| **horse** | 4 | 1 | 5 | 4 | 7 | 4 | 0 | **975** | 0 | 0 |
| **ship** | 28 | 10 | 2 | 0 | 1 | 1 | 0 | 0 | **954** | 4 |
| **truck** | 0 | 49 | 1 | 0 | 0 | 0 | 0 | 0 | 12 | **938** |

### 5.4 Precision / recall / F1 — ViT-B/32, 18-template ensemble

| class | precision | recall | F1 |
|---|---|---|---|
| airplane | 0.9482 | 0.9150 | 0.9313 |
| automobile | 0.9254 | 0.9430 | 0.9341 |
| bird | 0.8382 | 0.8910 | 0.8638 |
| cat | 0.8486 | 0.8520 | 0.8503 |
| deer | 0.8957 | 0.8240 | 0.8583 |
| dog | 0.8740 | 0.8740 | 0.8740 |
| frog | 0.9578 | 0.8170 | 0.8818 |
| horse | 0.8340 | 0.9750 | 0.8990 |
| ship | 0.9474 | 0.9540 | 0.9507 |
| truck | 0.9380 | 0.9380 | 0.9380 |
| macro avg | 0.9007 | 0.8983 | 0.8981 |

### 5.5 Most frequent confusions (`part2_top_confusions.csv`)

| true → predicted | count | share of true class |
|---|---|---|
| deer → horse | 121 | 12.1% |
| cat → dog | 80 | 8.0% |
| dog → cat | 63 | 6.3% |
| frog → cat | 60 | 6.0% |
| automobile → truck | 52 | 5.2% |
| frog → bird | 51 | 5.1% |
| airplane → bird | 51 | 5.1% |
| truck → automobile | 49 | 4.9% |
| bird → deer | 35 | 3.5% |
| bird → horse | 30 | 3.0% |

ViT-L/14 (ensemble, row-normalized, from `part2_vitl14_comparison.png`): deer → horse 0.03, cat → dog 0.04, dog → cat 0.03, frog → cat 0.04, automobile → truck 0.03.
