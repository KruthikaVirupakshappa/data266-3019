# METRICS

SID4 = 3019, SEED = 3019, HP_ID = 3019 mod 6 = 1 → hidden layers `[128, 64, 32]`, learning rate 0.001, epochs 30.

## Part 1 — Neural Networks on the Diabetes Dataset (`neural_networks.ipynb`)

Split: 70% train / 15% val / 15% test, `random_state = SEED = 3019` (fixed for every run below).
Metric: accuracy and binary cross-entropy loss on the held-out test set.

### 1.1 Single-seed baseline vs. HP_ID comparison (training seed = SEED)

| Framework  | Model                    | Test Accuracy | Test Loss |
|------------|---------------------------|:---:|:---:|
| PyTorch    | Baseline [64, 32]         | 0.7719 | 0.4653 |
| PyTorch    | HP_ID 1 [128, 64, 32]     | 0.7719 | 0.5397 |
| TensorFlow | Baseline [64, 32]         | 0.7456 | 0.4514 |
| TensorFlow | HP_ID 1 [128, 64, 32]     | 0.7456 | 0.5343 |

### 1.2 Multi-seed evaluation — mean ± std test accuracy (3 runs: seeds 3019, 3020, 3021; split fixed)

| Framework  | Model                  | Run 1 (seed 3019) | Run 2 (seed 3020) | Run 3 (seed 3021) | Mean | Std |
|------------|--------------------------|:---:|:---:|:---:|:---:|:---:|
| PyTorch    | Baseline [64, 32]       | 0.7719 | 0.7544 | 0.7719 | 0.7661 | 0.0101 |
| PyTorch    | HP_ID 1 [128, 64, 32]   | 0.7807 | 0.7368 | 0.7895 | 0.7690 | 0.0282 |
| TensorFlow | Baseline [64, 32]       | 0.7456 | 0.7632 | 0.7895 | 0.7661 | 0.0221 |
| TensorFlow | HP_ID 1 [128, 64, 32]   | 0.7456 | 0.7632 | 0.7719 | 0.7602 | 0.0134 |

**Verdict:** baseline vs. HP_ID mean accuracy is statistically indistinguishable in both frameworks (ranges overlap within one std). Training behavior differs — the HP_ID model overfits more: its validation loss bottoms out earlier (epoch 4, both frameworks) and then rises further (PyTorch: 0.454 → 0.605; TensorFlow: 0.463 → 0.654 by epoch 30) while training loss keeps dropping (PyTorch: 0.269; TensorFlow: 0.234), versus a much milder train/val gap for the baseline.

## Part 2 — CUDA Matrix Multiplication: CPU vs. GPU (`cuda.ipynb`, `matmul.cu`)

GPU: Tesla T4 (Driver 580.82.07, CUDA 13.0). Compiled with `nvcc -O3 -arch=sm_75`. Block size 16×16 (256 threads/block).

### 2.1 Primary results (N = 256, 1024, 4096)

| Matrix size (N) | CPU (ms) | GPU kernel (ms) | H2D+D2H (ms) | GPU end-to-end (ms) | Speedup (end-to-end) | Max abs diff vs. CPU |
|---:|---:|---:|---:|---:|---:|---:|
| 256  | 3.012     | 0.259   | 1.142  | 1.401   | 2.15x  | 2.29e-05 |
| 1024 | 269.659   | 5.691   | 4.843  | 10.534  | 25.60x | 9.16e-05 |
| 4096 | 24548.346 | 340.887 | 73.726 | 414.613 | 59.21x | 4.27e-04 |

### 2.2 Crossover search (N = 8, 16, 32, 64, 128)

| Matrix size (N) | CPU (ms) | GPU kernel (ms) | H2D+D2H (ms) | GPU end-to-end (ms) | Speedup (end-to-end) |
|---:|---:|---:|---:|---:|---:|
| 8   | 0.002 | 0.086 | 0.046 | 0.132 | 0.015x |
| 16  | 0.003 | 0.104 | 0.037 | 0.141 | 0.021x |
| 32  | 0.010 | 0.094 | 0.040 | 0.134 | 0.075x |
| 64  | 0.112 | 0.148 | 0.060 | 0.208 | 0.539x |
| 128 | 0.409 | 0.092 | 0.146 | 0.238 | 1.720x |

**Crossover point:** between N = 64 (GPU still ~1.9x slower end-to-end) and N = 128 (GPU 1.72x faster end-to-end) — GPU end-to-end time only becomes worthwhile once the matmul's O(N³) CPU work outweighs the fixed per-launch overhead of `cudaMalloc`/`cudaMemcpy`/kernel launch, which doesn't shrink with N.

### 2.3 Nsight Systems (`nsys profile --stats=true`) cross-check, N = 4096

| Component | Time |
|---|---:|
| `matMulKernel` (cuda_gpu_kern_sum) | 345.83 ms |
| Device→Host copy | 43.09 ms |
| Host→Device copy | 29.63 ms |
| Combined transfer | 72.72 ms |

Matches the `cudaEvent`-based timings in 2.1 within measurement noise (kernel 340.887 ms vs. 345.83 ms; transfer 73.726 ms vs. 72.72 ms).
