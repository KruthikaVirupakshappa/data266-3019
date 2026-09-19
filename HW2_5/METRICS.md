# METRICS — HW2.5

GPU UUID: `GPU-2f3b2119-19c6-e4dc-3fd2-b5b0f2fa6cdb`  |  NVIDIA A100-SXM4-40GB  |  Driver 580.82.07  |  CUDA 13.0


## Table HW2.5.1 — Summary

| Measurement | Your GPU | Notes |
|---|---|---|
| Peak achieved TFLOPS, BF16 | 270.02 | N=16384, 30 reps, GPU GPU-2f3b2119-19c6-e4dc-3fd2-b5b0f2fa6cdb |
| Percentage of theoretical BF16 peak | 86.5% | vendor peak=312.0 TFLOPS (NVIDIA A100 Tensor Core GPU datasheet (A100-SXM4-40GB): https://www.nvidia.com/en-us/data-center/a100/ ; NVIDIA A100 Tensor Core GPU Architecture whitepaper: https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf) |
| Effective bandwidth | 1367.9 GB/s (88.0% of spec) | elementwise add, n=268435456 elements, GPU GPU-2f3b2119-19c6-e4dc-3fd2-b5b0f2fa6cdb |
| Naive attention OOM length | largest success N=17994, smallest failure N=17995 | batch=4, heads=8, head_dim=64 |
| Fused attention OOM length | largest success N=2097152, no failure observed | batch=4, heads=8, head_dim=64 |
| Steady-state / peak throughput | 95.1% | peak(first 30s)=277.32 TFLOPS, steady(final 5min)=263.63 TFLOPS |
| Throttle onset | 5 s | baseline clock=1395 MHz, threshold=95% of baseline |
