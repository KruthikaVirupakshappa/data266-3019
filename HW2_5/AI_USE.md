# AI_USE.md — HW2.5: GPU Assignment I

## Which parts did you use an assistant for, and which did you write yourself?

I used Claude to help me understand the concepts this assignment is built on before I touched
any code — what TF32/FP16/BF16 tensor-core precision actually changes at the hardware level,
why a naive attention implementation is quadratic in memory while a fused/Flash-Attention
kernel is not, and what "arithmetic intensity" and the roofline model mean when classifying an
operation as compute-bound vs. memory-bound. I also used it to scaffold the benchmarking
boilerplate in the notebook: the warm-up/timed-repetition pattern for `matmul_tflops`, the
`nvidia-smi -q` field-parsing helper in Part A, the binary-search OOM-boundary finder in Part D,
and the background-thread sampler for the 20-minute sustained-load test in Part E.

I wrote/decided myself: which GPU to actually run on, the head-dimension/batch-size
justification in Part D, the plateau interpretation for each precision in Part B, the
compute/memory-bound classification discussion in Part C, and reviewing every generated number
against the assignment's own instructions before accepting it — which is how the error below
was actually caught.

## Give one specific thing it produced that was wrong

When I set up the notebook, the vendor-spec cell (Part A) that supplies the denominators for
"% of theoretical peak" and "% of specified bandwidth" was filled in with RTX 4090 numbers —
carried over from the assignment's own template, which is written assuming a 4090/5090 — and
never updated after I switched to running on an A100. The notebook still computed and reported
percentages against those RTX 4090 numbers. After I ran the full sweep on the A100,
came out with:

```
| Percentage of theoretical BF16 peak | 161.8% | vendor peak=165.2 TFLOPS (RTX 4090) |
| Effective bandwidth | 1394.2 GB/s (138.3% of spec 1008 GB/s) |
```

Both numbers are above 100% of the card's own theoretical peak, which is not physically
possible for a dense benchmark.

## How did you find out? What did the failure look like?

AI flagged that a "% of theoretical peak" or "% of specified bandwidth" reported above 100% is an internal-consistency failure, not a real result: it means the GPU actually used and the GPU whose spec sheet is being used as the denominator don't match. Tracing it back, the `THEORETICAL_PEAK_TFLOPS` and `SPEC_BANDWIDTH_GBPS` constants in the Part A cell were still hardcoded to RTX 4090 datasheet values (`bf16: 165.2`, `1008 GB/s`) even though `torch.cuda.get_device_name(0)` printed `NVIDIA A100-SXM4-40GB` earlier in the same notebook — the benchmark code itself was correct, only the reference numbers it was being divided by were for the wrong card.

## What did you change, and why does your version work?

I replaced the RTX 4090 citation and constants with the NVIDIA A100-SXM4-40GB datasheet values
(dense, non-sparse): FP32 19.5 TFLOPS, TF32 156 TFLOPS, FP16/BF16 312 TFLOPS, and HBM2 bandwidth
1555 GB/s, cited from the NVIDIA A100 datasheet and the Ampere architecture whitepaper. I then
re-ran the full notebook so every downstream cell that depends on those constants (Part B's %
of peak, Part C's bandwidth % and roofline ridge point, and the Part F summary table) was
recomputed against the correct denominator instead of just patching the displayed numbers.
After the re-run, `METRICS.md` shows 86.5% of theoretical BF16 peak and 88.0% of specified
bandwidth — both under 100%, consistent with real hardware, and consistent with the GPU UUID
that Part A actually recorded for the run.
