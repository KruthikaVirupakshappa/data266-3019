# AI-Use Appendix - First Last
1. Which parts did you use an assistant for, and which did you write yourself?

Since I am new to PyTorch and TensorFlow, I used Claude to help create the baseline models. However, I carefully reviewed, understood, and ran each cell myself. I independently handled the data loading, preprocessing, splitting, and visualization.


2. Give one specific thing it produced that was wrong — a tensor shape error, a deprecated API, a loss function that trained but was wrong, a plausible-looking metric computed incorrectly. Paste the wrong output.

Claude's first version of the baseline-vs-HP_ID comparison trained each model exactly once and presented that single run as the result, e.g.:

PyTorch  | Baseline [64,32]        | Test Accuracy 0.7719
PyTorch  | HP_ID 1 [128,64,32]     | Test Accuracy 0.7719
TensorFlow | Baseline [64,32]      | Test Accuracy 0.7456
TensorFlow | HP_ID 1 [128,64,32]   | Test Accuracy 0.7456

This was presented as if it were a stable comparison between the baseline and the modified model, with no indication of how much these numbers could shift on a different training run.

3. How did you find out? What did the failure look like?

I checked this against the assignment's "Measurement and analysis" instructions, which explicitly require training each model three times with training seeds SEED, SEED+1, and SEED+2, and reporting the mean and standard deviation of test accuracy, not a single run. Claude's original notebook had no repeated trials and no variance measure at all, so there was no way to tell whether the tie in accuracy between baseline and HP_ID was real or just noise from one particular weight initialization.

4. What did you change, and why does your version work?

I had Claude add a proper multi-seed evaluation: reusable training functions parameterized by a `train_seed`, run three times per model/framework (seeds 3019, 3020, 3021) with the data split held fixed, and the mean ± std of test accuracy reported for each. That produced, e.g., PyTorch baseline = 0.7661 ± 0.0101 vs. PyTorch HP_ID = 0.7690 ± 0.0282 — which shows the two models' accuracies overlap within one standard deviation, so the "tie" from the single-run version wasn't a real result, it just happened to be one likely outcome among several. My version is correct because it reports the actual run-to-run variability instead of one training run's numbers, which is what the assignment's measurement requirement is checking for.