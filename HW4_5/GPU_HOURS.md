# GPU Reservation and GPU-Hour Record — HW4.a / HW4.5

**Reservation.** The work runs on Kaggle's free GPU quota (30 GPU-hours per week), not on the lab GPUs, so there
is no lab reservation. The TA allows Kaggle for this assignment.
- **Reservation record:** `kaggle_session_settings.png`, a screenshot of the Kaggle session options taken at the end of the HW4.5 session. It shows:
  - Accelerator: GPU T4 ×2
  - Persistence: none
  - Environment: pinned to the original
  - Internet: on
  - The quota meter

**GPUs.** Kaggle assigned different physical cards in each session. All are Tesla T4, 15,360 MiB, 70 W:

| Session | GPU 0 | GPU 1 | Capture |
|---|---|---|---|
| HW4.a | `GPU-b79579af-7974-7223-b345-58dd31bcfdb4` (used) | `GPU-edea99b0-f5ba-522d-7c8c-45f84d177401` (idle) | `hw4a_outputs/nvidia_smi_GPU-b79579af-….txt` |
| HW4.5 | `GPU-221249f1-43ad-ea2e-599d-cb0182694ae1` | `GPU-4c4fa887-5558-9314-28cc-0cd89488df2f` | `hw45_outputs/nvidia_smi_GPU-*.txt` (both), `nvidia_smi_topo.txt` |

Kaggle bills a T4 ×2 session for its whole duration, including install and idle time.

## Log

All times are UTC (PDT = UTC−7).
- **Execution windows** come from the cell execution timestamps that Jupyter stored in each executed notebook.
- **HW4.a session span:** reconstructed from the outputs' download time and the save time of the failed first attempt, since that session was closed before its times were noted.

| Date (UTC) | Notebook | Execution window (UTC) | Execution time | Session evidence | GPUs | Notes |
|---|---|---|---|---|---|---|
| 2026-10-27 | `Virupakshappa_Kruthika_HW4a.ipynb`, first attempt | ≈23:25 → 23:30 | ≈5 min | Failed notebook saved 23:30 | T4 ×2 | Crashed at the import cell (torchaudio CUDA mismatch); no training done |
| 2026-10-27/28 | `Virupakshappa_Kruthika_HW4a.ipynb` | 23:47:50 → 00:04:42 | 16.9 min (0.28 h) | Outputs downloaded 00:07:37 | T4 ×2 (GPU 0 used) | Full run, zero errors |
| 2026-10-28 | `Virupakshappa_Kruthika_HW4_5.ipynb` | 01:47:02 → 04:20:30 | 153.5 min (2.56 h) | Kaggle session meter read 2 h 36 min after the run | T4 ×2 (both used) | Full run, zero errors; 64 measurement processes (57 ok, 7 expected out-of-memory) |

## Totals

| Measure | Hours |
|---|---|
| Notebook execution, HW4.a | 0.28 |
| Notebook execution, HW4.5 | 2.56 |
| **Kaggle GPU quota used (both sessions), from the quota meter** | **3 h 23 min (3.38 h) of 30 h** |

- **How the quota splits:**
  - The quota meter was read once, at the end of the HW4.5 session.
  - The HW4.5 session accounts for about 2.6–2.7 h of it, since the session meter read 2 h 36 min shortly after the run finished.
  - That leaves about 0.7 h for the HW4.a session, which matches the ≤ 0.7 h reconstructed for it.
- **Why the quota exceeds execution time:** it is higher than the notebook execution time because Kaggle also bills install time and idle time.
- **HW4.5 Part E estimate:** one full fine-tune (45,615 tweets × 4 epochs) would take 1.06 GPU-hours with the HW4 settings, or 0.33 GPU-hours with the recommended AMP + 8-bit AdamW configuration (`METRICS.md`, Part E).
