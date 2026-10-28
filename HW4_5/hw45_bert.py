"""HW4.5 BERT runner: one configuration per process, so every measurement starts with clean GPU memory.

Modes
  train     full fine-tune with the HW4.a loop (per-epoch train time, val/test accuracy, peak memory)
  probe     a few optimizer steps at one batch size, to find the largest batch that fits
  bench     timed steps for DDP scaling (run under torchrun); --no-sync skips the gradient all-reduce
  allreduce NCCL all-reduce bandwidth between the GPUs (run under torchrun)

Writes one JSON file (--out). An out-of-memory error is a result ("status": "oom"), not a crash.
"""
import argparse
import contextlib
import json
import os
import random
import subprocess
import threading
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, TensorDataset
from transformers import BertForSequenceClassification, get_linear_schedule_with_warmup
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

SEED = 3019
MODEL_NAME = "bert-base-uncased"
LR, WEIGHT_DECAY, WARMUP_FRAC, CLIP = 2e-5, 0.01, 0.1, 1.0      # HW4.a settings

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["train", "probe", "bench", "allreduce"], required=True)
p.add_argument("--out", required=True)
p.add_argument("--data", default="hw45_data.pt")
p.add_argument("--batch-size", type=int, default=32, help="physical batch per GPU")
p.add_argument("--accum", type=int, default=1, help="gradient-accumulation micro-batches per optimizer step")
p.add_argument("--epochs", type=int, default=4)
p.add_argument("--amp", action="store_true", help="FP16 autocast + GradScaler (T4 has no BF16)")
p.add_argument("--grad-ckpt", action="store_true", help="activation (gradient) checkpointing")
p.add_argument("--optim", choices=["adamw", "adamw8bit", "adafactor"], default="adamw")
p.add_argument("--steps", type=int, default=3, help="timed optimizer steps (probe/bench)")
p.add_argument("--warmup-steps", type=int, default=1, help="untimed steps before timing (probe/bench)")
p.add_argument("--no-sync", action="store_true", help="bench under DDP without gradient all-reduce")
p.add_argument("--numel", type=int, default=109_484_547, help="all-reduce size in fp32 elements (= BERT grads)")
args = p.parse_args()

# ---------------------------------------------------------------- distributed / device
WORLD = int(os.environ.get("WORLD_SIZE", 1))
RANK = int(os.environ.get("RANK", 0))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
if WORLD > 1:
    dist.init_process_group("nccl")
torch.cuda.set_device(LOCAL_RANK)
device = torch.device("cuda", LOCAL_RANK)
PHYS_GPU = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[LOCAL_RANK]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def is_oom(e):
    msg = str(e)
    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in msg or "CUBLAS_STATUS_ALLOC_FAILED" in msg


class GpuMonitor(threading.Thread):
    """Samples SM clock, temperature, power and utilization of this process's physical GPU once per second."""

    FIELDS = ["sm_clock_mhz", "temp_c", "power_w", "util_pct"]

    def __init__(self):
        super().__init__(daemon=True)
        self.samples, self.halt = [], threading.Event()

    def run(self):
        while not self.halt.is_set():
            try:
                out = subprocess.run(["nvidia-smi", f"--id={PHYS_GPU}", "--format=csv,noheader,nounits",
                                      "--query-gpu=clocks.sm,temperature.gpu,power.draw,utilization.gpu"],
                                     capture_output=True, text=True, timeout=5).stdout
                vals = [float(v) if v.strip().replace(".", "", 1).isdigit() else np.nan for v in out.split(",")]
                if len(vals) == 4:
                    self.samples.append(vals)
            except Exception:
                pass
            self.halt.wait(1.0)

    def summary(self):
        self.halt.set()
        if not self.samples:
            return {}
        a = np.array(self.samples)
        return {"n_samples": len(a), "sm_clock_mean_mhz": float(np.nanmean(a[:, 0])), "sm_clock_min_mhz": float(np.nanmin(a[:, 0])),
                "temp_max_c": float(np.nanmax(a[:, 1])), "power_mean_w": float(np.nanmean(a[:, 2])),
                "util_mean_pct": float(np.nanmean(a[:, 3]))}


result = {"config": vars(args), "world_size": WORLD, "phys_gpu": PHYS_GPU, "gpu": torch.cuda.get_device_name(device),
          "torch": torch.__version__, "status": "ok"}


def write_result():
    if RANK == 0:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)


def peak_memory():
    result["peak_mem_allocated_gb"] = torch.cuda.max_memory_allocated(device) / 1024**3
    result["peak_mem_reserved_gb"] = torch.cuda.max_memory_reserved(device) / 1024**3


# ---------------------------------------------------------------- all-reduce bandwidth (no model needed)
if args.mode == "allreduce":
    assert WORLD > 1, "run under torchrun with 2 processes"
    sizes = sorted({1 << 20, 16 << 20, 64 << 20, 256 << 20, args.numel * 4})
    rows = []
    for nbytes in sizes:
        x = torch.ones(nbytes // 4, device=device)
        for _ in range(5):
            dist.all_reduce(x)
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter()
        n_iter = 20
        for _ in range(n_iter):
            dist.all_reduce(x)
        torch.cuda.synchronize()
        t = (time.perf_counter() - t0) / n_iter
        algbw = nbytes / t / 1e9
        rows.append({"bytes": nbytes, "time_ms": t * 1000, "algbw_gbs": algbw,
                     "busbw_gbs": algbw * 2 * (WORLD - 1) / WORLD})
        del x
    result["allreduce"] = rows
    write_result()
    dist.destroy_process_group()
    raise SystemExit(0)

# ---------------------------------------------------------------- data, model, optimizer
D = torch.load(args.data)
train_ds = TensorDataset(D["train_ids"], D["train_mask"], D["train_y"])
val_ds = TensorDataset(D["val_ids"], D["val_mask"], D["val_y"])
test_ds = TensorDataset(D["test_ids"], D["test_mask"], D["test_y"])

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats(device)
monitor = GpuMonitor()
monitor.start()

set_seed(SEED)
model = BertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3).to(device)
if args.grad_ckpt:
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


def make_optimizer(params):
    if args.optim == "adamw8bit":
        try:
            import bitsandbytes as bnb
            opt = bnb.optim.AdamW8bit(params, lr=LR, weight_decay=WEIGHT_DECAY)
            result["optimizer_used"] = f"bitsandbytes.optim.AdamW8bit (bitsandbytes {bnb.__version__})"
            return opt
        except Exception as e:                       # bitsandbytes missing or no kernels for this GPU/CUDA
            result["optimizer_fallback_reason"] = f"{type(e).__name__}: {e}"[:300]
            args.optim = "adafactor"
    if args.optim == "adafactor":
        from transformers.optimization import Adafactor
        result["optimizer_used"] = "transformers Adafactor (factored second moment, no first moment)"
        return Adafactor(params, lr=LR, weight_decay=WEIGHT_DECAY, scale_parameter=False, relative_step=False,
                         warmup_init=False)
    result["optimizer_used"] = "torch.optim.AdamW"
    return torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)


optimizer = make_optimizer(model.parameters())
if WORLD > 1:
    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[LOCAL_RANK])
scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
autocast = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=args.amp)


def optimizer_step(micro_batches, sync=True):
    """One optimizer step over a list of (ids, mask, y) micro-batches; returns summed loss x samples."""
    total = 0.0
    for i, (ids, mask, y) in enumerate(micro_batches):
        last = i == len(micro_batches) - 1
        no_sync = WORLD > 1 and (not sync or not last)
        with (model.no_sync() if no_sync else contextlib.nullcontext()):
            with autocast():
                out = model(input_ids=ids.to(device, non_blocking=True), attention_mask=mask.to(device, non_blocking=True),
                            labels=y.to(device, non_blocking=True))
            scaler.scale(out.loss / len(micro_batches)).backward()
        total += out.loss.item() * len(y)
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    return total


@torch.no_grad()
def evaluate(ds):
    model.eval()
    loss, correct = 0.0, 0
    for ids, mask, y in DataLoader(ds, batch_size=64):
        with autocast():
            out = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=y.to(device))
        loss += out.loss.float().item() * len(y)
        correct += (out.logits.argmax(-1).cpu() == y).sum().item()
    model.train()
    return loss / len(ds), correct / len(ds)


def random_batches(n_batches, bs, gen):
    """Batches drawn with replacement, so a probe can exceed the 3,500-row training set."""
    n = len(train_ds)
    for _ in range(n_batches):
        idx = torch.randint(0, n, (bs,), generator=gen)
        yield D["train_ids"][idx], D["train_mask"][idx], D["train_y"][idx]


try:
    model.train()
    if args.mode == "train":
        assert WORLD == 1, "train mode is single-GPU"
        g = torch.Generator().manual_seed(SEED)
        loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=g)
        steps_per_epoch = -(-len(loader) // args.accum)
        total_steps = args.epochs * steps_per_epoch
        scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP_FRAC * total_steps), total_steps)
        result.update(effective_batch=args.batch_size * args.accum, steps_per_epoch=steps_per_epoch,
                      total_optimizer_steps=total_steps)
        history = []
        torch.cuda.synchronize()
        t_run = time.perf_counter()
        for epoch in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            running, seen, group = 0.0, 0, []
            for i, batch in enumerate(loader):
                group.append(batch)
                if len(group) == args.accum or i == len(loader) - 1:
                    running += optimizer_step(group)
                    seen += sum(len(b[2]) for b in group)
                    scheduler.step()
                    group = []
            torch.cuda.synchronize()
            train_time = time.perf_counter() - t0
            val_loss, val_acc = evaluate(val_ds)
            test_loss, test_acc = evaluate(test_ds)
            history.append({"epoch": epoch, "train_loss": running / seen, "val_loss": val_loss, "val_acc": val_acc,
                            "test_acc": test_acc, "train_time_s": train_time, "samples_per_s": seen / train_time})
            print(json.dumps(history[-1]), flush=True)
        torch.cuda.synchronize()
        best = min(history, key=lambda h: h["val_loss"])
        result.update(history=history, total_time_s=time.perf_counter() - t_run,
                      train_time_s=sum(h["train_time_s"] for h in history),
                      samples_per_s=sum(len(train_ds) for _ in history) / sum(h["train_time_s"] for h in history),
                      epoch_time_s=float(np.mean([h["train_time_s"] for h in history])),
                      best_epoch=best["epoch"], test_acc_best_epoch=best["test_acc"], test_acc_final=history[-1]["test_acc"],
                      val_acc_best_epoch=best["val_acc"])

    else:  # probe / bench: random batches, fixed number of timed optimizer steps
        gen = torch.Generator().manual_seed(SEED + RANK)
        times = []
        for s, batch in enumerate(random_batches(args.warmup_steps + args.steps, args.batch_size, gen)):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            optimizer_step([batch], sync=not args.no_sync)
            torch.cuda.synchronize()
            if s >= args.warmup_steps:
                times.append(time.perf_counter() - t0)
        step = float(np.mean(times))
        result.update(step_time_s=step, step_time_std_s=float(np.std(times)), step_times_s=times,
                      samples_per_s=WORLD * args.batch_size / step, samples_per_s_per_gpu=args.batch_size / step)

except Exception as e:
    if not is_oom(e):
        raise
    result["status"] = "oom"
    result["error"] = f"{type(e).__name__}: {str(e)[:300]}"

peak_memory()
result["gpu_monitor"] = monitor.summary()
write_result()
print(json.dumps({k: v for k, v in result.items() if k not in ("history", "step_times_s", "config")}), flush=True)
if WORLD > 1:
    dist.destroy_process_group()
