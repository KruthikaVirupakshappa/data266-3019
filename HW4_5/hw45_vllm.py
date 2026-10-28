"""HW4.5 Part D: vLLM serving re-run (same protocol as HW4.a) and KV-cache memory vs context length.

Modes
  bench  HW4.a Table HW4.1 protocol: 128 new tokens, greedy, ignore_eos, batch sizes 1, 8, 32 (then batch 1 again)
  kv     batch of 8 requests at increasing context lengths, max_model_len = model limit

Writes one JSON file (--out). vLLM's own log lines (KV cache size in tokens) are parsed by the notebook.
"""
import argparse
import json
import time

import numpy as np

GEN_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SEED = 3019
SYSTEM = "You are a careful annotator of social-media sentiment."
INSTRUCTION = ("Classify the sentiment of this tweet as exactly one of: negative, neutral, positive.\n"
               "Answer in the form 'Label: <label>. Reason: <one sentence>'.\n\nTweet: {tweet}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["bench", "kv"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--texts", default="hw45_test_texts.json")
    p.add_argument("--gpu-util", type=float, default=0.85)
    args = p.parse_args()

    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(GEN_MODEL)
    cfg = AutoConfig.from_pretrained(GEN_MODEL)
    tweets = json.load(open(args.texts))
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    kv_bytes_per_token = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * head_dim * 2     # K and V, fp16
    result = {"mode": args.mode, "model": GEN_MODEL, "gpu_memory_utilization": args.gpu_util,
              "kv_bytes_per_token": kv_bytes_per_token, "num_layers": cfg.num_hidden_layers,
              "num_kv_heads": cfg.num_key_value_heads, "head_dim": head_dim,
              "model_max_position": cfg.max_position_embeddings}

    if args.mode == "bench":
        llm = LLM(model=GEN_MODEL, dtype="half", seed=SEED, max_model_len=2048, gpu_memory_utilization=args.gpu_util,
                  enable_prefix_caching=False)
        prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                            {"role": "user", "content": INSTRUCTION.format(tweet=t)}],
                                           tokenize=False, add_generation_prompt=True) for t in tweets]
        params = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)
        n_calls = {1: 16, 8: 8, 32: 8}
        offset = {1: 0, 8: 16, 32: 80}

        def batches(bs, n, start):
            for k in range(n):
                yield [prompts[(start + k * bs + i) % len(prompts)] for i in range(bs)]

        rows = []
        # batch 1 is measured first and again last, to test whether its HW4.a result depended on run order
        for label, bs, start in [("batch 1 (first)", 1, 0), ("batch 8", 8, 16), ("batch 32", 32, 80),
                                 ("batch 1 (repeat, last)", 1, 340)]:
            for b in batches(bs, 2, 600):
                llm.generate(b, params, use_tqdm=False)
            lat, tokens, wall = [], 0, 0.0
            for b in batches(bs, n_calls[bs], start):
                t0 = time.perf_counter()
                outs = llm.generate(b, params, use_tqdm=False)
                dt = time.perf_counter() - t0
                lat += [dt] * bs
                wall += dt
                tokens += sum(len(o.outputs[0].token_ids) for o in outs)
            lat_ms = np.array(lat) * 1000
            rows.append({"configuration": f"vLLM, {label}", "batch_size": bs, "requests": len(lat),
                         "tokens_per_s": tokens / wall, "p50_latency_ms": float(np.percentile(lat_ms, 50)),
                         "p95_latency_ms": float(np.percentile(lat_ms, 95)),
                         "per_call_ms": [float(x) for x in lat_ms[::bs]]})
            print(json.dumps({k: v for k, v in rows[-1].items() if k != "per_call_ms"}), flush=True)
        result["table"] = rows

    else:
        max_len = cfg.max_position_embeddings
        llm = LLM(model=GEN_MODEL, dtype="half", seed=SEED, max_model_len=max_len, gpu_memory_utilization=args.gpu_util,
                  enable_prefix_caching=False)
        # a long, non-repeating token stream built from the test tweets; each request starts at a different offset
        stream = tok("\n".join(tweets * 20), add_special_tokens=False).input_ids
        gen_tokens, batch = 16, 8
        params = SamplingParams(temperature=0.0, max_tokens=gen_tokens, ignore_eos=True)
        rows = []
        for ctx in [1024, 2048, 4096, 8192, 16384, max_len]:
            prompt_len = ctx - gen_tokens
            reqs = [{"prompt_token_ids": stream[i * 7919: i * 7919 + prompt_len]} for i in range(batch)]
            assert all(len(r["prompt_token_ids"]) == prompt_len for r in reqs), "token stream too short"
            row = {"context_tokens": ctx, "batch": batch,
                   "kv_gib_per_request": ctx * kv_bytes_per_token / 1024**3,
                   "kv_gib_batch": batch * ctx * kv_bytes_per_token / 1024**3}
            try:
                t0 = time.perf_counter()
                outs = llm.generate(reqs, params, use_tqdm=False)
                row.update(status="ok", seconds=time.perf_counter() - t0,
                           generated=sum(len(o.outputs[0].token_ids) for o in outs))
            except Exception as e:
                row.update(status="error", error=f"{type(e).__name__}: {str(e)[:300]}")
            rows.append(row)
            print(json.dumps(row), flush=True)
        result["kv_sweep"] = rows

    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
