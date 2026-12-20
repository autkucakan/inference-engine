import torch
import torch.nn.functional as F
import asyncio
import traceback

from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache
from contextlib import asynccontextmanager, suppress
from fastapi import FastAPI, Query, HTTPException, Request
from time import perf_counter

from paged_cache import PagedKVCache
from prefix_cache import PrefixCache

from collections import deque
from math import ceil

completed_metrics = deque(maxlen=1000)
token_events = deque()

def percentile(values, p):
    if not values:
        return None

    values = sorted(values)
    return values[ceil(len(values) * p / 100) - 1]

import os
from engine_optim import load_model, enable_triton, Speculative, GraphDecoder

MODE = os.getenv("MODE", "batch")
PRECISION = os.getenv("PRECISION", "fp16")
TRITON = os.getenv("TRITON", "0") == "1"

if MODE not in ("batch", "speculative", "graph"):
    raise ValueError("Invalid MODE")

if MODE == "graph" and PRECISION != "fp16":
    raise ValueError("Graph mode supports FP16 only")

model_path = os.getenv(
    "MODEL_PATH",
    "./Qwen2-1.5B" if MODE == "speculative" else "./Qwen2-0.5B"
)

attention = os.getenv(
    "ATTENTION",
    "eager" if MODE == "graph" else "sdpa"
)

tokenizer = AutoTokenizer.from_pretrained(
    model_path, local_files_only=True
)

model = load_model(model_path, PRECISION, attention)

if TRITON:
    enable_triton(model)

backend = pool = prefix_cache = None

if MODE == "speculative":
    draft_path = "./Qwen2-0.5B"
    draft_tokenizer = AutoTokenizer.from_pretrained(
        draft_path, local_files_only=True
    )

    if draft_tokenizer.get_vocab() != tokenizer.get_vocab():
        raise ValueError("Draft/target vocab mismatch")

    draft = load_model(draft_path, "fp16", attention)

    if TRITON:
        enable_triton(draft)

    backend = Speculative(draft, model)

elif MODE == "graph":
    backend = GraphDecoder(model)

else:
    pool = PagedKVCache(config=model.config)
    prefix_cache = PrefixCache(pool)

MAX_ACTIVE = 10 if MODE == "batch" else 1
MAX_WAITING = 32
MAX_PROMPT_TOKENS = 256
REQUEST_TIMEOUT = 30

waiting_queue = asyncio.Queue(maxsize=MAX_WAITING)


def release_request(request):
    request["spec_state"] = None
    if request["cache"] is not None:
        pool.release(request["cache"])
        request["cache"] = None


def run_decode_step(active):
    if backend is not None:
        for r in active:
            backend.advance(r)
        return
    prefill = [r for r in active if r["cache"] is None]
    decode = [r for r in active if r["cache"] is not None]

    misses = []

    for r in prefill:
        shared = prefix_cache.lookup(r["tokens"])
        if shared is not None and shared["length"] >= len(r["tokens"]):
            pool.release(shared)
            shared = None

        if shared is None:
            misses.append(r)
        else:
            r["cache"] = shared
            r["prefix_hit_tokens"] = shared["length"]
            run_cached_batch([r], prefill=True)

    if misses:
        run_cached_batch(misses, prefill=True)

    if decode:
        run_cached_batch(decode, prefill=False)


@torch.inference_mode()
def run_cached_batch(requests, prefill):
    lengths = [len(r["tokens"]) for r in requests]
    max_len = max(lengths)

    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id

    attention_mask = torch.tensor([
        [0] * (max_len - n) + [1] * n
        for n in lengths
    ], device="cuda")

    position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)

    if prefill:
        if requests[0]["cache"] is None:
            input_ids = torch.tensor([
                [pad] * (max_len - n) + r["tokens"]
                for r, n in zip(requests, lengths)
            ], device="cuda")
    
            cache = None
    
        else:
            r = requests[0]
            start = r["cache"]["length"]
    
            input_ids = torch.tensor([
                r["tokens"][start:]
            ], device="cuda")
    
            position_ids = position_ids[:, start:]
    
            k, v = pool.read(r["cache"])
    
            cache = DynamicCache.from_legacy_cache(tuple(
                (k[i:i+1], v[i:i+1])
                for i in range(model.config.num_hidden_layers)
            ))

    else:
        input_ids = torch.tensor([
            [r["tokens"][-1]] for r in requests
        ], device="cuda")

        position_ids = position_ids[:, -1:]

        for r, n in zip(requests, lengths):
            if r["cache"]["length"] != n - 1:
                raise RuntimeError("KV cache length mismatch")

        keys, values = [], []

        for r, n in zip(requests, lengths):
            k, v = pool.read(r["cache"])
            keys.append(F.pad(k, (0, 0, max_len - n, 0)))
            values.append(F.pad(v, (0, 0, max_len - n, 0)))

        keys = torch.stack(keys, dim=1)
        values = torch.stack(values, dim=1)

        cache = DynamicCache.from_legacy_cache(tuple(
            (keys[i].contiguous(), values[i].contiguous())
            for i in range(model.config.num_hidden_layers)
        ))

    output = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1
    )

    next_tokens = output.logits[:, -1, :].argmax(dim=-1)

    batch_cache = output.past_key_values.to_legacy_cache()

    for i, (r, n) in enumerate(zip(requests, lengths)):
        if r["cache"] is None:
            r["cache"] = pool.new_sequence()

        count = n - r["cache"]["length"]

        keys = torch.stack([
            k[i, :, -count:, :] for k, v in batch_cache
        ])

        values = torch.stack([
            v[i, :, -count:, :] for k, v in batch_cache
        ])

        pool.append(r["cache"], keys, values)
        
        if prefill:
          prefix_cache.remember(r["tokens"], r["cache"])

    next_tokens = next_tokens.tolist()
    now = perf_counter()

    for r, token in zip(requests, next_tokens):
        if r["first_token"] is None:
            r["first_token"] = now

        r["last_token"] = now
        r["generated"] += 1
        r["tokens"].append(token)
        r["remaining"] -= 1


async def scheduler():
    active = []

    while True:
        for r in active[:]:
            if r["future"].done():
                if r["future"].cancelled():
                    print("Request cancelled after", r["generated"], "tokens")

                release_request(r)
                active.remove(r)

        if not active:
            active.append(await waiting_queue.get())

        while not waiting_queue.empty() and len(active) < MAX_ACTIVE:
            active.append(waiting_queue.get_nowait())

        active = [r for r in active if not r["future"].done()]

        if not active:
            continue

        try:
            before = sum(r["generated"] for r in active)
            run_decode_step(active)
            now = perf_counter()
            token_events.append((now, sum(r["generated"] for r in active) - before))
            
            while token_events and now - token_events[0][0] > 10:
                token_events.popleft()

        except Exception:
            traceback.print_exc()

            for r in active:
                release_request(r)

                if not r["future"].done():
                    r["future"].set_exception(
                        HTTPException(500, "Inference failed")
                    )

            active.clear()
            await asyncio.sleep(0)
            continue

        for r in active[:]:
            if r["remaining"] <= 0:
                text = tokenizer.decode(
                    r["tokens"], skip_special_tokens=True
                )

                n = r["generated"]
                ttft = r["first_token"] - r["start"]
                decode_time = r["last_token"] - r["first_token"]
                total_time = perf_counter() - r["start"]

                if not r["future"].done():
                    r["future"].set_result({
                        "response": text,
                        "generated_token_ids": r["tokens"][-n:],
                        "metrics": {
                            "generated_tokens": n,
                            "ttft_ms": ttft * 1000,
                            "tpot_ms": decode_time / (n - 1) * 1000
                            if n > 1 else None,
                            "latency_ms": total_time * 1000,
                            "tokens_per_sec": n / total_time,
                            "prefix_hit_tokens": r.get("prefix_hit_tokens", 0),
                            "draft_proposed": r.get("draft_proposed", 0),
                            "draft_accepted": r.get("draft_accepted", 0),
                            "target_rounds": r.get("target_rounds", 0),
                            "graph_replays": r.get("graph_replays", 0),
                        }
                    })

                release_request(r)
                active.remove(r)

        await asyncio.sleep(0)


@asynccontextmanager
async def lifespan(app):
    task = asyncio.create_task(scheduler())

    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


app = FastAPI(lifespan=lifespan)


@app.get("/")
async def root():
    return {"mode": MODE, "precision": PRECISION, "model": model_path, "triton": TRITON}


@app.get("/cache")
async def cache_status():
    if pool is None:
        return {"mode": MODE, "paged_cache": False}
    total = pool.keys.shape[1]
    free = len(pool.free_blocks)

    return {
        "total_blocks": total,
        "free_blocks": free,
        "used_blocks": total - free,
        "block_size": pool.block_size
    }


@app.post("/generate")
async def generate(
    request: Request,
    prompt: str,
    max_new_tokens: int = Query(50, ge=1, le=1024)
):
    start = perf_counter()
    tokens = tokenizer.encode(prompt)

    if not 0 < len(tokens) <= MAX_PROMPT_TOKENS:
        raise HTTPException(400, "Invalid prompt length")

    future = asyncio.get_running_loop().create_future()

    try:
        waiting_queue.put_nowait({
            "tokens": tokens,
            "remaining": max_new_tokens,
            "future": future,
            "start": start,
            "first_token": None,
            "last_token": None,
            "generated": 0,
            "cache": None
        })

    except asyncio.QueueFull:
        raise HTTPException(429, "Queue full")

    try:
        while not future.done():
            if await request.is_disconnected():
                raise HTTPException(499, "Client disconnected")

            if perf_counter() - start >= REQUEST_TIMEOUT:
                raise HTTPException(504, "Request timeout")

            await asyncio.wait([future], timeout=0.05)

        result = future.result()
        completed_metrics.append(result["metrics"])
        return result

    finally:
        if not future.done():
            future.cancel()

@app.get("/metrics")
async def metrics():
    now = perf_counter()

    return {
        "mode": MODE,
        "precision": PRECISION,
        "triton": TRITON,
        "waiting_requests": waiting_queue.qsize(),
        "throughput_10s": sum(
            n for t, n in token_events if now - t <= 10
        ) / 10,
        "vram_allocated_mib": torch.cuda.memory_allocated() / 1024**2,
        "latency": {
            metric: {
                f"p{p}": percentile([
                    r[metric] for r in completed_metrics
                    if r[metric] is not None
                ], p)
                for p in [50, 95, 99]
            }
            for metric in ["ttft_ms", "tpot_ms", "latency_ms"]
        }
    }