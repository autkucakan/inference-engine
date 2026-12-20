from time import perf_counter
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from time import perf_counter

model_path = "./Qwen2-0.5B"

tokenizer = AutoTokenizer.from_pretrained(model_path)

model = (
    AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16, local_files_only=True
    )
    .cuda()
    .eval()
)


@torch.inference_mode()
def generate(use_cache, max_new_tokens=100, sync_each_step=True):
    tokens = tokenizer("Hello world", return_tensors="pt").input_ids.cuda()

    cache = None
    input_ids = tokens

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()

    for i in range(max_new_tokens):
        output = model(input_ids=input_ids, past_key_values=cache, use_cache=use_cache)

        next_token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)

        tokens = torch.cat([tokens, next_token], dim=1)

        if use_cache:
            cache = output.past_key_values
            input_ids = next_token
        else:
            input_ids = tokens

        if sync_each_step or i == 0:
            torch.cuda.synchronize()
        
        if i == 0:
            first_token = perf_counter()
        
        if i == 0:
            first_token = perf_counter()

    torch.cuda.synchronize()
    end = perf_counter()

    print(
        {
            "cache": use_cache,
            "ttft_ms": (first_token - start) * 1000,
            "tpot_ms": (end - first_token) / (max_new_tokens - 1) * 1000,
            "tokens_per_sec": max_new_tokens / (end - start),
            "peak_vram_mb": torch.cuda.max_memory_allocated() / 1024**2,
        }
    )

    return tokens.tolist()


generate(True, 10, True)
generate(True, 10, False)

print("With synchronization:")
a = generate(True, 300, True)

print("Without per-token synchronization:")
b = generate(True, 300, False)

print("Identical tokens:", a == b)
