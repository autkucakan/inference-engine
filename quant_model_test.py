import sys
import torch
from time import perf_counter
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

mode = sys.argv[1]
path = "./Qwen2-0.5B"

kwargs = {}

if mode == "int8":
    kwargs["quantization_config"] = BitsAndBytesConfig(
        load_in_8bit=True
    )

elif mode == "int4":
    kwargs["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )

tokenizer = AutoTokenizer.from_pretrained(
    path, local_files_only=True
)

model = AutoModelForCausalLM.from_pretrained(
    path,
    torch_dtype=torch.float16,
    device_map={"": 0},
    local_files_only=True,
    **kwargs
).eval()

print("Mode:", mode)
print("Model VRAM MiB:", torch.cuda.memory_allocated() / 1024**2)


@torch.no_grad()
def generate(n):
    ids = tokenizer(
        "The future of artificial intelligence is",
        return_tensors="pt"
    ).input_ids.cuda()

    cache = None
    generated = []

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()

    for i in range(n):
        output = model(
            input_ids=ids,
            past_key_values=cache,
            use_cache=True
        )

        ids = output.logits[:, -1, :].argmax(
            dim=-1, keepdim=True
        )

        cache = output.past_key_values
        generated.append(ids)

        if i == 0:
            torch.cuda.synchronize()
            first = perf_counter()

    torch.cuda.synchronize()
    end = perf_counter()

    return {
        "ttft_ms": (first - start) * 1000,
        "tpot_ms": (end - first) / (n - 1) * 1000,
        "tokens_per_sec": n / (end - start),
        "peak_vram_mib": torch.cuda.max_memory_allocated() / 1024**2,
        "text": tokenizer.decode(torch.cat(generated, dim=1)[0])
    }


generate(20)  # Warm-up
print(generate(100))