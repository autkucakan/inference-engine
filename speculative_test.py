import torch
from time import perf_counter
from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("./Qwen2-0.5B")

draft = AutoModelForCausalLM.from_pretrained(
    "./Qwen2-0.5B", torch_dtype=torch.float16
).cuda().eval()

target = AutoModelForCausalLM.from_pretrained(
    "./Qwen2-1.5B", torch_dtype=torch.float16
).cuda().eval()

prompt = tokenizer(
    "The future of artificial intelligence is",
    return_tensors="pt"
).input_ids.cuda()

proposal = prompt.clone()

@torch.inference_mode()
def step(model, tokens, cache=None):
    out = model(
        input_ids=tokens,
        past_key_values=cache,
        use_cache=True
    )
    return out.logits.argmax(dim=-1), out.past_key_values


def normal(n):
    tokens = prompt.clone()
    current = tokens
    cache = None

    for _ in range(n):
        predicted, cache = step(target, current, cache)
        current = predicted[:, -1:]
        tokens = torch.cat([tokens, current], dim=1)

    return tokens


def speculative(n, k=5):
    tokens = prompt.clone()
    limit = tokens.shape[1] + n

    _, dc = step(draft, tokens[:, :-1])
    _, tc = step(target, tokens[:, :-1])

    accepted = proposed = rounds = 0

    while tokens.shape[1] < limit:
        count = min(k, limit - tokens.shape[1] - 1)
        current = tokens[:, -1:]
        guesses = []

        # Draft tahminleri
        for _ in range(count):
            predicted, dc = step(draft, current, dc)
            current = predicted[:, -1:]
            guesses.append(current)

        candidates = (
            torch.cat(guesses, dim=1)
            if guesses else tokens[:, :0]
        )

        # Target bütün tahminleri tek forward'da doğrular
        predicted, tc = step(
            target,
            torch.cat([tokens[:, -1:], candidates], dim=1),
            tc
        )

        a = 0
        for match in (candidates == predicted[:, :count])[0].tolist():
            if not match:
                break
            a += 1

        tokens = torch.cat([
            tokens,
            candidates[:, :a],
            predicted[:, a:a+1]
        ], dim=1)

        accepted += a
        proposed += count
        rounds += 1

        if tokens.shape[1] >= limit:
            break

        # KV cache rollback
        length = tokens.shape[1] - 1
        tc.crop(length)

        if a == count:
            _, dc = step(draft, candidates[:, -1:], dc)
        else:
            dc.crop(length)

    print("Acceptance:", accepted / max(proposed, 1) * 100, "%")
    print("Target verification rounds:", rounds)

    return tokens


def benchmark(fn):
    torch.cuda.synchronize()
    start = perf_counter()
    result = fn(100)
    torch.cuda.synchronize()

    print("Tokens/s:", 100 / (perf_counter() - start))
    return result


normal(10)
speculative(10)

print("Normal:")
a = benchmark(normal)

print("Speculative:")
b = benchmark(speculative)

print("Identical:", torch.equal(a, b))