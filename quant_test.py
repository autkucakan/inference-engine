import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from time import perf_counter
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "./Qwen2-0.5B",
    torch_dtype=torch.float16,
    local_files_only=True
).cuda().eval()

w = model.model.layers[0].mlp.up_proj.weight.detach()

# Quantization
scale = w.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127

q = (w.float() / scale).round().clamp(-127, 127).to(torch.int8)

# Dequantization
restored = (q.float() * scale).to(torch.float16)

print("Original bytes:", w.numel() * w.element_size())
print("Quantized bytes:", q.numel() + scale.numel() * scale.element_size())

# Hesaplama doğruluğunu karşılaştır
x = torch.randn(1, 896, device="cuda", dtype=torch.float16)

y1 = F.linear(x, w)
y2 = F.linear(x, restored)

error = (y1.float() - y2.float()).norm() / y1.float().norm()

print("Relative error:", error.item() * 100, "%")

@triton.jit
def int8_gemv(Q, SCALE, X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)

    cols = tl.arange(0, BLOCK)
    mask = cols < N

    weights = tl.load(
        Q + row * N + cols,
        mask=mask,
        other=0
    ).to(tl.float32)

    x = tl.load(X + cols, mask=mask, other=0).to(tl.float32)

    scale = tl.load(SCALE + row)

    result = tl.sum(weights * x, axis=0) * scale

    tl.store(Y + row, result)


fp16_out = torch.empty_like(y1)
int8_out = torch.empty_like(y1)
wt = w.t()


def normal():
    torch.mm(x, wt, out=fp16_out)


def quantized():
    int8_gemv[(w.shape[0],)](
        q, scale, x, int8_out,
        N=w.shape[1],
        BLOCK=1024
    )


def benchmark(fn):
    for _ in range(10):
        fn()

    torch.cuda.synchronize()
    start = perf_counter()

    for _ in range(500):
        fn()

    torch.cuda.synchronize()
    return (perf_counter() - start) * 1000


print("FP16:", benchmark(normal), "ms")
print("INT8:", benchmark(quantized), "ms")

error = (fp16_out.float() - int8_out.float()).norm() / fp16_out.float().norm()
print("Relative error:", error.item() * 100, "%")