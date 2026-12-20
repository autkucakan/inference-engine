import torch
import triton
import triton.language as tl
from time import perf_counter


@triton.jit
def fused(X, Y, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)

    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n

    x = tl.load(X + offsets, mask=mask, other=0.0)

    y = tl.maximum(x * 0.99 + 0.01, 0.0)

    tl.store(Y + offsets, y, mask=mask)

x = torch.randn(1_000_003, device="cuda")
a = torch.empty_like(x)
b = torch.empty_like(x)
normal_out = torch.empty_like(x)
fused_out = torch.empty_like(x)


def normal():
    torch.mul(x, 0.99, out=a)
    torch.add(a, 0.01, out=b)
    torch.clamp_min(b, 0, out=normal_out)


def triton_fused():
    grid = (triton.cdiv(x.numel(), 1024),)

    fused[grid](x, fused_out, x.numel(), BLOCK=1024)


def benchmark(fn):
    torch.cuda.synchronize()
    start = perf_counter()

    for _ in range(500):
        fn()

    torch.cuda.synchronize()
    return (perf_counter() - start) * 1000


normal()
triton_fused()

print("PyTorch:", benchmark(normal), "ms")
print("Triton:", benchmark(triton_fused), "ms")
print("Equal:", torch.allclose(normal_out, fused_out, atol=1e-6))