import torch
import triton
import triton.language as tl


@triton.jit
def kernel(
    X, W, Y,
    N: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)

    x = tl.load(
        X + row * N + i,
        i < N,
        other=0
    ).to(tl.float32)

    w = tl.load(W + i, i < N, other=0)

    inv = tl.rsqrt(tl.sum(x * x, axis=0) / N + EPS)

    norm = (x * inv).to(tl.float16)
    y = norm.to(tl.float32) * w.to(tl.float32)

    tl.store(Y + row * N + i, y, i < N)


def rmsnorm(x, weight, eps):
    if x.dtype != torch.float16:
        raise TypeError("Expected FP16 activations")

    x = x.contiguous()
    y = torch.empty_like(x)

    n = x.shape[-1]

    kernel[(x.numel() // n,)](
        x, weight, y, n, eps,
        triton.next_power_of_2(n)
    )

    return y
