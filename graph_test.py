import torch
from time import perf_counter

x = torch.randn(896, device="cuda", dtype=torch.float16)


def step(x):
    for _ in range(24):
        x = torch.relu(x * 0.99 + 0.01)
    return x


# Warm-up
stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())

with torch.cuda.stream(stream):
    for _ in range(10):
        step(x)

torch.cuda.current_stream().wait_stream(stream)

# Capture
graph = torch.cuda.CUDAGraph()

with torch.cuda.graph(graph):
    graph_output = step(x)

graph.replay()


def benchmark(fn):
    torch.cuda.synchronize()
    start = perf_counter()

    for _ in range(500):
        fn()

    torch.cuda.synchronize()
    return (perf_counter() - start) * 1000


print("Normal:", benchmark(lambda: step(x)), "ms")
print("CUDA Graph:", benchmark(graph.replay), "ms")
print("Identical:", torch.equal(step(x), graph_output))