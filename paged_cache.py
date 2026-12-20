import torch


class PagedKVCache:
    def __init__(self, num_blocks=1024, block_size=16, config=None):
        self.block_size = block_size

        layers = config.num_hidden_layers if config else 24
        heads = config.num_key_value_heads if config else 2
        dim = (getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads) if config else 64
        shape = (layers, num_blocks, heads, block_size, dim)

        self.keys = torch.empty(shape, dtype=torch.float16, device="cuda")
        self.values = torch.empty_like(self.keys)

        self.free_blocks = list(reversed(range(num_blocks)))

        self.refcounts = [0] * num_blocks

    def new_sequence(self):
        return {"blocks": [], "length": 0}

    def append(self, seq, keys, values):
        count = keys.shape[2]

        required = (
            seq["length"] + count + self.block_size - 1
        ) // self.block_size - len(seq["blocks"])

        if required > len(self.free_blocks):
            raise RuntimeError("KV block pool full")

        pos = 0

        while pos < count:
            offset = seq["length"] % self.block_size

            if offset == 0:
                block = self.free_blocks.pop()
                self.refcounts[block] = 1
                seq["blocks"].append(block)

            block = seq["blocks"][-1]
            n = min(count - pos, self.block_size - offset)

            self.keys[:, block, :, offset : offset + n] = keys[:, :, pos : pos + n]
            self.values[:, block, :, offset : offset + n] = values[:, :, pos : pos + n]

            seq["length"] += n
            pos += n

    def read(self, seq):
        keys = torch.cat([self.keys[:, b] for b in seq["blocks"]], dim=2)

        values = torch.cat([self.values[:, b] for b in seq["blocks"]], dim=2)

        return (keys[:, :, : seq["length"]], values[:, :, : seq["length"]])

    def release(self, seq):
        for block in seq["blocks"]:
            self.refcounts[block] -= 1

            if self.refcounts[block] == 0:
                self.free_blocks.append(block)

        seq["blocks"].clear()
        seq["length"] = 0

    def share_prefix(self, seq, count):
        if not 0 < count <= seq["length"] // self.block_size:
            raise ValueError("Invalid prefix length")

        blocks = seq["blocks"][:count]

        for block in blocks:
            self.refcounts[block] += 1

        return {"blocks": blocks, "length": count * self.block_size}


if __name__ == "__main__":
    pool = PagedKVCache(num_blocks=4, block_size=4)

    a = pool.new_sequence()

    data = torch.ones((24, 2, 6, 64), dtype=torch.float16, device="cuda")

    pool.append(a, data, data)

    b = pool.share_prefix(a, 1)

    print("A:", a)
    print("B:", b)
    print("Refcounts:", pool.refcounts)

    pool.release(a)

    assert torch.equal(pool.read(b)[0], data[:, :, :4])

    print("After releasing A:", pool.refcounts)

    pool.release(b)

    print("After releasing B:", pool.refcounts)
    print("Free blocks:", len(pool.free_blocks))
