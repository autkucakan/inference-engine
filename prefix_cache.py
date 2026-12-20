from collections import OrderedDict


class PrefixCache:
    def __init__(self, pool, max_block_refs=128):
        self.pool = pool
        self.entries = OrderedDict()
        self.max_block_refs = max_block_refs
        self.retained = 0
        self.hits = 0
        self.misses = 0

    def lookup(self, tokens):
        size = self.pool.block_size

        # İlk yeni tokenın hesaplanabilmesi için en az
        # bir prompt tokenını işlenmemiş bırak.
        for count in range((len(tokens) - 1) // size, 0, -1):
            key = tuple(tokens[:count * size])

            if key in self.entries:
                self.hits += 1
                self.entries.move_to_end(key)

                return self.pool.share_prefix(
                    self.entries[key], count
                )

        self.misses += 1
        return None

    def remember(self, tokens, seq):
        size = self.pool.block_size

        for count in range(1, len(tokens) // size + 1):
            key = tuple(tokens[:count * size])

            if key in self.entries:
                self.entries.move_to_end(key)
                continue

            if count > self.max_block_refs:
                continue

            while self.retained + count > self.max_block_refs:
                _, old = self.entries.popitem(last=False)
                self.retained -= len(old["blocks"])
                self.pool.release(old)

            self.entries[key] = self.pool.share_prefix(seq, count)
            self.retained += count