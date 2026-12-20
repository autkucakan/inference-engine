import inspect
from time import perf_counter
from types import MethodType
import torch
from transformers import AutoModelForCausalLM, StaticCache


def load_model(path, precision, attention="sdpa"):
    kwargs = dict(
        local_files_only=True,
        torch_dtype=torch.float16,
        attn_implementation=attention
    )

    if precision == "fp16":
        return AutoModelForCausalLM.from_pretrained(
            path, **kwargs
        ).cuda().eval()

    from transformers import BitsAndBytesConfig

    if precision == "int8":
        quant = BitsAndBytesConfig(load_in_8bit=True)
    elif precision == "int4":
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16
        )
    else:
        raise ValueError("Invalid precision")

    return AutoModelForCausalLM.from_pretrained(
        path, **kwargs,
        quantization_config=quant,
        device_map={"": 0}
    ).eval()


def enable_triton(model):
    from triton_rmsnorm import rmsnorm

    count = 0

    for module in model.modules():
        if type(module).__name__ != "Qwen2RMSNorm":
            continue

        if module.weight.dtype != torch.float16:
            raise ValueError("Expected FP16 weights")

        def fused(self, x):
            return rmsnorm(
                x, self.weight, self.variance_epsilon
            )

        if count == 0:
            with torch.inference_mode():
                x = torch.randn(
                    (2, module.weight.numel()),
                    device="cuda",
                    dtype=torch.float16
                )
                torch.testing.assert_close(
                    fused(module, x),
                    module(x),
                    rtol=0.002,
                    atol=0.002
                )

        module.forward = MethodType(fused, module)
        count += 1

    if count == 0:
        raise RuntimeError("No RMSNorm layers found")

    print("Fused RMSNorm layers:", count)


def commit(r, ids, now):
    if r["first_token"] is None:
        r["first_token"] = now

    r["last_token"] = now
    r["tokens"].extend(ids)
    r["generated"] += len(ids)
    r["remaining"] -= len(ids)


class Speculative:
    def __init__(self, draft, target, k=5):
        self.draft = draft
        self.target = target
        self.k = k

    def step(self, model, ids, cache=None):
        out = model(
            input_ids=ids,
            past_key_values=cache,
            use_cache=True
        )
        return out.logits.argmax(-1), out.past_key_values

    @torch.inference_mode()
    def advance(self, r):
        state = r.get("spec_state")

        if state is None:
            ids = torch.tensor([r["tokens"]], device="cuda")
            dc = tc = None

            if ids.shape[1] > 1:
                _, dc = self.step(self.draft, ids[:, :-1])
                _, tc = self.step(self.target, ids[:, :-1])
        else:
            ids, dc, tc = state

        count = min(self.k, r["remaining"] - 1)
        current = ids[:, -1:]
        guesses = []

        for _ in range(count):
            pred, dc = self.step(self.draft, current, dc)
            current = pred[:, -1:]
            guesses.append(current)

        cand = (
            torch.cat(guesses, 1)
            if guesses else ids[:, :0]
        )

        pred, tc = self.step(
            self.target,
            torch.cat([ids[:, -1:], cand], 1),
            tc
        )

        joined = torch.cat([cand, pred], 1)[0].tolist()
        draft_ids = joined[:count]
        target_ids = joined[count:]

        a = 0

        for x, y in zip(draft_ids, target_ids):
            if x != y:
                break
            a += 1

        commit(
            r,
            draft_ids[:a] + [target_ids[a]],
            perf_counter()
        )

        r["draft_proposed"] = r.get("draft_proposed", 0) + count
        r["draft_accepted"] = r.get("draft_accepted", 0) + a
        r["target_rounds"] = r.get("target_rounds", 0) + 1

        if r["remaining"] <= 0:
            r["spec_state"] = None
            return

        ids = torch.cat([
            ids,
            cand[:, :a],
            pred[:, a:a+1]
        ], 1)

        tc.crop(ids.shape[1] - 1)

        if a == count:
            _, dc = self.step(
                self.draft, cand[:, -1:], dc
            )
        else:
            dc.crop(ids.shape[1] - 1)

        r["spec_state"] = ids, dc, tc


class GraphDecoder:
    @torch.inference_mode()
    def __init__(self, model, capacity=1280, chunk=8):
        self.model = model
        self.capacity = capacity
        self.chunk = chunk

        parameter = (
            "batch_size"
            if "batch_size" in inspect.signature(StaticCache).parameters
            else "max_batch_size"
        )

        self.cache = StaticCache(
            config=model.config,
            max_cache_len=capacity,
            device="cuda",
            dtype=torch.float16,
            **{parameter: 1}
        )

        self.ids = torch.zeros(
            (1, 1), device="cuda", dtype=torch.long
        )

        self.pos = torch.zeros(
            1, device="cuda", dtype=torch.long
        )

        self.mask = torch.full(
            (1, 1, 1, capacity),
            torch.finfo(torch.float16).min,
            device="cuda",
            dtype=torch.float16
        )

        self.mask[..., 0] = 0

        self.result = torch.empty(
            chunk, device="cuda", dtype=torch.long
        )

        self.indices = torch.arange(capacity, device="cuda")

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())

        with torch.cuda.stream(stream):
            for _ in range(3):
                self.forward()

        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        self.graph = torch.cuda.CUDAGraph()

        with torch.cuda.graph(self.graph, stream=stream):
            self.pred = self.forward()

        self.cache.reset()

    def forward(self):
        return self.model(
            input_ids=self.ids,
            attention_mask=self.mask,
            position_ids=self.pos.unsqueeze(0),
            cache_position=self.pos,
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=1
        ).logits[:, -1:].argmax(-1)

    @torch.inference_mode()
    def advance(self, r):
        if not r.get("graph_started"):
            self.cache.reset()

            x = torch.tensor([r["tokens"]], device="cuda")
            n = x.shape[1]

            positions = torch.arange(n, device="cuda")
            minval = torch.finfo(torch.float16).min

            mask = torch.zeros(
                (n, self.capacity),
                device="cuda", dtype=torch.float16
            )

            mask.masked_fill_(
                self.indices[None, :] > positions[:, None],
                minval
            )

            out = self.model(
                input_ids=x,
                attention_mask=mask[None, None],
                position_ids=positions[None, :],
                cache_position=positions,
                past_key_values=self.cache,
                use_cache=True,
                logits_to_keep=1
            )

            self.ids.copy_(out.logits[:, -1:].argmax(-1))
            self.pos.fill_(n)
            self.mask.fill_(minval)
            self.mask[..., :n] = 0

            r["graph_started"] = True

            commit(r, [self.ids.item()], perf_counter())
            return

        count = min(self.chunk, r["remaining"])

        for i in range(count):
            self.mask.view(-1).index_fill_(0, self.pos, 0)

            self.graph.replay()

            self.result[i:i+1].copy_(self.pred.view(-1))
            self.ids.copy_(self.pred)
            self.pos.add_(1)

        commit(
            r,
            self.result[:count].tolist(),
            perf_counter()
        )

        r["graph_replays"] = r.get("graph_replays", 0) + count
