# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""CUDA graph PLE lookup. Graphs retain fixed metadata addresses, never a bank."""

import contextlib
import inspect
import weakref

import torch
import triton
import triton.language as tl

from dpa_hf_serve import check


@triton.jit
def _lookup(X, Y, Table, Status, row, lane, current, previous, older, EOS: tl.constexpr):
    # Only process-owned allocations appear in Table. Each immutable record
    # has three sorted context IDs followed by 16 native row indices.
    start = (row + 1) * 4
    count = tl.load(Table + start + 2).to(tl.int32)
    if count > 0:
        keys = tl.load(Table + start).to(tl.pointer_type(tl.int32))
        values = tl.load(Table + start + 1).to(tl.pointer_type(tl.float32))
        older = tl.where(previous == EOS, EOS, older)
        lo = 0
        hi = count
        while lo < hi:
            mid = (hi + lo) // 2
            a = tl.load(keys + 19 * mid)
            b = tl.load(keys + 19 * mid + 1)
            c = tl.load(keys + 19 * mid + 2)
            smaller = (a < current) | (
                (a == current) & ((b < previous) | ((b == previous) & (c < older)))
            )
            lo = tl.where(smaller, mid + 1, lo)
            hi = tl.where(smaller, hi, mid)
        if lo < count:
            p = keys + 19 * lo
            if (tl.load(p) == current) & (tl.load(p + 1) == previous) & (tl.load(p + 2) == older):
                cols = tl.arange(0, 2048)
                ids = tl.load(p + 3 + cols // 128)
                delta = tl.load(values + ids * 128 + cols % 128)
                base = lane.to(tl.int64) * 2048
                x = tl.load(X + base + cols)
                added = (x.to(tl.float32) + delta).to(x.dtype)
                out = tl.where(delta != 0.0, added, x)
                tl.store(Y + base + cols, out)
                # One count per head even for partly sparse vectors.
                hits = tl.sum(((ids != 0) & (cols % 128 == 0)).to(tl.int32), 0)
                tl.atomic_add(Status + 1, hits)
                invalid = tl.sum((~(tl.abs(out.to(tl.float32)) < float("inf"))).to(tl.int32), 0)
                tl.atomic_add(Status + 2, invalid)


@triton.jit
def _vllm(X, Y, Table, Status, Tokens, Offsets, History, EOS: tl.constexpr):
    lane = tl.program_id(0)
    size = tl.load(Table).to(tl.int32)
    real = tl.load(Table + 1).to(tl.int32)
    if lane == 0:
        tl.atomic_add(Status, 1)
        if (tl.load(Offsets) != 0) | (tl.load(Offsets + size) != real) | (real > tl.num_programs(0)):
            tl.atomic_add(Status + 2, 1)
    if lane < real:
        # Find the request using the runner's live (possibly padded) offsets.
        left = 0
        right = size
        while left + 1 < right:
            middle = (left + right) // 2
            later = tl.load(Offsets + middle) <= lane
            left = tl.where(later, middle, left)
            right = tl.where(later, right, middle)
        begin = tl.load(Offsets + left)
        end = tl.load(Offsets + left + 1)
        expected = tl.load(Table + 4 * (left + 1) + 3).to(tl.int32)
        first = tl.load(Table + 4 * left + 3).to(tl.int32)
        if (lane < begin) | (lane >= end) | (begin != first) | (end != expected):
            tl.atomic_add(Status + 2, 1)
        else:
            token = tl.load(Tokens + lane)
            prev = tl.load(Tokens + lane - 1, mask=lane > begin, other=0)
            older = tl.load(Tokens + lane - 2, mask=lane > begin + 1, other=0)
            prev = tl.where(lane > begin, prev, tl.load(History + 2 * left + 1))
            older = tl.where(
                lane > begin + 1, older, tl.load(History + 2 * left + (lane > begin).to(tl.int32))
            )
            _lookup(X, Y, Table, Status, left, lane, token, prev, older, EOS)


@triton.jit
def _sglang(
    X,
    Y,
    Table,
    Status,
    Context,
    Rows,
    Offsets,
    Pool,
    Valid,
    Width: tl.constexpr,
    Nseq: tl.constexpr,
    EOS: tl.constexpr,
):
    lane = tl.program_id(0)
    size = tl.load(Table).to(tl.int32)
    real = tl.load(Table + 1).to(tl.int32)
    if lane == 0:
        tl.atomic_add(Status, 1)
        if (size > Nseq) | (real > tl.num_programs(0)):
            tl.atomic_add(Status + 2, 1)
    if lane < real:
        row = tl.load(Rows + lane).to(tl.int32)
        pos = tl.load(Offsets + lane).to(tl.int32)
        if (
            (row < 0)
            | (row >= size)
            | (row >= Nseq)
            | (pos < 0)
            | (pos >= Width - 2)
            | (tl.load(Valid + lane) == 0)
        ):
            tl.atomic_add(Status + 2, 1)
        else:
            expected = tl.load(Table + 4 * (row + 1) + 3)
            if tl.load(Pool + row) != expected:
                tl.atomic_add(Status + 2, 1)
            else:
                loc = Context + row.to(tl.int64) * Width + pos
                _lookup(
                    X, Y, Table, Status, row, lane, tl.load(loc + 2), tl.load(loc + 1), tl.load(loc), EOS
                )


class DeviceIndex:
    def __init__(self, source, device):
        packed = source._snapshot.index()
        self.count = len(packed) // 19
        check(self.count < (1 << 26) and len(packed) == self.count * 19)
        self.keys = None
        if not self.count:
            return
        # The native projection owns summation, canonical order and row 0.
        raw = torch.frombuffer(packed, dtype=torch.int32).reshape(-1, 19)
        rows = source._rows
        check(rows.ndim == 2 and rows.shape[1] == 128 and rows.dtype == torch.float32)
        check(int(raw[:, 3:].min()) >= 0 and int(raw[:, 3:].max()) < len(rows) < (1 << 24))
        self.keys = raw.to(device)
        self.values = rows.contiguous().to(device)
        self.ready = torch.cuda.Event()
        self.ready.record(torch.cuda.current_stream(device))

    def describe(self, stream):
        if not self.count:
            return (0, 0, 0)
        stream.wait_event(self.ready)
        for tensor in (self.keys, self.values):
            tensor.record_stream(stream)
        return (self.keys.data_ptr(), self.values.data_ptr(), self.count)


def validate_status(counts, tokens):
    calls, hits, errors = counts.tolist()
    check(
        calls == 1 and not errors and 0 <= hits <= 16 * tokens,
        f"PLE graph check failed ({calls} executions, {errors} invalid rows)",
    )
    return hits


class Receipt:
    """One D2H result per outstanding SGLang step, consumed before publication."""

    def __init__(self, sources, tokens):
        self.sources = sources
        self.tokens = tokens
        self.counts = torch.empty(3, dtype=torch.int32, device="cpu", pin_memory=True)
        self.done = None

    def submit(self, device_counts, stream, replay):
        self.replay = replay
        self.counts.copy_(device_counts, non_blocking=True)
        self.done = stream.record_event()

    def read(self):
        check(self.done is not None, "missing or reused PLE receipt")
        self.done.synchronize()
        self.done = None
        self.sources = None
        return validate_status(self.counts, self.tokens), self.replay


class GraphRows:
    """One fixed dispatch table per runner. Never expose device addresses to clients."""

    def __init__(self, layer, device, capacity, eos, *, sglang=False):
        self.device = torch.device(device)
        self.eos = int(eos)
        self.capacity = int(capacity)
        check(
            self.device.type == "cuda" and 0 < self.capacity < (1 << 28) and 0 <= self.eos < (1 << 31),
            f"invalid CUDA graph binding on {self.device}, capacity={self.capacity}, EOS={self.eos}",
        )
        self.sglang = sglang
        self.pair = None
        self.cache = weakref.WeakValueDictionary()
        self.busy = False
        self.pending = None
        self.launches = 0
        self.queue = None
        self.table = torch.zeros((self.capacity + 1, 4), dtype=torch.int64, device=device)
        self.status = torch.zeros(3, dtype=torch.int32, device=device)
        self.signature = inspect.signature(layer.forward)
        self.handles = contextlib.ExitStack()
        self.handles.callback(layer.register_forward_pre_hook(self.remember, with_kwargs=True).remove)
        if self.sglang:
            self.handles.callback(layer.key_proj.register_forward_pre_hook(self.project).remove)
            self.handles.callback(layer.value_proj.register_forward_pre_hook(self.value).remove)
        else:
            self.handles.callback(layer.kv_proj.register_forward_pre_hook(self.project).remove)

    def value(self, module, args):
        pair, self.pair = self.pair, None
        check(pair is not None and len(args) == 1 and args[0] is pair[0], "unpaired SGLang projection")
        return (pair[1],)

    def bind(self, source):
        index = self.cache.get(source.cache_key)
        if index is None:
            index = DeviceIndex(source, self.device)
            self.cache[source.cache_key] = index
        source._graph_index = index

    def remember(self, layer, args, kwargs):
        check(
            self.pending is None and self.pair is None and not torch.compiler.is_compiling(),
            "unexpected PLE execution mode",
        )
        self.pending = self.signature.bind(*args, **kwargs).args if kwargs else args

    def project(self, module, args):
        pending, self.pending = self.pending, None
        check(pending is not None and len(args) == 1, "missing PLE graph inputs")
        self.launches += 1
        x = args[0]
        check(
            x.ndim == 2
            and x.shape[1] == 2048
            and x.is_cuda
            and x.is_contiguous()
            and x.dtype in (torch.float32, torch.float16, torch.bfloat16),
            "unsupported PLE graph rows",
        )
        n = x.shape[0]
        check(n > 0 and x.device == self.table.device)
        if self.sglang:
            _, forward, batch = pending
            context, pool = batch.ngram_context, forward.req_pool_indices
            rows, offsets, valid = batch.req_indices, batch.token_offsets, batch.valid_tokens
            check(
                context.ndim == 2
                and context.shape[1] >= 3
                and pool.ndim == 1
                and pool.numel() >= context.shape[0]
                and rows.shape == offsets.shape == valid.shape == (n,)
                and valid.dtype == torch.bool
                and valid.device == x.device
                and valid.is_contiguous()
                and all(
                    t.dtype in (torch.int32, torch.int64) and t.device == x.device and t.is_contiguous()
                    for t in (context, pool, rows, offsets)
                ),
                "unrecognized SGLang PLE graph layout",
            )
            y = x.clone()
            _sglang[(n,)](
                x,
                y,
                self.table,
                self.status,
                context,
                rows,
                offsets,
                pool,
                valid,
                context.shape[1],
                context.shape[0],
                self.eos,
            )
            self.pair = (x, y)
            return (y,)
        _, tokens, offsets, history = pending
        check(
            tokens.numel() == n
            and tokens.is_contiguous()
            and history.is_contiguous()
            and offsets.is_contiguous()
            and history.shape == (self.capacity, 2)
            and offsets.shape == (self.capacity + 1,)
            and all(
                t.dtype in (torch.int32, torch.int64) and t.device == x.device
                for t in (tokens, offsets, history)
            ),
            "unrecognized vLLM PLE graph layout",
        )
        # Clone once to preserve miss bits, including any signed zero.
        y = x.clone()
        _vllm[(n,)](x, y, self.table, self.status, tokens, offsets, history, self.eos)
        return (y,)

    @contextlib.contextmanager
    def schedule(self, sources, slots, tokens, *, forward_stream=None):
        check(
            not self.busy
            and self.pending is None
            and 0 < len(sources) == len(slots) <= self.capacity
            and self.pair is None
            and 0 < tokens < (1 << 27),
            "invalid PLE graph schedule",
        )
        check(
            (len(set(slots)) == len(slots) and min(slots) > 0)
            if self.sglang
            else (all(a < b for a, b in zip([0] + slots, slots)) and slots[-1] == tokens),
            "inconsistent PLE row boundaries",
        )
        stream = torch.cuda.current_stream(self.device)
        if forward_stream is not None:
            check(
                self.sglang and forward_stream.device == self.table.device,
                "unexpected PLE execution stream",
            )
            if self.queue is None:
                # Initial allocation and graph warm-ups precede the first packet.
                forward_stream.wait_stream(stream)
                self.queue = forward_stream
            check(self.queue == forward_stream, "changed SGLang execution stream")
            stream = forward_stream
        else:
            check(self.queue is None, "missing SGLang execution stream")
        self.busy = True
        try:
            with torch.cuda.stream(forward_stream):
                rows = [(len(sources), tokens, 0, 0)]
                for s, slot in zip(sources, slots):
                    desc = (0, 0, 0) if s is None else s._graph_index.describe(stream)
                    rows.append((*desc, slot))
                packet = torch.tensor(rows, dtype=torch.int64, device="cpu", pin_memory=True)
                self.table[: len(rows)].copy_(packet, non_blocking=True)
                self.status.zero_()
            start = self.launches
            receipt = Receipt(sources, tokens) if forward_stream is not None else [0, 0]
            # Preserve the scheduler's own stream context around the model call.
            yield receipt
            check(self.pending is None and self.pair is None, "incomplete PLE graph call")
            replay = int(self.launches == start)
            if forward_stream is None:
                receipt[:] = [validate_status(self.status, tokens), replay]
            else:
                with torch.cuda.stream(stream):
                    receipt.submit(self.status, stream, replay)
        finally:
            # The next launch uses the same stream. Its table upload is
            # ordered after the previous replay and its private status copy.
            with torch.cuda.stream(forward_stream):
                self.table.zero_()
            self.busy = False
