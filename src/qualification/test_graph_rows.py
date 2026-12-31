# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Compare captured Qwen4 PLE rows against the native reference on a single CUDA device."""

import contextlib
import hashlib
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch


class Layer(torch.nn.Module):
    def __init__(self, sg):
        super().__init__()
        self.sg = sg
        self.kv_proj = torch.nn.Identity()
        self.key_proj = torch.nn.Identity()
        self.value_proj = torch.nn.Identity()

    def forward(self, x, *inputs):
        if self.sg:
            return self.key_proj(x), self.value_proj(x)
        return (self.kv_proj(x),)


def expect_error(fn):
    try:
        fn()
    except ValueError as exc:
        assert "PLE graph check failed" in str(exc), str(exc)
    else:
        raise AssertionError("expected invalid PLE schedule to fail")


def run(root, plugin, identity, dtype, sg):
    from dpa_graph import GraphRows

    layer = Layer(sg)
    eos = identity["eos"]
    rows = GraphRows(layer, "cuda:0", 4, eos, sglang=sg)
    x = (torch.arange(8 * 2048, device="cuda").reshape(8, 2048) % 37).to(dtype) / 113
    x[:, ::35] = -0.0

    def buffer(*shape):
        return torch.zeros(shape, device="cuda", dtype=torch.int32)

    slots = [4, 2, 1, 3]
    tokens, offsets, context = buffer(8), buffer(5), buffer(4, 2)
    forward = SimpleNamespace(req_pool_indices=buffer(4))
    batch = SimpleNamespace(
        ngram_context=buffer(4, 6),
        req_indices=buffer(8),
        token_offsets=buffer(8),
        valid_tokens=buffer(8).bool(),
    )
    args = (forward, batch) if sg else (tokens, offsets, context)
    for _ in range(3):
        layer(x, *args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = layer(x, *args)
    if sg:
        assert result[0] is result[1]
    captured = x.clone()
    checks = 0
    for repeat in range(3):
        with contextlib.ExitStack() as stack:

            def source(*names):
                snap = stack.enter_context(plugin.prepare(root, identity, names))
                src = SimpleNamespace(
                    cache_key=snap.domain,
                    _snapshot=snap,
                    _rows=torch.frombuffer(bytearray(snap.values()), dtype=torch.float32).reshape(
                        -1, 128
                    ),
                )
                rows.bind(src)
                return src

            a, b, c, zero = (
                source("a"),
                source("b"),
                source("a", "start", "late", "early"),
                source("a", "b"),
            )
            assert a._graph_index is source("a")._graph_index
            for sources, parts in [
                ([a, b, None], [(1, 2, [6, 7, 8]), (6, 7, [8]), (2, 6, [7, 8])]),
                ([None, None], [(6, 7, [8]), (6, 7, [8])]),
                ([c, zero, b, a], [(7, eos, [8, 6, 7, 8]), (6, 7, [8]), (6, 7, [8]), (1, 6, [7, 8])]),
                ([c], [(6, 7, [8, 9, 8])]),
                ([b, c], [(6, 7, [8]), (6, 7, [8, eos, 8])]),
            ]:
                expected = captured.cpu()
                cursor = hits = 0
                ends = []
                batch.valid_tokens.zero_()
                for i, (src, (older, previous, chunk)) in enumerate(zip(sources, parts)):
                    end = cursor + len(chunk)
                    ends.append(end)
                    tokens[cursor:end] = torch.tensor(chunk, device="cuda")
                    context[i] = torch.tensor([older, previous], device="cuda")
                    offsets[i + 1] = end
                    forward.req_pool_indices[i] = slots[i]
                    batch.ngram_context[i, : 2 + len(chunk)] = torch.tensor(
                        [older, previous, *chunk], device="cuda"
                    )
                    batch.req_indices[cursor:end] = i
                    batch.token_offsets[cursor:end] = torch.arange(len(chunk), device="cuda")
                    batch.valid_tokens[cursor:end] = True
                    if src is not None:
                        ids, n, _ = src._snapshot.stage(chunk, (previous, older))
                        hits += n
                        delta = src._rows[ids[:]].reshape(-1, 2048)
                        orig = expected[cursor:end]
                        expected[cursor:end] = torch.where(
                            delta != 0, (orig.float() + delta).to(dtype), orig
                        )
                    cursor = end
                selected = slots[: len(sources)] if sg else ends
                with rows.schedule(sources, selected, cursor) as receipt:
                    graph.replay()
                assert receipt == [hits, 1], receipt
                assert torch.equal(result[0].cpu().view(torch.uint8), expected.view(torch.uint8))
                assert torch.equal(x.view(torch.uint8), captured.view(torch.uint8))
                checks += 1

            def invalid(replay):
                with rows.schedule(sources, selected, cursor):
                    if replay:
                        graph.replay()

            expect_error(lambda: invalid(False))
            if sg:
                forward.req_pool_indices[0] = 0
            else:
                # Simulate a dropped request with unchanged total size.
                offsets[1] = 0
            expect_error(lambda: invalid(True))
            assert not rows.table.count_nonzero() and not rows.busy
            offsets.zero_()
            if sg and repeat == 2:
                # Four in-flight steps on a dedicated execution stream. Read the
                # latest one first. Earlier failures must remain visible.
                stream = torch.cuda.Stream()
                forward.req_pool_indices[0] = slots[0]

                def launch(group, keys, execute=True):
                    with rows.schedule(group, keys, cursor, forward_stream=stream) as pending:
                        if execute:
                            with torch.cuda.stream(stream):
                                graph.replay()
                                value = result[0].clone()
                        else:
                            value = None
                    return pending, value

                good, edited = launch(sources, selected)
                missing, _ = launch(sources, selected, False)
                switched, _ = launch(sources, selected[::-1])
                empty, plain = launch([None, None], selected)
                assert empty.read() == (0, 1)
                expect_error(switched.read)
                assert good.read() == (hits, 1)
                expect_error(missing.read)
                try:
                    good.read()
                except ValueError as err:
                    assert "reused" in str(err)
                else:
                    raise AssertionError("duplicate validation")
                stream.synchronize()
                assert torch.equal(edited.cpu().view(torch.uint8), expected.view(torch.uint8))
                assert torch.equal(plain.view(torch.uint8), captured.view(torch.uint8))
                print("SGLang deferred status isolation PASS", dtype, flush=True)
    print(
        "sglang" if sg else "vllm",
        dtype,
        checks,
        "replays and missing/misaligned step checks PASS",
        flush=True,
    )


def main(kit):
    sys.path[:0] = [
        str(kit / "src" / part)
        for part in ("plugin", "engine-adapters/external", "engine-adapters/llama.cpp/runtime")
    ]
    from dpa import Plugin
    from extended import artifact

    torch.cuda.set_device(0)
    identity = dict(
        model_sha256="ab" * 32,
        tokenizer_sha256="bc" * 32,
        ple_sha256="cd" * 32,
        fingerprint=173,
        vocab=248320,
        eos=248319,
        entries={},
    )
    eos = identity["eos"]
    plugin = Plugin(kit / "lib/libdpa_plugin.so.1")
    with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
        for name, key, value, heads in [
            ("a", [6, 7, 8], 0.25, range(16)),
            ("b", [6, 7, 8], -0.25, range(16)),
            ("start", [eos, eos, 8], 0.125, [15]),
            ("late", [7, 8, 9], -0.25, [1, 4]),
            ("early", [8, 6, 7], 0.5, [0]),
        ]:
            data = artifact(identity, key, value, heads)
            (Path(tmp) / (name + ".dpa")).write_bytes(data)
            identity["entries"][name] = hashlib.sha256(data).hexdigest()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for sg in (False, True):
                for dtype in (torch.bfloat16, torch.float16, torch.float32):
                    run(tmp, plugin, identity, dtype, sg)


if __name__ == "__main__":
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not __debug__ or len(sys.argv) != 2 or not device or "," in device or device == "-1":
        sys.exit("Select one test GPU and run python -I -B test_graph_rows.py KIT")
    main(Path(sys.argv[1]).resolve())
