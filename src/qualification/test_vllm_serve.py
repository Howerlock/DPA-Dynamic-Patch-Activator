# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Run an installed vLLM or SGLang server on a private port and test its API."""

import concurrent.futures
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def call(path, data=None, timeout=510):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(data).encode() if data is not None else None,
        headers={"Content-Type": "application/json"},
    )
    return opener.open(req, timeout=timeout)


def post(data, endpoint="/v1/completions"):
    try:
        with call(endpoint, data) as r:
            return json.load(r), r.headers.get("X-DPA-Domain")
    except urllib.error.HTTPError as e:
        print("HTTP", e.code, e.read(650), flush=True)
        raise


def score_once(sel=None, **more):
    body = dict(model="exp", prompt=[6, 7, 8], temperature=0, max_tokens=3, logprobs=5, seed=347)
    if sel is not None:
        body["dpa_banks"] = sel
    body.update(more)
    r, d = post(body)
    c = r["choices"][0]
    return c["text"], d, c["logprobs"]["top_logprobs"]


class Samples(tuple):
    """Keep every serial distribution, without selecting a preferred result."""


def score(sel=None, **more):
    # The stock BF16 SGLang runner can produce multiple logprob vectors
    # for identical serial prompts. Require identical text and domain on
    # every trial, and an exact top-5 vector in both sets of observations.
    first = score_once(sel, **more)
    if not sglang:
        return first
    out = Samples(first)
    out.probes = [first[2]]
    for _ in range(5):
        row = score_once(sel, **more)
        assert row[:2] == first[:2], (row, first)
        out.probes.append(row[2])
    for token, logs in zip(first[0].split(), zip(*out.probes, strict=True), strict=True):
        values = [v[token] for v in logs]
        assert max(values) - min(values) <= 1 / 32, values
    return out


def paired(left, right, *, domain=True, steps=None):
    assert not domain or left[1] == right[1]
    assert left[0].split()[:steps] == right[0].split()[:steps], (left, right)
    if not sglang:
        return left[2][:steps] == right[2][:steps]
    x = getattr(left, "probes", [left[2]])
    y = getattr(right, "probes", [right[2]])
    for token, logs in zip(
        left[0].split()[:steps], zip(*(z[:steps] for z in x + y), strict=True), strict=True
    ):
        values = [v[token] for v in logs]
        assert max(values) - min(values) <= 1 / 32, values
    assert any(a[:steps] == b[:steps] for a in x for b in y), (x, y)
    return True


def stream(names, change=None, cancel=False, length=20):
    body = dict(
        model="exp",
        prompt=[6, 7, 8],
        temperature=0,
        max_tokens=length,
        seed=347,
        dpa_banks=names,
        stream=True,
    )
    parts = []
    with call("/v1/completions", body) as response:
        domain = response.headers.get("X-DPA-Domain")
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            data = json.loads(line[6:])
            assert "error" not in data, data
            if data["choices"]:
                text = data["choices"][0]["text"]
                if text:
                    parts.append(text)
                    if len(parts) == 1:
                        if change:
                            if length == 4:
                                assert len(text.split()) < 3, "swap arrived after the test trigger"
                            change()
                        if cancel:
                            break
    assert parts and domain
    return "".join(parts), domain


def replace(name, data):
    tmp = banks / ".pending"
    tmp.write_bytes(data)
    tmp.replace(banks / (name + ".dpa"))


def simultaneous(groups, *, max_tokens=10):
    ready = threading.Barrier(len(groups), timeout=15)

    def task(names):
        ready.wait()
        return score_once(names, max_tokens=max_tokens)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(groups)) as pool:
        return list(pool.map(task, groups))


def first_delta(out, ref):
    # BF16 kernels and reductions can differ with the scheduled batch shape.
    token = ref[0].split()[0]
    assert token in out[2][0] and token in ref[2][0]
    return abs(out[2][0][token] - ref[2][0][token])


def compare_trigger(index, actual, controls):
    """Compare at the decode trigger, before greedy tie-breaking can change history."""
    expected = controls[index]
    first, winner = actual[0].split()
    assert first == expected[0].split()[0] and actual[1] == expected[1]
    serial, mixed = expected[2][1], actual[2][1]
    original = expected[0].split()[1]
    # Require a true tie on one side for a changed token. The observed winner must
    # belong uniquely to its own control, never to another control's top five.
    assert serial[original] == max(serial.values()) and mixed[winner] == max(mixed.values())
    if winner != original:
        assert set(serial) == set(mixed) and (
            serial[winner] == serial[original] or mixed[winner] == mixed[original]
        ), (index, serial, mixed)
    assert all(winner not in other[2][1] for i, other in enumerate(controls) if i != index)
    drift = max(abs(mixed[t] - serial[t]) for t in {original, winner})
    assert drift <= 1 / 32, (index, serial, mixed)
    return dict(
        selection=index,
        serial=original,
        batched=winner,
        changed=original != winner,
        serial_winners=sorted(t for t, p in serial.items() if p == serial[original]),
        mixed_winners=sorted(t for t, p in mixed.items() if p == mixed[winner]),
        delta=drift,
        margin=mixed[winner] - mixed[original],
    )


def decode_bank(plain):
    from extended import artifact

    next_token = int(plain[0].split()[0].removeprefix("word"))
    replace("decode", artifact(identity, [7, 8, next_token], 0.25))
    stream_hit = score(["decode"])
    assert paired(stream_hit, plain, domain=False, steps=1)
    assert stream_hit[2][1] != plain[2][1]
    if sglang:
        assert stream_hit[0].split()[1] != plain[0].split()[1]
    assert paired(stream_hit, score(["decode"]))
    print("decode-only trigger PASS", flush=True)
    if graphs:
        replace("inverse", artifact(identity, [7, 8, next_token], -0.25))
        refs = [score([]), stream_hit, score(["inverse"])]
        assert len({r[1] for r in refs}) == 3
        assert len({json.dumps(r[2][1], sort_keys=True) for r in refs}) == 3
        order = [1, 0, 2, 0, 2, 1]
        groups = [[], ["decode"], ["inverse"]]
        clients = simultaneous([groups[i] for i in order], max_tokens=2)
        matches = [compare_trigger(i, out, refs) for i, out in zip(order, clients, strict=True)]
        print("mixed decode-only controls PASS", json.dumps(matches), flush=True)


def delayed_swap(plain):
    from extended import artifact

    # Activate only after three generated tokens. Replace the file at
    # the first SSE event, before the client sees the triggering trigram.
    ids = [int(word.removeprefix("word")) for word in plain[0].split()]
    assert len(ids) == 3
    old, new = [artifact(identity, ids, delta) for delta in (0.25, -0.25)]
    replace("late", old)
    before = stream(["late"], length=4)
    during = stream(["late"], lambda: replace("late", new), length=4)
    after = stream(["late"], length=4)
    assert before == during, (before, during)
    assert before[1] != after[1] and before[0].split()[:3] == after[0].split()[:3] == plain[0].split()
    assert before[0].split()[3] != after[0].split()[3], (before, after)
    print("late decode SSE swap PASS", before[0], during[0], after[0], flush=True)


def check_api(plain):
    decode_bank(plain)
    source = (banks / "A.dpa").read_bytes()
    other = (banks / "B.dpa").read_bytes()
    base = score([])
    a, b = score(["A"]), score(["B"])
    controls = [base, a, b]
    print("signature", [(t, d[:16] if d else d) for t, d, _ in controls], flush=True)
    assert paired(base, plain, domain=False)
    assert len({e[1] for e in controls}) == 3 and all(e[1] for e in controls)
    assert len({json.dumps(e[2], sort_keys=True) for e in controls}) == 3
    assert paired(score(["A"]), a) and paired(score(["B"]), b)
    ab = score(["A", "B"])
    assert paired(ab, base, domain=False) and paired(ab, score(["B", "A"]))
    assert paired(score(["A"], prompt=[6, 7, 9]), score([], prompt=[6, 7, 9]), domain=False)
    print("baseline, A/B/A, compensation and miss PASS", flush=True)
    replace("broken", b"bad")
    replace("clone", source)
    replace("hot", other)
    assert paired(score(["hot"]), b)
    (banks / "hot.dpa").unlink()
    for bad in (
        None,
        ["missing"],
        ["hot"],
        ["broken"],
        ["A", "A"],
        ["A", "clone"],
        ["../A"],
        "A",
        {},
        [3],
    ):
        try:
            with call(
                "/v1/completions", dict(model="exp", prompt=[6, 7, 8], max_tokens=1, dpa_banks=bad)
            ) as r:
                raise AssertionError(("invalid selection accepted", bad, r.status))
        except urllib.error.HTTPError as e:
            with e:
                assert e.code == 400 and b"dpa_banks" in e.read()
    assert paired(score(["B"]), b)
    if sglang:
        for names, session, ref in [(["A"], "chat-1", a), (["B"], "chat-2", b), (["A"], "chat-1", a)]:
            result = score(names, extra_key="tenant-a", session_id=session)
            assert paired(result, ref)
        for route in ("/generate", "/v1/chat/completions", "/v1/responses"):
            for invalid in (
                dict(dpa_banks=["missing"]),
                dict(dpa_banks=["A"], session_params={"id": "s"}),
            ):
                try:
                    with call(route, invalid) as r:
                        raise AssertionError((route, invalid, r.status))
                except urllib.error.HTTPError as e:
                    with e:
                        assert e.code == 400 and b"dpa_banks" in e.read()
        print("stateless session labels and route validation PASS", flush=True)
    else:
        assert score(["A"], vllm_xargs={"user": "keep"}) == a
    try:
        with call(
            "/v1/completions",
            dict(
                model="exp",
                prompt=[6, 7, 8],
                max_tokens=1,
                **(
                    {"extra_key": "dpa-ple-v1:fake"}
                    if sglang
                    else {"vllm_xargs": {"_sekai_dpa_v1": ["0" * 64, "1" * 64]}}
                ),
            ),
        ) as r:
            raise AssertionError("reserved metadata accepted")
    except urllib.error.HTTPError as e:
        with e:
            assert e.code == 400 and (b"dpa_banks" if sglang else b"Reserved") in e.read()
    print("invalid selections, hot add/remove PASS", flush=True)
    for names, ref in zip(([], ["A"], ["B"]), controls):
        if sglang:
            native, h = post(
                dict(
                    input_ids=[6, 7, 8],
                    sampling_params=dict(temperature=0, max_new_tokens=3),
                    dpa_banks=names,
                ),
                "/generate",
            )
            print("generate", names, h, native["text"], flush=True)
            assert h == ref[1] and native["text"] == ref[0]
            pack, h = post(
                dict(
                    input_ids=[[6, 7, 8], [6, 7, 9]],
                    extra_key=["first", "second"],
                    sampling_params=dict(temperature=0, max_new_tokens=3),
                    dpa_banks=names,
                ),
                "/generate",
            )
            assert h == ref[1] and pack[0]["text"] == ref[0]
            assert pack[1]["text"] == score_once([], prompt=[6, 7, 9])[0]
        msg = dict(role="user", content="word6 word7 word8")
        chat, h = post(
            dict(model="exp", messages=[msg], max_tokens=3, temperature=0, seed=347, dpa_banks=names),
            "/v1/chat/completions",
        )
        print("chat", names, h, chat["choices"][0]["message"]["content"], flush=True)
        assert h == ref[1] and chat["choices"][0]["message"]["content"] == ref[0]
        reply, h = post(
            dict(
                model="exp",
                input="word6 word7 word8",
                max_output_tokens=3,
                temperature=0,
                store=False,
                dpa_banks=names,
            ),
            "/v1/responses",
        )
        print("response", names, h, reply["output"][-1]["content"][0]["text"], flush=True)
        assert h == ref[1] and reply["output"][-1]["content"][0]["text"] == ref[0]
    if sglang:
        delayed_swap(plain)
    length = 4 if sglang else 20
    expected = stream(["A"], length=length)
    try:
        assert stream(["A"], lambda: replace("A", other), length=length) == expected
        assert paired(score(["A"]), b)
    finally:
        replace("A", source)
    assert stream(["B"], cancel=True)[1] == b[1] and paired(score(["A"]), a)
    print("stream update, disconnect and recovery PASS", flush=True)

    # One complete block followed by an uncached suffix. The same user salt
    # must never make a different selection eligible for this prefix.
    cached = []
    for selection, salt in [
        (["A"], "alpha"),
        (["A"], "alpha"),
        (["B"], "alpha"),
        ([], "alpha"),
        (["A"], "beta"),
        (["A"], "alpha"),
        (["A"], None),
        (["B"], None),
        ([], None),
        (["A"], None),
    ]:
        long_prompt = [6, 7, 8] * 202
        out, d = post(
            dict(
                model="exp",
                prompt=long_prompt,
                temperature=0,
                max_tokens=2,
                logprobs=5,
                cache_salt=salt,
                dpa_banks=selection,
            )
        )
        usage = out["usage"]
        print("prefix", selection, salt, usage, flush=True)
        cached.append((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    assert cached[0] == cached[2] == cached[3] == cached[4] == 0 and cached[1] > 0 and cached[5] > 0
    assert cached[6:9] == [0, 0, 0] and cached[9] > 0
    if sglang:
        tenant_hits = []
        for key in ("first", "first", "second", "first"):
            out, d = post(
                dict(
                    model="exp",
                    prompt=long_prompt,
                    temperature=0,
                    max_tokens=2,
                    extra_key=key,
                    cache_salt="alpha",
                    dpa_banks=["A"],
                )
            )
            tenant_hits.append((out["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        print("tenant hits", tenant_hits, flush=True)
        assert tenant_hits[0] == tenant_hits[2] == 0 and min(tenant_hits[1::2]) > 0
    groups = [[], ["A"], ["B"]]
    exact = 0
    drift = [0.0, 0.0, 0.0]
    for rotation in range(3):
        order = [(j + rotation) % 3 for j in range(6)]
        results = simultaneous([groups[i] for i in order])
        for idx, out in zip(order, results):
            ref = controls[idx]
            print("mixed", idx, out[0].split()[:3], out[1][:12], out[2][0] == ref[2][0], flush=True)
            assert out[1] == ref[1] and out[0].split()[:3] == ref[0].split()
            drift[idx] = max(drift[idx], first_delta(out, ref))
            exact += out[2][0] == ref[2][0]
    print(
        "RESULT",
        json.dumps(
            dict(
                verified=True,
                baseline_identical=base[2] == plain[2],
                serial_samples=6 if sglang else 1,
                baseline_exact_pair=True,
                aba=True,
                chat=True,
                responses=True,
                stream_swap=True,
                cancel_recovered=True,
                prefix_hits=cached,
                clients=18,
                exact_first_top5=exact,
                max_winner_delta=drift,
                tokens=[x[0] for x in controls],
            )
        ),
        flush=True,
    )


def serve(path, model, log, plain=None):
    global base
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = "http://127.0.0.1:" + str(port)
    cmd = [
        path,
        "serve",
        model,
        "--served-model-name",
        "exp",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        *([] if graphs else ["--enforce-eager"]),
        "--max-model-len",
        "1024",
        "--max-num-batched-tokens",
        "1024",
        "--max-num-seqs",
        "8",
        "--gpu-memory-utilization",
        "0.42",
        "--generation-config",
        "vllm",
        "--enable-prompt-tokens-details",
    ]
    if sglang:
        cmd = [
            path,
            "serve",
            model,
            "--served-model-name",
            "exp",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            *([] if graphs else ["--disable-decode-cuda-graph", "--disable-prefill-cuda-graph"]),
            "--context-length",
            "1024",
            "--max-running-requests",
            "8",
            "--mem-fraction-static",
            "0.46",
            "--max-total-tokens",
            "8192",
            "--enable-cache-report",
            "--attention-backend",
            "triton",
            "--skip-server-warmup",
        ]
    proc = subprocess.Popen(
        cmd, stdin=subprocess.DEVNULL, start_new_session=True, stdout=log, stderr=subprocess.STDOUT
    )
    try:
        end = time.monotonic() + 480
        while proc.poll() is None and time.monotonic() < end:
            try:
                with call("/v1/models" if sglang else "/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
            time.sleep(0.7)
        else:
            raise RuntimeError(("startup failed", proc.poll()))
        print("READY", proc.pid, flush=True)
        out = score()
        if plain is None:
            assert out[1] is None
            control = simultaneous([None] * 6)
            assert all(row[1] is None and row[0].split()[:3] == out[0].split() for row in control)
            print(
                "native batch",
                json.dumps(
                    dict(
                        exact_top5=sum(row[2][0] == out[2][0] for row in control),
                        max_winner_delta=max(first_delta(row, out) for row in control),
                    )
                ),
                flush=True,
            )
        else:
            assert out[1] and paired(out, plain, domain=False)
            if sglang:
                print(
                    "top5 variants native and attached",
                    *[len({json.dumps(v, sort_keys=True) for v in r.probes}) for r in (plain, out)],
                    flush=True,
                )
            check_api(plain)
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=50)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise
    print("server exit", proc.returncode, flush=True)
    assert proc.returncode in (0, 143, -15)
    return out


def main():
    global banks, identity, sglang, graphs
    graphs = sys.argv[4:] == ["--graphs"]
    if not __debug__ or (not graphs and len(sys.argv) != 4):
        sys.exit("Use python -I -B test_vllm_serve.py KIT VLLM_OR_SGLANG SYNTHETIC_FIXTURE [--graphs]")
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not device or "," in device or device == "-1":
        sys.exit("Select one available test GPU in CUDA_VISIBLE_DEVICES.")
    kit, cli, model = [Path(s).absolute() for s in sys.argv[1:4]]
    assert cli.name in ("vllm", "sglang")
    sglang = cli.name == "sglang"
    sys.path[:0] = [
        str(kit / "src" / x)
        for x in ("plugin", "engine-adapters/transformers", "engine-adapters/llama.cpp/runtime")
    ]
    from dpa_hf import inspect_checkpoint
    from extended import artifact

    cp = inspect_checkpoint(model)
    identity = cp.identity
    before = cli.read_bytes()
    with tempfile.TemporaryDirectory(prefix=f"dpa-{cli.name}-test-") as tmp:
        root = Path(tmp)
        banks = root / "banks"
        banks.mkdir()
        for name, d in [("A", 0.25), ("B", -0.25)]:
            replace(name, artifact(cp.identity, [6, 7, 8], d))
        launch = root / "launch"
        subprocess.run([kit / "dpa", "link", cli, "--trace", "--banks", banks, "-o", launch], check=True)
        with tempfile.TemporaryFile(mode="w+b") as log:
            try:
                plain = serve(cli, model, log)
                log.seek(0)
                assert b"DPA attached" not in log.read()
                serve(launch, model, log, plain)
                log.seek(0)
                raw = log.read()
                if graphs:
                    replays = [
                        tuple(map(int, row))
                        for row in re.findall(
                            rb"DPA evaluated: "
                            + cli.name.encode()
                            + rb" tokens=(\d+) hits=(\d+) sequences=(\d+) domains=(\d+) [^\r\n]*replay=1",
                            raw,
                        )
                    ]
                    hits = [r for r in replays if r[1] > 0]
                    multi = [r for r in replays if r[3] >= 3]
                    print(
                        "graph replays",
                        len(replays),
                        "with hits",
                        len(hits),
                        "mixed",
                        len(multi),
                        "mixed with hits",
                        sum(r[1] > 0 for r in multi),
                        flush=True,
                    )
                    # Decode-only banks must hit on a replay, even if the
                    # engine runs some prefill sizes eagerly.
                    assert any(r[0] == r[2] and r[1] > 0 for r in multi), (
                        "no mixed single-token replay with a PLE match"
                    )
                    print(
                        "mixed single-token replay hits",
                        sum(r[1] for r in multi if r[0] == r[2]),
                        flush=True,
                    )
                matches = re.findall(
                    rb"DPA evaluated: "
                    + cli.name.encode()
                    + rb" tokens=(\d+) hits=(\d+) sequences=(\d+) domains=(\d+)",
                    raw,
                )
                mixed = [tuple(map(int, row)) for row in matches if int(row[3]) >= 3]
                assert mixed and any(row[1] > 0 for row in mixed), (
                    "no three-domain PLE matches in a single batch"
                )
                print(
                    "mixed batches",
                    len(mixed),
                    "max sequences",
                    max(r[2] for r in mixed),
                    "mixed hits",
                    sum(r[1] for r in mixed),
                    flush=True,
                )
            except BaseException:
                log.seek(0)
                details = log.read().decode(errors="replace")
                for line in details.splitlines():
                    if "Error:" in line or "DPA:" in line:
                        print(line[:600], file=sys.stderr)
                print(details[-6000:], file=sys.stderr)
                raise
    cp.verify()
    assert cli.read_bytes() == before
    print(("SGLang" if sglang else "vLLM") + " qualification PASS", flush=True)


if __name__ == "__main__":
    main()
