# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Process-local integration for the pinned Transformers serve request and model queues."""
import asyncio
import contextvars
import hashlib
import importlib.machinery
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile

SRC = Path(__file__).resolve().parents[2]
LIB = SRC.parent / "lib/libdpa_plugin.so.1"
PREFIX = "transformers.cli.serving."
PINS = {
    "model_manager": "4b977f982c2095a4f4d692c83b3f7eda9538b2f32b7e707e997cdf627df36340",
    "server": "9873ef7a888121ae50e85c747ecb2543bf75031791db00d2b00d0527f809424f",
    "utils": "2e067908d912b62d4371f4b38cfc4265a25986396020c775be25ddcd8e7aeb00",
    "completion": "e3dd5f5e207225e6ca23361251f58a3b145c9e634a69a37af815f779d42823ea",
    "chat_completion": "049d28f4b5203e7194d1ac811d765dd7eae4afbf7bad6ec71f8e1c0dcacd2271",
    "response": "5587b1186e3c369279878cc7710ee5574a5f5dcb0d2648603dc9cdf6d8982124",
}
ALIAS = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
LIMIT = 32 << 20


def check(ok, reason="Invalid or incompatible dpa_banks selection"):
    if not ok:
        raise ValueError(reason)


def local(name, relative):
    # Avoid putting generic names like dpa and check on the host search path.
    spec = importlib.util.spec_from_file_location(name, SRC / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def requirements():
    # Match the serving CLI's dependency discovery. Do not import torch,
    # initialize CUDA, open a socket or change an installed package.
    names = ("transformers", "torch", "safetensors", "tokenizers", "typer",
             "pydantic", "fastapi", "uvicorn", "openai")
    missing = [name for name in names if importlib.util.find_spec(name) is None]
    check(not missing, f"missing in {sys.executable}: {', '.join(missing)}. "
          "Use an environment with a working transformers[serving]==5.26.0 and PyTorch.")
    check(os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD", "1") == "1",
          "this environment disables PyTorch backend extensions")
    return check_abi()


def check_abi():
    dist = importlib.metadata.distribution("transformers")
    base = Path(dist.locate_file("transformers/cli"))
    origin = importlib.util.find_spec("transformers").origin
    check(origin and Path(origin).resolve().parent == base.parent.resolve(),
          "Transformers import path differs from package metadata")
    check(dist.version == "5.26.0", "expected Transformers 5.26.0")
    check(digest((base / "serve.py").read_bytes()) ==
          "720f48ff59f3fd77d13ae70d4aa38f296413abe9ffaad775ea690ecbddbc6d54", "unverified serve command")
    for name, pin in PINS.items():
        check(digest((base / "serving" / (name+".py")).read_bytes()) == pin,
              "unverified Transformers serving module: " + name)
    return (base / "serving").resolve()


def preflight(path, validate=requirements, *, nested=False):
    cfg = json.loads(path.read_text())
    cfg["serving_dir"] = str(validate())
    reader = local("_sekai_model_id", "engine-adapters/transformers/dpa_hf_cli.py")
    cp = reader.Checkpoint(Path(cfg["model"]), cfg["limit"])
    raw = reader.bounded(cp.root / "config.json", 2 << 20)
    if not nested:
        check(reader.read_json(raw).get("model_type") == cp.kind,
              "DPA requires a text-only Qwen4 checkpoint")
    cfg["identity"] = cp.identity
    cfg["stamps"] = {**cp.metadata, **cp.stamps}
    cfg["kind"] = cp.kind
    cp.verify()
    plugin = local("_sekai_native", "plugin/dpa.py").Plugin(LIB)
    freeze(cfg, plugin, {})
    path.write_text(json.dumps(cfg))


def verify(cfg):
    root = Path(cfg["model"])
    for name in ("model.safetensors", "model.safetensors.index.json"):
        check((root/name).is_file() == (name in cfg["stamps"]), "checkpoint layout changed")
    for name, expected in cfg["stamps"].items():
        s = (root/name).stat()
        check([s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns] == list(expected),
              "checkpoint changed during serving")


def read_bank(path, remaining):
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        before = os.fstat(fd)
        check(stat.S_ISREG(before.st_mode) and 140 <= before.st_size <= remaining)
        with os.fdopen(fd, "rb", closefd=False) as f:
            data = f.read(before.st_size+1)
        after = os.fstat(fd)
        check(len(data) == before.st_size == after.st_size and before.st_mtime_ns == after.st_mtime_ns
              and before.st_ctime_ns == after.st_ctime_ns)
        return data
    finally:
        os.close(fd)


def prepare(cfg, plugin, blobs):
    # Only immutable bytes cross the existing model queue. No live handle,
    # untrusted path or mutable catalog reference crosses the process boundary.
    with tempfile.TemporaryDirectory(prefix="hf-", dir=cfg["stage"]) as tmp:
        entries = {}
        for raw in blobs:
            key = digest(raw)
            check(key not in entries)
            entries[key] = key
            (Path(tmp)/(key+".dpa")).write_bytes(raw)
        return plugin.prepare(tmp, dict(cfg["identity"], entries=entries), sorted(entries))


def freeze(cfg, plugin, body):
    verify(cfg)
    if "dpa_banks" in body:
        names = body["dpa_banks"]
        check(type(names) is list and len(names) <= 16)
        check(all(type(n) is str and ALIAS.fullmatch(n) and ".." not in n for n in names))
        check(len(set(names)) == len(names))
        sources = []
        for name in names:
            pinned = cfg["aliases"].get(name)
            if pinned:
                sources.append((Path(cfg["stage"])/(pinned+".dpa"), pinned))
            else:
                check(cfg["catalog"])
                sources.append((Path(cfg["catalog"])/(name+".dpa"), None))
    else:
        sources = [(Path(p), key) for p, key in cfg["banks"].items()]
    remaining = LIMIT
    blobs = []
    for path, expected in sources:
        raw = read_bank(path, remaining)
        remaining -= len(raw)
        check(expected is None or digest(raw) == expected)
        blobs.append(raw)
    with prepare(cfg, plugin, blobs) as snapshot:
        return snapshot.domain, tuple(blobs)


class BoundRunner:
    """Delegate to the native runner, decorating only the job it enqueues."""
    def __init__(self, runner, wrap):
        self.runner, self.wrap = runner, wrap

    @property
    def queue(self):
        return self

    def __getattr__(self, name):
        return getattr(self.runner, name)

    def put(self, job):
        request_id, fn, args, stream = job
        wrap, self.wrap = self.wrap, None
        self.runner.queue.put((request_id, wrap(fn), args, stream))


class Bridge:
    def __init__(self, cfg):
        self.cfg = cfg
        self.pending = contextvars.ContextVar("dpa_serve_request", default=None)
        self.plugin = local("_sekai_native", "plugin/dpa.py").Plugin(LIB)
        self.adapter = None

    def handler(self, handler):
        handle = handler.handle_request

        async def request(body, request_id):
            try:
                packet = await asyncio.to_thread(freeze, self.cfg, self.plugin, body)
            except (OSError, ValueError, RuntimeError):
                raise ValueError("Invalid or incompatible dpa_banks selection") from None
            # The stock validator rejects extension fields. Consume only ours.
            clean = {k: v for k, v in body.items() if k != "dpa_banks"}
            token = self.pending.set(packet)
            try:
                response = await handle(clean, request_id)
                response.headers["X-DPA-Domain"] = packet[0]
                return response
            finally:
                self.pending.reset(token)
        handler.handle_request = request

    def server(self, module):
        build = module.build_server

        def build_server(model_manager, chat_handler, completion_handler, response_handler, *args, **kwargs):
            for handler in (chat_handler, completion_handler, response_handler):
                self.handler(handler)
            return build(model_manager, chat_handler, completion_handler, response_handler, *args, **kwargs)
        module.build_server = build_server

    def worker(self, module):
        send = module.EngineClient._send_request
        bridge = self

        async def dispatch(client, method, args, streamer=None):
            if method == "generate":
                packet = bridge.pending.get()
                check(packet is not None, "missing DPA selection")
                check(not client.use_cb and not client.generation_state._compile,
                      "DPA requires the native eager GenerateRunner")
                # A private RPC name prevents fallback to unadapted generation.
                method = "_dpa_generate"
                args = (packet, *args)
            return await send(client, method, args, streamer)
        module.EngineClient._send_request = dispatch
        runner = module.GenerateRunner
        check(not hasattr(runner, "_dpa_generate"), "DPA installed twice")

        def generate(instance, request_id, packet, inputs, generation_kwargs, stream):
            check(type(instance) is runner, "unverified generation runner")

            # The host keeps its last job while waiting on the queue.
            # Drop our bytes as soon as the worker takes ownership.
            packets = [packet]

            def wrap(fn):
                def run(model, processor, *args, **kwargs):
                    return bridge.evaluate(packets.pop(), request_id, fn, model, processor, *args, **kwargs)
                return run
            # Native seed, tokenizer, settings, streamer, cancellation and
            # model.generate stay inside GenerateRunner.generate.
            runner.generate(BoundRunner(instance, wrap), request_id, inputs, generation_kwargs, stream)
        runner._dpa_generate = generate

    def evaluate(self, packet, request_id, fn, model, processor, *args, **kwargs):
        cfg = self.cfg
        verify(cfg)
        actual = getattr(model.config, "_name_or_path", "")
        check(actual and Path(actual).resolve() == Path(cfg["model"]) and model.config.model_type == cfg["kind"],
              "worker checkpoint differs from verified model")
        domain, blobs = packet
        if self.adapter is None:
            self.adapter = local("_sekai_transformers", "engine-adapters/transformers/dpa_transformers.py")
            print(f"DPA attached: transformers serve pid={os.getpid()}", file=sys.stderr, flush=True)
        with prepare(cfg, self.plugin, blobs) as snap:
            check(domain == snap.domain, "DPA request domain mismatch")
            marker = Path(os.environ["DPA_CONFIRM"])
            if not blobs:
                # No PLE correction. Preserve the host's full generation path,
                # including modes which would be unsupported by an active hook.
                result = fn(model, processor, *args, **kwargs)
                verify(cfg)
                if cfg["trace"] or not marker.exists():
                    print(f"DPA base: transformers serve id={request_id} domain={domain[:16]}",
                          file=sys.stderr, flush=True)
                if not marker.exists():
                    marker.touch(exist_ok=True)
                return result
            with self.adapter.attach(model, snap) as session:
                result = fn(model, processor, *args, **kwargs)
                check(session.staged_tokens > 0, "missing PLE evaluation")
                verify(cfg)
                if cfg["trace"] or not marker.exists():
                    print(f"DPA evaluated: transformers serve id={request_id} domain={domain[:16]} "
                          f"tokens={session.staged_tokens} hits={session.hits}", file=sys.stderr, flush=True)
                if not marker.exists():
                    marker.touch(exist_ok=True)
                return result


class ServingImports:
    """Install only on the selected process's two reviewed serving modules."""
    def __init__(self, cfg):
        self.root = Path(cfg["serving_dir"])
        bridge = Bridge(cfg)
        self.targets = {PREFIX+"model_manager": bridge.worker, PREFIX+"server": bridge.server}
        sys.meta_path.insert(0, self)
        for name in tuple(self.targets):
            if name in sys.modules:
                self.loaded(sys.modules[name])

    def loaded(self, module):
        name = module.__name__
        path = Path(module.__file__).resolve()
        check(path.parent == self.root and digest(path.read_bytes()) == PINS[name.split(".")[-1]],
              "unexpected serving module")
        self.targets.pop(name)(module)
        if not self.targets:
            sys.meta_path.remove(self)

    def find_spec(self, fullname, path, target=None):
        if fullname not in self.targets:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        check(spec is not None and spec.loader is not None, "missing serving module")
        execute = spec.loader.exec_module

        def after(module):
            execute(module)
            self.loaded(module)
        spec.loader.exec_module = after
        return spec


if __name__ == "__main__":
    try:
        if sys.argv[1] in ("--doctor", "--check"):
            requirements()
            local("_sekai_native", "plugin/dpa.py").Plugin(LIB)
            if sys.argv[1] == "--doctor":
                print(json.dumps(dict(engine="transformers serve", version="5.26.0",
                    check="installed files and dependency discovery", python=sys.executable,
                    selection="dpa_banks", max_banks=16, max_mib=LIMIT >> 20,
                    model_verified=False, inference_tested=False), indent=2))
        else:
            preflight(Path(sys.argv[1]))
    except Exception as error:
        sys.exit("DPA: serving preflight failed: " + str(error))
