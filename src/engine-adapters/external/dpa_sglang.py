# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Process-local SGLang plugin for request-scoped Qwen4Exp PLE banks."""

import asyncio
import contextlib
import functools
import hmac
import importlib.metadata
import importlib.util
import json
import os
import secrets
import sys
import weakref
from pathlib import Path

from dpa_hf_serve import LIB, ServingImports, check, digest, local, preflight, verify
from dpa_queue import CODE, Snapshots, Staging, sign

PINS = json.loads(Path(__file__).with_name("sglang_pins.json").read_text())
VERSION = "1.0.1"
NAME = "sekai_dpa"
PREFIX = "dpa-ple-v1:"
KEY = "_sekai_dpa_selection"
ROUTES = {"/generate", "/v1/completions", "/v1/chat/completions", "/v1/responses"}
_registry = None


def requirements():
    spec = importlib.util.find_spec("sglang")
    check(spec is not None and spec.origin, "missing SGLang installation")
    root = Path(spec.origin).resolve().parent
    dist = importlib.metadata.distribution("sglang")
    check(
        Path(dist.locate_file("sglang")).resolve() == root and dist.version == VERSION,
        "expected SGLang " + VERSION + " in the selected environment",
    )
    for n, sha in PINS[VERSION].items():
        check(digest((root / n).read_bytes()) == sha, "unverified SGLang source " + n)
    allow = os.environ.get("SGLANG_PLUGINS")
    check(
        allow is None or NAME in {s.strip() for s in allow.split(",")},
        "SGLANG_PLUGINS excludes sekai_dpa",
    )
    check(
        not importlib.metadata.entry_points(group="sglang.srt.plugins", name=NAME),
        "a plugin with the same name is already installed",
    )
    for env in ("SGLANG_RUST_SERVER", "SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES"):
        check(
            os.environ.get(env, "").lower() in ("", "0", "false", "no"),
            env + " is incompatible with DPA",
        )
    check(
        os.environ.get("SGLANG_HTTP_SERVER_APP_PATH", "sglang.srt.entrypoints.http_server:app")
        == "sglang.srt.entrypoints.http_server:app",
        "expected the standard SGLang HTTP application",
    )
    return root


def validate(path):
    preflight(path, requirements, nested=True)
    cfg = json.loads(path.read_text())
    model = json.loads((Path(cfg["model"]) / "config.json").read_text())
    text = model.get("text_config", {})
    check(
        model.get("architectures") == ["Qwen4ExpForConditionalGeneration"]
        and model.get("model_type") == "qwen4_exp"
        and cfg["kind"] == "qwen4_exp_text"
        and text.get("vocab_size") == 248320
        and text.get("hidden_size") == 2048
        and text.get("hc_count", 4) == 4
        and text.get("ple_layer_ids") == [2]
        and text.get("ple_conv_kernel_size", 4) == 4,
        "expected Qwen4ExpForConditionalGeneration with the reviewed text PLE geometry",
    )
    cfg["launch_key"] = secrets.token_hex(32)
    path.write_text(json.dumps(cfg))


def encode_key(info, key):
    # The native request already transports one extra_key per sequence.
    # Only active selections need the internal envelope.
    if isinstance(key, list):
        check(all(isinstance(k, str) for k in key))
        return [encode_key(info, k) for k in key]
    check(key is None or (isinstance(key, str) and not key.startswith(PREFIX)))
    if len(info) == 2:
        return key
    return PREFIX + json.dumps([info, key], separators=(",", ":"))


def unpack(cfg, key):
    if not isinstance(key, str) or not key.startswith(PREFIX):
        return None, key
    # Other endpoints may expose extra_key. Never let an untrusted value
    # reach an adapter namespace or cause scheduler failure.
    try:
        data, user = json.loads(key[len(PREFIX) :])
        if (
            isinstance(data, list)
            and 3 <= len(data) <= 18
            and all(type(v) is str and CODE.fullmatch(v) for v in data)
            and (user is None or isinstance(user, str))
            and hmac.compare_digest(data[-1], sign(cfg, data[:-1]))
        ):
            return data[:-1], PREFIX + sign(cfg, ["cache", data[0], user or ""])
    except (ValueError, TypeError, RecursionError):
        pass
    return None, PREFIX + sign(cfg, ["native", key])


class Registry(Staging, ServingImports):
    def __init__(self, cfg):
        self.cfg = cfg
        self.root = Path(cfg["serving_dir"])
        self.stage = Path(cfg["stage"])
        self.plugin = local("_sekai_native", "plugin/dpa.py").Plugin(LIB)
        with self.plugin.prepare(self.stage, dict(cfg["identity"], entries={}), []) as empty:
            self.base_domain = empty.domain
        self.targets = {
            "sglang.srt.entrypoints.http_server": self.application,
            "sglang.srt.managers.scheduler": self.scheduler,
            "sglang.srt.model_executor.model_runner": self.runner,
        }
        sys.meta_path.insert(0, self)
        for name in tuple(self.targets):
            if name in sys.modules:
                self.loaded(sys.modules[name])

    def loaded(self, mod):
        name = mod.__name__
        n = name.removeprefix("sglang.").replace(".", "/") + ".py"
        check(
            Path(mod.__file__).resolve() == self.root / n
            and digest((self.root / n).read_bytes()) == PINS[VERSION][n],
            "unexpected SGLang module " + name,
        )
        self.targets.pop(name)(mod)
        if self.cfg["trace"]:
            print("DPA registered", name, os.getpid(), file=sys.stderr, flush=True)
        if not self.targets:
            sys.meta_path.remove(self)

    def application(self, mod):
        from fastapi import HTTPException

        registry = self
        original = mod.ORJSONRequest.json

        @functools.wraps(original)
        async def read(request):
            body = await original(request)
            scope = request.scope
            if (
                KEY in scope
                or request.method not in ("POST", "PUT")
                or getattr(scope.get("route"), "path", None) not in ROUTES
                or not isinstance(body, dict)
            ):
                return body
            if not (registry.stage / "sglang-worker").is_file():
                raise HTTPException(503, "DPA worker not ready")
            try:
                info = await asyncio.to_thread(registry.stage_selection, body)
                if len(info) > 2:
                    check(
                        not any(
                            body.get(k)
                            for k in (
                                "session_params",
                                "image_data",
                                "video_data",
                                "audio_data",
                                "input_embeds",
                                "beam_width",
                                "lora_path",
                                "previous_response_id",
                            )
                        )
                    )
                key = encode_key(info, body.get("extra_key"))
            except (ValueError, RuntimeError, OSError):
                raise HTTPException(400, "Invalid or incompatible dpa_banks selection") from None
            body.pop("dpa_banks", None)
            if key is not None:
                body["extra_key"] = key
            scope[KEY] = info[0]
            return body

        mod.ORJSONRequest.json = read
        for route in mod.app.routes:
            if getattr(route, "path", None) in ROUTES:
                route.app = Headers(route.app)

    def runner(self, mod):
        # The scheduler finishes construction *after* graph capture.
        # Bind to the real layer before the runner's native warm-ups.
        init = mod.ModelRunner.init_cuda_graphs
        registry = self

        @functools.wraps(init)
        def capture(runner, *args, **kwargs):
            if not mod.cuda_graph_fully_disabled() and not hasattr(runner, "_sekai_graph"):
                from dpa_graph import GraphRows
                from sglang.srt.runtime_context import get_flags

                check(
                    not get_flags().capture.enable_torch_compile
                    and type(runner.model).__name__ == "Qwen4ExpForConditionalGeneration"
                    and not runner.is_draft_worker,
                    "unsupported SGLang capture",
                )
                (layer,) = (m for m in runner.model.modules() if type(m).__name__ == "Qwen4ExpPLELayer")
                runner._sekai_graph = GraphRows(
                    layer,
                    # The much larger embedding table can live on the CPU.
                    layer.key_proj.weight.device,
                    runner.req_to_token_pool.size,
                    registry.cfg["identity"]["eos"],
                    sglang=True,
                )
            return init(runner, *args, **kwargs)

        mod.ModelRunner.init_cuda_graphs = capture

    def scheduler(self, mod):
        cls = mod.Scheduler
        registry = self
        init = cls.__init__
        create = cls._create_generation_req
        run = cls.run_batch
        consume = cls.process_batch_result

        @functools.wraps(init)
        def initialize(scheduler, *args, **kwargs):
            init(scheduler, *args, **kwargs)
            scheduler._sekai_worker = Worker(registry, scheduler, mod)

        @functools.wraps(create)
        def admit(scheduler, recv, *args, **kwargs):
            info, key = unpack(registry.cfg, kwargs.get("extra_key"))
            if key is not None:
                kwargs["extra_key"] = key
            req = create(scheduler, recv, *args, **kwargs)
            if info is not None:
                req._sekai_source = scheduler._sekai_worker.bind(info)
            return req

        @functools.wraps(run)
        def forward(scheduler, batch, *args, **kwargs):
            worker = scheduler._sekai_worker
            with worker.step(batch) as pending:
                result = run(scheduler, batch, *args, **kwargs)
            if worker.defer:
                check(not hasattr(result, "_sekai_receipt"), "duplicate SGLang result")
                result._sekai_receipt = pending
            return result

        @functools.wraps(consume)
        def publish(scheduler, batch, result):
            worker = scheduler._sekai_worker
            if worker.defer:
                check(hasattr(result, "_sekai_receipt"), "missing SGLang result")
                pending = result._sekai_receipt
                del result._sekai_receipt
                if pending is not None:
                    receipt, stats, domains, mode = pending
                    stats.hits, replay = receipt.read()
                    worker.report(stats, domains, f" mode={mode} replay={replay}")
                else:
                    check(not batch.reqs, "missing PLE check for active requests")
            return consume(scheduler, batch, result)

        cls.__init__ = initialize
        cls._create_generation_req = admit
        cls.run_batch = forward
        cls.process_batch_result = publish


class Headers:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        async def emit(message):
            if message["type"] == "http.response.start" and message["status"] == 200 and KEY in scope:
                message = dict(
                    message,
                    headers=[*message.get("headers", ()), (b"x-dpa-domain", scope[KEY].encode("ascii"))],
                )
            await send(message)

        await self.app(scope, receive, emit)


class Worker(Snapshots):
    def __init__(self, registry, scheduler, mod):
        self.reg = registry
        self.cfg = registry.cfg
        from sglang.srt.runtime_context import get_flags

        # server_args still holds some CLI defaults. Inspect the resolved
        # configuration used by this scheduler and its model runner.
        model = mod.get_model()
        parallel = mod.get_parallel()
        runner = scheduler.tp_worker.model_runner
        self.graph = getattr(runner, "_sekai_graph", None)
        self.forward_stream = (
            scheduler.forward_stream if mod.get_schedule().launches_before_result else None
        )
        check(
            parallel.tp_size == parallel.pp_size == parallel.num_dp_ranks == 1
            and mod.get_serving().tokenizer_worker_num == 1
            and not scheduler.enable_lora
            and scheduler.spec_algorithm.is_none()
            and not model.trust_remote_code
            and not model.quantization
            and not get_flags().capture.enable_torch_compile
            and not mod.get_schedule().enable_mixed_chunk
            and not scheduler.enable_hierarchical_cache
            and not scheduler.enable_lmcache
            and not scheduler.enable_session_radix_cache
            and not scheduler.enable_unified_cache_external_linker
            # Disabled graph phases can point at the shared eager runner.
            and (
                self.graph is not None
                or all(
                    r is None or r is runner.eager_runner
                    for r in (runner.decode_cuda_graph_runner, runner.prefill_cuda_graph_runner)
                )
            )
            and mod.get_disagg().disaggregation_mode == "null",
            "unsupported SGLang engine configuration",
        )
        check(
            Path(model.model_path).resolve()
            == Path(self.cfg["model"])
            == Path(mod.get_serving().tokenizer_path).resolve()
            and type(runner.model).__name__ == "Qwen4ExpForConditionalGeneration",
            "unexpected SGLang model",
        )
        verify(self.cfg)
        self.overlay = local("_sekai_ple", "engine-adapters/serving/dpa_serving.py")
        (self.layer,) = (m for m in runner.model.modules() if type(m).__name__ == "Qwen4ExpPLELayer")
        self.defer = self.graph is not None and self.forward_stream is not None
        self.live = weakref.WeakValueDictionary()
        self.base = self.bind([registry.base_domain])
        self.marker = Path(os.environ["DPA_CONFIRM"])
        (registry.stage / "sglang-worker").touch()
        print(f"DPA attached: sglang pid={os.getpid()}", file=sys.stderr, flush=True)

    def bind(self, info):
        domain, *hashes = info
        # Each Req retains its own binding. Identical immutable revisions can
        # safely share one table until the last scheduler reference disappears.
        source = self.live.get(domain)
        if source is None:
            snap = self.snapshot(hashes)
            try:
                check(snap.domain == domain, "SGLang snapshot mismatch")
                source = self.overlay.ServingOverlay(
                    self.layer, snap, vocab=self.cfg["identity"]["vocab"], _sglang_server=True
                )
                if self.graph is not None:
                    self.graph.bind(source)
                weakref.finalize(source, snap.close)
                self.live[domain] = source
            except BaseException:
                snap.close()
                raise
        return source

    @contextlib.contextmanager
    def step(self, batch):
        sources = [getattr(req, "_sekai_source", self.base) for req in batch.reqs]
        if not sources:
            yield
            return
        keys = [s.cache_key for s in sources]
        domains = len(set(keys))
        dispatch = ""
        with contextlib.ExitStack() as stack:
            if self.graph is not None:
                decode = batch.forward_mode.is_decode()
                check(decode or batch.forward_mode.is_extend(), "unexpected SGLang step")
                tokens = len(keys) if decode else int(batch.extend_num_tokens)
                slots = [req.kv.req_pool_idx for req in batch.reqs]
                stats = self.overlay.Step(requests=len(keys), tokens=tokens)
                receipt = stack.enter_context(
                    self.graph.schedule(sources, slots, tokens, forward_stream=self.forward_stream)
                )
            elif all(s is self.base for s in sources):
                if self.marker.exists() and not self.cfg["trace"]:
                    yield
                    return
                stats = self.overlay.Step(requests=len(keys))

                def observe(layer, args, output):
                    stats.tokens = int(output.shape[0])

                stack.callback(self.layer.register_forward_hook(observe).remove)
            else:
                rows = tuple(req.kv.req_pool_idx for req in batch.reqs)
                with self.overlay.torch.no_grad():
                    stats = stack.enter_context(
                        sources[0].step(cache_keys=keys, _packed=sources, _request_rows=rows)
                    )
            if self.defer:
                # The scheduler may launch the next step before it processes
                # this result. Bind validation to the result, never to a slot.
                yield (receipt, stats, domains, batch.forward_mode.name)
                return
            yield
        if self.graph is not None:
            stats.hits = receipt[0]
            dispatch = f" mode={batch.forward_mode.name} replay={receipt[1]}"
        self.report(stats, domains, dispatch)

    def report(self, stats, domains, dispatch):
        if stats.tokens and (self.cfg["trace"] or not self.marker.exists()):
            print(
                f"DPA evaluated: sglang tokens={stats.tokens} hits={stats.hits} sequences={stats.requests} domains={domains}{dispatch}",
                file=sys.stderr,
                flush=True,
            )
            if not self.marker.exists():
                self.marker.touch()


def register():
    global _registry
    if _registry is None:
        cfg = json.loads(Path(os.environ["DPA_EXTERNAL_CONFIG"]).read_text())
        check(cfg["engine"] == "sglang-serve", "wrong SGLang registration")
        _registry = Registry(cfg)


if __name__ == "__main__":
    try:
        if sys.argv[1] in ("--doctor", "--check"):
            requirements()
            local("_sekai_native", "plugin/dpa.py").Plugin(LIB)
            if sys.argv[1] == "--doctor":
                print(
                    json.dumps(
                        dict(
                            engine="sglang serve",
                            version=VERSION,
                            check="package sources and plugin eligibility",
                            python=sys.executable,
                            selection="dpa_banks",
                            max_banks=16,
                            max_mib=32,
                            model_verified=False,
                            inference_tested=False,
                        ),
                        indent=2,
                    )
                )
        else:
            validate(Path(sys.argv[1]))
    except Exception as error:
        sys.exit("DPA: SGLang preflight failed: " + str(error))
