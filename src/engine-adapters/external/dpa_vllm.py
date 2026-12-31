# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Native vLLM general plugin for a local single-rank Qwen4Exp server."""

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
from pathlib import Path

from dpa_hf_serve import (
    LIB,
    ServingImports,
    check,
    digest,
    local,
    preflight,
    verify,
)
from dpa_queue import CODE, Snapshots, Staging, sign

PINS = json.loads(Path(__file__).with_name("vllm_pins.json").read_text())
NAME = "sekai_dpa"
KEY = "_sekai_dpa_v1"
_registry = None


def requirements():
    spec = importlib.util.find_spec("vllm")
    check(spec is not None and spec.origin, "missing installed vLLM package")
    root = Path(spec.origin).resolve().parent
    dist = importlib.metadata.distribution("vllm")
    check(Path(dist.locate_file("vllm")).resolve() == root, "unexpected vLLM package origin")
    version = dist.version
    check(version in PINS, "unsupported vLLM version, expected 0.36.0")
    for n, sha in PINS[version].items():
        check(digest((root / n).read_bytes()) == sha, "unverified vLLM source " + n)
    allow = os.environ.get("VLLM_PLUGINS")
    check(allow is None or NAME in allow.split(","), "VLLM_PLUGINS excludes sekai_dpa")
    check(
        not importlib.metadata.entry_points(group="vllm.general_plugins", name=NAME),
        "a plugin with the same name is already installed",
    )
    return root


def validate(path):
    preflight(path, requirements)
    cfg = json.loads(path.read_text())
    cfg["launch_key"] = secrets.token_hex(32)
    path.write_text(json.dumps(cfg))
    model = json.loads((Path(cfg["model"]) / "config.json").read_text())
    check(
        model.get("architectures") == ["Qwen4ExpForCausalLM"]
        and cfg["kind"] == "qwen4_exp_text"
        and model["vocab_size"] == 248320
        and model["hidden_size"] == 2048
        and model.get("hc_count", 4) == 4
        and model["ple_layer_ids"] == [2]
        and model.get("ple_conv_kernel_size", 4) == 4,
        "expected text Qwen4Exp with the reviewed PLE geometry",
    )


class Headers:
    """Add the verified selection to successful native HTTP responses only."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        async def send_with_domain(message):
            if message["type"] == "http.response.start" and message["status"] == 200:
                domain = scope.get(KEY)
                if domain:
                    message = dict(
                        message,
                        headers=[*message.get("headers", ()), (b"x-dpa-domain", domain.encode("ascii"))],
                    )
            await send(message)

        await self.app(scope, receive, send_with_domain if scope["type"] == "http" else send)


def packet(cfg, params):
    # Other engine endpoints may also accept arbitrary extra_args. Only the
    # validated selection admitted by this launch can reach the model worker.
    extra = getattr(params, "extra_args", None) or {}
    data = extra.get(KEY)
    if (
        not isinstance(data, list)
        or not 2 <= len(data) <= 18
        or not all(type(s) is str and CODE.fullmatch(s) for s in data)
        or not hmac.compare_digest(data[-1], sign(cfg, data[:-1]))
    ):
        return None
    return data[:-1]


class Registry(Staging, ServingImports):
    def __init__(self, cfg):
        self.cfg = cfg
        self.root = Path(cfg["serving_dir"])
        self.stage = Path(cfg["stage"])
        self.plugin = local("_sekai_native", "plugin/dpa.py").Plugin(LIB)
        with self.plugin.prepare(self.stage, dict(cfg["identity"], entries={}), []) as empty:
            self.base_domain = empty.domain
        self.targets = {
            "vllm.entrypoints.openai.chat_completion.serving": self.chat,
            "vllm.entrypoints.openai.completion.serving": self.completion,
            "vllm.entrypoints.openai.responses.serving": self.responses,
            "vllm.entrypoints.launchers.app": self.application,
            "vllm.v1.core.kv_cache_utils": self.cache,
            "vllm.v1.worker.gpu.model_runner": self.runner,
        }
        sys.meta_path.insert(0, self)
        for name in tuple(self.targets):
            if name in sys.modules:
                self.loaded(sys.modules[name])

    def loaded(self, mod):
        name = mod.__name__
        n = name[5:].replace(".", "/") + ".py"
        check(
            Path(mod.__file__).resolve() == self.root / n
            and digest((self.root / n).read_bytes()) == PINS["0.36.0"][n],
            "unexpected vLLM module: " + name,
        )
        self.targets.pop(name)(mod)
        if self.cfg["trace"]:
            print(f"DPA vLLM registered {name} pid={os.getpid()}", file=sys.stderr, flush=True)
        if not self.targets:
            sys.meta_path.remove(self)

    def application(self, mod):
        # The launcher may already hold a reference to build_app when
        # general plugins are loaded. This lookup occurs inside build_app.
        init = mod.init_entrypoints_middleware

        @functools.wraps(init)
        def middleware(args, app, *rest, **kwargs):
            result = init(args, app, *rest, **kwargs)
            app.add_middleware(Headers)
            return result

        mod.init_entrypoints_middleware = middleware

    def handler(self, cls, name):
        original = getattr(cls, name)
        registry = self

        @functools.wraps(original)
        async def handle(serving, request, raw_request=None, *args, **kwargs):
            if not all((registry.stage / n).is_file() for n in ("vllm-worker", "vllm-cache")):
                return serving.create_error_response("DPA worker not ready")
            extra = request.vllm_xargs or {}
            if KEY in extra or getattr(request, "use_beam_search", False):
                return serving.create_error_response("Reserved DPA argument or unsupported beam search")
            try:
                info = await asyncio.to_thread(registry.stage_selection, request.model_extra or {})
            except (ValueError, RuntimeError, OSError):
                return serving.create_error_response("Invalid or incompatible dpa_banks selection")
            clean = request.model_copy(update={"vllm_xargs": dict(extra, **{KEY: info})})
            if clean.model_extra is not None:
                clean.model_extra.pop("dpa_banks", None)
            if raw_request is not None:
                raw_request.scope[KEY] = info[0]
            return await original(serving, clean, raw_request, *args, **kwargs)

        setattr(cls, name, handle)

    def chat(self, mod):
        self.handler(mod.OpenAIServingChat, "create_chat_completion")

    def completion(self, mod):
        self.handler(mod.OpenAIServingCompletion, "create_completion")

    def responses(self, mod):
        self.handler(mod.OpenAIServingResponses, "create_responses")

    def cache(self, mod):
        original = mod.generate_block_hash_extra_keys

        @functools.wraps(original)
        def extra(request, start_token_idx, *args, **kwargs):
            keys, idx = original(request, start_token_idx, *args, **kwargs)
            if start_token_idx == 0:
                info = packet(self.cfg, request.sampling_params)
                if info and len(info) > 1:
                    # Preserve LoRA, multimodal and user cache_salt keys. The
                    # next block hashes already incorporate their parent hash.
                    keys = (*(keys or ()), ("dpa-ple-v1", info[0]))
            return keys, idx

        mod.generate_block_hash_extra_keys = extra
        (self.stage / "vllm-cache").touch()

    def runner(self, mod):
        cls = mod.GPUModelRunner
        registry = self
        load = cls.load_model
        add = cls.add_requests
        remove = cls._remove_request
        execute = cls.execute_model
        prepare = cls.prepare_inputs

        @functools.wraps(load)
        def load_model(runner, *args, **kwargs):
            result = load(runner, *args, **kwargs)
            runner._sekai_worker = Worker(registry, runner)
            return result

        @functools.wraps(add)
        def add_requests(runner, scheduler_output):
            result = add(runner, scheduler_output)
            for new in scheduler_output.scheduled_new_reqs:
                info = packet(registry.cfg, new.sampling_params)
                runner._sekai_worker.add(new.req_id, info)
                if registry.cfg["trace"] and info:
                    print(
                        f"DPA admitted: vllm domain={info[0][:16]} cached={new.num_computed_tokens}",
                        file=sys.stderr,
                        flush=True,
                    )
            return result

        @functools.wraps(remove)
        def remove_request(runner, req_id):
            result = remove(runner, req_id)
            runner._sekai_worker.remove(req_id)
            return result

        @functools.wraps(execute)
        def execute_model(runner, *args, **kwargs):
            with runner._sekai_worker.forward():
                return execute(runner, *args, **kwargs)

        @functools.wraps(prepare)
        def prepare_inputs(runner, scheduler_output, batch_req_state, batch_desc, num_active_loras):
            batch = prepare(runner, scheduler_output, batch_req_state, batch_desc, num_active_loras)
            runner._sekai_worker.select(batch, batch_desc)
            return batch

        cls.load_model = load_model
        cls.add_requests = add_requests
        cls._remove_request = remove_request
        cls.execute_model = execute_model
        cls.prepare_inputs = prepare_inputs


class Worker(Snapshots):
    def __init__(self, registry, runner):
        self.reg = registry
        self.cfg = registry.cfg
        self.live = {}
        self.stack = None
        conf = runner.vllm_config
        check(
            conf.compilation_config.mode.name == "NONE"
            and conf.parallel_config.world_size == 1
            and conf.parallel_config.data_parallel_size == 1
            and conf.speculative_config is None
            and conf.kv_transfer_config is None
            and conf.lora_config is None
            and conf.model_config.quantization is None
            and not conf.model_config.trust_remote_code
            and not conf.model_config.enable_prompt_embeds
            and not conf.model_config.skip_tokenizer_init
            and conf.load_config.load_format == "auto",
            "DPA requires single-rank vLLM without torch.compile, speculation or external KV",
        )
        check(
            Path(conf.model_config.model).resolve() == Path(self.cfg["model"])
            and type(runner.get_model()).__name__ == "Qwen4ExpForCausalLM",
            "unexpected vLLM model",
        )
        verify(self.cfg)
        self.overlay = local("_sekai_ple", "engine-adapters/serving/dpa_serving.py")
        (self.layer,) = (
            m for m in runner.get_model().modules() if type(m).__name__ == "Qwen4ExpPLELayer"
        )
        check(
            self.overlay._identify(self.layer) == "vllm.models.qwen4_exp.nvidia.ple_layer",
            "expected vLLM NVIDIA PLE module",
        )
        with self.snapshot([]) as snap:
            self.make(snap)
        self.graph = None
        if not conf.model_config.enforce_eager:
            from dpa_graph import GraphRows

            check(
                type(runner.model_state).__name__ == "Qwen4ExpModelState",
                "expected the vLLM Qwen4Exp PLE runner state",
            )
            self.graph = GraphRows(
                self.layer, runner.device, runner.max_num_reqs, self.cfg["identity"]["eos"]
            )
        (registry.stage / "vllm-worker").touch()
        print(f"DPA attached: vllm pid={os.getpid()}", file=sys.stderr, flush=True)

    def add(self, request_id, info):
        check(request_id not in self.live, "vLLM request already bound")
        if info is None or info == [self.reg.base_domain]:
            # Native requests need no row table or GPU-to-host metadata reads.
            self.live[request_id] = None
            return
        domain, *hashes = info
        snap = self.snapshot(hashes)
        try:
            check(domain == snap.domain, "vLLM snapshot mismatch")
            source = self.make(snap)
            if self.graph is not None:
                self.graph.bind(source)
            self.live[request_id] = source
        except BaseException:
            snap.close()
            raise

    def remove(self, request_id):
        source = self.live.pop(request_id, None)
        if source is not None:
            source._snapshot.close()

    @contextlib.contextmanager
    def forward(self):
        check(self.stack is None, "concurrent execution on one vLLM model")
        self.stats = None
        self.receipt = None
        self.dispatch = ""
        try:
            with contextlib.ExitStack() as stack:
                self.stack = stack
                yield
            if self.stats is not None:
                stats = self.stats
                if self.receipt is not None:
                    stats.hits = self.receipt[0]
                    self.dispatch += f" replay={self.receipt[1]}"
                marker = Path(os.environ["DPA_CONFIRM"])
                if self.cfg["trace"] or not marker.exists():
                    print(
                        f"DPA evaluated: vllm tokens={stats.tokens} hits={stats.hits} "
                        f"sequences={stats.requests} domains={self.domains}{self.dispatch}",
                        file=sys.stderr,
                        flush=True,
                    )
                if not marker.exists():
                    marker.touch(exist_ok=True)
        finally:
            self.stack = None

    def select(self, batch, desc):
        sources = [self.live[k] for k in batch.req_ids]
        check(
            len(sources) == batch.num_reqs and self.stack is not None and self.stats is None,
            "missing or ambiguous packed vLLM schedule",
        )
        if self.graph is not None:
            check(
                desc.num_ubatches == 1
                and not batch.num_draft_tokens
                and len(set(batch.req_ids)) == len(sources),
                "unsupported graph layout",
            )
            ends = batch.query_start_loc_np[1 : batch.num_reqs + 1].tolist()
            self.receipt = self.stack.enter_context(
                self.graph.schedule(sources, ends, int(batch.num_tokens))
            )
            self.domains = len({s.cache_key if s is not None else None for s in sources})
            self.stats = self.overlay.Step(tokens=batch.num_tokens, requests=batch.num_reqs)
            self.dispatch = f" mode={desc.cg_mode.name} padded={batch.num_tokens_after_padding}"
            return
        if all(x is None for x in sources):
            self.domains = 1

            def observed(module, args, output):
                self.stats = self.overlay.Step(tokens=batch.num_tokens, requests=batch.num_reqs)

            self.stack.callback(self.layer.register_forward_hook(observed).remove)
            return
        if None in sources:
            base = self.make(self.stack.enter_context(self.snapshot([])))
            sources = [s if s is not None else base for s in sources]
        keys = [s.cache_key for s in sources]
        self.domains = len(set(keys))
        self.stats = self.stack.enter_context(sources[0].step(cache_keys=keys, _packed=sources))


def register():
    global _registry
    if _registry is not None:
        return
    config = json.loads(Path(os.environ["DPA_EXTERNAL_CONFIG"]).read_text())
    check(config["engine"] == "vllm-serve", "wrong vLLM registration")
    _registry = Registry(config)


if __name__ == "__main__":
    try:
        if sys.argv[1] in ("--doctor", "--check"):
            requirements()
            local("_sekai_native", "plugin/dpa.py").Plugin(LIB)
            if sys.argv[1] == "--doctor":
                print(
                    json.dumps(
                        dict(
                            engine="vllm serve",
                            version="0.36.0",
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
        sys.exit("DPA: vLLM preflight failed: " + str(error))
