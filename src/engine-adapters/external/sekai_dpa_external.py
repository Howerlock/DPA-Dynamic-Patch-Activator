# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Opt-in PyTorch discovery in the selected application's process only."""
from contextlib import ExitStack
from pathlib import Path
import atexit
import json
import os
import sys
import threading

_watch = None


def require(ok, why):
    if not ok:
        raise RuntimeError("DPA external: " + why)


def register():
    """PyTorch extension entry point. There is no model loader here."""
    global _watch
    if _watch is not None or "DPA_EXTERNAL_CONFIG" not in os.environ:
        return
    import torch
    cfg = json.loads(Path(os.environ["DPA_EXTERNAL_CONFIG"]).read_text())
    if cfg["engine"] == "transformers-tp":
        from dpa_hf_tp import install
        _watch = install(torch, cfg)
        return
    if cfg["engine"] == "transformers-serve":
        from dpa_hf_serve import ServingImports
        _watch = ServingImports(cfg)
        return
    lifetime = ExitStack()
    atexit.register(lifetime.close)
    owner = None
    failed = False
    first = True
    guard = threading.Lock()

    def report(engine, tokens, hits):
        nonlocal first
        require(tokens > 0, "model bypassed its PLE layer")
        if first or hits or cfg["trace"]:
            print(f"DPA evaluated: engine={engine} tokens={tokens} hits={hits}", file=sys.stderr, flush=True)
        if first:
            Path(os.environ["DPA_CONFIRM"]).touch(exist_ok=True)
            first = False

    def attach_hf(model, snapshot, cp):
        from dpa_transformers import attach
        session = lifetime.enter_context(attach(model, snapshot))
        counts = [0,0]
        def done(module,args,output):
            nonlocal failed
            failed = True
            require(output is not None, "failed Transformers forward")
            cp.verify()
            report("transformers", session.staged_tokens-counts[0], session.hits-counts[1])
            counts[:] = session.staged_tokens,session.hits
            failed = False
        lifetime.callback(model.register_forward_hook(done, always_call=True).remove)

    bound = {}
    def register_layer(parent, name, layer):
        if (type(layer).__name__=="Qwen4ExpPLELayer" and
                type(layer).__module__.startswith(("vllm.", "sglang.")) and layer not in bound):
            def enter(module, args, kwargs):
                require(bound[module] is not None, "worker bypassed binding")
                bound[module](module, args, kwargs)
            bound[layer] = None
            lifetime.callback(layer.register_forward_pre_hook(enter, with_kwargs=True).remove)

    def attach_ple(layer, snapshot, cp, engine):
        from dpa_serving import ServingOverlay
        overlay = ServingOverlay(layer, snapshot, vocab=cp.vocab)
        overlay._claim()
        lifetime.callback(overlay._release)
        def before(module, args, kwargs):
            nonlocal failed
            require(not failed, "previous PLE call failed or overlapped")
            failed = True
            cp.verify()
            values = overlay._signature.bind(*args, **kwargs).args
            size = (len(values[2].lengths) if overlay._sg else values[2].numel()-1)
            step = overlay.step(cache_keys=[overlay.cache_key]*size, _entered=(args,kwargs))
            stats = step.__enter__()
            def after(module, args, output):
                nonlocal failed
                handle.remove()
                step.__exit__(None,None,None)
                require(output is not None, "failed PLE forward")
                report(engine,stats.tokens,stats.hits)
                failed = False
            try:
                handle=layer.register_forward_hook(after,always_call=True)
            except BaseException:
                step.__exit__(*sys.exc_info())
                raise
        require(layer in bound, "expected a registered PLE submodule")
        bound[layer] = before

    def discover(module, args):
        nonlocal owner, failed
        name = type(module).__name__
        origin = type(module).__module__
        if name in ("Qwen4MoeForCausalLM","Qwen4ExpForCausalLM") and origin.startswith("transformers.models.qwen4"):
            engine="transformers"
        elif name=="Qwen4ExpPLELayer" and origin.startswith(("vllm.","sglang.")):
            engine=origin.split(".")[0]
        else:
            return
        require(guard.acquire(blocking=False),"simultaneous initialization")
        try:
            require(not failed,"failed worker, restart with a fresh cache")
            require(cfg["engine"] in ("auto",engine),"unexpected engine")
            if owner is not None:
                require(owner==(os.getpid(),threading.get_ident(),module),"one dedicated model and host thread required")
                return
            failed=True
            owner=(os.getpid(),threading.get_ident(),module)
            root=Path(__file__).resolve().parents[3]
            src=root/"src"
            modules=[src/"plugin",src/"training/adapters",src/"engine-adapters/transformers",
                     src/"engine-adapters/serving"]
            sys.path[:0]=list(map(str,modules))
            from dpa_hf import inspect_checkpoint,open_banks
            model=cfg["model"]
            if engine=="transformers":
                require((getattr(module,"tp_size",None) or 1)==1,"use the torchrun adapter for TP")
                actual=getattr(module.config,"_name_or_path","") or getattr(module,"name_or_path","")
                require(actual and Path(actual).is_dir(),"load a local HF checkpoint with from_pretrained")
                require(not model or Path(actual).resolve()==Path(model),"wrong application checkpoint")
                model=actual
            require(model,"use --model with the exact local worker checkpoint")
            cp=inspect_checkpoint(model,max_weight_gib=cfg["limit"])
            snapshot=lifetime.enter_context(open_banks(cp,cfg["banks"],library=root/"lib/libdpa_plugin.so.1"))
            if engine=="transformers":
                attach_hf(module,snapshot,cp)
            else:
                attach_ple(module,snapshot,cp,engine)
            print(f"DPA attached: {engine}, domain {snapshot.domain[:16]}",file=sys.stderr,flush=True)
            failed=False
        finally:
            guard.release()

    # Observe the host's first model call. Registration never edits packages,
    # redefines forward methods, changes weights or creates a second model.
    lifetime.callback(torch.nn.modules.module.register_module_module_registration_hook(register_layer).remove)
    _watch=torch.nn.modules.module.register_module_forward_pre_hook(discover)
    lifetime.callback(_watch.remove)
