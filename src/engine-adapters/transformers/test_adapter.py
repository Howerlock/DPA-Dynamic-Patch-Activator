# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Offline CPU integration with real Transformers layers, tiny random weights."""
import hashlib
import json
import struct
import sys
import tempfile
from pathlib import Path

from dpa import Plugin
from dpa_transformers import attach, trainable, tokenwise
import transformers
import torch
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM,Qwen4ExpTextConfig

from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM,Qwen4MoeTextConfig

def model_fixture(model_type, config_type):
    torch.manual_seed(91)
    config = config_type(vocab_size=256, hidden_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=128, head_dim=16,
        linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2,
        moe_intermediate_size=32, shared_expert_intermediate_size=32, num_experts=4, num_experts_per_tok=2,
        layer_types=['linear_attention','indexed_attention'], hc_count=2, hc_lowrank=8,
        ple_layer_ids=[1], ple_embed_dim=2048, ngram_vocab_size_base=19, eos_token_id=255,
        indexer_n_heads=2,indexer_kv_heads=1,indexer_head_dim=16,indexer_budget=8,indexer_compress_ratio=2,
        rope_parameters={'rope_type':'default','rope_theta':10000.,'mrope_section':[3,3,2]},
        attn_implementation='eager', experts_implementation='eager',
        pad_token_id=254, bos_token_id=253)
    return model_type(config).eval().requires_grad_(False)


def fixture(root):
    identity = dict(model_sha256='01'*32, tokenizer_sha256='02'*32, ple_sha256='03'*32,
                    fingerprint=123, vocab=256, eos=255, entries={})
    for name, v in [('a', .5), ('b', -.5)]:
        wire = b'DPANB001' + struct.pack('<I', 1) + bytes([1])*32 + bytes([2])*32 + bytes([3])*32
        wire += struct.pack('<QIIIIQ', 123, 256, 255, 16, 128, 1)
        wire += struct.pack('<4I', 3, 8, 7, 6) + struct.pack('<f',v)[2:]*128
        (root/(name+'.dpa')).write_bytes(wire)
        identity['entries'][name] = hashlib.sha256(wire).hexdigest()
    return identity


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('unexpected success')


def check_sparse_head(model, identity, api):
    """An unchanged element of a hit head must keep its sign bit at inference."""
    layer = model.model.layers[0].ple.ple_embedding
    x = torch.tensor([[6, 7, 8]])
    offset = 3 * 128
    # Supply negative zeros before the DPA hook, without changing any model weights.
    hook = layer.register_forward_hook(lambda m, args, out: torch.full_like(out, -0.0))
    try:
        with trainable(model, [(3, 8, 7, 6)]) as fit:
            layer(x, cache=None)[0, 2, offset].backward()
            assert fit.delta.grad[0, 0] == 1 and fit.delta.grad.count_nonzero() == 1
            with torch.no_grad():
                fit.delta[0, 1] = .5
                wire = fit.export(identity, public_vocab=256)
        with tempfile.TemporaryDirectory() as folder, torch.no_grad():
            (Path(folder) / 'sparse.dpa').write_bytes(wire)
            manifest = dict(identity, entries={'sparse': hashlib.sha256(wire).hexdigest()})
            with api.prepare(folder, manifest, ['sparse']) as snap, attach(model, snap) as active:
                out = layer(x, cache=None)
                assert active.hits == 1 and out[0, 2, offset + 1] == .5
                assert out[0, 2, offset] == 0 and out[0, 2, offset].signbit()
    finally:
        hook.remove()


def check_half_boundary(model, identity, api):
    """65504 + 16 is finite in FP32 but overflows the destination FP16."""
    layer = model.model.layers[0].ple.ple_embedding
    x = torch.tensor([[6, 7, 8]], device=next(model.parameters()).device)
    def boundary(module, args, out):
        return torch.full_like(out, 65504, dtype=torch.float16)
    hook = layer.register_forward_hook(boundary)
    try:
        with tempfile.TemporaryDirectory() as folder, torch.no_grad():
            with trainable(model, [(3, 8, 7, 6)]) as fit:
                fit.delta[0, 0] = 16
                wire = fit.export(identity, public_vocab=256)
            (Path(folder) / 'large.dpa').write_bytes(wire)
            manifest = dict(identity, entries={'large': hashlib.sha256(wire).hexdigest()})
            with api.prepare(folder, manifest, ['large']) as snap, attach(model, snap):
                assert (layer(x[:, :2], cache=None) == 65504).all()
                try:
                    layer(x, cache=None)
                except ValueError as error:
                    assert "nonfinite corrected PLE" in str(error)
                else:
                    raise AssertionError("overflow escaped to downstream projections")
                reject(lambda: layer(x[:, :2], cache=None))
                reject(lambda: model(x[:, :2], use_cache=False))
            assert (layer(x, cache=None) == 65504).all()
    finally:
        hook.remove()


def check(model, a, b, cancel, api):
    check_sparse_head(model, a.identity, api)
    check_half_boundary(model, a.identity, api)
    x = torch.tensor([[6,7,8,9,10]])
    nohit = torch.tensor([[6,7,255,8,9]])
    def captured():
        saved = []
        layer = model.model.layers[0].ple.ple_embedding
        hook = layer.register_forward_hook(lambda m, a, out: saved.append(out.detach().clone()))
        try:
            output = score()
        finally:
            hook.remove()
        assert len(saved) == 1
        return output, saved[0]

    def score(ids=x):
        return model(ids,use_cache=False).logits
    with torch.no_grad():
        base, base_ple = captured()
        reference = torch.cat(list(tokenwise(model,x)),dim=1)
        nohit_base = score(nohit)
        base_cache = model(x[:,:2], use_cache=True).cache
        base_step = model(x[:,2:3],cache=base_cache,use_cache=True).logits
        cache_rejected = model(x[:,:2], use_cache=True).cache
        with attach(model,a) as aa:
            patched, patched_ple = captured()
            assert aa.hits == 1 and aa.staged_tokens == 5
            assert torch.equal(base_ple[:,:2],patched_ple[:,:2])
            assert not torch.equal(base_ple[:,2],patched_ple[:,2])
            assert torch.equal(base_ple[:,3:],patched_ple[:,3:])
            drift=float((base[:,:2]-patched[:,:2]).abs().max())
            assert not torch.equal(base[:,2],patched[:,2])
            assert torch.equal(nohit_base,score(nohit))
            assert aa.hits == 1
            reject(lambda:model(x[:,2:3],cache=cache_rejected,use_cache=True))
            reject(lambda:score(x.repeat(2,1)))
            reject(lambda:attach(model,b).__enter__())
            cache = model(x[:,:2],use_cache=True).cache
            patch_step = model(x[:,2:3],cache=cache,use_cache=True).logits
            assert not torch.equal(patch_step, base_step)
            torch.testing.assert_close(patch_step, patched[:,2:3], rtol=1e-4, atol=1e-5)
            assert aa.hits == 2
            streamed = torch.cat(list(tokenwise(model,x)),dim=1)
            assert torch.equal(reference[:,:2],streamed[:,:2])
            assert not torch.equal(reference[:,2],streamed[:,2])
            assert aa.hits == 3
            answer = model.generate(x,do_sample=False,max_new_tokens=3)
            assert answer.shape[-1] > x.shape[-1] and aa.hits >= 4
        reject(lambda:model(x[:,3:4],cache=cache,use_cache=True))
        assert torch.equal(base,score())
        with attach(model,b):
            reject(lambda:model(x[:,3:4],cache=cache,use_cache=True))
            other = score()
            assert not torch.equal(patched,other)
        with attach(model,cancel) as cc:
            assert torch.equal(base,score()) and cc.hits==0
        with attach(model,a):
            assert torch.equal(patched,score())
    keys = [(3,8,7,6),(4,25,24,23)]
    reject(lambda:trainable(model,keys*2))
    reject(lambda:trainable(model,[(16,8,7,6)]))
    with trainable(model, keys) as fit:
        assert not fit.positive_loss(nohit[0].tolist(),3).requires_grad
        assert torch.equal(score(),base)
        with torch.no_grad():
            fit.delta[0].fill_(.5)
            assert torch.equal(score(),patched)
            fit.delta.zero_()
        reject(lambda:fit.positive_loss([6,7,8],3))
        loss = fit.positive_loss(x[0].tolist(),3)
        loss.backward()
        grad=fit.delta.grad
        assert torch.isfinite(grad).all() and grad[0].norm()>0 and grad[1].norm()==0
        assert all(p.grad is None for p in model.parameters())
        assert torch.equal(score(),base)
        reject(lambda:fit.export(a.identity, public_vocab=256))
        with torch.no_grad():
            fit.delta.sub_(grad, alpha=.01)
            adapted = score()
            assert not torch.equal(adapted, base)
            reject(lambda:fit.export(dict(a.identity, vocab=123), public_vocab=256))
            reject(lambda:fit.export(dict(a.identity, ple_sha256='bad'), public_vocab=256))
            reject(lambda:fit.export(a.identity, public_vocab=255))
            exported = fit.export(a.identity, public_vocab=256)
            assert len(exported) == 140 + 16 + 2 * 128
            for invalid in (float('nan'), 17.0):
                fit.delta[1,0] = invalid
                reject(lambda:fit.export(a.identity, public_vocab=256))
            fit.delta[1,0] = 0
    with tempfile.TemporaryDirectory() as folder, torch.no_grad():
        path = Path(folder)
        (path/'toy.dpa').write_bytes(exported)
        manifest = dict(a.identity, entries={'toy': hashlib.sha256(exported).hexdigest()})
        with api.prepare(path, manifest, ['toy']) as snap, attach(model,snap) as restored:
            assert torch.equal(adapted,score()) and restored.hits == 1
    assert torch.equal(score(),base)
    # Separate BF16 precision diagnostic. Never conflate with routed FP32.
    model.bfloat16()
    with torch.no_grad():
        base_bf16 = score()
        with attach(model,a):
            patched_bf16 = score()
    assert torch.equal(base_bf16[:,:2],patched_bf16[:,:2])
    assert not torch.equal(base_bf16[:,2],patched_bf16[:,2])
    return dict(model=type(model).__name__,parameters=sum(p.numel() for p in model.parameters()),
                logits=list(base.shape),ple_prefix_exact=2,tokenwise_prefix_exact=2,
                bf16_batch_prefix_exact=2,fp32_batch_prefix_max_abs=drift,
                fp32_batch_strict_gate='PASS' if drift==0 else 'FAIL',active_token_max_delta=float(
                    (base[:,2]-patched[:,2]).abs().max()),decode_max_delta=float((base_step-patch_step).abs().max()),
                cached_vs_full_max_abs=float((patch_step-patched[:,2:3]).abs().max()),
                generated_tokens=answer.shape[-1]-x.shape[-1],cache_isolation=True,zero_sum_exact=True,
                aba_exact=True,positive_loss=float(loss.detach()),gradient_norm=float(grad[0].norm()),
                inactive_gradient_zero=True,frozen_weights=True,export_reload_exact=True,
                export_bytes=len(exported),export_sha256=hashlib.sha256(exported).hexdigest())


def main():
    if not __debug__:
        raise RuntimeError('assertions required')
    torch.set_num_threads(1)
    api=Plugin(sys.argv[1])
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        manifest=fixture(root)
        def lease(*names):
            return api.prepare(root,manifest,names)
        with lease('a') as a,lease('b') as b,lease('a','b') as zero:
            result=[check(model_fixture(model,config),a,b,zero,api) for model,config in (
                (Qwen4MoeForCausalLM,Qwen4MoeTextConfig), (Qwen4ExpForCausalLM,Qwen4ExpTextConfig))]
    print(json.dumps(dict(torch=torch.__version__,transformers=transformers.__version__,
        scope='tiny random CPU models, synthetic bank, no production weights',results=result),indent=2))


if __name__=='__main__':
    main()
