# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Local dedicated application tests. The child HF program has no DPA imports."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

APP = '''import hashlib, json, sys, torch, transformers
kind, directory, device=sys.argv[1:]
cls=getattr(transformers,kind)
model=cls.from_pretrained(directory,local_files_only=True,use_safetensors=True,
    dtype="auto",attn_implementation="eager",experts_implementation="eager").to(device).eval()
def signature(x):
    return hashlib.sha256(x.detach().cpu().float().contiguous().numpy().tobytes()).hexdigest()
with torch.inference_mode():
    prompt=torch.tensor([[6,7,8]],device=device)
    other=torch.tensor([[6,7,9]],device=device)
    first=model(prompt,use_cache=False).logits
    miss=model(other,use_cache=False).logits
    start=model(prompt[:,:2],use_cache=True)
    tail=model(prompt[:,2:],cache=start.cache,use_cache=True).logits
    answer=model.generate(prompt,do_sample=False,max_new_tokens=2)
    print(json.dumps([signature(t) for t in (start.logits,first[:,-1:],miss,tail)]+[answer.tolist(),first[:,:2].float().cpu().flatten().tolist()]))
'''

def run(args,expected=True):
    env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
             HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false",PYTHONDONTWRITEBYTECODE="1")
    p=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env,
                     cwd=tmp,encoding="utf-8",timeout=240)
    if expected!=(p.returncode==0):
        print(p.stderr[-2300:],file=sys.stderr)
        raise AssertionError((p.returncode,expected))
    return p

def switch(*banks):
    return [kit/"dpa","attach","--trace",*[y for b in banks for y in ("--bank",b)],"--"]

def exercise(kind,config,device):
    from test_adapter import model_fixture
    from tokenizers import Tokenizer,models,pre_tokenizers
    from dpa_hf import inspect_checkpoint
    from extended import artifact
    directory=tmp/kind.__name__
    model_fixture(kind,config).save_pretrained(directory)
    tok=Tokenizer(models.WordLevel({f"word{i}":i for i in range(256)},unk_token="word0"))
    tok.pre_tokenizer=pre_tokenizers.Whitespace()
    tok.save(str(directory/"tokenizer.json"))
    ident=inspect_checkpoint(directory).identity
    a,b,bad=[tmp/f"{name}.dpa" for name in ("pulse","neg","wrong")]
    a.write_bytes(artifact(ident,[6,7,8],.25))
    b.write_bytes(artifact(ident,[6,7,8],-.25))
    bad.write_bytes(artifact(dict(ident,fingerprint=ident["fingerprint"]^1),[6,7,8],.25))
    app=tmp/"existing app.py"
    app.write_text("#!"+sys.executable+"\n"+APP)
    app.chmod(0o700)
    def stamp():
        return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [*directory.iterdir(),app]}
    before=stamp()
    host=[app,kind.__name__,directory,device]
    if "Moe" in kind.__name__:host.insert(0,sys.executable)
    base=run(host)
    launcher=tmp/(kind.__name__+"-dpa")
    run([kit/"dpa","link",host[0],"--bank",a,"--trace","-o",launcher])
    active=run([launcher,*host[1:]])
    restore=run([*switch(a,b),*host])
    again=run(host)
    assert all("DPA " not in p.stderr for p in (base,again))
    assert active.stderr.count("hits=16")>=3 and "hits=16" not in restore.stderr,active.stderr[-800:]
    assert base.stdout==again.stdout==restore.stdout
    x,y=map(lambda p:json.loads(p.stdout),(base,active))
    assert x[0]==y[0] and x[1]!=y[1] and x[2]==y[2] and x[3]!=y[3],(x,y)
    # A causal prefix computed on its own must be exact. In a single batched
    # forward, host FP32 kernels can round differently when later rows change.
    import torch
    before_prefix,after_prefix=torch.tensor(x[5]),torch.tensor(y[5])
    drift=float((before_prefix-after_prefix).abs().max())
    print("batched prefix max abs",drift,flush=True)
    torch.testing.assert_close(before_prefix,after_prefix,rtol=1e-4,atol=1e-5)
    assert stamp()==before
    wrong=run([*switch(bad),*host],False)
    assert "DPA evaluated:" not in wrong.stderr and not wrong.stdout,wrong.stderr[-300:]
    print(json.dumps(dict(engine=kind.__name__,device=device,app_unchanged=True,model_unchanged=True,
          baseline=x[1],active=y[1],cached_prefix_exact=True,batched_prefix_max_abs=drift,miss_exact=True,cached_hit=True,
          rejected_identity=True,restored=True,result="PASS")),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("kit",type=Path)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--kind",choices=("exp","moe","both"),default="both")
    opts=p.parse_args()
    if not __debug__:raise RuntimeError("assertions required")
    if opts.device=="cuda":assert os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-")
    else:os.environ["CUDA_VISIBLE_DEVICES"]=""
    kit=opts.kit.resolve()
    sys.path[:0]=[str(kit/"src"/x) for x in ("plugin","training/adapters","engine-adapters/transformers","engine-adapters/llama.cpp/runtime")]
    from test_adapter import (Qwen4ExpForCausalLM,Qwen4ExpTextConfig,Qwen4MoeForCausalLM,Qwen4MoeTextConfig)
    with tempfile.TemporaryDirectory(prefix="DPA пользователь ") as folder:
        tmp=Path(folder)
        if opts.kind!="moe":exercise(Qwen4ExpForCausalLM,Qwen4ExpTextConfig,opts.device)
        if opts.kind!="exp":exercise(Qwen4MoeForCausalLM,Qwen4MoeTextConfig,opts.device)
