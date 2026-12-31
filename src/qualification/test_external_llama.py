# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Offline integration gate for an existing stock llama-server and local reference GGUF."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

def trial(name,banks,work):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    token=secrets.token_hex()
    engine=[args.server,"-m",args.model,"--host","127.0.0.1","--port",str(port),
            "--no-ui","-lv","4","-c","512","-t","12","-ngl",str(args.gpu_layers),"--api-key",token]
    if args.gpu_layers:
        engine+=["--cpu-moe","-ot",r"^per_layer_token_embd\.weight$=CPU","--no-op-offload"]
    command=[kit/"dpa","attach","--trace"]
    for b in banks:
        command+=["--bank",b]
    if name=="active":
        link=work/"my own server"
        subprocess.run([kit/"dpa","link",args.server,"--trace","--bank",banks[0],
                        "--model",args.model,"-o",link],check=True)
        command=[link,*engine[1:]]
    elif banks:
        command+=[ "--",*engine]
    else:
        command=engine
    base="http://127.0.0.1:"+str(port)
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def request(endpoint,body=None):
        req=urllib.request.Request(base+endpoint,headers={"Authorization":"Bearer "+token,
                    "Content-Type":"application/json"},data=json.dumps(body).encode() if body else None)
        with opener.open(req,timeout=150) as response:
            return json.load(response)
    def score(ids):
        reply=request("/completion",dict(prompt=ids,n_predict=2,n_probs=5,temperature=0,seed=37,cache_prompt=False))
        assert reply["tokens_evaluated"]==len(ids)
        data=reply["completion_probabilities"]
        return [[(p["id"],p["logprob"]) for p in row["top_logprobs"]] for row in data]
    path=work/(name+".log")
    with path.open("w") as log:
        child=subprocess.Popen(command,stdout=log,stderr=log,stdin=subprocess.DEVNULL)
        try:
            end=time.monotonic()+160
            while child.poll() is None and time.monotonic()<end:
                try:
                    if request("/health").get("status")=="ok":break
                except OSError:
                    pass
                time.sleep(.4)
            else:
                raise RuntimeError("external server not ready")
            positive=score([6,7,8])
            control=score([6,7,9])
            if name=="active":
                assert positive==score([6,7,8])
                v1=request("/v1/chat/completions",dict(model="local",messages=[
                    dict(role="user",content="Проверка.")],temperature=0.3,max_tokens=2))
                assert v1.get("choices")
        except BaseException:
            print(path.read_text(errors="replace")[-2400:].replace(token,"<private>"),file=sys.stderr)
            raise
        finally:
            if child.poll() is None:child.terminate()
            try:child.wait(timeout=35)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
                raise
    trace=path.read_text(errors="replace")
    if banks:
        assert "DPA attached:" in trace and "DPA evaluated:" in trace
        assert "no verified PLE" not in trace and "Discarding this worker" not in trace
        assert ("hits=16 projections=2" in trace)==(name=="active")
    else:
        assert "DPA attached:" not in trace
    if args.gpu_layers:
        print([s.strip() for s in trace.splitlines() if "offloaded " in s or "CUDA0 model buffer" in s][:3],flush=True)
        assert "CUDA0" in trace and "offloaded 42/42" in trace, trace[-500:]
    print(name,"token",positive[0][0],"control",control[0][0],"exit",child.returncode,flush=True)
    return positive,control

if __name__=="__main__":
    if not __debug__:raise RuntimeError("requires assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kit",type=Path)
    p.add_argument("server",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("--gpu-layers",type=int,default=0)
    args=p.parse_args()
    if args.gpu_layers:
        assert os.environ.get("CUDA_VISIBLE_DEVICES","").startswith("GPU-")
    else:
        os.environ["CUDA_VISIBLE_DEVICES"]=""
    kit=args.kit.resolve(strict=True)
    sys.path.insert(0,str(kit/"src/engine-adapters/llama.cpp/runtime"))
    from gguf_identity import inspect
    from extended import artifact
    identity=inspect(args.model)
    def stamp():
        return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in args.server.parent.iterdir()
                if p.is_file() and not p.is_symlink()}
    before=stamp()
    with tempfile.TemporaryDirectory(prefix="DPA внешний ") as folder:
        work=Path(folder)
        a,b=work/"a.dpa",work/"b.dpa"
        a.write_bytes(artifact(identity,[6,7,8],.25))
        b.write_bytes(artifact(identity,[6,7,8],-.25))
        plain,miss=trial("base",[],work)
        active,other=trial("active",[a],work)
        cancelled,control=trial("cancelled",[b,a],work)
        assert plain==cancelled and active[0]!=plain[0] and control==other==miss
        assert before==stamp()
        print(json.dumps(dict(engine="stock llama-server",result="PASS",gpu_layers=args.gpu_layers,
               base=plain[0][0],active=active[0][0],restored=cancelled[0][0],miss_exact=True,
               host_files_unchanged=True,chat_endpoint=True,repeated_request=True)))
