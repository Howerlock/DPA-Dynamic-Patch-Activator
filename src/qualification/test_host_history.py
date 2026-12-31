# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Exercise history across a prefill split and across the first sampled token."""
from contextlib import contextmanager
from pathlib import Path
import json,os,secrets,socket,subprocess,sys,tempfile,time,urllib.request

@contextmanager
def host(name,bank=None):
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        root="http://127.0.0.1:"+str(s.getsockname()[1])
    key=secrets.token_hex()
    open_url=urllib.request.build_opener(urllib.request.ProxyHandler({})).open
    def call(path, body=None):
        req=urllib.request.Request(root+path, data=json.dumps(body).encode() if body else None,
            headers={"Authorization":"Bearer "+key, "Content-Type":"application/json"})
        with open_url(req,timeout=90) as r:return json.load(r)
    def score(ids):
        reply=call("/completion",dict(prompt=ids,n_predict=2,n_probs=5,temperature=0,seed=37,
                                      cache_prompt=False))
        assert reply["tokens_evaluated"]==len(ids)
        rows=[[(p["id"],p["logprob"]) for p in step["top_logprobs"]]
              for step in reply["completion_probabilities"]]
        assert len(rows)==2
        return rows
    # Fixed split fixture only. The API gate also exercises native checkpoints.
    cmd=[server,"-m",model,"--host","127.0.0.1","--port",root.split(":")[-1],"--no-ui",
         "-c","512","-t","12","-ngl","0","--api-key",key,"--batch-size","96","--ubatch-size","32","--ctx-checkpoints","0","--parallel","1"]
    if bank:
        cmd=[kit/"dpa","attach","--trace","--bank",bank,"--",*cmd]
    log=tmp/(name+".log")
    with log.open("w") as f:
        proc=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=f)
        try:
            deadline=time.monotonic()+150
            while proc.poll() is None and time.monotonic()<deadline:
                try:
                    if call("/health").get("status")=="ok":break
                except OSError:pass
                time.sleep(.4)
            else:raise RuntimeError("failed to start stock llama-server")
            yield score
        except BaseException:
            print(log.read_text(errors="replace")[-1300:].replace(key,"<private>"),file=sys.stderr)
            raise
        finally:
            if proc.poll() is None:proc.terminate()
            try:proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
    assert proc.returncode==0
    if bank:
        trace=log.read_text(errors="replace")
        pos=32 if name=="boundary" else 2
        assert f"DPA evaluated: pos={pos} tokens=1 hits=16 projections=2" in trace,trace[-800:]

if __name__=="__main__":
    if not __debug__:raise RuntimeError("requires assertions")
    kit,server,model=[Path(s).resolve(strict=True) for s in sys.argv[1:]]
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    sys.path.insert(0,str(kit/"src/engine-adapters/llama.cpp/runtime"))
    from gguf_identity import inspect
    from extended import artifact
    ident=inspect(model)
    with tempfile.TemporaryDirectory() as d:
        tmp=Path(d)
        bank=tmp/"temporary.dpa"
        full=[42]*30+[6,7,8]
        with host("base") as score:
            before=score(full)
            short=score([6,7])
            control=score([6,7,9])
        bank.write_bytes(artifact(ident,[6,7,8],.25))
        with host("boundary",bank) as score:
            after=score(full)
            assert before[0]!=after[0] and score([6,7,9])==control and score(full)==after
        sampled=short[0][0][0]
        bank.write_bytes(artifact(ident,[6,7,sampled],.25))
        with host("decode",bank) as score:
            decode=score([6,7])
            assert short[0]==decode[0] and short[1]!=decode[1]
        print(json.dumps(dict(result="PASS",split=32,repeated=True,miss_exact=True,
              generated_token=sampled,first_step_exact=True,second_step_affected=True)))
