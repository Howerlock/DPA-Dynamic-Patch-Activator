# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Exercise per-request selection through the real server, with only one model load."""
import argparse
import concurrent.futures
import json
import os
import re
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

def open_request(endpoint,body=None,auth=True):
    headers={"Content-Type":"application/json"}
    if auth:headers["Authorization"]="Bearer "+token
    req=urllib.request.Request(base+endpoint,data=None if body is None else json.dumps(body).encode(),
                               headers=headers)
    return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=90)

def fetch(url,body=None):
    with open_request(url,body) as r:
        return json.load(r),r.headers.get("X-DPA-Domain")

def rejected(url,body,code,auth=True):
    try:
        with open_request(url,body,auth):raise AssertionError("unexpected success")
    except urllib.error.HTTPError as exc:
        assert exc.code==code,(code,exc.code,exc.read(300))
        exc.close()

def raw_body(names,count=2):
    body=dict(prompt=[6,7,8],temperature=0,n_predict=count,n_probs=5,seed=37)
    if names is not None:body["dpa_banks"]=names
    return body

def score(names):
    reply,domain=fetch("/completion",raw_body(names))
    assert domain and len(domain)==64
    return [[(p["id"],p["logprob"]) for p in r["top_logprobs"]]
            for r in reply["completion_probabilities"]],domain

def chat_score(names):
    body=dict(chat,max_tokens=2,temperature=0,seed=37,logprobs=True,top_logprobs=5,dpa_banks=names)
    reply,domain=fetch("/v1/chat/completions",body)
    return reply["choices"][0]["logprobs"],domain

def replace(name,raw):
    temp=catalog/"next"
    temp.write_bytes(raw)
    temp.replace(catalog/(name+".dpa"))

def stream(names,update=None,abort=False):
    rows=[]
    with open_request("/completion",dict(raw_body(names,12),stream=True)) as r:
        domain=r.headers.get("X-DPA-Domain")
        assert domain
        for line in r:
            if not line.startswith(b"data: ") or line.rstrip()==b"data: [DONE]":continue
            obj=json.loads(line[6:])
            if obj.get("stop"):break
            rows.append(obj["content"])
            if len(rows)==1 and update:update()
            if abort and len(rows)==2:break
    assert len(rows)>=2
    return rows,domain

def parallel(lookup):
    from threading import Barrier
    # Shape matters even in the unmodified host. Compare two steps of top-5
    # logprobs to three identical inputs using one selection at a time.
    def run(names,slot=None):
        body=dict(raw_body(names),cache_prompt=False)
        if slot is None:body["prompt"]=[body["prompt"]]*3
        else:body["id_slot"]=slot
        result,domain=fetch("/completion",body)
        items=result if isinstance(result,list) else [result]
        return {item["id_slot"]:([[(p["id"],p["logprob"]) for p in row["top_logprobs"]]
                 for row in item["completion_probabilities"]],domain) for item in items}
    refs={}
    for name in lookup:
        refs[name]=run([name] if name else [])
        assert len(refs[name])==3
        if not opts.custom:
            # Other slots can service the three equal-control sequences in
            # automatic mode. All three must give the exact same distribution.
            first=next(iter(refs[name].values()))
            assert all(row==first for row in refs[name].values())
            refs[name]=dict.fromkeys(range(3),first)
        assert set(refs[name])=={0,1,2}
        assert all(d==lookup[name][1] for _,d in refs[name].values())
    assert len({repr(refs[n][0][0]) for n in refs})==3
    slots=int(re.search(r"\bn_seq_max\s*=\s*(\d+)",path.read_text(errors="replace")).group(1))
    assert 3<=slots<=16,("qualification fixture needs 3-16 slots",slots)
    watching=f"pos=0 tokens={3*slots} hits=0 projections=2 slots={slots}".encode()
    matched=0
    # The scheduler can split arrivals. Only compare equal physical shapes,
    # but validate domain and slot even when arrivals were split.
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for rotation in range(3):
            sequence=list(lookup)
            sequence=sequence[rotation:]+sequence[:rotation]
            for attempt in range(3):
                barrier=Barrier(3,timeout=15)
                def query(i):
                    barrier.wait()
                    return run([sequence[i]] if sequence[i] else [],i)
                start=path.stat().st_size
                # Fill the test slots briefly so the next native tasks can
                # be picked up on the same scheduler tick, without a test hook.
                blocker=pool.submit(fetch,"/completion",dict(raw_body([],2),cache_prompt=False,prompt=[[42]*3]*slots))
                deadline=time.monotonic()+5
                with path.open("rb") as f:
                    f.seek(start)
                    while watching not in f.read():
                        if blocker.done() or time.monotonic()>=deadline:break
                        time.sleep(.003)
                rows=list(pool.map(query,range(3)))
                blocker.result()
                with path.open("rb") as f:
                    f.seek(start)
                    trace=f.read()
                for i,row in enumerate(rows):
                    assert set(row)=={i} and row[i][1]==lookup[sequence[i]][1]
                if (b"pos=0 tokens=9 hits=32 projections=2 slots=3 domains=3" in trace and
                    b"pos=3 tokens=3 hits=0 projections=2 slots=3 domains=3" in trace):
                    for i,row in enumerate(rows):
                        expected=refs[sequence[i]][i]
                        assert row[i]==expected,(i,sequence[i],row[i],expected)
                    matched+=1
                    break
            else:raise AssertionError([line[-100:] for line in trace.splitlines() if b"DPA evaluated:" in line])
    print("mixed three-domain prefill + decode, exact matched-shape top-5:",matched,flush=True)
    return matched

def reuse(da,db,zero):
    def get(names,domain,cache=True):
        reply,actual=fetch("/completion",dict(raw_body(names),id_slot=0,cache_prompt=cache,
                                            prompt=[6,7,8,9,10,11],temperature=.3,seed=103))
        assert actual==domain and reply["id_slot"]==0
        assert abs(reply["generation_settings"]["temperature"]-.3)<1e-6
        return reply["timings"]["cache_n"],reply["completion_probabilities"]
    first=get(["A"],da,False)
    same=get(["A"],da)
    assert first[0]==0 and same[0]>0,(first[0],same[0])
    assert get(["A"],da,False)[0]==0
    assert get(["B"],db)[0]==0
    assert get([],zero)[0]==0
    again=get(["A"],da)
    assert again[0]==0 and again[1]==first[1]
    print("native prefix reuse within A only:",same[0],flush=True)
    return same[0]

def test():
    a=artifact(identity,[6,7,8],.25)
    b=artifact(identity,[6,7,8],-.25)
    base_score,zero=score([])
    default=score(None)
    if opts.default:
        assert default[0]!=base_score and default==score(["primary"])
    else:
        assert default==(base_score,zero)
    rejected("/completion",raw_body(["missing"]),401,False)
    rejected("/completion",raw_body(["A"]),400)
    replace("A",a)
    replace("B",b)
    one,da=score(["A"])
    two,db=score(["B"])
    assert one!=base_score and two!=one and two!=base_score and len({da,db,zero})==3
    assert score(["A"])==(one,da)
    assert score(["A","B"])[0]==base_score and score(["B","A"])==score(["A","B"])
    assert score([])==(base_score,zero)
    print("raw A B A, base and compensation PASS",flush=True)
    template=fetch("/apply-template",chat)[0]["prompt"]
    ids=fetch("/tokenize",dict(content=template,parse_special=True))[0]["tokens"]
    assert len(ids)>3
    replace("C",artifact(identity,ids[-3:],.5))
    c0,d0=chat_score([])
    c1,d1=chat_score(["C"])
    assert c0!=c1 and d0==zero and d1!=zero and chat_score([])==(c0,zero)
    print("chat endpoint PASS",flush=True)
    replace("wrong",artifact(dict(identity,fingerprint=identity["fingerprint"]^1),[6,7,8],.25))
    replace("bad",b"bad")
    replace("clone",a)
    (catalog/"symlink.dpa").symlink_to(catalog/"A.dpa")
    for x in (["missing"],["A","A"],["A","clone"],["bad"],["wrong"],["symlink"],"A",["../A"],[5],[],["A"]*21):
        bad=raw_body(x)
        if x==[]:bad["dpa_banks"]=None
        rejected("/v1/chat/completions",dict(chat,dpa_banks=bad["dpa_banks"]),400)
    probe=stream(["A"])
    assert probe[1]==da and stream(["A"],update=lambda:replace("A",b))==probe
    assert score(["A"])==(two,db)
    replace("A",a)
    assert stream(["B"],abort=True)[1]==db and score(["A"])==(one,da)
    print("stream update and cancellation PASS",flush=True)
    lookup={"A":(one,da),"B":(two,db),None:(base_score,zero)}
    reused=reuse(da,db,zero)
    rotations=parallel(lookup)
    (catalog/"A.dpa").unlink()
    rejected("/completion",raw_body(["A"]),400)
    assert score(None)==default
    return dict(with_default=opts.default,result="PASS",device="cuda" if opts.cuda else "cpu",base=base_score[0][0][0],
                A=one[0][0][0],B=two[0][0][0],aba_exact=True,combined_exact=True,chat_hit=True,
                invalid_rejected=True,auth=True,stream_replaced=True,abort_recovered=True,
                matched_rotations=rotations,cache_n=reused,argv_exact=True,hot_add=True,hot_remove=True)

if __name__=="__main__":
    if not __debug__:raise RuntimeError("requires assertions")
    parser=argparse.ArgumentParser()
    for key in ("kit","engine","model"):parser.add_argument(key,type=Path)
    parser.add_argument("--cuda",action="store_true")
    parser.add_argument("--default",action="store_true")
    parser.add_argument("--custom",action="store_true")
    opts=parser.parse_args()
    if opts.cuda:assert os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-")
    else:os.environ["CUDA_VISIBLE_DEVICES"]=""
    kit,server,model=(x.resolve(strict=True) for x in (opts.kit,opts.engine,opts.model))
    sys.path.insert(0,str(kit/"src/engine-adapters/llama.cpp/runtime"))
    from gguf_identity import inspect
    from extended import artifact
    identity=inspect(model)
    chat=dict(model="local",messages=[dict(role="user",content="Проверка.")])
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    base="http://127.0.0.1:"+str(port)
    token=secrets.token_hex()
    with tempfile.TemporaryDirectory(prefix="DPA API пользователь ") as directory:
        work=Path(directory)
        catalog=work/"banks"
        catalog.mkdir()
        path=work/"private.log"
        launcher=work/"my-server"
        pinned=[]
        if opts.default:
            primary=work/"primary.dpa"
            primary.write_bytes(artifact(identity,[6,7,8],.125))
            pinned=["--bank",primary]
        subprocess.run([kit/"dpa","link",server,"--banks",catalog,*pinned,"-o",launcher,"--trace"],check=True)
        cmd=[launcher,"-m",model,"--host","127.0.0.1","--port",str(port),"--api-key",token,
             "-t","12","-c","512","-ngl","42" if opts.cuda else "0","-lv","4"]
        if opts.cuda:cmd+=["--cpu-moe","-ot",r"^per_layer_token_embd\.weight$=CPU","--no-op-offload"]
        if opts.custom:
            # Settings deliberately supplied by the test user, including a
            # model selected via the environment and unequal batch sizes.
            os.environ["LLAMA_ARG_MODEL"]=str(model)
            os.environ["LLAMA_ARG_THREADS"]="12"
            del cmd[1:3]
            cmd+=["--parallel","3","--batch-size","96","--ubatch-size","32",
                  "--ctx-checkpoints","4","--cache-ram","256","--context-shift","--cache-prompt"]
        with path.open("w") as log:
            child=subprocess.Popen(cmd,stdout=log,stderr=log,stdin=subprocess.DEVNULL)
            try:
                end=time.monotonic()+(480 if opts.cuda else 150)
                while child.poll() is None and time.monotonic()<end:
                    try:
                        if fetch("/health")[0]["status"]=="ok":break
                    except OSError:pass
                    time.sleep(.3)
                else:raise RuntimeError("server startup failed")
                def pid():return Path(f"/proc/{child.pid}/task/{child.pid}/children").read_text().split()
                initial=pid()
                assert len(initial)==1
                args=Path(f"/proc/{initial[0]}/cmdline").read_bytes().split(b"\0")[:-1]
                assert args[-len(cmd)+1:]==[os.fsencode(x) for x in cmd[1:]],"server argv changed"
                if opts.custom:
                    inherited=Path(f"/proc/{initial[0]}/environ").read_bytes().split(b"\0")
                    assert b"LLAMA_ARG_MODEL="+os.fsencode(model) in inherited
                    assert b"LLAMA_ARG_THREADS=12" in inherited
                report=test()
                assert child.poll() is None and initial==pid()
            except BaseException:
                print(path.read_text(errors="replace")[-1400:].replace(token,"<private>"),file=sys.stderr)
                raise
            finally:
                if child.poll() is None:child.terminate()
                try:child.wait(timeout=40)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                    raise
        trace=path.read_text(errors="replace")
        assert child.returncode==0 and trace.count("DPA attached:")==1 and "quarantined" not in trace
        assert trace.count("hits=16 projections=2")>=7
        if opts.custom:
            for name,value in (("n_seq_max",3),("n_batch",96),("n_ubatch",32)):
                assert re.search(r"\b"+name+r"\s*=\s*"+str(value)+r"\b",trace),name
        print("user command verified, native batch settings",opts.custom,flush=True)
        if opts.cuda:assert "offloaded 42/42" in trace and "CUDA0" in trace
        report.update(one_pid=True,loads=1,requests=trace.count("DPA request:"))
        print(json.dumps(report),flush=True)
