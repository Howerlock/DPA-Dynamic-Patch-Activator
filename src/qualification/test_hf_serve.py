# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""End-to-end qualification with an installed Transformers CLI, HTTP and a spawned worker."""
import argparse
import concurrent.futures
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import threading
import urllib.error
import urllib.request


def stamp():
    files = [cli, *model.glob("*"), *serving.glob("*.py")]
    return {str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files if f.is_file()}


def call(endpoint, body=None):
    req = urllib.request.Request(url+endpoint, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type":"application/json"})
    return opener.open(req, timeout=100)


def fetch(body, endpoint="/v1/completions"):
    with call(endpoint, body) as r:
        return json.load(r), r.headers.get("X-DPA-Domain")


def reject(body, expected=400):
    try:
        with call("/v1/completions", body):
            raise AssertionError("unexpected success")
    except urllib.error.HTTPError as error:
        with error:
            assert error.code == expected, (error.code,error.read(300))


def score(names=None, **extra):
    params = dict(request)
    if names is not None:
        params["dpa_banks"] = names
    result, domain = fetch(dict(params, **extra))
    return result["choices"][0]["text"], domain


def stream(names, update=None, abort=False):
    parts = []
    with call("/v1/completions", dict(request, dpa_banks=names, stream=True, max_tokens=24)) as r:
        domain = r.headers.get("X-DPA-Domain")
        for line in r:
            if not line.startswith(b"data: ") or line.strip()==b"data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            assert "error" not in chunk, chunk
            text = chunk["choices"][0]["text"]
            if text:
                parts.append(text)
                if len(parts)==1:
                    if update: update()
                    if abort: break
    assert parts and domain
    return "".join(parts), domain


def replace(name, raw):
    stage = banks/".replace"
    stage.write_bytes(raw)
    stage.replace(banks/(name+".dpa"))


@contextlib.contextmanager
def server(attached):
    global url
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port = sock.getsockname()[1]
    url = "http://127.0.0.1:"+str(port)
    cmd = [launcher if attached else cli,"serve",model,"--port",str(port),"--host","127.0.0.1",
           "--device",opts.device,"--attn-implementation","eager","--dtype","float32"]
    if opts.api_workers>1:
        cmd.extend(["--api-server-count",str(opts.api_workers)])
    host_argv = [cli,*cmd[1:]]
    if attached and opts.shell:
        # Run the exact shell command, verify it can be undone and re-enabled.
        script = r"""set -euo pipefail
oldpath=$PATH
source "$1" "$2" --banks "$3" --trace
test "$(type -t transformers)" = function
dpa-off
test "$(type -t transformers)" = file
test "$PATH" = "$oldpath"
source "$1" "$2" --banks "$3" --trace
shift 3
transformers "$@"
"""
        cmd=["/bin/bash","--noprofile","--norc","-c",script,"_",kit/"activate",cli,banks,*cmd[1:]]
    log = tmp/("active.log" if attached else "plain.log")
    with log.open("w") as f:
        env=dict(os.environ,PATH=str(cli.parent)+":"+os.environ["PATH"])
        stop_pid=None
        p = subprocess.Popen(cmd,env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=f, start_new_session=True,cwd=tmp)
        try:
            deadline = time.monotonic()+180
            while p.poll() is None and time.monotonic()<deadline:
                try:
                    if fetch(None,"/health")[0]["status"]=="ok": break
                except OSError:
                    pass
                time.sleep(.3)
            else: raise RuntimeError("server failed to start")
            if attached:
                def child(pid):
                    children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
                    assert len(children)==1,children
                    return int(children[0])
                stop_pid=child(p.pid) if opts.shell else p.pid
                actual=Path(f"/proc/{child(stop_pid)}/cmdline").read_bytes().split(b"\0")[:-1]
                assert actual[1:]==list(map(os.fsencode,host_argv)), "host arguments changed"
            yield log
            assert p.poll() is None
        except BaseException:
            print(log.read_text(errors="replace")[-2200:],file=sys.stderr)
            raise
        finally:
            if p.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    if stop_pid is None and attached and opts.shell: os.killpg(p.pid,signal.SIGTERM)
                    else: os.kill(stop_pid or p.pid,signal.SIGTERM)
            try: p.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid,signal.SIGKILL)
                p.wait()
                raise
    assert p.returncode in (0,-signal.SIGTERM,128+signal.SIGTERM),p.returncode


def check_api(plain):
    base, zero = score([])
    assert zero and base==plain
    assert score([],**sampling)[0]==plain_sample
    before = score()
    reject(dict(request,dpa_banks=["A"]))
    replace("A",a)
    replace("B",b)
    one, da = score(["A"])
    two, db = score(["B"])
    assert [base,one,two]==reference,([base,one,two],reference)
    assert len({base,one,two})==len({zero,da,db})==3,(base,one,two)
    assert before==((one,da) if opts.default else (base,zero))
    assert score(["A"])==(one,da) and score(["B"])==(two,db)
    assert score(["A","B"])[0]==base and score(["B","A"])==score(["A","B"])
    assert score(["A"],prompt="word6 word7 word9")[0]==score([],prompt="word6 word7 word9")[0]
    if opts.default:
        replace("primary",b)
        assert score(["primary"])==before
    print("baseline, hot add, A/B/A, miss and compensation PASS", flush=True)
    replace("bad",b"broken")
    replace("wrong",artifact(dict(identity,fingerprint=identity["fingerprint"]^1),[6,7,8],.25))
    replace("clone",a)
    (banks/"link.dpa").symlink_to(banks/"A.dpa")
    os.mkfifo(banks/"fifo.dpa")
    (banks/"directory.dpa").mkdir()
    for bad in (["missing"],["bad"],["wrong"],["A","A"],["A","clone"],["link"],["../A"],["fifo"],["directory"],
                ["A"]*17,["."],None,"A",{},[3]):
        reject(dict(request,dpa_banks=bad))
    reject(dict(request,dpa_banks=[],unsupported_dpa_test=True),422)
    assert score(["A"])==(one,da)
    print("invalid selections, native validation and recovery PASS",flush=True)
    for names, expected, domain in [([],base,zero),(["A"],one,da),(["B"],two,db)]:
        chat,got = fetch(dict(messages=[dict(role="user",content=request["prompt"])],max_tokens=3,
                              temperature=0,dpa_banks=names),"/v1/chat/completions")
        assert got==domain and chat["choices"][0]["message"]["content"]==expected,(chat,expected)
        reply, got = fetch(dict(input=request["prompt"],max_output_tokens=3,
                                temperature=0,dpa_banks=names),"/v1/responses")
        assert got==domain and reply["output"][-1]["content"][0]["text"]==expected,(reply,expected)
    print("chat and responses PASS",flush=True)
    original = stream(["A"])
    assert original[1]==da and original==stream(["A"],update=lambda:replace("A",b))
    assert score(["A"])==(two,db)
    replace("A",a)
    assert stream(["B"],abort=True)[1]==db and score(["A"])==(one,da)
    print("stream pin, swap, cancellation and reuse PASS",flush=True)
    expected_streams = [original,stream(["B"]),stream([])]
    assert len({text for text,_ in expected_streams})==3
    barrier=threading.Barrier(3,timeout=30)
    def simultaneous(names):
        barrier.wait()
        return stream(names)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        actual = list(pool.map(simultaneous, (["A"],["B"],[])))
    assert expected_streams==actual
    lookup={"A":(one,da),"B":(two,db),None:(base,zero)}
    sequence = ["A",None,"B","A","B",None]*2
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        jobs=[pool.submit(score,[n] if n else []) for n in sequence]
        for n,task in zip(sequence,jobs):
            assert task.result()==lookup[n]
    (banks/"A.dpa").unlink()
    reject(dict(request,dpa_banks=["A"]))
    assert score()==before
    # Changing the layout must fail before the next generation.
    layout=model/"model.safetensors.index.json"
    layout.write_text("{}")
    reject(dict(request,dpa_banks=["B"]))
    layout.unlink()
    assert score(["B"])==(two,db)
    return dict(result="PASS",device=opts.device,kind=opts.kind,default=opts.default,plain=plain,A=one,B=two,
                client_requests=len(sequence),concurrent_stream_clients=3,native_queue=True,aba=True,chat=True,responses=True,hot_swap=True,
                invalid_rejected=True,cancel_recovered=True,host_argv_exact=True,api_workers=opts.api_workers,
                direct_match=True,seeded_base_match=True)


if __name__=="__main__":
    if not __debug__: raise RuntimeError("requires assertions")
    parser=argparse.ArgumentParser()
    parser.add_argument("kit",type=Path)
    parser.add_argument("cli",type=Path)
    parser.add_argument("--device",choices=["cpu","cuda:0"],default="cpu")
    parser.add_argument("--kind",choices=["exp","moe"],default="exp")
    parser.add_argument("--api-workers",type=int,choices=(1,2),default=1)
    launch=parser.add_mutually_exclusive_group()
    launch.add_argument("--default",action="store_true")
    launch.add_argument("--shell",action="store_true")
    opts=parser.parse_args()
    if opts.device!="cpu": assert os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-")
    else: os.environ["CUDA_VISIBLE_DEVICES"]=""
    kit=opts.kit.resolve(strict=True)
    cli=opts.cli.absolute()
    sys.path[:0]=[str(kit/"src"/x) for x in ("plugin","training/adapters","engine-adapters/transformers","engine-adapters/llama.cpp/runtime")]
    from test_adapter import (Qwen4ExpForCausalLM,Qwen4ExpTextConfig,Qwen4MoeForCausalLM,Qwen4MoeTextConfig,model_fixture)
    from transformers import PreTrainedTokenizerFast
    import transformers
    from tokenizers import Tokenizer,models,pre_tokenizers
    import torch
    from dpa_hf import inspect_checkpoint, open_banks
    from dpa_transformers import attach
    from extended import artifact
    serving=Path(transformers.__file__).parent/"cli/serving"
    request=dict(prompt="word6 word7 word8",max_tokens=3,temperature=0)
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with tempfile.TemporaryDirectory(prefix="DPA HF модель ") as td:
        tmp=Path(td)
        model=tmp/"local model"
        cls,conf=(Qwen4ExpForCausalLM,Qwen4ExpTextConfig) if opts.kind=="exp" else (Qwen4MoeForCausalLM,Qwen4MoeTextConfig)
        original=model_fixture(cls,conf)
        original.save_pretrained(model)
        tok=Tokenizer(models.WordLevel({f"word{i}":i for i in range(256)},unk_token="word0"))
        tok.pre_tokenizer=pre_tokenizers.Whitespace()
        tok=PreTrainedTokenizerFast(tokenizer_object=tok,bos_token="word253",pad_token="word254",
                eos_token="word255",unk_token="word0",model_max_length=128,
                model_input_names=["input_ids","attention_mask"])
        tok.chat_template="{% for message in messages %}{{message['content']}}{% endfor %}"
        tok.save_pretrained(model)
        cp=inspect_checkpoint(model)
        identity=cp.identity
        a=artifact(identity,[6,7,8],.25)
        b=artifact(identity,[6,7,8],-.25)
        # Oracle is a direct eager call with the independent HF library API,
        # without any launcher, HTTP parsing or multiprocessing.
        reference=[]
        with torch.inference_mode():
            original.to(opts.device)
            ids=torch.tensor([[6,7,8]],device=opts.device)
            for raw in (None,a,b):
                with contextlib.ExitStack() as stack:
                    if raw:
                        single=tmp/"oracle.dpa"
                        single.write_bytes(raw)
                        snap=stack.enter_context(open_banks(cp,[single],library=kit/"lib/libdpa_plugin.so.1"))
                        session=stack.enter_context(attach(original,snap))
                    values=original.generate(ids,do_sample=False,max_new_tokens=3)
                    reference.append(tok.decode(values[0,3:].tolist()))
                    if raw: assert session.hits==16
        del original
        sampling=dict(seed=883,temperature=.63,top_p=.86,max_tokens=7)
        banks=tmp/"banks"
        banks.mkdir()
        launcher=tmp/"my-transformers"
        default=[]
        if opts.default:
            pinned=tmp/"primary.dpa"
            pinned.write_bytes(a)
            default=["--bank",pinned]
        prior=stamp()
        doctor=[kit/"dpa","doctor",cli]
        check=json.loads(subprocess.check_output(doctor))
        assert check["selection"]=="dpa_banks" and check["version"]=="5.26.0"
        assert not check["model_verified"] and not check["inference_tested"]
        disabled=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD="0")
        denied=subprocess.run(doctor,env=disabled,capture_output=True)
        assert denied.returncode and b"disables PyTorch" in denied.stderr
        denied=subprocess.run([kit/"dpa","link",cli,"--banks",banks,"-o",launcher],
                              env=disabled,capture_output=True)
        assert denied.returncode and not launcher.exists()
        subprocess.run([kit/"dpa","link",cli,"--banks",banks,*default,"-o",launcher,"--trace"],check=True)
        for flag in ("--compile","--continuous-batching","--trust-remote-code","--quantization=bnb-4bit"):
            refused=subprocess.run([launcher,"serve",model,flag],capture_output=True,timeout=12)
            assert refused.returncode!=0 and b"settings left unchanged" in refused.stderr
        with server(False) as plain_log:
            plain,domain=score()
            plain_sample=score(**sampling)[0]
            assert domain is None and "DPA evaluated" not in plain_log.read_text()
        with server(True) as active:
            report=check_api(plain)
        trace=active.read_text(errors="replace")
        assert len(re.findall(r"DPA attached: transformers serve pid=\d+",trace))==1
        assert trace.count("hits=16")>=6 and "hits=0" in trace and prior==stamp()
        assert "DPA base:" in trace
        # The pinned host assigns blocks of 2**40 native request IDs per API server.
        served={int(n)>>40 for n in re.findall(r"DPA (?:base|evaluated): transformers serve id=(\d+)",trace)}
        assert served==set(range(opts.api_workers)),served
        report.update(static_doctor=True,autoload_opt_out_respected=True,shell=opts.shell,api_servers_observed=sorted(served),unsupported_modes_rejected=True,
                      plain_semaphore_warning="leaked semaphore" in plain_log.read_text(errors="replace"),
                      active_semaphore_warning="leaked semaphore" in trace,one_worker=True,host_files_unchanged=True,bank_evaluations=trace.count("DPA evaluated:"),base_requests=trace.count("DPA base:"))
        print(json.dumps(report),flush=True)
