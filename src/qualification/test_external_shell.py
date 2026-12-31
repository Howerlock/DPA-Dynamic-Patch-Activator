# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Test the exact stock command in a fresh Bash and a real local server."""
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

if __name__=="__main__":
    if not __debug__:raise RuntimeError("requires assertions")
    kit,server,model=[Path(i).resolve(strict=True) for i in sys.argv[1:]]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="",PATH=str(server.parent)+":"+os.environ["PATH"])
    sys.path.insert(0,str(kit/"src/engine-adapters/llama.cpp/runtime"))
    from gguf_identity import inspect
    from extended import artifact
    key=secrets.token_hex()
    with tempfile.TemporaryDirectory(prefix="DPA пользователь ' ") as folder:
        work=Path(folder)
        bank=work/"стиль $(touch unexpected).dpa"
        bank.write_bytes(artifact(inspect(model),[6,7,8],.25))
        script=work/"run"
        script.write_text(r'''set -euo pipefail
cd "$1"
before=$(type -P llama-server)
path_before=$PATH
if source ./activate llama-server --bank "$2.absent"; then exit 91; fi
test "$(type -t llama-server)" = file
source ./activate llama-server --bank "$2"
test "$(type -t llama-server)" = function
test "$PATH" = "$path_before"
/bin/bash --noprofile --norc -c 'test "$(type -t llama-server)" = file && test "$(type -P llama-server)" = "$1"' _ "$before"
if source ./activate llama-server --bank "$2"; then exit 92; fi
dpa-off
test "$(type -t llama-server)" = file
test "$(type -P llama-server)" = "$before"
if type -t dpa-off; then exit 93; fi
echo SHELL_UNDO_PASS
source ./activate llama-server --bank "$2"
cd "$6"
llama-server -m "$3" --port "$4" --host 127.0.0.1 -ngl 0 -c 512 -t 12 --no-ui --api-key "$5"
''')
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0))
            port=sock.getsockname()[1]
        base="http://127.0.0.1:"+str(port)
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        def call(endpoint,data=None):
            req=urllib.request.Request(base+endpoint,data=json.dumps(data).encode() if data else None,
                headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"})
            with opener.open(req,timeout=60) as f:return json.load(f)
        log=work/"run.log"
        with log.open("w") as fp:
            proc=subprocess.Popen(["/bin/bash","--noprofile","--norc",script,kit,bank,model,str(port),key,work],
                env=env,stdout=fp,stderr=fp,start_new_session=True,stdin=subprocess.DEVNULL)
            try:
                end=time.monotonic()+150
                while proc.poll() is None and time.monotonic()<end:
                    try:
                        if call("/health").get("status")=="ok":break
                    except OSError:pass
                    time.sleep(.4)
                else:raise RuntimeError("server startup failed")
                resp=call("/completion",dict(prompt=[6,7,8],n_predict=2,n_probs=5,temperature=0,seed=37))
                chosen=resp["completion_probabilities"][0]["top_logprobs"][0]["id"]
                assert chosen==271
            except BaseException:
                print(log.read_text(errors="replace")[-1200:].replace(key,"<private>"),file=sys.stderr)
                raise
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid,signal.SIGINT)
                    try:proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid,signal.SIGKILL)
                        proc.wait()
                        raise
        trace=log.read_text(errors="replace")
        assert "SHELL_UNDO_PASS" in trace and "hits=16 projections=2" in trace
        assert not (work/"unexpected").exists()
        print(json.dumps(dict(result="PASS",plain_command=True,other_shell_unaffected=True,
            undo=True,path_unchanged=True,token=chosen,hits=16)))
