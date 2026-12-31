# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Exercise launcher creation, rollback and rejection paths without starting inference."""
from pathlib import Path
import json
import os
import stat
import subprocess
import sys
import tempfile

def call(*args, ok=False, message="", code=None):
    result=subprocess.run(args, cwd=work, text=True, capture_output=True, timeout=40)
    assert ok==(result.returncode==0), (args,result)
    assert not message or message in result.stderr, (args,result)
    assert code is None or result.returncode==code, (args,result)
    return result

if __name__=="__main__":
    if not __debug__:raise RuntimeError("requires assertions")
    kit,server,model=[Path(s).resolve(strict=True) for s in sys.argv[1:]]
    sys.path.insert(0,str(kit/"src/engine-adapters/llama.cpp/runtime"))
    from gguf_identity import inspect
    from extended import artifact
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    dpa=kit/"dpa"
    identity=inspect(model)
    with tempfile.TemporaryDirectory(prefix="DPA тест '$ ") as folder:
        work=Path(folder)
        bank=work/"стиль ' $(touch unexpected).dpa"
        link=work/"мой сервер"
        bank.write_bytes(artifact(identity,[6,7,8],.25))
        info=json.loads(call(dpa,"doctor",server,ok=True).stdout)
        assert info["selection"]=="dpa_banks" and info["engine"]=="llama-server"
        assert not info["model_verified"] and not info["inference_tested"]
        create=[dpa,"link",server,"--bank",bank,"--model",model,"-o",link]
        call(*create,ok=True)
        raw=link.read_bytes()
        assert stat.S_IMODE(link.stat().st_mode)==0o700
        call(*create,message="File exists")
        assert link.read_bytes()==raw
        call(link,"-m",model,"--parallel","2","--version",message="no verified PLE",code=78)
        call(link,"-m",model,"--slot-save-path",work,message="unsupported with DPA")
        call(link,"-m",bank,message="conflicting model paths")
        bank.write_bytes(artifact(identity,[6,7,8],.5))
        call(link,"-m",model,"--version",message="linked bank changed")
        assert not (work/"unexpected").exists()
        call(dpa,"attach","--bank",bank,"--","/bin/false",message="unsupported engine")
        unverified=work/"llama-server"
        unverified.write_text("#!/bin/sh\ntouch unexpected\n")
        unverified.chmod(0o700)
        call(dpa,"attach","--bank",bank,"--",unverified,"-m",model,message="unverified llama.cpp binary")
        assert not (work/"unexpected").exists()
        prefix=[dpa,"attach","--bank",bank]
        call(*prefix,"--bank",bank,"--",sys.executable,"-c","pass",message="duplicate bank content")
        call(*prefix,"--",sys.executable,"-I","-c","pass",message="isolated startup")
        call(*prefix,"--",sys.executable,"-c","pass",message="no verified PLE",code=78)
        bank.write_bytes(b"bad")
        again=work/"other"
        call(*create[:-1],again,message="invalid bank")
        assert not again.exists()
        link.unlink()
        assert server.is_file() and bank.read_bytes()==b"bad"
        print(json.dumps(dict(result="PASS",exclusive=True,digest_pinned=True,
            quoted_paths=True,malformed_rejected=True,unknown_rejected=True,no_ple_exit=78)))
