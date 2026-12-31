# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Only pinned upstream PLE definitions, not complete serving processes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES")!="":
    raise RuntimeError("requires assertions and hidden GPUs")
kit=Path(sys.argv[1]).resolve(strict=True)
upstream=Path(sys.argv[2]).resolve(strict=True)
sys.path.insert(0,str(kit/"src/engine-adapters/serving"))
from check_upstream import vllm,sglang,hf_fixture,Model,EOS,torch

if len(sys.argv)==4:
    backend=sys.argv[3]
    with torch.inference_mode():
        if backend=="sglang":
            model=Model(*sglang(upstream))
        else:
            nv,embedding=vllm(upstream,"nvidia")
            model=Model(nv if backend=="nvidia" else vllm(upstream,"cpu",embedding)[0])
        model.eval()
        table=model.layer.ple_embedding.ngram_embedding
        projections=([model.layer.key_proj,model.layer.value_proj] if model.sg else [model.layer.kv_proj])
        delta=torch.arange(1,17,dtype=torch.float32).reshape(16,1)/8
        for sequences,decode,rows in (([[6,7,8,EOS,8],[6,7]],False,[2]),([[8],[8]],True,[1]),([[8],[8]],True,[])):
            out=model(sequences,decode)
            assert out.isfinite().all()
            expected=table.raw.float()*.5
            for row in rows:expected[row]+=delta
            for proj in projections:assert torch.equal(proj.seen,expected.bfloat16().flatten(1))
        print(json.dumps(dict(definitions=backend,packed=True,hits=[16,16,0],result="PASS")))
else:
    with tempfile.TemporaryDirectory() as directory:
        root=Path(directory)
        cp,banks,_=hf_fixture(root,kit/"lib/libdpa_plugin.so.1")
        for kind in ("nvidia","cpu","sglang"):
            run=subprocess.run([kit/"dpa","attach","--trace","--model",root,
                 "--bank",root/"one.dpa","--bank",root/"two.dpa","--",
                 sys.executable,Path(__file__).resolve(),kit,upstream,kind],
                 text=True,capture_output=True,timeout=120)
            print(run.stderr[-2200:],run.stdout[-500:],flush=True)
            assert run.returncode==0 and run.stderr.count("hits=16")==2 and "hits=0" in run.stderr
