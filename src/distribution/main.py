# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""DPA offline launcher, ABI 1."""
import ctypes
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parent
ENGINES = SRC/'engine-adapters'
sys.path[:0] = [str(p) for p in (SRC/'distribution', SRC/'plugin', SRC/'training/adapters',
               ENGINES/'llama.cpp/runtime', ENGINES/'transformers', ENGINES/'serving')]

USAGE = """DPA 0.5.0 Developer Alpha — offline Qwen4 PLE
  dpa link ENGINE --bank FILE [-o PATH]         create a separate Python host launcher
  dpa attach --bank FILE -- ENGINE [ARGS...]    attach to an external Python host
  dpa demo                                      run a synthetic bank without a model
  dpa devices                                   list NVIDIA GPUs and available memory
  dpa connect MODEL [--bank NAME=FILE] [--gpu 0|1,2]   verify and remember a local setup
  dpa status                                    show the saved setup
  dpa ask "Prompt" [--use NAME] [--tokens 32]    answer one request
  dpa chat [--use NAME]                         keep the model loaded for separate prompts
  dpa setup-hf [--wheelhouse DIR]                optional isolated CPU trainer dependencies
  dpa license                                   show license and third-party terms
  dpa cuda GPU_UUID self-test                  device, ABI and projection checks
  dpa cuda GPU_UUID bench MODEL.gguf            timed callback and equality checks
  dpa cuda GPU_UUID check MODEL.gguf            full-vocabulary CUDA PLE check
  dpa cuda GPU_UUID run|session MODEL           GGUF PLE on CUDA or HF model on CUDA
  dpa cuda GPU_UUID train DIR --data ...        local HF trainer on CUDA
  dpa cuda-dense GPU_UUID check|bench|run|session GGUF   offload 4 layers by default
  dpa cuda-pair UUID1,UUID2 check|bench|run|session GGUF   split layers and experts across two GPUs
  dpa doctor                                    check local runtime and dependencies
  dpa self-test [--driver FILE]                 verify a native Qwen4 host adapter
  dpa verify MODEL [--bank NAME=FILE ...]       validate catalog without inference
  dpa session MODEL [--bank NAME=FILE ...]      offline JSONL worker (GGUF or HF)
  dpa train DIR --data PAIRS --output FILE      local positive-only trainer
  dpa inspect MODEL.gguf [--rehash]             verified GGUF identity
  dpa bench MODEL.gguf [--threads 12]           compare four fixed workloads on CPU
  dpa check MODEL.gguf [--extended 512]         full-vocabulary CPU self-test
  dpa run MODEL.gguf --prompt TEXT [--bank FILE.dpa ...] [--raw]
  dpa hf inspect DIR                            local Transformers checkpoint
  dpa hf train DIR --data POSITIVE.jsonl --output NEW.dpa
  dpa hf run DIR --bank FILE.dpa --prompt TEXT
  dpa serving                                   check vLLM/SGLang source pins only
  dpa strata CHECKOUT NEW_TREE                  create isolated Strata source overlay
  dpa strata-build CHECKOUT NEW_DIR [SM]        build separate Strata + DPA on Linux
See README.md or START_RU.md. For another host, use include/dpa_qwen4.h and lib/libdpa_plugin.so.1.
"""

HOST_ONLY = (ROOT/"lib/dpa-b13815.so").is_file() and not (ROOT/"lib/libllama.so.1").exists()
HOST_USAGE = """DPA 0.5.0 Developer Alpha | external engines
  source ./activate llama-server --banks DIR   select banks per request via dpa_banks
  source ./activate sglang --banks DIR         select banks in supported sglang serve requests
  source ./activate vllm --banks DIR           select banks in supported vllm serve requests
  source ./activate transformers --banks DIR   same API for transformers serve 5.26.0
  source ./activate torchrun --banks DIR       dpa_banks for local Transformers tensor parallelism
  source ./activate ENGINE --bank FILE          specify a default bank in this Bash shell
  dpa-off                                      undo activation in this shell
  dpa link ENGINE --bank FILE [-o PATH]         create a launcher for your installed engine
  dpa attach --bank FILE -- ENGINE [ARGS...]    use once without creating a launcher
  dpa doctor [ENGINE]                          check the kit or an installed server
  dpa demo                                     test a synthetic bank without weights
  dpa verify MODEL --bank NAME=FILE             verify a model and bank together
  dpa inspect MODEL                            compute the identity of a local checkpoint
  dpa setup-hf [--wheelhouse DIR]              optional CPU trainer for HF checkpoints
  dpa demo --trainer                           train one step on a small random model
  dpa demo --example NEW_DIR                   create a tiny local model, data and trained bank
  dpa demo --check-api DIR [--port PORT]       test the example through your running server
  dpa train HF_DIR --data PAIRS --output FILE   create a bank for this HF checkpoint
  dpa self-test                                test the DPA ABI
  dpa license                                  show licenses
See README.md or START_RU.md. No inference engine included.
"""


def doctor():
    from dpa import Plugin
    try:
        api = Plugin(os.environ['DPA_LIB'])
    except OSError as error:
        raise RuntimeError(f'{error}. Rebuild via bash src/distribution/build.sh NEW_DIR [LLAMA_CHECKOUT]') from error
    cpu = set()
    if Path('/proc/cpuinfo').exists():
        cpu = set(Path('/proc/cpuinfo').read_text().partition('\n\n')[0].split())
    missing = sorted({'avx2','f16c','fma'} - cpu) if platform.machine()=='x86_64' else []
    lib = ROOT/'lib/libdpa_llama.so'
    if lib.is_file() and not missing:
        ctypes.CDLL(str(lib)).dpal_open
    packages={}
    for name in ('torch','transformers','numpy','safetensors','tokenizers','vllm','sglang'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    if HOST_ONLY:
        known=json.loads((ENGINES/"external/llama_pins.json").read_text())
        print(json.dumps(dict(abi=api.lib.dpa_v1_abi(), python=sys.version.split()[0],
                              package="external", included_engine=False, known_llama_builds=sorted(known),
                              python_host="use dpa doctor transformers, dpa doctor vllm, dpa doctor sglang or dpa doctor torchrun", model_verified=False),indent=2))
        return 0
    print(json.dumps({'abi':api.lib.dpa_v1_abi(), 'python':sys.version.split()[0],
                      'platform':platform.machine(), 'llama_cpu_library_loaded':lib.is_file() and not missing,
                      'cuda_adapter_archive':(ROOT/'lib/libdpa_qwen4_cuda.a').is_file(),
                      'gguf_cuda_present':(ROOT/'lib/cuda/libdpa_llama.so').is_file(),
                      'cuda_driver_present':(ROOT/'bin/dpa-cuda-driver').is_file(),
                      'cuda_device_verified':False,
                      'missing_cpu_flags':missing, 'optional_packages':packages,
                      'model_verified':False},indent=2))
    return int(bool(lib.is_file() and missing))


def main():
    args=sys.argv[1:]
    if sys.version_info < (3,11):
        raise ValueError('use Python 3.11+ via DPA_PYTHON')
    if args and args[0]=='link':
        import host_attach
        return host_attach.link(args[1:])
    if args and args[0]=='attach':
        import host_attach
        return host_attach.main(args[1:])
    if not args or args[0] in ('--help','-h','help'):
        print(HOST_USAGE if HOST_ONLY else USAGE)
        return 0
    if HOST_ONLY:
        if args[0] == "demo":
            from host_example import main as host_demo
            return host_demo(args[1:])
        if args[0] in ("ask","chat","connect","status","bench","check","strata","strata-build") or (
                args[0] in ("run","session") and len(args)>1 and not Path(args[1]).is_dir()):
            raise ValueError("external package: use dpa link or dpa attach with your own engine")
        if args[0]=="inspect" and len(args)>1 and Path(args[1]).is_file():
            if len(args)>3 or (len(args)==3 and args[2]!="--rehash"):
                raise ValueError("expected dpa inspect FILE.gguf [--rehash]")
            from gguf_identity import inspect
            print(json.dumps(inspect(Path(args[1]),len(args)==3),indent=2))
            return 0
    if args[0] in ('demo','devices','connect','status','ask','chat','license','setup-hf','--version','-V'):
        from quickstart import main as start
        return start(args)
    if args[0]=="doctor":
        if len(args)==1:
            return doctor()
        import host_attach
        return host_attach.doctor(args[1:])
    if args[0]=='bench':
        import argparse
        sys.path.insert(0, str(SRC/'qualification'))
        from measure_gguf import measure
        parser=argparse.ArgumentParser(prog='dpa bench',description='Four timed GGUF arms, one warmup per arm, four rounds')
        parser.add_argument('model', type=Path)
        parser.add_argument('--threads', type=int, default=12)
        options=parser.parse_args(args[1:])
        if not options.model.is_file() or not 1<=options.threads<=128:
            parser.error('expected a GGUF file and 1..128 threads')
        options.kit=ROOT
        print(json.dumps(measure(options),allow_nan=False))
        return 0
    if args[0]=='self-test':
        import subprocess
        if len(args) not in (1,3) or (len(args)==3 and args[1]!='--driver'):
            raise ValueError('usage: dpa self-test [--driver FILE]')
        tool=ENGINES/'conformance/conformance.py'
        driver=Path(args[2]) if len(args)==3 else ROOT/'bin/dpa-reference'
        if os.environ.get('DPA_SELECTED_CUDA'):
            driver=ROOT/'bin/dpa-cuda-driver'
            tests=[ROOT/'bin/dpa-cuda-test', ROOT/'bin/dpa-projection-test']
            if not all(t.is_file() for t in [driver,*tests]):
                raise ValueError('rebuild with DPA_CUDA=1 and DPA_LLAMA_CUDA=1 for the full CUDA test')
            for test in tests:
                check=subprocess.run([str(test),'--run'],stdout=sys.stderr)
                if check.returncode:
                    return check.returncode
        return subprocess.call([sys.executable,'-I','-B',str(tool),'--sdk',str(ROOT),'--driver',str(driver)])
    if args[0] in ('verify','session'):
        import session
        return session.main(args)
    if args[0]=='train' or (args[0] in ('inspect','run') and len(args)>1 and Path(args[1]).is_dir()):
        args=['hf',*args]
    if args==['serving']:
        from dpa_serving import inspect_installation
        sources=inspect_installation()
        print(json.dumps(sources,indent=2))
        return int('source match only' not in sources.values())
    if len(args) in (3,4) and args[0]=='strata-build':
        import subprocess
        return subprocess.call(['bash',str(SRC/'distribution/strata_build.sh'),args[1],args[2],
                                str(ROOT),*args[3:]])
    if len(args)==3 and args[0]=='strata':
        import subprocess
        return subprocess.call([sys.executable,'-I','-B',str(ENGINES/'strata/prepare.py'),*args[1:]])
    if args[0]=='hf':
        from dpa_hf_cli import main as hf
        return hf(args[1:])
    if args[0] in ('inspect','run','check'):
        import dpa_llama
        sys.argv[0]='dpa'
        sys.argv.extend(['--lib',str(ROOT/'lib')])
        return dpa_llama.main()
    raise ValueError(HOST_USAGE if HOST_ONLY else USAGE)


if __name__=='__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, RuntimeError, KeyError, ImportError) as error:
        sys.exit('DPA: '+str(error))
