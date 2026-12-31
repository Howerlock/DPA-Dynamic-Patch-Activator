# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Attach a verified bank to a user-selected host. No model runner or shell."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parent
EXT = SRC / "engine-adapters/external"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(cmd, env, marker):
    child = subprocess.Popen(cmd, env=env)
    def forward(sig, frame):
        if child.poll() is None:
            child.send_signal(sig)
    signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
    old = {s: signal.signal(s, forward) for s in signals}
    try:
        code = child.wait()
    finally:
        for s, handler in old.items():
            signal.signal(s, handler)
        if child.poll() is None:
            child.terminate()
            child.wait()
    if not marker.exists():
        print("DPA: no verified PLE evaluation. Attachment was not confirmed.", file=sys.stderr)
        return code if code > 0 else 78
    return code if code >= 0 else 128 - code


def option(argv, names):
    values = []
    for i, arg in enumerate(argv):
        name, sep, value = arg.partition("=")
        if name in names:
            require(sep or i + 1 < len(argv), "missing value for " + name)
            values.append(value if sep else argv[i+1])
    require(len(values) <= 1, "ambiguous option " + str(names))
    return values[0] if values else None


def selection_args(opts,exe):
    require(opts.bank or opts.banks, "select --bank FILE or --banks DIRECTORY")
    if opts.banks:
        require(exe.name in ("llama-server","transformers","vllm","sglang","torchrun"),
                "use a compatible server or torchrun with --banks")
        opts.banks=opts.banks.resolve(strict=True)
        require(opts.banks.is_dir(), "expected a local directory of named .dpa files")
    if exe.name in ("llama-server","transformers","vllm","sglang","torchrun"):
        names=[f.resolve(strict=True).stem for f in opts.bank]
        require(len(set(names))==len(names),"duplicate default bank name")


def stage(path,opts):
    import struct
    from session import load_catalog
    from dpa import Plugin
    mapping,entries=load_catalog(path,[f"a{i}={file}" for i,file in enumerate(opts.bank)])
    if getattr(opts,"expect",None):
        require(opts.expect==list(mapping.values()),"linked bank changed. Inspect it and create a new link.")
    if not entries:
        return entries
    # Structural validation at link time. The worker independently checks the
    # actual loaded checkpoint identity before the first PLE evaluation.
    with (path/(next(iter(entries))+".dpa")).open("rb") as f:
        header=f.read(140)
    magic,version,m,t,p,layout,vocab,eos,heads,width,count=struct.unpack("<8sI32s32s32sQIIIIQ",header)
    require(magic==b"DPANB001" and version==1 and heads==16 and width==128 and count>0,
            "expected a populated Qwen4 DPANB001 bank")
    manifest=dict(model_sha256=m.hex(),tokenizer_sha256=t.hex(),ple_sha256=p.hex(),
                  fingerprint=layout,vocab=vocab,eos=eos,entries=entries)
    with Plugin(ROOT/"lib/libdpa_plugin.so.1").prepare(path,manifest,sorted(entries)):
        pass
    return entries


def executable(name):
    import re
    found=shutil.which(name)
    require(found,"engine executable not found")
    exe=Path(found).absolute()
    if exe.name in ("llama-server","llama-cli"):
        exe=exe.resolve(strict=True)
        require(exe.name in ("llama-server","llama-cli"),"select the official engine binary")
    else:
        python=r"python(?:3(?:\.\d+)?)?"
        if not re.fullmatch(python,exe.name):
            # Console scripts need no brand-specific registration. The actual
            # model type and PLE geometry are still checked inside the host.
            with exe.open("rb") as stream:
                first=stream.readline(256)
            require(first.endswith(b"\n") and re.fullmatch(
                r"#![ \t]*(?:/[^\s]*/|/usr/bin/env[ \t]+)"+python,os.fsdecode(first.rstrip())),
                "unsupported engine. Select a Python console script, Python interpreter or supported llama.cpp binary.")
    return exe


def serve_check(exe, mode, env):
    # Run the helper with the console script's own interpreter. The script
    # itself is not started until the user actually serves a model.
    with exe.open("rb") as f:
        interpreter=os.fsdecode(f.readline(256)[2:].strip()).split()
    helper={"torchrun":"dpa_hf_tp.py","vllm":"dpa_vllm.py","sglang":"dpa_sglang.py"}.get(exe.name,"dpa_hf_serve.py")
    return subprocess.run([*interpreter,"-B",EXT/helper,mode],env=env).returncode


def doctor(args):
    parser=argparse.ArgumentParser(prog="dpa doctor")
    parser.add_argument("engine", help="path or name of llama-server, llama-cli, transformers, vllm, sglang or torchrun")
    opts=parser.parse_args(args)
    exe=executable(opts.engine)
    if exe.name in ("transformers","vllm","sglang","torchrun"):
        return serve_check(exe,"--doctor",os.environ)
    require(exe.name in ("llama-server","llama-cli"),
            "static checks cover llama-server, llama-cli, transformers serve, vllm serve, sglang serve and torchrun")
    from dpa import Plugin
    Plugin(ROOT/"lib/libdpa_plugin.so.1")
    build,_,_=native_build(exe,os.environ)
    server=exe.name=="llama-server"
    print(json.dumps(dict(engine=exe.name,build=build,check="executable and engine library hashes",
                          selection="dpa_banks" if server else "fixed",
                          max_banks=20,max_mib=64,model_verified=False,inference_tested=False),indent=2))
    return 0


def link(args):
    p=argparse.ArgumentParser(prog="dpa link",
        description="Create a separate local launcher for an installed engine. No edits to its installation.")
    p.add_argument("engine",help="e.g. llama-server, llama-cli or /path/to/venv/bin/python")
    p.add_argument("--bank",type=Path,action="append",default=[],help="pinned default bank file")
    p.add_argument("--banks",type=Path,help="directory of banks selected by dpa_banks on a supported server or torchrun")
    p.add_argument("--model",type=Path,help="pin an optional model path")
    p.add_argument("--max-weight-gib",type=int,default=1024,help="optional HF file verification limit, in GiB")
    p.add_argument("--trace",action="store_true")
    p.add_argument("-o","--output",type=Path)
    p.add_argument("--shell-argv",action="store_true",help=argparse.SUPPRESS)
    opts=p.parse_args(args)
    exe=executable(opts.engine)
    selection_args(opts,exe)
    if exe.name in ("llama-server","llama-cli"):
        native_build(exe,os.environ)
    else:
        if exe.name in ("vllm","sglang","torchrun") or (exe.name=="transformers" and opts.banks):
            require(serve_check(exe,"--check",os.environ)==0,"cannot enable the selected host")
        require(len(opts.bank)<=16 and sum(p.stat().st_size for p in opts.bank)<=32<<20,
                "Python hosts support 1..16 banks and up to 32 MiB in total")
    require(1<=opts.max_weight_gib<=1024,"invalid HF weight budget")
    require(not (opts.shell_argv and opts.output),"--output is only for persistent launchers")
    default=Path.cwd()
    if default==ROOT or ROOT in default.parents:
        default=Path.home()
    target=(opts.output or default/(exe.name+"-dpa")).absolute()
    require(ROOT not in target.parent.resolve().parents and ROOT!=target.parent.resolve(),
            "place your launcher outside the installed kit, for example -o ~/llama-server-dpa")
    opts.bank=[f.resolve(strict=True) for f in opts.bank]
    with tempfile.TemporaryDirectory(prefix="dpa-link-") as tmp:
        entries=stage(Path(tmp),opts)
    command=[str(ROOT/"dpa"),"attach","--max-weight-gib",str(opts.max_weight_gib)]
    if opts.trace:
        command+=["--trace"]
    if opts.model:
        command+=["--model",str(opts.model.resolve(strict=True))]
    if opts.banks:
        command+=["--banks",str(opts.banks)]
    for bank,sha in zip(opts.bank,entries,strict=True):
        command+=["--bank",str(bank),"--expect",sha]
    command+=["--",str(exe)]
    if opts.shell_argv:
        # No shell evaluation of paths or bank names. A complete record ends
        # with an empty element. It is the only output consumed by activate.
        sys.stdout.buffer.write(b"\0".join(map(os.fsencode,command))+b"\0\0")
        return 0
    raw='#!/bin/sh\nexec '+shlex.join(command)+' "$@"\n'
    fd=os.open(target,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as f:
            f.write(raw)
            f.flush()
            os.fchmod(f.fileno(),0o700)
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    print(f"Created {target}\nRun it with your usual engine arguments. The original command is unchanged.")
    return 0

def native_build(exe,env):
    pins = json.loads((EXT/"llama_pins.json").read_text())
    exe_hash = digest(exe)
    build = next((key for key, files in pins.items() if files[exe.name] == exe_hash), None)
    require(build, "unverified llama.cpp binary. Supported Linux x64 builds: " + ", ".join(pins))
    for name, value in pins[build].items():
        if name in ("llama-server", "llama-cli") or (name.endswith("-impl.so") and exe.name not in name):
            continue
        require(digest(exe.parent/name) == value, "incompatible engine library: " + name)
    tag = build.split("-")[0]
    extension = ROOT/"lib"/("dpa-" + tag + ".so")
    loader = Path("/lib64/ld-linux-x86-64.so.2")
    require(extension.is_file(), "use the DPA external engines package for llama.cpp")
    require(loader.is_file(), "missing Linux x64 loader")
    require(not env.get("LD_PRELOAD") and not env.get("LD_AUDIT") and not env.get("GGML_BACKEND_PATH"),
            "launch with a clean dynamic loader environment")
    for folder in env.get("LD_LIBRARY_PATH", "").split(":"):
        if folder:
            require(not any((Path(folder)/n).exists() for n in pins[build] if n.startswith("lib")),
                    "LD_LIBRARY_PATH overrides engine libraries")
    return build,loader,extension


def native(exe, argv, opts, path, env):
    from dpa import Plugin
    from gguf_identity import inspect, stat_id
    build,loader,extension=native_build(exe,env)
    # Check compatibility without normalizing, filtering or extending host argv.
    forbidden = ("--override-kv", "--model-url", "-mu", "--hf-repo", "-hf", "-hfr", "--mmproj", "-mm",
                 "--mmproj-url", "-mmu", "--lora", "--model-draft", "-md", "--spec-draft-hf",
                 "--hf-repo-draft", "-hfd", "-hfrd",
                 "--lora-scaled", "--control-vector", "--slot-save-path", "--lookup-cache-static",
                 "--prompt-cache", "--models-dir", "--models-preset", "--spec-draft-model", "-cdisk",
                 "--cache-disk", "--embeddings", "--embedding")
    for arg in argv:
        flag=arg.partition("=")[0].replace("_","-")
        require(flag not in forbidden, f"unsupported with DPA: {flag}. Engine settings left untouched.")
    for name in ("CACHE_DISK","SLOT_SAVE_PATH","MODELS_DIR","MODELS_PRESET","MODEL_URL","MMPROJ","LORA",
                 "MMPROJ_URL","SPEC_DRAFT_MODEL","SPEC_DRAFT_HF_REPO"):
        require(not env.get("LLAMA_ARG_"+name), "unsupported with DPA: LLAMA_ARG_"+name)
    require((option(argv,("--spec-type",)) or env.get("LLAMA_ARG_SPEC_TYPE","none"))=="none",
            "speculative decoding is not yet verified with DPA")
    model = option(argv, ("-m", "--model")) or env.get("LLAMA_ARG_MODEL")
    require(model, "select a local GGUF with -m, --model or LLAMA_ARG_MODEL")
    model = Path(model).resolve(strict=True)
    require(not opts.model or opts.model.resolve(strict=True)==model,"conflicting model paths")
    stamp = stat_id(model)
    entries=stage(path,opts)
    import re
    from gguf_identity import metadata
    offsets={}
    metadata(model, projection_offsets=offsets)
    identity = inspect(model)
    aliases=[sha+" "+f.resolve().stem for f,sha in zip(opts.bank,entries,strict=True)
             if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}",f.resolve().stem)]
    env.update(DPA_DEFAULT_NAMES="\n".join(aliases), DPA_CATALOG=str(opts.banks or ""),
               DPA_SERVER="1" if exe.name=="llama-server" else "0", DPA_MODEL_FILE=str(model),
               DPA_KEY_OFFSET=str(offsets["key"]), DPA_VALUE_OFFSET=str(offsets["value"]))
    plugin = Plugin(ROOT/"lib/libdpa_plugin.so.1")
    with plugin.prepare(path, dict(identity,entries=entries), sorted(entries)) as snapshot:
        domain = snapshot.domain
    require(stat_id(model)==stamp,"model changed while preparing")
    marker = path/"evaluated"
    env.update(DPA_HOST_DIR=str(exe.parent),DPA_STAGED=str(path), DPA_DIGESTS=" ".join(sorted(entries)), DPA_DOMAIN=domain,
               DPA_EOS=str(identity["eos"]), DPA_VOCAB=str(identity["vocab"]),
               DPA_LAYOUT=str(identity["fingerprint"]), DPA_TOKEN_SHA=identity["tokenizer_sha256"],
               DPA_MODEL_SHA=identity["model_sha256"], DPA_PLE_SHA=identity["ple_sha256"],
               DPA_MODEL_STAT=",".join(map(str,stamp)), DPA_CONFIRM=str(marker))
    # glibc --preload is limited to this executable. No inherited LD_PRELOAD.
    # A private alias accommodates spaces in installation paths.
    link = path/"adapter.so"
    link.symlink_to(extension)
    (path/"libdpa_plugin.so.1").symlink_to(ROOT/"lib/libdpa_plugin.so.1")
    # glibc may ignore an unavailable optional extension. Validate the actual
    # loader resolution before letting an inference service accept requests.
    probe=subprocess.run([loader,"--list","--preload",link,exe],env=env,
                         capture_output=True,text=True,timeout=15)
    lines=[line.strip().rsplit(" (0x",1)[0] for line in probe.stdout.splitlines()]
    require(probe.returncode==0 and str(link) in lines and
            all(f"{f} => {exe.parent/f}" in lines for f in
                ("libllama.so.1","libllama-common.so.1","libggml.so.1","libggml-base.so.1")) and
            any(line.startswith("libdpa_plugin.so.1 => ") and
                Path(line.partition(" => ")[2]).resolve()==(ROOT/"lib/libdpa_plugin.so.1").resolve()
                for line in lines),
            "loader did not select the requested DPA and llama.cpp libraries")
    print(f"DPA: {build}, host-managed scheduling, waiting for PLE.",file=sys.stderr)
    return run([loader,"--preload",link,exe,*argv],env,marker)


def python_host(exe,argv,opts,path,env):

    if not (exe.name in ("vllm","sglang") and argv[:1]==["serve"]):
        require(env.get("TORCH_DEVICE_BACKEND_AUTOLOAD","1")=="1",
                "this app has explicitly disabled PyTorch backend extensions")
    if exe.name.startswith("python"):
        for item in argv:
            if item in ("-m","-c") or not item.startswith("-"):
                break
            require(not any(ch in item for ch in "ISE"), "Python isolated startup disables discovery")
    module=option(argv,("-m",)) if argv[:1]==["-m"] else ""
    engine="auto"
    model=opts.model
    if exe.name=="transformers" and argv[:1]==["serve"]:
        engine="transformers-serve"
        candidates=[]
        for arg in argv[1:]:
            if not arg.startswith("-"):
                try:
                    if (Path(arg)/"config.json").is_file():
                        candidates.append(Path(arg))
                except OSError:
                    pass  # e.g. a long JSON option value, not a pathname
        require(len(candidates)==1,"transformers serve requires one local checkpoint directory")
        inline=str(candidates[0])
        unsupported=("--compile","--continuous-batching","--quantization","--trust-remote-code")
        require(not any(x.partition("=")[0] in unsupported for x in argv),
                "unsupported Transformers serving mode, settings left unchanged")
    elif exe.name=="sglang" and argv[:1]==["serve"]:
        engine="sglang-serve"
        inline=option(argv,("--model-path","--model"))
        if len(argv)>1 and not argv[1].startswith("-"):
            require(inline is None,"ambiguous SGLang model path")
            inline=argv[1]
        for names in (("--tp","--tp-size","--tensor-parallel-size"),
                      ("--pp","--pp-size","--pipeline-parallel-size"),
                      ("--dp","--dp-size","--data-parallel-size"),("--tokenizer-worker-num",)):
            require(option(argv,names) in (None,"1"),
                    "This DPA adapter requires a single SGLang rank and tokenizer worker.")
        refused=("--trust-remote-code","--enable-lora","--speculative-algorithm","--enable-torch-compile",
                 "--enable-hierarchical-cache","--enable-lmcache","--enable-session-radix-cache",
                 "--tokenizer-path","--json-model-override-args","--enable-weights-cpu-backup",
                 "--load-format","--model-loader-extra-config","--quantization","--config",
                 "--skip-tokenizer-init","--model-impl",
                 "--enable-mixed-chunk","--enable-two-batch-overlap","--cuda-graph-config","--grpc-mode")
        require(not any(x.partition("=")[0].replace("_","-") in refused for x in argv),
                "unverified SGLang configuration. Engine settings left unchanged.")
    elif exe.name=="vllm" and argv[:1]==["serve"]:
        engine="vllm-serve"
        inline=option(argv,("--model",))
        if len(argv)>1 and not argv[1].startswith("-"):
            require(inline is None,"ambiguous vLLM model path")
            inline=argv[1]
        for names in (("-tp","--tensor-parallel-size"),("-pp","--pipeline-parallel-size"),
                      ("-dp","--data-parallel-size"),("-pcp","--prefill-context-parallel-size")):
            require(option(argv,names) in (None,"1"),
                    "This DPA adapter requires a single vLLM rank. Engine settings left unchanged.")
        refused=("--trust-remote-code","--speculative-config","--kv-transfer-config","--quantization","-q",
                 "--load-format","--model-impl","--tokenizer","--hf-overrides","--enable-lora",
                 "--enable-prompt-embeds","--skip-tokenizer-init","--enable-dbo")
        flags=[x.partition("=")[0].replace("_","-") for x in argv]
        require(not any(k in refused or k.startswith(("--hf-overrides.","--speculative-config.",
                "--kv-transfer-config.")) for k in flags),
                "unverified vLLM configuration. Engine settings left unchanged.")
    elif exe.name=="torchrun":
        engine="transformers-tp"
        require(serve_check(exe,"--check",env)==0,"cannot verify the torchrun environment")
    elif opts.banks:
        raise ValueError("--banks requires a supported server command or torchrun")
    elif exe.name=="vllm" or (module or "").startswith("vllm."):
        engine="vllm"
        inline=option(argv,("--model",))
        require("--enforce-eager" in argv and "--no-enable-prefix-caching" in argv,
                "experimental vLLM requires --enforce-eager --no-enable-prefix-caching and one local worker")
    elif exe.name=="sglang" or (module or "").startswith("sglang."):
        engine="sglang"
        inline=option(argv,("--model-path","--model"))
        require(all(s in argv for s in ("--disable-cuda-graph","--disable-radix-cache","--disable-overlap-schedule")),
                "experimental SGLang requires --disable-cuda-graph --disable-radix-cache --disable-overlap-schedule")
    if engine not in ("auto","transformers-tp"):
        require(inline and Path(inline).is_dir(), "select one explicit local checkpoint in the server command")
        require(not model or model.resolve()==Path(inline).resolve(),"conflicting checkpoint")
        model=Path(inline)
    if model:
        model=model.resolve(strict=True)
        require(model.is_dir(),"Python integrations need a local safetensors model directory")
    entries=stage(path,opts)
    # Host adapters only read the checkpoint for hashing. They never allocate a
    # second model. The separate trainer and standalone loader keep their budgets.
    require(len(entries)<=16 and sum((path/(n+".dpa")).stat().st_size for n in entries)<=32<<20 and 1<=opts.max_weight_gib<=1024,"invalid bank count or weight budget")
    cfg=dict(engine=engine, model=str(model) if model else None, limit=opts.max_weight_gib,
             banks={str(path/(d+".dpa")):d for d in entries}, trace=opts.trace)
    config=path/"selection.json"
    if engine in ("transformers-serve","vllm-serve","sglang-serve","transformers-tp"):
        cfg.update(catalog=str(opts.banks) if opts.banks else None,stage=str(path),
                   aliases={f.resolve().stem:d for f,d in zip(opts.bank,entries,strict=True)})
    config.write_text(json.dumps(cfg))
    if engine in ("transformers-serve","vllm-serve","sglang-serve"):
        require(serve_check(exe,config,env)==0,"cannot verify the selected server or checkpoint")
    # Scoped plugin metadata. Only the chosen command and its workers see the
    # entry point. No files are written under the host's site-packages.
    meta=path/"sekai_dpa_bridge-0.5.0.dist-info"
    meta.mkdir()
    (meta/"METADATA").write_text("Metadata-Version: 2.1\nName: sekai-dpa-bridge\nVersion: 0.5.0\n")
    group="[torch.backends]\nsekai_dpa = sekai_dpa_external:register\n"
    if engine=="vllm-serve":
        group="[vllm.general_plugins]\nsekai_dpa = dpa_vllm:register\n"
    if engine=="sglang-serve":
        group="[sglang.srt.plugins]\nsekai_dpa = dpa_sglang:register\n"
    (meta/"entry_points.txt").write_text(group)
    marker=path/"evaluated"
    require(os.pathsep not in str(EXT),"move DPA to a path without the Python path separator")
    env.update(DPA_EXTERNAL_CONFIG=str(config),DPA_CONFIRM=str(marker),
               PYTHONPATH=os.pathsep.join(filter(None,[str(path),str(EXT),env.get("PYTHONPATH")])))
    print("DPA: waiting for a supported local Qwen4 forward in the host.",file=sys.stderr)
    return run([exe,*argv],env,marker)


def main(args):
    p = argparse.ArgumentParser(prog="dpa attach", description=__doc__,
        epilog="Example: dpa attach --bank style.dpa -- llama-server -m model.gguf")
    p.add_argument("--bank", type=Path, action="append", default=[], help="pinned default bank file")
    p.add_argument("--banks",type=Path,help="directory of banks selected by dpa_banks on a supported server or torchrun")
    p.add_argument("--model",type=Path, help="local checkpoint for Python applications")
    p.add_argument("--max-weight-gib",type=int,default=1024,help="optional HF file verification limit, in GiB")
    p.add_argument("--trace",action="store_true",help="report tokens and matched heads on stderr")
    p.add_argument("--expect",action="append",help=argparse.SUPPRESS)
    p.add_argument("command", nargs=argparse.REMAINDER)
    opts=p.parse_args(args)
    require(len(opts.command)>1 and opts.command[0]=="--","expected -- followed by your engine command")
    exe=executable(opts.command[1])
    selection_args(opts,exe)
    argv=opts.command[2:]
    env=dict(os.environ)
    require("DPA_CONFIRM" not in env,"cannot nest DPA attachments")
    if opts.trace:
        env["DPA_TRACE"]="1"
    with tempfile.TemporaryDirectory(prefix="dpa-attach-",dir="/tmp") as name:
        path=Path(name)
        if exe.name in ("llama-cli","llama-server"):
            return native(exe.resolve(strict=True),argv,opts,path,env)
        return python_host(exe,argv,opts,path,env)
