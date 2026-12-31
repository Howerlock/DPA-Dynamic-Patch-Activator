# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Local first-run commands, one on-disk profile, no daemon."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
VERSION = "DPA 0.5.0 Developer Alpha"


def profile_path():
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home()/".config")
    if not base.is_absolute():
        raise ValueError("XDG_CONFIG_HOME must be absolute")
    return base / "dpa" / "local-v1.json"


def load_profile():
    p = profile_path()
    if not p.exists():
        raise ValueError("no local model yet. Run dpa connect /path/to/model.gguf")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != 1:
        raise ValueError("unsupported local profile, run dpa connect again")
    return data


def devices():
    tool = shutil.which("nvidia-smi")
    if not tool:
        raise ValueError("nvidia-smi unavailable. Omit --gpu for CPU.")
    cmd = [tool, "--query-gpu=index,uuid,name,memory.free,memory.total",
           "--format=csv,noheader,nounits"]
    output = subprocess.check_output(cmd, text=True, timeout=15)
    return [dict(index=i, uuid=u, name=n, free_mib=int(f), total_mib=int(t))
            for i, u, n, f, t in csv.reader(output.splitlines(), skipinitialspace=True)]


def resolve_gpus(value):
    if value == "cpu":
        return []
    parts = value.split(",")
    if not all(parts) or len(parts) > 2:
        raise ValueError("use --gpu 0 or --gpu 1,2 or full UUIDs")
    lookup = {d[k]: d["uuid"] for d in devices() for k in ("index", "uuid")}
    if any(i not in lookup for i in parts):
        raise ValueError("unknown GPU. See dpa devices.")
    result = [lookup[i] for i in parts]
    if len(set(result)) != len(result):
        raise ValueError("select distinct GPUs")
    return result


def verify(model, paths, limit):
    cmd = [ROOT/"dpa", "verify", model, "--max-weight-gib", str(limit)]
    for alias, filename in paths.items():
        cmd += ["--bank", alias + "=" + filename]
    try:
        result = json.loads(subprocess.check_output(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES="")))
    except subprocess.CalledProcessError as exc:
        hint = " For HF, run dpa setup-hf or select DPA_PYTHON." if model.is_dir() else ""
        raise ValueError("model or bank verification failed." + hint) from exc
    if result.get("catalog_verified") is not True:
        raise ValueError("model or banks not verified")
    return result


def connect(args):
    p = argparse.ArgumentParser(prog="dpa connect", description="Verify and save one local setup. Replaces the prior profile on success.")
    p.add_argument("model", type=Path)
    p.add_argument("--bank", action="append", default=[], metavar="NAME=FILE")
    p.add_argument("--gpu", default="cpu", help="single index, pair of indices, or UUIDs, e.g. 1,2")
    p.add_argument("--dense", action="store_true", help="single-GPU GGUF layer offload")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--max-weight-gib", type=int, default=4)
    opt = p.parse_args(args)
    model = opt.model.expanduser().resolve(strict=True)
    if not 1 <= opt.threads <= 128 or not 256 <= opt.context <= 32768 or opt.max_weight_gib < 1:
        p.error("threads 1..128, context 256..32768, positive HF weight budget required")
    files = {}
    for spec in opt.bank:
        alias, sep, filename = spec.partition("=")
        if not sep or not alias or not filename or alias in files:
            p.error("expected unique --bank NAME=FILE entries")
        files[alias] = str(Path(filename).expanduser().resolve(strict=True))
    gpu = resolve_gpus(opt.gpu)
    if opt.dense and (len(gpu) != 1 or model.is_dir()):
        p.error("--dense requires a GGUF and one GPU")
    if len(gpu) == 2 and (model.is_dir() or "DPA_DENSE_LAYERS" in os.environ):
        p.error("two GPUs require a GGUF and no DPA_DENSE_LAYERS")
    if gpu and not model.is_dir():
        if not (ROOT/"lib/cuda/libdpa_llama.so").is_file():
            p.error("this build has no CUDA GGUF backend")
        # Check the dynamic loader in a fresh process without initializing a GPU.
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", LD_LIBRARY_PATH=os.pathsep.join(
            [str(ROOT/"lib/cuda"), str(ROOT/"lib"), os.environ.get("LD_LIBRARY_PATH", "")]).rstrip(":"))
        probe = subprocess.run([sys.executable, "-I", "-B", "-c",
             "import ctypes; ctypes.CDLL('libdpa_llama.so').dpal_open"], env=env,
             capture_output=True, text=True)
        if probe.returncode:
            p.error("CUDA loader failed. Check NVIDIA driver, CUDA 13 Runtime and cuBLAS. " +
                    (probe.stderr.strip().splitlines() or ["unknown error"])[-1])
    if model.is_file():
        print("Checking GGUF identity. The first read can take several minutes.", file=sys.stderr)
    verified = verify(model, files, opt.max_weight_gib)
    state = dict(format=1, model=str(model), banks=files, gpu=gpu, dense=opt.dense,
                 threads=opt.threads, context=opt.context, max_weight_gib=opt.max_weight_gib,
                 identity=verified["identity"], digests=verified["banks"], engine=verified["engine"])
    path = profile_path()
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        tmp = Path(f.name)
        try:
            json.dump(state, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"Connected {model.name} ({state['engine']}). Banks: {', '.join(files) or 'none'}.")
    print("Profile saved. Run dpa chat or dpa ask \"Hello\". Model loads on first use.")
    return 0


def ask(args, interactive):
    from dpa_local import LocalModel
    p = argparse.ArgumentParser(prog="dpa chat" if interactive else "dpa ask")
    if not interactive:
        p.add_argument("prompt")
    choose = p.add_mutually_exclusive_group()
    choose.add_argument("--use", action="append", metavar="BANK")
    choose.add_argument("--base", action="store_true", help="disable banks for this call")
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--json", action="store_true", help="include hits and cache domain")
    opt = p.parse_args(args)
    cfg = load_profile()
    files = cfg["banks"]
    selected = [] if opt.base else opt.use or list(files)
    def validate(names):
        if len(set(names)) != len(names) or any(n not in files for n in names):
            raise ValueError("expected unique bank names from dpa status")
    validate(selected)
    if not 1 <= opt.tokens <= 128:
        p.error("tokens must be in 1..128 for Developer Alpha")
    model = Path(cfg["model"])
    check = verify(model, files, cfg["max_weight_gib"])
    def match(info):
        if (info["identity"] != cfg["identity"] or info["banks"] != cfg["digests"]
                or info["engine"] != cfg["engine"]):
            raise ValueError("model or bank changed. Check the files and run dpa connect again.")
    match(check)
    gpu = cfg["gpu"]
    device = tuple(gpu) if len(gpu) == 2 else gpu[0] if gpu else None
    with LocalModel(model, files, gpu=device, dense=cfg["dense"], threads=cfg["threads"],
                    context=cfg["context"], max_weight_gib=cfg["max_weight_gib"]) as worker:
        match(worker.info)
        def answer(prompt):
            result = worker.generate(prompt, banks=selected, tokens=opt.tokens)
            print(json.dumps(result, ensure_ascii=False) if opt.json else result["completion"], flush=True)
        if not interactive:
            answer(opt.prompt)
            return 0
        print("Model loaded. Each prompt starts fresh. /banks  /use NAME ...  /base  /quit", file=sys.stderr)
        while True:
            try:
                msg = input("> " if sys.stdin.isatty() else "").strip()
                if not msg:
                    continue
                if msg == "/quit":
                    break
                if msg == "/banks":
                    print("Available:", *files, "Selected:", *selected, file=sys.stderr)
                elif msg == "/base":
                    selected = []
                elif msg.split()[0] == "/use":
                    names = msg.split()[1:] or list(files)
                    validate(names)
                    selected = names
                else:
                    answer(msg)
            except EOFError:
                break
            except ValueError as exc:
                print("DPA:", exc, file=sys.stderr)
    return 0


def demo():
    from dpa import Plugin
    from extended import artifact
    m = dict(model_sha256="01"*32, tokenizer_sha256="02"*32, ple_sha256="03"*32,
             fingerprint=123, vocab=256, eos=255, entries={})
    api = Plugin(os.environ["DPA_LIB"])
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        data = artifact(m, [6, 7, 8], .125)
        (path/"pulse.dpa").write_bytes(data)
        m["entries"]["pulse"] = hashlib.sha256(data).hexdigest()
        hits = []
        for names in ([], ["pulse"], []):
            with api.prepare(path, m, names) as s:
                _, before, history = s.stage([6, 7])
                indices, count, _ = s.stage([8], history)
                if before or sum(bool(i) for i in indices) != count:
                    raise ValueError("unexpected address activation")
                hits.append(count)
        if hits != [0, 16, 0]:
            raise ValueError("demo failed")
    print("PASS  Synthetic bank, active PLE heads: 0 -> 16 -> 0. No model required.")
    return 0


def main(args):
    op, rest = args[0], args[1:]
    try:
        if op == "connect":
            return connect(rest)
        if op in ("ask", "chat"):
            return ask(rest, op == "chat")
        if op == "setup-hf":
            from trainer_setup import setup
            return setup(rest)
        if op == "demo" and rest == ["--trainer"]:
            import importlib.util
            if any(importlib.util.find_spec(x) is None for x in ("torch", "transformers", "tokenizers")):
                raise ValueError("trainer not installed. Run dpa setup-hf or set DPA_PYTHON.")
            print("Testing the CPU trainer and a temporary bank on a tiny random Qwen4 model...", file=sys.stderr)
            trial = subprocess.run([sys.executable, "-I", "-B", str(ROOT/"src/distribution/test_session.py"), "--client"],
                                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                                            OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
                                   capture_output=True, text=True)
            if trial.returncode or '"client": "PASS"' not in trial.stdout:
                raise RuntimeError(trial.stderr[-2000:] or "trainer demo failed")
            print("PASS  1 training step, 32 addresses, 16 active heads. Temporary model and bank removed.")
            return 0
        if rest:
            raise ValueError(f"unexpected options for {op}")
        if op == "demo":
            return demo()
        if op == "license":
            print((ROOT/"LICENSE").read_text(), (ROOT/"THIRD_PARTY.md").read_text(), sep="\n")
        elif op in ("--version", "-V"):
            print(VERSION)
        elif op == "devices":
            print(json.dumps(devices(), indent=2))
        elif op == "status":
            print(json.dumps(load_profile(), indent=2, ensure_ascii=False))
        return 0
    except subprocess.SubprocessError as exc:
        raise RuntimeError(f"{op} failed. Check the diagnostics above. For setup-hf, install Python venv support.") from exc
    except KeyboardInterrupt:
        return 130
