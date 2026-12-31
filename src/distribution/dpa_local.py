# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""DPA offline SDK. Use after sourcing activate in an extracted DPA kit."""
import json
import math
import os
from pathlib import Path
import re
import selectors
import subprocess
import sys
import threading
import time

_CLI = Path(__file__).resolve().parents[2] / "dpa"


def _command(gpu, dense, *, gguf=False):
    if not _CLI.is_file():
        raise RuntimeError("use dpa_local from the extracted kit")
    if dense and not gpu:
        raise ValueError("dense requires an explicit GPU UUID")
    if gpu is None:
        return [str(_CLI)]
    def valid(value):
        return type(value) is str and re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", value)
    if type(gpu) is tuple:
        if not gguf or dense or "DPA_DENSE_LAYERS" in os.environ:
            raise ValueError("two GPUs require a GGUF file and no dense override")
        if len(gpu) != 2 or not all(map(valid, gpu)) or gpu[0].lower() == gpu[1].lower():
            raise ValueError("expected two distinct full GPU UUIDs")
        return [str(_CLI), "cuda-pair", ",".join(gpu)]
    if not valid(gpu):
        raise ValueError("expected one full GPU UUID or a tuple of two for GGUF")
    return [str(_CLI), "cuda-dense" if dense else "cuda", gpu]


def _env():
    return {**os.environ, "DPA_PYTHON": os.environ.get("DPA_PYTHON") or sys.executable,
            "HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": ""}


def train(model, data, output, *, gpu=None, epochs=1, lr=.05, max_weight_gib=4):
    """Write one new DPANB001 from local positive JSONL pairs and a trusted HF checkpoint."""
    if not Path(model).is_dir():
        raise ValueError("training requires a supported local HF checkpoint directory")
    cmd = _command(gpu, False) + ["train", str(Path(model).resolve()), "--data", str(Path(data).resolve()),
          "--output", str(Path(output).absolute()), "--epochs", str(epochs), "--lr", str(lr),
          "--max-weight-gib", str(max_weight_gib)]
    return json.loads(subprocess.check_output(cmd, env=_env()))


class LocalModel:
    """One serial worker per context manager. Each generate starts from a fresh cache."""

    def __init__(self, model, banks=None, *, gpu=None, dense=False, raw=False,
                 threads=8, context=2048, max_weight_gib=4, timeout=900):
        self._owner = os.getpid()
        self._lock = threading.Lock()
        self._child = None
        self._id = 0
        self._timeout = float(timeout)
        if not 0 < self._timeout <= 86400 or not math.isfinite(self._timeout):
            raise ValueError("timeout in seconds must be in (0, 86400]")
        path = Path(model).resolve(strict=True)
        if path.is_dir() and (dense or raw):
            raise ValueError("HF uses raw text and whole-model placement by default")
        self._args = _command(gpu, dense, gguf=path.is_file()) + ["session", str(path), "--threads", str(threads),
                       "--context", str(context), "--max-weight-gib", str(max_weight_gib)]
        if raw:
            self._args.append("--raw")
        self._aliases = set()
        for alias, bank in ({} if banks is None else banks).items():
            if type(alias) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", alias):
                raise ValueError("invalid bank alias")
            self._aliases.add(alias)
            self._args.extend(("--bank", alias + "=" + str(Path(bank).resolve(strict=True))))
        self._engine = "transformers" if path.is_dir() else "llama.cpp"
        self._profile = ("cpu" if gpu is None else "cuda" if path.is_dir()
                         else "cuda-pair" if type(gpu) is tuple else "cuda-dense" if dense else "cuda-ple")
        self.info = None

    def _same_process(self):
        if self._owner != os.getpid():
            raise RuntimeError("create a separate worker in each process")

    def _exchange(self, payload=b""):
        child = self._child
        end = time.monotonic() + self._timeout
        buf = bytearray()
        with selectors.DefaultSelector() as poll:
            if payload:
                poll.register(child.stdin, selectors.EVENT_WRITE)
            else:
                poll.register(child.stdout, selectors.EVENT_READ)
            while True:
                remaining = end - time.monotonic()
                if remaining <= 0 or not poll.select(remaining):
                    raise TimeoutError("DPA worker timeout")
                if payload:
                    # Keep each write within PIPE_BUF. No other writer owns this pipe.
                    size = os.write(child.stdin.fileno(), payload[:4096])
                    payload = payload[size:]
                    if not payload:
                        poll.unregister(child.stdin)
                        poll.register(child.stdout, selectors.EVENT_READ)
                    continue
                data = os.read(child.stdout.fileno(), 65536)
                if not data:
                    raise RuntimeError("DPA worker exited before replying")
                buf += data
                if len(buf) > 4 << 20:
                    raise RuntimeError("oversized worker reply")
                if b"\n" in data:
                    if buf.count(b"\n") != 1 or not buf.endswith(b"\n"):
                        raise RuntimeError("unexpected worker output")
                    reply = json.loads(buf)
                    if type(reply) is not dict:
                        raise RuntimeError("invalid worker reply")
                    return reply

    def __enter__(self):
        self._same_process()
        with self._lock:
            if self._child is not None:
                raise RuntimeError("worker already open")
            self._child = subprocess.Popen(self._args, env=_env(), stdin=subprocess.PIPE,
                                           stdout=subprocess.PIPE, bufsize=0)
            try:
                info = self._exchange()
                if (info.get("ready") is not True or info.get("engine") != self._engine or
                        info.get("profile") != self._profile or set(info["banks"]) != self._aliases):
                    raise RuntimeError("unexpected DPA worker or catalog")
                self.info = info
            except BaseException:
                self._stop()
                raise
            return self

    def generate(self, prompt, *, banks=(), tokens=32):
        self._same_process()
        if (type(prompt) is not str or not prompt.strip() or len(prompt)>16384 or
                type(tokens) is not int or not 1 <= tokens <= 128 or
                type(banks) not in (tuple, list) or
                any(type(n) is not str or n not in self._aliases for n in banks) or
                len(set(banks)) != len(banks)):
            raise ValueError("invalid prompt, generation budget or bank selection")
        with self._lock:
            if self._child is None:
                raise RuntimeError("open the worker with a context manager")
            self._id += 1
            line = json.dumps(dict(id=self._id, prompt=prompt, banks=banks, tokens=tokens),
                              ensure_ascii=False).encode("utf8") + b"\n"
            if len(line) > 65536:
                raise ValueError("request exceeds 64 KiB")
            try:
                reply = self._exchange(line)
                if reply.get("id") != self._id:
                    raise RuntimeError("mismatched worker reply")
                if "error" not in reply and not (isinstance(reply.get("completion"), str)
                        and type(reply.get("hits")) is int and reply["hits"] >= 0
                        and re.fullmatch("[0-9a-f]{64}", reply.get("domain", ""))):
                    raise RuntimeError("incomplete worker reply")
            except BaseException:
                self._stop()
                raise
            if "error" in reply:
                raise ValueError(reply["error"])
            return reply

    def _stop(self):
        child, self._child = self._child, None
        if child is not None:
            child.stdin.close()
            child.stdout.close()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()

    def __exit__(self, *exc):
        self._same_process()
        with self._lock:
            self._stop()
