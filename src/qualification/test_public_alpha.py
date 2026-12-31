# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Maintainer check of the public archive with a separate, stock Transformers CLI."""

import argparse
import contextlib
import hashlib
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time


def api(port, path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        c.request(
            "GET" if body is None else "POST",
            path,
            None if body is None else json.dumps(body),
            {"Content-Type": "application/json"},
        )
        r = c.getresponse()
        return r.status, r.getheader("X-DPA-Domain"), json.loads(r.read())
    finally:
        c.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kit", type=Path)
    parser.add_argument("cli", type=Path)
    parser.add_argument("--wheelhouse", type=Path)
    parser.add_argument("--trainer-data", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("assertions required")
    kit = args.kit.resolve(strict=True)
    cli = args.cli.absolute()
    assert cli.name == "transformers"
    with tempfile.TemporaryDirectory(prefix="dpa first run ") as folder:
        home = Path(folder)
        # A fresh trainer is the default. Reuse only explicit QA data directories.
        env = dict(
            os.environ,
            HOME=folder,
            XDG_CONFIG_HOME=str(home / ".config"),
            XDG_DATA_HOME=str(args.trainer_data or (home / ".local/share")),
            CUDA_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            HF_HUB_OFFLINE="1",
            HF_HOME=str(home / ".cache/hf"),
            PYTHONDONTWRITEBYTECODE="1",
            PATH=str(home / "tools") + ":" + str(cli.parent) + ":" + os.environ["PATH"],
        )
        # Keep the wheelhouse Python separate from the serving CLI's interpreter.
        (home / "tools").mkdir()
        (home / "tools/python3").symlink_to(sys.executable)
        env.pop("DPA_PYTHON", None)
        env.pop("DPA_EXTERNAL_CONFIG", None)

        def call(*cmd, fail=False):
            p = subprocess.run(cmd, cwd=home, env=env, capture_output=True, text=True, timeout=420)
            if (p.returncode != 0) != fail:
                print(p.stdout[-1500:], p.stderr[-1800:], flush=True)
                raise AssertionError((p.returncode, cmd, fail))
            return p.stdout

        prefix = home / "install"
        install = kit / "install.sh"
        call(install, "--check")
        call(install, "--prefix", prefix)
        dpa = prefix / "bin/dpa"
        installed = dpa.resolve().parent
        assert "PASS" in call(dpa, "demo")
        assert json.loads(call(dpa, "doctor", cli))["selection"] == "dpa_banks"
        if args.wheelhouse:
            assert "DPA trainer ready" in call(
                dpa, "setup-hf", "--wheelhouse", args.wheelhouse.resolve()
            )
        elif not args.trainer_data:
            parser.error("supply --wheelhouse or --trainer-data for offline qualification")
        print("Install and trainer probe PASS", flush=True)
        demo = home / "первый запуск"
        call(dpa, "demo", "--example", installed / "unexpected", fail=True)
        assert not (installed / "unexpected").exists()
        call(dpa, "demo", "--example", demo)
        model = demo / "model"
        banks = demo / "banks"
        ref = json.loads((demo / "reference.json").read_text())

        def fingerprint():
            return {
                f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                for f in [*model.iterdir(), cli, banks / "sample.dpa"]
            }

        before = fingerprint()
        assert before["sample.dpa"] == ref["sha256"]
        call(dpa, "demo", "--example", demo, fail=True)
        call(dpa, "demo", "--check-api", demo, "--port", "0", fail=True)
        call(
            dpa,
            "train",
            model,
            "--data",
            demo / "examples.jsonl",
            "--output",
            banks / "sample.dpa",
            fail=True,
        )
        verified = json.loads(
            call(dpa, "verify", model, "--bank", "sample=" + str(banks / "sample.dpa"))
        )
        assert verified["catalog_verified"] and verified["combined_domain"] == ref["sample"]
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        script = r"""set -euo pipefail
previous=$PATH
source "$1" transformers --banks "$2" --trace
test "$previous" = "$PATH"
shift 2
transformers "$@"
"""
        flags = [
            "serve",
            str(model),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--device",
            "cpu",
            "--attn-implementation",
            "eager",
            "--dtype",
            "float32",
        ]
        trace = home / "server.log"
        print("Trained example and verified bank PASS", flush=True)
        with trace.open("w") as f:
            p = subprocess.Popen(
                [
                    "/bin/bash",
                    "--noprofile",
                    "--norc",
                    "-c",
                    script,
                    "_",
                    installed / "activate",
                    banks,
                    *flags,
                ],
                cwd=home,
                env=env,
                stdout=f,
                stderr=f,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            stop = None
            try:
                end = time.monotonic() + 190
                while p.poll() is None and time.monotonic() < end:
                    try:
                        if api(port, "/health")[2]["status"] == "ok":
                            break
                    except (OSError, http.client.HTTPException):
                        pass
                    time.sleep(0.4)
                else:
                    raise RuntimeError("stock server did not become ready")

                def child(pid):
                    (pid,) = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
                    return int(pid)

                stop = child(p.pid)
                host = child(stop)
                assert Path(f"/proc/{host}/cmdline").read_bytes().split(b"\0")[1:-1] == list(
                    map(os.fsencode, [cli, *flags])
                )
                result = call(dpa, "demo", "--check-api", demo, "--port", str(port))
                assert "PASS" in result
                print(result, flush=True)
                path = "/v1/completions"
                request = json.loads((demo / "sample.json").read_text())
                assert api(port, path, dict(request, dpa_banks=["own"]))[0] == 400
                data = demo / "my-data.jsonl"
                data.write_text(json.dumps(dict(prompt=request["prompt"], answer="word144")) + "\n")
                own = banks / "own.dpa"
                training = json.loads(
                    call(dpa, "train", model, "--data", data, "--epochs", "4", "--output", own)
                )
                own_info = json.loads(call(dpa, "verify", model, "--bank", "own=" + str(own)))
                status, domain, reply = api(port, path, dict(request, dpa_banks=["own"]))
                assert (
                    status == 200
                    and domain == own_info["combined_domain"]
                    and domain not in (ref["base"], ref["sample"])
                )
                assert training["steps"] == 4 and training["addresses"] == 16 and child(stop) == host
                assert "PASS" in call(dpa, "demo", "--check-api", demo, "--port", str(port))
                # Even HTTP 200 must not pass an incorrect reference.
                invalid = home / "stale"
                invalid.mkdir()
                (invalid / "reference.json").write_text(json.dumps(dict(ref, sample=domain)))
                call(dpa, "demo", "--check-api", invalid, "--port", str(port), fail=True)
                assert fingerprint() == before and child(stop) == host
            except BaseException:
                print(trace.read_text(errors="replace")[-2300:], flush=True)
                raise
            finally:
                if p.poll() is None:
                    with contextlib.suppress(ProcessLookupError):
                        if stop:
                            os.kill(stop, signal.SIGTERM)
                        else:
                            os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=50)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
                    raise
        log = trace.read_text(errors="replace")
        assert log.count("DPA attached: transformers serve pid=") == 1 and log.count("hits=16") >= 3
        assert p.returncode in (0, 143, -15)
        call(install, "--prefix", prefix, "--uninstall")
        assert not dpa.is_symlink() and own.is_file() and fingerprint() == before
        print(
            json.dumps(
                dict(
                    result="PASS",
                    api="transformers serve",
                    new_bank_while_running=True,
                    changed_reference_rejected=True,
                    host_argv_unchanged=True,
                    host_loads=1,
                    own=reply["choices"][0]["text"],
                    hits16=log.count("hits=16"),
                    model_unchanged=True,
                    uninstall_kept_data=True,
                    offline_setup=bool(args.wheelhouse),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
