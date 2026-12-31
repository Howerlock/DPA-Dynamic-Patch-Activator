# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Opt-in, isolated CPU trainer. Model and bank data never go to pip."""
import argparse
import fcntl
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile

# Official Linux x86-64 CPU wheel hashes from download.pytorch.org/whl/cpu/torch/.
TORCH = {
    11: "8a56a8c95531ef0e454510ba8bbd9d11dc7a9000337265210b10f6bfeacdd485",
    12: "f82e2ae20c1545bb03997d1cc3143d94e14b800038669ee1aca45808a9acc338",
    13: "45025d7752dbc6b4c784c03afaee9c5f19730ce084b2e43fc9a2fe1677d9ff86",
    14: "f8481ea9088e4e5b81178a75aabdbb658bde8639bc1a15fd5d8f930abc966735",
}
PROBE = """import torch, transformers, safetensors, tokenizers
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM
print('DPA trainer ready', torch.__version__, transformers.__version__)"""


def setup(args):
    parser = argparse.ArgumentParser(prog="dpa setup-hf", description=__doc__)
    parser.add_argument("--wheelhouse", type=Path, help="local CPU wheels and dependencies, no internet")
    opt = parser.parse_args(args)
    minor = sys.version_info.minor
    if (platform.machine() != "x86_64" or sys.implementation.name != "cpython"
            or sysconfig.get_config_var("Py_GIL_DISABLED") or minor not in TORCH):
        parser.error("use standard CPython 3.11..3.14 on Linux x86-64 or set DPA_PYTHON manually")
    base = Path(os.environ.get("XDG_DATA_HOME") or Path.home()/".local/share") / "dpa"
    if not base.is_absolute():
        parser.error("XDG_DATA_HOME must be absolute")
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    current = base / "hf-alpha-050"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               PIP_CONFIG_FILE=os.devnull, PYTHONDONTWRITEBYTECODE="1")
    with (base/".setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if current.is_symlink() and (current / "bin/python").is_file():
            subprocess.run([current/"bin/python", "-I", "-B", "-c", PROBE], env=env, check=True)
            return 0
        if current.exists() or current.is_symlink():
            parser.error(f"{current} already exists but is not a usable DPA environment")
        cp = f"cp3{minor}"
        wheel = f"torch-2.11.0+cpu-{cp}-{cp}-manylinux_2_28_x86_64.whl"
        source = "https://download-r2.pytorch.org/whl/cpu/" + wheel.replace("+", "%2B")
        index = ["--index-url", "https://pypi.org/simple"]
        if opt.wheelhouse:
            local = opt.wheelhouse.resolve(strict=True)
            source = (local / wheel).resolve(strict=True).as_uri()
            index = ["--no-index", "--find-links", str(local)]
        data = Path(tempfile.mkdtemp(prefix="trainer-050-", dir=base))
        try:
            subprocess.run([sys.executable, "-I", "-m", "venv", data], check=True, env=env)
            py = data / "bin/python"
            pip = [py, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check"]
            subprocess.run([*pip, "install", "--only-binary=:all:", *index,
                            source + "#sha256=" + TORCH[minor], "transformers==5.26.0",
                            "safetensors==0.8.0", "tokenizers==0.23.3",
                            "numpy==2.3.5" if minor == 11 else "numpy==2.5.4"], env=env, check=True)
            subprocess.run([*pip, "check"], env=env, check=True)
            subprocess.run([py, "-I", "-B", "-c", PROBE], env=env, check=True)
            current.symlink_to(data.name, target_is_directory=True)
        except BaseException:
            shutil.rmtree(data, ignore_errors=True)
            raise
    print("Next: dpa demo --trainer")
    return 0
