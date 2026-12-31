# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Install this verified package for one user. No network, no shell edits."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
HOST_ONLY = (ROOT/"lib/dpa-b13815.so").is_file() and not (ROOT/"lib/libllama.so.1").exists()
NAME = "0.5.0-developer-alpha" + ("-host" if HOST_ONLY else "")
LINKS = {"lib/libdpa_plugin.so": "libdpa_plugin.so.1",
         "lib/libdpa_plugin.so.1": "libdpa_plugin.so.0.1.0"}


def check(condition, why):
    if not condition:
        raise ValueError(why)


def verify(tree, original=None):
    manifest = tree / "SHA256SUMS"
    check(not manifest.is_symlink() and manifest.is_file(), "missing SHA256SUMS")
    raw = manifest.read_bytes()
    check(original is None or raw == original, "different release at destination")
    paths = list(tree.rglob("*"))
    links = {p.relative_to(tree).as_posix(): os.readlink(p) for p in paths if p.is_symlink()}
    check(links == LINKS, "unexpected package links. Extract using tar -xzf on Linux.")
    files = {p.relative_to(tree).as_posix(): p for p in paths
             if p != manifest and not p.is_symlink() and not p.is_dir()}
    for line in raw.decode().splitlines():
        digest, sep, key = line.partition("  ./")
        check(sep and key in files, "missing or duplicate package file " + key)
        path = files.pop(key)
        check(path.is_file(), "unexpected file type " + key)
        with path.open("rb") as stream:
            check(hashlib.file_digest(stream, "sha256").hexdigest() == digest,
                  "checksum mismatch " + key)
    check(not files, "unexpected package files. Use a fresh extraction.")
    return raw


def smoke(tree):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", DPA_PYTHON=sys.executable,
               HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    for cmd in ("doctor", "self-test", "demo"):
        result = subprocess.run([tree/"dpa", cmd], env=env, capture_output=True, text=True)
        check(result.returncode == 0, f"{cmd} failed. {result.stderr or result.stdout}")
    print(result.stdout.strip())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prefix", type=Path, default=Path.home()/".local")
    p.add_argument("--check", action="store_true", help="validate the extraction only")
    p.add_argument("--uninstall", action="store_true", help="remove an unchanged managed installation")
    opts = p.parse_args()
    check(sys.version_info >= (3, 11), "Python 3.11+ required")
    check(sys.platform == "linux" and platform.machine() == "x86_64", "Linux x86-64 required")
    check(not (opts.check and opts.uninstall), "use one action at a time")
    original = verify(ROOT)
    if opts.check:
        smoke(ROOT)
        return
    prefix = opts.prefix.expanduser().resolve()
    store = prefix/"lib"/"dpa"
    dest = store/NAME
    entry = prefix/"bin"/"dpa"
    target = os.path.relpath(dest/"dpa", entry.parent)
    check(store != ROOT and ROOT not in store.parents, "choose a prefix outside the extraction")
    if not opts.uninstall:
        store.mkdir(mode=0o700, parents=True, exist_ok=True)
        entry.parent.mkdir(parents=True, exist_ok=True)
    with (store/".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        managed = entry.is_symlink() and os.readlink(entry) == target
        check(managed or not os.path.lexists(entry), f"refusing to replace {entry}. Choose another --prefix.")
        check(not dest.is_symlink(), "unexpected installation symlink")
        if opts.uninstall:
            check(managed and dest.is_dir(), "no matching managed installation")
            verify(dest, original)
            entry.unlink()
            shutil.rmtree(dest)
            print("Removed DPA. Kept profiles, optional trainer, models and banks.")
            return
        if dest.exists():
            check(managed, "installation directory already exists without a managed link")
            verify(dest, original)
            smoke(dest)
        else:
            check(not managed, "dangling link at destination")
            with tempfile.TemporaryDirectory(dir=store, prefix=".install-") as tmp:
                stage = Path(tmp)/"kit"
                shutil.copytree(ROOT, stage, symlinks=True)
                verify(stage, original)
                smoke(stage)
                stage.rename(dest)
                try:
                    entry.symlink_to(target)
                except BaseException:
                    dest.rename(stage)
                    raise
    print(f"DPA 0.5.0 Developer Alpha ready at {entry}")
    print("Next command:", "dpa" if shutil.which("dpa") == str(entry) else shlex.quote(str(entry)), "link llama-server --banks DIRECTORY" if HOST_ONLY else "connect MODEL.gguf")
    if shutil.which("dpa") != str(entry):
        print(f"Use the absolute path or add {entry.parent} to PATH. No shell settings changed.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit("DPA install: " + str(exc))
