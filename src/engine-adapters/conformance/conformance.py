# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""DPA4IN01 CPU conformance runner. Only uses the installed SDK and stdlib."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

VOCAB, EOS, FP = 248320, 248044, 0xf0123456789abcde
KEYS = ("model_sha256", "tokenizer_sha256", "ple_sha256")
FORMATS = {1: "F32", 2: "BF16", 3: "F16"}
# The accepted prefix of each step becomes history for the next.
CHUNKS = (((11, 12), 2), ((13, 13, 99, EOS), 1), ((14,), 0),
          ((14, EOS, 13, 7), 3), ((14, 15), 2), ((8, 12, 13), 3))
ZERO = (0.0,) * 128


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fp32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def encode(x, fmt):
    if fmt == 1:
        return struct.pack("<f", x)
    if fmt == 3:
        return struct.pack("<e", fp32(x))
    bits, = struct.unpack("<I", struct.pack("<f", x))
    return struct.pack("<H", (bits + 32767 + ((bits >> 16) & 1)) >> 16)


def identity(m):
    return "".join(m[k] for k in KEYS)


def header(m, n):
    return (b"DPANB001" + struct.pack("<I", 1) + bytes.fromhex(identity(m))
            + struct.pack("<QIIIIQ", FP, VOCAB, EOS, 16, 128, n))


def fixture(root):
    m = {k: sha(("DPA conformance " + k).encode()) for k in KEYS}
    m.update(fingerprint=FP, vocab=VOCAB, eos=EOS, entries={})

    # All coefficients are exactly representable in BF16.
    def vec(scale):
        return tuple(scale * (0, .5, -.125, 2**-8, 2**-11, -2**-24, 2**-25)[j % 7]
                     for j in range(128))

    a = {(3, 13, 12, 11): vec(1), (15, 13, EOS, EOS): vec(2),
         (0, 14, 13, 12): vec(-1), (8, 11, EOS, EOS): vec(.5)}
    b = {(3, 13, 12, 11): vec(.5), (4, 13, 12, 11): vec(-.25),
         (0, 14, 13, 12): vec(1), (9, 13, 12, 8): vec(4)}
    banks = {"red": a, "blue": b, "inverse": {k: tuple(-x for x in v) for k, v in a.items()}}
    for name, rows in banks.items():
        data = bytearray(header(m, len(rows)))
        for key, values in sorted(rows.items()):
            data += struct.pack("<4I", *key)
            data += b"".join(encode(v, 2) for v in values)
        (root / (name + ".dpa")).write_bytes(data)
        m["entries"][name] = sha(data)
    return m, banks


def compose(m, banks, names):
    ordered = sorted(names, key=m["entries"].get)
    hashes = b"".join(bytes.fromhex(m["entries"][k]) for k in ordered)
    domain = sha(b"DPANB001/FP32-canonical-v1/alpha=1\0" + header(m, 0) + hashes)
    rows = {}
    for name in ordered:
        for key, delta in banks[name].items():
            rows[key] = tuple(fp32(x + y) for x, y in zip(rows.get(key, ZERO), delta))
    return domain, {k: v for k, v in rows.items() if any(v)}


def base(i):
    # Exactly representable in every test precision. Negative zeros reveal
    # accidental writes even when numerical equality would hide them.
    return -0.0 if i % 17 == 0 else (i % 21 - 10) / 8


def request(m, names, fmt, chunks, shape=(16, 128)):
    data = bytearray(b"DPA4IN01" + identity(m).encode())
    data += struct.pack("<QIIIII", m["fingerprint"], m["vocab"], m["eos"],
                        fmt, len(names), len(chunks))
    for name in names:
        data += struct.pack("<32s64s", name.encode(), m["entries"][name].encode())
    planes = []
    for tokens, keep in chunks:
        data += struct.pack("<4I", len(tokens), keep, *shape)
        data += struct.pack("<%dI" % len(tokens), *tokens)
        plane = b"".join(encode(base(i), fmt) for i in range(len(tokens) * 2048))
        data += plane
        planes.append(plane)
    return bytes(data), planes


def oracle(snap, domain, rows, fmt, planes):
    require(snap.domain == domain, "unexpected Python snapshot domain " + snap.domain)
    values = snap.values()
    require(len(values) % 512 == 0 and values[:512] == bytes(512), "invalid sentinel")
    output = bytearray(b"DPA4OK01" + struct.pack("<I", 1) + domain.encode())
    history = (EOS, EOS)
    size = 4 if fmt == 1 else 2
    total = 0
    for (tokens, keep), plane in zip(CHUNKS, planes):
        ids, hits, tail = snap.stage(tokens, history)
        changed = bytearray(plane)
        prev, older = history
        count = 0
        for t, tok in enumerate(tokens):
            for head in range(16):
                key = (head, tok, prev, EOS if prev == EOS else older)
                delta = rows.get(key)
                idx = ids[16*t + head]
                require(bool(idx) == (delta is not None), "wrong address for " + str(key))
                if delta is None:
                    continue
                require(values[idx*512:(idx+1)*512] == struct.pack("<128f", *delta),
                        "wrong composed FP32 values for " + str(key))
                count += 1
                for j, d in enumerate(delta):
                    if d:
                        i = (16*t + head)*128 + j
                        changed[size*i:size*(i+1)] = encode(base(i) + d, fmt)
            older, prev = prev, tok
        require(tail == (prev, older) and hits == count, "wrong Python history or hits")
        total += hits
        output += struct.pack("<I", hits) + changed
        accepted = (history[1], history[0]) + tokens[:keep]
        history = accepted[-1], accepted[-2]
    return bytes(output), total


def check_driver(driver, root, env, payload, expected=b"", rc=0):
    p = subprocess.run([str(driver)], cwd=root, input=payload, env=env,
                       capture_output=True, timeout=10)
    require(p.returncode == rc, "driver exit %d, expected %d. %s" %
            (p.returncode, rc, p.stderr[:500].decode(errors="replace")))
    if p.stdout != expected:
        off = next((i for i, (x, y) in enumerate(zip(expected, p.stdout)) if x != y),
                   min(len(expected), len(p.stdout)))
        raise RuntimeError("reply mismatch at byte %d (expected %s, received %s)" %
                           (off, expected[off:off+8].hex(), p.stdout[off:off+8].hex()))


def compile_driver(sdk, driver):
    cmd = [os.getenv("CC", "cc"), "-std=c99", "-O2", "-fno-fast-math", "-Wall",
           "-Wextra", "-Werror", "-pedantic-errors", "-I" + str(sdk/"include"),
           str(Path(__file__).with_name("driver.c").resolve()), "-L" + str(sdk/"lib"),
           "-Wl,-rpath,$ORIGIN/../lib", "-ldpa_plugin", "-lm", "-o", str(driver)]
    subprocess.run(cmd, check=True, timeout=30)


def run(args, work, report):
    sdk = args.sdk.resolve(strict=True)
    require(sys.byteorder == "little", "requires a little-endian host")
    spec = importlib.util.spec_from_file_location("dpa", sdk/"share/dpa/python/dpa.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    api = module.Plugin(sdk/"lib/libdpa_plugin.so.1")
    if args.driver:
        driver = args.driver.resolve(strict=True)
    else:
        driver = work/"driver"
        compile_driver(sdk, driver)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(sdk/"lib") + (
        ":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    root = work/"banks"
    root.mkdir()
    m, banks = fixture(root)
    report.update(abi=1, valid=0, rejections=0, hits=0, bytes_checked=0,
                  driver=str(driver) if args.driver else "reference C99")
    arms = [(), ("red",), ("blue",), ("red", "blue"), ("blue", "red"),
            ("red", "inverse")]
    for names in arms:
        domain, rows = compose(m, banks, names)
        for fmt, label in FORMATS.items():
            report["case"] = label + "/" + ("+".join(names) or "base")
            payload, planes = request(m, names, fmt, CHUNKS)
            with api.prepare(root, m, names) as snap:
                reply, hits = oracle(snap, domain, rows, fmt, planes)
            require(bool(hits) == bool(rows), "fixture failed to exercise selected banks")
            check_driver(driver, root, env, payload, reply)
            report["valid"] += 1
            report["hits"] += hits
            report["bytes_checked"] += sum(map(len, planes))

    wrong_hash = dict(m, entries=dict(m["entries"], red="0"*64))
    foreign = dict(m, ple_sha256="0"*64)
    names = ("red",)
    valid = CHUNKS[:1]
    cases = [("wrong_digest", wrong_hash, names, valid, (16, 128), 10),
             ("foreign_ple", foreign, names, valid, (16, 128), 10),
             ("duplicate", m, names*2, valid, (16, 128), 10),
             ("bad_token", m, names, valid + (((VOCAB,), 1),), (16, 128), 11),
             ("bad_shape", m, names, valid, (32, 64), 12)]
    for label, manifest, names, chunks, shape, code in cases:
        report["case"] = label
        if code == 10:
            try:
                with api.prepare(root, manifest, names):
                    raise RuntimeError("Python accepted invalid bank")
            except ValueError:
                pass
        if code == 11:
            with api.prepare(root, manifest, names) as snap:
                try:
                    snap.stage([VOCAB])
                    raise RuntimeError("Python accepted invalid token")
                except ValueError:
                    pass
        payload, _ = request(manifest, names, 1, chunks, shape)
        check_driver(driver, root, env, payload, rc=code)
        report["rejections"] += 1
    del report["case"]
    if args.build_driver:
        with args.build_driver.open("xb") as f:
            f.write(driver.read_bytes())
            os.fchmod(f.fileno(), 0o755)
        report["saved"] = str(args.build_driver.resolve())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sdk", type=Path, required=True, help="installed SDK root")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--driver", type=Path, help="run a trusted DPA4IN01 executable")
    mode.add_argument("--build-driver", type=Path, help="save tested C99 driver at a new path")
    args = p.parse_args()
    report = {"status": "FAIL"}
    try:
        with tempfile.TemporaryDirectory(prefix="dpa-conformance-") as tmp:
            run(args, Path(tmp), report)
        report["status"] = "PASS"
    except Exception as exc:
        report["error"] = "%s: %s" % (type(exc).__name__, exc)
    print(json.dumps(report, sort_keys=True))
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    sys.exit(main())
