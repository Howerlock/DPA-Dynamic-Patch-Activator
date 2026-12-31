# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Exercise immutable bank transport without model packages, a GPU or a server."""

import concurrent.futures
import secrets
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace


def main(kit):
    sys.path[:0] = [
        str(kit / "src" / name)
        for name in ("plugin", "engine-adapters/external", "engine-adapters/llama.cpp/runtime")
    ]
    import dpa_sglang as sg
    import dpa_vllm as vl
    from dpa import Plugin
    from dpa_queue import Staging, Snapshots
    from extended import artifact

    identity = dict(
        model_sha256="ab" * 32,
        tokenizer_sha256="bc" * 32,
        ple_sha256="cd" * 32,
        fingerprint=173,
        vocab=248320,
        eos=248319,
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        reg = Staging()
        reg.plugin = Plugin(sg.LIB)
        reg.stage = root / "staged"
        reg.stage.mkdir()
        with reg.plugin.prepare(reg.stage, dict(identity, entries={}), []) as snap:
            reg.base_domain = snap.domain
        cfg = reg.cfg = dict(
            identity=identity,
            model=tmp,
            stamps={},
            banks={},
            aliases={},
            catalog=tmp,
            stage=str(reg.stage),
            launch_key=secrets.token_hex(32),
        )
        worker = Snapshots()
        worker.reg, worker.cfg = reg, cfg
        a, b = [artifact(identity, [6, 7, 8], value) for value in (0.25, -0.25)]
        (root / "A.dpa").write_bytes(a)
        (root / "B.dpa").write_bytes(b)

        def select(names):
            return reg.stage_selection({"dpa_banks": names})

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(select, [["A", "B"], ["B", "A"]] * 12))
        assert all(x == results[0] for x in results)
        assert len(list(reg.stage.iterdir())) == 2
        base, old, new = [select(names) for names in ([], ["A"], ["B"])]
        assert len({info[0] for info in (base, old, new, results[0])}) == 4
        (root / "B.dpa").replace(root / "A.dpa")
        assert select(["A"]) == new and select([]) == base
        (root / "A.dpa").unlink()
        with worker.snapshot(old[1:-1]) as first, worker.snapshot(new[1:-1]) as second:
            assert first.domain == old[0] and second.domain == new[0]
            assert first.values() != second.values()
        assert sg.encode_key(base, "client") == "client"
        assert sg.unpack(cfg, "client") == (None, "client")
        cookies = sg.encode_key(old, ["one", "two"])
        decoded = [sg.unpack(cfg, value) for value in cookies]
        assert all(info == old[:-1] for info, _ in decoded)
        assert decoded[0][1] != decoded[1][1]
        assert decoded[0] == sg.unpack(cfg, sg.encode_key(old, "one"))
        assert decoded[0][1] != sg.unpack(cfg, sg.encode_key(new, "one"))[1]
        other = dict(cfg, launch_key=secrets.token_hex(32))
        for trusted, packet in [(other, old), (cfg, [*old[:-1], "a" * 64])]:
            assert sg.unpack(trusted, sg.encode_key(packet, None))[0] is None
            assert vl.packet(trusted, SimpleNamespace(extra_args={vl.KEY: packet})) is None
        assert vl.packet(cfg, SimpleNamespace(extra_args={vl.KEY: old})) == old[:-1]
        print("Concurrent staging, immutable snapshots, client keys and queue verification PASS")


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 2:
        sys.exit("Use python3 -I -B test_serve_queue.py KIT")
    main(Path(sys.argv[1]).resolve())
