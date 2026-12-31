# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Immutable revision transport shared by the native engine queues."""

import contextlib
import hmac
import json
import os
import re
import tempfile

from dpa_hf_serve import LIMIT, check, digest, freeze, read_bank, verify

CODE = re.compile("[a-f0-9]{64}")


def sign(cfg, values):
    return hmac.digest(bytes.fromhex(cfg["launch_key"]), json.dumps(values).encode(), "sha256").hex()


class Staging:
    def stage_selection(self, body):
        # Send only digests over engine queues. The private launch directory
        # keeps immutable revisions available across preemption and retries.
        if body.get("dpa_banks") == [] or ("dpa_banks" not in body and not self.cfg["banks"]):
            verify(self.cfg)
            domain, blobs = self.base_domain, ()
        else:
            domain, blobs = freeze(self.cfg, self.plugin, body)
        keys = []
        for raw in blobs:
            key = digest(raw)
            target = self.stage / (key + ".dpa")
            if not target.exists():
                with tempfile.NamedTemporaryFile(dir=self.stage) as tmp:
                    tmp.write(raw)
                    tmp.flush()
                    with contextlib.suppress(FileExistsError):
                        os.link(tmp.name, target)
            keys.append(key)
        info = [domain, *sorted(keys)]
        return [*info, sign(self.cfg, info)]


class Snapshots:
    def snapshot(self, hashes):
        check(len(hashes) <= 16 and len(set(hashes)) == len(hashes))
        left = LIMIT
        for code in hashes:
            check(CODE.fullmatch(code))
            data = read_bank(self.reg.stage / (code + ".dpa"), left)
            left -= len(data)
            check(digest(data) == code)
        entries = {h: h for h in hashes}
        return self.reg.plugin.prepare(
            self.reg.stage, dict(self.cfg["identity"], entries=entries), hashes
        )

    def make(self, snap):
        return self.overlay.ServingOverlay(self.layer, snap, vocab=self.cfg["identity"]["vocab"])
