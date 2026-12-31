# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Check a local Transformers serve running the DPA Trainer Russian fixture."""

import argparse
import http.client
import json
import re

CASES = (
    ("Дождь стучит по", "крыше"),
    ("Снег лежит на", "ветках"),
    ("Кот уснул у", "окна"),
)


def query(port, prompt, enabled):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=90)
    body = dict(
        prompt=prompt,
        max_tokens=1,
        temperature=0,
        dpa_banks=["ru-smoke"] if enabled else [],
    )
    try:
        conn.request(
            "POST",
            "/v1/completions",
            json.dumps(body),
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(
                f"HTTP {response.status}. Check the model and bank catalog."
            )
        domain = response.getheader("X-DPA-Domain", "")
        if not re.fullmatch("[0-9a-f]{64}", domain):
            raise RuntimeError("missing DPA domain. Check server activation.")
        text = json.loads(response.read(1 << 20))["choices"][0]["text"]
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("empty completion")
        return domain, text
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("expected a TCP port")
    domains = None
    for prompt, target in CASES:
        before, active, after = [
            query(args.port, prompt, enabled) for enabled in (False, True, False)
        ]
        pair = before[0], active[0]
        if (
            before != after
            or pair[0] == pair[1]
            or active[1].strip() != target
            or before[1] == active[1]
        ):
            raise RuntimeError(
                f"unexpected selection, completion or base restoration for {prompt!r}"
            )
        if domains is not None and domains != pair:
            raise RuntimeError("unexpected bank revision during the test")
        domains = pair
        print(prompt, "|", before[1], "→", active[1], "→", after[1])
    print("PASS | 3 prompts, 9 HTTP requests, 2 domains")


if __name__ == "__main__":
    main()
