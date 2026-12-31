#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Recount the saved data or replay the public HTTP experiment on a local server."""
import argparse
import hashlib
import json
import random
import statistics
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARMS = ("base", "ru")


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def summarize(records):
    return (len(records), sum(x["changed"] for x in records),
            *(sum(x["verdict"] == s for x in records) for s in ("ru", "tie", "base")))


def audit(questions):
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        check(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
    ids = [q["id"] for q in questions]
    check(len(set(ids)) == len(ids) == 200, "question count")
    print("Host, subset, pairs, changed texts, RU preferred, ties, base preferred")
    for host in ("public", "native"):
        main = read(host + ".json")
        extended = {x["id"]: x for x in read(host + "512.json")}
        check([x["id"] for x in main] == ids, "pair IDs")
        check(set(extended) == {x["id"] for x in main if x["capped"]}, "extension IDs")
        for x in main + list(extended.values()):
            a, b = [x[k] for k in ARMS]
            check(a["input"] == b["input"], x["id"])
            check((a["text"].strip() != b["text"].strip()) == x["changed"], x["id"])
            check(x["capped"] == any(r["finish"] == "length" for r in (a, b)), x["id"])
            check(x["verdict"] in ("base", "ru", "tie"), "rating")
            check(bool(x.get("reason")) if x["changed"] else x["verdict"] == "tie", "review")
            if "heads" in a:
                check(a["heads"] == 0, "unexpected base match")
            if host == "public":
                for r in (a, b):
                    check(r["evaluated"] == r["input"] + r["generated"] - 1, "trace length")
        for lang in ("ru", "en"):
            part = [x for x in main if x["id"].startswith(lang)]
            check(len(part) == 100, lang)
            for subset in (False, True):
                group = [x for x in part if x["probe"] == subset]
                check(len(group) == (20 if subset else 80), "group size")
                print(host, lang, "probe" if subset else "general", *summarize(group),
                      "hit requests", sum(x["ru"]["heads"] > 0 for x in group))
            print(host, lang, *summarize(part))
        print(host, "all", *summarize(main))
        print(host, "uncapped", *summarize([x for x in main if not x["capped"]]))
        print(host, "extended", *summarize([extended.get(x["id"], x) for x in main]))
    print("Host, selection, input, median prompt/s, output/s, wall ms, RSS MiB")
    for k, rows in read("performance.json").items():
        for arm in sorted({r["arm"] for r in rows}):
            for size in (132, 608):
                group = [r for r in rows if not r["warmup"] and r["arm"] == arm and r["pp"] == size]
                check(len(group) == 6, "throughput sample count")
                check(all(r["cache"] == 0 and r["gen"] == 64 for r in group), "token budget")
                print(k, arm, size, *(round(statistics.median(r[t] for r in group), 2)
                                     for t in ("prefill", "decode", "wall", "rss")))
    for k, rows in read("load.json").items():
        check(len(rows) == 96, k)
        fields = [name for name in ("domain", "text", "probs") if name in rows[0]]
        print(k, {f: sum(x[f] for x in rows) for f in fields}, "of", len(rows))

    inputs = read("prefill.json")
    for pair in read("public.json"):
        prompt = inputs[pair["id"]]
        check(prompt["n"] == pair["ru"]["input"], "template length")
        check(sum(m[1] for m in prompt["matches"]) == pair["ru"]["prefill_heads"], "input count")
    c = read("controls.json")
    raw = c["probe"]
    check(raw["base"]["top5"] == raw["stock"]["top5"] != raw["ru"]["top5"], "clean control")
    check(c["unknown_http_status"] == 400, "bank rejection")
    check(len(c["fixed"]) == 32, "four-client probes")
    for test in c["fixed"]:
        targets = sum(r["d"] == test["q"] for r in test["rows"])
        check(sum(e[1] for e in test["events"]) == 12, "trace token count")
        check(sum(e[2] for e in test["events"]) == targets * 16, "head count")
    for query in (0, 1):
        subset = [x for x in c["fixed"] if x["q"] == query]
        refs = [[p] for p in c["single_bank_serial_top5"][query]]
        for test in subset:
            if test["i"] % 4 < 2:
                for r in test["rows"]:
                    refs[r["d"]].append(r["probs"])
        mixed = [r for t in subset if t["i"] % 4 >= 2 for r in t["rows"]]
        check(len(mixed) == 32, "mixed rows")
        print("key", query, "exact matches to own / opposite control",
              *(sum(r["probs"] in refs[r["d"] ^ i] for r in mixed) for i in (0, 1)))


def replay(args, questions):
    # The bank name is local to your server. No files, weights or URLs are fetched.
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    order = random.Random(47209)
    selections = {}
    with args.output.open("x", encoding="utf8") as stream:
        for q in questions:
            arms = list(ARMS)
            if order.randrange(2):
                arms.reverse()
            if args.only and q["id"] not in args.only:
                continue
            for arm in arms:
                payload = dict(model=args.model, messages=[dict(role="user", content=q["prompt"])],
                               chat_template_kwargs=dict(enable_thinking=False),
                               temperature=0, top_p=1, seed=42, max_tokens=args.limit,
                               cache_prompt=False, stream=False,
                               dpa_banks=[] if arm == "base" else [args.bank])
                req = urllib.request.Request(url, json.dumps(payload).encode(),
                                             {"Content-Type": "application/json"})
                with opener.open(req, timeout=240) as response:
                    domain = response.headers.get("X-DPA-Domain")
                    check(domain and selections.setdefault(arm, domain) == domain, "unknown selection")
                    check(len(set(selections.values())) == len(selections), "same selection for both arms")
                    data = json.load(response)
                result = dict(id=q["id"], arm=arm, domain=domain, choice=data["choices"][0],
                              usage=data["usage"], timings=data.get("timings"))
                print(json.dumps(result, ensure_ascii=False), file=stream, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="run HTTP replay into a new file")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--bank", default="ru")
    parser.add_argument("--model", default="local")
    parser.add_argument("--only", nargs="+", help="optional list of prompt IDs")
    parser.add_argument("--limit", type=int, choices=(160, 512), default=160)
    args = parser.parse_args()
    questions = read("prompts.json")
    if args.output:
        if args.only and not set(args.only) <= {q["id"] for q in questions}:
            parser.error("unknown prompt ID")
        replay(args, questions)
    else:
        audit(questions)
