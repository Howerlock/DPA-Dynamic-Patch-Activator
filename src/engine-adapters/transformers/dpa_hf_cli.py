# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Offline DPA for trusted, local Transformers Qwen4 safetensors checkpoints."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile


def check(condition, message):
    if not condition:
        raise ValueError(message)


def unique(items):
    result = dict(items)
    check(len(items) == len(result), "duplicate JSON field")
    return result


def read_json(raw):
    value = json.loads(raw, object_pairs_hook=unique)
    check(isinstance(value, dict), "expected JSON object")
    return value


def bounded(path, limit):
    check(path.is_file() and path.stat().st_size <= limit, f"missing or oversized {path.name}")
    with path.open("rb") as f:
        data = f.read(limit + 1)
    check(len(data) <= limit, f"oversized {path.name}")
    return data


def sha(data):
    return hashlib.sha256(data).hexdigest()


def tag(label, payload):
    return sha(b"DPA-HF-v1\0" + label.encode() + b"\0" +
               json.dumps(payload, sort_keys=True, separators=(",", ":")).encode())


def stamp(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


class Checkpoint:
    def __init__(self, root, limit):
        from safetensors import safe_open
        from tokenizers import Tokenizer
        check(root.is_dir(), "expected a local checkpoint directory")
        self.root = root.resolve(strict=True)
        self.metadata = {name: stamp(self.root/name) for name in ('config.json','tokenizer.json',
                         'model.safetensors.index.json') if (self.root/name).exists()}
        raw = bounded(root/"config.json", 2 << 20)
        config = read_json(raw)
        cfg = config.get("text_config", config)
        check(isinstance(cfg, dict), "invalid text config")
        self.kind = cfg.get("model_type", config.get("model_type", "") + "_text")
        check(self.kind in ("qwen4_moe_text", "qwen4_exp_text"), "unsupported text model")
        for section in (config, cfg):
            check(not any(section.get(k) for k in ("auto_map", "quantization_config",
                  "load_in_4bit", "load_in_8bit", "trust_remote_code")), "custom or quantized checkpoint")
        self.cfg = cfg
        self.vocab = cfg["vocab_size"]
        eos = cfg["eos_token_id"]
        self.eos = eos[0] if isinstance(eos, list) and eos else eos
        check(type(self.vocab) is int and type(self.eos) is int and
              0 <= self.eos < self.vocab <= 1_048_576, "invalid EOS or table vocabulary")
        check((cfg.get("ngram_size", 3), cfg.get("heads_per_ngram", 8),
               cfg.get("ple_embed_dim", 2048)) == (3, 8, 2048) and
              len(cfg["ple_layer_ids"]) == 1, "unsupported PLE geometry")
        self.context = min(512, cfg["max_position_embeddings"])
        tok = bounded(root/"tokenizer.json", 128 << 20)
        self.tokenizer = Tokenizer.from_str(tok.decode())
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.public = self.tokenizer.get_vocab_size(with_added_tokens=True)
        check(self.eos < self.public <= self.vocab and
              set(self.tokenizer.get_vocab().values()) == set(range(self.public)),
              "expected contiguous tokenizer including EOS")

        index = root/"model.safetensors.index.json"
        single = root/"model.safetensors"
        check(index.is_file() != single.is_file(), "expected exactly one safetensors layout")
        self.index = None
        mapping = {}
        if index.is_file():
            self.index = bounded(index, 32 << 20)
            mapping = read_json(self.index)["weight_map"]
            check(isinstance(mapping, dict) and mapping, "empty weight index")
            names = sorted(set(mapping.values()))
        else:
            names = [single.name]
        check(0 < len(names) <= 2048 and all(re.fullmatch(r"model(?:-\d+-of-\d+)?\.safetensors", n)
              for n in names), "invalid safetensors filenames")
        self.files = {n: (root/n).resolve(strict=True) for n in names}
        check(all(p.is_file() for p in self.files.values()), "non-file weight path")
        self.stamps = {n: stamp(p) for n, p in self.files.items()}
        self.size = sum(s[2] for s in self.stamps.values())
        check(0 < limit <= 1024 and self.size <= limit * (1 << 30),
              "checkpoint exceeds --max-weight-gib (default 4, raise only with sufficient memory)")
        hashes = {"config.json": sha(raw)}
        if self.index:
            hashes[index.name] = sha(self.index)
        ple = {}
        tensors = {}
        for name, path in self.files.items():
            with safe_open(path, framework="pt", device="cpu") as f:
                for key in f.keys():
                    check(key not in tensors, "duplicate tensor across shards")
                    tensors[key] = name
                    if ".ple.ple_embedding." in key:
                        ple[key] = f.get_slice(key).get_shape()
            with path.open("rb") as f:
                hashes[name] = hashlib.file_digest(f, "sha256").hexdigest()
        check(not mapping or mapping == tensors, "safetensors index differs from shard contents")
        tables = {k:v for k,v in ple.items() if ".ngram_embedding." in k}
        prefixes = {k.split(".ngram_embedding.")[0] for k in tables}
        parts = [k.split(".ngram_embedding.")[1] for k in tables]
        check(len(prefixes) == 1 and all(len(v) == 2 and v[1] == 128 for v in tables.values())
              and (parts == ["weight"] or
                   set(parts) == {f"shard_{i}.weight" for i in range(len(parts))}),
              "missing or invalid PLE table")
        model_id = tag("model", hashes)
        # The full checkpoint digest commits to every PLE byte. Include layout and domain.
        ple_id = tag("ple", [model_id, self.kind, cfg["ple_layer_ids"], ple])
        fp = int(tag("address", [ple_id, self.vocab, self.eos, 3, 16, 128])[:16], 16)
        self.identity = dict(model_sha256=model_id, tokenizer_sha256=sha(tok),
                             ple_sha256=ple_id, fingerprint=fp, vocab=self.vocab, eos=self.eos)
        self.verify()

    def verify(self):
        check(self.metadata == {n: stamp(self.root/n) for n in self.metadata},
              "checkpoint metadata changed during use")
        check(self.stamps == {n: stamp(p) for n,p in self.files.items()} and
              all((self.root/n).resolve(strict=True)==p for n,p in self.files.items()), "checkpoint changed during use")

    def load(self, device):
        import torch
        if self.kind == "qwen4_moe_text":
            from transformers.models.qwen4_moe.modeling_qwen4_moe import (
                Qwen4MoeForCausalLM as Model, Qwen4MoeTextConfig as Config)
        else:
            from transformers.models.qwen4_exp.modeling_qwen4_exp import (
                Qwen4ExpForCausalLM as Model, Qwen4ExpTextConfig as Config)
        from dpa_transformers import _embedding
        check(device == "cpu" or torch.cuda.is_available(), "CUDA unavailable")
        self.verify()
        # No custom generation code, adapter config, pickle fallback or remote model IDs.
        with tempfile.TemporaryDirectory() as tmp:
            for name, path in self.files.items():
                (Path(tmp)/name).symlink_to(path)
            if self.index:
                (Path(tmp)/"model.safetensors.index.json").write_bytes(self.index)
            (Path(tmp)/"generation_config.json").write_text("{}")
            model, info = Model.from_pretrained(
                tmp, config=Config.from_dict(dict(self.cfg)), local_files_only=True, use_safetensors=True,
                dtype="auto", attn_implementation="eager", experts_implementation="eager",
                output_loading_info=True)
        check(not any(info.values()), "incomplete or mismatched checkpoint tensors")
        model.eval().requires_grad_(False)
        layer = _embedding(model)
        check((layer.unigram_vocab_size, layer.eos_token_id) == (self.vocab, self.eos),
              "loaded model geometry differs from identity")
        self.verify()
        return model.to(device)

    def encode(self, text):
        check(isinstance(text, str) and text.strip() and len(text) <= 16384, "invalid text")
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        check(0 < len(ids) <= self.context and all(0 <= t < self.public for t in ids),
              "invalid token sequence or over context limit")
        return ids


def positives(cp, path):
    rows, keys = [], {}
    for line in bounded(path, 4 << 20).decode().splitlines():
        check(len(rows) < 256 and 0 < len(line) <= 65536, "JSONL sample or line limit")
        pair = read_json(line)
        check(set(pair) == {"prompt", "answer"}, "expected positive prompt and answer only")
        prompt, answer = cp.encode(pair["prompt"]), cp.encode(pair["answer"])
        ids = prompt + answer
        check(len(ids) <= cp.context, "positive example exceeds context limit")
        rows.append((ids, len(prompt)))
        prev = older = cp.eos
        for i, token in enumerate(ids[:-1]):
            if i >= len(prompt)-1:
                for h in range(16):
                    keys[h, token, prev, cp.eos if prev == cp.eos else older] = None
                check(len(keys) <= 65536, "more than 4096 distinct prediction contexts")
            older, prev = prev, token
    check(rows, "empty data")
    return rows, tuple(keys)


def prepare(api, cp, root, name, digest):
    return api.prepare(root, dict(cp.identity, entries={name: digest}), [name])


def train(cp, args, api):
    import torch
    from dpa_transformers import trainable
    out = args.output
    check(out.suffix == ".dpa" and out.parent.is_dir() and not os.path.lexists(out),
          "output must be a new .dpa file in an existing directory")
    check(0 < args.lr <= 1 and 1 <= args.epochs <= 8, "invalid learning rate or epochs")
    rows, keys = positives(cp, args.data)
    check(len(rows) * args.epochs <= 1024, "more than 1024 steps")
    model = cp.load(args.device)
    losses = []
    with trainable(model, keys) as trainer:
        for _ in range(args.epochs):
            for ids, start in rows:
                trainer.delta.grad = None
                loss = trainer.positive_loss(ids, start)
                check(loss.requires_grad, "no active DPA row")
                loss.backward()
                torch.nn.utils.clip_grad_norm_([trainer.delta], 1.0, error_if_nonfinite=True)
                with torch.no_grad():
                    trainer.delta.sub_(trainer.delta.grad, alpha=args.lr).clamp_(-1, 1)
                losses.append(float(loss.detach()))
        raw = trainer.export(cp.identity, public_vocab=cp.public)
    cp.verify()
    digest = sha(raw)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        candidate = Path(tmp)/"candidate.dpa"
        with candidate.open("xb") as file:
            file.write(raw)
            file.flush()
            os.fsync(file.fileno())
        with prepare(api, cp, tmp, "candidate", digest):
            pass
        os.link(candidate, out)  # atomic, no replacement
    return dict(output=str(out), sha256=digest, steps=len(losses), examples=len(rows),
                mean_step_nll=math.fsum(losses)/len(losses), addresses=len(keys))


def run(cp, args, api):
    import torch
    from dpa_transformers import attach
    prompt = cp.encode(args.prompt)
    check(1 <= args.max_new_tokens <= 128 and len(prompt) + args.max_new_tokens <= cp.context,
          "prompt and requested continuation exceed limit")
    raw = bounded(args.bank, 32 << 20)
    digest = sha(raw)
    check(args.sha256 is None or args.sha256 == digest, "bank SHA-256 mismatch")
    generated = []
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp)/"selected.dpa").write_bytes(raw)
        with prepare(api, cp, tmp, "selected", digest) as snap:
            model = cp.load(args.device)
            with attach(model, snap) as active, torch.no_grad():
                cache = None
                tokens = list(prompt)
                # Single-token model calls avoid FP32 batch prefix drift.
                for position in range(len(prompt) + args.max_new_tokens - 1):
                    result = model(torch.tensor([[tokens[position]]], device=args.device), cache=cache, use_cache=True)
                    cache = result.cache
                    check(cache is not None, "missing dynamic cache")
                    if position + 1 < len(prompt):
                        continue
                    scores = result.logits[0,-1,:cp.public]
                    check(bool(scores.isfinite().all()), "nonfinite logits")
                    token = int(scores.argmax())
                    if token == cp.eos:
                        break
                    generated.append(token)
                    tokens.append(token)
                cp.verify()
                return dict(text=cp.tokenizer.decode(generated, skip_special_tokens=True),
                            generated_tokens=len(generated), hits=active.hits, sha256=digest)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="dpa hf")
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("inspect", "train", "run"):
        p = actions.add_parser(action)
        p.add_argument("model_dir", type=Path)
        p.add_argument("--max-weight-gib", type=int, default=4, help="weight file budget, default 4 GiB")
        if action != "inspect":
            p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        if action == "train":
            p.add_argument("--data", required=True, type=Path)
            p.add_argument("--output", required=True, type=Path)
            p.add_argument("--epochs", default=1, type=int)
            p.add_argument("--lr", default=.05, type=float)
        if action == "run":
            p.add_argument("--bank", required=True, type=Path)
            p.add_argument("--sha256", help="independently trusted bank SHA-256")
            p.add_argument("--prompt", required=True)
            p.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args(argv)
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                      TOKENIZERS_PARALLELISM="false")
    try:
        cp = Checkpoint(args.model_dir, args.max_weight_gib)
        if args.action == "inspect":
            answer = dict(identity=cp.identity, scheme="DPA-HF-v1", model_type=cp.kind,
                          public_vocab=cp.public, weight_bytes=cp.size, context_limit=cp.context)
        else:
            from dpa import Plugin
            api = Plugin(Path(os.environ["DPA_LIB"]).resolve(strict=True))
            answer = (train if args.action == "train" else run)(cp, args, api)
        print(json.dumps(answer, ensure_ascii=False, allow_nan=False))
    except Exception as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
