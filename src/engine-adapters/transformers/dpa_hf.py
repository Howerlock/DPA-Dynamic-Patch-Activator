# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Context-managed local Transformers inference and shared DPA-HF-v1 snapshots."""
from collections.abc import Mapping
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
import threading
from types import MappingProxyType

from dpa import Plugin
from dpa_hf_cli import Checkpoint, bounded, check, sha


def inspect_checkpoint(model_dir, *, max_weight_gib=4):
    """Compute the same offline DPA-HF-v1 identity used by the CLI."""
    return Checkpoint(Path(model_dir), max_weight_gib)


def _plugin(library):
    path = library if library is not None else os.environ.get("DPA_LIB")
    check(path, "provide library= or set DPA_LIB to libdpa_plugin.so.1")
    return Plugin(Path(path).resolve(strict=True))


def _prepare(cp, banks, plugin):
    cp.verify()
    if isinstance(banks, (str, os.PathLike)):
        banks = [banks]
    pinned = isinstance(banks, Mapping)
    check(isinstance(banks, (list, tuple, Mapping)) and 1 <= len(banks) <= 16,
          "expected one to sixteen bank paths or a path-to-SHA256 mapping")
    remaining = 32 << 20
    entries = {}
    # Stage exact bytes under generated names. Paths and basenames never enter the registry.
    with tempfile.TemporaryDirectory() as tmp:
        for path in banks:
            data = bounded(Path(path), remaining)
            remaining -= len(data)
            digest = sha(data)
            check(not pinned or banks[path] == digest, "bank SHA-256 mismatch")
            check(digest not in entries, "duplicate bank content")
            entries[digest] = digest
            (Path(tmp)/(digest + ".dpa")).write_bytes(data)
        return plugin.prepare(tmp, dict(cp.identity, entries=entries), sorted(entries))


@contextmanager
def open_banks(checkpoint, banks, *, library=None):
    """Keep the immutable snapshot alive while a serving adapter owns its requests."""
    check(isinstance(checkpoint, Checkpoint), "expected inspect_checkpoint result")
    with _prepare(checkpoint, banks, _plugin(library)) as snapshot:
        yield snapshot


class _Session:
    def __init__(self, cp, plugin, model, snapshot, device):
        from transformers import PreTrainedTokenizerFast
        from dpa_transformers import attach

        self._thread = threading.get_ident()
        self._cp = cp
        self._plugin = plugin
        self._model = model
        self._device = device
        self._tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=cp.tokenizer, clean_up_tokenization_spaces=False,
            model_input_names=["input_ids", "attention_mask"], model_max_length=cp.context)
        self._snapshot = snapshot
        self._depth = 0
        self._generating = False
        self._hooks = []
        self._active = attach(model, snapshot)
        try:
            self._active.__enter__()
            self._hooks.append(model.register_forward_pre_hook(self._before, prepend=True))
            self._hooks.append(model.register_forward_hook(self._after, always_call=True))
        except BaseException:
            self._close()
            raise

    def _check(self):
        check(self._snapshot is not None, "closed DPA session")
        check(threading.get_ident() == self._thread, "DPA session belongs to another thread")

    def _before(self, module, args):
        self._check()
        self._depth += 1

    def _after(self, module, args, output):
        if threading.get_ident() == self._thread:
            self._depth -= 1

    @property
    def model(self):
        self._check()
        return self._model

    @property
    def tokenizer(self):
        self._check()
        return self._tokenizer

    @property
    def domain(self):
        self._check()
        return self._snapshot.domain

    @property
    def identity(self):
        self._check()
        return MappingProxyType(dict(self._cp.identity))

    @property
    def hits(self):
        """Cumulative matched heads since the most recent selection."""
        self._check()
        return self._active.hits

    def select(self, banks):
        """Replace the current selection and invalidate all previously issued caches."""
        from dpa_transformers import attach

        self._check()
        check(self._depth == 0 and not self._generating, "switch only between requests")
        candidate = _prepare(self._cp, banks, self._plugin)
        try:
            # Validate everything before disturbing the old session.
            replacement = attach(self._model, candidate)
            self._active.close()
            try:
                replacement.__enter__()
            except BaseException:
                # An unexpected registration failure must not leave an unpatched live session.
                self._close()
                raise
        except BaseException:
            candidate.close()
            raise
        old = self._snapshot
        self._snapshot, self._active = candidate, replacement
        old.close()

    def generate(self, prompt, *, max_new_tokens=32):
        """Raw continuation, tokenwise greedy decoding with a fresh dynamic cache."""
        import torch

        self._check()
        check(self._depth == 0 and not self._generating, "nested request")
        ids = self._cp.encode(prompt)
        start = len(ids)
        check(type(max_new_tokens) is int and 1 <= max_new_tokens <= 128 and
              start + max_new_tokens <= self._cp.context, "generation length exceeds limit")
        self._generating = True
        try:
            self._cp.verify()
            cache = None
            with torch.no_grad():
                for i in range(start + max_new_tokens - 1):
                    token = torch.tensor([[ids[i]]], device=self._device)
                    out = self._model(token, cache=cache, use_cache=True)
                    cache = out.cache
                    check(cache is not None, "missing dynamic cache")
                    if i + 1 < start:
                        continue
                    scores = out.logits[0, -1, :self._cp.public]
                    check(bool(scores.isfinite().all()), "nonfinite logits")
                    sample = int(scores.argmax())
                    if sample == self._cp.eos:
                        break
                    ids.append(sample)
            self._cp.verify()
            return self._cp.tokenizer.decode(ids[start:], skip_special_tokens=True)
        finally:
            self._generating = False

    def _close(self):
        if self._snapshot is not None:
            for hook in self._hooks:
                hook.remove()
            self._hooks.clear()
            self._active.close()
            self._snapshot.close()
            self._active = self._snapshot = self._model = self._tokenizer = self._cp = None


@contextmanager
def open_model(model_dir, banks, *, library=None, device="cpu", max_weight_gib=4):
    """Load once, then use generate() or the model/tokenizer pair and select() between calls."""
    check(device in ("cpu", "cuda"), "expected cpu or cuda")
    cp = inspect_checkpoint(model_dir, max_weight_gib=max_weight_gib)
    plugin = _plugin(library)
    with _prepare(cp, banks, plugin) as initial:
        runtime = _Session(cp, plugin, cp.load(device), initial, device)
        try:
            yield runtime
        finally:
            runtime._close()
