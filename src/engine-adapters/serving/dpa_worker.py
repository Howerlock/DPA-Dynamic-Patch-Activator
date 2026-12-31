# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Single-process worker entry point for an already-loaded model."""
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from dpa_serving import ServingOverlay


class _Worker:
    def __init__(self, model, snapshot, vocab):
        if not isinstance(model, torch.nn.Module) or model.training:
            raise RuntimeError("expected a local model in eval mode")
        layers = [m for m in model.modules() if type(m).__name__ == "Qwen4ExpPLELayer"]
        if len(layers) != 1:
            raise RuntimeError("expected exactly one Qwen4ExpPLELayer in this worker")
        self._overlay = ServingOverlay(layers[0], snapshot, vocab=vocab)
        self._model = model
        self._owner = (os.getpid(), threading.get_ident())
        self._ready = True
        self._mode = None
        self._pool = None
        self._overlay._claim()

    def _close(self):
        self._ready = False
        try:
            if self._pool is not None:
                self._pool._close()
        finally:
            self._overlay._release()
            self._overlay = None
            self._model = None

    def _check(self):
        if (os.getpid(), threading.get_ident()) != self._owner:
            raise RuntimeError("worker must remain on its creating thread and process")
        if not self._ready:
            raise RuntimeError("closed, busy or failed worker")

    @contextmanager
    def requests(self, *, clear_state, device, dtype):
        """Exclusive, fresh-cache mode. A worker has at most one request pool."""
        self._check()
        if self._mode is not None:
            raise RuntimeError("worker already used or reserved")
        self._pool = _Requests(self, clear_state, device, dtype)
        self._mode = "managed"
        try:
            yield self._pool
        finally:
            self._ready = False
            try:
                self._pool._close()
            finally:
                self._pool = None

    @property
    def cache_key(self):
        if not self._ready:
            raise RuntimeError("closed, busy or failed worker")
        return self._overlay.cache_key

    @torch.inference_mode()
    def __call__(self, *args, cache_keys, **kwargs):
        """Return (model output, step statistics) on successful hook completion."""
        self._check()
        if self._mode == "managed":
            raise RuntimeError("worker reserved for managed requests")
        self._mode = "direct"
        return self._forward(args, kwargs, cache_keys)

    def _forward(self, args, kwargs, keys, observe=None, policy=None):
        self._ready = False
        # A failed call may have written engine state. Never auto-retry it.
        with self._overlay.step(cache_keys=keys, _observe=observe, _policy=policy) as stats:
            output = self._model(*args, **kwargs)
        self._ready = True
        return output, stats


@dataclass(eq=False, frozen=True, slots=True)
class Ticket:
    """Identity comparison prevents stale references after slot or ID reuse."""
    request_id: str
    slot: int
    cache_key: tuple


class _Requests:
    """Check host admission order against the PLE call. The engine owns its state."""

    def __init__(self, worker, clear_state, device, dtype):
        device = torch.device(device)
        if not callable(clear_state) or dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("expected clear_state callback and floating-point projection dtype")
        if device != torch.device("cpu") and not (device.type == "cuda" and device.index is not None):
            raise ValueError("expected cpu or explicit cuda:N")
        self._worker = worker
        self._clear_state = clear_state
        self._policy = (device, dtype)
        self._eos = worker._overlay._snapshot.eos
        self._sg = worker._overlay._sg
        # The opaque identity scopes even identical selections to this worker lifetime.
        self._key = (worker.cache_key, str(device), str(dtype), object())
        self._live = {}
        self._ids = set()
        self._slots = set()

    def admit(self, request_id, *, slot):
        """Bind a new request to one clean, fixed working slot. No prefix sharing."""
        self._worker._check()
        if type(request_id) is not str or not request_id or request_id in self._ids:
            raise ValueError("invalid or duplicate request ID")
        if type(slot) is not int or slot < int(self._sg) or slot in self._slots:
            raise ValueError("invalid or duplicate request slot")
        ticket = Ticket(request_id, slot, self._key)
        self._ids.add(request_id)
        self._slots.add(slot)
        self._live[ticket] = (self._eos, self._eos)
        return ticket

    def _retire(self, ticket, aborted):
        if type(ticket) is not Ticket or ticket not in self._live:
            raise ValueError("unknown or retired ticket")
        self._worker._ready = False
        del self._live[ticket]
        # Prevent reentry and reuse until the host confirms synchronous invalidation.
        try:
            with torch.inference_mode():
                if self._clear_state(ticket, aborted=aborted) is not True:
                    raise RuntimeError("host did not confirm state cleanup")
        except BaseException:
            self._worker._overlay._quarantine()
            raise
        self._ids.remove(ticket.request_id)
        self._slots.remove(ticket.slot)

    def release(self, ticket):
        self._worker._check()
        self._retire(ticket, False)
        self._worker._ready = True

    def abort(self, ticket):
        self._worker._check()
        self._retire(ticket, True)
        self._worker._ready = True

    def _close(self):
        errors = []
        for ticket in tuple(self._live):
            try:
                self._retire(ticket, True)
            except Exception as exc:
                errors.append(exc)
        self._clear_state = None
        if errors:
            raise ExceptionGroup("state cleanup failed, discard worker", errors)

    @torch.inference_mode()
    def __call__(self, *args, scheduled, **kwargs):
        """scheduled is [(ticket, working_slot, uncached_token_ids), ...] in packed order."""
        self._worker._check()
        rows = {}
        for ticket, slot, tokens in scheduled:
            if type(ticket) is not Ticket or ticket not in self._live or ticket in rows:
                raise ValueError("unknown, retired or duplicate ticket")
            if type(slot) is not int or ticket.slot != slot:
                raise ValueError("request slot changed")
            if type(tokens) not in (tuple, list) or not tokens or any(
                    type(i) is not int or not 0 <= i < 248320 for i in tokens):
                raise ValueError("expected nonempty list of uncached token IDs")
            rows[ticket] = tuple(tokens)
        if not rows:
            raise ValueError("empty schedule")

        next_history = {}

        def observe(chunks, slots):
            if slots is not None and slots != tuple(t.slot for t in rows):
                raise RuntimeError("scheduler and PLE state slots differ")
            for (ticket, expected), (actual, history) in zip(rows.items(), chunks, strict=True):
                if expected != tuple(actual) or history != self._live[ticket]:
                    raise RuntimeError("scheduler tokens or predecessor history differ")
                older, prev = (history[::-1] + expected[-2:])[-2:]
                next_history[ticket] = (prev, older)

        keys = [ticket.cache_key[0] for ticket in rows]
        result = self._worker._forward(args, kwargs, keys, observe, self._policy)
        self._live.update(next_history)
        return result


@contextmanager
def open_worker(model, api, bank_dir, manifest, names, *, budget=64 << 20):
    """One domain per isolated eager worker. Host authenticates the model first."""
    if manifest["vocab"] != 248320 or manifest["eos"] != 248044:
        raise ValueError("expected Qwen4-35B-A3B vocabulary and EOS")
    with api.prepare(bank_dir, manifest, names, budget=budget) as snapshot:
        worker = _Worker(model, snapshot, manifest["vocab"])
        try:
            yield worker
        finally:
            worker._close()


@contextmanager
def open_hf_worker(model, checkpoint, banks, *, library=None):
    """Bind a loaded worker to the same inspected DPA-HF-v1 checkpoint and banks."""
    from dpa_hf import Checkpoint, open_banks

    if not isinstance(checkpoint, Checkpoint):
        raise TypeError("expected a dpa_hf.inspect_checkpoint result")
    if (checkpoint.vocab, checkpoint.eos) != (248320, 248044):
        raise ValueError("unexpected vocabulary or EOS")
    expected = {"ple_layer_ids": [2], "hidden_size": 2048, "hc_count": 4,
                "ple_conv_kernel_size": 4, "ngram_vocab_size_base": 10_000_000}
    if any(checkpoint.cfg.get(k) != v for k, v in expected.items()):
        raise ValueError("unexpected Qwen4-35B-A3B PLE configuration")
    with open_banks(checkpoint, banks, library=library) as snapshot:
        worker = _Worker(model, snapshot, checkpoint.vocab)
        try:
            yield worker
        finally:
            worker._close()
