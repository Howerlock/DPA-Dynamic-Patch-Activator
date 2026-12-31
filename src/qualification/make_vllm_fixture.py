# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Offline three-block Qwen4Exp fixture with full native PLE input geometry."""

import json
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpForCausalLM,
    Qwen4ExpTextConfig,
)


def make(root, *, sglang=False, qsa=False):
    root.mkdir()
    torch.manual_seed(91)
    config = Qwen4ExpTextConfig(
        output_gate_type="silu",
        num_hidden_layers=3,
        num_experts=8,
        num_experts_per_tok=2,
        max_position_embeddings=2048,
        layer_types=["linear_attention", "linear_attention", "indexed_attention"],
        ple_layer_ids=[2],
        ple_embed_dim=2048,
        ngram_vocab_size_base=257,
        split_ngram_parts=1,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 1000000.0,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
        },
        attn_implementation="eager",
        experts_implementation="eager",
        pad_token_id=248317,
        bos_token_id=248318,
        eos_token_id=248319,
    )
    torch.set_default_dtype(torch.bfloat16)
    model = Qwen4ExpForCausalLM(config).eval().requires_grad_(False)
    print("params", sum(p.numel() for p in model.parameters()), flush=True)
    model.save_pretrained(root)
    if sglang:
        # SGLang uses the conditional model entry even for language-only
        # exports. Remove the synthetic QSA indexer for the dense fixture.
        if not qsa:
            from safetensors import safe_open
            from safetensors.torch import save_file

            weights_path = root / "model.safetensors"
            with safe_open(weights_path, framework="pt", device="cpu") as f:
                weights = {k: f.get_tensor(k) for k in f.keys() if ".self_attn.indexer." not in k}
                assert len(f.keys()) - len(weights) == 3
                save_file(weights, root / "dense.tmp", metadata={"format": "pt"})
            (root / "dense.tmp").replace(weights_path)
        path = root / "config.json"
        text = json.loads(path.read_text())
        text.pop("architectures")
        text["full_attention_interval"] = 3
        if not qsa:
            text["layer_types"][-1] = "full_attention"
            for key in list(text):
                if key.startswith("indexer_"):
                    del text[key]
        cfg = dict(
            architectures=["Qwen4ExpForConditionalGeneration"],
            model_type="qwen4_exp",
            dtype="bfloat16",
            text_config=text,
            tie_word_embeddings=False,
            bos_token_id=text["bos_token_id"],
            eos_token_id=text["eos_token_id"],
            pad_token_id=text["pad_token_id"],
            vision_config=dict(
                depth=1,
                hidden_size=128,
                num_heads=4,
                intermediate_size=256,
                out_hidden_size=2048,
                deepstack_visual_indexes=[],
            ),
            language_model_only=True,
        )
        path.write_text(json.dumps(cfg, indent=2) + "\n")
        if not qsa:
            print("SGLang fixture parameters", sum(v.numel() for v in weights.values()), flush=True)
    tok = Tokenizer(
        models.WordLevel({f"word{i}": i for i in range(config.vocab_size)}, unk_token="word0")
    )
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="word248318",
        pad_token="word248317",
        eos_token="word248319",
        unk_token="word0",
        model_max_length=2048,
        model_input_names=["input_ids", "attention_mask"],
    )
    tok.chat_template = "{% for message in messages %}{{message['content']}}{% endfor %}"
    tok.save_pretrained(root)
    if sglang:
        # The native Qwen tokenizer reconstructs a BPE model. Preserve
        # the synthetic prompt as three literal tokens with the same IDs.
        path = root / "tokenizer.json"
        raw = Tokenizer.from_file(str(path))
        raw.add_tokens(["word6", "word7", "word8"])
        raw.save(str(path))


if __name__ == "__main__":
    if (
        not __debug__
        or len(sys.argv) not in (2, 3)
        or (len(sys.argv) == 3 and sys.argv[2] not in ("--sglang", "--sglang-qsa"))
    ):
        sys.exit("Use python -I -B make_vllm_fixture.py NEW_DIRECTORY [--sglang | --sglang-qsa]")
    make(Path(sys.argv[1]), sglang=len(sys.argv) == 3, qsa=sys.argv[2:] == ["--sglang-qsa"])
