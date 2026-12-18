# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Generate a CPU Transformers reference from local Qwen3-1.7B weights and score actual WSE results."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

# Set these bounds before comparing outputs. FP32 reductions in a TP decode can be grouped
# differently, with subsequent BF16 rounding and nonlinearities amplifying early differences.
_RELATIVE_L2 = {"hidden_states": 0.05, "key_append": 0.05, "value_append": 0.05, "final_norm": 0.04, "logits": 0.03}
_COSINE_MIN = 0.999
_PEAK_ERROR_MAX = 0.10
_PREFIX_LEN = 511
_BLOCKS = 28
_SHAPES = {
    "hidden_states": (28, 2048),
    "key_append": (28, 8, 128),
    "value_append": (28, 8, 128),
    "final_norm": (2048,),
    "logits": (151936,),
}


def _prompt(checkpoint, tokenizer):
    # Use the model card distributed with the checkpoint as the long, natural-language context.
    card = (checkpoint / "README.md").read_text()
    start = card.index("## Qwen3 Highlights")
    paragraph = card[start:]
    suffix = (
        "\n\nThe preceding text is from the Qwen model card. Now complete a city name. "
        "The following are two-word names of American cities: New York and Los Angeles. "
        "Write the missing second word. The city is"
    )

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    end = encode(suffix)
    body = encode(paragraph)[: _PREFIX_LEN - len(end)]
    prefix = body + end
    if len(prefix) != _PREFIX_LEN:
        raise ValueError("model card is too short for the 511-token prefix")
    choices = {}
    for label, word in (("primary", " New"), ("alternate", " Los")):
        token = encode(word)
        if len(token) != 1 or encode(tokenizer.decode(prefix) + word) != prefix + token:
            raise ValueError(f"tokenizer cannot reproduce the {label} single-token suffix")
        choices[label] = token[0]
    return torch.tensor([prefix]), choices


def _tensor_hash(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy()).hexdigest()


def _checkpoint_hashes(checkpoint):
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    result = {}
    for shard in sorted(set(index["weight_map"].values())):
        digest = hashlib.sha256()
        with (checkpoint / shard).open("rb") as f:
            for chunk in iter(lambda: f.read(8 << 20), b""):
                digest.update(chunk)
        result[shard] = digest.hexdigest()
    return result


def _top(logits):
    if not bool(torch.isfinite(logits).all()):
        return {"top1": None, "top2_ids": [], "top2_logits": [], "margin": None}
    values, indices = torch.topk(logits.float(), k=2)
    return {
        "top1": int(logits.argmax()),
        "top2_ids": indices.tolist(),
        "top2_logits": values.tolist(),
        "margin": float(values[0] - values[1]),
    }


@torch.inference_mode()
def generate(checkpoint, output, threads):
    import transformers  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    torch.set_num_threads(threads)
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    ids, choices = _prompt(checkpoint, tokenizer)
    model = (
        AutoModelForCausalLM.from_pretrained(
            checkpoint,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        .cpu()
        .eval()
    )
    if model.config.model_type != "qwen3" or len(model.model.layers) != _BLOCKS:
        raise ValueError("expected a 28-layer Qwen3-1.7B checkpoint")
    print(f"Computing {ids.shape[1]} prefix positions using {threads} CPU threads", flush=True)
    cache = model.model(input_ids=ids, use_cache=True).past_key_values
    # Transformers caches each layer as [batch, KV head, position, head dim].
    prefix = {"input_ids": ids[0]}
    for field, attr in (("key", "keys"), ("value", "values")):
        x = torch.stack([getattr(layer, attr)[0].transpose(0, 1) for layer in cache.layers]).contiguous()
        if x.shape != (_BLOCKS, _PREFIX_LEN, 8, 128) or x.dtype != torch.bfloat16:
            raise ValueError(f"unexpected prefix {field} dimensions or type")
        prefix[field] = x
    save_file(prefix, output / "prefix.safetensors")
    manifest = {
        "model": "Qwen/Qwen3-1.7B",
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "attention": "eager",
        "dtype": "bfloat16",
        "device": "cpu",
        "threads": threads,
        "prefix_tokens": _PREFIX_LEN,
        "prefix_text": tokenizer.decode(ids[0]),
        "input_ids_sha256": _tensor_hash(ids[0]),
        "checkpoint_sha256": _checkpoint_hashes(checkpoint),
        "cases": {},
    }
    for label, token in choices.items():
        # A decode appends to the DynamicCache in place. Crop exactly the previously appended
        # position so both alternatives start from the very same historical K and V.
        cache.crop(_PREFIX_LEN)
        layers = []

        def snapshot(module, args, result):
            layers.append(result[0, 0].float().clone())

        handles = [m.register_forward_hook(snapshot) for m in model.model.layers]
        normalized = []
        handle = model.model.norm.register_forward_hook(lambda m, args, y: normalized.append(y[0, 0].float().clone()))
        try:
            out = model(input_ids=torch.tensor([[token]]), past_key_values=cache, use_cache=True, logits_to_keep=1)
        finally:
            for h in handles:
                h.remove()
            handle.remove()
        if cache.get_seq_length() != _PREFIX_LEN + 1:
            raise ValueError("the single-token forward did not append exactly one position")
        tensors = {
            "token_id": torch.tensor([token]),
            "position": torch.tensor([_PREFIX_LEN]),
            "hidden_states": torch.stack(layers),
            "final_norm": normalized[0],
            "key_append": torch.stack([layer.keys[0, :, -1, :] for layer in cache.layers]),
            "value_append": torch.stack([layer.values[0, :, -1, :] for layer in cache.layers]),
            "logits": out.logits[0, 0].float().contiguous(),
        }
        for name, shape in _SHAPES.items():
            if tuple(tensors[name].shape) != shape or not bool(tensors[name].isfinite().all()):
                raise ValueError(f"invalid reference {name}")
        save_file(tensors, output / f"{label}.safetensors")
        top = _top(tensors["logits"])
        result = {
            "token_id": token,
            "token_text": tokenizer.decode([token]),
            "position": _PREFIX_LEN,
            **top,
            "greedy_text": tokenizer.decode([top["top1"]]),
        }
        manifest["cases"][label] = result
        print(f"{label}: {result}", flush=True)
    if manifest["cases"]["primary"]["top1"] == manifest["cases"]["alternate"]["top1"]:
        raise ValueError("the two input tokens do not discriminate the greedy continuation")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


def _metric(ref, got, limit):
    ref, got = ref.reshape(-1).double(), got.reshape(-1).double()
    if not bool(torch.isfinite(ref).all() and torch.isfinite(got).all()):
        return {"passed": False, "error": "nonfinite value"}
    diff = got - ref
    norm = float(ref.norm())
    peak = float(ref.abs().max())
    if norm == 0:
        return {"passed": bool(torch.equal(ref, got)), "max_abs": float(diff.abs().max()), "reference_zero": True}
    delta, got_norm = float(diff.norm() / norm), float(got.norm())
    cosine = float(ref @ got) / (norm * got_norm) if got_norm else 0.0
    max_abs = float(diff.abs().max())
    return {
        "relative_l2": delta,
        "cosine": cosine,
        "max_abs": max_abs,
        "peak_relative": max_abs / peak,
        "passed": delta <= limit and cosine >= _COSINE_MIN and max_abs <= _PEAK_ERROR_MAX * peak,
    }


def compare(reference, actual):
    ref, got = load_file(reference), load_file(actual)
    mismatches = []
    for name in ("position", "token_id"):
        if not torch.equal(ref[name], got[name]):
            mismatches.append(name)
    metrics = {}
    for name, shape in _SHAPES.items():
        if tuple(ref[name].shape) != shape or tuple(got[name].shape) != shape:
            raise ValueError(f"{name}: expected {shape}, actual shape {tuple(got[name].shape)}")
        per_layer = name in ("hidden_states", "key_append", "value_append")
        rows = zip(ref[name], got[name]) if per_layer else [(ref[name], got[name])]
        metrics[name] = [_metric(a, b, _RELATIVE_L2[name]) for a, b in rows]
        for index, row in enumerate(metrics[name]):
            if not row["passed"]:
                mismatches.append(f"{name}[{index}]" if per_layer else name)
    target_top, actual_top = _top(ref["logits"]), _top(got["logits"])
    if target_top["top1"] != actual_top["top1"]:
        mismatches.append("greedy")
    return {
        "passed": not mismatches,
        "failed": mismatches,
        "token_id": int(ref["token_id"].item()),
        "position": int(ref["position"].item()),
        "reference": target_top,
        "actual": actual_top,
        "limits": {"relative_l2": _RELATIVE_L2, "cosine_min": _COSINE_MIN, "peak_relative_max": _PEAK_ERROR_MAX},
        "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("generate")
    build.add_argument("--checkpoint", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--threads", type=int, default=16)
    check = commands.add_parser("compare")
    check.add_argument("--reference", type=Path, required=True)
    check.add_argument("--actual", type=Path, required=True)
    check.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.checkpoint, args.output, args.threads)
        return
    result = compare(args.reference, args.actual)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "metrics"}))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
