"""Convert original UltraSam weights to the ViT-B state used in this benchmark."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

IDX = {
    "no_mask": 0,
    "neg": 1,
    "pos": 2,
    "box_a": 3,
    "box_b": 4,
    "not_a_point": 5,
    "mask0": 6,
    "mask1": 7,
    "mask2": 8,
    "mask3": 9,
    "iou": 10,
}


def split_attn(
    sd: dict, prefix: str, dim_q: int | None = None, dim_kv: int | None = None
) -> dict:
    """Split the combined attention projection into query, key and value weights."""
    out = {}
    q = sd.get(f"{prefix}.q_proj_weight")
    k = sd.get(f"{prefix}.k_proj_weight")
    v = sd.get(f"{prefix}.v_proj_weight")
    b = sd.get(f"{prefix}.in_proj_bias")
    if f"{prefix}.in_proj_weight" in sd:
        raise ValueError(f"Fused in_proj_weight is unsupported for {prefix}")
    if q is None or k is None or v is None:
        raise ValueError(f"{prefix} requires separate Q, K and V projection weights")
    dim_q, dim_kv = q.shape[0], k.shape[0]
    if v.shape[0] != dim_kv:
        raise ValueError(f"{prefix} has inconsistent K/V dimensions")
    for name, w, d in (("q", q, dim_q), ("k", k, dim_kv), ("v", v, dim_kv)):
        out[name] = w
    if b is not None:
        if b.shape[0] != dim_q + 2 * dim_kv:
            raise ValueError(f"{prefix} has invalid projection bias size")
        out["q_b"] = b[:dim_q]
        out["k_b"] = b[dim_q : dim_q + dim_kv]
        out["v_b"] = b[dim_q + dim_kv :]
    return out


def convert(sd: dict) -> dict:
    import torch

    out: dict = {}

    # 1. Image encoder
    for k, v in sd.items():
        if not k.startswith("backbone."):
            continue
        n = k[len("backbone.") :]
        n = n.replace("patch_embed.projection.", "patch_embed.proj.")
        n = re.sub(r"^layers\.(\d+)\.ln1\.", r"blocks.\1.norm1.", n)
        n = re.sub(r"^layers\.(\d+)\.ln2\.", r"blocks.\1.norm2.", n)
        n = re.sub(r"^layers\.(\d+)\.ffn\.layers\.0\.0\.", r"blocks.\1.mlp.lin1.", n)
        n = re.sub(r"^layers\.(\d+)\.ffn\.layers\.1\.", r"blocks.\1.mlp.lin2.", n)
        n = re.sub(r"^channel_reduction\.(\d+)\.", r"neck.\1.", n)
        n = re.sub(r"^layers\.(\d+)\.", r"blocks.\1.", n)
        out["image_encoder." + n] = v

    # 2. Copy positional encoding and mask downsampling weights.
    for k, v in sd.items():
        if k.startswith("prompt_encoder.") and "label_encoder" not in k:
            out[k] = v

    # 3. Split the prompt table into SAM parameters.
    table = sd["prompt_encoder.label_encoder.label_embedding.weight"]  # (11, 256)
    out["prompt_encoder.no_mask_embed.weight"] = table[
        IDX["no_mask"] : IDX["no_mask"] + 1
    ]
    out["prompt_encoder.point_embeddings.0.weight"] = table[IDX["neg"] : IDX["neg"] + 1]
    out["prompt_encoder.point_embeddings.1.weight"] = table[IDX["pos"] : IDX["pos"] + 1]
    out["prompt_encoder.point_embeddings.2.weight"] = table[
        IDX["box_a"] : IDX["box_a"] + 1
    ]
    out["prompt_encoder.point_embeddings.3.weight"] = table[
        IDX["box_b"] : IDX["box_b"] + 1
    ]
    out["prompt_encoder.not_a_point_embed.weight"] = table[
        IDX["not_a_point"] : IDX["not_a_point"] + 1
    ]
    out["mask_decoder.mask_tokens.weight"] = torch.cat(
        [table[IDX[f"mask{i}"] : IDX[f"mask{i}"] + 1] for i in range(4)], dim=0
    )
    out["mask_decoder.iou_token.weight"] = table[IDX["iou"] : IDX["iou"] + 1]

    # 4. Mask decoder
    for k, v in sd.items():
        if not k.startswith("decoder."):
            continue
        n = k[len("decoder.") :]
        if n.startswith("post_norm."):
            out[
                "mask_decoder.transformer.norm_final_attn." + n[len("post_norm.") :]
            ] = v
            continue
        if n.startswith("final_attn_token_to_image."):
            p = "mask_decoder.transformer.final_attn_token_to_image"
            parts = split_attn(sd, "decoder.final_attn_token_to_image.attn")
            for nm in ("q", "k", "v"):
                out[f"{p}.{nm}_proj.weight"] = parts[f"{nm}"]
                if f"{nm}_b" in parts:
                    out[f"{p}.{nm}_proj.bias"] = parts[f"{nm}_b"]
            out[p + ".out_proj.weight"] = sd[
                "decoder.final_attn_token_to_image.attn.out_proj.weight"
            ]
            out[p + ".out_proj.bias"] = sd[
                "decoder.final_attn_token_to_image.attn.out_proj.bias"
            ]
            continue
        m = re.match(r"layers\.(\d+)\.(.*)", n)
        if not m:
            continue
        L, rest = m.group(1), m.group(2)
        base = f"mask_decoder.transformer.layers.{L}"
        if rest.startswith("mlp.layers.0.0."):
            out[base + ".mlp.lin1." + rest[len("mlp.layers.0.0.") :]] = v
        elif rest.startswith("mlp.layers.1."):
            out[base + ".mlp.lin2." + rest[len("mlp.layers.1.") :]] = v
        elif rest.startswith("self_attn."):
            parts = split_attn(sd, f"decoder.layers.{L}.self_attn.attn")
            for nm in ("q", "k", "v"):
                out[f"{base}.self_attn.{nm}_proj.weight"] = parts[f"{nm}"]
                if f"{nm}_b" in parts:
                    out[f"{base}.self_attn.{nm}_proj.bias"] = parts[f"{nm}_b"]
            out[base + ".self_attn.out_proj.weight"] = sd[
                f"decoder.layers.{L}.self_attn.attn.out_proj.weight"
            ]
            out[base + ".self_attn.out_proj.bias"] = sd[
                f"decoder.layers.{L}.self_attn.attn.out_proj.bias"
            ]
        elif rest.startswith("cross_attn_token_to_image."):
            parts = split_attn(sd, f"decoder.layers.{L}.cross_attn_token_to_image.attn")
            for nm in ("q", "k", "v"):
                out[f"{base}.cross_attn_token_to_image.{nm}_proj.weight"] = parts[
                    f"{nm}"
                ]
                if f"{nm}_b" in parts:
                    out[f"{base}.cross_attn_token_to_image.{nm}_proj.bias"] = parts[
                        f"{nm}_b"
                    ]
            out[base + ".cross_attn_token_to_image.out_proj.weight"] = sd[
                f"decoder.layers.{L}.cross_attn_token_to_image.attn.out_proj.weight"
            ]
            out[base + ".cross_attn_token_to_image.out_proj.bias"] = sd[
                f"decoder.layers.{L}.cross_attn_token_to_image.attn.out_proj.bias"
            ]
        elif rest.startswith("cross_attn_image_to_token."):
            parts = split_attn(sd, f"decoder.layers.{L}.cross_attn_image_to_token.attn")
            for nm in ("q", "k", "v"):
                out[f"{base}.cross_attn_image_to_token.{nm}_proj.weight"] = parts[
                    f"{nm}"
                ]
                if f"{nm}_b" in parts:
                    out[f"{base}.cross_attn_image_to_token.{nm}_proj.bias"] = parts[
                        f"{nm}_b"
                    ]
            out[base + ".cross_attn_image_to_token.out_proj.weight"] = sd[
                f"decoder.layers.{L}.cross_attn_image_to_token.attn.out_proj.weight"
            ]
            out[base + ".cross_attn_image_to_token.out_proj.bias"] = sd[
                f"decoder.layers.{L}.cross_attn_image_to_token.attn.out_proj.bias"
            ]
        else:
            out[base + "." + rest] = v

    # 5. Output head
    for k, v in sd.items():
        if k.startswith("bbox_head."):
            out["mask_decoder." + k[len("bbox_head.") :]] = v
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("original", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    import torch

    raw = torch.load(args.original, map_location="cpu", weights_only=True)
    out = convert(raw.get("state_dict", raw))
    torch.save(out, args.output)
