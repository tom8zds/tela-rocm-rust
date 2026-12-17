"""Token-refiner golden from the real checkpoint (bf16 weights).

    x = condition_proj(states)                     # 5120 -> 5376
    x += out( attend( qkv( rmsnorm(x, norm1) ) ) )  # 2 blocks
    x += fc2( swiglu( fc1( rmsnorm(x, norm2) ) ) )
    text = rmsnorm(x, final_norm)

Usage: python tools/make_refiner_fixture.py <checkpoint> [--rows 2]
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parents[1] / "reference" / "fixtures"
HIDDEN = 5376
HEADS = 56
HEAD_DIM = 128
EPS = 1e-5


def read_header(path: Path):
    f = open(path, "rb")
    (hlen,) = struct.unpack("<Q", f.read(8))
    header = json.loads(f.read(hlen).decode("utf-8"))
    return header, 8 + hlen, f


def read_tensor(f, base: int, meta: dict) -> torch.Tensor:
    start, end = meta["data_offsets"]
    f.seek(base + start)
    raw = f.read(end - start)
    dt = meta["dtype"]
    if dt == "F32":
        arr = np.frombuffer(raw, dtype=np.float32)
    elif dt == "F16":
        arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    elif dt == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        arr = (u16.astype(np.uint32) << 16).view(np.float32)
    elif dt == "I8":
        arr = np.frombuffer(raw, dtype=np.int8)
    else:
        raise ValueError(dt)
    return torch.from_numpy(arr.reshape(meta["shape"]).copy())


def bf16(x):
    return x.to(torch.bfloat16).to(torch.float32)


def linear(x, w, b):
    return bf16(torch.nn.functional.linear(x, w, b))


def rms(x, w):
    return bf16(torch.nn.functional.rms_norm(x, (x.shape[-1],), w, EPS))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--rows", type=int, default=2)
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    path = Path(args.checkpoint)
    header, base, f = read_header(path)
    g = lambda n: read_tensor(f, base, header[n])
    W = {
        "cond_w": g("condition_proj.weight"),
        "cond_b": g("condition_proj.bias"),
        "final_norm": g("token_refiner.final_norm.weight"),
        "inv_freq": g("rope.inv_freq"),
        "blocks": [],
    }
    for i in range(2):
        p = f"token_refiner.blocks.{i}."
        W["blocks"].append({
            "qkv_w": g(p + "attn.qkv_proj.weight"), "out_w": g(p + "attn.out_proj.weight"),
            "fc1_w": g(p + "mlp.fc1.weight"), "fc2_w": g(p + "mlp.fc2.weight"),
            "norm1": g(p + "norm1.weight"), "norm2": g(p + "norm2.weight"),
            "q_norm": g(p + "attn.q_norm.weight"), "k_norm": g(p + "attn.k_norm.weight"),
        })
    f.close()

    rows = args.rows
    rng = np.random.default_rng(23)
    states = bf16(torch.from_numpy(rng.normal(0, 1, size=(rows, 5120)).astype(np.float32)))

    # RefinerBlock calls Attention without rope_freqs in ComfyUI H3.
    # In tela the same operation is represented by an all-zero text position table.
    def attn(x, B):
        qkv = linear(x, B["qkv_w"], None)
        q, k, v = qkv.split(HEADS * HEAD_DIM, dim=-1)
        q = rms(q.view(rows, HEADS, HEAD_DIM), B["q_norm"])
        k = rms(k.view(rows, HEADS, HEAD_DIM), B["k_norm"])
        v = v.view(rows, HEADS, HEAD_DIM)
        out = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
        ).squeeze(0).transpose(0, 1).reshape(rows, -1)
        return linear(bf16(out), B["out_w"], None)

    x = linear(states, W["cond_w"], W["cond_b"])
    for B in W["blocks"]:
        x = bf16(x + attn(rms(x, B["norm1"]), B))
        fc1 = linear(rms(x, B["norm2"]), B["fc1_w"], None)
        gate, up = fc1.chunk(2, dim=-1)
        x = bf16(x + linear(bf16(torch.nn.functional.silu(gate) * up), B["fc2_w"], None))
    text = rms(x, W["final_norm"])

    path_out = OUT / "refiner.safetensors"
    import safetensors_fixture as sf  # local helper
    sf.write(path_out, {
        "states": ("F32", states.numpy()),
        "text": ("F32", text.numpy()),
        "inv_freq": ("F32", W["inv_freq"].numpy()),
    })
    print(f"rows={rows}  states {tuple(states.shape)} -> text {tuple(text.shape)}")
    print(f"text std={text.std():.5f}")
    print(f"wrote {path_out}")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    main()
