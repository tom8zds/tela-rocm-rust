"""Qwen3-VL text-tower golden (first N layers) from the real int8 checkpoint.

    x = embed(ids); for each layer: rmsnorm -> qkv -> per-head rmsnorm -> rope ->
    causal GQA attention -> o_proj -> residual -> rmsnorm -> silu(gate)*up -> down -> residual

Usage: python tools/make_te_fixture.py <te checkpoint> [--layers 2] [--tokens 4]
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import safetensors_fixture as sf  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "reference" / "fixtures"
HID, QH, KVH, HD = 5120, 64, 8, 128
EPS, THETA = 1e-6, 5_000_000.0


def read_header(path):
    f = open(path, "rb")
    (hlen,) = struct.unpack("<Q", f.read(8))
    return json.loads(f.read(hlen).decode()), 8 + hlen, f


def read_tensor(f, base, meta):
    s, e = meta["data_offsets"]
    f.seek(base + s)
    raw = f.read(e - s)
    dt = meta["dtype"]
    if dt == "F32":
        arr = np.frombuffer(raw, np.float32)
    elif dt == "F16":
        arr = np.frombuffer(raw, np.float16).astype(np.float32)
    elif dt == "BF16":
        arr = np.frombuffer(raw, np.uint16).astype(np.uint32).__lshift__(16).view(np.float32)
    elif dt == "I8":
        arr = np.frombuffer(raw, np.int8)
    else:
        raise ValueError(dt)
    return torch.from_numpy(arr.reshape(meta["shape"]).copy())


def bf16(x):
    return x.to(torch.bfloat16).to(torch.float32)


def hadamard256():
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float64) / 2
    h = h4
    for _ in range(3):
        h = torch.kron(h, h4)
    return h.to(torch.float32)


def int8_linear(x, codes, scale, H):
    m, k = x.shape
    groups = k // 256
    xr = (x.view(m, groups, 256).double() @ H.double()).view(m, k)
    amax = xr.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30)
    sx = (amax / 127.0).to(torch.float32)
    q = (xr / sx.double()).round().clamp(-127, 127).to(torch.int8)
    acc = torch.matmul(q.int(), codes.int().T)
    return bf16(acc.float() * sx * scale.view(1, -1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=4)
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    header, base, f = read_header(Path(args.checkpoint))
    g = lambda n: read_tensor(f, base, header[n])
    embed = g("model.embed_tokens.weight")
    def load_layer(i):
        p = f"model.layers.{i}."
        return {k: g(p + v) for k, v in {
            "in_norm": "input_layernorm.weight", "post_norm": "post_attention_layernorm.weight",
            "q_norm": "self_attn.q_norm.weight", "k_norm": "self_attn.k_norm.weight",
            "q_w": "self_attn.q_proj.weight", "q_s": "self_attn.q_proj.weight_scale",
            "k_w": "self_attn.k_proj.weight", "k_s": "self_attn.k_proj.weight_scale",
            "v_w": "self_attn.v_proj.weight", "v_s": "self_attn.v_proj.weight_scale",
            "o_w": "self_attn.o_proj.weight", "o_s": "self_attn.o_proj.weight_scale",
            "gate_w": "mlp.gate_proj.weight", "gate_s": "mlp.gate_proj.weight_scale",
            "up_w": "mlp.up_proj.weight", "up_s": "mlp.up_proj.weight_scale",
            "down_w": "mlp.down_proj.weight", "down_s": "mlp.down_proj.weight_scale"}.items()}
    H = hadamard256()

    rng = np.random.default_rng(67)
    ids = rng.integers(100, 150000, size=args.tokens).tolist()
    s = len(ids)

    x = bf16(embed[torch.tensor(ids)].clone())
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.float32) / HD))
    pos = torch.arange(s, dtype=torch.float32)
    freqs = torch.outer(pos, inv)
    cos, sin = bf16(freqs.cos())[:, None, :], bf16(freqs.sin())[:, None, :]

    def rotate(t):
        t1, t2 = t[..., :HD // 2], t[..., HD // 2:]
        return torch.cat((t1 * cos - t2 * sin, t1 * sin + t2 * cos), dim=-1)

    rep = QH // KVH
    for li in range(args.layers):
        L = load_layer(li)
        h = bf16(torch.nn.functional.rms_norm(x, (HID,), L["in_norm"], EPS))
        q = int8_linear(h, L["q_w"], L["q_s"].reshape(-1), H).view(s, QH, HD)
        k = int8_linear(h, L["k_w"], L["k_s"].reshape(-1), H).view(s, KVH, HD)
        v = int8_linear(h, L["v_w"], L["v_s"].reshape(-1), H).view(s, KVH, HD)
        q = bf16(torch.nn.functional.rms_norm(q, (HD,), L["q_norm"], EPS))
        k = bf16(torch.nn.functional.rms_norm(k, (HD,), L["k_norm"], EPS))
        q, k = rotate(q).transpose(0, 1), rotate(k).transpose(0, 1)
        k = k.repeat_interleave(rep, dim=0)
        v = v.transpose(0, 1).repeat_interleave(rep, dim=0)
        attn = torch.nn.functional.scaled_dot_product_attention(
            q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), is_causal=True
        ).squeeze(0).transpose(0, 1).reshape(s, QH * HD)
        x = bf16(x + int8_linear(bf16(attn), L["o_w"], L["o_s"].reshape(-1), H))
        h = bf16(torch.nn.functional.rms_norm(x, (HID,), L["post_norm"], EPS))
        gate = int8_linear(h, L["gate_w"], L["gate_s"].reshape(-1), H)
        up = int8_linear(h, L["up_w"], L["up_s"].reshape(-1), H)
        x = bf16(x + int8_linear(bf16(torch.nn.functional.silu(gate) * up), L["down_w"], L["down_s"].reshape(-1), H))
        del L, h, q, k, v, attn, gate, up
        if (li + 1) % 10 == 0:
            print(f"  layer {li+1}/{args.layers} std={x.std():.4f}", flush=True)

    f.close()
    path = OUT / "text_encoder.safetensors"
    sf.write(path, {
        "ids": ("I32", np.array(ids, dtype=np.int32)),
        "hidden": ("F32", x.numpy()),
    })
    print(f"layers={args.layers} tokens={s} hidden std={x.std():.4f}")
    print(f"wrote {path} ({path.stat().st_size/2**20:.1f} MiB)")


if __name__ == "__main__":
    main()



