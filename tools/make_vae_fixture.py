"""Image-VAE decoder golden (first 2 layers), from the real fp16 checkpoint.

Mirrors tela's `run_image_layer`:
    x += out( attn( rope_split_half( qkv( rmsnorm(x, norm1) ) ) ) )
    x += w2( swiglu( w1( rmsnorm(x, norm2) ) ) )
    head: layernorm(norm_out) over patch tokens -> proj_out -> 3*16*16 per token

The qkv layout and the rope pairing are the two assumptions under test here, so the golden
dumps every stage.

Usage: python tools/make_vae_fixture.py <vae checkpoint> [--layers 2] [--h 4] [--w 4]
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
import safetensors_fixture as sf

OUT = Path(__file__).resolve().parents[1] / "reference" / "fixtures"
DIM, HEADS, HD = 1024, 16, 64
PATCH, PROJ, REG, SUFFIX, PAIRS = 16, 768, 4, 5, 16
EPS, THETA = 1e-5, 100.0
MEAN = [0.85809034, -0.96065915, 1.066164, -0.50903255, -0.27275819, -1.3675414, -0.2553255,
        -0.26907554, -0.5376841, -0.04640973, 0.66573703, 0.19690128, -0.5460608, -0.4035342,
        -0.23683025, 0.25928453, -0.30133945, 0.21134199, -1.1206849, 0.35819334, -0.04225144,
        0.260483, 0.22864093, 0.7056032]
STD = [1.2223774, 1.2767264, 1.6831775, 1.7549455, 1.5636216, 2.1941435, 0.9653138, 1.0569886,
       0.8419489, 0.7729953, 1.8955938, 0.9468418, 0.79968095, 0.449889, 0.71974, 0.6936293,
       2.961095, 2.7694199, 3.0496185, 2.1088054, 3.2762263, 3.1627357, 2.2816813, 2.6127844]


def read_header(path):
    f = open(path, "rb")
    (hlen,) = struct.unpack("<Q", f.read(8))
    return json.loads(f.read(hlen).decode()), 8 + hlen, f


def read_tensor(f, base, meta):
    s, e = meta["data_offsets"]
    f.seek(base + s)
    raw = f.read(e - s)
    dt = meta["dtype"]
    arr = (np.frombuffer(raw, np.float16).astype(np.float32) if dt == "F16"
           else np.frombuffer(raw, np.float32) if dt == "F32"
           else np.frombuffer(raw, np.uint16).astype(np.uint32).__lshift__(16).view(np.float32))
    return torch.from_numpy(arr.reshape(meta["shape"]).copy())


def h(x):
    return x.to(torch.float16).to(torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--h", type=int, default=4)
    ap.add_argument("--w", type=int, default=4)
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    header, base, f = read_header(Path(args.checkpoint))
    g = lambda n: read_tensor(f, base, header[n])
    d = "decoder."
    pq_w, pq_b = g("post_quant_conv.weight").reshape(24, 24), g("post_quant_conv.bias")
    xe_w, xe_b = g(d + "x_embedder.weight"), g(d + "x_embedder.bias")
    reg = g(d + "register_tokens").reshape(REG, DIM)
    mask = g(d + "mask_token").reshape(1, DIM)
    no_w, no_b = g(d + "norm_out.weight"), g(d + "norm_out.bias")
    po_w, po_b = g(d + "proj_out.weight"), g(d + "proj_out.bias")
    layers = []
    for i in range(args.layers):
        p = f"{d}transformer_blocks.{i}."
        layers.append({k: g(p + v) for k, v in {
            "qkv_w": "attn.to_qkv.weight", "qkv_b": "attn.to_qkv.bias",
            "out_w": "attn.to_out.weight", "out_b": "attn.to_out.bias",
            "w1_w": "ff.w1.weight", "w1_b": "ff.w1.bias",
            "w2_w": "ff.w2.weight", "w2_b": "ff.w2.bias",
            "n1": "norm1.weight", "n2": "norm2.weight"}.items()})
    f.close()

    hl, wl = args.h, args.w
    n = hl * wl
    seq = n + SUFFIX
    rng = np.random.default_rng(31)
    latent = torch.from_numpy(rng.normal(0, 1, size=(24, hl, wl)).astype(np.float32))

    mean = torch.tensor(MEAN); std = torch.tensor(STD)
    z = (latent.reshape(24, n) * std[:, None] + mean[:, None])          # [24, n]
    tok = h(torch.nn.functional.linear(z.T, pq_w, pq_b))                 # [n, 24]
    x0 = h(torch.nn.functional.linear(tok, xe_w, xe_b))                  # [n, 1024]
    x = torch.cat([x0, reg, mask], dim=0)                                # [seq, 1024]

    # 2-D rope, split-half pairs (dim p against p + PAIRS), matching ComfyUI rms_rope_split_half
    rope = torch.zeros(seq, PAIRS, 2)
    rope[:, :, 0] = 1.0
    for r in range(n):
        cy = 2.0 * ((r // wl + 0.5) / hl) - 1.0
        cx = 2.0 * ((r % wl + 0.5) / wl) - 1.0
        for axis, c in enumerate((cy, cx)):
            for k in range(8):
                a = 2.0 * np.pi * c * (THETA ** (-k * 0.125))
                rope[r, axis * 8 + k, 0] = np.cos(a)
                rope[r, axis * 8 + k, 1] = np.sin(a)

    def rope_apply(t, r):
        # per-head RMS norm (no affine weight) before rope, as tela's qk_rms does
        x = t[0]
        inv = 1.0 / torch.sqrt((x * x).mean() + EPS)
        out = (x * inv).clone().unsqueeze(0)
        t = out
        for p in range(PAIRS):
            c, s = rope[r, p, 0], rope[r, p, 1]
            a, b = t[0, p], t[0, p + PAIRS]
            out[0, p] = a * c - b * s
            out[0, p + PAIRS] = a * s + b * c
        return out

    stages = {"z": z.T.contiguous().numpy(), "x_embed": x0.numpy(), "x_seq": x.numpy()}
    for li, L in enumerate(layers):
        nrm = h(torch.nn.functional.rms_norm(x, (DIM,), L["n1"], EPS))
        qkv = h(torch.nn.functional.linear(nrm, L["qkv_w"], L["qkv_b"]))   # [seq, 3*1024]
        q = torch.zeros(seq, HEADS, HD); kk = torch.zeros(seq, HEADS, HD); v = torch.zeros(seq, HEADS, HD)
        for r in range(seq):
            for hh in range(HEADS):
                b0 = hh * 3 * HD
                q[r, hh] = rope_apply(qkv[r, b0:b0 + HD].unsqueeze(0), r)[0]
                kk[r, hh] = rope_apply(qkv[r, b0 + HD:b0 + 2 * HD].unsqueeze(0), r)[0]
                v[r, hh] = qkv[r, b0 + 2 * HD:b0 + 3 * HD]
        att = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0), kk.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
        ).squeeze(0).transpose(0, 1).reshape(seq, DIM)
        x = h(x + h(torch.nn.functional.linear(h(att), L["out_w"], L["out_b"])))
        nrm = h(torch.nn.functional.rms_norm(x, (DIM,), L["n2"], EPS))
        w1 = h(torch.nn.functional.linear(nrm, L["w1_w"], L["w1_b"]))
        gate, up = w1.chunk(2, dim=-1)
        mid = h(torch.nn.functional.silu(gate) * up)
        x = h(x + h(torch.nn.functional.linear(mid, L["w2_w"], L["w2_b"])))
        stages[f"layer{li}"] = x.numpy()

    head_in = h(torch.nn.functional.layer_norm(x[:n], (DIM,), no_w, no_b, EPS))
    px = h(torch.nn.functional.linear(head_in, po_w, po_b))               # [n, 768]
    img = torch.zeros(3, hl * PATCH, wl * PATCH)
    for p in range(n):
        ty, tx = p // wl, p % wl
        blk = px[p].reshape(3, PATCH, PATCH)
        img[:, ty * PATCH:(ty + 1) * PATCH, tx * PATCH:(tx + 1) * PATCH] = blk
    stages["px"] = px.numpy()
    im_mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    stages["img"] = (img * im_std + im_mean).clamp(0, 1).numpy()

    tensors = {"latent": ("F32", latent.numpy())}
    for name, arr in stages.items():
        tensors[name] = ("F32", np.asarray(arr, dtype=np.float32))
    path = OUT / "vae.safetensors"
    sf.write(path, tensors)
    print(f"layers={args.layers} latent={hl}x{wl} seq={seq}")
    print(f"img mean={img.mean():.4f} min={img.min():.4f} max={img.max():.4f}")
    print(f"wrote {path} ({path.stat().st_size/2**20:.1f} MiB)")


if __name__ == "__main__":
    main()

