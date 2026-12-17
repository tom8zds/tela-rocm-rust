"""Image-model forward golden (2 blocks, one sigma) from the real checkpoint.

Mirrors tela's MiniMaxH3ImageModel._forward:
    pack  = [condition_proj(text) | video_patch_proj(patchify(latent))]
    mod   = per-block adaln projection of the curve at t = 1 - sigma
    blocks: dit_block_forward (text rows use SEG_TAG=1, video rows 0)
    final : rmsnorm(video, final_norm) * (1+scale) + shift, PDD head, unpatchify, negate

Usage: python tools/make_image_model_fixture.py <dit checkpoint> [--blocks 2] [--h 4] [--w 4]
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
from make_block_fixture import HIDDEN, bf16, block_forward, hadamard256, int8_linear

OUT = Path(__file__).resolve().parents[1] / "reference" / "fixtures"
TEXT_DIM = 5120
PATCH = 96
PDD = 6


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


def patchify(lat, hl, wl):
    ph, pw = hl // 2, wl // 2
    out = torch.zeros(ph * pw, PATCH)
    for py in range(ph):
        for px in range(pw):
            v = []
            for c in range(24):
                for dy in range(2):
                    for dx in range(2):
                        v.append(lat[c, py * 2 + dy, px * 2 + dx])
            out[py * pw + px] = torch.tensor(v)
    return bf16(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--h", type=int, default=4)
    ap.add_argument("--w", type=int, default=4)
    ap.add_argument("--text-len", type=int, default=3)
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    header, base, f = read_header(Path(args.checkpoint))
    g = lambda n: read_tensor(f, base, header[n])
    table = g("adaln_t_table")
    inv_freq = g("rope.inv_freq")
    cond_w, cond_b = g("condition_proj.weight"), g("condition_proj.bias")
    vp_w, vp_b = g("video_patch_proj.weight"), g("video_patch_proj.bias")
    final_norm = g("final_layer.norm.weight")
    fa_w, fa_b = g("final_layer.adaln_proj.linear.weight"), g("final_layer.adaln_proj.linear.bias")
    vo_w, vo_b = g("final_layer.video_out.weight"), g("final_layer.video_out.bias")
    blocks = []
    for i in range(args.blocks):
        p = f"blocks.{i}."
        blocks.append({
            "qkv": (g(p + "attn.qkv_proj.weight"), g(p + "attn.qkv_proj.weight_scale").reshape(-1)),
            "out": (g(p + "attn.out_proj.weight"), g(p + "attn.out_proj.weight_scale").reshape(-1)),
            "fc1": (g(p + "mlp.fc1.weight"), g(p + "mlp.fc1.weight_scale").reshape(-1)),
            "fc2": (g(p + "mlp.fc2.weight"), g(p + "mlp.fc2.weight_scale").reshape(-1)),
            "norm1": g(p + "norm1.weight"), "norm2": g(p + "norm2.weight"),
            "q_norm": g(p + "attn.q_norm.weight"), "k_norm": g(p + "attn.k_norm.weight"),
            "adaln_w": g(p + "adaln_proj.linear.weight"), "adaln_b": g(p + "adaln_proj.linear.bias"),
        })
    f.close()
    H = hadamard256()

    hl, wl, tl = args.h, args.w, args.text_len
    n = (hl // 2) * (wl // 2)
    rng = np.random.default_rng(41)
    latent = torch.from_numpy(rng.normal(0, 1, size=(24, hl, wl)).astype(np.float32))
    text = bf16(torch.from_numpy(rng.normal(0, 1, size=(tl, TEXT_DIM)).astype(np.float32)))
    sigma = 0.8875485062599182          # pdd_sigmas[2]
    t_val = 1.0 - sigma

    pos = np.float32(t_val) * np.float32(1024)
    low = min(int(np.floor(pos)), 1023)
    w = np.float32(pos - np.float32(low))
    start, end = table[low], table[low + 1]
    curve = (start + w * (end - start)) if abs(w) < 0.5 else (end - (end - start) * (1 - w))

    vproj = bf16(torch.nn.functional.linear(patchify(latent, hl, wl), vp_w, vp_b))
    cproj = bf16(torch.nn.functional.linear(text, cond_w, cond_b))
    h = torch.cat([cproj, vproj], dim=0)                     # [tl + n, 5376]
    rows = tl + n
    seg_of_row = [(0, 1)] * tl + [(0, 0)] * n

    # positions
    def axis(dim, patch, sqrt_area):
        ratio = dim / sqrt_area
        m = dim // patch
        return np.array([(i * (ratio / m) + (1 - ratio) / 2) * 32.0 for i in range(m)])

    area = np.sqrt(hl * wl)
    ys, xs = axis(hl, 2, area), axis(wl, 2, area)
    positions = [[float(i), 0.0, 0.0] for i in range(tl)]
    for y in ys:
        for x in xs:
            positions.append([0.0, y, x])
    positions = torch.tensor(positions, dtype=torch.float32)
    angles = torch.cat([positions[:, a:a + 1] * inv_freq.view(1, -1) for a in range(3)], dim=-1)
    cos, sin = bf16(torch.cos(angles)), bf16(torch.sin(angles))

    for B in blocks:
        mod = (curve.double()[None, :] @ B["adaln_w"].double().T + B["adaln_b"].double()).float()
        mod_rows = mod.view(3, 6 * HIDDEN)
        W = {"qkv_w": B["qkv"][0], "qkv_s": B["qkv"][1], "out_w": B["out"][0], "out_s": B["out"][1],
             "fc1_w": B["fc1"][0], "fc1_s": B["fc1"][1], "fc2_w": B["fc2"][0], "fc2_s": B["fc2"][1],
             "norm1": B["norm1"], "norm2": B["norm2"], "q_norm": B["q_norm"], "k_norm": B["k_norm"], "H": H}
        h = block_forward(h.clone(), W, mod_rows, cos, sin, seg_of_row, rows)

    fmod = (curve.double()[None, :] @ fa_w.double().T + fa_b.double()).float()[0]
    shift, scale = fmod[:HIDDEN], fmod[HIDDEN:]
    hv = bf16(torch.nn.functional.rms_norm(h[tl:], (HIDDEN,), final_norm, 1e-5) * (1.0 + scale) + shift)

    rows_out = vo_w.reshape(PDD, PATCH, HIDDEN)
    brows = vo_b.reshape(PDD, PATCH)
    eff_w = rows_out[0]
    eff_b = brows[0]
    vel = bf16(torch.nn.functional.linear(hv.float(), eff_w, eff_b))   # [n, 96]

    out = torch.zeros(24, hl, wl)
    ph, pw = hl // 2, wl // 2
    for p in range(n):
        py, px = p // pw, p % pw
        blk = vel[p].reshape(24, 2, 2)
        out[:, py * 2:py * 2 + 2, px * 2:px * 2 + 2] = blk
    out = -out

    path = OUT / "image_model.safetensors"
    sf.write(path, {
        "latent": ("F32", latent.numpy()),
        "text": ("F32", text.numpy()),
        "h_packed": ("F32", h.numpy()),
        "velocity": ("F32", out.numpy()),
    })
    print(f"blocks={args.blocks} h={hl}x{wl} text_len={tl} rows={rows}")
    print(f"velocity std={out.std():.5f} min={out.min():.4f} max={out.max():.4f}")
    print(f"wrote {path} ({path.stat().st_size/2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
