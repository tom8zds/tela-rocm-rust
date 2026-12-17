"""One MiniMax-H3 image DiT block, in torch, as a golden for the Rust port.

Follows `tela-rocm/dit.py::Dit._run_blocks` / `_attn` and tela's `run_block_impl`:

    msa  = ada_norm(h, norm1, shift_msa, scale_msa)
    qkv  = int8_linear(msa, qkv)            -> split into q,k,v
    q,k  = rope(rmsnorm(q/k, q_norm/k_norm))  (split-half rotation on the first 96 dims)
    attn = out_proj(sdpa(q,k,v))            (unmasked)
    h    = h + attn * gate_msa
    mlp  = fc2(silu(fc1(ada_norm(h, norm2, shift_mlp, scale_mlp))[gate])
               * fc1(...)[up])
    h    = h + mlp * gate_mlp

bf16 rounding happens where tela writes a bf16 buffer, so the Rust side can reproduce it
bit for bit.

Usage: python tools/make_block_fixture.py <checkpoint> [--block 0] [--rows 4]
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
ROT = 96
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


def bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).to(torch.float32)


def hadamard256() -> torch.Tensor:
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float64) / 2
    h = h4
    for _ in range(3):
        h = torch.kron(h, h4)
    return h.to(torch.float32)


def int8_linear(x: torch.Tensor, codes: torch.Tensor, scale: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """tela-rocm's int8_linear: rotate activations, per-row int8 quant, int matmul, rescale."""
    m, k = x.shape
    groups = k // 256
    xr = (x.view(m, groups, 256).double() @ h.double()).view(m, k)
    amax = xr.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30)
    sx = (amax / 127.0).to(torch.float32)
    q = (xr / sx.double()).round().clamp(-127, 127).to(torch.int8)
    acc = torch.matmul(q.int(), codes.int().T)          # [m, n] int32
    y = acc.float() * sx * scale.view(1, -1)
    return bf16(y)


def rms_head(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return bf16(torch.nn.functional.rms_norm(x, (HEAD_DIM,), w, EPS))


def block_forward(h, W, mod_rows, cos, sin, seg_of_row, rows, stages=None):
    stages = stages if stages is not None else {}
    hidden = HIDDEN
    # --- attention half
    msa = torch.empty_like(h)
    for r in range(rows):
        t, kind = seg_of_row[r]
        row = mod_rows[t * 3 + kind]
        shift, scale = row[0:hidden], row[hidden:2 * hidden]
        msa[r] = bf16(torch.nn.functional.rms_norm(h[r], (hidden,), W["norm1"], EPS) * (1.0 + scale) + shift)

    qkv = int8_linear(msa, W["qkv_w"], W["qkv_s"], W["H"])
    stages['msa'] = msa.clone()
    stages['qkv'] = qkv.clone()
    q, k, v = qkv.split(HEADS * HEAD_DIM, dim=-1)
    q = q.view(rows, HEADS, HEAD_DIM)
    k = k.view(rows, HEADS, HEAD_DIM)
    v = v.view(rows, HEADS, HEAD_DIM)

    half = ROT // 2
    def rope(x):
        x = rms_head(x, W["q_norm"] if x is q else W["k_norm"])
        a, b, rest = x[..., :half], x[..., half:ROT], x[..., ROT:]
        c = cos.unsqueeze(1)   # [rows,1,half]
        s = sin.unsqueeze(1)
        return torch.cat((a * c - b * s, a * s + b * c, rest), dim=-1)

    q = rope(q)
    k = rope(k)
    out = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
    ).squeeze(0).transpose(0, 1).reshape(rows, -1)
    out = bf16(out)
    proj = int8_linear(out, W["out_w"], W["out_s"], W["H"])
    stages['attn'] = out.clone()
    stages['proj'] = proj.clone()
    for r in range(rows):
        t, kind = seg_of_row[r]
        gate = mod_rows[t * 3 + kind][2 * hidden:3 * hidden]
        h[r] = bf16(h[r] + proj[r] * gate)

    # --- mlp half
    h2 = torch.empty_like(h)
    for r in range(rows):
        t, kind = seg_of_row[r]
        row = mod_rows[t * 3 + kind]
        shift, scale = row[3 * hidden:4 * hidden], row[4 * hidden:5 * hidden]
        h2[r] = bf16(torch.nn.functional.rms_norm(h[r], (hidden,), W["norm2"], EPS) * (1.0 + scale) + shift)

    fc1 = int8_linear(h2, W["fc1_w"], W["fc1_s"], W["H"])
    stages['h2'] = h2.clone()
    stages['fc1'] = fc1.clone()
    gate, up = fc1.chunk(2, dim=-1)
    act = bf16(torch.nn.functional.silu(gate) * up)
    mlp = int8_linear(act, W["fc2_w"], W["fc2_s"], W["H"])
    stages['act'] = act.clone()
    stages['mlp'] = mlp.clone()
    for r in range(rows):
        t, kind = seg_of_row[r]
        g = mod_rows[t * 3 + kind][5 * hidden:6 * hidden]
        h[r] = bf16(h[r] + mlp[r] * g)
    return h


def write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    blobs: list[bytes] = []
    off = 0
    for name, (dtype, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        blobs.append(raw)
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * ((-len(h)) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--rows", type=int, default=4)
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    path = Path(args.checkpoint)
    header, base, f = read_header(path)
    p = f"blocks.{args.block}."
    W = {
        "qkv_w": read_tensor(f, base, header[p + "attn.qkv_proj.weight"]),
        "qkv_s": read_tensor(f, base, header[p + "attn.qkv_proj.weight_scale"]).reshape(-1),
        "out_w": read_tensor(f, base, header[p + "attn.out_proj.weight"]),
        "out_s": read_tensor(f, base, header[p + "attn.out_proj.weight_scale"]).reshape(-1),
        "fc1_w": read_tensor(f, base, header[p + "mlp.fc1.weight"]),
        "fc1_s": read_tensor(f, base, header[p + "mlp.fc1.weight_scale"]).reshape(-1),
        "fc2_w": read_tensor(f, base, header[p + "mlp.fc2.weight"]),
        "fc2_s": read_tensor(f, base, header[p + "mlp.fc2.weight_scale"]).reshape(-1),
        "norm1": read_tensor(f, base, header[p + "norm1.weight"]),
        "norm2": read_tensor(f, base, header[p + "norm2.weight"]),
        "q_norm": read_tensor(f, base, header[p + "attn.q_norm.weight"]),
        "k_norm": read_tensor(f, base, header[p + "attn.k_norm.weight"]),
        "adaln_w": read_tensor(f, base, header[p + "adaln_proj.linear.weight"]),
        "adaln_b": read_tensor(f, base, header[p + "adaln_proj.linear.bias"]),
        "inv_freq": read_tensor(f, base, header["rope.inv_freq"]),
        "table": read_tensor(f, base, header["adaln_t_table"]),
    }
    f.close()
    W["H"] = hadamard256()

    rows = args.rows
    seg_of_row = [(0, 1)] + [(0, 0)] * (rows - 1)     # one text row, the rest image rows

    rng = np.random.default_rng(11)
    h = bf16(torch.from_numpy(rng.normal(0, 1, size=(rows, HIDDEN)).astype(np.float32)))

    # One unique timestep at t=0.5 -> clamp(0.5)*1024 = 512, exactly on a table point.
    t_val = 0.5
    pos = np.float32(t_val) * np.float32(1024)
    low = min(int(np.floor(pos)), 1023)
    w = np.float32(pos - np.float32(low))
    start = W["table"][low]
    end = W["table"][low + 1]
    curve = (start + w * (end - start)) if abs(w) < 0.5 else (end - (end - start) * (1 - w))
    mod = (curve.double()[None, :] @ W["adaln_w"].double().T + W["adaln_b"].double()).float()
    mod_rows = mod.view(1 * 3, 6 * HIDDEN)

    positions = torch.from_numpy(rng.uniform(0, 1, size=(rows, 3)).astype(np.float64))
    angles = torch.cat(
        [positions[:, i:i + 1].float() * W["inv_freq"].view(1, -1) for i in range(3)], dim=-1
    )
    cos = bf16(torch.cos(angles))
    sin = bf16(torch.sin(angles))

    stages = {}
    out = block_forward(h.clone(), W, mod_rows, cos, sin, seg_of_row, rows, stages)

    path_out = OUT / "dit_block.safetensors"
    write_safetensors(
        path_out,
        {
            "h_in": ("F32", h.numpy()),
            "positions": ("F32", positions.numpy().astype(np.float32)),
            "inv_freq": ("F32", W["inv_freq"].numpy()),
            "mod": ("F32", mod_rows.contiguous().numpy()),
            "cos": ("F32", cos.numpy()),
            "sin": ("F32", sin.numpy()),
            "h_out": ("F32", out.numpy()),
            "s_msa": ("F32", stages["msa"].numpy()),
            "s_qkv": ("F32", stages["qkv"].numpy()),
            "s_attn": ("F32", stages["attn"].numpy()),
            "s_proj": ("F32", stages["proj"].numpy()),
            "s_h2": ("F32", stages["h2"].numpy()),
            "s_fc1": ("F32", stages["fc1"].numpy()),
            "s_act": ("F32", stages["act"].numpy()),
            "s_mlp": ("F32", stages["mlp"].numpy()),
            "seg_t": ("I32", np.zeros(rows, dtype=np.int32)),
            "seg_kind": ("I32", np.array([k for _, k in seg_of_row], dtype=np.int32)),
        },
    )
    print(f"block {args.block}, rows={rows}, hidden={HIDDEN}")
    print(f"h_in  std={h.std():.5f}   h_out std={out.std():.5f}")
    print(f"wrote {path_out} ({path_out.stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()


