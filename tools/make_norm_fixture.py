"""Golden for AdaLN-modulated RMSNorm and SwiGLU, from real block-0 weights.

The reference accumulation order matches the Rust implementation (sequential over the row)
so the comparison can be exact rather than approximate:

    ss  = sum(h^2)        # f32, sequential
    inv = 1 / sqrt(ss/cols + eps)
    y   = bf16( h * inv * w * (1 + scale) + shift )

Usage: python tools/make_norm_fixture.py <checkpoint> [--block 0]
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "reference" / "fixtures"


def read_header(path: Path):
    f = open(path, "rb")
    (hlen,) = struct.unpack("<Q", f.read(8))
    header = json.loads(f.read(hlen).decode("utf-8"))
    return header, 8 + hlen, f


def read_tensor(f, base: int, meta: dict) -> np.ndarray:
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
    else:
        raise ValueError(dt)
    return arr.reshape(meta["shape"])


def bf16(x: np.ndarray) -> np.ndarray:
    """Round f32 to bf16 (round-to-nearest-even), widened back to f32."""
    u = x.astype(np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    rounded = u + np.uint32(0x7FFF) + lsb
    return (rounded & np.uint32(0xFFFF0000)).view(np.float32)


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
    ap.add_argument("--rows", type=int, default=8)
    args = ap.parse_args()

    path = Path(args.checkpoint)
    header, base, f = read_header(path)

    norm = read_tensor(f, base, header[f"blocks.{args.block}.norm1.weight"])   # [5376] bf16
    fc1 = read_tensor(f, base, header[f"blocks.{args.block}.mlp.fc1.weight"]) if False else None
    f.close()

    cols = norm.shape[0]
    rng = np.random.default_rng(7)
    rows = args.rows

    h = bf16(rng.normal(0, 1, size=(rows, cols)).astype(np.float32))
    shift = rng.normal(0, 0.1, size=(rows, cols)).astype(np.float32)
    scale = rng.normal(0, 0.1, size=(rows, cols)).astype(np.float32)
    eps = np.float32(1e-5)

    y = np.empty_like(h)
    for r in range(rows):
        ss = np.float32(0.0)
        for c in range(cols):
            ss = np.float32(ss + np.float32(h[r, c] * h[r, c]))
        inv = np.float32(1.0) / np.sqrt(np.float32(ss / np.float32(cols) + eps))
        for c in range(cols):
            normed = np.float32(np.float32(h[r, c] * inv) * norm[c])
            aff = np.float32(normed * np.float32(1.0 + scale[r, c]) + shift[r, c])
            y[r, c] = bf16(np.array([aff], dtype=np.float32))[0]

    # SwiGLU on synthetic gate/up rows.
    gate = rng.normal(0, 1, size=(rows, 128)).astype(np.float32)
    up = rng.normal(0, 1, size=(rows, 128)).astype(np.float32)
    glu = np.empty_like(gate)
    for r in range(rows):
        for c in range(128):
            x = np.float32(gate[r, c])
            s = np.float32(x / np.float32(1.0 + np.exp(np.float32(-x))))
            glu[r, c] = bf16(np.array([np.float32(s * up[r, c])], dtype=np.float32))[0]

    out = OUT / "norm_glu.safetensors"
    write_safetensors(
        out,
        {
            "norm_w": ("F32", norm),
            "h": ("F32", h),
            "shift": ("F32", shift),
            "scale": ("F32", scale),
            "y": ("F32", y),
            "gate": ("F32", gate),
            "up": ("F32", up),
            "glu": ("F32", glu),
        },
    )
    print(f"norm_w {norm.shape}, rows={rows}, cols={cols}, eps=1e-5")
    print(f"wrote {out} ({out.stat().st_size / 2**20:.1f} MiB)")
    print(f"y stats: mean={y.mean():.5f} std={y.std():.5f} min={y.min():.4f} max={y.max():.4f}")


if __name__ == "__main__":
    main()
