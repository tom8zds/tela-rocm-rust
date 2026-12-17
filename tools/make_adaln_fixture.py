"""AdaLN-curve fixture: sample the curve table and project it, from real weights.

tela's image checkpoint replaces the time-embedding MLP with a curve form:

    position = clamp(t, 0, 1) * (1025 - 1)
    low      = min(floor(position), 1023)
    w        = position - low
    start    = table[low],  end = table[low + 1]
    curve    = |w| < 0.5 ? start + w * (end - start) : end - (end - start) * (1 - w)

    mod[t]   = curve(t) @ W^T + b        # W is [96768, 8], b is [96768]

(the two branches are algebraically identical and numerically different; tela's kernel picks
the second one for w >= 0.5, so the port has to do the same to stay bit-comparable)

Usage: python tools/make_adaln_fixture.py <checkpoint> [--block 0]
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "reference" / "fixtures"
CURVE_POINTS = 1025
CURVE_WIDTH = 8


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
    elif dt == "I8":
        arr = np.frombuffer(raw, dtype=np.int8)
    else:
        raise ValueError(f"unsupported dtype {dt}")
    return arr.reshape(meta["shape"])


def sample_curve(table: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Vectorised version of tela's curve_kernel, kept in float32 like the kernel."""
    pos = (np.clip(t, 0.0, 1.0).astype(np.float32) * np.float32(CURVE_POINTS - 1)).astype(np.float32)
    low = np.minimum(np.floor(pos).astype(np.int64), CURVE_POINTS - 2)
    w = (pos - low.astype(np.float32)).astype(np.float32)
    start = table[low]                       # [n, 8]
    end = table[low + 1]
    lerp = start + w[:, None] * (end - start)
    rev = end - (end - start) * (1.0 - w[:, None])
    return np.where((np.abs(w) < 0.5)[:, None], lerp, rev).astype(np.float32)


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
    args = ap.parse_args()

    path = Path(args.checkpoint)
    header, base, f = read_header(path)

    table = read_tensor(f, base, header["adaln_t_table"])
    wname = f"blocks.{args.block}.adaln_proj.linear.weight"
    bname = f"blocks.{args.block}.adaln_proj.linear.bias"
    W = read_tensor(f, base, header[wname])      # [96768, 8] f16 -> f32
    B = read_tensor(f, base, header[bname])      # [96768] bf16 -> f32
    f.close()

    print(f"adaln_t_table {table.shape} {table.dtype}")
    print(f"{wname} {W.shape}  bias {B.shape}  out_size={W.shape[0]}")
    assert table.shape == (CURVE_POINTS, CURVE_WIDTH)
    assert W.shape[1] == CURVE_WIDTH

    # Timesteps that actually occur: sigma grid from the checkpoint metadata, plus a few edges.
    cfg = json.loads(header["__metadata__"]["config"]) if "__metadata__" in header else {}
    sigmas = cfg.get("transformer", {}).get("pdd_sigmas", [1.0, 0.75, 0.5, 0.25, 0.0])
    t_values = np.array([1.0 - float(s) for s in sigmas] + [0.0, 1.0, 0.5123, 0.9999], dtype=np.float32)

    curve = sample_curve(table, t_values)                     # [n, 8]
    mod = curve.astype(np.float64) @ W.astype(np.float64).T + B.astype(np.float64)
    mod = mod.astype(np.float32)

    out = OUT / "adaln_curve.safetensors"
    write_safetensors(
        out,
        {
            "table": ("F32", table.astype(np.float32)),
            "t": ("F32", t_values),
            "w": ("F32", W.astype(np.float32)),
            "b": ("F32", B.astype(np.float32)),
            "curve": ("F32", curve),
            "mod": ("F32", mod),
        },
    )
    print(f"wrote {out} ({out.stat().st_size / 2**20:.1f} MiB)")
    print(f"t = {t_values}")
    print(f"curve[0] = {curve[0]}")
    print(f"mod: shape={mod.shape} mean={mod.mean():.5f} std={mod.std():.5f} "
          f"min={mod.min():.4f} max={mod.max():.4f}")


if __name__ == "__main__":
    main()
