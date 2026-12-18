"""Generate a small ConvRot INT8 fixture + golden for the Rust M0 parity test.

CPU only: never imports torch, never touches the GPU.
The maths mirrors tela-rocm/weights.py:
    GROUP = 256, H = kron^4(H4/2)
    w_rot[n, k] = codes[n, k] * scale[n]                    (stored basis)
    x_rot       = x.view(m, k//256, 256) @ H
    sx          = max|x_rot| / 127  (clamped)
    q           = round_half_even(x_rot / sx).clip(-127, 127)  as int8
    acc         = q @ codes^T                                   as int32
    y           = acc * sx * scale + bias                       as float32

Writes target/fixtures/convrot_small.safetensors or --out FILE (create only).

The .safetensors file is written by hand: 8-byte LE header length, JSON header, raw data.
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

GROUP = 256
OUT = Path(__file__).resolve().parents[1] / "target" / "fixtures" / "convrot_small.safetensors"


def hadamard256() -> np.ndarray:
    h4 = np.array(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=np.float64
    ) / 2.0
    h = h4
    for _ in range(3):
        h = np.kron(h, h4)
    assert h.shape == (256, 256)
    return h


def rotate_activations(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    m, k = x.shape
    assert k % GROUP == 0, "fixture uses a K that is a multiple of 256"
    return (x.reshape(m, k // GROUP, GROUP).astype(np.float64) @ h).reshape(m, k)


def quantize_rows(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scale = np.maximum(np.abs(x).max(axis=-1, keepdims=True), 1e-30) / 127.0
    q = np.round(x / scale).clip(-127, 127).astype(np.int8)
    return q, scale.astype(np.float32)


def write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    blobs: list[bytes] = []
    offset = 0
    for name, (dtype, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        blobs.append(raw)
    hjson = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # safetensors pads the header to a multiple of 8 with spaces.
    pad = (-len(hjson)) % 8
    hjson += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as f:
        f.write(struct.pack("<Q", len(hjson)))
        f.write(hjson)
        for b in blobs:
            f.write(b)


def build(m: int, n: int, k: int, seed: int) -> dict[str, tuple[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    h = hadamard256()

    # Weights live in the rotated basis, exactly as the checkpoint stores them.
    codes = rng.integers(-120, 121, size=(n, k), dtype=np.int16).astype(np.int8)
    wscale = (rng.random(n, dtype=np.float32) * 0.01 + 0.001).astype(np.float32)
    bias = rng.normal(0.0, 0.05, size=n).astype(np.float32)
    x = rng.normal(0.0, 1.0, size=(m, k)).astype(np.float32)

    x_rot = rotate_activations(x, h)
    q, sx = quantize_rows(x_rot)
    acc = q.astype(np.int32) @ codes.astype(np.int32).T          # [m, n] int32
    y = acc.astype(np.float32) * sx.reshape(m, 1) * wscale.reshape(1, n)
    y = (y + bias.reshape(1, n)).astype(np.float32)

    return {
        "codes": ("I8", codes),
        "scale": ("F32", wscale),
        "bias": ("F32", bias),
        "x": ("F32", x),
        # Intermediates, so the Rust side can gate on the quantization step alone.
        "x_rot": ("F32", x_rot.astype(np.float32)),
        "q": ("I8", q),
        "sx": ("F32", sx),
        # The int32 accumulator, so a GPU GEMM can be gated bit-exactly on integers.
        "acc": ("I32", acc),
        # Reference output, kept in the same file so the Rust side needs one reader.
        "y": ("F32", y),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    out = parser.parse_args().out
    m, n, k = 64, 128, 512
    tensors = build(m, n, k, seed=20261213)
    try:
        write_safetensors(out, tensors)
    except FileExistsError:
        parser.error(f"refusing to overwrite {out}, choose a new --out path")
    y = tensors["y"][1]
    print(f"fixture m={m} n={n} k={k}")
    print(f"golden shape={y.shape} dtype={y.dtype} "
          f"mean={y.mean():.6f} std={y.std():.6f} "
          f"min={y.min():.6f} max={y.max():.6f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
