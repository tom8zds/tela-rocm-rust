"""Cut a small slice out of a real tela checkpoint and produce a dequant golden.

This is how the Rust side gets checked against *real* weights without loading 19 GiB:
take the first N output rows of one quantized linear, dequantize them in numpy exactly as
tela-rocm/weights.py does (`Int8ConvRotLinear.dequant`), and write both the raw slice and
the float result into a small safetensors fixture.

Usage:
  python tools/make_real_slice_fixture.py <checkpoint> [--tensor NAME] [--rows 32]
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

GROUP = 256
OUT = Path(__file__).resolve().parents[1] / "reference" / "fixtures"


def hadamard256() -> np.ndarray:
    h4 = np.array(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=np.float64
    ) / 2.0
    h = h4
    for _ in range(3):
        h = np.kron(h, h4)
    return h


def read_header(path: Path):
    f = open(path, "rb")
    (hlen,) = struct.unpack("<Q", f.read(8))
    header = json.loads(f.read(hlen).decode("utf-8"))
    return header, 8 + hlen, f


def read_slice(f, base: int, meta: dict, nbytes: int) -> bytes:
    start, end = meta["data_offsets"]
    if start + nbytes > end:
        raise ValueError(f"requested {nbytes} bytes but tensor holds {end - start}")
    f.seek(base + start)
    return f.read(nbytes)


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
    ap.add_argument("--tensor", default="blocks.0.attn.qkv_proj.weight")
    ap.add_argument("--rows", type=int, default=32)
    ap.add_argument("--name", default="real_w4a8_slice")
    args = ap.parse_args()

    ckpt = Path(args.checkpoint)
    header, base, f = read_header(ckpt)

    wname = args.tensor
    sname = wname.replace(".weight", ".weight_scale")
    qname = wname.replace(".weight", ".comfy_quant")
    for n in (wname, sname):
        if n not in header:
            raise SystemExit(f"missing tensor {n}")

    wmeta, smeta = header[wname], header[sname]
    n_total, k = wmeta["shape"]
    rows = min(args.rows, n_total)
    print(f"{wname}: {wmeta['dtype']} {wmeta['shape']}, taking {rows} rows")
    print(f"{sname}: {smeta['dtype']} {smeta['shape']}")

    if qname in header:
        qmeta = header[qname]
        qlen = min(4096, qmeta["data_offsets"][1] - qmeta["data_offsets"][0])
        raw = read_slice(f, base, qmeta, qlen)
        print("comfy_quant:", raw.decode("utf-8", "ignore").rstrip("\x00"))

    codes = np.frombuffer(read_slice(f, base, wmeta, rows * k), dtype=np.int8).reshape(rows, k)
    scale = np.frombuffer(read_slice(f, base, smeta, rows * 4), dtype=np.float32).reshape(rows, 1)
    f.close()

    # tela-rocm/weights.py: dequant = codes * scale, then rotate back per 256 group (f64 accumulate).
    h = hadamard256()
    w = codes.astype(np.float64) * scale.astype(np.float64)
    groups = k // GROUP
    w = (w.reshape(rows, groups, GROUP) @ h).reshape(rows, k)
    golden = w.astype(np.float32)

    out = OUT / f"{args.name}.safetensors"
    write_safetensors(
        out,
        {
            "codes": ("I8", codes),
            "scale": ("F32", scale.reshape(rows)),
            "w": ("F32", golden),
        },
    )
    print(f"wrote {out} ({out.stat().st_size / 2**20:.1f} MiB)  rows={rows} k={k}")
    print(f"golden stats: mean={golden.mean():.5f} std={golden.std():.5f} "
          f"min={golden.min():.5f} max={golden.max():.5f}")


if __name__ == "__main__":
    main()
