"""Dump the safetensors header of a checkpoint without loading the tensors.

Prints: file size, tensor count, dtype histogram, the __metadata__ block (where ComfyUI
stores quantization info such as comfy_quant), and the full list of tensor names + shapes.

Usage:  python tools/inspect_ckpt.py <file> [--names N] [--filter SUBSTR]
"""
from __future__ import annotations

import argparse
import json
import struct
from collections import Counter
from pathlib import Path


def read_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(hlen).decode("utf-8"))
    return header, hlen + 8


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--names", type=int, default=40, help="how many tensor names to print")
    ap.add_argument("--filter", default="", help="only print names containing this substring")
    args = ap.parse_args()

    path = Path(args.file)
    size = path.stat().st_size
    header, data_off = read_header(path)
    meta = header.pop("__metadata__", None)
    tensors = {k: v for k, v in header.items()}

    dtypes = Counter(v["dtype"] for v in tensors.values())
    total_elems = sum(
        int(__import__("math").prod(v["shape"])) for v in tensors.values()
    )

    print(f"file      : {path}")
    print(f"size      : {size / 2**30:.2f} GiB")
    print(f"header    : {data_off} bytes, {len(tensors)} tensors")
    print(f"elements  : {total_elems / 1e9:.2f} B")
    print(f"dtypes    : {dict(dtypes)}")
    if meta:
        print("metadata  :")
        for k, v in meta.items():
            text = str(v)
            if len(text) > 400:
                text = text[:400] + " ..."
            print(f"  {k} = {text}")

    names = [n for n in tensors if args.filter in n]
    print(f"\ntensors ({len(names)} matching '{args.filter}'), first {args.names}:")
    for n in names[: args.names]:
        v = tensors[n]
        print(f"  {n:72s} {v['dtype']:6s} {v['shape']}")

    # A quick structural summary: how many tensors per top-level prefix.
    print("\ntop-level prefixes:")
    counts = Counter(n.split(".")[0] for n in tensors)
    for k, c in counts.most_common(20):
        print(f"  {k:40s} {c}")


if __name__ == "__main__":
    main()
