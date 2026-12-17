"""Deep-dump a ComfyUI-style safetensors checkpoint: structure, quant metadata, blocks.

Reads only the header plus the small U8 "comfy_quant"/"config" blobs, so it is fast even
for a 20 GiB file.

Usage: python tools/dump_model.py <file> [--out JSON] [--block 0]
"""
from __future__ import annotations

import argparse
import json
import struct
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def read_header(path: Path):
    # The handle stays open on purpose: the caller reads small blobs out of the payload.
    f = open(path, "rb")
    (hlen,) = struct.unpack("<Q", f.read(8))
    header = json.loads(f.read(hlen).decode("utf-8"))
    base = 8 + hlen
    return header, base, f


def read_bytes(f, base: int, meta: dict) -> bytes:
    start, end = meta["data_offsets"]
    f.seek(base + start)
    return f.read(end - start)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--out", default="")
    ap.add_argument("--block", type=int, default=0)
    args = ap.parse_args()

    path = Path(args.file)
    header, base, f = read_header(path)
    meta_block = header.pop("__metadata__", None)
    tensors = header

    # ---- quant descriptors (short JSON/U8 blobs) ---------------------------
    print("== comfy_quant descriptors ==")
    seen = set()
    for name, v in tensors.items():
        if not name.endswith("comfy_quant") and name != "comfy_quant":
            continue
        raw = read_bytes(f, base, v)
        try:
            text = raw.decode("utf-8").rstrip("\x00")
        except UnicodeDecodeError:
            text = raw.hex()
        if text not in seen:
            seen.add(text)
            print(f"  [{len(seen)}] {text}")
            if len(seen) >= 4:
                break

    if meta_block:
        print("\n== __metadata__ ==")
        for k, v in meta_block.items():
            print(f"  {k} = {v if len(str(v)) < 300 else str(v)[:300] + ' ...'}")

    # ---- block structure --------------------------------------------------
    block_ids = sorted(
        {int(n.split(".")[1]) for n in tensors if n.startswith("blocks.")}
    )
    print(f"\n== blocks: {len(block_ids)} (ids {block_ids[:3]} ... {block_ids[-3:]}) ==")

    prefix = f"blocks.{args.block}."
    print(f"\n== tensors of blocks.{args.block} ==")
    for n in sorted(tensors):
        if n.startswith(prefix):
            v = tensors[n]
            print(f"  {n[len(prefix):]:44s} {v['dtype']:6s} {v['shape']}")

    # ---- non-block tensors ------------------------------------------------
    print("\n== everything outside blocks.* ==")
    for n in sorted(tensors):
        if not n.startswith("blocks."):
            v = tensors[n]
            print(f"  {n:52s} {v['dtype']:6s} {v['shape']}")

    # ---- per-block tensor signature (should be identical for all blocks) --
    sigs = defaultdict(list)
    for n, v in tensors.items():
        if n.startswith("blocks."):
            parts = n.split(".")
            sigs[".".join(parts[2:])].append(v["dtype"] + str(list(v["shape"])))
    print(f"\n== distinct per-block tensor signatures: {len(sigs)} ==")
    for k in sorted(sigs)[:40]:
        vals = Counter(sigs[k])
        print(f"  {k:44s} n={len(sigs[k])} variants={dict(vals)}")

    if args.out:
        dump = {
            "file": str(path),
            "size_bytes": path.stat().st_size,
            "metadata": meta_block,
            "block_count": len(block_ids),
            "tensors": {n: {"dtype": v["dtype"], "shape": v["shape"]} for n, v in tensors.items()},
        }
        Path(args.out).write_text(json.dumps(dump, indent=1), encoding="utf-8")
        print(f"\nwrote {args.out}")

    f.close()


if __name__ == "__main__":
    main()
