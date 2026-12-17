"""Decode a latent with ComfyUI's own MiniMax-H3 image VAE.

This is the decisive split: if ComfyUI's VAE turns our latent into a picture, the DiT output
is fine and our VAE path is wrong; if it also comes out as noise, the DiT output is wrong.

    python tools/comfy_vae_decode.py <latent.bin> <out.png> [h_lat w_lat]
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
import torch

COMFY = Path(r"C:\comfyui")
sys.path.insert(0, str(COMFY))

VAE_PATH = Path(r"C:\models\vae\minimax_h3_image_vae_fp16.safetensors")


def main() -> None:
    latent_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    h_lat = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    w_lat = int(sys.argv[4]) if len(sys.argv) > 4 else 8

    raw = np.fromfile(latent_path, dtype=np.float32)
    assert raw.size == 24 * h_lat * w_lat, f"expected {24*h_lat*w_lat} floats, got {raw.size}"
    # our dump is [24, h*w] channel-major -> [1, 24, 1, h, w]
    z = torch.from_numpy(raw.reshape(24, h_lat, w_lat)).unsqueeze(0).unsqueeze(2)

    import comfy.sd
    import comfy.utils

    sd = comfy.utils.load_torch_file(str(VAE_PATH))
    vae = comfy.sd.VAE(sd)
    vae.first_stage_model.eval()
    print("vae class:", type(vae.first_stage_model).__name__)

    with torch.no_grad():
        img = vae.decode(z)
    print("decoded:", tuple(img.shape), "min/max:", float(img.min()), float(img.max()))

    if img.dim() == 5 and img.shape[-1] == 3:
        x = img[0, 0].clamp(0, 1).cpu().numpy()
    elif img.dim() == 5:
        x = img[0, :, 0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    else:
        x = img[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    u8 = (x * 255.0).round().astype(np.uint8)
    h, w = u8.shape[0], u8.shape[1]
    import zlib

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    raw_rows = b"".join(b"\x00" + u8[y].tobytes() for y in range(h))
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw_rows, 6))
           + chunk(b"IEND", b""))
    out_path.write_bytes(png)
    print("wrote", out_path, f"{w}x{h}")


if __name__ == "__main__":
    main()


