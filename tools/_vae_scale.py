import json, struct
import numpy as np
p = r'C:\models\vae\minimax_h3_image_vae_fp16.safetensors'
f = open(p, 'rb'); hlen = struct.unpack('<Q', f.read(8))[0]
hdr = json.loads(f.read(hlen).decode()); base = 8 + hlen
def load(n):
    s, e = hdr[n]['data_offsets']; f.seek(base + s); raw = f.read(e - s)
    return np.frombuffer(raw, np.float16).astype(np.float32)
for n in ['decoder.transformer_blocks.0.scale1', 'decoder.transformer_blocks.0.scale2',
          'decoder.transformer_blocks.5.scale1', 'decoder.transformer_blocks.23.scale2']:
    a = load(n)
    print(f'{n:48s} mean={a.mean():.4f} std={a.std():.4f} min={a.min():.4f} max={a.max():.4f}')
