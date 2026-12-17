import json, struct
p = r'C:\models\vae\minimax_h3_image_vae_fp16.safetensors'
f = open(p, 'rb'); hlen = struct.unpack('<Q', f.read(8))[0]
hdr = json.loads(f.read(hlen).decode())
for n in ['decoder.x_embedder.weight', 'decoder.proj_out.weight', 'post_quant_conv.weight',
          'decoder.norm_out.weight', 'decoder.register_tokens', 'decoder.mask_token']:
    if n in hdr:
        print(n, hdr[n]['shape'])
print('--- block 0 ---')
for n in sorted(hdr):
    if n.startswith('decoder.transformer_blocks.0.'):
        print(n, hdr[n]['shape'])
