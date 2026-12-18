# Comfy Kitchen HIP attention

This directory contains the HIP attention sources and headers from
[Comfy Kitchen v0.2.41](https://github.com/Comfy-Org/comfy-kitchen/tree/cbc44a5b7cc3b8f910ef76ae5251c94971eb05d1/comfy_kitchen/backends/hip).
The upstream [Apache 2.0 license](LICENSE) and [NOTICE](NOTICE) are included.
The notice describes the full upstream distribution. This build links only
native HIP objects, with no upstream Python, CUDA or Torch runtime.

Local adaptations for H3 on gfx1100 are listed below.

- `architecture_config.h` specializes the upstream CMake template for gfx1100.
- `sage_attention/int8_attn.hip` retains the unmasked D128 BF16 entry point,
  writes BTHD directly and batches query launches without changing the key range.
- `ck-int8-tiled` changes the dense D128 V write in `sage_attention/quant_v_int8.hip`
  and the corresponding 16-byte load in `sage_attention/int8_attn.hip`. Each
  `[BH, Tp/64, D, 64]` tile is contiguous. The channel scale still covers all
  keys. Dense Q/K quantization, probability rounding, key order and the D64
  decoder layout are unchanged.
- `sage_attention/sol_attn_exact.hip` batches queries and indexes the full
  per-head routing table. `launchers.h`, `sage_attention/sol_attn.hip` and
  `sage_attention/sol_attn_route.hip` preserve both the dense prefix and
  the reference suffix during routing. SOL uses tau 1, the pooled tail and
  no token augmentation. Routing is approximate and can change the output.
- `ck-sol-tiled` changes the V transpose and exact kernel together. The
  optional `[BH, Tp/64, D, 64]` layout stores a routed tile in one contiguous
  8 KiB span. It uses 16-byte K/V loads, the same route table and the same
  2,048-query batches. The original `ck-sol` keeps `[BH, D, Tp]`.
- The test-only tiled SOL staging probe compares batched K/V vector loads
  and register prefetch of the next routed block in `sol_attn_exact.hip`.
  Both preserve the LDS layout, use local-memory workgroup fences and reuse
  the existing quantization, route table and exact-pass math. The normal
  dispatcher selects the original schedule.
- The test-only dispatch probe in `sol_attn_exact.hip` sorts independent
  query workgroups within a 32-block batch, by descending routed work per
  head or per group of up to eight blocks. The mapping occupies dead
  preprocessing scratch. The exact kernel recovers the original head and
  query-block ID before accessing any route, K/V, or output row.
- The test-only spatial SOL probe passes a validated row permutation to
  `sol_attn_preprocess.hip` and `sol_attn_exact.hip`. Q is gathered after
  RoPE; the output is scattered back to the original row. K/V stay in raster
  order. `sol_attn_route.hip` protects the original key-block neighborhood
  of every query in the regrouped tile. Production calls pass a null map.
- The test-only head pilot in `sol_attn_exact.hip` compares sparse and
  all-key results at 2, 4 or 8 video query blocks using the pending output
  as scratch. Short pilots use nested subsets of the original eight strata.
  GPU kernels rank heads by squared error and replace the route
  list and pooled state of selected heads before the regular exact pass.
  The tier diagnostic instead reruns `sol_attn_route.hip` only for selected
  heads at tau 0 or 0.5, refreshing both the routed list and pooled tail.
  Unselected heads retain the original tau 1 state. The same 8 bytes per
  head hold the score and tier flag. Production and decoder launches pass
  a zero head budget.
- `TELA_VIDEO_CK_COMPACT=1` lets the H3 adapter pack INT8 V into the D128
  BF16 Q allocation after the Q/K quantization kernels finish on the same
  stream. The dense and SOL plans omit the V slot and both consumers use
  the external pointer. SOL token augmentation and D64 decoding never use
  this layout. The standard plans retain the internal V slot.
- `TELA_VIDEO_CK_COMPACT=2` also places quantized K in the second half of
  padded BF16 Q. This requires the unmasked dense Q kernel to finish before
  the K kernel, and SOL `prep_q` to finish before `prep_k`, on one stream.
  V still occupies the first half. Dense K uses live rows, SOL K uses
  64-row padding. Both plans omit the K slot and consumers use the external
  address. This is not enabled by `TELA_VIDEO_CK_COMPACT=1`.
- `TELA_VIDEO_CK_COMPACT=3` (`kv-live`) applies to direct D128 SOL on top
  of dual K/V packing. The producer V accumulator and token-only FP32 Q
  means are omitted. The centroid and threshold computations are unchanged.
  Preprocessing uses the future route list/count region, sized for the
  larger of the two lifetimes. Both phases run on the same stream. The
  chunked producer, token augmentation and scheduling probes retain their
  separate, original plans. Dense D128 CK uses the `kv` layout at this setting.
- `../video_kitchen.hip` owns the local C ABI, plan checks and exception handling.
  Include LICENSE and NOTICE with binaries containing these kernels.

## RDNA2 image attention

`mma_gfx103x.h` and `sage_attention/sage_attn_gfx103x.{h,hip}` come from
[LuXuxue/comfy-kitchen-igpu](https://github.com/LuXuxue/comfy-kitchen-igpu/tree/ebbcedbda64119b05255eb0518b0cd309390d348/comfy_kitchen/backends/hip),
community PR Comfy-Org/comfy-kitchen#206, commit `ebbcedbda64119b05255eb0518b0cd309390d348`.
These files are separate from the v0.2.41 sources. All three carry Apache-2.0
SPDX notices from the SageAttention team and Comfy Org. The fork's root
LICENSE and NOTICE are byte-identical to the files here. Include both with binaries.

Original SHA-256 values before local changes

```
fa5282bb9c23d7b6e1a5739767f05452288c5946bf11a4ca072102a041325cde  mma_gfx103x.h
ee307cfa8f0f99d6a936f167cb895affc78714457723729e513364711d50d305  sage_attention/sage_attn_gfx103x.h
8af011da9c1fca714d84a10b842c79c3f2895c09e827e67164fd4becf6ec5aec  sage_attention/sage_attn_gfx103x.hip
cd1c9ea1573c9047e9b5a3676ecc1c8f755e56f249ac1ebd8b5ceda7899037da  LICENSE
35c43127ad3acbd6bc94ff63c56684a7c26eedf07795e596c8105a0476dae2ea  NOTICE
```

Tela specializes the HIP launchers and tile for unmasked noncausal D128,
BF16 input/output and prepacked Q/K at every length. V uses the same sequence
and head stride conventions as Q/K. The PV dot builtin's clamp flag is disabled
because `v_dot2_f32_f16 ... clamp` clips signed partial sums to [0,1].
The device build rejects a mismatched architecture. `../image_rdna2.hip` owns
the C ABI, K centering, V conversion, validation and workspace layout.
