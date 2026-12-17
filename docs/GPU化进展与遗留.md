# GPU 化进展与遗留问题

当前运行状态请先看 [ROCm 10.2 实机记录](ROCm10-DiT验证.md) 和 [Studio 接入](Tela-H3-Studio.md)。下文保留早期开发过程和当时的测量条件。`3360fd4` 起，普通文生图、参考图与画布统一使用 HIP 文本塔、精炼器、图像投影、DiT 块和 VAE。旧的 `TELA_TE_PIPELINE` 选项已退出正式入口。`tela-core` 的参考实现用于独立校验，正式入口没有选择 CPU 模型推理的开关。主机仍处理分词、采样调度、部分张量准备与图像格式转换。

## 一、已经验证通过的（有独立对拍证据）

| 组件 | 验证方式 | 结果 |
|---|---|---|
| ConvRot INT8 反量化 | 172,032 个真实权重值 vs numpy | 逐位一致 |
| AdaLN 曲线 + 投影 | 1,064,448 个值 vs torch | 逐位一致 |
| AdaNorm / SwiGLU | vs torch | 逐位一致 |
| Qwen3-VL 文本塔 50 层 | 真实权重 vs torch | rel 0.13% |
| token refiner | 真实权重 vs torch | rel 0.40% |
| DiT block（CPU） | 真实权重 vs torch | rel 0.53% |
| PDD 头混合 | 与 ComfyUI `_pdd_head` 逐行对照 | 完全一致 |
| PDD 采样 | vs tela-rocm `res_multistep` | rel 1.2e-7 |
| 图像 VAE 解码 | 同一个 latent 用 ComfyUI 的 `MiniMaxH3ImageVAE` 解码 | **PSNR 54.7 dB**（512/1024 均验证） |

CPU 路径端到端可用：`tela-image --prompt "..." --size 512` 能出图（512 约 20 分钟）。

## 二、GPU 化：block 已通过真实权重对拍，端到端可出图

### 已实现并单测通过的 kernel（`tela-hip/csrc/`）

| kernel | 精度（vs CPU） |
|---|---|
| `convrot_prep.hip` 旋转+量化（f64 累加，f32/bf16 两个入口） | 逐位一致 |
| `convrot_epilogue.hip` `acc*sx*sw+bias → bf16` | 逐位一致 |
| `block_ops.hip` ada_norm（含门控残差，per-modulation） | 6.2e-5 |
| `block_ops.hip` swiglu | 逐位一致 |
| `block_ops.hip` gated_residual | 1.2e-10 |
| `block_ops.hip` split3 / split2 / copy | — |
| `attn.hip` 无掩码注意力（warp 级，56 头 × 128） | 1.7e-3 |
| `qk_rope.hip` per-head RMSNorm + split-half RoPE | 7.0e-6 |

### block 装配（`tela-hip/src/dev_block.rs`）

按 `dit_block_forward` 的顺序串起来，activation 全程在显存。速度已达成目标：

```
rows=265（512×512）
单 block 稳态 25.9 ms
50 blocks × 6 steps 预计 7.8 s      （CPU 路径同配置约 20 分钟）
```

新增 `block-diag`（`tela-hip/src/bin/block_diag.rs`）：用真实 block-0 权重 + torch fixture
（`reference/fixtures/dit_block.safetensors`）逐段导出 device 中间量（msa/qkv/attn/proj/
h_attn/h2/fc1/act/mlp/h_out）并与 torch golden 对比。当前各段 std 比值均为 1.000，
rel_l2 最差 1.8e-2（fc1/act 的 int8 code 受 bf16 输入舍入影响），h_out rel_l2 5.5e-3。

## 三、已修复的问题（“数值放大/NaN”的真实原因）

“每经过一个 block 放大约 1.9 倍”是误判：少跑 block 时 `x0` 的 std 本来就大。
用同一组输入实测：3 个 block 时 CPU 与 device 的 `x0` std 都是 ~10.4，50 个 block 时
两者都是 ~1.5。真正的问题是 device 侧的缓冲区越界：

| 问题 | 表现 | 修复 |
|---|---|---|
| GEMM 累加缓冲按 `QKV_DIM`(21504) 分配，`fc1` 输出宽 28672 | 写越界 3.7 MB（rows=128 时），随机位置被踩 → 驱动超时 / launch failure | `ACC_DIM = max(QKV_DIM, 2*FFN)` |
| prep 的 `q_i8`/`xr` 按 `HIDDEN`(5376) 分配，但 `out_proj` 的 K=7168、`fc2` 的 K=14336 | 每步越界写，27/50 block 时出现 NaN / HIP 719 | `MAX_K = max(HIDDEN, INNER, FFN)` |
| `--device` 把全部 50 个 block 的设备权重（19.5 GB）与 27 个 CPU 缓存副本同时驻留 | WDDM 严重超配 → 随机 `HIP 719` | 设备路径不再建 CPU 权重副本（`StubMatmul`），只驻留 `resident` 个 block，其余在 runner 内流式加载后释放 |

修复后：
- 50 block × 6 steps @512：采样 36.5 s，`x0` std 0.90，无 NaN
- 采样后显存 10306 MiB / 16368 MiB（修复前会打满）

## 四、与 ComfyUI 对齐：tokenizer 用错了

端到端最关键的发现：ComfyUI 的 Qwen3-VL 文本塔使用 **`comfy/text_encoders/qwen25_tokenizer`**，
而我们之前把 `TELA_TOKENIZER` 指向了 `qwen35_tokenizer`。两个词表不同（151643 vs 248044），
同一个词 token id 不同（`Ġcat` = 8251 vs 7993），导致文本条件完全错误。

- 错误 tokenizer：`a cat` @512 → 灰房间；`a red sports car...` → 两个男人
- 正确 tokenizer：`a cat` @512 → 清晰的猫（latent 用 ComfyUI 的 `MiniMaxH3ImageVAE` 解码）

ComfyUI 自身同 prompt / 512 / 6 steps 也出猫，说明 device 管线的 DiT 输出是正确的，
该次历史对照使用 PDD/res_multistep，而 ComfyUI 使用 euler/simple。当前 H3 图像入口已统一默认六步 Euler。

## 五、GPU VAE（本轮完成，已与 ComfyUI 对齐）

`tela-hip/csrc/vae_ops.hip` + `tela-hip/src/vae_gpu.rs`：fp16 存储（保存 bf16 舍入后的值）、
SIMT 分块 GEMM（32×32 tile，2×2/线程）、RMSNorm/RoPE/online-softmax attention/SwiGLU/
LayerScale 残差/LayerNorm/unpatchify 全部在显存。

512×512、24 层实测：

| 路径 | 时间 |
|---|---|
| CPU（原实现） | 343 s |
| GPU（含 1.46 s 权重上传） | **1.81 s** |
| GPU 纯解码 | **0.35 s** |

与 ComfyUI 的 `MiniMaxH3ImageVAE` 解同一 latent：512 **PSNR 54.7 dB**（max 7/255），
1024 **PSNR 54.4 dB**（max 26/255）。与 CPU 参考 `rel_l2 = 2.8e-3`。

VAE 之前出现 16px 网格，根因是移植时的三处语义错误（tela 与 ComfyUI 本身一致）：

1. RoPE 配对：应为 **split-half**（tela `flash.cu::rope_elem`，`d` 与 `d+p` 配对），移植写成了
   interleaved。fixture 生成脚本也跟着错，所以 CPU 单测一直是“自洽的错”。
2. 注意力前缺 **每头 q/k RMSNorm**（tela `interleaved_qkv(...).qk_rms(eps)`）。GPU 第一版还把
   q、k 的平方和混在一起归一化，CPU 版本完全没做。
3. **空间 tiled decode**：tela/ComfyUI 都用 256px tile + 64px 重叠线性混合（`split_tiles`），
   移植是整幅一次解码，网格正是 tile 边界缺失造成的。

修正后 512 的 VAE 解码（24 层、3×3 tiles）约 **0.9 s**（另加 1.4 s 权重上传）。

调试中发现的崩溃根因：`unpatchify` 里 `i / (long long)h * w` 的优先级错误（等价于
`(i/h)*w`），通道索引越界，直接触发 HIP 719 / 驱动 TDR。修复后所有测试通过。
rocWMMA fp16 路径已换成 SIMT——不是它的问题，但 SIMT 够快且更容易审计。

## 六、运行时：全部 GEMM 在 GPU（文本塔 / refiner 也完成）

- `tela-image` 无 CPU 的 DiT / VAE 分支。
- 文本塔的 int8 投影走**小 m GEMM**：提示词只有个位数 token，原先按 64 行补齐，白算 32 倍。
  `csrc/gemm_small_m.hip` 按 16 lane 归约，权重只读一遍；`m <= 8` 自动切换。
- refiner 的 bf16 权重上传后原地转 f16（`hip_bf16_to_f16`），用同一个内核；
  `LinearBf16` 增加 `Bf16Matmul` 后端（`tela-hip::bf16_gpu`）。
- 所有 ≥4 MiB 的上传改为**页锁暂存**（`PinnedBuffer` + `hipMemcpy`）：
  mmap 源直接 `hipMemcpy` 只有 ~2 GB/s，经页锁中转后 12.8 GB/s 拷贝 + 15.7 GB/s DMA。

### 实测：现在全部是 I/O 瓶颈

| 项 | 数据 |
|---|---|
| 文本塔权重 | 27.1 GB（50 层 int8），每层 ~487 MB |
| 单层 load（mmap→页锁→显存） | 220–650 ms（取决于页缓存命中） |
| 单层计算（8 个 GEMM + norm/rope/attn） | ~30 ms |
| 文本塔总计（50 层） | 29–39 s |
| 磁盘顺序读（冷） | 1.45 GB/s；`mmap` 有效 ~0.9–2 GB/s |
| 页锁 H2D / mmap 直传 | 15.7 / 2.05 GB/s |
| `hipHostRegister`（零拷贝） | Windows ROCm 不支持（`invalid argument`） |
| GPU 直接读页锁内存（zero-copy kernel） | 9.5 GB/s；读**普通文件映射直接 launch failure** |
| GPU 读显存 | 216 GB/s（逐字节流式，非峰值） |

也就是说：27 GB 权重按磁盘 1.45 GB/s 需要 ~19 s，GPU 在等数据。
`TELA_TE_TRACE=1` 会打印每层各阶段耗时。

**为什么不用零拷贝/RBAR：** ReBAR 是把显存映射给 CPU，不改变"磁盘→显存必须经过内存"。
GPU 读普通文件映射会直接 fault；读页锁内存只有 9.5 GB/s，而当前"页锁→显存"是 15.7 GB/s，
再叠加同样的 12.8 GB/s 主机拷贝，所以零拷贝只会更慢。现有路径已是该平台上的最优。

## 七、W4A8 支持（已接入）

DiT 换成 `minimax_h3_image_pruned_w4a8.safetensors`（12.55 GB，int8 版是 20.9 GB）。

格式（与 ComfyUI `w4a8_int8.py` 一致）：

| 张量 | 形状 | 含义 |
|---|---|---|
| `weight` | `I8 [n, k/2]` | 4-bit 码，低半字节 = 偶数 k，高半字节 = 奇数 k |
| `weight_codebook` | `F32 [16]` | Lloyd-Max 电平 |
| `weight_s_channel` | `F32 [n]` | 每输出通道 scale |
| `weight_s_rel` | `F8_E4M3 [n, k/16]` | 每 16 元素相对 scale |

`w = codebook[code] * s_channel[j] * s_rel[j, t/16]`，再按行重新量化为 int8
（`csrc/w4a8.hip`，与 Python 参考逐位一致）。

**关键发现**：这个 checkpoint 的权重**已经在 ConvRot 旋转基里**（去掉旋转后的 int8 码与它
的相关系数 **0.997**，256 宽分组范数比 0.998±0.006）。所以激活仍走原来的 Hadamard 旋转
+ 逐行 int8；若按"未旋转"处理会输出噪声（已实测）。

| 阶段 | int8 convrot | W4A8 |
|---|---|---|
| 文本塔 | 22.4 s | 23.2 s |
| refiner | 1.9 s | 1.9 s |
| 采样 50×6 | 40.2 s | **27.0 s** |
| VAE | 2.1 s | 2.1 s |
| 端到端 | 80.4 s | **63.4 s** |

采样没到 2× 是因为：磁盘读减半（200 MB/block），但显存里仍是 int8 的 400 MB/block，
且每次装载要跑一遍反量化。下一步把 **nibble 直接留在显存**（200 MB/block，驻留 22 → 约 40 个）
再在 GEMM 前反量化到 scratch，预计采样 12–15 s。

## 八、分层权重管理器（`tela-hip/src/tier_cache.rs`）

统一管理"显存 → 主机内存 → checkpoint"三层，容量双约束、按热度自动升降级：

- **准入控制**：只有比最冷驻留项更热的新块才准入。纯 LRU 在"50 个 block、只能装 20 个"的循环扫描下
  必然抖动（实测：0 次显存命中、280 次驱逐、采样 80 s 级），准入控制后稳定为
  `110 显存命中 / 190 磁盘装载 / 0 驱逐`。
- **显存预算**：`driver_free - WDDM reserve`，运行中每 8 个 block 复查一次，压力上升就自动收缩
  （收缩 = 降级，不溢出到系统内存）。
- **主机层**：`TELA_HOST_TIER_MB` 显式开启。默认关闭：32 GiB 机器上文本塔 27 GB 的页缓存
  与本机副本互相挤占，实测反而更慢（int8：44 s → 60 s）。
- **预读**：独立线程按需读下一块，与当前块的 GEMM 重叠；重复请求去重。

| 配置（512，W4A8） | 采样 |
|---|---|
| 手写前缀驻留 + 预读（旧实现） | 27.0 s |
| 管理器，主机层关 | **42.0 s** |
| 管理器，主机层 12 GiB | 32.7 s |
| 管理器，预算取 driver free 全额 | 57.5 s（显存溢出） |

结论：管理器行为正确（无抖动、无溢出、自动降级），但在本机比手写策略慢约 15 s，
差在驻留 21 个 vs 22 个、以及预读与上传的重叠时机。真正的下一步是让 **nibble 直接驻留显存**
（200 MB/block，驻留翻倍到 ~40 个），那才需要管理器，也才能把手写策略甩开。

### 8.1 nibble 常驻 + 每阶段开销（本轮实测收益）

先量清楚，再改。`TELA_BLOCK_TRACE=1` 给出单 block 的分段耗时（512，258 行）：

| 段 | ms/block |
|---|---|
| norm1 / norm2 / rope / swiglu | 0.005 – 0.011（合计 <0.1%） |
| **attention** | **0.004** |
| qkv GEMM | 8.59 |
| out_proj GEMM | 5.47 |
| fc1 GEMM | 5.22 |
| fc2 GEMM | 8.57 |
| 合计 | **27.9** |

300 次 block = 8.4 s，而采样 42 s → **33 s 是权重装载与逐块开销**。据此做了四件事：

| 改动 | 采样 |
|---|---|
| 原状（int8 常驻 400 MB/block） | 42.0 s |
| nibble 常驻（W4A8 打包 216 MB/block，用时展开） | 31.3 s |
| 预算从 `reserve` 放宽 2 GiB + 采样后 `clear()` 给 VAE 让位 | 28.8 s |
| 调制向量常驻（原每 block 6 次分配 + 上传） | 25.1 s |
| device 路径不再 `block_at(i)` 载入 400 MB 权重（只要 adaLN 小张量） | 25.0 s |
| `h` 在整段 block 扫描中留在显存（原来每 block 往返 + bf16 往返转换） | **24.5 s** |

冷页缓存时同一份代码是 36 s（55 次磁盘装载），热时 24.5 s —— 差异全在页缓存，不在代码。
`x0` 与改动前**逐位一致**，输出图也逐像素相同。

### 8.2 装载开销的真相：不是反量化，是读盘与计算抢带宽

`TELA_BLOCK_TRACE=1` 的逐段数字（28.3 ms/block）与 runner 的墙钟（76 ms/block）对不上，
差 48 ms。逐层加探针后定位：

| 观测 | 结论 |
|---|---|
| `PackedWeights::materialize`（展开成 int8） | **0.018 ms/block**，不是瓶颈 |
| `TierCache::ensure` 内部计时 | 命中 **300 ns** |
| 同一区段外层计时 | 47 ms → 时间不在缓存逻辑 |
| 首轮装载与 block 计算交错时 | 每块多 48 ms |
| 改为采样前**一次预装全部 50 块** | 命中 300/300，采样 **10.2 s**，34 ms/block（28 数学 + 6 开销） |

即：读盘线程与 GEMM 抢 PCIe/内存带宽，把每个块的墙钟拉长一倍。修法是**采样前预装**，
而不是把反量化融进 GEMM（后者 0.018 ms/block，省不到东西）。

| 配置（512，W4A8） | 装载 | 采样 |
|---|---|---|
| 流式 + 预读线程 | 混在采样里 | 22.3 s |
| 采样前一次预装（冷盘） | 12.3 s | **10.2 s** |
| 合计 | | 22.5 s → 与流式持平，但去噪期间零磁盘抖动 |

### 8.3 attention：三条不同的路径，只有 DiT 的那条是瓶颈

| 位置 | 实现 | 规模（1088x1920） | 耗时 |
|---|---|---|---|
| DiT（56 头 × 128，非因果） | `attn.hip::attn_flash_kernel`：key 分块进 LDS、每 warp 4 个 query 行、online softmax | rows 2060 | 248 → **53.6 ms/次**（300 次 ≈ 74 → 16 s） |
| VAE（16 头 × 64） | `vae_ops.hip::attn_kernel`，warp per (row,head)；VAE 按 256px tile 解码，seq≈256 | ~256 | 整体 6.5 s（含 1.3 s 权重） |
| 文本塔（Qwen3-VL，GQA 因果） | **CPU** 三重循环（`text_encoder.rs`） | s≈20 | 可忽略 |
| token refiner | **CPU**（`refiner.rs`） | rows≈20 | 可忽略 |

DiT 旧 kernel 每个 (row, head) 的 warp 都重读全部 K/V：2060 行时每块约 120 GB 流量。
新 kernel 把 K/V 按 64 key 分块搬进 LDS、一个 warp 覆盖 4 个 query 行，流量降 4 倍且
softmax 全程在寄存器里。与旧实现的对拍：rel_l2 **1.8e-5 / 3.2e-5 / 4.6e-5**（64/130/258 行）。

### 8.4 早期 attention 计时的局限

> 2026-12-13 更正。下方 0.004 ms 是异步启动时间，无法据此计算 attention 占比。`c68df7b` 起诊断时逐段同步。2060 行实测见 [ROCm 10.2 实机对照](ROCm10-DiT验证.md)。

- 本仓 attention 是 **0.004 ms/block、占 block 时间 0.014%**。任何 attention kernel 优化上限就是这个数。
- 本机 `comfyui-h3-sla-attention-rocm` 提供的是 **SLA（块稀疏）注意力后端**，用于配套的 turbo LoRA；那是换算法（改质量/改模型），不是 kernel 加速。
- 真正值得学的是 `ComfyUI-INT8-Fast-ROCM` 的 `asym_w4a8_int8` 权重格式（已接入）与它在 RDNA3 上的 GEMM tile 选择；我们的 int8 GEMM 目前
  qkv 59.6 GFLOP / 8.6 ms = **6.9 TOPS**，fc2 39.7 / 8.6 = **4.6 TOPS**，还有 2–3 倍空间，
  但即使 GEMM 全部翻倍也只省 4 s（8.4 → 4.2 s），不如把剩下 16 s 的装载开销继续压。

### 8.5 原 LDS GEMM 测试的驱动超时（已修复）

给 int8 WMMA kernel 加 LDS 分块（64x32x64，int4 合流装载）后：

| 形状 | 结果 |
|---|---|
| 256³ / 1024³ / 2060x1024x5376 / 64x21504x5376 | 正常，**19.9 TOPS**（原 13.5） |
| **2060x21504x5376**（DiT qkv 真实形状） | 卡死 → 驱动 TDR，`hipErrorLaunchFailure (719)` |

`fd106fc` 恢复的独立测试直接传入 `m=2060`，最后一个 16 行片段只有 12 行有效，完整写回会多写 336 KiB。`6701aa5` 修正边界后，在原机器上未修改 TDR 设置，2060 行和 2112 行的完整整数对拍、保护区和重复计时都通过。LDS 暂无稳定提速，DiT 继续默认使用直接装载的 WMMA。详见 [故障定位与复测](ROCm10-DiT验证.md)。此结论仅覆盖自写 LDS 内核，未对 hipBLASLt 的另一事件下结论。

## 九、测试（cargo-nextest）

- `tela-hip/tests/vae_gpu.rs`：`f16` 转换（纯 CPU，总是运行）、`gemm_probe` 对拍、
  VAE 0 层 / 1 层 / 24 层与 CPU 参考对拍。
- GPU 测试默认跳过，必须 `TELA_GPU=1`（另外需要 `TELA_IMAGE_VAE`），避免在桌面占用
  显存时误触 GPU；`tela-hip/.config/nextest.toml` 设 `test-threads = 1`，nextest 每个
  测试独立进程，坏 kernel 不会拖垮其他测试。
- 命令：
  - `cargo nextest run --release`（tela-core，34/34 通过）
  - `TELA_GPU=1 TELA_IMAGE_VAE=... cargo nextest run --release --test vae_gpu`（tela-hip）

## 十、其它已知遗留

- 文本塔和 token refiner 的矩阵乘法已在 GPU，注意力与部分逐元素计算仍在 CPU。
- H3 图像的 PDD 网格现默认 Euler。跨实现逐像素对照仍需固定相同初始噪声。
- 文本塔 25 GB、DiT 19.5 GB 不能同时驻留显存，必须分阶段流式（已实现）
- WDDM 下 `hipMemGetInfo` 报的是"预算"而非真实空闲（桌面占约 4.5 GB），显存规划必须按真实可用显存留足冗余，否则会溢出到共享内存
