# SeedVR2 3B 独立视频与静态图像超分（Rust/HIP）

> 文件名保持 `SeedVR2视频超分.md` 以维持既有链接；内容同时覆盖视频（`-i VIDEO -o NEW.mp4`）
> 与静态图像（`-i IMAGE -o NEW.png|jpg|jpeg|webp`）超分。

## 范围

本模块实现 **独立** 的 SeedVR2 3B 像素超分，支持两种输入形态：

- 视频：`tela render -i VIDEO --upscaler seedvr2[:...] -o NEW.mp4`；
- 静态图像：`tela render -i face.png --upscaler seedvr2-3b -o face_2x.png`
  （PNG/JPEG/WebP RGB8 单帧，x2 输出同格式图片）。

- 支持模型：仅 SeedVR2 3B（1-step，含正/负文本嵌入条件），倍率仅 `x2`。
- 支持权重：
  - `int8_convrot`：预量化 INT8-ConvRot-256 checkpoint（真实 3B 权重文件
    `seedvr2_3b_int8_convrot.safetensors`，每个 block 的 qkv/proj_out/mlp 线性层为
    I8 + F32 row scale + `comfy_quant` JSON，其余固定层与条件嵌入为 F16/BF16）；
  - `bf16`：FP16/BF16/FP32 checkpoint（`:quant=bf16` 直接以 BF16 线性层运行）；
  - `auto`（默认）：预量化 INT8 直接使用；浮点 checkpoint 若 `dim` 与 `mlp_hidden`
    均为 256 的倍数，则加载时做 on-the-fly ConvRot-256 INT8 量化；否则保持 BF16。
  - 预量化 INT8 checkpoint 配合 `:quant=bf16` 会在预检阶段明确拒绝。
- EMA VAE：`seedvr2_ema_vae_fp16.safetensors`（FP16/F32 均可读；32 组 GroupNorm，
  causal 3D 卷积，空间/时间 tile 与 slice cache，decoder 空间 tiling）。
- Color fix：`lab`（默认）/ `wavelet` / `adain` / `off`，在输出裁剪前按参考公式逐帧应用。
- 静态图像（仅 SeedVR2 3B）：输入/输出扩展名 `.png`/`.jpg`/`.jpeg`/`.webp`，
  真实格式按文件 magic 识别（PNG/JPEG/WebP，优先于扩展名）；解码为 RGB8 单帧，
  `T=1` 单帧 VAE（含 `collapse_t1` 三帧权重折叠）/窗口 DiT 1-step/color fix，
  输出 x2 尺寸（不做视频的偶数裁剪，保留精确 `round(dim*2)`），按输出扩展名编解码，
  原子发布且不覆盖已有文件。`batch`/`overlap` 对单帧无作用；`--ffmpeg`/`--ffprobe`
  可传但被忽略（图像在进程内解码/编码），`--crf`/`--pix-fmt`/`--frames`/`--audio`
  等视频专用参数明确拒绝。
- 明确拒绝：SeedVR2 7B（`seedvr2-7b`/`seedvr2_7b`/`seedvr2-7b-sharp`）、
  视频输入配图片输出或图片输入配视频输出、串联生成（chained upscaling）、
  `x1`/`x3`/`x4` 等非 x2 倍率、未知修饰符，
  以及其他路线参数（`--prompt`/`--checkpoint`/`--frames`/`--latent-upscaler` 等）。
  图像格式仅接受 PNG/JPEG/WebP（BMP/TIFF/GIF 等扩展名明确拒绝）。
  以上都在 CLI 解析或预检阶段报可读错误，不会回退到插值或其它模型。
  RelayVSR 图像输入已由独立 RelayVSR 静图路径支持（见 `docs/RelayVSR视频超分.md`），
  SeedVR2 文档只描述 SeedVR2 路径。
- `doctor --json` 的 `capabilities.video_upscale` 如实声明能力：`seedvr2=true`、
  `seedvr2_image=true`、`seedvr2_image_formats=["png","jpg","jpeg","webp"]`、
  `seedvr2_image_modes=["x2"]`、
  `seedvr2_image_cli="tela render -i face.png --upscaler seedvr2-3b -o face_2x.png"`、
  `relayvsr_image=true`、`image_supported_models=["relayvsr","seedvr2"]`、
  `targets=["video","image"]`、`image_flag_scope="relayvsr"`（`image_note` 同步说明）；
  `image=true` 与 `relayvsr_image=true` 表示 RelayVSR 静图（x2/x4）已支持，
  `chained=false`、`seedvr2_7b=false`、`seedvr2_chained=false`；
  `seedvr2_device_validated=false` 且 `seedvr2_image_device_validated=false`
  （真实 gfx1100 实机验证前不宣称 device_validated）。

## 命令与选项

```bash
# 默认 x2，自动查找 3B checkpoint 与 EMA VAE
tela render -i clip.mp4 --upscaler seedvr2 -o clip_2x.mp4

# 别名/修饰符：INT8 预量化 + wavelet color fix + 批时间块/分块参数
tela render -i clip.mp4 \
  --upscaler seedvr2-3b:x2:quant=int8:color-fix=wavelet:batch=5:overlap=2:tile=512:tile-overlap=64 \
  -o clip_2x.mp4

# 显式权重路径与 VAE（文件名需以 seedvr2 开头以便路由到 SeedVR2 路径）
tela render -i clip.mp4 \
  --upscaler /models/seedvr2_ema_3b_fp16.safetensors:quant=bf16 --vae /models/vae/seedvr2_ema_vae_fp16.safetensors \
  --models /models --vram-budget 15gb --seed 42 -o clip_2x.mp4

# 静态图像超分（默认 x2；输入/输出扩展名各自支持 png/jpg/jpeg/webp）
tela render -i face.png --upscaler seedvr2-3b -o face_2x.png
tela render -i face.jpg \
  --upscaler seedvr2-3b:x2:quant=int8:color-fix=lab:tile=256:tile-overlap=32:noise=1.0:seed=7 \
  --models /models --vram-budget 12gb -o face_2x.webp
```

`-i` / `--input` / `--ref` 指定输入视频或静态图像（按扩展名/文件 magic 路由，图像仅
SeedVR2 支持）；视频输出 `-o` / `--output` / `--out` 必须是不存在的 `.mp4`，图像输出
必须是不存在的 `.png`/`.jpg`/`.jpeg`/`.webp`，且父目录存在、不与输入同路径。支持选项：

| 选项 | 说明 |
|---|---|
| `--upscaler SPEC` | `seedvr2`/`seedvr2-3b`/`seedvr2_3b` 或 checkpoint 裸文件名/路径；修饰符 `:x2` `:quant=auto\|int8\|bf16` `:vae=FILE` `:seed=N` `:color-fix=lab\|wavelet\|adain\|off` `:batch=<0 或 4n+1>`（默认 0=auto） `:overlap=N`（默认 2） `:tile=PX`（0=auto 或 16 的倍数且 ≥64） `:tile-overlap=PX`（8 的倍数，默认 64） `:noise=F`（`[0,2]`，默认 1.0） |
| `--models DIR` | 可重复；未给出时使用 `TELA_MODELS`/`COMFYUI_MODELS` |
| `--vae FILE` | 显式 EMA VAE，覆盖自动查找；与 `:vae=` 同时给出会拒绝 |
| `--seed N` | 覆盖 `:seed=`；`-1` 表示随机。未指定时为 0（确定性）；与 `:seed=` 同时给出会拒绝 |
| `--device N` | HIP 设备序号，默认 0 |
| `--vram-budget auto\|Ngb\|Nmb` | 主机规划器可用显存上限与设备空闲显存检查；`auto` 使用 16 GiB 规划默认并做设备空闲检查 |
| `--crf 0..51` | libx264 CRF，默认 16（仅视频；图像路径明确拒绝） |
| `--pix-fmt yuv420p\|yuv444p` | 输出像素格式，默认 yuv420p（仅视频；图像路径明确拒绝） |
| `--ffmpeg FILE` / `--ffprobe FILE` | 视频路径工具路径；也支持 `TELA_FFMPEG`/`TELA_FFPROBE`。图像路径可传但忽略（进程内解码/编码） |
| `--ram-budget auto\|Ngb` | 只做参数格式校验（本路径不缓存整段原始帧于主机内存） |

SeedVR2 图像路径复用相同的 `--upscaler` 修饰符（`:x2`、`:quant=auto|int8|bf16`、
`:vae=FILE`、`:color-fix=lab|wavelet|adain|off`、`:tile=`、`:tile-overlap=`、`:noise=`、
`:seed=`、`:batch=`、`:overlap=`；其中 `:batch`/`:overlap` 对单帧无效果）。
图像输入尺寸上限：单边 ≤ 16384、总像素 ≤ 32,000,000、编码文件 ≤ 256 MiB；
不支持/超限尺寸在解码或预检阶段给出可读错误。

权重自动查找由 `tela_core::video_upscale::seedvr2::assets` 实现：3B checkpoint 在
`diffusion_models/`、`upscale_models/` 中按 `seedvr2_3b_int8_convrot.safetensors` →
`seedvr2_ema_3b_fp16.safetensors` → `seedvr2_ema_3b_fp8_e4m3fn.safetensors` 顺序查找
（子串兜底匹配 `seedvr2`+`3b` 且排除 `vae`/`7b`）；EMA VAE 默认名
`seedvr2_ema_vae_fp16.safetensors`，在 checkpoint 同级/父级 `vae/` 目录与模型根目录解析，
支持 `:vae=`/`--vae` 覆盖裸文件名或路径。

## 媒体行为与预检

1. 解析参数并拒绝图像扩展名、SeedVR2 7B、非 x2 倍率、未知修饰符、prompt/checkpoint/frames 等
   不适用参数；输出必须是 `.mp4`、不存在、父目录存在且不与输入同一路径。
2. 解析 checkpoint 与 EMA VAE（纯主机 mmap+只读探测）：
   - DiT：`probe_arch` 探测 prefix、`dim`/`depth`/`heads`/`head_dim`/`mm_layers`/`mlp_hidden`/
     `mlp_kind`（SwiGLU/GELU-tanh）/`rope_kind`/`weight_format`/`has_vid_out_norm`，
     由 `validate_dit_tensors` 校验全部固定层、每个 block 的分支权重/调制/norm/偏置与
     INT8-ConvRot-256 格式（`format=int8_tensorwise`, `convrot=true`,
     `convrot_groupsize=256`, row scale 有限正数），并拒绝非 `head_dim=128` 等不支持布局；
   - EMA VAE：`validate_vae_tensors` 校验 encoder 106 / decoder 144（共 250）张量的完整清单与形状；
     真实 `seedvr2_ema_vae_fp16.safetensors` 的 `mid_block.attentions.0.{to_q,to_k,to_v,to_out.0}.weight`
     为 2D Linear `[512,512]`（bias `[512]`），与 5D `[co,ci,1,1,1]` 等价接受，
     权重装载按 `[co,ci]` 读入 1×1×1 GEMM 布局（其余卷积保持真实 5D 形状，错形状/截断仍拒绝）；
   - 任何探测错误都在解码/设备分配前返回可读错误。
3. 解析权重格式（见上）并做一次单帧主机规划预检；随后 `ffprobe` 读取首个视频流与首个音频流
   （要求宽高有效、帧率有理数有效、旋转角度 0；拒绝图像容器、无视频流、非法音频采样率）。
4. `ffmpeg` 把输入视频解码为输出同目录临时 RGB24 原始文件（`.tela-upscale-raw-*.rgb`），
   按实际解码字节数得到精确帧数；尾部不完整帧与 0 帧拒绝。
5. 按实际帧数重新调用 `prepare`：完整内存/分块/时间分块规划，预算不足直接拒绝。
6. 选择设备并调用 `Prepared::check_device_free()`：空闲显存低于规划峰值时在创建编码器或
   启动推理前拒绝。
7. 启动 x264 编码管道并运行 EMA VAE encode → windowed DiT 1-step sample → EMA VAE decode →
   color fix → RGB24 逐帧送入 `ffmpeg`。编码参数与 RelayVSR 一致：保留源有理数帧率、
   `-s:v (w*2)x(h*2)`、`libx264`、`-pix_fmt`、`+faststart`、首个音频流转 AAC 192k 立体声
   （源采样率）、无音频写 `-an`；帧数/尺寸严格校验。
8. 输出先写同目录临时 `.tela-upscale-out-*.mp4`，成功后原子发布且不覆盖目标；错误路径与
   `Drop` 清理临时文件（被强杀可能遗留 `.tela-upscale-*`）。

### 静态图像路径（视频流程的差异）

1. 解析阶段按扩展名（`.png`/`.jpg`/`.jpeg`/`.webp`）或文件 magic（PNG/JPEG/WebP）识别
   图像输入；`seedvr2*` 规格走本 SeedVR2 图像路径，其它规格走 RelayVSR 图像路径。
   输出必须是上述四种图像扩展名之一；图片输入配 `.mp4`、视频输入配图片输出、
   `--crf`/`--pix-fmt`/`--frames`/`--audio` 等在预检阶段报错。`--ffmpeg`/`--ffprobe`
   接受但不会调用。
2. `validate_paths` 校验输入为常规文件、输出不存在、父目录存在、输出规范化后不与输入同路径。
3. 解析 checkpoint/VAE（与视频相同）；用 `image` crate 按 magic 解码为 RGB8 单帧
   （忽略 alpha，无 EXIF 旋转），检查尺寸上限（单边 ≤ 16384、≤ 32 MP、文件 ≤ 256 MiB）。
4. `still_image_output_size` 按参考 `t_in == 1` 语义计算精确 x2 目标尺寸（不强制偶数），
   调用一次 `prepare(..., frames=1, ...)` 完成权重探测/校验、内存规划（单帧 `t_pad=1`,
   `t_lat=1`，时间块恒为 1 块，`overlap=0`）与 `--vram-budget` 预算核对；
   `backend.check_device` 在推理前检查空闲显存。
5. 单帧 `StillImageIo` 驱动与视频相同的 EMA VAE encode（`encode_slice_plan(1, ..)` 为
   `Disabled` 单 slice，`collapse_t1` 折叠 `kt=3` 权重）→ 窗口 DiT 1-step（`T=1` 时间窗口
   恒为 1，seed/noise 语义同视频）→ EMA VAE decode（`decode_slice_plan(1, ..)` 单 slice，
   时间像素 shuffle 首帧丢弃规则一致）→ color fix（lab/wavelet/adain/off）→ 裁剪到精确
   x2 目标并量化 RGB8。任意正整数输入尺寸均按参考处理：目标 = `round(dim*2)`（不要求是
   16 或 32 的倍数，例如 128×128→256×256、127×65→254×130、17×13→34×26），VAE 内部
   把目标画布向上 pad 到 16 的倍数（如 254×130→256×144、34×26→48×32），解码后裁剪回
   精确 x2 目标尺寸；输入 1×1 最小支持（输出 2×2）。
6. 编码输出：按扩展名选择 PNG（`image` 默认无损）、JPEG（质量 92，接近参考 ffmpeg
   `-q:v 2`）、WebP（`image` crate VP8L 无损编码器，像素精确；与参考 libwebp 有损
   quality=95 不同）。先写同目录临时 `.tela-upscale-out-<nonce>.<ext>`，写完后用
   no-replace 硬链接原子发布到目标路径（目标已存在则失败且不覆盖），错误路径由
   `TempPath` 清理临时文件；无音频、单帧语义。

## 实际算法覆盖

### 权重/内存规划
- `tela-core/src/video_upscale/seedvr2/plan.rs` 移植参考布局/预算公式：每个 DiT block 的
  对齐 arena（ada 参数、norm_q/k、INT8 权重与 row scale 或 BF16 权重、out bias、SwiGLU
  fc1 gate+up 与 fc2、可选 MLP bias），`fixed_weight_bytes`，resident/streamed ring 规划，
  16 GiB 默认可运行；`--vram-budget` 参与规划与峰值预检，规划摘要行与运行 profile 输出到
  stderr（`SeedVR2 plan: ...` 与 `SeedVR2 profile: plan_peak=... measured_peak=...`）。

### DiT（SeedVR2 3B，1-step Euler x0）
- 窗口计划：`window.rs` 按参考 `build_window_plan`/`make_windows` 生成 4×3×3 时空窗口
  （偶数/奇数 block 交替 shifted 窗口），文本 token 复制进每个窗口，序列段与 scatter
  索引供 packed attention 使用。
- 输入：Lanczos3 `fit_frames` 将输入帧放大到 `2x` 目标分辨率；VAE encode 得到 16 通道
  latent `z_cond`；`patchify` 将 `x`(16ch) 与 `z_cond`(16ch)+常数通道拼成 132 通道 2×2
  patch → `vid_in` 线性；`positive_conditioning` 经 `txt_in` 得到文本 token；
  256 维 sinusoidal embedding 经 3 层 MLP（含 SiLU）得到 6×dim 调制。
- block 数、`dim`/`heads`/`mm_layers` 等均由真实权重头探测（不硬编码层数）：每 block 按 `mm_layers` 区分 `vid`/`txt` 双分支与
  `all` 共享分支；最后一层 vid-only 使用 RMSNorm（无调制）并对文本跳过输出投影与 MLP；
  AdaNorm → qkv 线性（INT8-ConvRot-256 激活量化 + GEMM，或 BF16）→ head_dim=128 的
  per-head RMSNorm + 3D RoPE（`mm_lang_3d` 与 `pixel_3d` 两种位置编码）→ 窗口内 packed
  自注意力（f32 accumulate，含文本窗口段）→ 输出投影 gate-add → MLP（SwiGLU 或 GELU-tanh）
  gate-add；线性层支持 residual/gate 融合 epilogue。
- 输出：可选 `vid_out_norm`+`vid_out_ada` 调制 → `vid_out` → `unpatchify` 得到 16 通道
  flow 输出；采样按参考 sigma 调度 `sigma=(steps-k)/steps`、`timestep=sigma*1000`、
  `x += dt * v`（独立路径只接受默认 `steps=1, cfg=1`）。噪声为参考
  `normal_philox_kernel` 的 Philox4x32-10 + Box-Muller 流（同 counter/key、同 occupancy
  stride 网格、`seed+chunk_index`），`noise` 缩放与参考一致。
- 时间分块：`make_temporal_chunks` 有效 `batch` 与 `overlap` 将 latent 时间维拆块，
  块间按 `hann_crossfade_weights` 交叉淡化合并。

### EMA VAE（causal 3D + tiling）
- 编码：RGB `u8` 归一化到 `[-1,1]`，16 对齐空间 padding 与 4 对齐时间 padding；
  causal 3D 卷积 `kt∈{1,3}`（`T=1` 时按参考做三帧权重折叠 `collapse_t1`）、GroupNorm
  (32 组, eps=1e-6, SiLU)、1×1 Conv/线性、mid-block 空间注意力、空间像素 shuffle 上采样；
  真实 checkpoint 的 mid attention `to_q/to_k/to_v/to_out.0` 权重为 2D Linear
  `[512,512]`（非 5D `[512,512,1,1,1]`），probe 与权重装载同时兼容两种等价布局，真实路径以 2D 为主；
  空间 tiling 使用余弦权重融合，时间按 `encode_slice_plan` 切片并维护 causal cache；
  encoder 输出 32 通道取前 16 通道乘 `k_vae_scale=0.9152` 得到 latent。
- 解码：latent 反缩放 `1/0.9152` → causal conv/GroupNorm/resnet/mid attention → 三级
  3D pixel-shuffle（前两级时间倍率 2 且首帧丢弃规则一致）+ 3×3 卷积 → crop 到目标尺寸；
  空间 tiling 与 `decode_slice_plan` 时间切片/缓存与参考一致。
- 通道跟踪修复（2026-12-17）：真实 EMA VAE 通道表为 encoder `conv_in 3→128`、
  down0 `128→128/128→128`、down1 `128→256`（resnet0 `conv_shortcut 128→256`）+ `256→256`、
  down2 `256→512` + `512→512`、down3 `512→512`、mid `512`、`conv_out 512→32`（取前 16×scale）；
  decoder `conv_in 16→512`、mid `512`、up_blocks `512→512→256→128`（up2 512→256、up3 256→128，
  `upscale_conv` 在 up0/up1 为 `co*8`、up2 为 `co*4`）、`conv_norm_out 128`、`conv_out 128→3`。
  resnet 的 `conv2` 输入/输出通道、group norm 通道与 shortcut 必须跟随 `conv1` 输出（而不是
  resnet 输入）更新；旧实现把 resnet 输入通道传给 `conv2`，导致真实权重在 encoder down1.r0
  报 `conv c_in 256 != feature channels 128`。现在 runtime 前向与主机维度元数据共享同一套
  通道/空间/时间维度检查（`weights.rs` 的 `VaeEncoderDims`/`VaeDecoderDims` 读取真实 header，
  `engine.rs` 的 `encoder_forward_dims`/`decoder_forward_dims` 逐层校验 conv c_in/c_out、
  norm 通道、shortcut、downsample/upsample、mid attention 与 9 帧/128px slice 计划），
  离线主机测试覆盖 128→256、256→512 与 512→256→128 通道变化及错误报告回归。
- Color fix（主机参考实现）：`lab`（sRGB↔Lab 统计匹配 + rank match）、`wavelet`
  （低频 5-tap 滤波替换）、`adain`（均值/方差对齐）与 `off`；然后裁剪到输出尺寸并量化到
  RGB24。

### 与参考差异/待实机项
- **未做真实权重推理与 gfx1100 实机验证**：仓库验收仅离线编译 HIP 源码、主机单测、
  合成 safetensors 预检与合成 FFmpeg 媒体管线；真实权重头校验与 GPU 结果对比留待
  本地验收项（`seedvr2_device_validated=false`）。
- kernel 为直接 SIMT + 现有 RelayVSR GEMM epilogue 实现，未做 WMMA/矩阵指令优化；
  16 GB RX 7900 GRE 的可运行性依赖主机规划，实际峰值/profile 需实机记录。
- VAE 引擎按 Feat 缓冲逐步分配（未复用参考的静态 arena 规划峰值），主机规划已包含
  保守预留，但真实显存峰值仍需 gfx1100 测量。
- 与参考 CUDA 的逐层数值误差、color fix 与画质主观对比未在真机执行；CPU 数值 oracle
  (`ops.rs`/`vae_ref.rs`/`color_fix.rs`/`window.rs`/`plan.rs`) 与参考公式/常量对齐并有单测。
- 静态图像同样 **未做真实 3B 权重推理与 gfx1100 实机验证**（沿用本地验收项）；离线验收
  只覆盖合成模型预检 + 主机单帧参考路径 + `image` crate 真实 PNG/JPEG/WebP 编解码与原子
  发布。图像 EXIF 方向不应用；WebP 输出为 image crate VP8L 无损（非参考 libwebp 有损
  quality=95）；JPEG 质量 92 为工程取值（参考 ffmpeg `-q:v 2`）。

## 实现位置

- `tela-core/src/video_upscale/seedvr2/`：`config.rs`（常量/选项解析/权重格式规则）、
  `assets.rs`（checkpoint/VAE 解析）、`probe.rs`（DiT/VAE 只读探测与完整校验）、
  `window.rs`（窗口/时间分块/tile 调度与 tile 权重）、`ops.rs`（DiT 主机数值参考与
  Philox 噪声参考）、`vae_ref.rs`（VAE/GN/conv/attention/像素 shuffle/slice 计划与
  Lanczos fit 参考）、`color_fix.rs`（四种 color fix 主机参考）、`plan.rs`（内存规划）、
  `image.rs`（静态图像格式/扩展名/magic、尺寸上限与单帧 x2 输出尺寸契约）。
- `tela-hip/csrc/seedvr2.hip`（`tela-hip/build.rs` 注册编译）：SeedVR2 专用 HIP kernel
  （DiT ops、packed attention、VAE im2col/conv/cache/groupnorm/mid attention/pixel
  shuffle/latent 转换、参考 Philox 噪声）。
- `tela-hip/src/video_upscale/seedvr2/`：`ffi.rs`、`weights.rs`（safetensors 解码与
  arena/VAE 权重打包）、`engine.rs`（`prepare` 预检与完整 encode/sample/decode/color-fix
  驱动）、`tests.rs`（主机测试）。
- `tela-hip/src/bin/tela_image/video_upscale.rs`：SeedVR2（视频+静态图像）/RelayVSR
  （视频+静态图像）规格路由、预检、FFmpeg/`image` 解码编码、静态图像原子发布、进度日志与临时文件清理；
  `video_upscale_tests.rs` 覆盖解析/冲突/扩展名与 magic 识别/尺寸计算/真实 PNG-JPEG-WebP
  编解码与原子发布/合成模型+真实图片端到端/单帧预检，以及视频 SeedVR2 与 RelayVSR 回归。
- `tela-hip/src/bin/tela_image/studio.rs`：HELP 与
  `doctor.capabilities.video_upscale` 能力声明（含 `seedvr2_*` 与 `relayvsr_image_*` 字段）。
