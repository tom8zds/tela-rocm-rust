# RelayVSR 独立视频/静态图像超分（Rust/HIP）

## 范围

本模块实现 **独立** RelayVSR 像素超分，统一入口同时支持两种输入：

- 视频：`tela render -i VIDEO --upscaler ... -o NEW.mp4`
- 静态图像：`tela render -i IMAGE --upscaler ... -o NEW.png|NEW.jpg|NEW.jpeg|NEW.webp`

- 支持模型：仅 RelayVSR（1-step Wan2.2-5B 风格视频 DiT + 逐帧 Flash VAE）。
- 支持倍率：`x2`、`x4`，由 DiT checkpoint 的 `lq_proj_in.conv1.weight` 输入通道数推断，并与 Flash VAE `__metadata__.config.upscale_factor` 严格交叉校验；`--upscaler relayvsr-x2` / `relayvsr-x4` 或 `:x2` / `:x4` 只做显式选择，不匹配时在启动推理前拒绝。
- 支持权重：
  - `int8_convrot`：checkpoint 自身为 INT8-ConvRot-256 的 30 个 block 线性层（固定权重/embedding/卷积/head 仍按参考转成 BF16 或保留 F32）；
  - `bf16`：FP16/BF16/FP32 checkpoint，`:quant=bf16` 直接以 BF16 线性层运行；
  - `auto`（默认）：预量化 INT8 直接使用；可量化浮点 checkpoint 在加载时做 on-the-fly ConvRot-256 INT8（要求 `dim`、`ffn_dim` 均为 256 的倍数）。
- 静态图像输入/输出：PNG/JPEG/WebP（`.png`/`.jpg`/`.jpeg`/`.webp`，按文件 magic + 扩展名识别），x2/x4 由 checkpoint 与 Flash VAE 严格交叉校验，进程内用 `image` crate 解码/编码（不调用 ffmpeg/ffprobe），详见下文“静态图像超分”章节。
- 不支持：SeedVR2 规格（走 SeedVR2 路径）、视频输入↔图像输出混配、prompt/checkpoint/text-encoder/frames/audio 等生成参数；生成模型串联的 chained upscaling 是独立入口（见 `docs/串联视频超分.md`），本独立 CLI 在解析阶段拒绝。以上都在 CLI 解析或预检阶段明确拒绝，不会回退到插值、占位图或其它模型。
- `doctor --json` 的 `capabilities.video_upscale` 精确声明上述能力（含 `device_validated=false`、`relayvsr_image_device_validated=false`，因为尚未做 GPU 实机验证）；`image=true`（legacy RelayVSR 图像标志）、`relayvsr_image=true`、`image_supported_models=["relayvsr","seedvr2"]`、`relayvsr_image_formats=["png","jpg","jpeg","webp"]`、`relayvsr_image_modes=[2,4]`、`relayvsr_image_cli="tela render -i face.png --upscaler relayvsr -o face_2x.png"`，SeedVR2 的 `seedvr2_image*` 字段语义保持不变；旧的宽泛 `capabilities.upscale` 保持 `false`。

## 命令与选项

```bash
# 默认 x2，自动寻找 RelayVSR 权重与 Flash VAE
tela render -i clip.mp4 --upscaler relayvsr -o clip_2x.mp4

# 显式 x4 / BF16 / 细节与关键帧间隔
tela render -i clip.mp4 --upscaler relayvsr-x4:quant=bf16:detail=0.85:interval=15 -o clip_4x.mp4

# 显式权重路径与 Flash VAE（或 :vae=...）
tela render -i clip.mp4 \
  --upscaler /models/relayvsr_x2_lightx2v_bf16.safetensors \
  --vae /models/relayvsr_flash_vae_x2_fp32.safetensors \
  --vram-budget 12gb -o clip_2x.mp4

# 静态图像（x2 默认 / x4）
tela render -i face.png --upscaler relayvsr -o face_2x.png
tela render -i face.jpg --upscaler relayvsr-x4:detail=0.85:quant=bf16 -o face_4x.webp
```

`-i` / `--input` / `--ref` 指定输入视频或静态图像；视频输入时 `-o` / `--output` / `--out` 必须是不存在的 `.mp4` 路径，静态图像输入时必须是不存在的 `.png`/`.jpg`/`.jpeg`/`.webp` 路径。支持选项：

| 选项 | 说明 |
|---|---|
| `--upscaler SPEC` | `relayvsr`/`relayvsr-x2`/`relayvsr-x4` 或 checkpoint 路径；修饰符 `:x2` `:x4` `:quant=auto\|int8\|bf16` `:detail=0..1`（默认 1.0） `:interval=N`（默认 15） `:seed=N` `:vae=FILE` |
| `--models DIR` | 可重复；未给出时使用 `TELA_MODELS`/`COMFYUI_MODELS` |
| `--vae FILE` | 显式 Flash VAE，覆盖自动查找 |
| `--seed N` | 覆盖 `:seed=`；`-1` 表示随机。未指定时为 0（确定性） |
| `--device N` | HIP 设备序号，默认 0 |
| `--vram-budget auto\|Ngb\|Nmb` | 传给主机内存规划器和设备空闲显存检查，`auto` 不设上限（仍做设备空闲检查） |
| `--crf 0..51` | libx264 CRF，默认 16 |
| `--pix-fmt yuv420p\|yuv444p` | 输出像素格式，默认 yuv420p |
| `--ffmpeg FILE` / `--ffprobe FILE` | 视频路径的工具路径（也支持 `TELA_FFMPEG`/`TELA_FFPROBE`）；静态图像路径接受但忽略（不调用） |
| `--ram-budget auto\|Ngb` | 只做参数格式校验（本路径不缓存整段原始帧于内存） |

权重自动查找顺序由 `tela_core::video_upscale::relayvsr::assets` 实现：`diffusion_models/`、`upscale_models/` 下的 `relayvsr_x{2,4}_lightx2v_{int8_convrot,bf16,fp16}.safetensors`，以及 `vae/`、checkpoint 同目录/父目录的 `relayvsr_flash_vae_x{2,4}_{fp32,bf16,fp16}.safetensors`。

## 媒体行为与预检

1. 解析参数：图像输入（PNG/JPEG/WebP，按扩展名或 magic）走“静态图像超分”路径，其余走视频路径；拒绝视频输入↔图像输出混配、SeedVR2 图像专用参数冲突、prompt/checkpoint/frames 等不适用参数；视频输出必须是 `.mp4`、不存在、父目录存在且不与输入同一路径。
2. 解析并探测 checkpoint/Flash VAE（纯主机 mmap）：校验模型标记、倍率、量化格式和 VAE 元数据，再做一次单帧主机规划预检。
3. `ffprobe` 读取首个视频流与首个音频流：要求视频宽高有效、帧率有理数有效、旋转角度为 0；图像容器（`image2`/`*_pipe`）、无视频流、非法音频采样率均拒绝。
4. `ffmpeg` 把输入视频解码成输出同目录的临时 RGB24 原始文件（`.tela-upscale-raw-*.rgb`），按实际解码字节数得到精确帧数；尾部不完整帧、0 帧都会拒绝。这一步只用于媒体解码，不涉及模型推理。
5. 按实际帧数调用 `video_upscale::prepare` 做主机内存预算规划；预算不足、模型/VAE 不一致等在这里拒绝。
6. 选择设备并调用 `Prepared::check_device_free()`，空闲显存低于规划峰值时**在创建编码器或启动任何推理之前**拒绝。
7. 启动 x264 编码管道并运行 DiT → Flash VAE 两个串行阶段；逐帧通过 stdin 送入 `ffmpeg`。编码参数固定为：
   - 输入 `rawvideo` RGB24，`-s:v (w*scale)x(h*scale)`，`-framerate NUM/DEN` 保留源有理数帧率；
   - 输出 `libx264`、`-pix_fmt yuv420p|yuv444p`、`-movflags +faststart`；
   - 首个音频流映射到 AAC 192k 立体声，保持源采样率（与参考媒体管线一致）；无音频流时写 `-an`；
   - 帧数、输出尺寸与输入帧数/倍率一致。
8. 输出先写入同目录临时 `.tela-upscale-out-*.mp4`，成功后用不覆盖的原子发布（Unix `hard_link` / Windows `MoveFileW`）发布到目标路径；目标在运行期间被其它进程创建时拒绝覆盖。正常错误路径和 `Drop` 会终止编码子进程并清理原始帧/临时 MP4；被强杀（SIGKILL/断电）时无法执行 `Drop`，可能遗留 `.tela-upscale-*` 临时文件。

限制：输入旋转必须为 0；只保留首个音频流并转成 AAC 立体声；字幕/数据/附加音轨不映射；临时原始 RGB 文件占用约 `frames * w * h * 3` 字节磁盘；视频尺寸上限由 `prepare` 的 32 位索引与字节溢出检查决定。

## 实际算法覆盖

### DiT（1-step flow，`FLOW_TIMESTEP=1000`）
- 关键帧调度：每 `interval` 帧 + 最后一帧（默认 15）；多 chunk 时按 `WAN_CHUNK_TOKENS=32768` 限制每 chunk 帧数，并用最近 3 帧 KV cache（post-RoPE K + 原始 V，每行 INT8 `absmax/127` + BF16 scale）做时间重叠；时间窗口 4 帧，自注意力 22×40 空间窗口 clamp，交叉注意力对 `text_len` 稠密。
- 输入预处理：像素 `u8->[-1,1]` 展平，4×4 反混淆卷积 `lq_proj_in.conv1(1x1)` → RMSNorm+SiLU → `conv2(3x3 s2 p1)` → RMSNorm+SiLU → `lq_proj_in.linear` → 2×2 patch gather → `patch_embedding`（F32 权重 + F32 bias）。
- 30 个 block：AdaNorm（center-mean、shift/scale 调制）→ INT8-ConvRot 或 BF16 线性（self q/k/v/o，cross q/k/v/o，ffn0/ffn2）；自注意力/交叉注意力使用全维 RMSNorm（HD128 RoPE，3D 轴 44/42/42，theta 10000）；FFN 分块，INT8 路径在量化前做 F32 `gelu_tanh`，输出线性支持 residual+gate 融合；head 做 AdaNorm + 线性 + unpatchify flow 得到 48 通道 latent（BF16 缓存在主机）。
- 文本条件使用 checkpoint 内置的 `positive_conditioning` embedding 经两层 `text_embedding`，无需 prompt/tokenizer。

### Flash VAE（逐帧解码）
- 条件编码：每个关键帧 latent `z0` 经 `condition_encoder`（投影 + RMSNorm/embedding + 每 block 条件自注意力窗口，默认 48×48 或 checkpoint 元数据指定窗口）写入双缓冲条件槽（当前 RoPE K/V）。
- 视频解码：低分辨率 RGB → `u8_to_lr_padded`（边缘复制填充到 latent 对齐的 `h_lq/w_lq`）→ `lr_encoder` conv0(3→64 s2)+SiLU、conv2(64→128 s2)+SiLU、conv4(128→128 s=latent_stride/4)+SiLU、`lr_conv6`、RMSNorm+embedding；10 个 Flash block 做窗口注意力（条件起止平面 + 最近历史平面 + 当前帧，历史 K 用 t=-1 RoPE，K/V 归一化），输出线性 residual 融合，FFN 为 BF16 `rms_norm → gate_up → swiglu → down`（mode1 单次舍入）。
- 输出：`spatial_head` + SiLU + `residual_projection`（768 通道）与双三次（a=-0.75）低分辨率上采样残差融合，`detail` 控制残差强度（0 关闭），量化到 RGB u8；逐窗口关键帧重叠帧只输出一次，总输出帧数严格等于输入帧数。

### 显存规划与预算
- `tela-core` 的 `MemoryPlan` 分桶计算 DiT weights/workspace/KV state/IO 与 Flash weights/state/scratch，峰值 = `max(DiT, Flash) + 256 MiB reserve`，并选择满足 `--vram-budget` 的最大 MLA/Flash/conv chunk 组合。
- 实际 HIP 分配全部通过 `Ledger` 受对应分桶上限约束；DiT 阶段结束后释放全部 DiT 缓冲，仅把关键帧 `z0`（BF16）拷回主机，再加载 Flash VAE。

### 开销估算
以默认完整模型、输入 `736x1312`、x2、73 帧、`interval=15`（6 个关键帧，DiT token 数 `6 * 46 * 82 = 22632`）为例：

- 权重大小：DiT INT8-ConvRot 约 `4.81 GiB`，DiT BF16 约 `9.38 GiB`，Flash VAE BF16 约 `0.063 GiB`（另有 workspace/state/IO 与 256 MiB reserve，实际峰值由规划器给出）。
- DiT 线性层乘加约 `163.6M MAC/token/block × 30 = 9.81 GFLOP/token`，合计约 `222 TFLOP`；Flash VAE 线性层约 `64 MFLOP/帧`，73 帧约 `4.7 GFLOP`（卷积/注意力另计）。计算主要在 DiT；当前 kernel 是直接 SIMT 实现（未使用 WMMA/矩阵指令/权重重排优化），**实际吞吐预计明显低于参考 CUDA 实现，且未在 GPU 上测量**。
- 主机/磁盘：DiT `z0` 主机缓存为 `6 × 92 × 164 × 48 × 2 ≈ 8.7 MiB`；解码原始 RGB 临时文件 `73 × 736 × 1312 × 3 ≈ 211 MiB`（由磁盘承载，不常驻内存）。

## 静态图像超分

命令：`tela render -i face.png --upscaler relayvsr|relayvsr-x2|relayvsr-x4[:modifiers] -o face_2x.png|jpg|jpeg|webp`（同样接受 2x/4x 权重文件名或完整路径）。

- 输入/输出格式：`.png`、`.jpg`、`.jpeg`、`.webp`；输入真实格式按文件 magic 识别（PNG/JPEG/WebP 优先于扩展名），解码为 RGB8 单帧（丢弃 alpha，不应用 EXIF 旋转）。输出扩展名决定编码格式：PNG 无损、JPEG 质量 92、WebP 无损（与 SeedVR2 静图工程惯例一致；参考实现 PNG 无损、JPEG ffmpeg `-q:v 2`、WebP libwebp quality 95）。
- 修饰符与视频一致：`:x2`/`:x4`、`:quant=auto|int8|bf16`、`:detail=0..1`、`:interval=N`（单帧时无调度作用，但仍须 ≥1）、`:seed=N`、`:vae=FILE`，以及 `--vae`/`--seed` 冲突检查。倍率以 checkpoint 的 `lq_proj_in.conv1.weight` 推断并与 Flash VAE `__metadata__.config.upscale_factor` 严格交叉校验；`relayvsr-x2`/`relayvsr-x4`/`:x2`/`:x4` 不匹配时在预检阶段拒绝。
- 单帧调度（按参考 `models/relayvsr/pipeline.cpp` 的 `t_in == 1` 路径）：
  - `relay_keyframes(1, interval) == [0]`：DiT 只处理 1 个关键帧（`plan.keyframes=1`、`chunk_frames=1`、`multi_chunk=false`，无 KV cache，不产生额外帧）；
  - Flash VAE 只有单个解码窗口 `[0, 0]`，`emit_first=true`，只输出第 0 帧；
  - `detail` 参与残差融合，`seed` 控制单帧扩散噪声。
- 输出尺寸：按参考 `t_in == 1` 语义保留精确 `width*scale × height*scale`（不做视频的偶数裁剪/`& ~1` 掩码）。**没有 32 或 16 倍数要求**：非对齐尺寸按参考处理——latent 网格用 `relay_latent_size` 向上取整到 latent stride（x2 为 16、x4 为 8，且为偶数），Flash VAE 的 `u8_to_lr_padded` 边缘复制填充到 `h_lat*latent_stride`/`w_lat*latent_stride`，最后裁剪回精确输出尺寸。输入尺寸沿用静图解码上限（单边 ≤ 16384、≤ 32 MP、文件 ≤ 256 MiB），输出尺寸做 32 位与字节数溢出检查。
- 内存规划：对 1 帧复用 `tela_core::video_upscale::relayvsr::plan_for_budget` 与 `--vram-budget`；DiT/Flash 分桶、256 MiB reserve 与设备空闲显存检查（`Prepared::check_device_free`）和视频相同。
- 与视频路径的差异：
  - 图像在进程内用 `image` crate 解码/编码，不调用 `ffmpeg`/`ffprobe`（参数可传但被忽略），不产生原始帧临时文件，无音频、无帧率、无 `.mp4` 编码管道；
  - 输出先写同目录临时文件，再以不覆盖的原子发布（hard link / `MoveFileW`）发布；目标必须不存在、父目录存在且不等于输入路径；错误路径和 `Drop` 清理临时文件；
  - `--crf`、`--pix-fmt`、`--frames`、`--audio`、`--prompt`、`--checkpoint`、`--latent-upscaler` 等在解析阶段拒绝；图片输入配 `.mp4`、视频输入配图片输出同样拒绝。
- 未实机项：本路径只有离线构建、CPU 主机测试（单帧调度/尺寸/规划、合成模型 + 真实 PNG/JPEG/WebP 端到端、预检拒绝矩阵），**未用真实 RelayVSR 权重在 gfx1100 上实机推理**；`doctor --json` 中 `relayvsr_image_device_validated=false`、`device_validated=false`。真实权重/gfx1100 图像实机验证留待本地验收项。
- 实现位置：`tela-core/src/video_upscale/relayvsr/image.rs`（单帧调度、输出尺寸契约）、`tela-hip/src/bin/tela_image/video_upscale.rs`（`parse` 图像路由、`run_job_relayvsr_image`、共享 `decode_still_image`/`StillImageIo`/`encode_still_image`/`write_still_image_atomic`）、`tela-hip/src/bin/tela_image/studio.rs`（HELP 与能力声明）。

## 数值与画质待验点（必须如实看待）

1. **未做 GPU 实机验证**：本机无可用 GPU，仓库验收只做离线 gfx1100 编译、HIP 源码编译、CPU 主机测试和媒体工具测试；没有真实 checkpoint/真实视频的推理输出、PSNR/SSIM 或与参考 CUDA 的逐层对比。
2. **噪声序列映射**：DiT 的 Philox4x32-10 + Box-Muller 噪声 kernel 与参考 CUDA 的 counter 排列不同（每 4 个输出使用一个 counter，而不是按 occupancy stride 展开），同种子不保证与参考逐 bit 一致；统计分布一致。
3. **on-the-fly 量化**：FP16/FP32 checkpoint 在 `auto`/`int8` 模式下先统一转为 BF16 再执行 ConvRot-256 量化，可能与参考直接从 FP16/FP32 源权重取值的路径存在细小量化差异；预量化 INT8 checkpoint 不经过该转换。
4. **注意力/归一化数值**：RMSNorm/AdaNorm/LayerNorm/SwiGLU/GELU 使用 F32 归约、BF16 输入输出；Flash 注意力历史 K 的 t=-1 RoPE 与条件槽轮换、窗口边界 clamp=false 行为已按参考逐式移植，但需要与参考在相同输入上比较最大绝对误差和逐帧主观画质。
5. **画质参数**：`detail` 参与 `residual_projection` 残差缩放；`interval` 影响关键帧密度与时间一致性；不同 `interval` 与 `detail` 的最优组合需用真实素材评估（未见真实模型权重与素材）。
6. **媒体侧**：当前环境已用本地真实 `ffmpeg`/`ffprobe` 运行 `real_ffmpeg_ffprobe_roundtrip_preserves_fps_frames_size_and_audio`，验证真实编解码、帧率有理数、帧数、AAC 音轨与临时文件清理；工具不可用时该测试明确打印跳过原因。假工具测试覆盖了参数、音频映射、帧率/尺寸、失败清理和不覆盖发布。

## 实现位置

- `tela-core/src/video_upscale/relayvsr/`：配置/规格解析、checkpoint/VAE 探测、调度与窗口（关键帧、多 chunk KV cache、Flash 窗口）、静态图像单帧调度与输出尺寸契约（`image.rs`）、数学基准与主机工具、显存规划器、权重路径解析。
- `tela-hip/csrc/relayvsr.hip`（`tela-hip/build.rs` 注册并编译）：RelayVSR 专用 HIP kernel 与 C ABI wrapper。
- `tela-hip/src/video_upscale/`：FFI、safetensors 权重读取、`Prepared`/`VideoIo`、DiT/Flash 实算路径与主机测试。
- `tela-hip/src/bin/tela_image/video_upscale.rs`：独立 CLI 解析、预检、视频 FFmpeg 解码/编码与临时文件清理、静态图像 `image` 解码/编码/原子发布（RelayVSR 与 SeedVR2 共用图像 I/O）。
- `tela-hip/src/bin/tela_image/studio.rs`：最小 render 分发、HELP 与 `doctor.capabilities.video_upscale` 声明。
