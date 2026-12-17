# Viggle Remake 视觉条件诊断与有声 Swap

`remake-probe` 验证一个引导视频、有序参考图和纯文本条件。它不输出媒体，不调用生成队列，不代表 Studio 已支持换人。`render --frames N` 仍为文生视频。模型推理限原生 Rust + HIP（gfx1100），FFmpeg 只负责媒体解码。诊断只支持 H3 分组 INT4 视频底座，不支持 Viggle INT8、NVFP4、外部 LoRA 或强制音轨。

## 显式运行有声 Swap

`remake-swap --stage check` 检查媒体和本地权重，不选择 GPU，不写成片。`--stage render`（默认）接入原生音频 VAE、采样和原声 MP4 交付。成片效果仍需实机验收。`check` 与 `render` 都必须传入一个尚不存在的新 `-o FILE.mp4` 路径；`--stage timing` 仅作诊断，不接受 `-o`，且只属于旧的 `viggle_swap`。`remake-swap` 仅支持 gfx1100 构建。未传 `--swap-engine` 时保持旧的 `viggle_swap` 解析与校验；三种路线均支持 `--stage check|render`、相同的模型路径与共享预检：

| 路线 | `--checkpoint` 精确文件名 | 参考图与锚点 | 音频与引导 | 专属参数 |
|---|---|---|---|---|
| 默认 `viggle_swap` | `viggle-remake-swap-int4.safetensors` | 1–16 张顺序图；无 `--pins` | 引导须覆盖内部网格 `5+17k` 帧及同步单/双声道原声；拒绝无声、短音轨 | `--fit exact\|cover`、`--guide-mp`、`--stage timing` |
| 显式 `--swap-engine viggle_edit` | `viggle-remake-edit-int4.safetensors` | 1–16 张顺序图；`--pins` 每张原始图一项，帧号在 `[0, G)`（`G` 为内部网格帧数） | 同 Swap：引导覆盖 `G` 帧、同步单/双声道原声，拒绝无声 | `--fit`、`--guide-mp`、`--pins`、`--keyframe-until`（默认 0.9） |
| 显式 `--swap-engine ref2va` | `minimax-h3-ref2va-int4.safetensors` | 1–9 张图片全参考；不接受 `--fit`、`--pins`、`--keyframe-until` | 引导必须含同步单/双声道驱动音轨（偏移 ≤1 ms，裁切后至少 25 ms）；按源采样率截取并重采样到 32 kHz，交付原声按请求时长裁切；拒绝无声；引导可视帧不足 `G` 时向下裁到 `5+17k` | 必需 `--lora pika_h3_flex_ref2va_v1_bf16.safetensors[:strength][:branch]`（正有限强度，默认 1.0）；`--guide-mp` 默认 0.23 MP |

模型路径对三条路线一致：`--models`、`--text-encoder`、`--video-vae`、`--audio-vae`、`--tokenizer` 及对应 `TELA_*` 环境变量；显式参数优先于 `--models` 默认文件，其次环境变量。Ref2VA 的 `--prompt` 指令单独限制为 1–512 个 token；由 `<Picture i>`、`<Audio 1>`/`<Video 1>` 标签、整图与驱动帧视觉 token 和指令组成的总 Qwen 前缀限制为 1–1536 行，预检按与真实提示词构造相同的顺序先复算总前缀，再把它（而不是纯文本指令）交给 Ref2VA 布局校验。联合序列仍最多 65,535 行，并保留非空文本前缀、尺寸、引导帧、1–9 张单帧参考与参考音频步数校验。Ref2VA 的 Pika LoRA 放在 `loras/` 下或传绝对/完整路径，校验 Pika Flex 布局与张量，不接受 LightX2V 权重。每条路线只接受自己的 checkpoint 文件名（解析前后各核对一次），不会用 Swap 校验误拒 Edit/Ref2VA 权重。`--frames N` 表示交付的请求帧数，内部采样网格为 `G = 5 + 17k`（`N` 为 39、107、120、124 时 `G` 分别为 39、107、124、124）；预检报告同时给出 `requested_frames=N` 与 `sampling_frames=G`，最终视频与交付原声裁回 `N`。Edit/Ref2VA 的预检与渲染报告包含 `swap_engine`、`route_contract`、采样器、CFG、knots、shift、强制音频、锚点/LoRA 与参考布局字段；它们拒绝 `--stage timing`、preset、step cache、CFG 覆盖与不适用参数。

`doctor --json` 在兼容的 ROCm gfx1100（构建目标与所选运行设备均为 `gfx1100`）上声明 `capabilities.swap=true`、`swap_engines=["viggle_swap","viggle_edit","ref2va"]`、`swap_attention=["bf16","bf16-wmma","int8","ck-int8-tiled"]`、`swap_cli="remake-swap"`；其他架构下 `swap=false`，`swap_engines` 与 `swap_attention` 为空数组。这些能力与模型是否装齐分开；普通 `render` 和 `remake-probe` 的能力声明保持原样。模型探测位于 `models.swap`：顶层保持 `viggle_swap` 的 `engine`、`cli`、`supported`、`ready`、`issues`、`assets` 兼容字段，`engines` 分别给出三条路线的 `engine`、`cli`、`supported`、`ready`、`issues`、`assets` 与 `contract`。每项资源报告 `status`（`ok`、`missing` 或 `invalid`），成功时含 `path`，无效时含 `error`。`assets` 均含 `checkpoint`、`text_encoder`、`video_vae`、`audio_vae`、`tokenizer`，`ref2va` 另含必需的 `lora`。只有对应 `supported` 为真且该路线所有资源 `ok` 时 `ready=true`；缺模型、缺 LoRA、错误架构、改名伪造或旧张量布局、路线间权重串用都不会被判为就绪。通过校验的路线权重在 `models.checkpoints` 中标记 `role="swap"`、各自的 `engine` 与 `cli="remake-swap"`。

在 `tela-hip` 下使用已授权素材。先检查驱动旋转后的宽高比及音视频有效时长，再选择对应的 `--size` 和 `--frames`。以下示例假定 9∶16 竖屏驱动，至少覆盖 39 帧（24 fps 下 1.625 秒），输出文件名尚未占用。单张多视角设定图只传一次 `--ref`，图中的各个视角共用 `<Picture 1>`。`TELA_MODELS` 指向已有模型目录，`TELA_TOKENIZER` 指向分词器目录。FFmpeg 需含 libx264 与 AAC 编码器，ffprobe 默认取同目录程序。也可分别传 `--ffmpeg` 和 `--ffprobe`。

```powershell
$c = '.\target\release\tela.exe'
& $c remake-swap --stage check --models $env:TELA_MODELS `
  --checkpoint viggle-remake-swap-int4.safetensors `
  --guide .\drive.mp4 --ref .\sheet-a.png `
  --size 288x512 --frames 39 --seed 12345 --quant attn=bf16 `
  --prompt 'Replace the performer in <Video 1> with the person in <Picture 1>. Preserve the movement, camera and background.' `
  -o .\swap-a.mp4
if ($LASTEXITCODE -ne 0) { throw 'Swap preflight failed' }
```

- 必须显式指定路线对应的 checkpoint 文件名并核对解析前后的文件名与 50 层分组 INT4 张量结构。文件名无法鉴别改名后的同构权重，须使用来源已确认的权重。文本塔用 `text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors`，沿用官方 50 层 INT8 ConvRot。两个 VAE 分别为 `vae/minimax_h3_video_vae_int8_convrot.safetensors` 和 `vae/minimax_h3_audio_vae_fp32.safetensors`。三条路线都支持 `--models`、`--text-encoder`、`--video-vae`、`--audio-vae` 和 `--tokenizer` 指定路径，也沿用对应的 `TELA_MODELS`、`TELA_TEXT_ENCODER`、`TELA_VIDEO_VAE`、`TELA_AUDIO_VAE`、`TELA_TOKENIZER` 环境变量。显式参数优先于 `--models` 目录默认文件，其次才是环境变量与其余模型目录。
- `--size` 两边均须为 32 的倍数，范围为 64–4096。宽高比默认匹配驱动，允许 `--fit cover` 明确授权等比缩放后居中裁切。`--guide-mp` 只改变引导分辨率。使用 1–16 张有序参考图。含文本前缀、目标音视频、引导和参考图的联合序列最多 65,535 行。不会自动缩小画布、减少参考图或切换模型。
- `--frames N` 指定从开头交付的帧数。先按 24 fps 读取 `5 + 17k` 个内部帧和等长原声。请求 120 帧时读取 124 帧和每声道 165,333 个 32 kHz 样本，正好五秒的源片会失败。编码器先滤波这 165,333 个有效样本，再补零至 209 个 800 样本的步（167,200 个样本），归一化后逐通道取前 207 个 tick。交付时直接取重采样原声的前 160,000 个样本，保留双声道次序，单声道复制到左右。音频经 AAC 重编码，无法逐字节复用原始压缩包。
- 第一视频流和第一音频流须有明确起点，差值不超过 1 ms。拒绝无声道、超过双声道、缺帧、短音频、非有限值和交付区间全零音频。预检返回 `video_render=false` 和 `evaluations=0`。渲染路径使用原有流式视频 VAE 与 MP4 封装器，发布前用 ffprobe 全量解码计帧，核对 H.264、24 fps、尺寸、AAC 双声道、音视频时长与起点。任一失败不发布，不覆盖已有文件。

### 原声编码与交付时钟

`geometry.cpp::compute_audio` 先按内部视频长度截取实际波形。`geometry.cpp:398–404` 按 `round((内部帧数 + 1) × 32000 / 24)` 计算编码上下文，再向上对齐到 800 的倍数。多出的一帧仅用于计算编码器长度，不多读驱动、不复制视频帧、不延长输出。`codecs.cpp:985–997` 在长序列完成编码后逐通道裁到 `g.audio_t`。`swap_remake_audio_uses_full_encoder_crop_before_per_channel_trim` 对照以下边界，样本数均按单声道计。

| 请求帧 | 内部帧 | 实际驱动样本 | 编码步 | DiT tick | 交付样本 |
|---:|---:|---:|---:|---:|---:|
| 5 | 5 | 6,667 | 10 | 8 | 6,667 |
| 22 | 22 | 29,333 | 39 | 37 | 29,333 |
| 39 | 39 | 52,000 | 67 | 65 | 52,000 |
| 120 | 124 | 165,333 | 209 | 207 | 160,000 |

`audio_encode::encode_remake(&codec, &pcm, timing.encoder_steps(), g.audio_ticks)` 只借用未补零的有效交错 PCM。按 `audio_vae.cpp:103–110`，先在实际长度内完成 15 抽头等速滤波，再把编码器剩余上下文置零。波形末尾即使恰好静音也是有效样本。`remake_filters_only_valid_stereo_before_padding` 用 22、39、124 内部帧的双声道首尾冲激检查有效区和补零区，`final_silent_pair_is_part_of_the_guide` 检查最后一对静音样本。交付路径从原始 PCM 取所需前缀，保留原声尾部，不经过 VAE 滤波或补零。

### 采样依据与验证范围

上游 `reference/tela/README.md` 的 Viggle Remake 和采样器表、`native/tests/cpu/engine_options.cpp` 的 `preset_only` 与 `preset_ckpt`、`native/tests/cpu/engine_pack.cpp` 的 `rm_s.knots` 和 `r_sheet` 给出了 Swap 预设、顺序和全零音频掩码。固定 Euler、CFG 1，七个视频 sigma 依次为 `1, 0.990476, 0.965243, 0.923077, 0.8, 0.631579, 0`。本实现使用稠密注意力，未实现上游 Spark-H3。禁用额外 LoRA、钉帧、负面分支、步缓存和可替换采样器。

`native/src/models/h3/codecs.cpp` 的 `remake_prefix_segments` 按 2 fps 成对构造时间文本，依次追加 `<Video 1>`、时间标签、各 `<Picture N>` 和提示词。`pack.cpp::init_request_noise` 将原声潜变量乘以 12/3。`dit_sampler_internal.h::is_audio_forced` 与 `dit_sampler.cpp::mask_input_at` 每步以全零掩码选取干净音频，乘 `(sigma_v / sigma_a) / 4`。`dit.cpp::embed_layout_inputs` 和 `kernels/dit_embed.cu::pack_audio_kernel` 再按 BF16 舍入并乘 `sigma_a / sigma_v`。两次乘法保留各自的舍入。`assign_modulation` 把音频时刻固定到 1。六步共用固定视觉输入和同一份干净音频，不计算音频输出头，只有目标视频参与 Euler 更新。

CPU 测试 `swap_six_euler_intervals_reinject_clean_audio_and_fixed_visual_rows`、`swap_condition_preserves_order_and_checks_forced_audio`、`swap_keeps_delivery_separate_from_guide_and_encoder` 覆盖步序、条件变化、参考顺序和时长。通过预检或这些测试无法判定人物替换质量。仍需在目标设备上固定驱动、提示词和种子，用两组不同身份的授权参考图串行生成 A/B，逐段检查脸部、动作与背景连续性，并对照源音轨核查内容和同步。

### RX 7900 GRE 有声 Swap 的稠密候选

**历史实测**　基线验收项，`f65bae8`，Windows gfx1100，Cara 前 39 帧、736×1312、24 fps、seed 12345，单次 `--ref` 传完整 Dama 3328×2496 设定图。Viggle Swap INT4、Qwen INT8 ConvRot、BF16、原尺寸引导、六步 Euler CFG 1，交付每声道 52,000 个原声样本。进程 3,174.01 s，采样 3,087.318 s，规划驻留 50/50、工作区 4,275 MiB、每槽 196 MiB、预留 2 GiB，观察到 WDDM 共享占用。身份替换尚未通过。若其余开销仍为 86.692 s，要在 900 s 内结束，采样含准备和收尾最多 813.308 s，约需提速 3.80 倍。**本次仅做离线编译和主机规划，候选用时、音画质量和身份均待验。**

只对 `remake-swap` 追加一种显式选择 `--quant attn=ck-int8-tiled`。不传 `--quant` 仍用 `bf16`，不传 `--guide-mp` 仍使用目标尺寸引导。复核各组时保持上述模型和素材、同一提示词及裁切方式，逐次替换唯一的 `--quant` 值。每种注意力都可以单独搭配 `--guide-mp 0.28`，建议先比较原尺寸，再固定注意力比较两档引导。下方 Windows 验收示例的尺寸和素材由环境变量提供，复核本例时需换成 736×1312 及原请求，确认分词后 50 行。不同提示词需按实际行数重算。

| `--quant` | 计算及精度代价 | 对照用途 |
|---|---|---|
| `attn=bf16` | 原稠密 BF16，保留原调度 | 原尺寸为历史基线，缩引导可隔离条件变化 |
| `attn=bf16-wmma` | BF16 Q/K/V 和概率片段，FP32 累加，舍入和归约顺序可能改变 | 不引入 INT8 注意力量化的矩阵核对照 |
| `attn=int8` | 原生稠密 INT8，量化 Q/K/V，可能改变细节 | 沿用原有量化及工作区 |
| `attn=ck-int8-tiled` | gfx1100 稠密 CK INT8，V 按 64 键分块，量化规则与原生 INT8 不同 | 新增 Swap 组合，优先验证 0.28 档的总耗时和身份稳定性 |

新组合在 `sample_swap` 规划前选择 Wave 融合拆分、Q/K 归一化及 RoPE，按每个投影分块的全局偏移取角度。全部行就绪后，每层仍做一次完整稠密注意力。CK 在同一流读完 BF16 Q 后借其两个半区分别放量化 V 和 K（`kv`），读完 V 后分块投影可原位写输出。该选项显式指定 `wave`、`kv` 和允许复用 V，优先于对应环境默认值。保留原 GEMM、分块策略、解码器及驻留接口，未开启预设或步间跳过。仅计相对 `split` 省下的中间 Q、K 各一次读写，每块每步少 `行数 × 7168 × 2 × 4` 字节逻辑访问，两档分别为 1,349,017,600 和 905,863,168 B。实际 DRAM 流量、打包开销与 WDDM 占用需另测。

[已有 7900 GRE 分项对照](视频25步性能.md) 使用 FL2VA 行走猫 35,337 行。`c03ca17` 首层注意力 BF16 WMMA 和 CK INT8 中位 895.79、664.77 ms，后者相对前者 L2 为 0.00467。`7f6487e` 另一组 CK INT8 与 Tiled 分别为 657.98、651.54 ms，输出逐位一致。`d00ac72` 在 SOL 组合下独立 Split 和 Wave 为 17.950、6.539 ms。这些数据来自不同设置，只作为选核依据，不能相加或外推 Swap 六步时间。

#### 主机规划与保护边界

在 `tela-hip` 配置好本地 SDK、`HIP_OFFLOAD_ARCH=gfx1100`、`HIP_VISIBLE_DEVICES=-1` 后执行 `cargo test --offline --locked -j2 --lib video_forward::swap::tests:: -- --nocapture --test-threads=1`，应通过三个测试。本次 Linux Clang 23 配合 7.2.4 公共头，工作树内的 `hipcc.exe` 使用 `exec /opt/rocm/llvm/bin/clang++ --rocm-path=/opt/rocm -include __clang_hip_runtime_wrapper.h "$@"`，主机链接设置 `RUSTFLAGS='-C link-arg=-lstdc++'`。`swap_compact_workspace_and_admission` 使用生产 `VideoMemory::attention_plan` 和编译后的 CK 主机布局函数，模拟可用 16,218 MiB、无手动上限、组宽 256、秩 32、Rank4x4、自动分块、允许复用 V。表内为规划字节数，`working` 含 `scratch` 和其他预留，不含权重槽及 2 GiB 余量。三种旧注意力在该预算下都选全行投影，CK 按紧凑策略选择 4,096 行，实际以运行时规划为准。

| 引导 | 引导行 | 联合行 | 每头稠密行对 | 旧三档 working (B) | CK working (B) | 固定 4096 行时 CK scratch 独立 → kv (B) |
|---|---:|---:|---:|---:|---:|---:|
| 736×1312 | 11,316 | 23,525 | 553,425,625 | 4,483,244,032 | 2,181,672,960 | 1,637,490,688 → 1,355,300,864 |
| 416×736 | 3,588 | 15,797 | 249,545,209 | 3,185,659,392 | 1,753,429,760 | 1,134,440,448 → 1,022,246,912 |

`swap_joint_rows_keep_mixed_tiles_and_all_sheets_dense` 核对两档。固定文本 50、强制音频 130、目标视频 11,316、参考图 713 行。0.28 档减少约 32.85% 联合行和 54.91% 理论稠密行对，仍保留 39 帧、65 个音频 tick、完整输出和有序参考。引导的脸部、衣纹、背景边缘和细小动作可能受损。需检查身份、姿态、口型、时序和背景，不能用行对降幅代替耗时降幅。

`video_forward.rs` 以 `[180, 11496)` 为目标视频，按 `Region` 向内取整仅 64 行瓦片 `[3, 179)` 完全属于目标。瓦片 2 和 179 跨界，前后文本、强制原声、引导、所有参考图及尾块都需双向保护。即使只考虑完整目标瓦片，最多可近似的块对也只有 `176²/368²` 或 `176²/247²`。离线检查无法证明实际稀疏键列表、混合瓦片和保护行的数值正确性。`swap_preserves_dense_baselines_and_rejects_routing_or_skips` 与 CLI 均拒绝 SOL，未引入 Spark。稠密覆盖所有行对，INT8 仍有量化误差。

#### 读报告与复核

`check` 返回请求的 `attention`、引导 `guide.size` 和行数、`joint_rows`，不会选择 GPU 或测得显存。成功交付后的 JSON 记录实际 `attention`、`video_rope`、`video_gemm`、`ck_packing`、`reuse_v`、投影 `tile_rows` 和块工作区 `scratch_bytes`。`text_rows + target_rows + guide_rows + sum(sheet_rows)` 应等于 `joint_rows`，`target_rows` 含音频。`guide_size` 和 `target_size` 分开记录。

- `preflight_ms` 包括媒体、分词和权重检查。`audio_encode_ms` 单列原声编码。`visual_ms` 含编码器加载、引导、全部参考与视觉条件构造，`guide_decode_encode_ms` 是其中引导解码和编码的子集。`text_ms` 为文本编码。
- `step_ms` 依七个节点顺序给出六段墙钟毫秒，从每步写入强制原声前到 Euler 更新后的既有非有限值回读结束，包括权重加载和进度输出。未增加 GPU 同步。`sampling_ms` 还包含规划、条件上传、初始化、每步主机音频准备、最终潜变量下载和释放等，勿与六段重复相加。
- `delivery_ms` 含视频解码、原声封装、全量计帧校验和发布。`elapsed_ms` 从进入 `run_swap` 计至交付后，不含进程启动及退出。900 s 验收须另计独立进程完整墙钟。下方实机步骤只用于获准后的串行验收，沿用原声阈值与停止条件。

### Windows gfx1100 串行验收

从独立候选工作树根目录启动 PowerShell。要求 Windows ROCm 10.2、已缓存的 Rust 依赖、PATH 内的 FFmpeg 和 ffprobe。预先设置 `TELA_MODELS`、`TELA_TOKENIZER`，以及已授权的合成驱动视频路径 `TELA_SWAP_GUIDE` 和两组不同身份的设定图路径 `TELA_SWAP_REF_A`、`TELA_SWAP_REF_B`。每组只需一张多视角设定图。根据素材预检结果设置 `TELA_SWAP_SIZE`（宽×高，格式如 `288x512`），`TELA_SWAP_FRAMES` 默认取 39。仅在已确认允许居中裁切时设置 `TELA_SWAP_FIT=cover`，否则按 `exact` 检查。驱动应包含可辨认的动作、相对稳定的背景及可听的对白或瞬态声，音视频均须覆盖内部时长。首轮只验证功能。

以下命令在独占设备上串行执行。运行前确认输出文件尚不存在。数值测试必须执行到一个用例，不能把零匹配视为通过。若 HIP 报错、显存不足、驱动重置、结果非有限、原声测试越界或媒体校验失败，停止后续任务并保留错误信息。

```powershell
$ErrorActionPreference = 'Stop'
. .\rocm-env.ps1
if ($ROCM_VER -ne '10.2') { throw 'Requires ROCm 10.2' }
Set-Location .\tela-hip
$env:CARGO_TARGET_DIR = Join-Path $PWD 'target\swap-gfx1100'
$env:CARGO_BUILD_JOBS = '2'
$env:CARGO_NET_OFFLINE = 'true'
$env:HIP_OFFLOAD_ARCH = 'gfx1100'
$env:HIP_VISIBLE_DEVICES = '0'
$env:H3_AUDIO_VAE = Join-Path $env:TELA_MODELS 'vae\minimax_h3_audio_vae_fp32.safetensors'
if (!$env:TELA_SWAP_GUIDE -or !$env:TELA_SWAP_REF_A -or !$env:TELA_SWAP_REF_B -or !$env:TELA_SWAP_SIZE) {
    throw 'Set the guide, two reference paths and output size from media preflight'
}
if (!$env:TELA_SWAP_FRAMES) { $env:TELA_SWAP_FRAMES = '39' }
$fit = if ($env:TELA_SWAP_FIT) { $env:TELA_SWAP_FIT } else { 'exact' }
$env:TELA_GPU = '0'
function Assert-SwapExit {
    if ($LASTEXITCODE -ne 0) { throw "Swap command failed ($LASTEXITCODE)" }
}
cargo build --release --locked --bin tela --bin tela-image
Assert-SwapExit
$c = Join-Path $env:CARGO_TARGET_DIR 'release\tela.exe'
function Invoke-SwapTest([string]$target, [string]$name) {
    $selection = if ($target -eq 'lib') { '--lib' } else { '--bin=tela' }
    $lines = cargo test --release --locked $selection $name -- --ignored --exact --nocapture --test-threads=1
    $lines | Write-Host
    Assert-SwapExit
    if (-not ($lines -match 'test result: ok\. 1 passed')) { throw "Missing test $name" }
}
Invoke-SwapTest tela 'engine::remake::tests::guide_reader_resamples_and_reaps'
Invoke-SwapTest tela 'engine::video::tests::streaming_mp4_and_interrupted_output'
$env:TELA_GPU = '1'
Invoke-SwapTest lib 'audio_encode::tests::gfx1100_known_stereo_vs_fp64'
Invoke-SwapTest lib 'audio_encode::tests::gfx1100_chunk_seam'
$common = @('--models', $env:TELA_MODELS, '--checkpoint', 'viggle-remake-swap-int4.safetensors',
    '--guide', $env:TELA_SWAP_GUIDE, '--size', $env:TELA_SWAP_SIZE,
    '--frames', $env:TELA_SWAP_FRAMES, '--fit', $fit, '--seed', '12345', '--quant', 'attn=bf16',
    '--prompt', 'Replace the performer in <Video 1> with the person in <Picture 1>. Preserve the movement, camera and background.')
foreach ($id in 'a', 'b') {
    $env:TELA_SWAP_MP4 = Join-Path $env:CARGO_TARGET_DIR "swap-$id.mp4"
    $sheet = if ($id -eq 'a') { $env:TELA_SWAP_REF_A } else { $env:TELA_SWAP_REF_B }
    $refs = @('--ref', $sheet, '-o', $env:TELA_SWAP_MP4)
    & $c remake-swap --stage check @common @refs
    Assert-SwapExit
    & $c remake-swap --stage render @common @refs
    Assert-SwapExit
    Invoke-SwapTest tela 'engine::remake::tests::swap_decoded_mp4_matches_guide_soundtrack'
}
```

`gfx1100_known_stereo_vs_fp64` 要求左右声道分别满足最大绝对误差 ≤ 3×10⁻⁴、相对 L2 < 10⁻⁴。`gfx1100_chunk_seam` 要求拼接误差相对 L2 < 10⁻⁴，右侧上下文改变第 199 步的相对量 > 10⁻²。每个成片应报告 6 次评估。以 39 帧为例，应有 67 个编码步、65 个音频 tick 和每声道 52,000 个交付样本。验片用例全量解码计帧，按请求帧数检查音视频时长（39 帧为 1.625 秒），并逐声道对照驱动起始片段。零延迟归一化内积至少 0.98，RMS 比值在 0.90–1.10 内。若素材本身有静音声道，需换用双声道均有声音的授权素材进行这项数值验收。

最后将 A/B 与驱动并排查看，逐段确认两份参考对应不同且稳定的身份，转头、表情、身体动作、相机及背景与驱动连续一致，原声与可见事件同步。只返回脱敏的验收记录和计时，私有素材与成片留在授权环境。

## remake-probe 三个阶段

下例在 `tela-hip` 下运行。两张图片使用本地 PNG、JPEG 或 WebP，按出现顺序排列；单张不超过 16 MiB、3200 万像素。诊断限制为 1–16 张，不能据此推断显存可承受的张数。建议使用测试色块、几何图案和自制短片。

```powershell
$c = '.\target\release\tela.exe'
# 仅解析参考图尺寸和计划。无须模型、GPU、视频文件；文本长度是假设值。
& $c remake-probe --stage plan --size 1312x736 --frames 120 --text-rows 8 `
  --guide-mp 0.28 --ref a.png --ref b.png

# 先验证 64x64，22 帧。需要 TELA_VIDEO_VAE 和 FFmpeg。
& $c remake-probe --stage encode --size 64x64 --frames 22 --seed 12345 `
  --guide guide.mp4 --ref a.png --ref b.png

# 再验证一个完整的 50 层 GPU 前向。需要显式指定匹配的 INT4 底座，
# TELA_TEXT_ENCODER、TELA_TOKENIZER 与文生视频相同。请核对最后一行 JSON。
& $c remake-probe --stage forward --models $env:TELA_MODELS `
  --checkpoint viggle-remake-swap-int4.safetensors --prompt 'a moving colorful shape' `
  --size 64x64 --frames 22 --seed 12345 --guide guide.mp4 --ref a.png --ref b.png
```

- `plan` 不检查引导文件时长。`encode` 和 `forward` 通过 FFmpeg 抽取第一路视频，转换为 24 fps RGB24 并按引导尺寸缩放。此处使用直接 Lanczos 缩放，未做上游全套构图裁剪。素材必须提供完整的内部帧数；不足则报错，不循环或自动延长视频。120 帧请求实际需要 124 帧，正好五秒的 24 fps 素材不能直接满足。应使用足够长的源片段。原始素材只读。
- `encode` 和 `forward` 报告视频 VAE 权重字节数、引导与各图片的编码耗时（含媒体处理）、原始视觉行哈希及加入条件噪声后的哈希。两阶段各自只加载一次编码器，处理完全部输入即释放；不与文本塔或 DiT 长期共享显存。
- `forward` 仅执行 `sigma=1` 的一次预测，支持 `--quant attn=bf16|bf16-wmma|int8`，默认 BF16。文生视频和参考诊断共享模型预检；不会根据文件名证明底座为 Viggle。若用 Ref2VA 验证兼容的投影结构，不算 Viggle 模型验收。当前只给目标音频使用噪声，未读取引导音频。`forced_audio=false` 和 `video_render=false` 是预期结果。
- 交换 `--ref a.png --ref b.png` 并保持其他配置不变，逐图摘要应交换，条件和目标预测摘要应变化。恢复原顺序后重测一致性。哈希只能说明输入进入计算和可复现性，不能证明换人效果。

## 五秒压力规划

1312×736、120 帧、8 个文本 token、两张正方形参考图。下表来自本机 CLI `plan` 的尺寸与张量计算，不是 GPU 实测。目标视频 34,891 行、音频 414 行，图像短边跟随目标短边，每张 736×736，529 行。

| 引导参数 | 引导尺寸 | 引导行数 | 联合序列 | 结果 |
|---|---|---:|---:|---|
| 不指定 | 1312×736 | 34,891 | 71,262 | 超过 65,535，加载前拒绝 |
| `--guide-mp 0.28` | 736×416 | 11,063 | 47,434 | 通过行数检查，显存及速度仍待实测 |

`--guide-mp` 使用 1024² 像素作为单位，宽高各按 32 对齐，不改变输出分辨率。缩小引导会损失输入细节，绝不自动选择。第二种场景的编码器工作区为 1,015,416,448 字节，单张参考图为 60,941,696 字节；不含权重、主机输入、驱动和其他阶段。若用 `video-check` 复核第二种场景的 DiT 预算，传 `--size 1312x736 --frames 120 --text-rows 8 --extra-rows 12121`。`video-check` 只做模型与容量预检。

## 实现与验证边界

- `tela-core/src/video_encoder.rs` 定义 34 个卷积和 25 个 GroupNorm 及权重形状。视频编码路径读取浮点卷积权重。INT8 ConvRot 是该视频 VAE **解码器**的线性层格式，不可当作编码器卷积格式。
- `tela-hip/src/video_encode.rs`、`csrc/video_encode.hip` 使用 FP16 WMMA 输入、FP32 累加、因果时间卷积、空间反射、逐帧分组归一化。每个工作组 64 像素 × 64 输出通道，直接装入邻域，不构造完整 im2col。gfx1100 本机编译的 K=32 / 16 两种内核分别使用 101 / 78 个 VGPR、12 / 8 KiB LDS，静态 ScratchSize 均为零。不能据此断言速度。
- 一张参考图只计算最后一个时间切片。视频每 17 帧独立处理，两次时间降采样后得到 5 个潜帧，末组只保留前 2 个。按因果依赖，末组只计算前 5 个 RGB 时间位置，不需要补算剩下 12 帧。不得将内部的因果组补齐用作素材时长补齐。复用同一工作区，按组取回完整的 96 通道补丁行，不下载中间特征图。拼接先纵后横，各取原始邻瓦片，使用前 24 个均值通道，不做图像后验采样。
- `tela-core/src/remake.rs` 生成引导与多张参考图的布局。引导和每张图片都从同一 seed 的独立条件流 2 起点做 0.999 视觉增强。时间顺序为文本、引导、参考图、目标；物理行顺序为文本、目标音频、目标视频、引导、参考图。固定视觉行共用视频输入投影和视频调制权重，独立第四槽使用 `max(1 - sigma_video, 0.999)`。仅目标音视频进入输出头。文生视频仍走三槽。

目标卡独占串行运行以下测试。任一 HIP 错误先停下检查，禁止并发。测试本身需要 Windows ROCm 10.2 实机；本机交叉检查和媒体测试不是这些用例的通过记录。

```powershell
cargo build --release --locked --bin tela --bin tela-image
cargo test --release --locked --lib video_encode::tests::wmma_causal_impulses -- --ignored --exact --nocapture --test-threads=1
cargo test --release --locked --lib video_encode::tests::stitched_mean_patches -- --ignored --exact --nocapture --test-threads=1
cargo test --release --locked --lib video_encode::tests::real_causal_clip -- --ignored --exact --nocapture --test-threads=1
cargo test --release --locked --lib video_block::tests::resident_modulation -- --ignored --exact --nocapture --test-threads=1
```

## Windows 诊断结果

`78d2ee5`，本地验证记录 1847、1849、1859。7900 GRE 串行通过上面四个 GPU 用例。使用 96×64、24 fps、1 秒的 `testsrc2` 视频与红蓝两张合成参考图，输出几何 64×64，默认 BF16 注意力。5 帧、`--guide-mp 0.28` 的单次联合前向共 612 行，Viggle Remake Swap INT4、Edit INT4 分别为 14.056 和 14.076 秒。条件哈希相同，双路预测哈希不同。

Swap INT4 的 22 帧、seed 12345、两参考图用例共 142 行。交换图片后，条件 SHA-256 前缀 `71147c20` → `10ba27c4`，视频预测 `bea203db` → `c29188aa`，音频预测 `2c129f6e` → `987d5c05`。证明条件及顺序进入了预测，不表示已验证替换效果或音画质量。

新候选仍需在目标卡按上文验收原声、六步换人和完整成片。稀疏注意力与 Studio 能力开关均未启用。最终按 [五秒有声多参考替换目标](多参考替换性能.md) 验收，不能拿一次前向换算成完整任务成绩。
