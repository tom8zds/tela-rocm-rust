# Tela-H3-Studio 接入

对照 [panxxpan/Tela-H3-Studio 7f4cb79](https://github.com/panxxpan/Tela-H3-Studio/tree/7f4cb7926735b5e8541d34d3a41427b51d0631a7)，Studio 版本为 0.4.14。上游界面和队列使用 `studio/app.py`，通过子进程调用 `bin/tela.exe`。这里交付 Rust 引擎和已有 HIP 算子，支持直接运行，不需要 Python 或 ComfyUI 参与引擎推理。上游 Studio 本身仍有独立的运行环境。

AMD 界面在独立的 [Studio fork 的 feat/rocm-engine 分支](https://github.com/tom8zds/Tela-H3-Studio/tree/feat/rocm-engine) 维护。`e9f260b` 接通了静帧重绘，`31079b5` 增加图像专用的模型组合与就绪判断。用户可在模型管家关联现有图像底座目录。自动模式依次考虑支持的 W4A8 码本与 INT8 ConvRot。下载图像组合时不要求视频或音频 VAE，不会自动安装 CUDA。

## 构建和诊断

在配置好 ROCm 10.2 的 Windows MSVC 环境中，从 `tela-hip` 目录执行以下命令。

```powershell
rustup show active-toolchain
rustc -Vv
cargo -V
cargo build --release --locked --bin tela --bin tela-image
cargo test --release --locked --bin tela
.\target\release\tela.exe --version
.\target\release\tela.exe doctor --json --device 0 --models '<models>'
.\target\release\tela.exe render --help
```

`tela.exe` 和 `tela-image.exe` 共享同一个 Rust 入口。Studio 在自身的 `bin` 目录查找 `tela.exe`，需要让启动 Studio 的进程能从 PATH 解析 HIP 运行库。建议在独立测试目录验证，保留原有引擎。上游的 `check_cublas_installed()` 会在执行 `doctor` 之前检查 CUDA，AMD 适配需要通过 `--version` 输出的 `-rocm` 标记识别后端，再调用 `doctor --json` 检查 `backend`、`gpu.arch`、`gpu.vram_total_mb`、`capabilities`。`539eed4` 及之后的引擎用 `gpu_count` 与 `gpus` 报告 HIP 可见设备，`gpu` 指向当前设备。`gpu.arch` 来自 HIP 运行时，`build.arch` 来自编译目标。Studio `3294948` 直接采用这些设备序号，旧引擎只有 `gpu` 时保留已报告的单卡。`gpu.cc=0` 表示无 CUDA compute capability。不要伪造 NVIDIA 架构或按 CUDA 版本推断算子能力。

## 模型配置

示例目录仅用于演示。可以按文件传入绝对路径、模型根目录内的相对路径，或者用环境变量指定。`--models` 选择单一目录。未传入时按 `TELA_MODELS`、`COMFYUI_MODELS` 搜索。常驻进程更换权重需重启，以免混用缓存。

| 组件 | CLI | 环境变量 | 当前可运行组合 |
|---|---|---|---|
| 图像 DiT | `--checkpoint` | `TELA_IMAGE_DIT` | H3 Image W4A8 码本或 INT8 ConvRot |
| 文本和视觉塔 | `--text-encoder` | `TELA_TEXT_ENCODER` | 50 层 Qwen3-VL INT8，编辑还需要 BF16 `visual.*` |
| 图像 VAE | `--image-vae` | `TELA_IMAGE_VAE` | H3 Image FP16，编辑还需要 `encoder.*` 与 `quant_conv.*` |
| 分词器 | `--tokenizer` | `TELA_TOKENIZER` | Qwen 2.5 的 `vocab.json` 和 `merges.txt` |

`--quant` 不会转换权重。模型文件实际的张量结构决定运行路径。请勿将 Studio 中名称相似的 INT4/W4A4、NVFP4、视频 DiT 或视频 VAE 直接替代上述文件。

```powershell
.\target\release\tela.exe render --device 0 --models '<models>' `
  --checkpoint minimax_h3_image_pruned_w4a8.safetensors --image-vae auto `
  --text-encoder qwen3vl_32b_minimax_h3_int8_convrot.safetensors `
  --quant dit=w4a8 --quant text=int8 --cuda-graph auto --qkv-chunk auto `
  --frames 1 --audio none --size 512x512 --seed 12345 --sampler euler `
  --cfg 1.0 --steps 6 --preview on --prompt '@prompt.txt' -o result.png
```

`--prompt @文件` 读取 UTF-8，可带 BOM。重复 `--ref` 的顺序决定 Picture 编号。`de46986` 起 Windows gfx1100 的 16 MP 单参考、无画布编辑默认按 Studio 的 `:0.92mp` 面积计算参考几何。显式 `--ref-edge 320` 或 `--ref-sizing legacy` 可回切。4/8 MP、多参考及画布保持旧策略。详见[原生大图验收](原生大图.md)。`--vram-budget` 限制可用于 DiT 权重的规划空间，减去临时区和预留空间，无法控制 Windows 其他进程的显存占用。`--ram-budget` 用于本进程可复用的主机缓存。

## 常驻生成

从引擎 `062ba38` 和 Studio fork `95ed153` 开始，`doctor` 的 `capabilities.studio_session=1` 启用本地常驻协议。Studio 给每个任务生成独立 `render` 参数，通过标准输入发送给自己启动的 `tela.exe --studio-session`。该子进程持有模型和缓存，不额外监听 HTTP 端口。旧引擎与关闭常驻的设置继续执行单次 `render`。上游 CUDA 通路保持原状。

- 在「全局设置 → 模型与显存」切换「ROCm 图像模型常驻」。默认开启，空闲 300 秒自动退出。在同一面板可查看 PID、DiT 驻留字节和主机缓存，点击「释放缓存」结束空闲进程。主机缓存预算不等于 RSS 上限。
- 显卡、模型文件路径、大小或修改时间、分词器文件、主机预算变化时重建引擎会话。改分辨率或种子可继续使用同一会话。替换同名、同尺寸且保留时间戳的权重前请主动释放。取消或协议错误会清理子进程，下一任务重建。不会自动重发已失败的请求。
- `GET /api/rocm/session` 返回 `running`、`busy`、`pid`、空闲剩余时间与 `last`。其中命中数和加载数是最近一次成功渲染的增量，容量是任务完成时的快照。`POST /api/rocm/session/free` 只关闭当前 Studio 的空闲子进程，忙时返回 409。单独的 Rust HTTP 服务仍使用 `/free`。
- `TELA_STUDIO_V1 ` 开头的完成行包含 JSON，回显请求 `id`。其它行交给原有进度和 ANSI 预览解析器。收到成功标记时输出文件已经写入。预览命令仍可独立运行。

下面是单独测试管道的 PowerShell 示例。使用 UTF-8，启动前配置原有的四个模型环境变量。

```powershell
$OutputEncoding = [Text.UTF8Encoding]::new($false)
@'
{"id":"one","args":["--size","512x512","--seed","12345","--prompt","two cats on a cat tree","-o","one.png"]}
{"id":"two","args":["--size","512x512","--seed","12346","--prompt","two cats on a cat tree","-o","two.png"]}
exit
'@ | .\target\release\tela.exe --studio-session
```

`tests/test_rocm_generation.py` 在独立 Studio 实例执行九个真实请求，详见 [fork 使用说明](https://github.com/tom8zds/Tela-H3-Studio/blob/feat/rocm-engine/docs/ROCm.md)。

## 局部重绘

引擎从 `eb8df6f` 起声明 `capabilities.inpaint=true` 和 `facefix=false`。Studio 在简易、专业模式中都可用 H3 Image 编辑底图。上游 CUDA 版本仍使用其 Ref2VA 和 Pika 路径。使用自定义尺寸并将输出设为与输入相同的 32 倍数分辨率，能避免居中裁剪或重采样。直接调用 Studio `/api/generate/image` 时也要同时指定 `aspect="custom"` 与 `size="512x512"`，否则 Studio 按画幅和像素档位选尺寸。

```powershell
.\target\release\tela.exe render --size 512x512 --frames 1 --audio none `
  --canvas cat.png --mask sofa.png --denoise 1 --diff-diffusion auto `
  --seed 12345 --steps 6 --sampler euler --preview on `
  --prompt 'a bright emerald green velvet sofa' -o green.png
```

遮罩按亮度读取，白色可修改，黑色保护，灰色过渡。后缀支持 `:invert:grow=4:feather=4`。保护范围以反选、膨胀、羽化之后的遮罩为准。需要严格锁住原始黑区时将两种半径都设为 0。最终 PNG 逐像素合成，预览只表示当前 latent 估计。重绘时界面禁用全图调色和 FaceFix。省略遮罩时整幅参与采样，强度 1 下无原图约束。额外参考图使用 `--ref`，按顺序编号，最多 4 张。

引擎 HTTP 接口 `/v1/images/edits` 支持 `canvas`、`mask`、`mask_invert`、`mask_grow`、`mask_feather`、`denoise` 和 `diff_diffusion`。未显式指定底图时，提供遮罩或强度会将第一张 `image` 视为底图。上传格式与缓存细节见 [README](../README.md#masked-canvas-edits)。

## FL2VA 和 Ref2VA 视频

在 AMD fork 中选择「视频生成 → 文生视频」，填写提示词，选择 AI 生成音频或静音。专业模式提供采样步数、偏移、CFG、负向提示词、随机种子和视频编码设置。首次进入使用 256×256、1 秒。基础模型自动选择 FL2VA 分组 INT4，文本塔为原始 INT8。Studio 默认 Euler 25 步、偏移 6/3、CFG 1。输入时长按每秒 24 帧四舍五入，模型内部的补齐帧不会追加到成片末尾。

`doctor` 从 `3006257` 起报告 `video`、`text_to_video` 和 `video_audio`。`d9b85dc` 加入 `video_preview`，Studio `c630341` 根据该能力显示中间潜帧预览。API 从 `/api/preview-cmd`、`/api/generate/video` 进入视频队列，完成后可用 `/api/gallery?kind=video` 查询。图像常驻子进程在视频开始前退出。`tela serve` 的图像 HTTP API 仍不处理视频。

Studio `220bba9` 配合 `d06e657` 或后续引擎，单图和首尾帧使用 FL2VA，多参合拍使用 Ref2VA。多参支持最多 9 张图、1 段视觉视频。用户选择生成音轨或静音。`ffprobe` 读取视频尺寸，默认视频参考面积为 0.23 MP。API 只传 `size=256x256` 时保留该尺寸。已通过同主体图像和引导视频的 25 步队列、画廊实测。

`4a627c7` 通过 `video_attention` 与 `video_attention_default` 判断专业模式可选项。自动模式沿用引擎默认。显式选择 BF16 Flash 或 BF16 WMMA 时，预览和实际执行均附带对应的 `--quant attn=...`。同种子切换后可能改变画面。详见 [视频性能](视频25步性能.md)。

### Remake 路线的引擎契约

引擎在 `remake-swap` 提供有声 `viggle_swap`（默认，旧参数不变），并可按显式 `--swap-engine viggle_edit` 或 `--swap-engine ref2va` 使用 Edit 与 Ref2VA 经典换人。`doctor --json` 在构建与所选设备均为 ROCm `gfx1100` 时报告 `capabilities.swap=true`、`swap_engines=["viggle_swap","viggle_edit","ref2va"]`、`swap_attention=["bf16","bf16-wmma","int8","ck-int8-tiled"]`、`swap_cli="remake-swap"`；其他架构不声明交换能力。模型探测独立于能力声明：`models.swap` 顶层保留 `viggle_swap` 的兼容字段，`engines` 分别为三条路线给出 `supported`、`ready`、`issues`、`contract` 及资源 `status`（`ok`、`missing`、`invalid`）；`ref2va` 另需 Pika LoRA `pika_h3_flex_ref2va_v1_bf16.safetensors`。缺模型、缺 LoRA、错误架构、路线间权重串用或旧布局不会显示为就绪，但 `supported` 仍只表达实现与平台能力。三条路线共用 `--models`、`--text-encoder`、`--video-vae`、`--audio-vae`、`--tokenizer` 及对应 `TELA_*`；`--stage check` 与 `render` 均须使用新的 `-o FILE.mp4` 路径，`--stage timing` 仅属旧 Swap 诊断，Studio 不使用。Edit 支持 `--pins`/`--keyframe-until` 与 `--fit`；Ref2VA 仅收 1–9 张图、要求 Pika `--lora` 且不接受 `--fit`/`--pins`/`--keyframe-until`；两条新路线都拒绝 `--stage timing`、preset、step cache、CFG 覆盖等不适用参数。详见 [Remake 视觉条件与有声 Swap](Remake视觉条件.md)。

在 `ca1a5d0` + `3006257` 上验证生成了有声花园猫和静音雪地红狐。后者为中文提示词、320×256 跨两个空间瓦片。详情见 [视频模型、命令、时长与验证范围](H3视频生成.md)。

## 工作流范围

| Studio 入口 | 当前 Rust 引擎状态 | 后续所需的执行模块 |
|---|---|---|
| H3 Image 标准生图、单图编辑、多参考图组合 | 已接入 CLI、常驻和 HTTP，原生版实机验收单独记录 | 4/8/16 MP 档位依目标机显存及实测开启 |
| 静帧画布、蒙版和局部重绘 | 已接入 CLI、常驻、HTTP 与 AMD Studio，512² 实机通过 | 大分辨率显存与画质验收，FaceFix 尚未实现 |
| 文生视频 | CLI、Studio 队列、H.264 MP4、可选 32 kHz 立体声 AAC 已通过短片实测 | 长片、高分辨率与跨任务复用 |
| 单帧、首尾帧、多参 | 支持短片，视觉视频仅读取画面 | 故事板、原声、长片动作一致性 |
| 视频换人及 Viggle Remake/Edit | 引擎提供 `remake-swap`（默认 `viggle_swap`，显式 `viggle_edit`/`ref2va`，gfx1100）及 `doctor` 能力与逐路线模型探测；Studio 界面单独接入 | 引导视频、人物参考、身份和运动条件、帧对齐 |
| 独立或串联超分 | 未实现 | SeedVR2、RelayVSR 或相应 latent upscaler |
| RefMod、ControlNet、LoRA、Dials、模型量化 | 未实现 | 模型专用装载器、计算和冲突检测 |

现有接口只接受实际支持的选项。视频、换人、FaceFix 或超分命令不能回退成普通图片输出。Studio 的队列、历史、画廊、AI 提示词、MCP 属于前端工具层。AMD fork 默认复用本地常驻子进程。独立客户端还可通过 `tela serve` 或 `--session` 复用缓存。

## 原生常驻回归

在空闲的目标机用 `cargo test --release --locked --test daemon -- --ignored --nocapture --test-threads=1` 依次启动专用回环服务。测试会调用两种图片响应格式，然后连续编辑同一张图，验证换种子、换提示词、两层命中数、内存预算和 `/free`，结束时释放该测试进程。该测试需要有效的四个模型路径以及至少 2 GiB 可用缓存预算。

`canvas_preserves_protected_rgb` 单独覆盖全黑、右半白、反选和灰阶遮罩，按实际遮罩逐点核对保护区。它还检查画布缓存字节数、同提示词跨重绘与普通图复用、文本读取量和 `/free`。两项测试共用进程内互斥锁，执行期间不要另启推理进程。测试结果见 [实机记录](ROCm10-DiT验证.md)。
