# tela-rocm-rust

[English](README.md) | **简体中文**

使用 **Rust + HIP** 实现的 MiniMax‑H3 推理引擎，正式支持以下两种 AMD 配置。

| 系统与显卡 | 支持范围 |
|---|---|
| Windows 11 x64、ROCm 10.2、Radeon RX 7900 GRE 16 GB（`gfx1100`） | H3 图像与带立体声的视频生成 |
| Linux、ROCm/HIP、Radeon RX 6900 XT 16 GB（`gfx1030`） | [`tela-image` H3 文生图](docs/gfx1030.md) |

本实现依据 MiniMax‑H3 算法独立编写，并在本地数值对照参考实现与 ComfyUI 验证。
本地上游参考快照（`reference/`）**不包含在公开分发中**，也不由本项目重新许可。

## 公开说明

- Linux `gfx1030` 使用 INT8 DOT4 和 BF16 注意力，目前只支持文生图。
  WMMA、Comfy Kitchen 和视频加速路径仍限 `gfx1100`。其他显卡及系统组合未经验证，
  本仓库不支持 NVIDIA/CUDA。
- **不随仓库分发模型权重**：MiniMax‑H3 检查点、Qwen 文本编码器/分词器、VAE
  权重以及可选 LoRA/超分权重需自行从上游获取并遵守各自许可。通过
  `TELA_MODELS` / `TELA_TOKENIZER` 或命令行参数指定路径即可。
- **如实声明能力验证状态**：`doctor --json` 对尚未完成真实 GPU/模型验收的能力
  保持 `device_validated: false`（例如可选的 `video_inpaint`、`video_extend`、
  `video_dub`、`video_upscale` 等路线）。在文档记录目标卡实测结果之前，请将此类
  实验性路线视为未完全验证。
- **许可与上游关系**：本项目采用 Sfumato Source-Available Community License 1.0，
  属于**源可用许可**，不是 OSI 认可的开源许可。年总收入或累计外部融资达到
  USD $1,000,000 的法律实体需另行取得商业许可。详见 `LICENSE`、`NOTICE`、
  `MODIFICATIONS.md`、`THIRD_PARTY_NOTICES.md`。本项目是在 ROCm/HIP 上用 Rust
  对 `sfumato-ai/tela` 模型数学与 CLI/协议语义的再实现/移植，不是上游 C++/CUDA
  源码的 fork；修改说明记录在 `MODIFICATIONS.md`。本项目与 Sfumato AI 无隶属或
  背书关系。
- **公开分发排除项**：`reference/`（上游参考源码，源可用许可）与模型权重永久排除。
  `tela-hip/csrc/comfy_kitchen/` 来自 Comfy Kitchen（Apache-2.0），保留其上游
  `LICENSE`/`NOTICE`。

相关文档：[引擎架构与验证](docs/引擎架构与验证.md)、
[生成适配清单](docs/生成适配清单.md)、
[Windows 实测](docs/ROCm10-DiT验证.md)。
[AMD Studio fork](https://github.com/tom8zds/Tela-H3-Studio/tree/feat/rocm-engine)
复用本地常驻 Rust worker：同提示词、2 GiB 主机缓存下，512² 六步渲染热态
6.58–6.65 s，首次 50.73 s。

## 已知实机验证结果

以下结果在目标环境 Windows 11 / Radeon RX 7900 GRE 16 GB（gfx1100）/ ROCm 10.2
上使用官方权重测得。视频与超分条目为小尺寸、低步数（通常 22 帧、Euler 2 步、
`seed=12345`）的功能验收，**不是画质或吞吐基准**；未列出的路线目前只有离线
CPU/主机测试。`doctor --json` 对仍需扩大 GPU/模型验证的路线继续保持
`device_validated: false`。

| 功能 | 测试配置 | 实测结果 |
|---|---|---|
| 图像渲染（基线） | 512²，6 步 Euler，冷启动 | 45.59 s（采样 4.51 s） |
| SeedVR2 3B 视频潜空间二采 | LMS split，24 帧 | 57.2 s |
| SeedVR2 3B 静图超分 | 128×128 → 256×256 PNG | 4.37 s / 4.6 s（CLI / Studio） |
| RelayVSR 静图超分（CLI） | 128×128 → 256×256 PNG | 8.20 s |
| RelayVSR 静图超分（Studio） | 256×256 PNG | 4.4 s |
| 生成后串联超分（chained） | RelayVSR / SeedVR2 3B，64→128，22 帧，原声 | 55.0 s / 39.8 s |
| 生成后串联超分（Studio） | 512×512，22 帧 | 69.7 s |
| FaceFix 视频局部精修 | 128×128，22 帧，crop 32,32，64×64 render → 512×512 | 44.3 s |
| FaceFix 视频局部精修（Studio） | 256×256，22 帧，crop 48,48，160×160 render → 512×512 | 44.6 s |
| RefMod 构建（`tela refmod`） | 256×256 PNG 参考图，`f32` | 2.0 s；25,000 B，format v4，tokens=64 |
| RefMod 渲染（FL2VA + 首帧 + `--refmod`） | 256×256，22 帧，2 步，seed 12345 | 52.8 s CLI / 46.0 s Studio；输出逐字节一致 |

Linux 上以 gfx1100 交叉构建设置执行的离线主机测试：

| 检查 | 结果 |
|---|---|
| `cargo test --offline --locked -p tela-core --lib` | 通过 |
| `cargo test --offline --locked --lib`（`tela-hip`） | 170 passed，112 ignored |
| `cargo test --offline --locked --bin tela-image -- studio` | 36 passed |
| `cargo test --offline --locked --bin tela-image -- refmod` | 17 passed（需 PATH 中有 `ffmpeg`/`ffprobe`） |
| `cargo build --offline --locked --bin tela --bin tela-image` | rc=0 |
| Studio ROCm Python 测试 / Node UI+i18n 测试 | 全部通过 |

## 构建

### Linux RX 6900 XT

Linux 默认编译 `gfx1030`，也可显式设置 `HIP_OFFLOAD_ARCH=gfx1030`。在仓库根目录
配置 ROCm。若头文件分开安装，另将 `HIP_HEADERS` 指向含 `include/hip` 的目录。

```bash
export HIP_PATH=/opt/rocm
export LD_LIBRARY_PATH="$HIP_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cargo build --release --locked --manifest-path tela-hip/Cargo.toml --bin tela-image
# 仅在空闲的 HIP 设备 0 上单独运行，需要 Python 3 和 NumPy
tools/check-rdna2.sh
```

将 `TELA_TOKENIZER` 指向外部 Qwen 分词器目录，内含 `vocab.json` 和 `merges.txt`。
权重配置与分辨率复跑示例见 [RX 6900 XT 文生图指南](docs/gfx1030.md)。

### Windows RX 7900 GRE

Windows 默认编译 `gfx1100`，需要 ROCm 10.2 SDK（`HIP_PATH`）和 Rust 工具链。
视频功能另需带 `libx264`/AAC 的 FFmpeg。可先加载仓库脚本。

```powershell
. .\rocm-env.ps1
Set-Location tela-hip
cargo build --release --locked
```

模型路径通过 `TELA_MODELS` / `TELA_TOKENIZER` 或 CLI 参数指定：

```powershell
$env:TELA_MODELS = '<models-root>'
$env:TELA_TOKENIZER = '<qwen25_tokenizer-dir>'
```

## 视频生成（FL2VA / Ref2VA）

原生 `tela render` 需要 H3 分组 INT4 视频底座、原始 INT8 Qwen3-VL 文本编码器、
INT8 ConvRot 视频 VAE 与 FP32 音频 VAE。FFmpeg 需在 `PATH` 中或通过
`--ffmpeg FILE` 指定。

```powershell
.\target\release\tela.exe render --models $env:TELA_MODELS `
  --checkpoint minimax-h3-fl2va-int4.safetensors `
  --prompt 'A single orange tabby cat walks steadily from left to right across a garden path, full body, natural gait, steady camera, soft outdoor ambience.' `
  --size 256x256 --frames 24 --steps 25 --sampler euler --shift 6/3 --cfg 1 `
  --audio generate --seed 12345 --preview on -o garden.mp4
```

- `--audio none` 输出无声 H.264；输出帧率 24 fps，内部按 `5 + 17n` 网格采样并裁剪
  到请求帧数；`--preview-dir DIR` 每步保存中心 latent 缩略图。
- FL2VA 支持提示词、首帧、尾帧或同时指定首尾帧（`--first-frame`、`--last-frame`）。
- Ref2VA 用重复的 `--ref` 传入最多 9 张有序参考图与 1 个可选视觉引导视频。
- 默认 25 步 Euler；可选 8 步 LightX2V、6 步 Pika LCM、CZX / Pika 分阶段预设、
  Taylor / TeaCache 步缓存等实验优化，详见 [H3 视频生成](docs/H3视频生成.md) 与
  [25 步视频性能](docs/视频25步性能.md)。这些预设不会改变默认 25 步路径，但会
  改变采样曲线、画质与耗时。
- 720p 竖/横屏支持（内部 736 短边采样并居中裁剪），见
  [720p 性能剖析](docs/视频720p性能.md)。

## 其它视频路线

同一条 `tela render` 入口还提供互斥的可选路线，均不改变默认 FL2VA/Ref2VA 与
换人/编辑路线：

- **视频局部重绘**：`tela render --canvas VIDEO [--mask IMAGE|VIDEO[:invert][:grow=N][:feather=N]] [--denoise F] ... -o out.mp4`，
  可选 `--facefix` 局部精修。详见 [视频局部重绘](docs/视频局部重绘.md)。
- **视频续写**：`tela render --extend <path>[:<frames>][:at=<idx>][:no-audio] --prompt TEXT --frames N -o new-clip.mp4`。
  只交付新采样的 `N` 帧，见 [视频续写](docs/视频续写.md)。
- **无损视频配音**：`tela render --dub VIDEO --prompt TEXT --audio generate [--size WxH] -o out.mp4`，
  新音轨由固定画面条件采样生成，视频流以 `-c:v copy` 逐包保留。见
  [视频无损配音](docs/视频无损配音.md)。
- **RelayVSR 超分**（视频与静图）：`tela render -i VIDEO --upscaler relayvsr[:x2|x4][:quant=auto|int8|bf16] ... -o NEW.mp4`，
  静图 `tela render -i IMAGE --upscaler relayvsr|relayvsr-x2|relayvsr-x4 ... -o NEW.png|jpg|jpeg|webp`。
  见 [RelayVSR 视频超分](docs/RelayVSR视频超分.md)。
- **SeedVR2 3B 超分**（视频、静图、生成后串联）：见
  [SeedVR2 视频超分](docs/SeedVR2视频超分.md)、[串联视频超分](docs/串联视频超分.md)。
- **RefMod 视觉参考模块**：`tela refmod --ref IMAGE|VIDEO -o NAME|PATH` 预编码参考
  latent，`tela render --refmod <name|path>[:strength[:copies]]` 在标准
  FL2VA/Ref2VA 中复用（第一版仅视觉；音频 RefMod、remake/inpaint/extend/dub/
  chained 中拒绝）。见 [RefMod 参考模块](docs/RefMod参考模块.md)。
- 另有 H3 潜空间二采（LMS v0.1 / 3D-Conv）、Remake 视觉条件（Viggle Swap/Edit/
  Ref2VA）与 HUD 实时进度/预览，详见 [H3 视频生成](docs/H3视频生成.md)、
  [Remake 视觉条件](docs/Remake视觉条件.md) 与 `tela --help`。

## 图像生成与 Studio

```powershell
$env:TELA_IMAGE_DIT   = '<minimax_h3_image_pruned_w4a8.safetensors>'
$env:TELA_TEXT_ENCODER = '<qwen3vl_32b_minimax_h3_int8_convrot.safetensors>'
$env:TELA_IMAGE_VAE   = '<minimax_h3_image_vae_fp16.safetensors>'
.\target\release\tela-image.exe --prompt "two cats on a cat tree" --width 1088 --height 1920 --blocks 50 --out cats.png
```

`tela-image serve` 提供 HTTP 常驻渲染，`tela-image --session` 提供本地 JSON 会话；
默认 6 步 Euler，Windows gfx1100 图像默认 BF16 WMMA 注意力与紧凑工作区，可用
`--quant attn=bf16` 等显式切换。详见 [ROCm 实测](docs/ROCm10-DiT验证.md)、
[图像 2MP 性能](docs/图像2MP性能.md) 与 [原生大图](docs/原生大图.md)。

Studio 侧见 [`tom8zds/Tela-H3-Studio`](https://github.com/tom8zds/Tela-H3-Studio)
（`feat/rocm-engine` 分支）：提供 ROCm 编译器、能力预检、队列/画廊、HUD 预览、
RefMod 构建与全部视频/超分路线的页面接入。

## 测试

```bash
# 纯主机核心与工具测试（不需要 GPU/权重）
cd tela-core && cargo test --offline --locked --lib
cd ../tela-hip && cargo test --offline --locked --lib
cargo test --offline --locked --bin tela-image -- studio
PATH="$PATH:<ffmpeg-bin>:<ffprobe-bin>" cargo test --offline --locked --bin tela-image -- refmod
```

- GPU 设备测试默认 `#[ignore]`，需设置 `TELA_GPU=1` 及模型路径后显式运行。
- 在仓库根目录运行一次 `python3 tools/make_convrot_fixture.py` 即可生成 ConvRot
  夹具，需要 NumPy。其他依赖 `reference/fixtures/` 的测试仍会跳过或需要额外夹具，
  详见 [引擎架构与验证](docs/引擎架构与验证.md)。
- 诊断：`TELA_BLOCK_TRACE=1` 输出逐阶段块计时；`TELA_VIDEO_PROFILE=1`
  输出结构化视频分段计时 JSON。
- 完整选项与限制以 `tela --help`、`tela render --help`、`tela refmod --help`、
  `doctor --json` 及各路线文档为准；冲突或不支持的组合会在解析/预检阶段以非零
  退出码明确拒绝，不会静默降级。

## 目录结构

```
tela-core/        CPU 参考实现：分词、文本编码、refiner、块数学与采样器
tela-hip/         HIP 内核（csrc/*.hip）、设备执行器与 CLI（tela / tela-image）
rust-hip-probe/   HIP 探测工具
benchmarks/       性能预算与验收脚本
tools/            夹具生成、对照与公开导出脚本
docs/             模型/格式说明、各路线文档与 GPU 实测日志
```

公开仓库由白名单树单提交/追加提交维护，不包含 `reference/`、内部历史或实验分支。
