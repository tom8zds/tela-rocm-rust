# RefMod 参考模块（视觉参考潜变量）

RefMod 把参考图片/视频预编码为可复用的视觉参考 latent 模块（`.safetensors`），在标准
H3 视频生成 FL2VA/Ref2VA 中通过 `--refmod` 作为参考行参与条件采样，避免每次渲染重复执行
参考图/参考视频的 VAE 编码。第一版范围是**视觉 RefMod（图片/视频源）**的构建与标准视频
生成渲染；音频 RefMod 以及 remake/inpaint/extend/dub/chained 超分中的 RefMod 以可读错误拒绝，
留待后续。

格式与数学语义与参考实现 `reference/tela/native/src/models/h3/refmod.h/.cpp`、
`refmod_build.cpp`、`pack.cpp`、`layout.cpp`、`geometry.cpp`、`fit.cpp` 对齐。

## 1. 构建：`tela refmod`

```text
tela refmod --ref IMAGE|VIDEO[:<size>|:match|:max] [--ref ...]
  -o NAME|PATH
  [--name NAME] [--concept TYPE] [--concept-type TYPE] [--description TEXT]
  [--mask PNG] [--retention <0..1|preset>] [--frames N]
  [--dtype f32|f16|bf16] [--size WxH|Xmp] [--models DIR] [--device N]
  [--video-vae FILE] [--text-encoder FILE] [--audio-vae FILE]
  [--quant PART=TYPE ...] [--vram-budget auto|Ngb|Nmb] [--ram-budget auto|Ngb|Nmb]
  [--spill-dir DIR] [--qkv-chunk auto|off|N] [--preload-codecs on|off|auto]
```

### 1.1 Studio 构建服务兼容参数

Studio `studio/services/model_env_ops.py::_worker_build_refmod`（Studio 基线 `7577978`）会固定/条件传入
公共模型与预算选项；`tela refmod` 现已接受并校验这些参数（视觉 RefMod 编码只使用 Video VAE）：

- `--device N`、`--models DIR`：既有支持；`--models` 显式时作为模型查找根与 bare name 输出根。
- `--video-vae FILE`：**生效**，覆盖视频 VAE 编码所用权重路径。语义对齐参考
  `model::resolve_vae_paths` / `parse::resolve_model(folder="vae")`：
  - bare 文件名（不含路径分隔符）按模型根顺序查找 `<root>/vae/<name>`；
    模型根顺序为显式 `--models`（禁用 fallback），否则 `$TELA_MODELS`（缺省
    `~/.tela/models`）→ `$COMFYUI_MODELS` / `~/ComfyUI/models`。
  - 显式路径（绝对路径或含父目录的相对路径）原样使用，不参与模型根搜索。
  - 找不到或不可读给出可读错误（列出搜索过的路径）；文件不是合法 Video VAE safetensors
    时由打开/加载阶段报 `cannot open video VAE ...`。
  - 未传 `--video-vae` 时保持第一版默认/环境变量解析不变
    （默认 `minimax_h3_video_vae_int8_convrot.safetensors`，`TELA_VIDEO_VAE` 兜底）。
- `--text-encoder FILE`：接受并校验可读路径（bare 文件名在 `<root>/text_encoders/` 查找，
  也接受直接路径）；视觉 RefMod 构建不加载文本编码器，校验通过后不影响输出。
- `--audio-vae FILE`：接受并忽略（音频 RefMod 第一版不支持）；不要求文件存在，避免因 Studio
  固定传入而拒绝。音频 `--ref` 源仍按原样可读拒绝。
- `--quant PART=TYPE`：可重复；接受参考/Studio 常见值并做白名单校验（构建不使用）：
  `dit=auto|bf16|int8|int4|w4a4|w4a8|nvfp4|nvfp4a8`、
  `attn=auto|bf16|bf16-wmma|bf16-compensated|int8|fp8|fp4|ck-int8|ck-int8-tiled|ck-sol|ck-sol-tiled`、
  `attn-dense=auto|bf16|f16|fp4|fp8|int8`、`attn-sparse=auto|bf16|fp4|fp8|int8`、
  `vae-video-enc=auto|int8|fp16`、`vae-video-dec=auto|int8|int8:bf16|int4|fp16`、
  `text=auto|int8|int4|w4a8|w4a16|nvfp4|nvfp4a8|bf16`（`w4a16` 为 Studio
  `_normalize_text_quant` 可发送值）；未知 part/type 或格式错误可读拒绝。
- `--vram-budget auto|Ngb|Nmb` 与 `--ram-budget auto|Ngb|Nmb`：按参考 `parse::budget_bytes`
  允许范围校验：`auto`/`0`/`off`/`none` 视为不设上限，`<N>gb|gib|mb|mib` 必须为
  有限正数且 `<= 1024 GiB`，非法值可读拒绝。Studio 的低显存档（如 `4600mb`、`6gb`）
  与自定义 RAM 档（如 `8500mb`）均接受；视觉 RefMod 构建没有流式 codec 计划，
  预算值仅做允许范围校验（与参考 RefMod 构建一致）。
- `--spill-dir DIR`：Studio 在配置了 spill 目录且能力位支持时传入；接受非空目录路径，
  运行时若路径存在但不是目录则报错（不强制要求已存在，构建本身不使用 spill）。
- `--qkv-chunk auto|off|N` 与 `--preload-codecs on|off|auto`：来自
  Studio `compute_vram_budget_flags`（始终含 `--qkv-chunk auto`，小显存附加
  `--preload-codecs off`）；按参考 `parse::Settings` 语义校验数值（`qkv-chunk` 为
  `auto`/`off`/`0`/`false` 或 64 的正倍数），构建不使用。
- 未知参数（如 `--max-seconds`、`--video-vae-decode`）仍明确报
  `unsupported refmod option ...`；标量重复仍报 `duplicate ...`（`--ref`、`--quant` 可重复）。

- `--ref` 可重复（1..256 个源）。支持 PNG/JPEG/WebP 图片与 MP4/MOV/MKV/WEBM/AVI 视频；
  音频扩展名（`.wav/.mp3/.flac/.ogg/.m4a/.aac/.opus/.wma/.aiff` 等）立即拒绝：
  `audio RefMod sources are not supported yet`。
- 尺寸后缀只识别路径最后一段之后的冒号，保留 Windows 盘符与目录中的冒号、空格：
  - 图片：`:WxH`、`:Xmp`、`:match`（使用默认/`--size` 面积）、`:max`（短边上限 2048 的等效面积）。
  - 视频：仅支持 `:Xmp`；`:match`/`:max`/`:WxH` 被拒绝。`:w...`/`:prompt` 窗口与提示词修饰符被拒绝。
- 默认面积：图片 0.92 MP，视频 0.23 MP；`--size WxH|Xmp` 覆盖未带尺寸后缀源的默认面积。
- 图片目标尺寸：保持宽高比，不放大；每边 `max(32, round_ties_even(n*scale/32)*32)`，
  使用 Lanczos3 缩放后送入视频 VAE 图像编码路径。
- 视频目标尺寸：`fps=24`，先按参考 guide 几何得到 16 倍 feed grid（`scale=area`），
  若与 32 倍 canvas grid 不同再 Lanczos 缩放到 canvas；`--frames N` 是上限，解码上限向上对齐
  到 `5+17k` 帧，实际有效帧向下对齐到 `5+17k`，至少 5 帧；latent 尺寸为 canvas/16，
  `source_shape` 为 `${T}x${H_lat}x${W_lat}`。
- 编码复用现有 Video VAE `video_encode::Encoder`；输出 latent 为 channel-first
  `[24,T,H,W]`（`patchify/unpatchify_video` 与参考 `pack.cpp` 一致）。
- `--name`：单源时覆盖 item 名称；多源时作为 bundle 名称（缺省为输出文件 stem），item 名取源文件 stem。
- `--concept` 与 `--concept-type` 等价（重复给出会报 duplicate）；`--description` 写入元数据；
  `--mask` 接受 PNG/JPEG/WebP RGB（忽略 alpha），对所有视觉 item 应用 `apply_mask(bg=0)`。
- `--retention` 接受 `[0,1]` 数值或预设：
  `fully_preserved=1.0`、`partially_preserved=0.7`、`attribute_transfer=0.4`、`weak_reference=0.15`。
- `--dtype` 支持 `f32`（默认）、`f16`、`bf16`；半精度写盘使用 round-to-nearest-even，
  读取时解码回 f32。参考 `F16`/`BF16` 与 `f16`/`bf16` 均接受。
- `--frames` 只影响视频源；`--frames 0` 等价不限制，1..4 被拒绝。音频扩展参数
  `--max-seconds` 属于音频 RefMod（后续版本），第一版按未知参数拒绝。
- `--device` 只校验设备序号合法性；`--models` 显式指定时既用于模型查找，也作为 bare name 的输出根。
- 输出路径：
  - bare name（不含路径分隔符）：若显式传 `--models`，写 `<models>/refmods/<name>.safetensors`；
    否则写 `$TELA_MODELS/refmods/<name>.safetensors`，再其次 `$HOME/.tela/models/refmods/`；
    不再隐式写入 `COMFYUI_MODELS`。
  - 显式路径：直接写该路径；文件名没有扩展名时追加 `.safetensors`；自动创建父目录。
  - 写入采用同目录临时文件 `.tmp.<pid>.<seq>` + sync + rename，原子替换同名文件；
    已有同名 refmod 会被覆盖（Studio 可删除/重建，语义与参考 `save` 一致）。
- 构建日志（stderr，与参考格式一致）：

```text
refmod saved <path> format=v4|v5 items=N tokens=T dtype=F32|F16|BF16 ms=...
```

其中 `format=v4` 表示单件文件，`format=v5` 表示多件 bundle；`tokens` 为各 item
`token_count()` 之和（视觉：`T*(H/2)*(W/2)`；音频：`2*T`）。

## 2. Safetensors 格式（v4 单件 / v5 bundle）

- 头部 `__metadata__` 固定包含 JSON 字符串 `refmod_meta`（与参考一致，v4/v5 都放在该键下）。
  读取顺序：`refmod_meta` → `audio_refmod_meta` → 同目录 `<stem>.json` sidecar。
- **v4 单件**：metadata 对象为 item 字段：
  `_format_version=4`、`name`、`kind`（`image|video|audio`）、`latent_h/latent_w/latent_t`、
  `mode`（默认 `encode`）、`source`、`source_shape`、`pool`、`optimize_steps`、`tags`、
  `description`、`concept_type`（默认 `generic`）、`sample_rate`（默认 32000）。
  当 `retention < 0.9999` 或存在 active curve/step_curve 时包含
  `refmod_config`（JSON **字符串**，含 `retention`、`curve`、`step_curve`）。
  张量：`latent`，shape `[1,24,T,H,W]`（视觉）或 `[1,32,2,T]`（音频）。
- **v5 bundle**：metadata 对象为
  `{ "_format_version": 5, "kind": "bundle", "name": <bundle_name>, "members": [item_meta, ...] }`，
  1..256 个成员；张量按顺序命名 `ref_0`、`ref_1`、…，shape 同 v4 的 `latent`。
- 支持 tensor dtype `F32`/`F16`/`BF16`；header 按 8 字节对齐以空格补齐。
- 校验：版本、bundle 成员数、dtype、tensor 字节长度/shape、图像必须 `T==1`、视觉 `H/W` 必须为偶数、
  latent 浮点数长度与 `24*T*H*W` 一致；缺失/损坏给出 `refmod: ...` 可读错误。
- 加载过滤 `ComponentFilter::{All,Visual,Audio}`：视觉渲染使用 `Visual`，混合 bundle 中的音频
  item 被忽略；音频单件/纯音频 bundle 会得到空结果并由渲染层明确拒绝。

## 3. 渲染：`tela render --refmod`

标准视频生成命令（FL2VA/Ref2VA）新增可重复参数：

```text
--refmod <name|path>[:strength[:copies]]
```

- `none`/`off`（大小写不敏感）清空此前累计的 `--refmod`；之后仍可继续添加。
- `strength` 范围 `[0,1]`，默认 `1.0`；`copies` 范围 `1..10`，默认 `1`。
- bare name 在模型根的 `refmods/` 目录解析（`<root>/refmods/<name>.safetensors`）；
  显式路径原样使用并支持空格与 Windows 盘符；解析不到/JSON 不合法/版本不支持/张量非法/行数超限
  都会给出包含路径的可读错误。
- 加载日志（stderr）：`refmod files=N blocks=B tokens=T`（blocks/tokens 统计 copies 后结果）。
- 使用 `ComponentFilter::Visual`：混合 bundle 忽略 audio；纯音频 RefMod 被拒绝
  （`audio RefMods are not supported in standard video generation`）。
- 与 `--ref`、`--first-frame`/`--last-frame` 可共存：`refmod-only` 走 Ref2VA 角色；
  keyframes + refmod 走 FL2VA；`--ref` + refmod 走 Ref2VA。所有参考行统一计入 65535 行联合容量
  与视觉/显存规划。

### 3.1 weaken / blur / curve / retention / copies

- 有效强度 `eff = clamp(strength * item.retention, 0, 1)`；`eff<=0` 时该 item 被丢弃（不产生参考行）。
  若所有 RefMod 均被丢弃且无其他参考，标准视频生成回退为 T2V（`Ok(None)`）。
- 图片（`t<=1`）若带 active 曲线且方向不是 `constant`，`eff` 再取 `min(eff, curve.value)`。
- 视频（`t>1`）若带 active frame curve，按参考 `curve_strengths`（方向/形状/ease/value）生成逐帧权重
  `w[k]=clamp(eff*strength_k,0,1)`；全 1 时直接使用原 latent。
- blur：视觉 latent 按帧做二维 area pooling（`sh=max(1,H/8)`、`sw=max(1,W/8)`，
  池化边界 `(oy*H)/sh .. ((oy+1)*H+sh-1)/sh`）后中心对齐线性上采样；audio（仅有核心格式/数学实现）
  沿时间轴做同样 factor=8 的池化/线性上采样。
- 混合：`out = w*latent + (1-w)*blurred`；无逐帧权重时以 `eff` 广播。
- `copies` 在 weaken 后复制同一块 latent，用于重复参考行；每份都计入行数和 tokens。
- 时间曲线方向：`constant`、`concept_at_start`（别名 `decrease`）、`concept_at_middle`、
  `concept_at_end`（别名 `increase`）、`concept_at_ends`；形状：`linear/ease/sigmoid/tanh/
  quadratic/cubic/exponential/stair/elastic/bump/dip`；`ease` 公式与参考一致。
- `apply_mask`（构建阶段）：RGB luma `(0.299R + 0.587G + 0.114B)/255` 按 latent 网格 area pool，
  `m = clamp(bg + (1-bg)*avg, 0, 1)`（构建默认 `bg=0`），再与 blurred 混合
  `latent = m*latent + (1-m)*blurred`；音频不接受空间 mask。

### 3.2 参考排布与时间位置

物理参考行顺序与参考 `build_sequence`/`layout::regroup` 一致：

1. raw keyframes（First/Last，原 cond 组）
2. raw Guide（视频参考）
3. 视频 RefMod（`t>1`）
4. raw Sheets（`--ref` 图片）
5. 图片 RefMod（`t<=1`）

时间轴：文本长度 `origin` 后，raw sheets 每个占 1；Guide 从 `origin + sheet_count` 开始，
跨度为 `frames * 5/3`（等价 latent 帧 `time_span`）；`refmod` 游标从 Guide 之后开始，按
`--refmod` 列表顺序推进：图片 span=1.0，视频 span=`latent_start(t)*5/3`；
目标音频/视频行时间 = 游标推进后的 target 位置；keyframes First 在 target，Last 在
`target + (frames-1)*5/3`。每个视频 refmod 的第 k 帧时间 = 块起点 + `latent_start(k)*5/3`；
空间坐标由 `frame_grid(latent_h, latent_w)` 给出（注意参数是 latent 维度而不是像素尺寸）。
所有参考行与 raw 参考使用相同的 visual augmentation（`VISUAL_AUG=0.999` 与随机噪声混合）。

### 3.3 组合与拒绝项

- 支持：标准 FL2VA/Ref2VA 生成（含 `--ref` 图片/视频 guide、`--first-frame`/`--last-frame`、LoRA/预设等既有选项）；
  `--latent-upscaler` 支持与 `--refmod` 同用，stage2 重新构造条件时保留 refmod 并按 stage2 seed 重新增强。
- 明确拒绝（可读错误）：
  - 音频 RefMod 构建（音频 `--ref` 源）与纯音频 RefMod 渲染；
  - `remake-swap`/`remake-probe`：`remake does not support --refmod yet...`；
  - 视频 inpaint：`video inpaint does not support --refmod yet...`；
  - `--extend`：`--refmod cannot be combined with --extend...`；
  - `--dub`：`dub disallows video modifier --refmod`；
  - chained `--upscaler`：`--refmod cannot be combined with chained --upscaler...`；
  - 静态图片路由（still-image renderer）；`--frames <= 1` 的 2D 图像生成；
  - 未知构建参数、非法 strength/copies/retention/dtype/size/suffix/device、音频源、窗口/提示词后缀。

## 4. 能力字段（`tela doctor --json`）

`capabilities` 新增：

```json
{
  "refmod": true,
  "refmod_build": true,
  "refmod_render": true,
  "refmod_visual": true,
  "refmod_audio": false,
  "refmod_device_validated": false,
  "refmod_formats": ["v4", "v5"],
  "refmod_dtypes": ["f32", "f16", "bf16"],
  "refmod_max_bundle_members": 256,
  "refmod_max_copies": 10,
  "refmod_folder": "refmods",
  "refmod_supported_routes": ["FL2VA", "Ref2VA"],
  "refmod_rejected_routes": ["audio_refmod", "remake", "inpaint", "extend", "dub", "chained_upscaler"],
  "refmod_cli": "tela refmod --ref IMAGE|VIDEO[:WxH|:Xmp|:match|:max] -o NAME|PATH",
  "refmod_render_cli": "--refmod <name|path>[:strength[:copies]]"
}
```

HELP 文本同步列出 `tela refmod`、`--refmod` 与拒绝范围，并明确 `refmod_device_validated is false`。

## 5. 实现位置

- `tela-core/src/refmod.rs`：RefMod 核心格式/数学与路径解析（`Item`/`Spec`/曲线/ease/
  `blur_visual`/`blur_audio`/`weaken`/`apply_mask`/`parse_spec`/`resolve_path`/
  `resolve_save_path`/`load`/`save`），v4/v5 safetensors 编解码、dtype 转换、原子写。
- `tela-core/src/model.rs`：`patchify_video`/`unpatchify_video`（`[24,T,H,W]` ↔ patch rows）。
- `tela-core/src/safetensors.rs`：`SafeTensors::metadata()` 访问 `__metadata__`。
- `tela-core/src/video_condition.rs`：`RefModVisual`、`Pictures::new_with_refmods`、
  layout/时间/容量/condition 排序与视觉增强。
- `tela-hip/src/video_generation.rs`：`VideoPictures` refmod-only 不加载图像 VAE encoder、
  stage2 保留 refmod。
- `tela-hip/src/bin/tela_image/video_pictures.rs`：`Inputs::load_refmods`（解析/加载/过滤/
  weaken/copies/日志）与 `read_with_refmods`（与 raw 参考共存、显存/视觉预算）。
- `tela-hip/src/bin/tela_image/video.rs`：`--refmod` 解析/none/off、冲突拒绝、渲染接线。
- `tela-hip/src/bin/tela_image/refmod.rs`：`tela refmod` CLI 解析（含 Studio 兼容的
  `--video-vae`/`--text-encoder`/`--audio-vae`/`--quant`/预算/`--spill-dir`/`--qkv-chunk`/
  `--preload-codecs`）、模型根/Video VAE 路径解析、图片/视频源构建、Video VAE 编码、mask、日志与输出路径。
- `tela-hip/src/bin/tela_image/studio.rs`：`refmod` 子命令分派、HELP、能力字段、路由/拒绝。
- `tela-hip/src/bin/tela_image/remake.rs`、`remake_routes.rs`、`video_inpaint.rs`、`video_dub.rs`：
  非标准路线明确拒绝 `--refmod`。

## 6. 验证范围与未实机项

离线主机测试覆盖（不加载真实权重、不上 GPU）：

- `tela-core/src/refmod.rs` 单元测试：spec/参数解析与拒绝、curve/ease/blur/weaken/apply_mask 数学公式、
  v4/v5 safetensors 往返（metadata/张量布局/dtype/copies/visual filter）、错误路径、短边面积/时间辅助函数。
- `tela-core/src/video_condition.rs` 测试：参考物理顺序、时间位置/cursor、copies、行数预算、
  geometry、augmentation 与校验。
- `tela-hip` 测试：`tela refmod` 参数解析与拒绝矩阵、合成 VAE 后端 + 真实 PNG/真实 FFmpeg 视频源构建
  （v4/v5、dtype、mask、原子覆盖、日志字段）、`--refmod` 渲染解析/none/off/路径空格、与 raw 参考共存、
  过滤/weaken/copies、stage2 传参/计划行数、能力/HELP/路由、inpaint/remake/dub/chained/extend/静态图拒绝。

**未实测项（留待本地验收项）**：真实 H3 权重下的 RefMod 图片/视频 VAE 构建与 gfx1100 实机采样渲染、
真实权重视觉质量与性能；当前仅供 CPU/离线合成后端验证，`refmod_device_validated=false`。
