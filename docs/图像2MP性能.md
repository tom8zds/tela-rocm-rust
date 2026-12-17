# 2 MP 单参考图的性能与复现方法

后续基线按 [TPES v0.1 评测规范](Performance-Evaluation-System.md) 区分原尺寸真实任务、派生 2 MP 和合成参考图，分别报告缓存状态与计时范围。

## 当前默认配置

Windows `gfx1100` 目标的静帧默认使用 **BF16 WMMA**、紧凑工作区、Pipeline 融合投影、双线程 Qwen 读取与完整六步 Euler。旧的提前一块读取默认关闭。`18546ef` 起目标平台 packed W4A8 默认使用带内存余量检查的双线程锁页预载。见[大图与独立预载实测](原生大图.md)。其他目标和视频继续使用普通 BF16。切换算子会改变同种子下的输出。详见 [4.18 MP 实机对照与目视结论](TPES-4MP基线.md)。

- `doctor --json` 的 `capabilities.image_attention_default` 显示当前环境下的自动选择。`TELA_IMAGE_PROFILE=1` 的 `kernels.attention` 为逐请求实际选择。
- 复现旧图请显式指定 `--quant attn=bf16`。整个进程回切可移除 `TELA_INT8_ATTN` 并设置 `TELA_IMAGE_WMMA_ATTN=0`。`TELA_INT8_ATTN=1` 保持显式实验选项，具体请求指定内核的优先级更高。
- 下文的旧版“默认 BF16”指当时的 Flash 路径。独立回切紧凑工作区和融合投影仍可用 `TELA_IMAGE_COMPACT=0`、`TELA_IMAGE_FUSED_GEMM=0`。

## 初始对照

RX 7900 GRE 在固定合成参考图、1088×1920、完整六步 Euler、默认 BF16 注意力下，两组首图分别为 **103.44 s 和 105.26 s**，重复同一请求为 **44.62 s 和 44.67 s**。每组各一次首图、一次复用。首先优化首图的文本条件与 DiT 预加载，再看热请求的注意力和矩阵投影。两组都已能驻留 50 块，继续放宽显存预留对这组数据没有收益依据。

用户记录的 164 s 缺少同次请求的分段数据。110 s 是体验目标。当前工作负载的模型、素材、参考尺寸、常驻状态与原始任务未确认一致，计时也不含 Studio 排队、进程启动和画廊更新。不能把两组时间相减来声称提速，也不能据此判断两台显卡的胜负。

## 硬件与参数

Windows x64，ROCm 10.2，RX 7900 GRE 16 GiB，`gfx1100`，引擎 `0847527`，本地验证记录 1855。单卡串行。每组新开一个 `tela --studio-session`，同进程内发两次请求，只改 PNG 文件名。这里的首次请求从空引擎缓存开始，Windows 文件页缓存未清空。

- H3 Image W4A8，Qwen3-VL 32B INT8 ConvRot，图像 VAE FP16，Qwen 2.5 分词器。`--ram-budget 2gb`，显存自动预算，预览关闭，seed 12345。
- 参考图为 FFmpeg `testsrc2=size=512x512` 的首帧 PNG，31,143 字节。提示词为 `A green velvet sofa in a sunny room`。`--ref-edge 320`，图像实际进入两个编码器的尺寸均为 320×320。
- `TELA_IMAGE_PROFILE=1`，移除 `TELA_BLOCK_TRACE` 和 `TELA_SYNC_BLOCK`。实测选择 `packed=true`、`fast_rot=true`、`gemm=Pipeline` 和 `attention=bf16`。

## 请求分解

下表单位为秒。`engine_us` 从引擎开始处理请求计到写完 PNG。各栏只列主要阶段，其他时间包括模型检查、参考特征、布局、清理和像素处理。小于显示精度的耗时可能显示为零。

| 工作区 | 请求 | 合计 | 文本条件 | DiT 预加载 | 六步采样 | VAE 准备 | VAE 解码 |
|---|---|---:|---:|---:|---:|---:|---:|
| 常规 | 首次 | 103.44 | 26.20 | 21.27 | 40.87 | 6.30 | 5.26 |
| 常规 | 重复 | 44.62 | 0.00 | 0.00 | 39.27 | 0.00 | 5.28 |
| 紧凑 | 首次 | 105.26 | 26.28 | 25.71 | 40.03 | 4.56 | 5.33 |
| 紧凑 | 重复 | 44.67 | 0.00 | 0.00 | 39.30 | 0.00 | 5.31 |

四张 PNG 均为 3,367,923 字节，SHA-256 均为 `4a0c23475b6ae2992b410877ad01723ca9715d3459c9df675c5006df88f64c2e`。小尺寸工作区与融合 SwiGLU 对照也通过。此结果覆盖上述输入与版本。

- 常规首图的文本条件和 DiT 预加载合计 47.47 s，占 45.9%。文本塔首次请求 24,379,392,000 字节的权重投影，重复请求为零。读取计数包含操作系统页缓存命中。更换提示词或参考图可能导致条件重新计算，不能承诺任意下一张都有相同耗时。
- 常规重复请求中采样占 88.0%，39.27 s 除以 300 得到约 131 ms，包含步间和采样器工作。精确的算子耗时要用独立同步计时。
- 首次预装 50 块，重复请求复用 50 块。所有请求的采样阶段均为 300 次显存命中、0 次主机命中、0 次来源加载、0 次旁路。缓存查询累计仅 242–294 µs。
- `TELA_IMAGE_COMPACT=1` 将分配的 DiT 临时区由 1,172,579,328 字节降为 619,324,416 字节，减少 **527.625 MiB，47.18%**。它复用旋转与累加区、QKV 与 MLP 中间值，并直接对拼接的门控与上投影执行 SwiGLU。这里的节省只计工作区。两组热请求仅差 0.05 s，不据此宣称提速。

## 复核性能分析中的假设

| 问题 | 当前实现和可复查数据 |
|---|---|
| 参考图贡献多少行 | 参考图按长边上限等比缩放，宽高分别对齐到 32。此例有 100 个视觉 token、2 个分隔符和含图片标签的 13 个文本 token。条件 115 行，加参考潜变量 100 行、目标潜变量 2,040 行，合计 **2,255** 行。GEMM 补齐至 2,304 行，注意力仍用真实行数。 |
| 是否要手动打开 H4 和双缓冲 GEMM | Windows `gfx1100` 图像入口已默认选中两者，实测报告也确认生效。历史两项独立实验的节省不再另加。 |
| 每块权重占用 | 四个矩阵共 385,351,680 个元素。展开 INT8 码占 367.5 MiB。W4A8 原始码占 183.75 MiB，计入分组及通道缩放，缓存按每块 217,004,032 字节即 206.95 MiB 记账，50 块约 10.11 GiB。还需为归一化、码本、展开区和驱动留空间。 |
| 显存预留 | 默认预留 6 GiB。`Sweep::budget` 在已分配工作区后按实时空闲量加当前驻留块，减去 `reserve.saturating_sub(3 GiB)`。本次实际余量为 3 GiB，显式显存上限仍会进一步约束缓存。 |
| 矩阵运算量 | 每次前向每块四个投影约为 `2 × 行数 × 385351680` 次运算。300 次按 2,255 行算约 521.38 TOP，按实际 GEMM 补齐算约 532.71 TOP。用整个采样耗时相除无法得到纯 GEMM 吞吐率。 |
| 历史 40 秒数据 | [历史对照](ROCm10-DiT验证.md) 的 40.41 s 仅计文生图采样，40.77 s 为另一组常驻文生图的 Studio 墙钟。两者都没有本次参考图。 |

## 运行诊断

在 `tela-hip` 中，使用已有的 `TELA_IMAGE_DIT`、`TELA_IMAGE_VAE`、`TELA_TEXT_ENCODER` 和 `TELA_TOKENIZER`。为避免复用旧文件，下面的示例单独创建临时目录。每组工作区要启动独立进程。

```powershell
cargo build --release --locked --bin tela
$dir = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid().ToString()))
$ref = Join-Path $dir.FullName 'a.png'
ffmpeg -v error -f lavfi -i testsrc2=size=512x512 -frames:v 1 $ref
$env:TELA_IMAGE_PROFILE = '1'
$env:TELA_IMAGE_PRELOAD_AHEAD = '0'
$env:TELA_QWEN_READ = 'original'
$env:TELA_IMAGE_FUSED_GEMM = '0'
$env:TELA_VRAM_RESERVE_MB = '6144'
$env:TELA_W4A8_PACKED = '1'
$env:TELA_FAST_ROT = '1'
$env:TELA_PIPELINE_GEMM = '1'
Remove-Item Env:TELA_BLOCK_TRACE, Env:TELA_SYNC_BLOCK -ErrorAction SilentlyContinue
foreach ($compact in '0','1') {
  $env:TELA_IMAGE_COMPACT = $compact
  $jobs = foreach ($i in '0','1') {
    $out = Join-Path $dir.FullName "$compact-$i.png"
    $argv = @('--checkpoint', $env:TELA_IMAGE_DIT, '--size','1088x1920',
      '--ref',$ref,'--ref-edge','320','--ram-budget','2gb',
      '--prompt','A green velvet sofa in a sunny room','--steps','6',
      '--sampler','euler','--seed','12345','--preview','off',
      '--quant','attn=bf16','-o',$out)
    @{id=$i; args=$argv} | ConvertTo-Json -Depth 4 -Compress
  }
  $log = $jobs | .\target\release\tela.exe --studio-session
  if ($LASTEXITCODE -ne 0) { throw 'image worker failed' }
  $replies = @($log | Where-Object { $_ -like 'TELA_STUDIO_V1 *' } |
    ForEach-Object { ($_ -replace '^TELA_STUDIO_V1 ', '') | ConvertFrom-Json })
  if ($replies.Count -ne 2 -or $replies[0].ok -ne $true -or $replies[1].ok -ne $true) {
    throw 'expected two successful image replies'
  }
  $replies | ForEach-Object { $_.stats.image_profile | ConvertTo-Json -Depth 6 }
}
$hashes = @(Get-ChildItem $dir.FullName -Filter '*-*.png' | Get-FileHash -Algorithm SHA256)
$hashes
if ($hashes.Count -ne 4 -or @($hashes.Hash | Select-Object -Unique).Count -ne 1) {
  throw 'PNG comparison failed'
}
```

`TELA_IMAGE_PROFILE_V1` 是逐请求 JSON，常驻协议还把同一对象放在 `stats.image_profile`。报告不含提示词和路径。其他普通日志仍可能带路径。`stages_us` 为顺序墙钟，细分字段 `cache.text_prefetch_wait_us`、`weights.preload_source_wait_us`、`weights.preload_upload_us` 和 `sweep.ensure_us` 已包含在对应阶段内。HTTP 请求只计引擎生成到 PNG 编码，不含文件写入或网络传输。旧 `Done` 打印点早于写文件。

独立 Rust 测试自建一张 512² 渐变图，用来检查协议、计时、输入形状、冷暖计数和各组 PNG 的一致性（目标平台另加一组不显式传递内核开关和注意力的默认请求）。它和上表使用不同的参考图，应在测试内部比较哈希。用 `--test-threads=1` 串行运行。

```powershell
cargo test --release --locked --lib dev_block::image::tests::image_buffer_sizes_and_swiglu_parity -- --ignored --exact --nocapture --test-threads=1
cargo test --release --locked --test image_profile single_reference_2mp -- --ignored --exact --nocapture --test-threads=1
cargo test --release --locked --test attn_int8 image_2mp_attention -- --ignored --exact --nocapture --test-threads=1
```

## 单块预取与注意力的独立对照

### 预加载期间重叠读取（本地验证记录 1859）

`0b3f6ca`，沿用同一素材、紧凑工作区、BF16 注意力。每行是独立新进程的一次请求。时间单位为秒。

| 提前读取 | 总计 | 文本条件 | 其中等待预取 | DiT 预加载 | 其中等待来源 | 其中构造与上传 | 采样 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 关 | 115.83 | 35.28 | 21.34 | 28.59 | 13.85 | 14.09 | 39.94 |
| 开 | 87.30 | 26.34 | 18.46 | 9.76 | 2.33 | 6.70 | 39.35 |

两次都从来源读取 50 块；开启时有 49 块在上一块上传期间提前发出读取请求。两张 PNG 均与原 BF16 基准相同。预加载相差 18.83 s，渲染线程等待 DiT 来源的时间减少 11.52 s。构造与上传还包含从映射文件提取缩放和归一化参数，不等于 PCIe 拷贝时间。文本条件在 DiT 预取前完成，两次相差 8.94 s，与此开关无因果关系。**不能将总计的 28.53 s 差值全部归因于预取。**

### 热请求的注意力对照

`0847527`，紧凑工作区，同一进程顺序执行 BF16 → INT8 → BF16。关闭追踪。首次 BF16 的预加载为 13.84 s，低于前表的关组，说明首次加载时间波动显著。

| 顺序 | 注意力 | 总计 | 采样 | VAE 解码 | PNG SHA-256 前缀 |
|---|---|---:|---:|---:|---|
| 1 首次 | BF16 | 90.74 s | 39.09 s | 5.27 s | `4a0c2347` |
| 2 重复 | INT8 | 24.29 s | 18.93 s | 5.29 s | `580430c4` |
| 3 重复 | BF16 | 44.70 s | 39.32 s | 5.32 s | `4a0c2347` |

切回 BF16 后文件逐字节一致。热请求 INT8 相对 BF16 的采样速度为 **2.08 倍**，请求速度为 **1.84 倍**。两份解码 RGB 的 PSNR 为 15.28 dB，变化明显。该指标不能单独证明哪张图更好，不将 INT8 当作等价优化。

## 开关和读数

- `fe1a258` 从预取生产者记录每层真实文件读取量。RAM 在快照后缩减也能正确区分主机命中。等待时间只测渲染线程等待下一层的区间，异步读取的其他部分可能与计算重叠。
- `0b3f6ca` 增加 `TELA_IMAGE_PRELOAD_AHEAD=1`，仅在主机余量足够时，上传当前块期间用已有线程预读下一个确定的文件缺失块。W4A8 最多额外持有 183.75 MiB 临时主机数据，无额外 GPU 工作线程。对照需固定其他开关，使用新进程关、开、关，并确认 `weights.preload_ahead` 和 `preload_queued`。
- `2d13cb6` 增加 `--quant attn=bf16-wmma`。与 `--quant attn=int8` 均需单独比较。BF16 WMMA 使用 BF16 概率和 FP32 累加，计算顺序与原路径有差异。默认保留 `bf16` 和官方 INT8 ConvRot 文本塔。像素 PSNR 衡量输出间差异，参考保真度、主体一致性和提示词遵从仍需在真实图片上检查。

## Windows 复测与后续优化

以下继续用首节的 `testsrc2` 单参考图，2,255 行，紧凑工作区，关闭预览。凡称“首次”，都表示新进程的首次请求，不清系统页缓存。

### 预取收益的波动

`2d13cb6`，本地验证记录 1863。固定普通 BF16，四次新进程的所有 PNG 和基准逐字节一致。

| 提前读取 | 总计 s | 文本条件 s | DiT 预加载 s | 等待 DiT 来源 s | 构造与上传 s | 采样 s |
|---|---:|---:|---:|---:|---:|---:|
| 关 | 90.28 | 25.92 | 13.27 | 8.69 | 3.93 | 39.25 |
| 开 | 101.67 | 32.39 | 17.15 | 0.66 | 15.81 | 40.23 |
| 开 | 87.06 | 26.16 | 9.69 | 2.17 | 6.79 | 39.31 |
| 关 | 90.34 | 25.89 | 13.25 | 8.66 | 3.93 | 39.33 |

提前读取能减少等待来源的时间，但构造与上传耗时有时会上升。这里的开组一个更快、一个更慢，不能将上一轮 65.9% 的阶段降幅视为稳定收益。保留 `TELA_IMAGE_PRELOAD_AHEAD=0` 默认设置。

### 注意力和投影

`2d13cb6`，本地验证记录 1863、1870。独立开 `TELA_BLOCK_TRACE=1` 同进程跑两次。下表是含同步的 300 次调用均值，单位为毫秒每块。另一次无追踪的同进程 WMMA 重复请求为 24.30 s，其中采样 18.97 s。普通 BF16 重复请求 44.88、44.86 s，其中采样 39.51、39.48 s。启用 DiT 预取的独立 WMMA 首图为 66.64 s。

| 阶段 | BF16 | BF16 WMMA |
|---|---:|---:|
| 解包 | 4.919 | 5.283 |
| QKV | 12.457 | 13.090 |
| 注意力 | 74.011 | 5.113 |
| 注意力输出投影 | 4.956 | 5.709 |
| MLP 上投影 | 15.962 | 16.840 |
| MLP 下投影 | 10.630 | 11.355 |
| 完整块，含其余阶段 | 125.700 | 60.222 |

注意力占比从约 59% 降到 8.5%。WMMA 模式四个投影合计 46.994 ms，占 78.0%。这些时间包含激活量化、矩阵乘法和写回，不能直接当成纯 GEMM 测量。

`26deb81` 的 `--quant attn=bf16-compensated` 在每次 WMMA 计算概率乘 V 时增加一个乘积，使用 BF16 表示 `p - bf16(p)`，减少将 FP32 概率转换为 BF16 的舍入误差。每次取 16 个键，仍覆盖全部键。分块、点积累加次序与旧版不同。本地验证记录 1886 的尾行与 2,255×56 测试通过。

| 注意力 | 2,255 行随机输入相对 L2 | 合成注意力中位数 | 热采样 | 热请求 | 相对原 BF16 的 RGB PSNR |
|---|---:|---:|---:|---:|---:|
| 普通 BF16 | 基准 | 约 67 ms | 39.37 s | 44.74 s | 同图 |
| BF16 WMMA | 0.24378% | 4.342 ms | 18.99 s | 24.46 s | 18.50 dB |
| 补偿 BF16 WMMA | 0.022552% | 4.766 ms | 19.18 s | 24.65 s | 18.92 dB |
| INT8，另一轮 | 1.1625% | 4.541 ms | 18.93 s | 24.29 s | 15.28 dB |

表中前三种热请求来自同一进程，`TELA_QWEN_READ=ordered`，关闭 DiT 预取。补偿版首次请求 94.16 s，其中条件 31.04 s、预加载 27.08 s、采样 20.42 s，首次和重复输出的哈希都以 `057361b5` 开头。合成注意力的误差降低约 10.8 倍，但整图 PSNR 只提升 0.42 dB。测试素材无法代表真实人物或产品参考图的保真度，保留普通 BF16 默认设置。

### Qwen INT8 文件读取

Windows `gfx1100` 在未配置 `TELA_QWEN_READ` 或设为 `auto` 时使用 `parallel`（`aa2aaab` 曾短暂使用 `ordered`）。其他构建仍使用 `original`。图像和视频共用这个读取器。`cache.text_reader` 报告当前请求实际读取权重的模式，直接复用条件时为空。`original` 可回到原始读取顺序与逐层分配，`reuse` 单独启用双缓冲。`ordered` 用单线程顺读层内投影，`parallel` 使用两个独立的只读文件句柄，按奇偶层同时读取，GPU 仍严格按 0 至 49 的顺序执行。上述复现命令显式固定原始读取方式以重现历史对照。

`6ef1461`，本地验证记录 1870、1876、1879。50 层共 350 个 INT8 投影，单层 487,587,840 字节。文件按层名字典顺序存放，例如第 1 层后是第 10 层。每层内部七项投影连续，但顺序不同于计算次序。按当前层各张量的 `raw_range` 排序，仅在下一个偏移不连续时重新定位。缓存和模型均按原来的层号、投影槽索引。单读线程的有序读取和缓冲复用版交替使用两组临时缓冲，仅重用已无其他持有者的内存。

独立条件基准每次重建 2 GiB 主机缓存，复用同一个 115 行视觉提示，不执行 DiT。所有请求均读入 24,379,392,000 字节，完整 FP32 条件 SHA-256 均为 `1640147b7580328ae837d6ece88baedf8cbdea51787cac8b1916869dfbcc3c60`。

| `TELA_QWEN_READ` | 条件 s | 渲染线程等待 s | 读取线程工作 s | 文件定位次数 | 新分配投影缓冲次数 |
|---|---:|---:|---:|---:|---:|
| `original` | 25.957 | 18.214 | 23.647 | 350 | 350 |
| `reuse` | 20.212 | 15.464 | 19.725 | 350 | 52 |
| `ordered` | 18.938 | 14.141 | 18.454 | 9 | 52 |
| `original` | 23.157 | 17.147 | 22.685 | 350 | 350 |

`ordered` 比两次原版平均少 5.619 s，约 22.9%。这里的 `text_reused_buffer_bytes=21328035840` 只说明内存重新装入了别的层，文件读取量并未减少。`text_producer_us` 统计读取线程分配、定位和读入的总时间，与渲染线程重叠。`text_prefetch_wait_us` 为主线程等下一层的墙钟时间。

完整新进程 BF16 首图，`ordered`、关闭 DiT 提前读取，**85.05 s**。其中条件 20.88 s，预加载 13.26 s，采样 39.10 s，VAE 准备 3.29 s，解码 5.26 s。与前一版本最后一次普通 BF16 的 90.34 s 相比少 5.29 s，条件阶段少 5.01 s。两次 PNG 字节一致。此为跨版本单次对照。

```powershell
# 使用同一测试图和已有的模型环境变量，从 tela-hip 目录运行
$env:TELA_QWEN_TEST_REF = $ref
cargo test --release --locked --bin tela engine::text_stream::tests::qwen_read_comparison -- --ignored --exact --nocapture --test-threads=1
cargo test --release --locked --bin tela engine::text_stream::tests::qwen_parallel_comparison -- --ignored --exact --nocapture --test-threads=1
cargo test --release --locked --test attn_int8 image_compensated_attention -- --ignored --exact --nocapture --test-threads=1
cargo test --release --locked --lib dev_block::image_gemm::tests::image_fused_parity -- --ignored --exact --nocapture --test-threads=1
```


### 双读取线程

`8474fe6`，本地验证记录 1892。仍为同一张测试图，2 GiB 主机缓存，每次使用新的缓存实例，单一 GPU 推理线程。每条读取线程独立打开文件并且只能写自己的偶数层或奇数层缓冲，持有中的权重不会被覆盖。每组均为 115 行，完整条件哈希和前表一致，实际请求权重字节数不变。

| 模式 | 条件 s | 渲染线程等待 s | 读取线程工作时间之和 s | 显式定位次数 | 大缓冲分配次数 |
|---|---:|---:|---:|---:|---:|
| `ordered` | 21.832 | 15.108 | 19.483 | 9 | 52 |
| `parallel` | 14.658 | 9.780 | 23.161 | 50 | 52 |
| `parallel` | 14.424 | 9.583 | 22.794 | 50 | 52 |
| `ordered` | 19.401 | 14.574 | 18.891 | 9 | 52 |

两次顺读和两次并行的条件阶段均值为 20.6165 和 14.541 秒，耗时下降 29.5%。`text_producer_us` 是生产线程工作时间之和，两条线程可重叠，因此大于请求耗时属于正常现象。这个比例只计文本条件，未包括视觉编码、DiT 和 VAE。不同存储设备、文件缓存状态与系统内存压力都可能影响结果。


本地验证记录 1893 的新进程完整出图对照。使用普通 BF16、紧凑工作区、关闭 DiT 提前读取，未启用融合投影。时间单位为秒，每版取一次同参数运行，未清操作系统缓存。

| 版本 | Qwen 读取 | 首图总计 | 条件 | 其中等待 | DiT 预加载 | 采样 | VAE 准备 / 解码 |
|---|---|---:|---:|---:|---:|---:|---:|
| `2d13cb6` | `original` | 90.34 | 25.89 | 18.14 | 13.25 | 39.33 | 3.26 / 5.28 |
| `6ef1461` | `ordered` | 85.05 | 20.88 | 14.09 | 13.26 | 39.10 | 3.29 / 5.26 |
| `8474fe6` | `parallel` | **79.18** | **16.00** | **8.94** | 13.42 | 39.11 | 3.32 / 5.26 |

三张普通 BF16 的 PNG 均为首节 `4a0c2347…`。并行版比原版首图少 11.16 s，其中条件阶段少 9.89 s。上述每次均从新进程开始，未测 Studio 墙钟。新版本在目标平台自动使用两条文件读取线程，`TELA_QWEN_READ=ordered` 可回到单线程层内顺读。`--ram-budget` 仍单独限制缓存有效载荷，不包含正在读入的临时层。


## 融合矩阵投影验收

`b4cce16`，本地验证记录 1899。128×128 内核把 INT32 累加后的两次 FP32 缩放和 BF16 写回放到同一次启动中。2,255 行、四种真实形状、合成输入的所有有效元素均与旧 Pipeline 加独立缩放逐位相同，尾部保护区均完整。

| 投影 | 原版 ms | 融合 ms |
|---|---:|---:|
| QKV | 11.778 | 8.002 |
| 注意力输出 | 5.915 | 5.839 |
| MLP 上投影 | 15.458 | 10.168 |
| MLP 下投影 | 8.989 | 7.292 |

同素材、紧凑工作区、`ordered` 单读取线程、关闭提前读取。普通 BF16 首次 107.85 s（文本条件 32.47 s，预加载 25.82 s），热请求 40.88 s（采样 35.53 s）。BF16 WMMA 热请求 20.41 s（采样 15.08 s）。普通 BF16 与 WMMA 的 PNG 分别仍匹配各自的旧基准 `4a0c2347…` 和 `93f987d0…`。这次不是双线程读取的默认配置实测，20.41 s 也不是默认注意力成绩。
