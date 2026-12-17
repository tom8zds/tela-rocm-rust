# TPES v0.2 测量工具

独立 Rust 程序负责 Windows 遥测与离线汇总。真实模型仍由 `tela` 在 HIP 上运行。测量规则见 [TPES 规范](../docs/Performance-Evaluation-System.md)。本目录不需要模型、GPU SDK 或 Python 即可做离线分析。

## 构建与采样

在 `benchmarks` 目录构建。在新的私有结果目录里保存日志，示例变量 `$workerPid` 是本轮引擎进程号，不能填 Studio 父进程号。

```powershell
cargo build --release --locked
cargo test --release --locked
$run = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid().ToString()))
.\target\release\tpes.exe watch $workerPid 600 | Set-Content -Encoding utf8 "$run\telemetry.jsonl"
```

`watch` 仅支持 Windows。在独立终端运行，每次采样后等待 250 ms，记录实际时间间隔、Unix 时间和单调时钟。进程结束或指定秒数到期后停止。未支持的计数器、无效样本和首个速率区间为 `null`。系统物理磁盘总读量和缺页读取次数由 PDH 速率乘以实际间隔估算，属于整机观测。`io_read_bytes` 来自进程 I/O 计数，可能含缓存及非磁盘读取。工作集、私有内存和进程专用/共享显存均为 bytes，GPU 数据按 PID 汇总其适配器实例。不要据此单独判定页缓存冷热或显存迁移。

## 视频算力情景

`tpes video-compute [CLOCK_MHZ [EXACT_FRACTION [OTHER_SECONDS]]]` 估算 7900 GRE 在 1312×736、120 帧、32 行文本、CFG 1、25 步下的 WMMA 矩阵时间下限。三个参数默认 2245、1、0。第二项表示整次采样的平均逐键工作量比例，第三项是自行给定的非矩阵耗时。估算不会自动加入加载、解码或稀疏路由成本。见 [计算公式和适用范围](../docs/视频25步性能.md)。

## Comfy Kitchen 五秒探针

在 `tela-hip` 目录设置 `TELA_VIDEO_DIT`（FL2VA INT4）、`TELA_TEXT_ENCODER`（H3 Qwen3-VL 32B INT8 ConvRot）和 `TELA_TOKENIZER`（Qwen 2.5）。在显卡空闲时串行运行，移除 `TELA_BLOCK_TRACE` 和 `TELA_SYNC_BLOCK`。把合并的标准输出与标准错误保存为 UTF-8。第一项核对非整块尾部与原位输出，第二项比较真实首层注意力，第三项比较真实第 0、24、49 层。每次运行仅做诊断，不生成媒体。

```powershell
cargo test --release --locked --lib video_kitchen::tests::kitchen_guarded_tails -- --ignored --exact --nocapture --test-threads=1
cargo test --release --locked --lib video_forward::kitchen_tests::walking_cat_attention -- --ignored --exact --nocapture --test-threads=1 2>&1 | Set-Content -Encoding utf8 "$run\ck-attn.log"
cargo test --release --locked --lib video_forward::kitchen_tests::walking_cat_depths -- --ignored --exact --nocapture --test-threads=1 2>&1 | Set-Content -Encoding utf8 "$run\ck-blocks.log"
```

`tpes video-kitchen PROBE.log` 按 `TPES_CK_ATTN`、`TPES_CK_BLOCK` 和层号分别读取。每一组必须有 BF16 WMMA、CK INT8 和 CK SOL 三条同形状结果。工具从每轮 HIP Event 重新计算中位数、变异系数和相对基线的速度。每次只读一次测试结果，不叠加算子和整块时间。`exact_block_fraction` 表示该层此步逐键计算的块对比例。旧版整块日志此项为空，不能把首层比例当作整片比例。

另用同一环境运行 `video_forward::kitchen_tests::walking_cat_sol_layout`，把日志交给 `tpes video-kitchen`。工具单独读取 `TPES_CK_LAYOUT` 的 20 轮完整注意力耗时。要求 `exact=true` 且核对完整元素数。`speedup_vs_ck_sol` 只比较两种 SOL 布局，其他三路报告仍以 BF16 WMMA 为基线。

同一形状的 `video_forward::kitchen_tests::walking_cat_sol_thresholds` 输出四条 `TPES_CK_TAU`，也交给 `tpes video-kitchen`。`sol_thresholds` 分别列出显式逐键的 SOL、τ=0、0.5、1，验证受保护的 448 行、覆盖率单调性和 20 个有效样本。每个结果同时对比 BF16 WMMA 和全量 SOL；`speedup_vs_sol_all_keys` 的分母是对应候选的中位时间。τ=0 不代表全量，不要用它替代全量对照。

### SOL 查询分组对照（仅诊断）

先运行无权重的原位、混合前后缀与路由保护测试；通过后再在同一行走猫环境运行六组对照。使用空闲显卡串行执行，不启用同步计时或视频实验覆盖。

```powershell
cargo test --release --locked --lib video_kitchen::spatial::spatial_guarded_tails -- --ignored --exact --nocapture --test-threads=1
cargo test --release --locked --lib video_forward::kitchen_tests::walking_cat_sol_spatial -- --ignored --exact --nocapture --test-threads=1 2>&1 | Set-Content -Encoding utf8 "$run\spatial.log"
tpes video-kitchen "$run\spatial.log"
```

`sol_spatial` 要求六条 `TPES_CK_SPATIAL`，固定 `ck-sol-tiled`，τ=0.5、1 分别配原行序（`band=0`）、4 行、8 行分组。5 轮预热后交替测 20 轮，计时包括映射读取、路由、逐键计算与写回，不含建表、上传和校验读回。全量逐键时映射必须完全抵消，稀疏时前 448 行必须与全量 SOL 相同。实读每个头的路由列表，核对顺序、唯一性、边界及保护范围。`video_vs_bf16_wmma` 和 `video_vs_sol_all_keys` 只比较目标视频行。`speedup_vs_raster` 用同阈值原行序的中位数除以候选中位数；`exact_fraction_delta` 与 `video_l2_delta_vs_raster` 分别是逐键比例和相对 BF16 的视频 L2 相对同阈值原行序的差值。只有同时查看三者才能判断分组代价与收益。

### SOL 逐头抽样（仅诊断）

在上述五秒行走猫环境，先验证无权重边界、同分排序、原位输出、保护区和逐头结果。通过后再运行首层真实 QKV 探针，单卡空闲时串行执行，移除追踪、同步和旧的视频实验开关。

```powershell
cargo test --release --locked --lib video_kitchen::heads::pilot_guarded_tails -- --ignored --exact --nocapture --test-threads=1
cargo test --release --locked --lib video_forward::kitchen_tests::walking_cat_sol_heads -- --ignored --exact --nocapture --test-threads=1 2>&1 | Set-Content -Encoding utf8 "$run\heads.log"
tpes video-kitchen "$run\heads.log"
```

`sol_heads` 必须包含四条 `TPES_CK_HEADS`：原行序的 `ck-sol-tiled`，统一 τ=1、统一 τ=0.5、τ=1 加 4 或 8 个全量头。每组预热 5 轮后交替计 20 轮，含 QKV 准备、路由、抽样、选头和最终计算，不含事后校验。GPU 选头使用 `[41,109,177,245,313,381,449,517]` 八个查询块，测试读回两份独立控制组复核分数，所有头的最终 BF16 值须逐位等于对应的全量或稀疏 SOL 基线。前 448 行受保护。

- `exact_block_fraction` 是最终逐键块对比例。`pilot_extra_fraction` 额外计入抽样两遍实际访问的块对，`total_block_fraction` 是两者之和，分母都是 `56 × 553²`。后者描述工作量，而非去重覆盖率。
- `held_out_l2_vs_bf16` 在四组中均剔除相同 512 行，`video_vs_bf16_wmma` 使用全部目标视频行。`held_out_routing_sse_share` 是选中头在未抽样行上占原 τ=1 对全量 SOL 平方误差总和的比例。`best_possible_sse_share` 是事后按相同头数计算的覆盖上限，不参与 GPU 选择。
- `speedup_vs_tau_1` 和 `speedup_vs_tau_0.5` 以各自统一阈值组的中位数除以候选中位数。`held_out_l2_delta_vs_tau_0.5` 为未抽样行相对误差与 τ=0.5 组的差，负值表示降低。结果只适用于该层该步，不外推为成片成绩。

### SOL 逐头阈值分档（仅诊断）

沿用逐头抽样环境和 8 个抽样块。先检查边界、同分排序、原位输出和混合阈值；成功后再运行首层对照，使用同一空闲显卡串行执行。以下诊断不运行后续层、采样更新或媒体输出。

```powershell
cargo test --release --locked --lib video_kitchen::heads::tier_guarded_tails -- --ignored --exact --nocapture --test-threads=1
cargo test --release --locked --lib video_forward::kitchen_tests::walking_cat_sol_tiers -- --ignored --exact --nocapture --test-threads=1 2>&1 | Set-Content -Encoding utf8 "$run\tiers.log"
tpes video-kitchen "$run\tiers.log"
```

`sol_tiers` 单独读取六条 `TPES_CK_TIERS`，不和 `sol_heads` 合并。三组统一阈值为 τ=1、0.5、0，三组候选的 `(budget, zero_heads)` 为 `(12,12)`、`(32,0)`、`(32,12)`。`budget` 是重算路由的头数；其中排名靠前的 `zero_heads` 个头使用 τ=0，其余重算头用 τ=0.5，未选中头保留 τ=1。τ=0 不等同于全量。每个头的输出和逐查询块路由数必须与相应统一阈值控制组一致。计时包含二次路由，`total_block_fraction` 只统计最终逐键和抽样访问的块对，不将路由额外算术折为等价块对。

`held_out_routing_sse` 是未抽样视频行相对全量 SOL 的平方误差总和。TPES 用 `1 − 本组平方误差 / 统一 τ=1 平方误差` 算出 `routing_sse_reduction_vs_tau_1`。混合组的实际降幅不得超过其选中头的原始误差份额 `held_out_routing_sse_share`。报告同时校验排序前缀、抽样开销、路由覆盖的包含关系和误差统计；与统一 τ=0.5 的对照使用 `speedup_vs_tau_0.5` 和 `held_out_l2_delta_vs_tau_0.5`。

### SOL 分层校准块数对照（仅诊断）

沿用上面的行走猫权重和隔离设置，移除 `TELA_BLOCK_TRACE`、`TELA_SYNC_BLOCK` 及视频实验覆盖。在空闲显卡串行运行，首项失败即停止。第二项只沿首步 BF16 WMMA 轨迹推进到最后一层的 QKV，不做 Euler 更新或媒体输出。

```powershell
cargo test --release --locked --lib video_kitchen::heads::smaller_pilot_guarded_tails -- --ignored --exact --nocapture --test-threads=1
cargo test --release --locked --lib video_forward::kitchen_tests::walking_cat_sol_pilot_depths -- --ignored --exact --nocapture --test-threads=1 2>&1 | Set-Content -Encoding utf8 "$run\pilot-depths.log"
tpes video-kitchen "$run\pilot-depths.log"
```

`sol_pilot_depths` 要求第 0、24、49 层共 18 条 `TPES_CK_PILOT_DEPTH`。每层分别轮换统一 τ=1、0.5、0 与 12 / 20 / 24 分档的 2、4、8 块抽样，预热 5 轮后计 20 轮。`sample_blocks` 是固定排除的八块；`active_blocks` 才是实际用于选头的块号，统一控制组为空，短抽样为 `[109,449]`、`[109,245,313,449]`。`pilot_pairs / (56 × 553²)` 必须与报告的额外计算比例一致。计时包含抽样和路由，不含前序层计算、权重上传和离线校验。

`speedup_vs_8` 为同层 8 块中位数除以候选中位数，`held_out_l2_delta_vs_8` 为候选减同层 8 块的留出行相对 L2。`top12_overlap_vs_8` 和 `top32_overlap_vs_8` 分别统计最保守档和全部选中头的集合交集大小，不要求不同抽样选头一致。`speedup_vs_tau_0.5`、`held_out_l2_delta_vs_tau_0.5` 另按同层统一阈值对照。不可跨层累加为成片成绩。

### SOL 逐键读取调度（仅诊断）

在相同的五秒行走猫环境中，移除同步 Trace、`TELA_SYNC_BLOCK` 和视频实验覆盖，空闲 GPU 独占串行执行。先检查无权重边界、原位输出、紧凑 Q 复用、全量与稀疏路由，首错即停。第二项只用首步首层真实 QKV，不做采样更新或生成媒体。

```powershell
cargo test --release --locked --lib video_kitchen::staging::sol_staging_guarded_tails -- --ignored --exact --nocapture --test-threads=1
cargo test --release --locked --lib video_forward::kitchen_tests::walking_cat_sol_staging -- --ignored --exact --nocapture --test-threads=1 2>&1 | Set-Content -Encoding utf8 "$run\sol-staging.log"
tpes video-kitchen "$run\sol-staging.log"
```

`sol_staging` 要求两条 `TPES_CK_STAGING`，分别对应 τ=1 和 0.5。每个阈值包含原分块 SOL、批量读取、跨块预取三组，六组共用同一份输入和独立于输入的输出缓冲。预热前和计时后逐位比较 253,295,616 个 BF16 元素、每个查询的路由数及有效键块列表。5 轮预热、20 轮轮换计时，包含量化、转置、路由与逐键计算，不含读回校验。`batch_speedup` 与 `prefetch_speedup` 按同阈值原版中位数除以各自中位数计算，`*_faster_rounds` 统计候选在同一轮严格快于原版的次数。不要把同一阈值内的逐位一致误解为与 BF16 基线等价。

### SOL 批内任务排序（仅诊断）

沿用五秒行走猫环境，移除 `TELA_BLOCK_TRACE`、`TELA_SYNC_BLOCK` 和视频实验覆盖。空闲 GPU 独占串行执行，先检查稀疏、全量、原位和紧凑工作区的边界，首错即停。第二项仅比较首步第 0 层真实 QKV，不执行采样更新或媒体输出。

```powershell
cargo test --release --locked --lib video_kitchen::staging::sol_dispatch_guarded_tails -- --ignored --exact --nocapture --test-threads=1
cargo test --release --locked --lib video_forward::kitchen_tests::walking_cat_sol_dispatch -- --ignored --exact --nocapture --test-threads=1 2>&1 | Set-Content -Encoding utf8 "$run\sol-dispatch.log"
tpes video-kitchen "$run\sol-dispatch.log"
```

`sol_dispatch` 需要 τ=1 和 0.5 两条 `TPES_CK_DISPATCH`，不混用 `sol_staging` 的读取对照。原版、整头排序和同头每 8 块排序共六组，5 轮预热后交替计时 20 轮。计时包含 GPU 建表，不含读回与 Rust 独立排序校验。`order_exact` 要求每个调度项匹配；`routes_exact` 与 `exact` 分别要求有效路由和 BF16 输出与同阈值原版逐位相同。`*_moved` 为相对原顺序移动的任务数；`*_visits` 必须三者相同并与逐键比例吻合。`*_tail_fraction` 为各批最后四分之一逻辑任务的键块访问量合计除以总访问量，不是实测 GPU 尾部时间。`head_speedup` 和 `group8_speedup` 使用同阈值原版中位数作分子，另报各自 `*_faster_rounds`。

### 稠密 V 布局与 Panels 上传对照

在上面的 FL2VA 行走猫环境下，移除 `TELA_BLOCK_TRACE`、`TELA_SYNC_BLOCK` 和视频实验覆盖，使用空闲 Windows gfx1100 串行执行。任一项数值错误先停止，保留首错。以下是单项诊断，不做采样更新或输出媒体。

```powershell
cargo test --release --locked --lib video_kitchen::tests::kitchen_guarded_tails -- --ignored --exact --nocapture --test-threads=1
cargo test --release --locked --lib video_forward::kitchen_tests::walking_cat_dense_layout -- --ignored --exact --nocapture --test-threads=1 2>&1 | Set-Content -Encoding utf8 "$run\dense-layout.log"
cargo test --release --locked --lib video_forward::kitchen_tests::walking_cat_staged_panels -- --ignored --exact --nocapture --test-threads=1 2>&1 | Set-Content -Encoding utf8 "$run\staged.log"
```

- `kitchen_guarded_tails` 读回稠密和 SOL 两类实际 V 字节，对照每个键、通道、尾部补零、独立和原位输出及保护区。
- `tpes video-kitchen` 的 `dense_layout` 读取 `TPES_CK_DENSE_LAYOUT`，核对 253,295,616 个元素、全量逐键、两种稠密模式名称，重算 5 轮预热后 20 轮的中位数和 CV。`speedup_vs_ck_int8` 只在 `ck-int8` 与 `ck-int8-tiled` 之间比较。
- `staged_panels` 读取 6 条 `TPES_CK_STAGED`。前两层分别验证 BF16 WMMA、CK INT8 和 CK SOL，使用同一层的 Vector 加原布局作为各自基线，比较 Rank4x4、锁页预载 Panels、按需换入 Panels 和 CK 分块 V 组合，每次核对 189,971,712 个 BF16 值。跨层始终沿 BF16 WMMA 轨迹。这里只判定相同算法内的逐位结果，不统计加载时间或跨算法误差。

### 真实输入的 Rank4x4 / PanelsQS 驻留及换入对照

仅用于空闲 Windows gfx1100 隔离测试，沿用 FL2VA INT4、官方 INT8 文本塔和行走猫分词器配置，不设置视频实验覆盖或块跟踪。确认 `activation_edges`、四投影对照和完整块核对已通过后，在 `tela-hip` 下单独运行，首错停止。

```powershell
cargo test --release --locked --lib video_forward::kitchen_tests::panels::walking_cat_panel_transfer -- --ignored --exact --nocapture --test-threads=1 2>&1 | Set-Content -Encoding utf8 "$run\panel-transfer.log"
if ($LASTEXITCODE -ne 0) { throw "panel transfer probe failed" }
tpes video-kitchen "$run\panel-transfer.log"
```

`panel_transfer` 需要同一 `series` 的三条 `TPES_CK_PANEL_TRANSFER`。分别使用 `bf16-wmma`、紧凑 `ck-int8-tiled` 和紧凑 `ck-sol-tiled`。每种注意力内固定 35,337 行、分块 4,096、原位 V，锁页预载 Rank4x4 和 PanelsQS 各两层，另两路每次调用生产换入路径重新装载同一层。第 0 层预热前、最后一轮正式执行后、计时结束后分别核对 189,971,712 个 BF16 值。第 1 层沿各自注意力的已核对输出再验证一次，不计时。SOL 逐键比例仅在独立验证时读回；`fractions` 不证明路由列表逐项一致。不同注意力之间不作逐位比较。

- 每种注意力单独预热 5 轮、正式测 20 轮。四路轮换，正式轮中每路在每个位置各执行 5 次。`resident` 是锁页预载后的驻留路径，`streamed` 每次重新上传。输入复位与同步、输出读回均在计时外。
- `forward_hip_ms` 只计完整块前向；`wall_ms` 是同次调用的主机墙钟，换入时包含权重申请、上传、可选重排、前向、等待与临时权重释放，不含首次模型打开和预载。两项重叠，不能相加。重复访问相同映射不是冷盘读取测试。
- `speedup` 为同口径 Rank4x4 中位数除以 PanelsQS 中位数，`reduction_pct` 为相对耗时降幅。`paired_median_saving_ms` 先按轮次求 Rank4x4 减 PanelsQS，再取中位数；`faster_rounds` 只数严格胜出的轮次。`paired_median_streaming_penalty_ms` 在同一内核下按轮计算换入墙钟减驻留墙钟的中位数，包含前向波动，不是纯传输时间。

### Ref2VA 双参考首步：PanelsQS 与 Rank4x4（仅数值）

只在隔离的空闲 gfx1100 上单独执行。`TELA_VIDEO_DIT` 指向文件名含 `ref2va` 的官方 INT4 底座，另需 `TELA_VIDEO_VAE`、`TELA_TEXT_ENCODER`（官方 INT8）与 `TELA_TOKENIZER`。移除块跟踪、同步、标量覆盖及其他视频实验变量。下列环境变量仅用于该测试进程；不更改安装。使用全新的日志，首错停止。

```powershell
$env:TELA_VIDEO_GEMM = 'panels-qs'
$env:TELA_VIDEO_CHUNK = '4096'
$env:TELA_VIDEO_CK_COMPACT = '1'
$env:TELA_VIDEO_REUSE_V = '1'
$env:TELA_VIDEO_PINNED = '1'
cargo test --release --locked --lib video_forward::kitchen_tests::reference_panels::ref2va_panels_qs -- --ignored --exact --nocapture --test-threads=1 2>&1 | Set-Content -Encoding utf8 "$run\ref-panels.log"
if ($LASTEXITCODE -ne 0) { throw "Ref2VA panel comparison failed" }
tpes video-kitchen "$run\ref-panels.log"
```

`ref_panels` 只接受单条 `TPES_CK_REF_PANELS`，拒绝与 FL2VA 固定 35,337 行报告混算。输入为内存生成的横竖两张色卡（640×384、384×640），无用户素材。使用生产视频 VAE、Qwen 视觉塔和 INT8 文本塔、相同的行走猫提示。480 个视觉标记随分隔符和文字进入前缀；另外 480 行固定 VAE 补丁追加在目标视频之后。联合行数 = `prefix_rows + 414 + 34891 + 480`。用实际 `prefix_rows` 和 `--extra-rows 480` 可在 `video-check` 重现显存规划。

仅在 25 步 6/3 网格的首个时间点比较两个投影内核。每路各预载 2 层、换入 48 层，同用紧凑 `ck-sol-tiled`。比对最终 BF16 隐藏状态、音频和视频 FP32 预测位模式，以及全部 50 层每头每个查询块的逐键计数。保护区必须全量，`mean_exact_block_fraction` 为全部层实际访问块对占比，不保证每个路由键索引相同。测试含诊断读回，不能用于计时；不做 Euler 更新、解码或写盘，也不能用于评价参考图遵循度。

### Ref2VA 双参考首步：仅比较两档 CK 工作区

沿用上一节隔离环境和两张程序色卡，保持 `TELA_VIDEO_GEMM=panels-qs`、`TELA_VIDEO_CHUNK=4096`、原位 V 与锁页预载。只将 `TELA_VIDEO_CK_COMPACT` 设为 `2`。基线在测试内部选择 `1`，使用相同的投影、注意力和条件输入，不需另跑旧的 Rank4x4 对照。

```powershell
$env:TELA_VIDEO_CK_COMPACT = '2'
cargo test --release --locked --lib video_forward::kitchen_tests::reference_panels::ref2va_dual_workspace -- --ignored --exact --nocapture --test-threads=1 2>&1 | Set-Content -Encoding utf8 "$run\ref-dual.log"
if ($LASTEXITCODE -ne 0) { throw "Ref2VA dual workspace comparison failed" }
tpes video-kitchen "$run\ref-dual.log"
```

`ref_dual_workspace` 只接受一条 `TPES_CK_REF_DUAL`。核对 50 层逐键计数和最终隐藏状态、音视频预测位模式；`saved_bytes` 必须同时等于两档的块工作区差、共享区差及 `ceil(rows/64) × 64 × 56 × 128` 字节。`baseline_io_tile` 和 `io_tile` 分别按两档共享区验证。只运行首个时间点，不做 Euler 更新或生成媒体；测试耗时不代表前向速度。

### Ref2VA 双参考首步：仅比较 SOL 临时区复用

沿用双参考隔离环境及程序色卡，保持 PanelsQS、4,096 行分块、原位 V 和锁页预载；仅将 `TELA_VIDEO_CK_COMPACT` 设为 `3`。测试内部选择 `2` 作为基线，不需重跑其他对照。

```powershell
$env:TELA_VIDEO_CK_COMPACT = '3'
cargo test --release --locked --lib video_forward::kitchen_tests::reference_panels::ref2va_sol_live_workspace -- --ignored --exact --nocapture --test-threads=1 2>&1 | Set-Content -Encoding utf8 "$run\ref-live.log"
if ($LASTEXITCODE -ne 0) { throw "Ref2VA SOL workspace comparison failed" }
tpes video-kitchen "$run\ref-live.log"
```

`ref_sol_live_workspace` 只接受单条 `TPES_CK_REF_SOL_LIVE`。基线和候选均使用 `ck-sol-tiled` 与 K/V 双半区。只比较 `kv` 和 `kv-live` 的分段投影、工作区及数值结果。按图文前缀重算 `ceil(rows/64)` 个键块，再向上对齐到 64 的倍数确定池化区；不能将固定 528 行前缀的节省值套用于更长输入。只做首个时间点各一次 50 层前向，不做采样更新、媒体生成或速度推算。

### CK 紧凑工作区对照

`kitchen_guarded_tails` 还检查紧凑模式下写入 Q 的实际 V 字节、尾部保护区、原位与独立输出和 SOL 路由比例。通过后，在同一隔离环境运行下列测试。测试内部切换两种工作区，外部无需设置实验开关。

```powershell
cargo test --release --locked --lib video_forward::kitchen_tests::walking_cat_compact -- --ignored --exact --nocapture --test-threads=1 2>&1 | Set-Content -Encoding utf8 "$run\compact.log"
tpes video-kitchen "$run\compact.log"
```

`compact_workspace` 需要四条 `TPES_CK_COMPACT`。固定 Panels、4,096 行分块及原位 V 复用，先后创建两套工作区，核对实际 HIP 缓冲申请字节数与分配规划。逐位比较嵌入、首块输出和音视频输出投影，并核对 SOL 逐键比例。输出投影直接使用第 0 块结果，未执行其余 49 块、采样更新或媒体生成。`saved_bytes` 只表示块工作区申请量差值，不包括权重、调制、分配器开销和其他进程用量。

### FL2VA 双半区工作区对照

在空闲 gfx1100 上先测无模型边界，再测 FL2VA 行走猫真实首步。沿用官方 INT8 Qwen、qwen25 分词器与 FL2VA INT4，清除块跟踪和视频实验覆盖；测试内部指定 PanelsQS、4,096 行分块和原位 V。独占串行，首错停止，不生成媒体。

```powershell
cargo test --release --locked --lib video_kitchen::dual::dual_guarded_tails -- --ignored --exact --nocapture --test-threads=1
if ($LASTEXITCODE -ne 0) { throw "dual CK guards failed" }
cargo test --release --locked --lib video_forward::kitchen_tests::walking_cat_dual_workspace -- --ignored --exact --nocapture --test-threads=1 2>&1 | Set-Content -Encoding utf8 "$run\dual.log"
if ($LASTEXITCODE -ne 0) { throw "dual CK block comparison failed" }
tpes video-kitchen "$run\dual.log"
```

`dual_guarded_tails` 用 3 头和 18 种行数（包括 35,337）逐字节对照 K、V，检查输出、有效 SOL 路由列表、保护区和少 1 B 的容量拒绝。`dual_workspace` 需要四条 `TPES_CK_DUAL`，分别核对稠密、SOL 的原布局和分块布局。基线已经复用了 Q 存放 V，候选把 K 也放在 Q 内；`saved_bytes` 只计新增节省。核对嵌入、完整首块、两个输出投影和 SOL 全部 30,968 个逐键计数。`baseline_io_tile` 和 `io_tile` 为视频首尾投影分段上限。这里不计时，不与旧 `compact_workspace` 混用基线。

### FL2VA 首块：SOL 预处理临时区复用

在同一空闲 gfx1100 隔离环境，使用 FL2VA INT4、官方 INT8 Qwen、qwen25 分词器，清除跟踪、同步、标量与视频实验覆盖。只测 SOL，内部以双半区为基线，首错停止。

```powershell
cargo test --release --locked --lib video_kitchen::dual::live_guarded_tails -- --ignored --exact --nocapture --test-threads=1
if ($LASTEXITCODE -ne 0) { throw "SOL scratch guards failed" }
cargo test --release --locked --lib video_forward::kitchen_tests::walking_cat_sol_live_workspace -- --ignored --exact --nocapture --test-threads=1 2>&1 | Set-Content -Encoding utf8 "$run\sol-live.log"
if ($LASTEXITCODE -ne 0) { throw "SOL scratch block comparison failed" }
tpes video-kitchen "$run\sol-live.log"
```

`live_guarded_tails` 覆盖 3 头、17 种行数、原位和独立输出，检查 K/V 字节、有效路由列表、BF16 输出与缓冲保护区。`sol_live_workspace` 需要两条 `TPES_CK_SOL_LIVE`（`ck-sol` 和 `ck-sol-tiled`）。两路只改变预处理工作区，保留 K/V 双半区、原位输出、PanelsQS 与 4,096 行分块。比较首步嵌入、首块及借用首块结果做的音视频输出投影，逐个核对 30,968 个路由计数。`saved_bytes` 相对 `kv`，不能和 `dual_workspace` 的 `v` 基线混用。诊断不执行采样更新，不测吞吐。在生成或只读预检中可用 `TELA_VIDEO_CK_COMPACT=3` 显式选择，`2` 回到双半区基线。

## 五秒投影对照

在 `tela-hip` 下设置 FL2VA 的 `TELA_VIDEO_DIT`，空闲 GPU 串行执行。先验证尾块，随后执行下列测量，任一数值检查失败即停止。

```powershell
cargo test --release --locked --lib video_int4::perf::pipeline_edges -- --ignored --exact --nocapture --test-threads=1
cargo test --release --locked --lib video_int4::perf::five_second_rank_profile -- --ignored --exact --nocapture --test-threads=1 2>&1 | Set-Content -Encoding utf8 "$run\rank.log"
cargo test --release --locked --lib video_block::perf::panel_blocks -- --ignored --exact --nocapture --test-threads=1
```

`tpes video-projections RANK.log` 从 4 条 `TPES_VIDEO_PACK` 和 24 条 `TPES_VIDEO_RANK` 重新计算中位数。每个投影按 8 个 4,096 行分块和 1 个 2,569 行尾块加权。只对整层驻留的 25 步情景把单次 GPU 重排成本除以 25。`panel_break_even_calls_vs_rank4x4` 以同样使用 4×4 补偿的未重排内核作为基线，若重排后执行时间没有下降则返回 `null`。只测量 GPU 重排，不包含文件读取与上传。单块时间和投影加权值需要分开报告。若 HIP Event 报零时长，探针记录原始值并按原顺序重测配对的三种内核，不填零或单独挑选某个内核的样本。每组最多重测 5 轮；负数或非有限值直接报错。`rejected_rounds_by_group` 列出各组被舍弃的轮数，旧日志缺失时为 `null`。

### 激活面板对照（仅诊断）

在相同的 `tela-hip` 和 FL2VA INT4 环境中，移除 `TELA_BLOCK_TRACE`、`TELA_SYNC_BLOCK` 等实验覆盖，使用空闲 GPU 串行执行。先验证无权重边界、非零输入偏移及尾部保护区，再测真实第 0 层四投影。首错即停。不做采样更新或输出媒体。

```powershell
cargo test --release --locked --lib video_int4::perf::activation_edges -- --ignored --exact --nocapture --test-threads=1
cargo test --release --locked --lib video_int4::perf::five_second_activation_profile -- --ignored --exact --nocapture --test-threads=1 2>&1 | Set-Content -Encoding utf8 "$run\activation.log"
tpes video-projections "$run\activation.log"
```

`TPES_VIDEO_ACTIVATION` 共 24 条：四项投影 × 4,096 和 2,569 两种行数 × 三个候选。三路共用同一份分组 256 的预排权重及相同合成输入，`Panels` 为基线，`PanelsQ` 只改变激活布局，`PanelsQS` 同时改变激活与缩放布局。预热 5 轮、轮换测量 20 轮，首次预热及最后一轮在计时外按逻辑位置核对激活字节、缩放位模式、低秩补偿和完整 BF16 输出。`video-projections` 会拒绝混入旧 `TPES_VIDEO_RANK` 或 `TPES_VIDEO_PACK` 的日志。

`projection_ms` 为各投影完整调用中位数按 8 个整块和 1 个尾块加权之和，含量化及补偿，不含共用的权重上传或预排。`prepare_delta_ms`、`gemm_up_delta_ms` 为候选减基线，`saving_ms_vs_panels` 则是基线减候选的总投影耗时。各阶段单独取中位数，不能直接相加代替总耗时。仅在逐位验证通过且有明显收益后，才用 `video_block::perf::activation_blocks` 对照 35,337 行 BF16 WMMA 完整块（`TPES_VIDEO_RUNS=20`），不将投影加权结果当作完整生成成绩。

## 视频分块归一化对照（仅诊断）

在 `tela-hip` 下使用空闲 gfx1100 串行执行，移除 `TELA_BLOCK_TRACE`、`TELA_SYNC_BLOCK`、标量和视频实验覆盖。先跑无模型的边界与独立计时；首错停止。第二项仅在第一项通过后运行，使用 FL2VA INT4、官方 INT8 Qwen、qwen25 分词器。两项分开保存 UTF-8 日志，不生成媒体。

```powershell
cargo test --release --locked --lib dev_block::tiled::norm_tests::video_norm_edges -- --ignored --exact --nocapture --test-threads=1 2>&1 | Set-Content -Encoding utf8 "$run\norm-tiles.log"
if ($LASTEXITCODE -ne 0) { throw "video norm edge comparison failed" }
tpes video-norm "$run\norm-tiles.log"
if ($LASTEXITCODE -ne 0) { throw "invalid norm tile log" }
cargo test --release --locked --lib video_forward::kitchen_tests::norm::walking_cat_norm -- --ignored --exact --nocapture --test-threads=1 2>&1 | Set-Content -Encoding utf8 "$run\norm-block.log"
if ($LASTEXITCODE -ne 0) { throw "video norm block comparison failed" }
tpes video-norm "$run\norm-block.log"
```

- `TPES_VIDEO_NORM_TILE` 需要同批次的 4,096 和 2,569 行两条记录。使用固定合成数据、非零输入偏移和四种调制槽，对比 Copy、Direct、Cached、Fused。检查 11 种行数的两次归一化输出、残差隐藏状态、输入分支和保护区。HIP Event 覆盖两次归一化和一次注意力残差更新，不含投影及注意力。`estimated_norm_ms` 按 8 个整块加 1 个尾块的中位数加权，只是这些操作的估计，不代表整块耗时。
- `TPES_CK_NORM_BLOCK` 单独测量真实行走猫首步第 0 层完整驻留块，使用 4,096 行分块、PanelsQS、原位 V、`ck-sol-tiled` 和 `kv-live`。计时前后核对全部 30,968 个路由计数，并在这两轮及最后一轮正式运行后核对 189,971,712 个 BF16 元素。读回、复位输入、条件编码和模型上传不计入 `hip_ms`。不把整块和分项时间相加。
- 两项均预热 5 轮、轮换计时 20 轮，每种方法在每个位置出现 5 次。`reduction_pct` 由两路中位数计算；`paired_median_saving_ms` 先求同轮 Copy 减候选，再取中位数；`faster_rounds` 只数严格快于 Copy 的轮次。`video-norm` 拒绝分块和整块混合日志。

## 视频 QKV 拆分与 RoPE 对照

在 `tela-hip` 下使用空闲 gfx1100 串行验证，移除 `TELA_BLOCK_TRACE`、`TELA_SYNC_BLOCK`、标量和视频实验覆盖。先跑无需模型的边界与完整序列算子测量。仅在第一项及其报告通过后，使用原 FL2VA INT4、官方 INT8 Qwen 和 qwen25 分词器运行真实输入测试。首错停止，日志分别保存，不做采样更新或输出媒体。

```powershell
cargo test --release --locked --lib dev_block::tiled::rope_tests::video_rope_edges -- --ignored --exact --nocapture --test-threads=1 2>&1 | Set-Content -Encoding utf8 "$run\rope.log"
if ($LASTEXITCODE -ne 0) { throw "video QKV comparison failed" }
tpes video-rope "$run\rope.log"
if ($LASTEXITCODE -ne 0) { throw "invalid split/RoPE log" }
cargo test --release --locked --lib video_forward::kitchen_tests::norm::walking_cat_split_rope -- --ignored --exact --nocapture --test-threads=1 2>&1 | Set-Content -Encoding utf8 "$run\rope-block.log"
if ($LASTEXITCODE -ne 0) { throw "video split/RoPE block comparison failed" }
tpes video-rope "$run\rope-block.log"
```

- `TPES_VIDEO_ROPE` 比较 Split、Block、Wave、Wave4。检查 13 种行数、非零角度和输出偏移、零头输入、保护区和少一字节的缓冲。只有 35,337 行做正式计时，合成 BF16 投影输入已驻留。基线为 9 次分块拆分后全序列 Q、K 各一次归一化与 RoPE；候选为 9 次分块融合。每次 HIP Event 都覆盖整段序列，不需分块加权。计时前及末轮计时后逐位核对 Q、K、V，各 253,295,616 个 BF16 值。
- `TPES_CK_ROPE_BLOCK` 只计真实行走猫首步第 0 层完整驻留块。固定 Copy、PanelsQS、4,096 行、`ck-sol-tiled`、`kv-live` 与原位 V。先截取注意力前的真实 Q、K、V 做全量逐位对照，再在计时前后核对 SOL 的 30,968 个路由计数和整块 189,971,712 个 BF16 输出，另验末轮正式输出。预处理读回、条件编码和输入复位均在计时外。
- 两项均预热 5 轮、交替计时 20 轮，每个位置各占 5 次。`hip_ms` 中各候选的 `paired_median_saving_ms` 为同轮 Split 减候选的中位数，`faster_rounds` 只数严格胜出。算子与整块覆盖范围重叠，分别报告。工具会拒绝混合日志、缺样和改变归一化基线的记录。

## LightX2V 精确分支与首块延迟

在空闲 gfx1100 上串行运行。第一项只用稠密合成数值。第二项使用 `TELA_VIDEO_DIT` 指向 FL2VA INT4，`TELA_VIDEO_LORA` 指向 LightX2V v1.0 八步 BF16，`TELA_TEXT_ENCODER` 指向原始 INT8 ConvRot，`TELA_TOKENIZER` 指向 Qwen 2.5 分词器。移除块同步和跟踪开关。下列测试仅用首个时间点的第 0 层，不生成媒体。

```powershell
cargo test --release --locked --lib video_lora::tests::lightx2v_vector_edges -- --ignored --exact --nocapture --test-threads=1
if ($LASTEXITCODE -ne 0) { throw "LightX2V vector mismatch" }
cargo test --release --locked --lib video_forward::kitchen_tests::lightx::lightx2v_block_cost -- --ignored --exact --nocapture --test-threads=1 2>&1 | Set-Content -Encoding utf8 "$run\lightx.log"
if ($LASTEXITCODE -ne 0) { throw "LightX2V block comparison failed" }
tpes video-lightx "$run\lightx.log"
```

`Ordered`、`Vector64`、`Vector128` 保持相同的 K 累加顺序，逐位比较输出及路由计数。`Off` 只停用四个 DiT 投影分支，保留 Turbo 文本精炼结果。每路预热 5 轮，平衡轮换 20 轮。`paired_median_saving_ms` 是同轮 Ordered 减候选，`faster_rounds` 是候选严格胜出的轮次。`paired_median_vs_off_ms` 是同轮当前实现减 Off，包含分支改变 Q、K 导致的 SOL 路由成本变化。`sol_fraction` 与 `off_sol_fraction` 分列实际访问比例。所有时间仅覆盖驻留首块，不能直接计为分支算子时间或完整生成成绩。

### 逐层配对与包含换入的墙钟

`lightx2v_paired_layers` 使用相同模型文件和输入。每层上传一次底座及 LoRA，两路共用同一份输入、权重和工作区。第 0 层两路各预热一次，之后偶数层先跑 Ordered + Split，奇数层先跑 Vector128 + Wave。每层各取一个 HIP Event，完成两路后在计时外比对整块 BF16 输出，再沿相同轨迹进入下一层。`tpes video-lightx` 必须收到两组各 50 个有限正值，拒绝将首块重复计时和逐层记录混合。报告分别列出总和、两个执行顺序的节省，以及候选更快的层数。每层只有一个样本，不能用跨层 CV 表示同一层的重复性。

```powershell
cargo test --release --locked --lib video_forward::kitchen_tests::lightx::lightx2v_paired_layers -- --ignored --exact --nocapture --test-threads=1 2>&1 | Set-Content -Encoding utf8 "$run\lightx-layers.log"
if ($LASTEXITCODE -ne 0) { throw "LightX2V layer comparison failed" }
tpes video-lightx "$run\lightx-layers.log"
```

`lightx2v_combined_sigma` 另测生产换入路径。设置 `TELA_VIDEO_GEMM=panels-qs`、`TELA_VIDEO_LORA_GEMM=vector128`、`TELA_VIDEO_ROPE=wave`、`TELA_VIDEO_CHUNK=4096`、`TELA_VIDEO_REUSE_V=1`、`TELA_VIDEO_PINNED=1`、`TELA_VIDEO_CK_COMPACT=3`，其余沿用相同隔离环境。两路均使用 `ck-sol-tiled`，预载 2 层，按需换入 48 层；测量从输入嵌入到最终音视频预测同步完成的墙钟。基线先运行，不能分离磁盘与文件缓存影响。两种测试均只计算第一个时间点，均不执行 Euler 更新或生成媒体。

### Turbo 文本条件缓存

使用上述 FL2VA、LightX2V、INT8 文本塔和分词器，在 `tela-hip` 下执行 `cargo test --release --locked --bin tela engine::video::tests::lightx_prompt_cache_replay -- --ignored --exact --nocapture --test-threads=1`。该测试使用独立临时目录、同一 32 token 文本和两份全新的零预算主机缓存，只做一次完整编码再从磁盘读取，退出清理测试目录。`TPES_LIGHTX_CONDITION` 的 `miss_ms` 和 `hit_ms` 覆盖缓存键、读取校验及所需的编码和写入，排除初始分词、适配器映射、采样、解码和媒体写入。读取字节数只统计文本塔 350 个投影，不含精炼器和文件系统缓存状态。`engine::prompt_cache::tests::lightx2v_cache_identity` 另用真实精炼器文件和合成输出验证强度与命名空间隔离，无需 GPU。

### 外部分支按层传输

`video_preload::tests::adapter_slot_inventory` 只需设置 `TELA_VIDEO_LORA`。主机读取线程将真实适配器的全部 50 层复制到两个可复用的槽，再按原张量键逐字节比较。底座使用一字节层号代替，不调用 HIP。

在空闲 gfx1100 上设置 `TELA_VIDEO_DIT` 为 FL2VA INT4、`TELA_VIDEO_LORA` 为 LightX2V v1.0，移除块跟踪和同步覆盖。下列测试只上传前两层并以相同的 80 行合成输入验证输出。`on_demand` 走按需换入，`preload` 走锁页预载。每组各预热两轮，AB/BA 交替十轮。墙钟包含分配、文件读取、上传及完成同步，排除旧权重释放和输出计算。两层总 H2D 字节相同，合并路径应少 14 次调用。两层预载会受到锁页分配固定成本影响，不外推到全部层。

```powershell
cargo test --release --locked --lib video_forward::kitchen_tests::lightx::lightx2v_transfer -- --ignored --exact --nocapture --test-threads=1 2>&1 | Set-Content -Encoding utf8 "$run\transfer.log"
if ($LASTEXITCODE -ne 0) { throw "LightX2V upload comparison failed" }
tpes video-lightx "$run\transfer.log"
```

### Pika Flex 六步验证

以下命令在 `tela-hip` 下执行。文件检查需要 `TELA_VIDEO_DIT` 指向 Ref2VA INT4，`TELA_VIDEO_LORA` 指向 `pika_h3_flex_ref2va_v1_bf16.safetensors`。第二项是无模型的 6 次合成更新，覆盖两种长度的音视频、单字节不足、末步还原和非有限值。第三项另需原始 `TELA_TEXT_ENCODER`、`TELA_TOKENIZER`、`TELA_VIDEO_VAE`。它在 128×128 五帧形状上使用两张程序色卡，只做首个时间点的两路 50 层预测，逐位对照 Ordered + Split 与 Vector128 + Wave。均不输出媒体。

```powershell
cargo test --release --locked --lib video_lora::tests::pika_inventory -- --ignored --exact --nocapture --test-threads=1
if ($LASTEXITCODE -ne 0) { throw "Pika inventory failed" }
cargo test --release --locked --lib video_forward::pika::tests::pika_lcm_replay -- --ignored --exact --nocapture --test-threads=1
if ($LASTEXITCODE -ne 0) { throw "Pika LCM comparison failed" }
cargo test --release --locked --lib video_forward::kitchen_tests::reference_panels::pika_first_sigma -- --ignored --exact --nocapture --test-threads=1
```

## 视频日志

新画像使用 `ck_packing=separate|v|kv|kv-live` 区分实际布局，只有 `ck-sol` 和 `ck-sol-tiled` 可以报告 `kv-live`。TPES 核对该字段和 `ck_compact`、注意力是否一致；缺失新字段的旧记录原样保留，不推测布局。

设置 `TELA_VIDEO_PROFILE=1`，移除 `TELA_BLOCK_TRACE`，把标准输出保存为 UTF-8 日志。在本目录执行 `cargo run --release --locked -- video RENDER.log`。程序读取 `TELA_VIDEO_PROFILE_V1`，按条列出首步、后续步骤的中位数和变异系数、各阶段耗时、权重缓存命中和实际行数。`sampling_mode` 分开记录以下任务。

| 采样模式 | 采样更新 | CFG 1 完整前向 | 验收范围 |
|---|---:|---:|---|
| `base-25` | 25 | 25 | 无适配器，无步间复用，兼容旧日志 |
| `tea-25` | 25 | 15–25 | 保留实际阈值和从 1 起算的复用步号，零命中也单列 |
| `taylor-25` | 25 | 15–25 | 双历史预测，记录阈值、系数和每个预测步号 |
| `czx-fl2va-15` | 15 | 15 | 无适配器，检查完整渐进曲线、12/3 和 CFG 1 |
| `lightx2v-fl2va-8-fast` | 8 | 8 | `lightx-fast` 专用。核对 WMMA 分支、按层传输、PanelsQS、Wave、SOL 及视频 VAE 策略 |
| `czx-fl2va-15-fast` | 15 | 15 | 原版 CZX 时间表，长序列先稠密 3 步再 SOL 12 步，无外部适配器 |
| `pika-flex-ref2va-6-fast` | 6 | 6 | 原版 Pika v1 时间表和参考条件，长序列先稠密 2 步再 SOL 4 步 |
| `pika-flex-ref2va-6` | 6 | 6 | 检查 Ref2VA 参考行、v1 BF16 文件、LCM 固定节点、5 对噪声、12/3、CFG 1、独立提示缓存和步间缓存关闭 |
| `lightx2v-fl2va-8` | 8 | 8 | 检查已知 v1.0 文件、强度、分支字节数、FL2VA 工作流、提示缓存隔离、偏移 6/3、CFG 1 和关闭步间缓存 |

水杯短测（空闲 gfx1100、隔离 release）：先运行 `video_int4::perf::compact_projection_pair`，只需 `TELA_VIDEO_DIT`，权重为 FL2VA INT4。通过后可运行 `video_forward::kitchen_tests::lightx::glass_block_pair`，另需 `TELA_GLASS_PROMPT` 指向私有原文件、`TELA_VIDEO_LORA` 指向无 768p 的 LightX2V v1.0、`TELA_TEXT_ENCODER` 和 `TELA_TOKENIZER`。用 `cargo test --release --locked --lib 测试全名 -- --ignored --exact --nocapture --test-threads=1`，确认只命中一项，移除 `TELA_BLOCK_TRACE`、`TELA_SYNC_BLOCK`、`TELA_VIDEO_GPU_EVENTS`。测试自行控制事件，一次只计算首层，不输出视频、提示词或路径。`TPES_GLASS_BLOCK` 的四列分别为原版、局部同步、局部同步加紧凑主投影、局部同步加细粒度事件；最后一列不是推理路线。

水杯尾层测试同样使用上述私有夹具，仅限空闲 16 GiB gfx1100。`video_forward::kitchen_tests::lightx::glass_tail_residency` 计算实际 47 层预载后的余量，低于门槛时不尝试全驻留，`promoted=false` 不能报为已通过全驻留。`video_forward::kitchen_tests::lightx::glass_pressure_ladder` 在 48/46/42/3 个活跃权重块下，各轮换三次固定首层、固定末层、新换入末层，输出 `TPES_GLASS_PRESSURE`。同层始终使用相同初始嵌入，非真实 50 层轨迹。每档分别复核 `live_bytes`、目标测试进程专用和共享显存及 `wall_ms`，装载用时另列；不同档位按降序运行，不能排除时钟漂移或先前分配位置影响。

在相同私有夹具下，`video_forward::kitchen_tests::lightx::glass_stream_slot_pair` 用早分配复用槽与晚分配临时槽比较相同尾层，要求每次覆盖 0 次设备申请、两路传输字节数相同、同层输出摘要相同。`video_forward::kitchen_tests::lightx::glass_first_sigma_pressure_pair` 在 Windows 16 GiB gfx1100 固定比较 47 层常驻与 41 层常驻加换入槽。每路一次真实正向，未做采样更新，分别报告 `preload_ms` 和 `predict_ms`。比较后者，用 `TPES_GLASS_SIGMA_EXACT` 确认全部三项输出通过。后测方案的预载可能命中文件缓存。见[水杯首时间点对照](../docs/H3视频生成.md#水杯首时间点-50-层完整正向与换入槽)。

完整生成画像若 `stream_slot=true`，`resident_limit` 仅计长期常驻层数，`preloaded` 含复用槽的首次装入。八步 41 层常驻时预期预载 42 层，命中 `42 + 41 × 7 = 329`、换入 `8 + 9 × 7 = 71`。若锁页预载不可用，初始只有复用槽，首次前向会另行装载常驻层。旧格式没有该字段，仍按原校验处理。

新增 `video_forward::kitchen_tests::staged::glass_czx_fast_blocks` 和 `video_forward::kitchen_tests::staged::glass_pika_fast_blocks`。两项沿用水杯原文件、`435040828`、1312×736 和 120→124 帧。前者使用 FL2VA，不设 LoRA；后者使用 Ref2VA、Pika v1 和 `TELA_VIDEO_VAE`，由固定双测试图产生参考条件。两项均校验稠密→稀疏→稠密切换，在同一内核下对照新装与复用的全量输出和逐键块计数，覆盖复用槽零新增分配。测试重置输入，不产生视频或完整轨迹。Pika 测试图不能代替正式跨卡所需的同一参考素材。`3fc1f6b` 在 RX 7900 GRE 上各通过三对，见[切换检查与 Pika 双参考记录](../docs/H3视频生成.md#czx-与-pika-的切换检查)。

新日志会列出 `slot_policy`、`free_at_plan_bytes`、逐步 `step_hits`、`step_loads` 与 `step_attention`。`attention` 为路线选用的主注意力，实际执行按逐步字段核实。`early_reuse` 表示启用了提前分配的换入槽，`fully_resident` 表示能全部驻留。新快速版的 `fast_preset` 与 `dense_warmup_steps` 必须和实际配方、行数匹配。TPES 用 `dense_step_ms`、`sol_step_ms` 分栏统计，未执行的部分为 `null`，旧 LightX2V 快速版仍按全 SOL 处理。视频进度栏速度和 ETA 仅按已完成的步计时估算，不含预载或后续解码。

普通 `TELA_VIDEO_PROFILE=1` 只开主机画像。额外设置 `TELA_VIDEO_GPU_EVENTS=1` 并移除 `TELA_BLOCK_TRACE`、`TELA_SYNC_BLOCK` 才采集 `sampled_gpu_layers`（正向第 0、24、49 层）。`gpu_event_capture=true` 表示确实插入了事件，可能影响生成时间。即使各项在整层区间内，也不保证归因准确；`gpu_sampling_status=nested_diagnostic_only` 的均值只列入 `gpu_event_diagnostics`（毫秒/层），不用来推算内核净耗时。无有效区间时为 `no_valid_intervals`。每层的 `base_ms` 含量化、低秩补偿和四个主投影，`lora_ms` 仅计外部适配器，`attention_ms` 包含注意力准备和执行。权重换入、RoPE 和其余算子不包含在三项内。各区间已计入 `step_ms`。`vae_setup_ms` 和 `vae_tiles_ms` 也已计入 `video_decode_and_mux_ms`。不把抽样结果外推为全模型耗时。每个抽样步的 `layer_ms` 分别覆盖三层，子区间之和须落在各自整层内，三层总和须落在该步内。旧格式缺少整层计时的报告保留原始数据，标注 `unverified_legacy_intervals`，不计算分项均值。

仅减到 6 步或 8 步的普通底座日志会被拒绝。`actual_nfe` 是完整前向次数，双分支 CFG 每个完整步计算两次。`block_hits + block_loads` 必须等于 `50 × actual_nfe`，原生 25 步 CFG 1 为 1,250 次，LightX2V 为 400 次，Pika 为 300 次。`avoided_block_calls` 仅统计同一配方内因步间复用省去的块调用。`sampling_including_preload_ms` 已包含 `preload_ms`。`sampling_excluding_preload_ms` 只扣除显式预载，逐层换入仍计入该步。任务记录还需附引擎版本、模型、提示词、素材顺序、文件缓存状态、解码帧哈希和目视评价。参见 [25 步视频对照](../docs/视频25步性能.md)。

## 水杯落地跨卡配对

后续各路线使用原水杯落地任务的提示词和 1312×736 画面，固定 5 秒、24 fps、种子 435040828、CFG 1、生成声音、CRF 16、yuv420p，无超分。`amd_preset` 单列声明的 ROCm 实现，预设冲突或种子不一致时拒绝配对。448 秒记录为不同种子，单列在引擎文档。原任务的 `.meta.json` 作为私有输入保留在测试机，不提交提示词和素材。新旧 AMD 实现可分别与同一条、同配方的 4060 记录比较。只读命令如下，最后两个参数是两端已核实的墙钟秒数。

```powershell
.\target\release\tpes.exe video-pair $originalGlassMeta $amdMeta $rtx4060Meta $amdWallSeconds $rtx4060WallSeconds
```

`video-pair` 读取两版 Studio 的视频元数据。第一份文件必须是原始 LightX2V 水杯任务，调用方负责确认该文件来源。工具逐字比对 `prompt`，核对实际底座、LoRA、采样节点、偏移、缓存、输入和输出规格，不输出原文或文件路径。报告分列实际声明的帧数（AMD 120、原版可能 124）和传入时间，不能替代 FFprobe 实读或确认排队耗时。不同后端注意力仍需在报告中标明。缺少有效配置时不生成比值。完整的 CZX 节点、缓存阈值、Taylor 系数需要由实际执行记录确认。多参考 Pika 使用 `keep_raw_prompt=true`，在本地元数据副本的 `reference_sha256` 保存各参考文件按输入顺序的 SHA-256，缺失或顺序不符时拒绝比较。

### 双端提交前核对

每试一条路线，同时检查两卡是否空闲、模型是否匹配及能否提交同一配方。按路线分别记录实际提交、生成完成、不可提交三种状态。不要把某条路线的时间借给另一条。计时分别列出进程或任务边界、是否排队和实际帧数。

[CZX 水杯模板](workloads/glass-czx15.json) 只含公开参数。按目标端把 `common` 和 `rocm` 或 `cuda` 合并为一份 `VideoGenReq`，在测试机本地填入原提示。两端使用 `steps=0` 和显式 16 个 `knots`。原版采用内置 CZX 的 Spark 参数，保留水杯的 0.98 MP、5 秒和固定种子。已离线核对两个 Studio 的命令预览。模板不含私有原文，不自动提交。原版 0.4.11 仅用 MCP 时缺少 `knots`，不能将模板直接传给 `submit_video`，须有可用的原版网页或标准生成接口。

Pika v1 在原版 Studio 0.4.11 MCP 用 `steps=0` 触发固定的六步 LCM 节点；`steps=6` 会生成普通 `--steps 6`。多参考模式须先检查原提示是否会被自动补写，核对图片顺序、尺寸、种子及实际结果。若只有 MCP 请求记录和成片，单列为同请求对照，保留 `video-pair` 对原始元数据、原文和有序摘要的严格要求。不得改写原始记录来补齐缺失字段。

## 离线汇总

```powershell
.\target\release\tpes.exe report "$run\requests.jsonl" | Set-Content -Encoding utf8 "$run\report.json"
.\target\release\tpes.exe attention "$run\attention.log" | Set-Content -Encoding utf8 "$run\exponents.json"
```

- `report` 每行读一个完整 `TELA_STUDIO_V1` 终端记录或 JSON 对象。CLI 取 stdout 的 `TELA_IMAGE_PROFILE_V1 ` 后的 JSON 放入 `image_profile`。不要混入其他日志。每行带唯一 `run_id` 或 `id`。显式失败、同步 Trace、重复 ID、阶段合计超出截断误差、行数或访问数不守恒会使分析失败。原始失败记录另存。缺失的旧版可选计数保持 `null`。
- 要聚合样本，在外层填写 `series`、`git_commit`、`cache_mode`、`entrypoint`、`fixture_id`。同一个 `fixture_id` 表示除分辨率外输入完全固定，包括模型、提示、种子、参考图、预览和预算，使用本地匿名标识。工具另检查内核、条件行数、实际参考尺寸、模型评估次数等。缺少分组信息时只做逐条分析。
- 同组四档 512²、1024²、1088×1920、1536×2720 每档至少三条，潜变量非有限数均为零，才拟合采样中位数 `T_ms = aN² + bN + c`。`N` 是 `layout.joint_rows`。驻留、旁路或来源加载变化时只返回 `mixed_residency_descriptive_only`。四点拟合只剩一个残差自由度，不能据此认定某个算子占比。
- `other_than_three_ms` 逐条扣除文本编码、预加载、采样，包含已测 VAE 等其他阶段。`non_sampling_ms` 只扣除采样。`unaccounted_wall_ms` 扣除所有顶层阶段，主要反映计时截断。三个指标含义不同。`one_fixed_bypass_per_step` 需要每步块号和零降级证据，旧日志缺项时为 `null`。

## 独立 Attention 和 Block 测量

在 `tela-hip` 中运行。先从本轮真实图像的 `layout.joint_rows` 填入 `$actualRows`，可用逗号分隔多个实测行数。不要使用补齐行数。测试不会读取用户图像。

```powershell
Remove-Item Env:TELA_BLOCK_TRACE,Env:TELA_SYNC_BLOCK -ErrorAction SilentlyContinue
$env:TPES_ROWS = $actualRows -join ','
cargo test --release --locked --lib attention_probe::actual_image_rows -- --ignored --exact --nocapture --test-threads=1 2>&1 | Tee-Object "$run\attention.log"
```

`TPES_ATTN_V02` 使用固定合成 Q/K/V、56 头、每头 128 维。四条生产路径轮换，预热 5 次，HIP Event 采样 20 次。分别记录准备、纯注意力、总时间和所需工作区，INT8 准备包括统计、量化与打包，WMMA 准备为 V 转置。与普通 BF16 比较相对 L2、最大绝对误差及 NaN/Inf。`attention` 每个模式、行数读取一条成功结果，计算相邻点 `log(t₂/t₁)/log(N₂/N₁)`，使用纯注意力中位数。独立算子结果不能替代真实参考图的画质验收。

单独进程执行真实图像 `TELA_BLOCK_TRACE=1`。`TPES_BLOCK_V02` 中主机各阶段为同步墙钟，`projection_ms_per_block` 是四个完整 Linear 之和，已含旋转和量化。`nested_device_ms_per_block` 是 HIP Event 测得的内部区间，不能重复求和。纯 GEMM、关键路径和硬件峰值利用率仍需独立证据。正式运行移除两种 Trace 环境变量，`TELA_IMAGE_PROFILE=1` 可取得 `tpes_v02.dept_tops` 和 `sweep.bypass_step_block`。

## 真实图像 A/B、PNG 对照与纯矩阵

`tpes ab-real CONFIG NEW_DIR` 是 4.18 MP 样本专用 CLI 运行器。`CONFIG` 是私有 UTF-8 JSON，包含 `exe`（已编译的引擎）、`git_commit`（完整 40 位 SHA）、`fixture_id`（匿名输入标识）、`baseline_png_sha256`（已验收 BF16 成片 SHA-256）、`args`（不含 `render`、输出和 Attention 的原始参数字符串数组），以及可选的 `compensated: true`。固定 `--size 1536x2720`、`--ref`、`--seed`、`--prompt`、`--steps 6`、`--sampler euler`、`--preview on`、`--vram-budget 12gb`。提示词推荐用本地 `@文件`，分词器由 `TELA_TOKENIZER` 或 `--tokenizer` 指定。`NEW_DIR` 必须不存在，且须位于私有目录。

每次启动新引擎进程，显式启用画像并移除两个 Trace 开关。三轮轮换各 Attention 模式，按请求分开保存 stdout 和 stderr。核对执行文件哈希、4,226 实际行、192×320 参考输入、6 步与 300 次调度、激活内核、非有限值、传输和分段、缓存恒等式、同模式同种子 PNG 哈希。缺失或冲突立即停止，已完成的请求保存在 `requests.jsonl`。所有样本标 CX。新运行器的模拟协议回放不计入设备实测。

`tpes quality BASE.png CANDIDATE.png` 对同尺寸引擎 RGB8 PNG 计算解码 RGB 哈希、变化像素数、最大通道差、PSNR 与 8×8 不重叠窗口的 BT.601 亮度 SSIM（总体方差，边缘保留部分窗口）。完全一致时 `psnr_infinite=true` 且 `psnr_db=null`。SSIM 不与其他窗口或权重实现直接比较，不代替参考一致性和人工评审。

在 `tela-hip` 目录设置 `TPES_ROWS`（如实测的 4226），执行 `cargo test --release --locked --lib dev_block::image_gemm::tests::actual_projection_rows -- --ignored --exact --nocapture --test-threads=1`。`TPES_GEMM_V02` 在相同形状和合成 INT8 输入下给出纯 Pipeline INT32 矩阵与融合缩放的 BF16 输出路径，前者计时不含 epilogue。仅统计实际 M 的有效 TOPS，另记 Pipeline 补齐行数。两条路径均不含解包、旋转和量化。每个形状核对 BF16 输出逐位相同和尾部保护区；该测试不启动推理任务。

## 真实任务预加载对照

`tpes ab-real` 在同一配置中设置 `"compare":"preload"` 时固定 `bf16-wmma`，`baseline_png_sha256` 必须换成同一素材已验收的 WMMA PNG 完整哈希。不要设置 `compensated`。保持原来的 4,226 行、单参考、预览和 12 GiB 预算。每轮都新开进程，三轮轮换 `TELA_DIT_READ=original/ordered/parallel`，固定 `TELA_QWEN_READ=parallel`、`TELA_IMAGE_PRELOAD_AHEAD=0`。不能与用户验收并行。预加载主机命中、读取器回退、实际内核、驻留数量、H2D 字节、潜变量或 PNG 不符均停止。只有正式运行的结果才可作为速度证据。

- `preload_projection_mib_s` 沿用原进度条分子，即已构建块的四个主投影权重字节，除以画像的预载墙钟。包含调度、分配、缩放、暂存和上传。计时起点与进度条略有差别。全热时为 `null`。
- `weights.preload_read_bytes` 是本阶段显式文件读取字节。`original` 仅有主权重，另从映射取辅助张量。新读取器在来源未命中时连同辅助张量读取。两种计数都可能包含页缓存命中。`preload_reader_us` 是所有工作线程读文件时间之和，可与上传重叠。`preload_source_wait_us` 只统计渲染线程的等待。
- `preload_transfers` 记录显式 H2D 字节和显存分配、锁页缓冲创建、主机暂存、HIP 复制调用的主机时间。这些子项已包含在 `preload_upload_us`。复制调用可含排队或缺页，不能当作 PCIe 有效带宽。旧画像没有这些字段，报告保留 `null`。
- 真实文件只读对照在 `tela-hip` 中执行 `cargo test --release --locked --bin tela real_dit_file_parity -- --ignored --nocapture --test-threads=1`。只在正式冷读测试结束后执行，避免提前预热文件缓存。

## 单参考编辑：区分目标修改、构图保留和文字问题

`tpes edits REVIEWS.jsonl` 只读已有请求画像，不启动模型。每行使用新的 `TELA_IMAGE_PROFILE=1` 结果（`image_profile` 或 `stats.image_profile`），附 `run_id`、`fixture_id`、`seed_id`、`git_commit`、`entrypoint`、`cache_mode`、`png_sha256`、`review`。`review` 需要三项独立人工布尔判断：`requested_change`、`structure_preserved`、`text_leak`。仅在指定修改完成、构图保留且没有文字渗漏时为 `pass`。远端完成目视判定，本工具不根据像素差替代人工审核。

`fixture_id` 固定素材、提示、模型、预算和其他执行参数，`seed_id` 为同一种子的匿名代号，均由操作者在私有记录中维护。支持同构建、同入口、六步 Euler、50 层、无画布单参考的对照。只输出种子、输出尺寸、缓存模式或实际参考尺寸中恰好改变一项的配对。对每对检查精炼后的图文状态、加入噪声的参考潜变量、输出潜变量及 PNG 哈希。`controlled_inputs=false` 表示不符合对照前提，不能用作因果证据：换种子可改变参考噪声；换参考尺寸应改变两项输入；只换输出尺寸或缓存状态时两项输入必须都相同。工具不能验证手填标识的真实性。报告不含提示词、原始种子或路径；原始画像含可关联的输入摘要，按私有数据保存。旧画像缺少必要摘要时不能用于此命令，仍支持 `tpes report`。

## 传输和预载的独立测量

在 `tela-hip` 目录、目标 GPU 空闲时串行执行。`bw-test` 的六项均使用预分配、已写入的缓冲，5 次预热、20 次轮换，第一次和最后一次做全量检查。默认 256 MiB，可用 `--mib 4..1024` 选择容量。报告的 GB/s 使用十进制。`SYS-04`、`SYS-05`、`SYS-06`、`SYS-07` 通过 HIP API 直接复制，按单次有效载荷计。`MEM-03` 调用生产 BF16 复制内核，按一次读和一次写计。`STAGED` 是生产 `DeviceBuffer::write_at`，包括主机中转。**跨主机内存的端到端成本看 `wall`**。HIP Event 区间可能不含普通内存准备、主机中转和等待，不得将其直接解释成 PCIe 有效带宽。`SYS-04` 与 `STAGED` 保留原始事件耗时，事件换算的 GB/s 置为 `null`。

```powershell
cargo build --release --locked --bin bw-test
.\target\release\bw-test.exe --device 0 --mib 256
```

独立预载要求 `TELA_IMAGE_DIT` 为图像 W4A8。按 48 块测试，每次新进程，使用真实的预载选择、双层缓存和权重上传函数。该用例不会运行文本塔和采样，也不会清空 OS 文件缓存，默认标记 CX。读取器和设备初始化位于计时外，权重加载、工作槽创建及同步位于计时内。主机余量低导致的线程数变化会使显式对照失败。只读文件校验可用上文的 `real_dit_file_parity`。

```powershell
$env:TPES_PRELOAD_BLOCKS = '48'
foreach ($mode in 'parallel','pinned','pinned','parallel','parallel','pinned') {
    $env:TELA_DIT_READ = $mode
    cargo test --release --locked --bin tela tpes_real_preload -- --ignored --nocapture --test-threads=1
    if ($LASTEXITCODE) { throw "DiT preload check failed for $mode" }
}
Remove-Item Env:TPES_PRELOAD_BLOCKS,Env:TELA_DIT_READ
```

`TPES_PRELOAD_STAGE` 中 `source_wait_ms` 为消费者等待，`producer_ms` 为生产线程文件读取累计，可能重叠。`build_upload_ms` 包含权重构造和设备上传，`slot_alloc_ms` 包含新读取器工作槽分配与初始化。`pinned_stage_ms` 只计普通缓冲到锁页暂存的显式主机复制。预载吞吐分子沿用进度条的四个主投影，不能当作物理磁盘读量或实际总 H2D 字节。详见 [16 MP 实测](../docs/原生大图.md)。
