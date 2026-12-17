# Swap 显存规划与 900 秒整片预算

**当前不放行。**基线验收项唯一同任务基线用时 3174.010 s。紧凑工作区可按字节复算，候选缺少同配置的冷进程、整层与换入计时，整片区间未知。下面的操作仅用 CPU 和离线编译器。

## 复算

在仓库根目录运行，无需安装 Python 第三方库。

```sh
export HIP_VISIBLE_DEVICES=-1
python3 -B benchmarks/swap/budget.py
python3 -B benchmarks/swap/budget.py --extra-mib 1536
python3 -B benchmarks/swap/budget.py --free-mib 16205 --extra-mib 2560
python3 -B -m unittest discover -s benchmarks/swap -v
```

未提供 `--evidence` 时仅输出对照表，退出 0 表示制表成功。`full` 固定全行，`compact` 自动比较紧凑分块。两者使用相同的空闲量与额外余量。原有自动策略在显存不足时也会尝试分块，`full` 只用于隔离分块这个变量。

## 基线与时间上限

基线验收项使用 Windows ROCm 10.2、7900 GRE 16 GiB、Cara→Dama、Viggle INT4、Qwen INT8、普通 BF16 稠密注意力、736×1312、39 帧、24 fps、seed 12345、Euler 6 步、CFG 1、原声。采样 3087.318 s，非采样 `3174.010 − 3087.318 = 86.692 s`。其中条件 17.110 s、音频编码 0.545 s、视频 VAE 36.260 s，其余 32.777 s 也保留。冷进程启动、读盘、编码和收尾凡在采样窗口外均计入非采样。首轮装权重已在原进程墙钟内。

- 假设非采样不变，采样限额 `900 − 86.692 = 813.308 s`，平均 135.551 s/步。300 次层调用均摊 2.711027 s/次，还要从中支付采样初始化、权重装载、输入输出投影、步进、同步等开销。
- 采样整体至少要提速 `3087.318 / 813.308 ≈ 3.7960` 倍。若额外保留 `E` 秒误差，采样限额再减 `E`。候选需重新计量非采样。
- 令 `L` 为 300 次完整层前向占采样的墙钟比例，`A` 为其中注意力占整层的比例。若只改变注意力，提速 `k` 倍且其余完全不变，采样时间为 `3087.318 × (1 − L × A × (1 − 1/k))`。仅作必要条件分析。即使 `k=4`，也要求 `L × A ≥ 98.209%`。任意有限加速均需超过约 73.656%。基线验收项没有足够数据确定 `L` 或 `A`。

合成注意力验收记录 的合成注意力中位数如下，单位 ms。WMMA 与普通 BF16 分属不同实现，已有 `int8` 与 CK INT8 Tiled 也分属不同实现。

| 合成行数 | BF16 WMMA | CK INT8 Tiled | SOL Tiled |
|---:|---:|---:|---:|
| 36413 | 1054.5807 | 701.9106 | 165.8606 |
| 35437 | 995.1666 | 662.9799 | 159.8257 |

`f65bae8` 的 Swap 仅接收普通 BF16、BF16 WMMA、已有 INT8。组合候选另支持稠密 `ck-int8-tiled`，继续拒绝 SOL。上述合成行数、模型路径、内存压力和算子边界均不足以推断本任务墙钟。W04 属于其他模型。缩短引导也会影响投影和条件编码，不能把整片按行数平方缩放。

## 策略与接线

`run_swap` 解析 Swap 专用的 `--quant`，`SwapModel::sample` 传给 `sample_swap`。只有 `sample_swap` 读取 `TELA_SWAP_MEMORY`。`BlockCache::planned_swap` 先确定注意力执行策略，再按此开关选择内存规划。未设置或 `off` 直接使用原调用。`compact` 请求 gfx1100 紧凑规划，`compact+1536` 另加 1536 MiB 余量，可指定其他非负整数。格式错误、溢出、非 gfx1100 构建显式启用或容量不足均报错。保留原 `TELA_VIDEO_CHUNK` 手动设置，`off` 固定全行。不会变更注意力、精度、采样调度或其他视频路径。

自动档依次比较 4096、2048、1024 行，保留层数相同时取较大块以减少启动次数。只分块独立投影，注意力仍看完整序列。共享缓冲覆盖 FC1、权重重排和当前注意力工作区的最大值。普通 BF16 全程读取 V。WMMA 按 32 行补齐转置 V，分块且启用 `reuse_v` 时复用 V。已有 INT8 保留完整打包缓冲，分块时复用 V。输入输出 FP32 投影继续按 `stream_tile` 实际容量切块。

`--quant attn=ck-int8-tiled` 显式选择 gfx1100 稠密 CK、Wave RoPE、`kv` 和分块时复用 V。Rust 使用 `DenseTiled.plan` 查询完整序列的原生布局，Python 独立按 `DensePlan` 复算。Q 量化区按实际行数分配，Q 缩放按 128 行补齐，K 缩放按 64 行补齐后每 16 行一个。K、V 借用已消费的 BF16 Q 两个半区。该选择可单独使用，`TELA_SWAP_MEMORY=compact+1536` 也可单独与原 BF16 搭配。两者都未设置时沿用 BF16 和原规划。

原始行数 `50 + 11446 + 11316 + 713 = 23525`。引导约 0.28 MP 时为 416×736，联合行数 15797，输出保持 736×1312。下表来自主机规划，包含通用 512 MiB 预留 和行缓冲，排除权重与安全余量。WMMA 按 Windows gfx1100 默认复用 V。

| 行数 | 全行 tile | 全行工作区 MiB | 4096 BF16 MiB | 4096 WMMA MiB | 4096 INT8 MiB | 4096 CK INT8 Tiled MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 23525 | 23552 | 4275.55 | 2402.61 | 2178.61 | 2349.72 | 2080.61 |
| 15797 | 15808 | 3038.08 | 1888.33 | 1672.20 | 1779.20 | 1672.20 |

`槽数 = floor((HIP free − 2048 MiB − 额外余量 − 工作区) / 单槽字节)`。不足一槽拒绝。至少 50 槽保留全部，否则留一槽给流式层，常驻前缀为槽数减一。额外余量没有自动放宽。基线验收项的空闲量按日志 16205 MiB 计，每槽 196 MiB。以下均为原尺寸普通 BF16 的离线推算。

| 额外 MiB | 模式 | tile | 常驻 | 总加载次数 | 其中重复加载 |
|---:|---|---:|---:|---:|---:|
| 0 | 全行 | 23552 | 50 | 50 | 0 |
| 1536 | 全行 | 23552 | 41 | 95 | 45 |
| 1536 | 紧凑 | 4096 | 50 | 50 | 0 |
| 2048 | 紧凑 | 2048 | 50 | 50 | 0 |
| 2560 | 紧凑 | 1024 | 47 | 65 | 15 |

每轮冷进程首次遍历装 50 层，后五轮装 `5 × (50 − 常驻数)` 层。Rust 按实际层描述求和，冷热负载分别为全部层字节之和及尾层字节之和的五倍。Python 表格采用测试夹具 group 256、rank 32，每层 205220352 B，首次合计 9.556 GiB。196 MiB 仅为最大层取整槽位，日志无法证明每层布局一致。换入耗时还取决于映射缺页、转换、分配、重排、同步和有效带宽，表中未假定传输速度。

### Cara→Dama 组合复算

`--quant attn=ck-int8-tiled`、`TELA_SWAP_MEMORY=compact+1536`、`TELA_VIDEO_CHUNK=auto`，保持基线验收项的单张完整参考、输出、原声、六步和种子。按空闲 16205 MiB、总预留 3584 MiB、每槽 196 MiB，原引导与 `--guide-mp 0.28` 均选 4096 行，工作区分别为 2181672960 B 与 1753429760 B。两档均预计常驻 50/50，夹具首轮 10261017600 B，重复换入 0 B。基线验收项原本已规划全驻留，不能再计入消除重复装载的收益。若额外余量升到 2560 MiB，原引导选 2048 行并保留 48 层，重复加载 10 次共 2052203520 B，缩引导仍保留全部层。

两档的完整层耗时、实际传输时间、冷进程波动及误差上界均未知。缩引导减少约 54.91% 理论行对，CK 增加量化和打包，投影分块增加启动次数。不能从这些变化推出总进程 ≤900 s。INT8 有量化误差，缩引导可能损失脸部、衣纹和细小动作。身份、音画同步与时序需单独验收。详见[稠密候选与质量边界](../../docs/Remake视觉条件.md#rx-7900-gre-有声-swap-的稠密候选)。

压力对照记录 的进程专用 13415.9 MB、共享 1963.2 MB 只是单次压力线索。另见 [H3 视频生成的不同任务压力对照](../../docs/H3视频生成.md#L274-L287)。HIP 可用量、WDDM 专用和共享统计口径不同，无法由单点确定峰值、迁移或最优常驻层数。1536 MiB 为对照参数。紧凑分块可能增加内核启动和投影次数，必须保留同布局同输入数值与耗时对照。

## 两步诊断与离线预算

`remake-swap` 仍默认 `render`，`check` 和 `render` 仍需 `-o FILE.mp4`。只有未来单独获准实机诊断时，才在同一组 Swap 参数中选择 `--stage timing` 并去掉 `-o`。诊断拒绝输出路径，跳过输出检查、封装器检查、最终 latent 下载、成片解码、封装与发布。它仍需真实引导、参考、模型、设备、FFmpeg 输入解码和 ffprobe。标准输出是单个 `remake-swap-timing-v1` JSON，保留标准错误中的进度信息时应分开采集。`remake-probe` 不接受该阶段。

沿用原条件、参考、强制音频和六步 Euler 网格。只执行 `1 → 0.990476 → 0.965243`，每段前向 50 层、更新并读回非有限标志。成功报告的 `video_render` 为 `false`，`evaluations` 为 2，`full_evaluations` 为 6。任一步失败都不输出成功报告。没有打开计时时，正式流程仍执行 300 次块前向并下载完整 latent。

| 报告字段 | 计量边界与限制 |
|---|---|
| `config` | 编译架构、INT4 与 Qwen INT8、实际稠密注意力、RoPE、GEMM、打包、V 复用、种子、完整网格、`layout` 中的尺寸、行数、帧数及原声样本对数。仍需人工确认同一设备、素材、版本、提示词和冷进程条件 |
| `config.memory` | 准入时空闲字节、总预留、工作区、槽大小、实际 tile 和常驻前缀 `keep`。首轮和每个后续步骤的权重字节由实际层描述求和，不能当作带宽或实测传输量 |
| `prefix_wall_us` | 从采样入口到第二步 Euler 状态读回的同步墙钟，包含初始化、构造事件、两步和中间观测开销。仅此项从采样限额扣除 |
| `init_host_us`、`steps[].wall_us` | 初始化主机区间截至事件创建之前，可能有在途工作。步墙钟从强制音频上传前到本步已有的状态读回，包含投影、加载、层执行、步进和等待。两类区间都已包含在前缀中 |
| `loads`、`hits`、`reloads` | 首轮加载 50 层。第二步命中 `keep` 层，重新加载余下层。重载属于加载子集 |
| `load_host_us`、`forward_host_us` | 各步装载和层前向 API 的主机调用累计时间，可含提交、缺页和隐式等待，可与设备工作重叠。全驻留第二步无装载时用 `null`，有调用但时间无法解析也用 `null` |
| `hip_sample` | 诊断显式启用已有事件池。仅抽取第 0、24、49 层，`layer_ms` 从装载之后开始，`base_ms` 与 `attention_ms` 是其内部子项。不能外推全层、相互重复计费或与墙钟相加。事件创建或计量失败、微小分块超出池容量、启用块跟踪或强制块同步时可为 `null` |
| `vram_after` | 每步读回后 HIP 的空闲和总字节快照，查询失败为 `null`。不能确定峰值、迁移或 WDDM 专用与共享占用 |

以下命令只读取仓库内的**合成夹具**。Rust 主机测试 `video_forward::swap::timing::tests::timing_report_matches_offline_fixture` 用正式规划与报告函数核对同一 JSON。也可用 `--timing -` 读取标准输入。

```sh
python3 -B benchmarks/swap/budget.py --timing benchmarks/swap/timing_fixture.json
```

`--timing` 仅接受一份报告，不能和 `--evidence`、`--free-mib` 或 `--extra-mib` 混用。工具按报告中的字节值复核预留、tile、工作区、驻留与两步计数，限定基线验收项的 gfx1100、196 MiB 槽、两档引导和其余固定配置。输入不得拼接、重复字段或混入完整实测字段。缺少必填字段、非法时间或配置矛盾时拒算。允许观测项显式 `null`，缺测项列为未知。

**该模式始终退出 2，不放行。** 在非采样沿用基线验收项的假设下，剩余预算为 `900000000 − 86692000 − prefix_wall_us` 微秒。夹具前缀 283 秒，剩余 530.308 秒要覆盖未观测的后四步、采样收尾和误差。若驻留不变，还有 `4 × (50 − keep)` 次重载。冷启动、实际非采样和交付、缓存与显存压力变化、事件扰动及误差上界均未测定。即使余额为正，也无法据此确认 900 秒达标。完整证据模式仍独立判定。

## 计时证据格式

`python3 -B benchmarks/swap/budget.py --evidence -` 从标准输入读取一个 JSON 对象，也可把 `-` 换成本地 JSON 文件名。每次只检查一组紧凑方案，`--free-mib` 和 `--extra-mib` 需与该方案相符。无配对数据时维持未知，不拿算子微基准填空。

| 顶层字段 | 含义 |
|---|---|
| `source` | 可追溯记录，含版本、设备、模型、采样配置、引导、精度、实际分块及驻留 |
| `matched_to_2750` | 仅当确认除引导、注意力与内存策略外均与基线验收项配对时填 `true` |
| `rows`, `mode`, `tile`, `keep` | 行数 23525 或 15797，模式 `bf16`、`bf16-wmma`、`int8` 或 `ck-int8-tiled`，实际分块及常驻层数必须与规划相符 |
| `error_ms`, `error_basis` | 正整数毫秒与可核对的取值依据，覆盖未观测波动、计时精度、阶段边界、仪器扰动、冷缓存和 WDDM 变化 |
| `runs` | 至少两次同一候选配置的独立冷进程记录，逐次计量，禁止混合不同配置的中位数 |

顶层和 `runs` 记录只接受表列字段。每条 `runs` 记录需有唯一字符串 `run_id`，以及下列整数毫秒字段。除全驻留的 `reload_ms` 为零外，各项均需正值。

| 字段 | 计时边界 |
|---|---|
| `process_ms` | 冷进程启动到退出，包含最终输出收尾 |
| `non_sampling_ms` | 采样窗口外全部时间，包含进程冷启动和各编解码阶段 |
| `startup_ms` | 采样窗口内首次初始化，排除后列权重装载和层前向 |
| `first_weights_ms`, `reload_ms` | 首轮 50 层和后五轮尾层的实际装载耗时，包含各自分配及必要同步 |
| `layers_ms` | 六步 300 次完整层前向合计，排除上述装载 |
| `attention_ms` | 这 300 层中的注意力子区间合计，仅计算占比 |

只接受互不重叠的墙钟分解，重叠的异步事件需先归因。余项为进程减去非采样、采样初始化、两类装载和整层之和，保留投影、步进、同步等全部剩余成本。分别对这六个分量取各轮最小值求和、最大值求和，再向两端扩展 `error_ms`，下界最低为零。这是有条件的保守范围，无法从少量样本推断置信水平。来源真实性、同配置及误差是否充分需人工核实，工具仅校验输入与算术。计时通过也不代表已验证精度或成片质量。

证据模式仅当含误差上界 `≤ 900000 ms` 时退出 0，上界超标退出 1，证据缺失、矛盾或不支持时退出 2。原始墙钟恰好 900 秒再加正误差会被拒绝。测试里的时间均为边界算例。

## 本机离线验证

以下在新工作树的 `tela-hip` 目录执行。SDK 只读引用公共头。clang 显式包含 HIP 运行时包装头。Linux 端测试链接需要 `libstdc++`。命令只运行列出的主机测试。

```sh
export HIP_VISIBLE_DEVICES=-1 HIP_OFFLOAD_ARCH=gfx1100
export HIP_PATH=$PWD/target/sdk TMPDIR=$PWD/target/tmp
export LD_LIBRARY_PATH=/opt/rocm/lib LIBRARY_PATH=/opt/rocm/lib RUSTFLAGS='-C link-arg=-lstdc++'
export CARGO_TARGET_DIR=$PWD/target
mkdir -p "$HIP_PATH/bin" "$HIP_PATH/lib" "$TMPDIR"
ln -sT "$HOME/.local/state/tela-rocm-rust/hip-dev/opt/rocm-7.2.4/include" "$HIP_PATH/include"
printf '%s\n' '#!/bin/sh' 'exec /opt/rocm/llvm/bin/clang++ --rocm-path=/opt/rocm -include __clang_hip_runtime_wrapper.h "$@"' > "$HIP_PATH/bin/hipcc.exe"
chmod +x "$HIP_PATH/bin/hipcc.exe"
ln -sT /opt/rocm/lib/libamdhip64.so "$HIP_PATH/lib/libamdhip64.so"
rustfmt --edition 2021 --check --config skip_children=true src/bin/tela_image/remake.rs src/video_generation.rs src/video_forward.rs src/video_forward/swap.rs src/video_forward/swap_memory.rs src/video_forward/swap/timing.rs
cargo build --offline --locked -j2 --bin tela --bin tela-image
cargo clippy --offline --locked -j2 --lib --tests --no-deps --message-format=short
cargo test --offline --locked -j2 --lib -- video_forward::swap video_timing::tests:: --test-threads=1
cargo test --offline --locked -j2 --bin tela-image --bin tela -- remake::tests:: --skip swap_decoded_mp4_matches_guide_soundtrack --skip guide_reader_resamples_and_reaps --test-threads=1
cargo test --offline --locked -j2 --lib -- video_forward::tests:: dev_block::video::tests::long_video_capacity_and_tail_rows --skip stream_kernels --skip resident_cfg_and_preview --test-threads=1
```
