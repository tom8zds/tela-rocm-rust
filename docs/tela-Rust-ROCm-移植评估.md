# tela → Rust + ROCm 移植可行性评估

> 评估日期：2026-12-12（2026-12-13 更新 ROCm 10.2 与驱动死锁风险）
> 目标平台：Windows 11 + RX 7900 GRE（gfx1100, 16 GB, RDNA3）+ ROCm 10.2（免管理员 pip 安装，见 [ROCm开发环境.md](./ROCm开发环境.md)）
> 参考实现：[sfumato-ai/tela](https://github.com/sfumato-ai/tela)（C++20/CUDA）、[zjarlin/tela-rocm](https://github.com/zjarlin/tela-rocm)（纯 PyTorch）、[renatofrlopes/tela-amd](https://github.com/renatofrlopes/tela-amd)（C++/HIP，已有先例）

---

## 0. 一句话结论

**可行，但要先想清楚做哪一个“tela”。**

把 `tela` 当成一个整体去“用 Rust 重写”，是一个 **12 人月以上**的工程；
只做 `tela-rocm` 那个子集（MiniMax-H3 FL2VA 文生视频+音频），用 **Rust 做宿主 + HIP 写内核**，
是 **3–5 人月** 的量级，并且本项目已经把最难的环境不确定性和两条底层链路（Rust→HIP kernel、
Rust→hipBLASLt）**实测打通**。

真正的难点不在 Rust，也不在 ROCm 能不能跑，而在四件事：

1. **GEMM 不能靠 BLAS 兜底**：ROCm 10.2 的 hipBLASLt 1.5.0 在 tela 的实际层形状上会选到一个**启动即失败、并把 Windows 驱动栈搞死锁**的内核——2026-12-12 已实际把整机跑崩一次，只能重启（详见 §3.3）。移植必须锁 algo 或自研 kernel；**自研 kernel 这条路已经验证可行**（rocWMMA int8，逐位正确，2048^3 达 18 TFLOPS）；
2. **INT8 张量核心**：本卡上 hipBLASLt 的 int8 实测**不比 bf16 快**，想拿到 tela 的 INT8 收益必须自己写 WMMA kernel；
3. **16 GB 显存**：视频路径必须做 block streaming，这条在 `tela-amd` 上是最脏的一部分工作；
4. **许可证**：tela 是 BUSL-1.1，移植版属于衍生作品，必须沿用同一许可证。

---

## 1. 先看清上游到底是什么

### 1.1 三个仓库的关系

```
sfumato-ai/tela            C++20 + CUDA，单二进制，零 Python。52 个 .cu 内核 + 自研 VRAM 规划器
   ├── zjarlin/tela-rocm   纯 PyTorch「数学对等」重写，只做 FL2VA，2.2k 行 Python，面向海光 DCU
   └── renatofrlopes/tela-amd  同一份 C++ 代码的 HIP 后端（gfx1201 / RX 9070 / Windows）
```

这三者构成了移植的三种“答案”：

- `tela-rocm` 告诉你**算法最小集**是什么（2.2k 行就能跑通全流程）；
- `tela-amd` 告诉你**ROCm 移植的坑**在哪里（这是最值钱的一份文档）；
- `tela` 本体告诉你**性能上限**要靠什么（手写 WMMA / 稀疏注意力 / 显存规划）。

### 1.2 代码规模（实测统计）

**tela（自研代码，不含 third_party）**

| 类型 | 文件数 | 行数 | 说明 |
|---|---:|---:|---|
| `.cpp` | 107 | 23,180 | 宿主：引擎、管线、CLI/HTTP、量化工具 |
| `.cu` | 52 | 15,267 | CUDA 内核 |
| `.h` | 67 | 3,567 | 接口 |
| `.cuh` | 8 | 2,090 | 内核头（PTX 封装、warp 原语） |
| `.py` | 15 | 3,458 | 量化标定 / 工具脚本 |
| **合计** | **249** | **约 47,600** | |

> 另外 `third_party/` 里有 CUTLASS、nlohmann/json、cpp-httplib 等，光 `.hpp` 就有 17 万行——这些是**依赖**，不是要被重写的东西。

**tela-rocm（Python，全部核心）**

| 模块 | 行数 | 对应 Rust 侧要做的事 |
|---|---:|---|
| `dit.py` | 449 | 50 个 DiT block、packed layout、3D RoPE、门控 MLP |
| `weights.py` | 441 | safetensors 读取、ConvRot INT8、NVFP4 反量化、LoRA 折叠 |
| `vae.py` | 404 | ViT3D 视频解码、时间分块、空间 tiling |
| `server.py` | 304 | HTTP 作业队列 |
| `render.py` | 261 | 端到端管线、mp4/wav 封装 |
| `audio_vae.py` | 119 | BigVGAN 音频解码 |
| `text_encoder.py` | 97 | Qwen3-VL-32B（50 层） |
| `sampler.py` | 53 | sigma 网格 + res_multistep |
| `cli.py` | 46 | 命令行 |
| `convrot.py` | 40 | 256 宽 Hadamard 旋转 |
| **合计** | **约 2,214** | **这就是 FL2VA 的算法全集** |

**结论**：`tela` 的 47.6k 行里，绝大部分不是“模型数学”，而是**性能工程 + 产品化**（多模型、量化工具、显存规划、流式落盘、服务端、ComfyUI 节点）。只做“能出片”的话，参考面只有 2.2k 行。

### 1.3 模型规模（决定显存与算力需求）

| 组件 | 规模 |
|---|---|
| DiT | hidden 5376 / 56 heads / head_dim 128 / FFN 14336 / **50 blocks** + 2 refiner |
| 文本编码器 | Qwen3-VL-32B 截断 50 层，hidden 5120，64 q-heads / 8 kv-heads，MRoPE(24,20,20)，theta=5e6 |
| 视频 VAE | ViT3D 2048 维 / 32 heads / **36 blocks** / patch 16x2x2 / 时间分块 17:3 |
| 音频 VAE | BigVGAN，32 kHz 立体声 |
| 采样 | flow-matching，shift=12，audio_shift=3，simple 网格，res_multistep 6 步 |

DiT 单次前向约 50 block x 8192~16459 token，这就是为什么它必须靠张量核心。

---

## 2. 环境这一关已经过了

不要低估这一步的价值：`tela-amd` 的 README 里有一大半篇幅在讲 Windows 上的坑（WDDM 把溢出显存悄悄放到系统内存、`hipMemGetInfo` 看不到别的进程占用、HIP 运行时缓存吃住已释放的显存…）。本项目在 **ROCm 10.2.0（HIP 7.17 / clang 24）** 上实测确认：

| 验证项 | 结果 |
|---|---|
| `hipInfo` 识别设备 | 通过：`AMD Radeon RX 7900 GRE` / `gfx1100` / wave32 / 64 KB LDS |
| Rust 编译 HIP kernel 并运行 | 通过：vecadd 1Mi 元素 0 错误 |
| Rust 直接调用 hipBLASLt | 通过：`create=0 version=100500`（1.5.0） |
| gfx1100 WMMA 内建函数 | 通过：bf16 与 int8 两种 builtin 都可用 |
| hipBLASLt GEMM 4096^3 | 通过：bf16 68-80 TFLOPS / int8 51-62 TFLOPS |
| hipBLASLt GEMM 大形状 | **失败：会打死 Windows 驱动栈**，见 §3.3 |

也就是说，**“Rust → HIP kernel” 和 “Rust → hipBLASLt” 两条路都已经是既成事实**，不是纸面推演——同时还赔进去一次整机重启，换来 §3.3 那条最重要的风险。

---

## 3. 难度分解：七个维度

### 3.1 语言与宿主层 —— ★☆☆☆☆ 容易（Rust 反而更合适）

safetensors 读取、权重映射、参数校验、CLI、HTTP 服务、作业队列、显存规划器——这些是 Rust 的主场：`safetensors` + `memmap2` + `axum` + `clap`，内存安全、无 GC、并发模型清晰。

`tela` 的 23k 行 `.cpp` 里相当一部分是这类胶水代码，Rust 重写通常**比 C++ 更短**（保守估 0.6–0.9 倍行数）。

唯一需要额外花的力气：**显存规划器**（Roofline streaming）。它不是语言问题，是算法问题（见 3.5）。

### 3.2 数值格式与权重解析 —— ★★☆☆☆ 中低

必须逐字节对上的东西：

| 格式 | 关键点（错一个就出“看起来合理的噪声”） |
|---|---|
| ConvRot INT8 | `comfy_quant`: `int8_tensorwise` / `convrot` / `convrot_groupsize=256`；权重每输出行一个 f32 scale；**激活也要先乘同一个 256 宽 Hadamard**，再按行量化 |
| Hadamard 矩阵 | `H4/2` 的 4 次 Kronecker 幂（256x256，对称正交） |
| NVFP4-AWQ | 4-bit e2m1 code，**每 16 个值一个 e4m3 block scale**，外加一个 f32 tensor scale；nibble 顺序是 `hi_first=True`，scale 用 cuBLAS 的 *blocked* 布局 |
| LoRA | rank-128；`qkv` 是块对角 `lora_B` + 拼接 `lora_A`；alpha 384(qkv) / 128(其它) |
| DiT 输出 | **速度是取反的**（ComfyUI `model_output` 约定），采样器必须 `x0 = x - sigma*model_output` |
| 视频 VAE | latent 要先按 `latents_std/mean` 反归一化；像素头用 **ImageNet** 统计量，不是 latent 统计量 |

这些都是“读代码能懂，但写错不报错”的细节。好的一面是：`tela-rocm` 的 `weights.py`（441 行）和 `MODIFICATIONS.md` 已经把每个格式说清楚了，等于白送一份规格书。

### 3.3 GEMM 与张量核心 —— ★★★★★ 最难（这是本项目的核心风险）

这一段有两个独立的坏消息。

**坏消息一：直接把 DiT 层丢给 hipBLASLt，会把机器跑挂。**

在 ROCm 10.2 / hipBLASLt 1.5.0 / gfx1100 / Windows 上实测：

| 形状 | 结果 |
|---|---|
| `4096x4096x4096` | 正常 |
| `8192x14336x5376`（DiT fc2 gate） | 内核启动失败 → **驱动栈死锁** |
| `8192x28672x5376`（DiT SwiGLU） | 同上 |
| `8192x14336x1024` | 同上 |
| `1024x1024x5376` | 同上 |

失败形态：`hipExtModuleLaunchKernel failed`（内核 `Cijk_..._ISA1100`）→ `unspecified launch failure` → `hipInfo` / `clinfo` 全部挂起，进程卡在内核态无法结束 → Windows 计算与显示共用驱动栈，**整机桌面卡死，只能重启**。已实际发生一次。

同样这些形状在 **ROCm 7.9** 上是用自带的 `hipblaslt-bench` 正常跑完的，所以这是 **10.2 上 hipBLASLt 在该架构/形状上的回归或内核选择缺陷**，不是硬件问题。

**这意味着移植不能假设“BLAS 兜底”是可用的**。至少在 Windows + gfx1100 上，必须做到其一：

- 自己指定/枚举 algo 并校验（`hipblasLtMatmulAlgoGetHeuristic` 返回的候选要逐个验证）；
- 或者干脆自己写 WMMA GEMM kernel，不依赖 hipBLASLt 的启发式；
- 或者只在 Linux / 已验证形状上使用 hipBLASLt。

**坏消息二：int8 拿不到应有的加速。**

可用数据（同为 RX 7900 GRE）：

| 形状 | 精度 | hipBLASLt 版本 | 吞吐 / 耗时 |
|---|---|---|---:|
| 4096^3 | bf16 | 10.2 (1.5.0) | **68-80 TFLOPS** |
| 4096^3 | int8 | 10.2 (1.5.0) | 51-62 TFLOPS |
| 4096^3 | bf16 | 7.9 (1.1.0) | 53.5 TFLOPS |
| 8192x14336x5376 | bf16 | 7.9 | 22.2 ms |
| 8192x14336x5376 | int8 | 7.9 | 25.3 ms |
| 8192x28672x5376 | bf16 | 7.9 | 46.7 ms |
| 8192x28672x5376 | int8 | 7.9 | 51.1 ms |

10.2 的 bf16 比 7.9 快约 27%，但**int8 在所有版本、所有形状上都不比 bf16 快**。RDNA3 的 int8 WMMA 理论吞吐是 fp16 的 2 倍，说明 hipBLASLt 在 gfx1100 上没有把 int8 路径跑满。

对照 `tela-amd` 在 RX 9070（gfx1201）上用**手写 WMMA kernel** 拿到的数字：fc2 gate 8.3 ms、SwiGLU 19.6 ms。即便考虑 RX 9070 约为本卡 2 倍算力，手写 kernel 仍明显优于 hipBLASLt。

**这意味着**：

- 第一版**不能**无脑用 hipBLASLt 跑 DiT 层——会挂机。要么锁 algo，要么先用 4096^3 以内的形状验证，要么直接走自研 kernel；
- 想要接近 tela 的性能，**必须自己写 WMMA kernel**（`v_wmma_i32_16x16x16_iu8` / `v_wmma_f32_16x16x16_bf16`），这块工作量和风险最高；
- 好消息：gfx1100 的 WMMA builtin 在本环境**确认可用**，`tela-amd` 的 `w4a8_wmma.cuh` / `int8.cu` 是可以直接借鉴的模板。

**自研 kernel 这条路已经走过一遍了**（见 [M0-ConvRot对齐.md](./M0-ConvRot对齐.md) §3）：用 **rocWMMA** 写的 int8 GEMM 在 gfx1100 上

- 与 numpy 参考**逐位一致**（int32 累加器 0 处不同）；
- 设备端汇编确认是 `v_wmma_i32_16x16x16_iu8`，不是标量回退；
- 2048^3 达到 **18.2 TFLOPS**（同形状朴素 kernel 只有 0.6 TFLOPS，30 倍差距）；
- 完全不经过 hipBLASLt 的启发式路径，**不会踩那个崩溃**。

现在这版还没有 LDS 暂存和双缓冲，所以离 hipBLASLt 的 68–80 TFLOPS 还有距离——但这说明**"自己写 kernel"不只是必须，而且已经验证可行**，剩下的只是优化工作量。

### 3.4 注意力 —— ★★★★☆ 难

tela 有 Dense / FlashAttention-2 / SageAttention(FP8/INT8) / Spark(块稀疏) 四套。`tela-rocm` 用 `F.scaled_dot_product_attention` 一行顶掉全部（靠 PyTorch 的 flash 适配器）。

Rust 侧的选择：

1. **先用 `hipBLASLt` 拼 S = QK^T + softmax + PV**（简单，但 14k token 时长序列会把 S 矩阵打到显存里，512x768 就可能 OOM）；
2. **移植/改写一个 flash-attention HIP kernel**（gfx1100 上要 wave32 语义，`tela-amd` 的 `attend_dense_wmma` 是现成参考）；
3. 文本编码器部分可以用 varlen KV + 分块，序列较短，压力小。

第一版建议走 1，遇到 OOM 再上 2。注意 1 同样受 §3.3 的 hipBLASLt 问题影响。

### 3.5 显存与流式 —— ★★★★☆ 难（16 GB 卡的命门）

参考数据：

- `tela-amd` 在 **16 GB 的 RX 9070** 上跑 Ref2VA 视频，**50 个 DiT block 要流式 7 个**；32B 文本编码器每次 prompt 后都要踢出、下次重载（编码约 20 s）；
- `tela-rocm` 在 **64 GB** 的卡上，512x768 最多约 124 帧；
- 本卡 16 GB，还要被 Windows 桌面吃掉一截（实测可用约 13-14 GB），且 **32 GB 主机内存**也不算宽裕。

这块要做的是：Roofline 预算、block 级权重流式、pinned host memory、必要时的 NVMe 溢出。`tela` 有完整实现（`plan/`、`core/heap`、arena），`tela-amd` 踩过的 WDDM 坑也都有记录（`hipMemGetInfo` 要按全系统驻留裁剪、大分配要拆成 64 MiB VMM 块、`GPU_RESOURCE_CACHE_SIZE=0`）。

### 3.6 卷积与 VAE —— ★★★★☆ 难

视频 VAE 是 36 层 ViT3D，含 3D 卷积、3D 注意力、时间分块（17:3）。Rust 侧没有现成的 conv3d：

- 走 `im2col + GEMM`：实现简单，但 3D 情况下内存放大严重；
- 写 implicit-GEMM 的 WMMA 卷积：`tela-amd` 已经做过（512x512 参考图编码从 11 s 降到 80 ms），是必须参考的实现。

另外 `tela-rocm` 记录了一个反直觉的坑：**空间 tiling 不是优化而是正确性要求**——整帧解码会在输出里留下恰好一个 VAE patch 大小的棋盘格。

### 3.7 许可证 —— ★★★☆☆ 不是技术难题，但是硬约束

| 仓库 | 许可证 |
|---|---|
| `sfumato-ai/tela` | **BUSL-1.1**（Business Source License），4 年后转 Apache-2.0 |
| `zjarlin/tela-rocm` | 继承 **Sfumato Source-Available Community License 1.0** |

BUSL-1.1 明确覆盖**修改版本和衍生作品**。所以：

- Rust 移植版**必须沿用同一许可证**，不能改成 MIT/Apache；
- 个人、研究、**年收入/融资 < 100 万美元**的组织可免费商用；
- 超过阈值、或对外提供托管推理 API，需要向 Sfumato AI 购买商业许可。

如果你的目标是做一个可对外发布/商业化的 Rust 项目，**这一条要最先确认**，否则代码写得再好也不能用。

---

## 4. 三条路线

### 路线 A：Rust 宿主 + HIP 内核，只做 FL2VA（推荐）

**范围**：对齐 `tela-rocm` 的功能子集——文本/首帧 → 视频 + 音频，不做 Spark、不做 16 MP 图像、不做多模型、不做量化工具。

**技术形态**（本项目已验证可行）：

```
Rust (cargo)  -- build.rs 调 hipcc --> .hip 内核（GEMM/attention/conv 热点）
     |                                    ^
     +-- extern "C" 调 amdhip64           |
     +-- extern "C" 调 hipBLASLt ---------+（仅限已验证安全的小形状）
```

**工作量估计**（一个熟悉 Rust + GPU 的开发者，全职）：

| 阶段 | 内容 | 估时 |
|---|---|---:|
| M0 | 权重加载 + ConvRot 解密 + 与 Python 参考对齐（单 block 数值校验） | 2–3 周 |
| M1 | DiT 完整前向（已有一个逐位正确的 rocWMMA GEMM 打底）+ 采样器，出静态 latent | 4–6 周 |
| M2 | 视频 VAE 解码 + tiling，出第一段无声视频 | 4–6 周 |
| M3 | 文本编码器（INT4 / NVFP4 流式）+ 音频 VAE | 4–6 周 |
| M4 | 16 GB 显存流式 + 性能调优 | 6–10 周 |
| **合计** | | **约 4–6 个月** |

**代码量估计**：Rust 8–15k 行 + HIP 内核 2–4k 行。

**风险**：M1 因为不能用 hipBLASLt 大形状而变重；M4 的优化没有上限。

### 路线 B：先把 C++ 的 `tela-amd` 在 gfx1100 上跑通，再用 Rust 包壳

**做法**：把 `tela-amd` 的 HIP 后端移植到 gfx1100（它现在只认 gfx1201），跑通 CLI，然后用 Rust 写新的 CLI / 服务端 / 调度层，通过 C ABI 调它。

**优点**：**最快看到效果**，而且直接继承对方已经解决的所有内核问题。
**缺点**：内核不是 Rust 的，“Rust 版”名不副实；且仍要做 gfx1100 适配（WMMA 布局、64 KB LDS 重排、gfx1201 专属的 bit-lock 测试要放开）。

**估时**：适配 3–6 周 + Rust 壳 3–4 周，约 **2–3 个月**。

### 路线 C：纯 Rust 从零重写全功能 tela

把 47.6k 行 C++/CUDA（含 52 个 `.cu`）等价重写为 Rust，还要复刻多模型、量化工具、显存规划器、ComfyUI 节点。

**估时**：**12 人月以上**，且性能大概率长期落后于原版。
**结论**：不建议。除非目标是做一个**独立实现**（规避 BUSL 的“衍生作品”定义——但请注意法律判断不归我，需自行咨询）。

---

## 5. 性能预期（先说清楚，免得做完失望）

以 `tela-amd` 在 **RX 9070（gfx1201）** 上的实测为基准：

| 工作负载 | RTX 4090 | RX 9070 | **本卡（估算）** |
|---|---:|---:|---:|
| Ref2VA 736x1312 · 73 帧 · DiT | 33.6 s | 124.9 s | **约 250–320 s** |
| 同上 · 端到端 | 39.6 s | 156.8 s | **约 300–400 s** |
| 16.82 MP 静图 · DiT | 未公开 | 47.8 s | 约 95–120 s |

依据：本卡 4096^3 bf16 GEMM 在 ROCm 10.2 上实测 68-80 TFLOPS，约为 RX 9070 的 0.5 倍；`tela-amd` 的 RX 9070 数字还是在**已优化 WMMA kernel** 的基础上拿到的——而见 §3.3，大形状 hipBLASLt 目前直接不可用，所以这个估算的前提是“先把自研 kernel 做出来”。

**可接受的首个目标**：512x768、22–40 帧、6 步、INT8/bf16 混跑，在 16 GB 内跑完，端到端 2–4 分钟。

---

## 6. 风险清单（按优先级）

| # | 风险 | 影响 | 缓解 |
|---|---|---|---|
| 0 | **大形状 hipBLASLt GEMM 打死 Windows 驱动栈**（已实际发生，整机重启） | 极高 | 不依赖启发式：锁 algo 或自研 kernel；压测先在 ROCm 7.9 或 Linux 上做；见环境文档 §3 |
| 1 | 16 GB 显存跑不动视频 | 高 | 先做静图/短视频；block streaming；必要时降到 512x512 |
| 2 | int8 拿不到加速 | 高 | 自写 WMMA int8 kernel；或先用 bf16 |
| 3 | gfx1100 与 gfx1201 指令/布局差异 | 中 | WMMA 布局要按 wave32 重新验证；`tela-amd` 的测试是现成 oracle |
| 4 | 32B 文本编码器 16 GB 放不下 | 中 | 用 INT4 W4A8 或 NVFP4 流式反量化（`tela-rocm` 已验证） |
| 5 | 许可证约束 | 中 | 发布前确认 BUSL 条款；商用超阈值需授权 |
| 6 | 数值不对齐（“看起来合理的噪声”） | 中 | 用 Python 版当 golden，逐 block 比对 rel-L2 |
| 7 | Windows 无 profiler | 低 | 自己写事件计时（`tela-amd` 有实现） |

---

## 7. 建议的第一步（1–2 周，能极大降低后续风险）

> **状态：已完成（2026-12-13）**，结果见 [M0-ConvRot对齐.md](./M0-ConvRot对齐.md)。
> 合成权重下，numpy 参考 → Rust CPU → gfx1100 GPU 三级 **全部逐位一致**（int8 量化、int32 累加、f32 缩放均 0 误差），
> 并且已经有一个逐位正确的 rocWMMA 张量核心 kernel（2048^3 达 18.2 TFLOPS）。
> 仍在等待真实 checkpoint 时才能验证的部分：跨层的 packed layout 与 3D RoPE。

**M0：单 block 数值对齐**

1. 从 `tela-rocm` 拿 `weights.py` + `convrot.py` 的语义，在 Rust 里实现 safetensors 读取 + ConvRot INT8 解包；
2. 在 PyTorch（本机装个 ROCm 版 torch 或直接 CPU）跑一个 DiT block，导出 golden 张量；
3. Rust 侧用**小形状**（<= 4096^3，已验证安全）的 hipBLASLt GEMM 或最小自研 WMMA kernel 复现同一 block，比对 rel-L2（目标 < 1%）。

这一步能一次性验证：权重格式理解对不对、GEMM 调用对不对、显存布局对不对、Rust↔HIP 数据搬运对不对。
**这四项任意一项错了，后面写得再多都是白写。**

如果这一步在 2 周内做不出来，说明路线 A 的估时要上调，应该切到路线 B。

---

## 8. 附：本项目已产出的可复用资产

| 文件 | 用途 |
|---|---|
| [rocm-env.ps1](../rocm-env.ps1) | 一行加载 ROCm 环境（10.2 优先，7.9 回退） |
| [tela-core/](../tela-core) | M0 CPU 参考：safetensors 读取、Hadamard、ConvRot 旋转/量化、int8 线性层 |
| [tela-hip/](../tela-hip) | M0 GPU 侧：HIP int8 GEMM + Rust FFI + `convrot-gpu-check` |
| [tools/make_convrot_fixture.py](../tools/make_convrot_fixture.py) | 生成对拍 fixture（numpy 独立实现，CPU only） |
| [docs/M0-ConvRot对齐.md](./M0-ConvRot对齐.md) | M0 做法、验证结果与复现步骤 |
| [rust-hip-probe/](../rust-hip-probe) | Rust + HIP + hipBLASLt 的最小可运行工程（`build.rs` 直接调 hipcc） |
| [rust-hip-probe/csrc/wmma_bench.hip](../rust-hip-probe/csrc/wmma_bench.hip) | gfx1100 WMMA bf16/int8 内建函数用法与吞吐测量 |
| [rust-hip-probe/csrc/blaslt_bench.hip](../rust-hip-probe/csrc/blaslt_bench.hip) | hipBLASLt GEMM 基准（**带硬限制：超过 4096^3 直接拒绝**） |
| `docs/verification.log` | 环境验证原始输出 + 禁止运行的形状清单（本地验证日志，未随仓库分发） |
| [reference/tela-rocm-py/](../reference/tela-rocm-py) | Python 参考实现（算法规格书） |
| [reference/tela/](../reference/tela) | tela 源码快照（部分文件在镜像上缺失，供结构参考） |
