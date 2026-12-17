# M0：ConvRot INT8 数值对齐（已完成）

评估报告 §7 定的第一步：**把"读权重 → 旋转 → 量化 → int8 GEMM → 缩放"这条链路的数值语义钉死**，并把它推到 GPU 上跑通。

结论：**numpy 参考、Rust CPU、gfx1100 GPU 三级逐位一致**，且张量核心路径比朴素 kernel 快 9–30 倍。

---

## 1. 做法

真实 checkpoint（11–15 GB）没有下载，改用**合成权重 + 独立参考实现**：

```
numpy（独立实现，CPU）  ──►  fixture.safetensors
                                    │
                                    ├─►  Rust CPU (tela-core)        ──► 逐位比对
                                    └─►  Rust → HIP kernel (tela-hip) ──► 逐位比对
                                              ├─ 朴素分块版
                                              └─ rocWMMA 张量核心版
```

关键点：numpy 那份**不是从 Rust 抄的**，是按 `tela-rocm/weights.py` 的语义独立写的第二实现，所以两边一致才有意义。

## 2. 产物

| 文件 | 作用 |
|---|---|
| [tools/make_convrot_fixture.py](../tools/make_convrot_fixture.py) | 生成 fixture：codes/scale/bias/x，以及中间量 x_rot、q、sx、acc 和最终 y |
| [reference/fixtures/convrot_small.safetensors](../reference/fixtures/convrot_small.safetensors) | m=64, n=128, k=512 的对拍数据（386 KB） |
| [tela-core/](../tela-core) | Rust CPU 参考：手写 safetensors 读取、256 宽 Hadamard、旋转、按行量化、int8 线性层 |
| [tela-hip/](../tela-hip) | GPU 侧：两个 int8 GEMM kernel（朴素 + rocWMMA）、Rust FFI、两个验证/基准可执行文件 |

## 3. 验证结果

### 3.1 CPU 对齐

```
$ cargo test --release --test parity -- --nocapture
convrot fixture m=64 n=128 k=512: codes ok, max_abs_diff=0e0, max_rel_diff=0e0, bit_exact=8192/8192
```

### 3.2 GPU 对齐（两个 kernel 都与 numpy 逐位相同）

```
$ ./tela-hip/target/release/convrot-gpu-wmma.exe
== correctness (fixture m=64 n=128 k=512) ==
Naive: 0 / 8192 mismatches
Wmma:  0 / 8192 mismatches
```

### 3.3 张量核心确实在用

rocWMMA 的 int8 GEMM 在 gfx1100 上编译后，设备端汇编里是 `v_wmma_i32_16x16x16_iu8`（用 `hipcc --save-temps` + 查 `.img.lto.s` 确认），不是标量回退。

### 3.4 性能（同样是逐位一致的前提下）

| 形状 | 朴素 kernel | rocWMMA | 加速比 |
|---|---:|---:|---:|
| 512³ | 524 GFLOP/s | **4743 GFLOP/s** | 9.05× |
| 1024³ | 654 GFLOP/s | **8267 GFLOP/s** | 12.64× |
| 2048³ | 598 GFLOP/s | **18158 GFLOP/s** | 30.37× |

参考：hipBLASLt 在 4096³ 上能到 68–80 TFLOPS。当前 kernel 只有 18 TFLOPS（2048³），差距在于**还没有 LDS 暂存和双缓冲**——fragment 直接从 global 读。这是下一步优化的方向，也正是 `tela-amd` 做过的（他们改用 128×256 tile + 双缓冲 LDS 后拿到 150–160 TOPS 的 INT8）。

### 3.5 真实 checkpoint 校验

合成数据只能证明"两边实现一样"，不能证明"格式理解对"。所以又从**真实权重**里切了一片来对：

```
$ python tools/make_real_slice_fixture.py .../minimax_h3_image_pruned_int8_convrot.safetensors --rows 32
comfy_quant: {"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}
rows=32 k=5376

$ cargo test --release --test real_weights -- --nocapture
real checkpoint slice: rows=32 k=5376, max_abs_diff=0e0, bit_exact=172032/172032
```

即 `blocks.0.attn.qkv_proj` 的前 32 行、反旋转后的 17 万个浮点数，与 numpy 参考**逐位相同**。

这一步抓到一个真实的坑：`codes × scale` 必须在 **f64** 里算，再进旋转；用 f32 会差最后一位。合成 fixture 没暴露它（因为纯随机数据碰巧没踩到），真实权重一测就出来了。

## 4. 怎么复现

```powershell
python tools\make_convrot_fixture.py
cd tela-core; cargo test --release --test parity -- --nocapture
cd ..\tela-hip; cargo build --release
.\target\release\convrot-gpu-check.exe          # 朴素 kernel 对拍
.\target\release\convrot-gpu-wmma.exe           # 两个 kernel 对拍 + 512³ 基准
.\target\release\convrot-gpu-wmma.exe 2048 2048 2048   # 换形状（上限 4096³）
```

GPU 那步需要 `rocm-env.ps1` 设置好 `HIP_PATH` 和 `PATH`。

## 5. 这一轮确认下来的事实

1. **ConvRot 语义**：权重存旋转基，激活也乘同一个 256 宽 Hadamard，`(x·H)(W·H)ᵀ = x·Wᵀ`；
2. **量化细节必须逐项照抄**：`scale = max|x|/127`（下限 1e-30）、**round-half-to-even**、clamp ±127；
3. **缩放顺序影响最后一位**：必须 `(acc→f32) * sx` → `* sw` → `+ bias`；
4. **rocWMMA 是可行的张量核心入口**：`rocwmma/rocwmma.hpp` 在 gfx1100 上支持 int8 + int32 累加，自动处理寄存器布局，省掉自己猜 fragment 排列的风险；
5. **自研 kernel 安全**：本机跑 2048³ 的 int8 GEMM 无异常。危险的是 hipBLASLt 的大形状启发式路径，不是自定义 kernel。

## 6. 下一步

- **给 WMMA kernel 加 LDS 暂存 + 双缓冲**，把 18 TFLOPS 往 40+ 推（对标 hipBLASLt 的同时避免它的崩溃路径）；
- **NVFP4 反量化**（文本编码器要用），同样 numpy 对拍；
- **DiT 单个 block 前向**（attention + 门控 MLP + 3D RoPE + packed layout），继续三级推进。

> 注意：本仓库的 GPU 测试**只允许小形状**。hipBLASLt 的大形状路径已把本机驱动跑挂过一次，见 [ROCm开发环境.md](./ROCm开发环境.md) §3。
