# ROCm / HIP 开发环境（Windows + RX 7900 GRE / gfx1100）

本文档记录本机 ROCm 开发环境的安装方式、验证证据、日常用法，以及一条**必须遵守的安全红线**（见 §3）。

- 主机：Windows 11 专业版（build 26300），Ryzen 5 5600X，32 GB RAM
- GPU：**AMD Radeon RX 7900 GRE，16 GB，gfx1100（RDNA3）**，驱动 `32.0.32029.2010`
- Rust：1.87.0，`x86_64-pc-windows-msvc`
- 本机账户**没有管理员权限**（Medium 完整性级别）

---

## 1. 装的是什么、为什么这么装

**ROCm 10.2.0**（当前主线；`rocm.docs.amd.com/en/latest` 即 10.2.0）。

| 项目 | 值 |
|---|---|
| 分发形式 | pip wheels（`win_amd64`，含 `device-gfx1100`） |
| 来源 | `https://stable.repo.amd.com/rocm/whl-next/` |
| 安装位置 | `<repo>\rocm\sdk-10.2`（Python venv） |
| HIP 版本 | 7.17.26434 |
| 编译器 | AMD clang 24.0.0git |
| hipBLASLt | 1.5.0（`version=100500`） |

装进 venv 的四个包：

| 包 | 体积 | 内容 |
|---|---:|---|
| `rocm-sdk-core` | 830 MB | HIP 运行时、`hipcc.exe` / `hipInfo.exe` / `hipconfig.exe`、`amdhip64_7.dll` |
| `rocm-sdk-devel` | 673 MB | clang、头文件、`.lib` 导入库、`libhipblaslt.dll.a` |
| `rocm-sdk-device-gfx1100` | 214 MB | gfx1100 内核包（`.kpack`） |
| `rocm-sdk-libraries` | 125 MB | rocBLAS / hipBLASLt / MIOpen 等 DLL |

**为什么不用官方 HIP SDK 安装器**：它只有安装器形态，需要管理员（UAC），并且会**把显卡驱动替换成 AMD Radeon Software PRO**。本机驱动本身已自带 HIP 运行时（`System32\amdhip64_7.dll`），所以只缺编译侧，pip 包正好补齐，且**不写驱动、不要管理员**。

官方 Windows 安装文档目前仍停在 7.2（页面标注 *legacy documentation*），而 ROCm 10.2 的兼容性矩阵明确写着 “Applies to Linux and Windows”、支持 Windows 11 25H2。pip wheels 就是 10.2 在 Windows 上的正规分发方式。

### 1.1 一个容易踩的坑：devel 包里的内嵌 tar

`rocm-sdk-devel` 装完后编译器并不在普通目录里，而是在 `rocm_sdk_devel\_devel.tar`（2.2 GB，**pip 不会自动解开**）。本环境已手工解压到 `site-packages\_rocm_sdk_devel`：

```powershell
tar -xf "$SP\rocm_sdk_devel\_devel.tar" -C $SP
```

解压后 `_rocm_sdk_devel` 约 2.05 GB、9265 个文件。

### 1.2 目录结构与 `HIP_PATH`

```
sdk-10.2\Lib\site-packages\
  _rocm_sdk_core\bin        hipcc.exe  hipInfo.exe  hipconfig.exe  amdhip64_7.dll
  _rocm_sdk_devel\bin       hipcc.exe            <- 编译器侧
  _rocm_sdk_devel\lib       amdhip64.lib  rocblas.lib ...  lib\llvm\bin\clang.exe
  _rocm_sdk_libraries\bin   rocblas.dll  libhipblaslt.dll ...
```

**`HIP_PATH` 必须指向 `_rocm_sdk_devel`**（clang、头文件、导入库都在那里），而不是 `_rocm_sdk_core`。

### 1.3 环境变量

已写入用户级，新终端自动生效：

| 变量 | 值 |
|---|---|
| `HIP_PATH` | `...\sdk-10.2\Lib\site-packages\_rocm_sdk_devel` |
| `HIP_DEVICE_LIB_PATH` | `...\_rocm_sdk_devel\lib\llvm\amdgcn\bitcode` |
| `HIP_OFFLOAD_ARCH` | `gfx1100`（**必须显式给**：hipcc 默认会退到 gfx906） |
| `PATH` | 已前置 devel\bin、core\bin、libraries\bin |

`HIP_DEVICE_LIB_PATH` 是必需的，否则 hipcc 报 `cannot find ROCm device library`。

### 1.4 日常使用

```powershell
. .\rocm-env.ps1                            # 新终端已自动生效，当前终端手动加载
hipInfo                                     # 设备信息
hipcc --offload-arch=gfx1100 -o app.exe app.hip
```

`rocm-env.ps1` 在 10.2 缺失时会自动回退到旧的 `rocm\therock`（ROCm 7.9，见 §5）。

### 1.5 卸载

```powershell
Remove-Item -Recurse -Force '<repo>\rocm\sdk-10.2'
foreach ($n in 'HIP_PATH','ROCM_PATH','HIP_DEVICE_LIB_PATH','HIP_OFFLOAD_ARCH') {
    [Environment]::SetEnvironmentVariable($n, $null, 'User')
}
# 再从用户 PATH 里删掉 ...\sdk-10.2\... 的三个 bin
```

---

## 2. 验证证据

完整验证日志未随仓库分发。

| 验证项 | 结果 |
|---|---|
| `hipInfo` | `AMD Radeon RX 7900 GRE` / `gfx1100` / wave32 / 40 WGP / 64 KB LDS / 15.98 GB |
| `hipconfig` | HIP 7.17.26434，AMD clang 24.0.0git |
| Rust -> `hipcc` -> HIP kernel | vecadd 104 万元素，0 错误 |
| Rust 直接调 hipBLASLt | `create=0 version=100500`（1.5.0） |
| gfx1100 WMMA 内建函数 | bf16 / int8 两种 builtin 均可用，bf16 issue-rate 约 87-92 TFLOPS |
| hipBLASLt GEMM 4096^3 | bf16 68-80 TFLOPS / int8 51-62 TFLOPS（跑批间波动明显） |

---

`b658d56` 修正了 `rust-hip-probe/csrc/wmma_bench.hip` 的历史 INT8 运算量计数。旧实现每轮执行一条 16×16×16 指令，却按四条 16×16×32 计算，分子放大了 8 倍，且各线程块共享一个输出地址。旧 INT8 指令速率不用于 TPES。新版使用独立 wave 输出和逐项校验，BF16、INT8 交替测量。上表的 hipBLASLt 矩阵实测来自另一程序。

## 3. 安全红线：大形状 hipBLASLt GEMM 会把 Windows 驱动搞挂

**这不是理论风险，2026-12-12 已实际发生一次，整机桌面卡死，只能重启。**

在 ROCm 10.2 / hipBLASLt 1.5.0 / gfx1100 / Windows 上：

| 形状 | 结果 |
|---|---|
| `4096x4096x4096` | 正常（bf16 与 int8 都通过） |
| `8192x14336x5376` | 内核启动失败 -> **驱动栈死锁** |
| `8192x28672x5376` | 同上 |
| `8192x14336x1024` | 同上 |
| `1024x1024x5376` | 同上 |

失败形态：`hipExtModuleLaunchKernel failed`（内核名 `Cijk_..._ISA1100`）-> `unspecified launch failure` -> 之后 `hipInfo`、`clinfo` 全部挂起，进程卡在内核态连 `taskkill /F` 都杀不掉 -> **Windows 上计算与显示共用驱动栈，桌面随之卡死**。

**规则**：

1. **不要在这台机器上跑大形状 hipBLASLt 压测**。需要时先备份工作、准备好重启；
2. `rust-hip-probe/csrc/blaslt_bench.hip` 已加硬限制：任何超过 `4096^3` 的工作量直接拒绝，除非显式设 `BLASLT_BENCH_UNSAFE=1`；
3. 真要复现该问题，优先在 **ROCm 7.9**（`rocm\therock`，见 §5）上做——它在同样形状下能正常跑完；
4. 这也意味着：**tela 移植如果直接拿 hipBLASLt 跑 DiT 层，有把用户机器搞挂的风险**。必须显式指定 algo 或自己写 kernel（详见评估报告 §3.3）。

---

## 4. 已知环境限制

| 限制 | 影响 |
|---|---|
| 无管理员权限 | 无法安装官方 HIP SDK 的 VS 插件、ROCgdb 调试器；编译/运行不受影响 |
| 无命令行 profiler | 需自己用 HIP event 计时（`tela-amd` 有实现） |
| WDDM 显存管理 | 分配超限不报错而是落到系统内存（PCIe 速度）；大分配要分块 |
| 16 GB 显存 + 桌面占用 | 实际可用约 13-14 GB |
| 第三方 HIPS/安全软件在跑 | 可能干扰 GPU 驱动调用；若反复异常，可按需临时退出后再试 |

---

## 5. 旧版说明：ROCm 7.9（保留作回退）

`rocm\therock` 是早期装的 TheRock 便携包（`therock-dist-windows-gfx110X-dgpu-7.9.0rc20251008.tar.gz`，2.93 GB，解压 10.5 GB，HIP 7.1.25403 / clang 20.0.0git）。

它**没有** §3 的驱动死锁问题——自带 `hipblaslt-bench` 在 8192x14336x5376、8192x28672x5376 上都能正常跑完（bf16 22.2 ms / 46.7 ms）。如果后续要对大形状做 GEMM 调优，用这一套更安全。

用法：

```powershell
$env:HIP_PATH='<repo>\rocm\therock'
$env:HIP_DEVICE_LIB_PATH="$env:HIP_PATH\lib\llvm\amdgcn\bitcode"
$env:PATH="$env:HIP_PATH\bin;$env:PATH"
```
