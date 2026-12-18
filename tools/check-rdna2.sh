#!/usr/bin/env bash
# Linux ROCm. Run on an idle gfx1030 (HIP ordinal 0). No model required.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-check}" in
    check|bench) mode=${1:-check} ;;
    *) echo "Usage: $0 [check|bench]" >&2; exit 2 ;;
esac
if pgrep -x 'tela-image|tela|rdna2_bench' >/dev/null; then
    echo "A Tela process is running. Run this check separately on an idle GPU." >&2
    exit 1
fi
export HIP_OFFLOAD_ARCH=gfx1030
export HIP_PATH=${HIP_PATH:-/opt/rocm}
export HIP_HEADERS=${HIP_HEADERS:-$HIP_PATH}
export LD_LIBRARY_PATH="$HIP_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
clang="$HIP_PATH/lib/llvm/bin/clang++"
flags=(-O3 -std=c++17 -x hip --offload-arch=gfx1030 --hip-path="$HIP_HEADERS" -I"$HIP_HEADERS/include")
bitcode="$HIP_PATH/lib/llvm/amdgcn/bitcode"
if [[ -d $bitcode ]]; then flags+=(--rocm-device-lib-path="$bitcode"); fi
root=${RDNA2_OUT:-target/rdna2}
mkdir -p "$root"
out=$(mktemp -d "$root/run.XXXXXXXX")
fixture="$out/convrot_small.safetensors"
python3 tools/make_convrot_fixture.py --out "$fixture"
"$clang" --version
for name in tools/rdna2_bench.hip tela-hip/csrc/convrot_gemm_dot4.hip tela-hip/csrc/gemm_small_m.hip; do
    file=${name##*/}
    "$clang" "${flags[@]}" --cuda-device-only -S "$name" -o "$out/${file%.hip}.s"
done
for op in 'v_fmac?_f32' v_pk_fma_f16 'v_dot2c?_f32_f16' 'v_dot4c?_i32_i8' v_dot8_i32_i4 ds_read; do
    grep -Em1 "$op" "$out/rdna2_bench.s" || { echo "Missing $op" >&2; exit 1; }
done
for kernel in convrot_gemm_dot4 gemm_small_m; do
    grep -Em1 'v_dot4c?_i32_i8' "$out/$kernel.s" || { echo "Missing DOT4 in $kernel" >&2; exit 1; }
done
"$clang" "${flags[@]}" -c tools/rdna2_bench.hip -o "$out/rdna2_bench.o"
"$clang" "$out/rdna2_bench.o" -L"$HIP_PATH/lib" -lamdhip64 -o "$out/rdna2_bench"
cargo_args=(--manifest-path tela-hip/Cargo.toml --release --locked)
cargo test "${cargo_args[@]}" --lib dot4 -- --include-ignored --nocapture --test-threads=1
cargo run "${cargo_args[@]}" --bin convrot-gpu-check -- "$fixture"
TELA_GPU=1 cargo test "${cargo_args[@]}" --test small_m --test text_pipeline --test plain_quant --test w4a8 -- --test-threads=1
if [[ $mode == bench ]]; then
    "$out/rdna2_bench" | tee "$out/results.txt"
fi
