# Source this file to use the portable ROCm/HIP SDK from this repository.
#   . .\rocm-env.ps1
#
# Installed SDKs (no admin, no driver change; the Adrenalin driver already ships amdhip64_7.dll):
#   ROCm 10.2.0  ->  rocm\sdk-10.2\Lib\site-packages\{_rocm_sdk_core,_rocm_sdk_devel,_rocm_sdk_libraries}
#                    installed from stable.repo.amd.com/rocm/whl-next as pip wheels (win_amd64, device-gfx1100)
#   ROCm  7.9.0  ->  rocm\therock   (legacy TheRock tarball, kept as fallback)

$ROOT = $PSScriptRoot
$ROCM_VER = '10.2'

$SP = Join-Path $ROOT 'rocm\sdk-10.2\Lib\site-packages'
$CORE = Join-Path $SP '_rocm_sdk_core'
$DEVEL = Join-Path $SP '_rocm_sdk_devel'
$LIBS = Join-Path $SP '_rocm_sdk_libraries'

if (-not (Test-Path (Join-Path $DEVEL 'bin\hipcc.exe'))) {
    # Fallback: the older all-in-one tarball install.
    $LEGACY = Join-Path $ROOT 'rocm\therock'
    if (-not (Test-Path (Join-Path $LEGACY 'bin\hipcc.exe'))) {
        throw "No ROCm installation found (looked for $DEVEL and $LEGACY)"
    }
    $ROCM_VER = '7.9'
    $env:HIP_PATH = $LEGACY
    $env:ROCM_PATH = $LEGACY
    $env:HIP_DEVICE_LIB_PATH = Join-Path $LEGACY 'lib\llvm\amdgcn\bitcode'
    foreach ($p in @((Join-Path $LEGACY 'bin'), (Join-Path $LEGACY 'lib'))) {
        if (($env:PATH -split ';') -notcontains $p) { $env:PATH = "$p;$env:PATH" }
    }
} else {
    # HIP_PATH must be the devel tree: that is where hipcc's clang, headers and import libs live.
    $env:HIP_PATH = $DEVEL
    $env:ROCM_PATH = $SP
    $env:HIP_DEVICE_LIB_PATH = Join-Path $DEVEL 'lib\llvm\amdgcn\bitcode'

    # devel first (compiler + .lib import libraries), then the runtime DLLs, then the BLAS/kernel pack.
    foreach ($p in @((Join-Path $DEVEL 'bin'), (Join-Path $CORE 'bin'), (Join-Path $LIBS 'bin'))) {
        if (($env:PATH -split ';') -notcontains $p) { $env:PATH = "$p;$env:PATH" }
    }
}

$env:HIP_PLATFORM = 'amd'
# hipcc defaults to gfx906 unless told otherwise.
$env:HIP_OFFLOAD_ARCH = 'gfx1100'
# Default to device 0 when unset: RX 7900 GRE is the expected HIP device.
if (-not $env:HIP_VISIBLE_DEVICES) { $env:HIP_VISIBLE_DEVICES = '0' }

Write-Host "ROCm $ROCM_VER ready: HIP_PATH=$env:HIP_PATH"
