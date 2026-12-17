use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Locate the ROCm/HIP installation and compile the HIP translation unit with hipcc.
fn hip_root() -> PathBuf {
    if let Ok(p) = env::var("HIP_PATH") {
        if Path::new(&p).join("bin").join("hipcc.exe").exists() {
            return PathBuf::from(p);
        }
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(p) = env::var("TELA_ROCM_ROOT") {
        candidates.push(PathBuf::from(p));
    }
    candidates.push(PathBuf::from(r"C:\Program Files\AMD\ROCm"));
    for base in candidates {
        let base = Path::new(&base);
        if base.join("bin").join("hipcc.exe").exists() {
            return base.to_path_buf();
        }
        if let Ok(rd) = std::fs::read_dir(base) {
            for e in rd.flatten() {
                let p = e.path();
                if p.join("bin").join("hipcc.exe").exists() {
                    return p;
                }
            }
        }
    }
    panic!("hipcc.exe not found: set HIP_PATH to the ROCm/HIP installation root");
}

fn amd_gpu_arch(hipcc: &Path) -> String {
    // Ask the runtime for the arch of the first visible device.
    let hipinfo = hipcc.parent().unwrap().join("hipInfo.exe");
    if hipinfo.exists() {
        if let Ok(out) = Command::new(&hipinfo).output() {
            let text = String::from_utf8_lossy(&out.stdout);
            for line in text.lines() {
                let line = line.trim();
                if let Some(rest) = line.strip_prefix("gcnArchName:") {
                    let arch = rest.trim().split(':').next().unwrap_or("").trim();
                    if !arch.is_empty() {
                        return arch.to_string();
                    }
                }
            }
        }
    }
    "gfx1100".to_string()
}

fn main() {
    let root = hip_root();
    let hipcc = root.join("bin").join("hipcc.exe");
    let arch = env::var("HIP_OFFLOAD_ARCH").unwrap_or_else(|_| amd_gpu_arch(&hipcc));

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let src = PathBuf::from("csrc/vecadd.hip");
    let obj = out_dir.join("vecadd.obj");

    println!("cargo:rerun-if-changed=csrc/vecadd.hip");
    println!("cargo:rerun-if-env-changed=HIP_PATH");
    println!("cargo:rerun-if-env-changed=TELA_ROCM_ROOT");
    println!("cargo:rerun-if-env-changed=TELA_HIPBLASLT_DIR");
    println!("cargo:rerun-if-env-changed=HIP_OFFLOAD_ARCH");
    println!("cargo:rustc-env=HIP_PROBE_ROOT={}", root.display());
    println!("cargo:rustc-env=HIP_PROBE_ARCH={}", arch);

    let device_lib = root.join("lib").join("llvm").join("amdgcn").join("bitcode");
    let status = Command::new(&hipcc)
        .args(["-O3", "-std=c++17"])
        .arg(format!("--offload-arch={arch}"))
        .arg(format!("--rocm-device-lib-path={}", device_lib.display()))
        .args(["-c"])
        .arg(&src)
        .arg("-o")
        .arg(&obj)
        .env("HIP_PATH", &root)
        .status()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", hipcc.display()));
    assert!(status.success(), "hipcc failed");

    // Runtime import library + the kernel object.
    println!(
        "cargo:rustc-link-search=native={}",
        root.join("lib").display()
    );
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    println!("cargo:rustc-link-arg={}", obj.display());

    // hipBLASLt ships only a GNU import library (libhipblaslt.dll.a); the harness
    // keeps an MSVC-compatible copy named hipblaslt.lib next to it.
    let blaslt_dir = env::var("TELA_HIPBLASLT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| root.join("lib"));
    if blaslt_dir.join("hipblaslt.lib").exists() {
        println!("cargo:rustc-link-search=native={}", blaslt_dir.display());
        println!("cargo:rustc-link-lib=dylib=hipblaslt");
    }
}
