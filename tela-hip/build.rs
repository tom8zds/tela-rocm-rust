use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Locate the ROCm/HIP installation and compile the HIP translation unit with hipcc.
fn hip_root() -> PathBuf {
    // Prefer a tree that actually ships rocWMMA: an inherited HIP_PATH may point at an
    // older ROCm that has no rocwmma headers.
    if let Ok(p) = env::var("HIP_PATH") {
        let root = Path::new(&p);
        if root.join("bin").join("hipcc.exe").exists()
            && root
                .join("include")
                .join("rocwmma")
                .join("rocwmma.hpp")
                .exists()
        {
            return PathBuf::from(p);
        }
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(p) = env::var("TELA_ROCM_ROOT") {
        candidates.push(PathBuf::from(p));
    }
    candidates.push(PathBuf::from(r"C:\Program Files\AMD\ROCm"));
    for base in candidates {
        if base.join("bin").join("hipcc.exe").exists() {
            return base;
        }
    }
    panic!("hipcc.exe not found: set HIP_PATH to the ROCm installation root");
}

fn main() {
    let root = hip_root();
    let hipcc = root.join("bin").join("hipcc.exe");
    let arch = env::var("HIP_OFFLOAD_ARCH").unwrap_or_else(|_| "gfx1100".to_string());

    println!("cargo:rustc-env=TELA_COMPILED_ARCH={arch}");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let mut sources = vec![
        "csrc/convrot_gemm.hip",
        "csrc/convrot_gemm_wmma.hip",
        "csrc/convrot_gemm_lds.hip",
        "csrc/convrot_prep.hip",
        "csrc/block_ops.hip",
        "csrc/attn.hip",
        "csrc/attn_int8.hip",
        "csrc/attn_bf16.hip",
        "csrc/qk_rope.hip",
        "csrc/convrot_epilogue.hip",
        "csrc/vae_ops.hip",
        "csrc/gemm_small_m.hip",
        "csrc/w4a8.hip",
        "csrc/edit_ops.hip",
        "csrc/reference.hip",
        "csrc/device_info.hip",
        "csrc/video_int4.hip",
        "csrc/video_io.hip",
        "csrc/video_gemm.hip",
        "csrc/video_decode.hip",
        "csrc/video_encode.hip",
        "csrc/audio_decode.hip",
    ];
    sources.push("csrc/video_kitchen.hip");
    sources.push("csrc/video_lora.hip");
    sources.push("csrc/relayvsr.hip");
    sources.push("csrc/seedvr2.hip");
    sources.push("csrc/audio_encode.hip");
    sources.push("csrc/video_inpaint.hip");
    sources.push("csrc/latent_upscaler.hip");
    if arch == "gfx1100" {
        println!("cargo:rerun-if-changed=csrc/comfy_kitchen");
        sources.extend([
            "csrc/comfy_kitchen/sage_attention/int8_attn.hip",
            "csrc/comfy_kitchen/sage_attention/quant_qk_int8.hip",
            "csrc/comfy_kitchen/sage_attention/quant_v_int8.hip",
            "csrc/comfy_kitchen/sage_attention/sol_attn.hip",
            "csrc/comfy_kitchen/sage_attention/sol_attn_preprocess.hip",
            "csrc/comfy_kitchen/sage_attention/sol_attn_vtranspose.hip",
            "csrc/comfy_kitchen/sage_attention/sol_attn_route.hip",
            "csrc/comfy_kitchen/sage_attention/sol_attn_exact.hip",
            "csrc/comfy_kitchen/sage_attention/sol_attn_token.hip",
            "csrc/comfy_kitchen/sage_attention/sol_attn_producer.hip",
        ]);
    }
    let mut objs = Vec::new();

    for src in sources {
        let src = PathBuf::from(src);
        let stem = src.file_stem().unwrap().to_string_lossy().to_string();
        let obj = out_dir.join(format!("{stem}.obj"));
        println!("cargo:rerun-if-changed={}", src.display());

        // The portable dist does not register its device bitcode with clang.
        let device_lib = root.join("lib").join("llvm").join("amdgcn").join("bitcode");
        let mut cmd = Command::new(&hipcc);
        cmd.args(["-O3", "-std=c++17"])
            .arg(format!("--offload-arch={arch}"))
            .arg(format!("-I{}", root.join("include").display()));
        if arch == "gfx1100"
            && matches!(
                stem.as_ref(),
                "attn_int8" | "attn_bf16" | "convrot_gemm_lds" | "video_gemm" | "video_encode"
            )
        {
            cmd.arg("-DTELA_GFX1100");
        }
        if matches!(stem.as_str(), "video_kitchen" | "video_lora") && arch == "gfx1100" {
            cmd.arg("-DTELA_GFX1100");
        }
        if src.starts_with("csrc/comfy_kitchen") {
            cmd.args([
                "-Icsrc/comfy_kitchen",
                "-ffast-math",
                "-mno-wavefrontsize64",
            ]);
        }
        if device_lib.exists() {
            cmd.arg(format!("--rocm-device-lib-path={}", device_lib.display()));
        }
        let status = cmd
            .args(["-c"])
            .arg(&src)
            .arg("-o")
            .arg(&obj)
            .env("HIP_PATH", &root)
            .status()
            .unwrap_or_else(|e| panic!("failed to run {}: {e}", hipcc.display()));
        assert!(status.success(), "hipcc failed for {}", src.display());
        objs.push(obj);
    }

    println!("cargo:rerun-if-env-changed=HIP_PATH");
    println!("cargo:rerun-if-env-changed=TELA_ROCM_ROOT");
    println!("cargo:rerun-if-env-changed=HIP_OFFLOAD_ARCH");

    println!(
        "cargo:rustc-link-search=native={}",
        root.join("lib").display()
    );
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    for obj in objs {
        println!("cargo:rustc-link-arg={}", obj.display());
    }
}
