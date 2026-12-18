use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Locate a Windows ROCm installation. Linux uses the ROCm tree selected by HIP_PATH.
fn hip_root(needs_wmma: bool) -> PathBuf {
    if let Ok(p) = env::var("HIP_PATH") {
        let root = Path::new(&p);
        if root.join("bin").join("hipcc.exe").exists()
            && (!needs_wmma
                || root
                    .join("include")
                    .join("rocwmma")
                    .join("rocwmma.hpp")
                    .exists())
        {
            return PathBuf::from(p);
        }
    }

    let mut candidates = Vec::new();
    if let Ok(p) = env::var("TELA_ROCM_ROOT") {
        candidates.push(PathBuf::from(p));
    }
    candidates.push(PathBuf::from(r"C:\Program Files\AMD\ROCm"));

    for root in candidates {
        if root.join("bin").join("hipcc.exe").exists() {
            return root;
        }
    }

    panic!("hipcc.exe not found: set HIP_PATH or TELA_ROCM_ROOT to the ROCm installation");
}

pub(crate) fn target_arch(linux: bool, requested: Option<&str>) -> &'static str {
    match requested {
        Some("gfx1030") => "gfx1030",
        Some("gfx1100") => "gfx1100",
        Some(other) => {
            panic!("unsupported HIP_OFFLOAD_ARCH={other:?}, expected gfx1030 or gfx1100")
        }
        None if linux => "gfx1030",
        None => "gfx1100",
    }
}

pub(crate) fn arch_sources(arch: &str, linux: bool) -> Vec<&'static str> {
    let mut sources = Vec::new();
    if arch == "gfx1030" {
        sources.extend(["csrc/convrot_gemm_dot4.hip", "csrc/unsupported_wmma.hip"]);
        if linux {
            sources.extend([
                "csrc/comfy_kitchen/sage_attention/sage_attn_gfx103x.hip",
                "csrc/image_rdna2.hip",
            ]);
        }
    } else {
        sources.extend([
            "csrc/convrot_gemm_wmma.hip",
            "csrc/convrot_gemm_lds.hip",
            "csrc/video_gemm.hip",
        ]);
    }

    if arch == "gfx1100" {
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

    sources
}

fn main() {
    let linux = env::var("CARGO_CFG_TARGET_OS").unwrap() == "linux";
    let requested = env::var_os("HIP_OFFLOAD_ARCH");
    let arch = target_arch(
        linux,
        requested
            .as_ref()
            .map(|v| v.to_str().expect("invalid HIP_OFFLOAD_ARCH")),
    );
    let rdna2 = arch == "gfx1030";

    println!("cargo:rustc-check-cfg=cfg(tela_gfx1030)");
    if rdna2 {
        println!("cargo:rustc-cfg=tela_gfx1030");
    }

    let (root, compiler, headers) = if linux {
        println!("cargo:rerun-if-env-changed=HIP_HEADERS");
        let root = PathBuf::from(env::var_os("HIP_PATH").unwrap_or_else(|| "/opt/rocm".into()));
        let headers = env::var_os("HIP_HEADERS")
            .map(PathBuf::from)
            .unwrap_or_else(|| root.clone());
        let clang = root.join("lib/llvm/bin/clang++");
        (root, clang, headers)
    } else {
        let root = hip_root(!rdna2);
        let compiler = root.join("bin/hipcc.exe");
        (root.clone(), compiler, root)
    };

    println!("cargo:rustc-env=TELA_COMPILED_ARCH={arch}");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    // Common kernels are shared by RDNA2 and RDNA3. Architecture-specific GEMM
    // translation units are selected below: RDNA2 uses predicated DOT4 and
    // explicit WMMA stubs; gfx1100 uses rocWMMA/WMMA implementations.
    let mut sources = vec![
        "csrc/convrot_gemm.hip",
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
        "csrc/video_decode.hip",
        "csrc/video_encode.hip",
        "csrc/audio_decode.hip",
        "csrc/relayvsr.hip",
        "csrc/seedvr2.hip",
        "csrc/audio_encode.hip",
        "csrc/video_inpaint.hip",
        "csrc/latent_upscaler.hip",
    ];
    sources.push("csrc/video_kitchen.hip");
    sources.push("csrc/video_lora.hip");

    if arch == "gfx1100" {
        println!("cargo:rerun-if-changed=csrc/comfy_kitchen");
    }
    if linux && rdna2 {
        println!("cargo:rerun-if-changed=csrc/comfy_kitchen/mma_gfx103x.h");
        println!("cargo:rerun-if-changed=csrc/comfy_kitchen/sage_attention/sage_attn_gfx103x.h");
    }
    sources.extend(arch_sources(arch, linux));

    let mut objects = Vec::with_capacity(sources.len());
    for source in sources {
        let source = PathBuf::from(source);
        let stem = source.file_stem().unwrap().to_string_lossy().to_string();
        let object = out_dir.join(format!("{stem}.obj"));
        println!("cargo:rerun-if-changed={}", source.display());

        let device_lib = root.join("lib").join("llvm").join("amdgcn").join("bitcode");
        let mut command = Command::new(&compiler);
        if linux {
            command
                .args(["-x", "hip", "-fPIC"])
                .arg(format!("--hip-path={}", headers.display()));
        }
        command
            .args(["-O3", "-std=c++17"])
            .arg(format!("--offload-arch={arch}"))
            .arg(format!("-I{}", headers.join("include").display()));

        if arch == "gfx1100"
            && matches!(
                stem.as_str(),
                "attn_int8" | "attn_bf16" | "convrot_gemm_lds" | "video_gemm" | "video_encode"
            )
        {
            command.arg("-DTELA_GFX1100");
        }
        if matches!(stem.as_str(), "video_kitchen" | "video_lora") && arch == "gfx1100" {
            command.arg("-DTELA_GFX1100");
        }
        if rdna2 && stem == "sage_attn_gfx103x" {
            command.arg("-mno-wavefrontsize64");
        } else if source.starts_with("csrc/comfy_kitchen") {
            command.args([
                "-Icsrc/comfy_kitchen",
                "-ffast-math",
                "-mno-wavefrontsize64",
            ]);
        }
        if device_lib.exists() {
            command.arg(format!("--rocm-device-lib-path={}", device_lib.display()));
        }

        let status = command
            .args(["-c"])
            .arg(&source)
            .arg("-o")
            .arg(&object)
            .env("HIP_PATH", &root)
            .status()
            .unwrap_or_else(|error| panic!("failed to run {}: {error}", compiler.display()));
        assert!(
            status.success(),
            "HIP compiler failed for {}",
            source.display()
        );
        objects.push(object);
    }

    println!("cargo:rerun-if-env-changed=HIP_PATH");
    println!("cargo:rerun-if-env-changed=TELA_ROCM_ROOT");
    println!("cargo:rerun-if-env-changed=HIP_OFFLOAD_ARCH");

    println!(
        "cargo:rustc-link-search=native={}",
        root.join("lib").display()
    );
    if linux {
        let archive = out_dir.join("libtela_hip_kernels.a");
        // llvm-ar replaces members by name. Never carry stale objects across targets.
        if archive.exists() {
            std::fs::remove_file(&archive).expect("remove previous HIP kernel archive");
        }
        let status = Command::new(root.join("lib/llvm/bin/llvm-ar"))
            .arg("rcs")
            .arg(&archive)
            .args(&objects)
            .status()
            .expect("run llvm-ar");
        assert!(status.success(), "could not archive HIP kernels");
        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=tela_hip_kernels");
        println!("cargo:rustc-link-lib=dylib=stdc++");
        println!("cargo:rustc-link-lib=dylib=amdhip64");
        return;
    }

    println!("cargo:rustc-link-lib=dylib=amdhip64");
    for object in objects {
        println!("cargo:rustc-link-arg={}", object.display());
    }
}
