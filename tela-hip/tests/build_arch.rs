//! Exercise both build routes on either host, without compiling the other GPU target.
#[allow(dead_code)]
#[path = "../build.rs"]
mod build;
use build::{arch_sources, target_arch};

#[test]
fn linux_defaults_to_dot4_and_windows_to_wmma() {
    assert_eq!(target_arch(true, None), "gfx1030");
    assert_eq!(target_arch(false, None), "gfx1100");
    for linux in [true, false] {
        for arch in ["gfx1030", "gfx1100"] {
            assert_eq!(target_arch(linux, Some(arch)), arch);
        }
    }
}

#[test]
fn kernel_sets_are_disjoint() {
    let dot4 = arch_sources("gfx1030", true);
    assert_eq!(
        dot4,
        [
            "csrc/convrot_gemm_dot4.hip",
            "csrc/unsupported_wmma.hip",
            "csrc/comfy_kitchen/sage_attention/sage_attn_gfx103x.hip",
            "csrc/image_rdna2.hip",
        ]
    );
    assert_eq!(arch_sources("gfx1030", false), &dot4[..2]);
    let wmma = arch_sources("gfx1100", false);
    assert_eq!(wmma, arch_sources("gfx1100", true));
    assert!(wmma.contains(&"csrc/convrot_gemm_wmma.hip"));
    assert!(wmma.contains(&"csrc/convrot_gemm_lds.hip"));
    assert!(wmma.contains(&"csrc/video_gemm.hip"));
    assert!(wmma.iter().any(|s| s.starts_with("csrc/comfy_kitchen/")));
    assert!(wmma.iter().all(|s| !dot4.contains(s)));
}

#[test]
#[should_panic(expected = "unsupported HIP_OFFLOAD_ARCH")]
fn typo_cannot_fall_through_to_wmma() {
    target_arch(true, Some("gfx103O"));
}
