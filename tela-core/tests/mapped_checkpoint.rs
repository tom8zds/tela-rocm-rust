//! Memory-mapped access to a real checkpoint: the "host RAM is the weight tier" primitive.
//!
//! Opens the 19.5 GiB image DiT in place (no copy), checks the header, and pulls one
//! block's quantized weight through the mapping. Then it re-runs the dequantization on
//! those bytes and compares against the numpy golden produced from the same tensor.
//!
//! The checkpoint path comes from `TELA_IMAGE_DIT`; when it is unset or missing the test
//! reports that it skipped instead of failing, so the suite still runs on other machines.

use std::path::PathBuf;

use tela_core::convrot::{hadamard256, ConvRotInt8Linear};
use tela_core::{MappedSafeTensors, SafeTensors};

fn checkpoint_path() -> Option<PathBuf> {
    let p = std::env::var("TELA_IMAGE_DIT").map(PathBuf::from).ok()?;
    if p.exists() {
        Some(p)
    } else {
        None
    }
}

fn slice_fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("reference")
        .join("fixtures")
        .join("real_w4a8_slice.safetensors")
}

#[test]
fn mapped_checkpoint_matches_the_slice_golden() {
    let Some(path) = checkpoint_path() else {
        println!("skipped: set TELA_IMAGE_DIT to the image DiT safetensors path");
        return;
    };

    let st = MappedSafeTensors::open(&path).expect("open the checkpoint");
    println!(
        "mapped {}: {} tensors, {:.2} GiB of payload",
        path.display(),
        st.tensor_count(),
        st.payload_bytes() as f64 / 2f64.powi(30)
    );

    // The header must agree with what the dump script reported.
    let qkv = st.meta("blocks.0.attn.qkv_proj.weight").expect("qkv weight");
    assert_eq!(qkv.shape, vec![21504, 5376], "unexpected qkv shape");
    assert_eq!(st.meta("blocks.49.mlp.fc2.weight").unwrap().shape, vec![5376, 14336]);
    assert_eq!(st.meta("final_layer.video_out.weight").unwrap().shape, vec![576, 5376]);

    // Pull the first rows through the mapping and dequantize exactly like the golden does.
    let rows = 32usize;
    let k = qkv.shape[1];
    let codes = st.i8_rows("blocks.0.attn.qkv_proj.weight", rows).expect("rows");
    let scale_full = st.f32("blocks.0.attn.qkv_proj.weight_scale").expect("scales");
    let scale = scale_full[..rows].to_vec();

    let golden_st = SafeTensors::open(slice_fixture()).expect(
        "fixture; run: python tools/make_real_slice_fixture.py <checkpoint> --rows 32",
    );
    let golden = golden_st.f32("w").unwrap();

    let h = hadamard256();
    let lin = ConvRotInt8Linear::new(codes, scale, None, rows, k);
    let w = lin.dequant(&h);

    let mismatches = w.iter().zip(golden.iter()).filter(|(a, b)| a != b).count();
    println!(
        "mapped dequant of blocks.0.attn.qkv_proj ({} rows x {}): {} mismatches / {}",
        rows,
        k,
        mismatches,
        w.len()
    );
    assert_eq!(mismatches, 0, "mapped read + dequant diverged from the real golden");
}
