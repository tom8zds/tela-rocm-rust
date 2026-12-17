//! Does sigma actually change the per-block modulation?
//!
//! Loads the real curve table and a block's adaln projection and compares the modulation
//! produced for two very different sigmas. If they are identical, the timestep never reaches
//! the network and the sampler cannot denoise.
//!
//!   set TELA_IMAGE_DIT=... ; cargo test --release --test adaln_probe -- --nocapture

use std::path::PathBuf;

use tela_core::adaln::{project_adaln, sample_curve};
use tela_core::MappedSafeTensors;

#[test]
fn sigma_changes_the_modulation() {
    let Ok(path) = std::env::var("TELA_IMAGE_DIT") else {
        println!("skipped: set TELA_IMAGE_DIT");
        return;
    };
    let st = match MappedSafeTensors::open(PathBuf::from(path)) {
        Ok(s) => s,
        Err(e) => {
            println!("skipped: {e}");
            return;
        }
    };
    let table = st.f32_any("adaln_t_table").unwrap();
    let aw = st.f32_any("blocks.0.adaln_proj.linear.weight").unwrap();
    let ab = st.f32_any("blocks.0.adaln_proj.linear.bias").unwrap();
    println!("curve table {} values, adaln {} weights", table.len(), aw.len());

    let hidden = 5376usize;
    let dim = 3 * 6 * hidden;

    let mut previous: Option<(f32, Vec<f32>)> = None;
    for sigma in [1.0f32, 0.9675, 0.75, 0.5, 0.232, 0.0] {
        let t = 1.0 - sigma.max(1e-6);
        let curve = sample_curve(&table, t);
        let mods = project_adaln(&curve, &aw, &ab, dim);
        let sum: f64 = mods.iter().map(|&v| v as f64).sum();
        let norm: f64 = mods.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        let diff = previous
            .as_ref()
            .map(|(_, p)| {
                p.iter()
                    .zip(mods.iter())
                    .map(|(a, b)| (*a as f64 - *b as f64).abs())
                    .fold(0.0f64, f64::max)
            })
            .unwrap_or(f64::NAN);
        println!(
            "sigma={sigma:<7} t={t:<7.4} curve[0..3]={:?} mod_sum={sum:.4} mod_norm={norm:.4} max_diff_from_prev={diff:.6}",
            &curve[..3]
        );
        previous = Some((sigma, mods));
    }
}
