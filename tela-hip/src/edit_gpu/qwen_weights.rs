//! Checked absolute byte spans for the seven INT8 projections in Qwen3-VL.
//! The production prefetchers and first-step video diagnostics must consume
//! the same shapes, slots and file offsets without paging in the mapped data.
use tela_core::MappedSafeTensors;

const PROJECTIONS: [(&str, usize, usize); 7] = [
    ("self_attn.q_proj", 8192, 5120),
    ("self_attn.k_proj", 1024, 5120),
    ("self_attn.v_proj", 1024, 5120),
    ("self_attn.o_proj", 5120, 8192),
    ("mlp.gate_proj", 25600, 5120),
    ("mlp.up_proj", 25600, 5120),
    ("mlp.down_proj", 5120, 25600),
];
pub type Ranges = [(usize, usize); 7];

pub fn ranges(te: &MappedSafeTensors, layers: usize) -> Result<Vec<Ranges>, String> {
    let mut all = Vec::new();
    for i in 0..layers {
        let mut layer = [(0, 0); 7];
        for (slot, &(name, rows, cols)) in PROJECTIONS.iter().enumerate() {
            let key = format!("model.layers.{i}.{name}.weight");
            let meta = te.meta(&key).map_err(|e| e.to_string())?;
            if meta.dtype != tela_core::Dtype::I8 || meta.shape != [rows, cols] {
                return Err(format!("expected INT8 {key} with shape [{rows}, {cols}]").into());
            }
            let (off, len) = te.raw_range(&key).map_err(|e| e.to_string())?;
            if len != rows * cols {
                return Err(format!("unexpected byte count for {key}").into());
            }
            layer[slot] = (off, len);
        }
        all.push(layer);
    }
    Ok(all)
}
