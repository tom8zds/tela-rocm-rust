//! The synthetic measurement processes the entire sequence: nine splits
//! then two full RoPE launches, or a single fused launch per local tile.
use crate::{
    json,
    video_norm::{resident_block, timings},
    Result, Value,
};
use std::io::BufRead;

const MODES: [&str; 4] = ["Split", "Block", "Wave", "Wave4"];

pub(super) fn report(reader: impl BufRead) -> Result<Value> {
    let mut result = None;
    for line in reader.lines() {
        let line = line?;
        if line.contains("TPES_VIDEO_NORM_TILE ") || line.contains("TPES_CK_NORM_BLOCK ") {
            return Err("keep normalization and split/RoPE logs separate".into());
        }
        let (block, raw) = if let Some((_, s)) = line.split_once("TPES_CK_ROPE_BLOCK ") {
            (true, s)
        } else if let Some((_, s)) = line.split_once("TPES_VIDEO_ROPE ") {
            (false, s)
        } else {
            continue;
        };
        let v: Value = serde_json::from_str(raw.trim())?;
        if result.is_some()
            || v["rows"] != 35337
            || v["tile"] != 4096
            || v["heads"] != 56
            || v["dim"] != 128
            || v["rot_dim"] != 96
            || v["elements_per_operand"] != 35337 * 7168
            || v["qkv_exact"] != true
        {
            return Err("invalid or mixed QKV split/RoPE comparisons".into());
        }
        let mut out = if block {
            if v["normalization"] != "Copy" {
                return Err("changed video normalization during RoPE test".into());
            }
            resident_block(&v, MODES)?
        } else {
            if v["input"] != "synthetic-projected-qkv"
                || v["edge_cases"] != 13
                || v["guards"] != true
                || v["short_buffers_checked"] != true
                || v["verified_passes"] != 2
            {
                return Err("incomplete QKV split/RoPE guards or outputs".into());
            }
            json!({"kind":"full_sequence_split_rope_not_a_block","rows":35337,"hip_ms":timings(&v,MODES)?})
        };
        out["qkv_exact"] = json!(true);
        out["elements_per_operand"] = v["elements_per_operand"].clone();
        out["baseline"] = json!(MODES[0]);
        result = Some(out);
    }
    result.ok_or_else(|| "missing split/RoPE comparison".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn log(block: bool) -> String {
        let mut v = if block {
            json!({"input":"fl2va-cat-seed12345-step1-block0","shape":[1312,736,120],"padded":124,
            "width":5376,"elements":35337*5376,"normalization":"Copy","attention":"ck-sol-tiled","gemm":"PanelsQS","ck_packing":"kv-live",
            "reuse_v":true,"scratch_bytes":1966006960,"route_counts":30968,"visits":4281326,"counts_exact":true,"exact":true,"verified_passes":3})
        } else {
            json!({"input":"synthetic-projected-qkv","edge_cases":13,"short_buffers_checked":true,"guards":true,"verified_passes":2})
        };
        for (k, n) in [
            ("rows", 35337),
            ("tile", 4096),
            ("heads", 56),
            ("dim", 128),
            ("rot_dim", 96),
            ("elements_per_operand", 35337 * 7168),
            ("warmup", 5),
            ("runs", 20),
        ] {
            v[k] = json!(n);
        }
        v["qkv_exact"] = json!(true);
        v["timed_checked"] = json!(true);
        v["order"] = json!("balanced4");
        for (i, key) in MODES.iter().enumerate() {
            let mut times = vec![if block { 750. } else { 12. }; 20];
            for t in &mut times[1..] {
                *t -= i as f64;
            }
            v[*key] = json!({"median":-1,"samples":times});
        }
        let tag = if block {
            "TPES_CK_ROPE_BLOCK"
        } else {
            "TPES_VIDEO_ROPE"
        };
        format!("test ... {tag} {v}\n")
    }
    #[test]
    fn paired_rope_stages_have_distinct_scopes() -> Result<()> {
        let stage = log(false);
        let block = log(true);
        assert!(report(
            stage
                .replace(
                    "short_buffers_checked\":true",
                    "short_buffers_checked\":false"
                )
                .as_bytes()
        )
        .is_err());
        let a = report(stage.as_bytes())?;
        let b = report(block.as_bytes())?;
        assert_ne!(a["kind"], b["kind"]);
        assert_eq!(a["hip_ms"]["Split"]["median"], 12.);
        assert_eq!(a["hip_ms"]["Wave4"]["reduction_pct"], 25.);
        assert_eq!(b["hip_ms"]["Wave4"]["faster_rounds"], 19);
        assert_eq!(b["hip_ms"]["Wave"]["paired_median_saving_ms"], 2.);
        assert_eq!(b["exact_block_fraction"], 0.25);
        assert!(report((stage + &block).as_bytes()).is_err());
        Ok(())
    }
    #[test]
    fn refuses_unchecked_ropes_or_changed_block_policy() {
        for block in [false, true] {
            let log = log(block);
            assert!(report(log.repeat(2).as_bytes()).is_err());
            for (a, b) in [
                ("qkv_exact\":true", "qkv_exact\":false"),
                ("rot_dim\":96", "rot_dim\":128"),
                ("Wave4", "Fused"),
                ("samples\":[", "samples\":[0,"),
                if block {
                    ("Copy", "Direct")
                } else {
                    ("guards\":true", "guards\":false")
                },
                if block {
                    ("counts_exact\":true", "counts_exact\":false")
                } else {
                    ("edge_cases\":13", "edge_cases\":12")
                },
            ] {
                assert!(log.contains(a));
                assert!(report(log.replacen(a, b, 1).as_bytes()).is_err(), "{a}");
            }
        }
    }
}
