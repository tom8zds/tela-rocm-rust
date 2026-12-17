//! BPE tokenizer parity against the real Qwen tokenizer (via `tokenizers`).
//!
//!   python tools/make_tokenizer_fixture.py

use std::path::PathBuf;

use tela_core::tokenizer::BpeTokenizer;
use tela_core::SafeTensors;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("reference")
        .join("fixtures")
        .join("tokenizer.safetensors")
}

fn tokenizer_dir() -> PathBuf {
    PathBuf::from(r"C:\models\text_encoders\qwen25_tokenizer")
}

#[test]
fn tokenizer_matches_the_reference_ids() {
    let dir = tokenizer_dir();
    if !dir.join("vocab.json").exists() {
        println!("skipped: tokenizer files not found at {}", dir.display());
        return;
    }
    let tok = BpeTokenizer::from_dir(&dir).expect("load tokenizer");
    let fx = SafeTensors::open(fixture()).expect("fixture; run tools/make_tokenizer_fixture.py");

    let ids = fx.i32("ids").unwrap();
    let lengths = fx.i32("lengths").unwrap();
    // The fixture stores the prompts NUL-joined; read them back as bytes.
    let bytes = fx.bytes("texts").expect("texts as bytes");
    let prompts: Vec<&str> = bytes
        .split(|&b| b == 0)
        .map(|s| std::str::from_utf8(s).unwrap_or(""))
        .collect();

    let mut offset = 0usize;
    let mut failures = 0usize;
    for (i, prompt) in prompts.iter().enumerate() {
        if i >= lengths.len() {
            break;
        }
        let want_len = lengths[i] as usize;
        let want = &ids[offset..offset + want_len];
        offset += want_len;

        let got = tok.encode(prompt);
        let got_u32: Vec<u32> = want.iter().map(|&v| v as u32).collect();
        if got != got_u32 {
            failures += 1;
            println!("MISMATCH for {prompt:?}\n  rust  : {got:?}\n  tokens: {got_u32:?}");
        }
    }
    println!("tokenizer: {} prompts, {failures} mismatches", prompts.len());
    assert_eq!(failures, 0, "tokenizer disagrees with the reference");
}

