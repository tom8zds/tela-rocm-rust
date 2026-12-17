//! Byte-level BPE tokenizer (Qwen2/3 family), matching the `qwen35_tokenizer` files that
//! ship with ComfyUI.
//!
//! The pipeline is: pretokenize with the Qwen regex split, map each pretoken's bytes
//! through the GPT-2 byte encoder, then apply the merge ranks from `merges.txt`.
//!
//! The pretokenizer is written as a hand scanner instead of a regex so the Rust port keeps
//! no regex dependency and the `\s+(?!\S)` lookahead behaves exactly like the Python one.

use std::collections::HashMap;
use std::path::Path;

pub struct BpeTokenizer {
    vocab: HashMap<String, u32>,
    ranks: HashMap<(String, String), u32>,
    /// GPT-2's byte -> printable-unicode mapping.
    byte_to_char: Vec<char>,
}

impl BpeTokenizer {
    /// Load from a directory holding `vocab.json` and `merges.txt`.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref();
        let vocab_json = std::fs::read_to_string(dir.join("vocab.json"))
            .map_err(|e| format!("vocab.json: {e}"))?;
        let vocab: HashMap<String, u32> =
            serde_json::from_str(&vocab_json).map_err(|e| format!("vocab.json parse: {e}"))?;

        let merges_txt = std::fs::read_to_string(dir.join("merges.txt"))
            .map_err(|e| format!("merges.txt: {e}"))?;
        let mut ranks = HashMap::new();
        let mut rank = 0u32;
        for line in merges_txt.lines() {
            if line.starts_with("#version") || line.trim().is_empty() {
                continue;
            }
            if let Some((a, b)) = line.split_once(' ') {
                ranks.insert((a.to_string(), b.to_string()), rank);
                rank += 1;
            }
        }
        Ok(Self { vocab, ranks, byte_to_char: bytes_to_unicode() })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Encode `text` into token ids (no special tokens added).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        for piece in pretokenize(text) {
            let mapped: String = piece
                .bytes()
                .map(|b| self.byte_to_char[b as usize])
                .collect();
            for piece in self.bpe(mapped) {
                if let Some(&id) = self.vocab.get(&piece) {
                    ids.push(id);
                }
            }
        }
        ids
    }

    fn bpe(&self, word: String) -> Vec<String> {
        if word.is_empty() {
            return Vec::new();
        }
        let mut parts: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..parts.len().saturating_sub(1) {
                if let Some(&r) = self.ranks.get(&(parts[i].clone(), parts[i + 1].clone())) {
                    if best.map_or(true, |(br, _)| r < br) {
                        best = Some((r, i));
                    }
                }
            }
            let Some((_, at)) = best else { break };
            let merged = format!("{}{}", parts[at], parts[at + 1]);
            parts.splice(at..at + 2, [merged]);
        }
        parts
    }
}

/// GPT-2's reversible byte -> unicode table.
fn bytes_to_unicode() -> Vec<char> {
    let mut table: Vec<char> = Vec::with_capacity(256);
    let mut bs: Vec<u8> = (b'!'..=b'~').collect();
    bs.extend(b'\xa1'..=b'\xac');
    bs.extend(b'\xae'..=b'\xff');
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u32..256 {
        if !cs.contains(&b) {
            cs.push(b + 256);
            let _ = n;
            n += 1;
        }
    }
    n = 0;
    for b in 0u32..256 {
        if bs.contains(&(b as u8)) {
            table.push(char::from_u32(b).unwrap());
        } else {
            table.push(char::from_u32(256 + n).unwrap());
            n += 1;
        }
    }
    table
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

fn is_number(c: char) -> bool {
    c.is_numeric()
}

fn is_space(c: char) -> bool {
    c.is_whitespace()
}

/// The Qwen regex alternation, applied greedily left to right:
///
/// ```text
/// (?i:'s|'t|'re|'ve|'m|'ll|'d)
/// | [^\r\n\p{L}\p{N}]?\p{L}+
/// | \p{N}
/// |  ?[^\s\p{L}\p{N}]+[\r\n]*
/// | \s*[\r\n]+
/// | \s+(?!\S)
/// | \s+
/// ```
pub fn pretokenize(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let start = i;
        // 1. contractions
        if chars[i] == '\'' {
            let rest: String = chars[i..(i + 4).min(chars.len())].iter().collect();
            let lower = rest.to_lowercase();
            let mut matched = 0usize;
            for pat in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"] {
                if lower.starts_with(pat) {
                    matched = pat.len();
                    break;
                }
            }
            if matched > 0 {
                i += matched;
                out.push(chars[start..i].iter().collect());
                continue;
            }
        }
        // 2. optional single non-letter/digit/CR/LF, then letters
        {
            let mut j = i;
            if !is_letter(chars[j]) && !is_number(chars[j]) && chars[j] != '\r' && chars[j] != '\n' {
                // only if a letter follows
                if j + 1 < chars.len() && is_letter(chars[j + 1]) {
                    j += 1;
                }
            }
            if j < chars.len() && is_letter(chars[j]) {
                while j < chars.len() && is_letter(chars[j]) {
                    j += 1;
                }
                i = j;
                out.push(chars[start..i].iter().collect());
                continue;
            }
        }
        // 3. single digit
        if is_number(chars[i]) {
            i += 1;
            out.push(chars[start..i].iter().collect());
            continue;
        }
        // 4. optional space, then a run of non-space/non-letter/non-digit, then newlines
        {
            let mut j = i;
            if chars[j] == ' ' {
                j += 1;
            }
            let run_start = j;
            while j < chars.len()
                && !is_space(chars[j])
                && !is_letter(chars[j])
                && !is_number(chars[j])
            {
                j += 1;
            }
            if j > run_start {
                while j < chars.len() && (chars[j] == '\r' || chars[j] == '\n') {
                    j += 1;
                }
                i = j;
                out.push(chars[start..i].iter().collect());
                continue;
            }
        }
        // 5/6/7. whitespace runs, with the `\s+(?!\S)` case falling back to the same split
        if is_space(chars[i]) {
            let mut j = i;
            while j < chars.len() && is_space(chars[j]) {
                j += 1;
            }
            // `\s*[\r\n]+` first: if the run contains a newline, stop after the last one.
            if chars[i..j].iter().any(|&c| c == '\r' || c == '\n') {
                let mut k = i;
                let mut last_nl = i;
                while k < j {
                    if chars[k] == '\r' || chars[k] == '\n' {
                        last_nl = k;
                    }
                    k += 1;
                }
                i = last_nl + 1;
            } else if j < chars.len() && !is_space(chars[j]) && j - i >= 2 {
                // `\s+(?!\S)`: with a non-space following, leave the last space to the
                // next alternative (the lookahead only permits whitespace or end-of-text).
                i = j - 1;
            } else {
                i = j;
            }
            out.push(chars[start..i].iter().collect());
            continue;
        }
        // Fallback: single char.
        i += 1;
        out.push(chars[start..i].iter().collect());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_table_is_a_bijection() {
        let t = bytes_to_unicode();
        assert_eq!(t.len(), 256);
        let mut sorted: Vec<char> = t.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), 256, "byte table must be injective");
    }

    #[test]
    fn pretokenizer_splits_words_and_punctuation() {
        assert_eq!(pretokenize("Hello, world!"), vec!["Hello", ",", " world", "!"]);
        assert_eq!(pretokenize("a1 b2"), vec!["a", "1", " b", "2"]);
    }
}

