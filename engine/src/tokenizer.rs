//! Inkling 2 tokenizer: GPT-2 byte-level BPE with the GPT-4o (o200k) pre-tokenizer, `ignore_merges`
//! (a pre-token that is already a vocabulary entry is emitted whole), no BOS, and 60 control tokens
//! (`<|message_user|>`, `<|content_thinking|>`, ...) that are matched in the raw text before anything else.
//! Same behaviour as llama.cpp's `LLAMA_VOCAB_PRE_TYPE_GPT4O` path for `tokenizer.ggml.pre = inkling2`.

use crate::gguf::{Gguf, Value};
use anyhow::{bail, Context, Result};
use fancy_regex::Regex;
use rustc_hash::FxHashMap;
use std::sync::Mutex;

/// Qwen 3.5 / Qwen4 pre-tokenizer (`tokenizer.ggml.pre` = qwen35 / qwen4): the Qwen2 pattern with marks (\p{M})
/// joined to letters; case-insensitive contractions written out, as fancy_regex and llama.cpp both match them.
const PATTERN_QWEN: &str = concat!(
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
);
/// The o200k pre-tokenizer pattern, as in Inkling's tokenizer.json.
const PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
);

pub struct Tokenizer {
    tokens: Vec<String>,
    special: Vec<bool>,
    /// byte-level string -> id
    ids: FxHashMap<String, u32>,
    /// (left id, right id) -> (rank, merged id)
    merges: FxHashMap<(u32, u32), (u32, u32)>,
    /// control tokens, longest first, for the raw-text pass
    specials: Vec<(String, u32)>,
    re: Regex,
    /// Inkling (o200k): a whole pre-token that is a vocabulary entry is one token. Qwen: plain rank-ordered BPE.
    ignore_merges: bool,
    /// first bytes of the control tokens
    special_lead: [bool; 256],
    byte_char: [char; 256],
    char_byte: FxHashMap<char, u8>,
    cache: Mutex<FxHashMap<String, Vec<u32>>>,
    pub eos: u32,
}

/// GPT-2's reversible byte -> printable unicode char map.
fn byte_chars() -> [char; 256] {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out = ['\0'; 256];
    for (b, c) in bs.into_iter().zip(cs) {
        out[b as usize] = char::from_u32(c).unwrap();
    }
    out
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let strs = |k: &str| -> Result<Vec<String>> {
            g.get(k)
                .and_then(Value::as_arr)
                .with_context(|| format!("missing {k}"))?
                .iter()
                .map(|v| v.as_str().map(str::to_owned).context("non-string entry"))
                .collect()
        };
        if g.get("tokenizer.ggml.model").and_then(Value::as_str) != Some("gpt2") {
            bail!("only gpt2-style BPE vocabularies are supported");
        }
        let tokens = strs("tokenizer.ggml.tokens")?;
        let types: Vec<u64> = g
            .get("tokenizer.ggml.token_type")
            .and_then(Value::as_arr)
            .context("missing token_type")?
            .iter()
            .map(|v| v.as_u64().unwrap_or(1))
            .collect();
        let ids: FxHashMap<String, u32> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let mut merges = FxHashMap::default();
        for (rank, m) in strs("tokenizer.ggml.merges")?.iter().enumerate() {
            let (a, b) = m.split_once(' ').with_context(|| format!("bad merge {m:?}"))?;
            if let (Some(&l), Some(&r), Some(&out)) = (ids.get(a), ids.get(b), ids.get(&format!("{a}{b}"))) {
                merges.entry((l, r)).or_insert((rank as u32, out));
            }
        }
        // control (3) and user-defined (4) tokens are matched literally in the text
        let mut specials: Vec<(String, u32)> = types
            .iter()
            .enumerate()
            .filter(|(_, &t)| t == 3 || t == 4)
            .map(|(i, _)| (tokens[i].clone(), i as u32))
            .collect();
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let byte_char = byte_chars();
        let char_byte = byte_char.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        let eos = g.get("tokenizer.ggml.eos_token_id").and_then(Value::as_u64).unwrap_or(0) as u32;
        let special = types.iter().map(|&t| t == 3 || t == 4).collect();
        let pre = g.get("tokenizer.ggml.pre").and_then(Value::as_str).unwrap_or("");
        let (pattern, ignore_merges) = match pre {
            "qwen4" | "qwen35" => (PATTERN_QWEN, false),
            "inkling2" | "gpt-4o" => (PATTERN, true),
            p => bail!("pre-tokenizer {p:?} is not one Inkcpp implements (qwen4, inkling2)"),
        };
        // first bytes of the control tokens: the raw-text scan only runs when one of them is present
        let mut special_lead = [false; 256];
        for (s, _) in &specials {
            if let Some(&b) = s.as_bytes().first() {
                special_lead[b as usize] = true;
            }
        }
        Ok(Self {
            tokens,
            special,
            ids,
            merges,
            specials,
            re: Regex::new(pattern)?,
            ignore_merges,
            special_lead,
            byte_char,
            char_byte,
            cache: Mutex::new(FxHashMap::default()),
            eos,
        })
    }

    pub fn n_vocab(&self) -> usize {
        self.tokens.len()
    }

    /// Text -> token ids. `parse_special`: control tokens written in the text become their ids (chat templates).
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3);
        if !parse_special {
            self.encode_plain(text, &mut out);
            return out;
        }
        let mut rest = text;
        while !rest.is_empty() {
            // earliest special token occurrence (longest wins at the same position)
            let mut hit: Option<(usize, &str, u32)> = None;
            // only scan when a byte that starts some control token is present (Inkling's all start with "<|",
            // Qwen's include `<think>`)
            if rest.bytes().any(|b| self.special_lead[b as usize]) {
                for (s, id) in &self.specials {
                    if let Some(p) = rest.find(s.as_str()) {
                        if hit.map_or(true, |(hp, hs, _)| p < hp || (p == hp && s.len() > hs.len())) {
                            hit = Some((p, s, *id));
                        }
                    }
                }
            }
            match hit {
                Some((p, s, id)) => {
                    self.encode_plain(&rest[..p], &mut out);
                    out.push(id);
                    rest = &rest[p + s.len()..];
                }
                None => {
                    self.encode_plain(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        for m in self.re.find_iter(text) {
            let Ok(m) = m else { continue };
            self.encode_word(m.as_str(), out);
        }
    }

    fn encode_word(&self, word: &str, out: &mut Vec<u32>) {
        if let Some(v) = self.cache.lock().unwrap().get(word) {
            out.extend_from_slice(v);
            return;
        }
        let mapped: String = word.bytes().map(|b| self.byte_char[b as usize]).collect();
        // ignore_merges: a whole pre-token that is a vocabulary entry is one token
        let ids = if let Some(&id) = self.ids.get(&mapped).filter(|_| self.ignore_merges) {
            vec![id]
        } else {
            self.bpe(&mapped)
        };
        out.extend_from_slice(&ids);
        if word.len() < 64 {
            self.cache.lock().unwrap().insert(word.to_owned(), ids);
        }
    }

    /// Classic rank-ordered BPE over the byte-level symbols of one pre-token.
    fn bpe(&self, mapped: &str) -> Vec<u32> {
        let mut syms: Vec<u32> = mapped
            .chars()
            .map(|c| {
                let mut b = [0u8; 4];
                *self.ids.get(c.encode_utf8(&mut b) as &str).expect("every byte char is in the vocabulary")
            })
            .collect();
        loop {
            let mut best: Option<(u32, usize, u32)> = None; // (rank, position, merged id)
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&(rank, id)) = self.merges.get(&(syms[i], syms[i + 1])) {
                    if best.map_or(true, |(br, _, _)| rank < br) {
                        best = Some((rank, i, id));
                    }
                }
            }
            let Some((_, i, id)) = best else { break };
            syms[i] = id;
            syms.remove(i + 1);
        }
        syms
    }

    /// Token id -> raw bytes (control tokens as their literal text).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let t = &self.tokens[id as usize];
        if self.special[id as usize] {
            return t.as_bytes().to_vec();
        }
        t.chars().map(|c| self.char_byte.get(&c).copied().unwrap_or(b'?')).collect()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&i| self.token_bytes(i)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}
