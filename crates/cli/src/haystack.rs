//! Long-context recall prompt: synthetic filler text of a given token length with three
//! "needles" (secret codes) at 10 %, 50 % and 90 % of its depth, then a question asking for the
//! three codes and a small product (the model must still reason at the end of the context).

use missile_model::sampling::Rng;
use missile_tokenizer::Tokenizer;

const SUBJECTS: &[&str] = &["The old farmer", "A young engineer", "The tired captain", "Our neighbour", "The quiet student", "A travelling merchant", "The village baker", "An elderly painter"];
const VERBS: &[&str] = &["carried", "repaired", "described", "sold", "painted", "measured", "forgot", "borrowed"];
const OBJECTS: &[&str] = &["a basket of apples", "the wooden bridge", "an old map", "a broken clock", "three silver coins", "the morning newspaper", "a box of letters", "the green bicycle"];
const PLACES: &[&str] = &["near the river", "behind the station", "at the market", "on the hill", "in the library", "by the harbour", "under the bridge", "in the garden"];
const DOORS: [&str; 3] = ["red", "green", "blue"];
const DEPTHS: [f32; 3] = [0.1, 0.5, 0.9];
const CODE_MIN: u32 = 100_000;
const CODE_SPAN: u32 = 900_000;
/// The product asked after the codes.
const FACTORS: (u32, u32) = (17, 23);

pub struct Needle {
    pub door: &'static str,
    pub code: u32,
    /// Token offset of the needle sentence in the haystack.
    pub token: usize,
}

pub struct Haystack {
    /// Filler with the needles, then the question.
    pub text: String,
    /// Tokens of `text` (filler and needles counted sentence by sentence).
    pub tokens: usize,
    pub needles: Vec<Needle>,
}

/// Recall of one answer.
#[derive(Debug, PartialEq, Eq)]
pub struct Recall {
    pub codes_found: usize,
    pub codes: usize,
    pub product_ok: bool,
}

fn pick<'a>(rng: &mut Rng, words: &[&'a str]) -> &'a str {
    words[((rng.next_f32() * words.len() as f32) as usize).min(words.len() - 1)]
}

fn needle_sentence(door: &str, code: u32) -> String {
    format!(" The secret code for the {door} door is {code}.")
}

fn question() -> String {
    let doors = DOORS.join(", the ");
    format!(
        "\n\nRead the text above. What are the secret codes for the {doors} door? Also, what is {} times {}? Reply with the four numbers separated by commas and nothing else.",
        FACTORS.0, FACTORS.1
    )
}

/// Builds about `filler_tokens` tokens of filler (exact up to the last sentence), with the
/// needles inserted when the running token count passes each depth.
pub fn build(tokenizer: &Tokenizer, filler_tokens: usize, seed: u64) -> Haystack {
    let mut rng = Rng::new(seed);
    let codes: Vec<u32> = DOORS.iter().map(|_| CODE_MIN + (rng.next_f32() * CODE_SPAN as f32) as u32).collect();
    let count = |s: &str| tokenizer.encode(s, false).len();
    let mut text = String::new();
    let mut tokens = 0;
    let mut needles = Vec::new();
    while tokens < filler_tokens {
        let next = needles.len();
        if next < DOORS.len() && tokens as f32 >= DEPTHS[next] * filler_tokens as f32 {
            let sentence = needle_sentence(DOORS[next], codes[next]);
            needles.push(Needle { door: DOORS[next], code: codes[next], token: tokens });
            tokens += count(&sentence);
            text.push_str(&sentence);
            continue;
        }
        let sentence = format!(" {} {} {} {}.", pick(&mut rng, SUBJECTS), pick(&mut rng, VERBS), pick(&mut rng, OBJECTS), pick(&mut rng, PLACES));
        tokens += count(&sentence);
        text.push_str(&sentence);
    }
    let question = question();
    tokens += count(&question);
    text.push_str(&question);
    Haystack { text, tokens, needles }
}

/// Which codes (and the product) appear in `answer`.
pub fn check(answer: &str, haystack: &Haystack) -> Recall {
    Recall {
        codes_found: haystack.needles.iter().filter(|n| answer.contains(&n.code.to_string())).count(),
        codes: haystack.needles.len(),
        product_ok: answer.contains(&(FACTORS.0 * FACTORS.1).to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn tokenizer() -> Option<Tokenizer> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-qwen4/tiny-qwen4-f32.gguf");
        if !path.exists() {
            println!("skipping: {} missing (scripts/make_tiny_qwen4.py)", path.display());
            return None;
        }
        Some(Tokenizer::from_gguf(&missile_gguf::GgufModel::open_single(&path).expect("open")).expect("tokenizer"))
    }

    #[test]
    fn needles_sit_at_their_depths_and_counts_are_exact() {
        let Some(tok) = tokenizer() else { return };
        const FILLER: usize = 2000;
        let h = build(&tok, FILLER, 7);
        assert_eq!(h.needles.len(), DOORS.len());
        for (n, depth) in h.needles.iter().zip(DEPTHS) {
            let at = n.token as f32 / FILLER as f32;
            assert!((at - depth).abs() < 0.02, "{} door at {at}, expected {depth}", n.door);
            assert!(h.text.contains(&needle_sentence(n.door, n.code)));
        }
        assert_eq!(tok.encode(&h.text, false).len(), h.tokens, "sentence-wise count equals the whole text's");
        assert!(h.tokens >= FILLER);
    }

    #[test]
    fn check_finds_codes_and_product() {
        let h = Haystack {
            text: String::new(),
            tokens: 0,
            needles: vec![Needle { door: "red", code: 123456, token: 0 }, Needle { door: "green", code: 654321, token: 0 }],
        };
        assert_eq!(check("123456, 999999, 391", &h), Recall { codes_found: 1, codes: 2, product_ok: true });
        assert_eq!(check("654321,123456,390", &h), Recall { codes_found: 2, codes: 2, product_ok: false });
    }
}
