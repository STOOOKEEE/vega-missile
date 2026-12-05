//! Verbatim matching of special (control / user-defined) tokens inside raw text.

/// A text fragment: either plain text to pre-tokenize or an already resolved special token.
#[derive(Debug, PartialEq, Eq)]
pub enum Fragment<'t> {
    Text(&'t str),
    Special(u32),
}

struct SpecialToken {
    text: String,
    id: u32,
    /// Control tokens are only recognised when the caller asks for it; user-defined ones always.
    needs_parse_special: bool,
}

const BYTE_COUNT: usize = 256;

pub struct SpecialMatcher {
    /// Sorted longest first so that the longest token starting at a position wins.
    tokens: Vec<SpecialToken>,
    /// Bytes that start at least one special token (cheap pre-filter for the scan).
    is_first_byte: [bool; BYTE_COUNT],
}

impl SpecialMatcher {
    /// `entries` are `(text, id, needs_parse_special)`; empty texts are ignored.
    pub fn new(entries: impl IntoIterator<Item = (String, u32, bool)>) -> Self {
        let mut tokens: Vec<SpecialToken> = entries
            .into_iter()
            .filter(|(text, _, _)| !text.is_empty())
            .map(|(text, id, needs_parse_special)| SpecialToken { text, id, needs_parse_special })
            .collect();
        tokens.sort_by(|a, b| b.text.len().cmp(&a.text.len()).then(a.id.cmp(&b.id)));
        let mut is_first_byte = [false; BYTE_COUNT];
        for token in &tokens {
            is_first_byte[usize::from(token.text.as_bytes()[0])] = true;
        }
        Self { tokens, is_first_byte }
    }

    pub fn id_of(&self, text: &str) -> Option<u32> {
        self.tokens.iter().find(|t| t.text == text).map(|t| t.id)
    }

    /// Splits `text` around the leftmost-longest special token occurrences.
    pub fn partition<'t>(&self, text: &'t str, parse_special: bool) -> Vec<Fragment<'t>> {
        let mut fragments = Vec::new();
        let mut plain_start = 0;
        let mut pos = 0;
        while pos < text.len() {
            match self.match_at(&text[pos..], parse_special) {
                Some(token) => {
                    if plain_start < pos {
                        fragments.push(Fragment::Text(&text[plain_start..pos]));
                    }
                    fragments.push(Fragment::Special(token.id));
                    pos += token.text.len();
                    plain_start = pos;
                }
                None => pos += utf8_len(text.as_bytes()[pos]),
            }
        }
        if plain_start < text.len() {
            fragments.push(Fragment::Text(&text[plain_start..]));
        }
        fragments
    }

    fn match_at(&self, rest: &str, parse_special: bool) -> Option<&SpecialToken> {
        if !self.is_first_byte[usize::from(rest.as_bytes()[0])] {
            return None;
        }
        self.tokens
            .iter()
            .filter(|t| parse_special || !t.needs_parse_special)
            .find(|t| rest.starts_with(t.text.as_str()))
    }
}

/// Length of the UTF-8 sequence introduced by `lead` (only called on char boundaries).
fn utf8_len(lead: u8) -> usize {
    match lead.leading_ones() {
        0 => 1,
        n => n as usize,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matcher() -> SpecialMatcher {
        SpecialMatcher::new([
            ("<|im_start|>".into(), 10, true),
            ("<|im".into(), 11, true),
            ("<user>".into(), 12, false),
        ])
    }

    #[test]
    fn prefers_longest_token() {
        let parts = matcher().partition("a<|im_start|>é<|imx", true);
        assert_eq!(
            parts,
            [Fragment::Text("a"), Fragment::Special(10), Fragment::Text("é"), Fragment::Special(11), Fragment::Text("x")]
        );
    }

    #[test]
    fn control_tokens_need_parse_special() {
        let parts = matcher().partition("<|im_start|><user>", false);
        assert_eq!(parts, [Fragment::Text("<|im_start|>"), Fragment::Special(12)]);
    }
}
