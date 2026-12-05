//! GPT-2 byte-level mapping: every byte is represented by one printable Unicode char.

use std::collections::HashMap;

const BYTE_COUNT: usize = 256;
/// First code point used for bytes that are not printable as themselves.
const REMAP_BASE: u32 = 256;

fn is_self_mapped(byte: u8) -> bool {
    matches!(byte, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF)
}

/// Char representing each byte, indexed by byte value.
pub fn byte_chars() -> [char; BYTE_COUNT] {
    let mut chars = ['\0'; BYTE_COUNT];
    let mut next_remap = REMAP_BASE;
    for (byte, slot) in (0..=u8::MAX).zip(chars.iter_mut()) {
        let code = if is_self_mapped(byte) {
            u32::from(byte)
        } else {
            let code = next_remap;
            next_remap += 1;
            code
        };
        *slot = char::from_u32(code).expect("byte-level code points are valid chars");
    }
    chars
}

/// Reverse table: byte-level char -> byte.
pub struct ByteUnicode {
    to_byte: HashMap<char, u8>,
}

impl ByteUnicode {
    pub fn new() -> Self {
        let to_byte = byte_chars().into_iter().zip(0..=u8::MAX).collect();
        Self { to_byte }
    }

    /// Converts a byte-level token string back to raw bytes; `None` if a char is not in the table.
    pub fn decode(&self, text: &str) -> Option<Vec<u8>> {
        text.chars().map(|c| self.to_byte.get(&c).copied()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_every_byte() {
        let table = ByteUnicode::new();
        for (byte, c) in (0..=u8::MAX).zip(byte_chars()) {
            let text = c.to_string();
            assert_eq!(table.decode(&text), Some(vec![byte]));
        }
    }

    #[test]
    fn matches_gpt2_well_known_chars() {
        let chars = byte_chars();
        assert_eq!(chars[usize::from(b' ')], 'Ġ');
        assert_eq!(chars[usize::from(b'\n')], 'Ċ');
        assert_eq!(chars[usize::from(b'a')], 'a');
    }
}
