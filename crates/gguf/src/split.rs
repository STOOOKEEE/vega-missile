//! llama.cpp split naming: `<prefix>-%05d-of-%05d.gguf` (1-based index).

use std::path::{Path, PathBuf};

const SPLIT_DIGITS: usize = 5;
const EXTENSION: &str = ".gguf";
const OF_SEPARATOR: &str = "-of-";

/// Paths of every part of the split set `path` belongs to, in order, or
/// `None` if the file name does not follow the split naming.
pub(crate) fn split_paths(path: &Path) -> Option<Vec<PathBuf>> {
    let file_name = path.file_name()?.to_str()?;
    let (prefix, count) = parse_split_name(file_name)?;
    let dir = path.parent().unwrap_or(Path::new(""));
    Some(
        (1..=count)
            .map(|index| dir.join(split_file_name(prefix, index, count)))
            .collect(),
    )
}

/// `(prefix, part count)` of a split file name.
fn parse_split_name(file_name: &str) -> Option<(&str, usize)> {
    let stem = file_name.strip_suffix(EXTENSION)?;
    let (head, count) = split_digits_suffix(stem)?;
    let head = head.strip_suffix(OF_SEPARATOR)?;
    let (head, index) = split_digits_suffix(head)?;
    let prefix = head.strip_suffix('-')?;
    (index >= 1 && index <= count).then_some((prefix, count))
}

/// Splits `s` into (rest, value) where value is its last `SPLIT_DIGITS` digits.
fn split_digits_suffix(s: &str) -> Option<(&str, usize)> {
    let at = s.len().checked_sub(SPLIT_DIGITS)?;
    let digits = s.get(at..)?;
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((&s[..at], digits.parse().ok()?))
}

fn split_file_name(prefix: &str, index: usize, count: usize) -> String {
    format!(
        "{prefix}-{index:0width$}-of-{count:0width$}{EXTENSION}",
        width = SPLIT_DIGITS
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_split_names() {
        assert_eq!(
            parse_split_name("Qwen4-35B-Q8_0-00002-of-00003.gguf"),
            Some(("Qwen4-35B-Q8_0", 3))
        );
        assert_eq!(parse_split_name("model.gguf"), None);
        assert_eq!(parse_split_name("m-00004-of-00003.gguf"), None);
        assert_eq!(parse_split_name("m-0001-of-00003.gguf"), None);
    }

    #[test]
    fn lists_every_part() {
        let parts = split_paths(Path::new("/x/m-00002-of-00002.gguf")).unwrap();
        assert_eq!(
            parts,
            vec![
                PathBuf::from("/x/m-00001-of-00002.gguf"),
                PathBuf::from("/x/m-00002-of-00002.gguf")
            ]
        );
    }
}
