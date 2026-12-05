//! Prompt lookup drafting: when the last few tokens already appeared earlier in the context,
//! propose what followed them. Free to compute, and long accepted runs on code, edits and
//! quotes (llmx reaches 277 tok/s on code edits with it).

/// Token history and n-gram search window.
pub struct PromptLookup {
    history: Vec<u32>,
    min_ngram: usize,
    max_ngram: usize,
}

impl PromptLookup {
    /// Suffixes of `max_ngram` down to `min_ngram` tokens are searched (longest first).
    pub fn new(min_ngram: usize, max_ngram: usize) -> Self {
        Self { history: Vec::new(), min_ngram: min_ngram.max(1), max_ngram: max_ngram.max(min_ngram.max(1)) }
    }

    pub fn push(&mut self, tokens: &[u32]) {
        self.history.extend_from_slice(tokens);
    }

    /// Up to `n` tokens that followed the most recent earlier occurrence of the longest suffix.
    pub fn propose(&self, n: usize) -> Vec<u32> {
        self.search(&self.history, n)
    }

    /// Like [`Self::propose`] with `next` appended to the history (the token about to be fed).
    pub fn propose_after(&self, next: u32, n: usize) -> Vec<u32> {
        let mut history = self.history.clone();
        history.push(next);
        self.search(&history, n)
    }

    fn search(&self, history: &[u32], n: usize) -> Vec<u32> {
        let len = history.len();
        for size in (self.min_ngram..=self.max_ngram.min(len.saturating_sub(1))).rev() {
            let suffix = &history[len - size..];
            let found = (0..len - size).rev().find(|&i| &history[i..i + size] == suffix);
            if let Some(start) = found {
                let from = start + size;
                return history[from..(from + n).min(len)].to_vec();
            }
        }
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proposes_what_followed_the_suffix() {
        let mut l = PromptLookup::new(2, 4);
        l.push(&[1, 2, 3, 4, 5, 9, 2, 3]);
        assert_eq!(l.propose(3), vec![4, 5, 9]);
    }

    #[test]
    fn prefers_the_longest_and_latest_match() {
        let mut l = PromptLookup::new(1, 3);
        l.push(&[7, 1, 2, 8, 0, 1, 2, 9, 5, 1, 2]);
        assert_eq!(l.propose(2), vec![9, 5]);
    }

    #[test]
    fn nothing_without_a_repeat() {
        let mut l = PromptLookup::new(2, 4);
        l.push(&[1, 2, 3, 4]);
        assert!(l.propose(4).is_empty());
    }
}
