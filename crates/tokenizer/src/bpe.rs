//! Byte-level BPE over token ids, priority-queue merge (same result as HF `tokenizers`).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use anyhow::{bail, Context, Result};

use crate::byte_unicode::ByteUnicode;

const BYTE_COUNT: usize = 256;
/// Marks the absence of a neighbour in the symbol linked list.
const NONE: usize = usize::MAX;

#[derive(Clone, Copy)]
struct Merge {
    rank: u32,
    merged: u32,
}

/// Merge table keyed by the (left, right) token-id pair.
pub struct MergeTable {
    byte_tokens: [u32; BYTE_COUNT],
    merges: HashMap<(u32, u32), Merge>,
}

impl MergeTable {
    /// `merges` are GGUF/HF lines `"left right"` in byte-level text, ordered by priority.
    pub fn new<S: AsRef<str>>(
        merges: &[S],
        byte_unicode: &ByteUnicode,
        lookup: impl Fn(&[u8]) -> Option<u32>,
    ) -> Result<Self> {
        let mut byte_tokens = [0u32; BYTE_COUNT];
        for (byte, slot) in (0..=u8::MAX).zip(byte_tokens.iter_mut()) {
            *slot = lookup(&[byte]).with_context(|| format!("vocabulary lacks byte token {byte:#04x}"))?;
        }
        let mut table = HashMap::with_capacity(merges.len());
        for (rank, line) in merges.iter().enumerate() {
            let line = line.as_ref();
            let (left, right) = parse_merge(line, byte_unicode)?;
            let ids = (lookup(&left), lookup(&right), lookup(&[left, right].concat()));
            let (Some(l), Some(r), Some(merged)) = ids else {
                bail!("merge {rank} {line:?} references a token missing from the vocabulary");
            };
            let rank = u32::try_from(rank).context("too many merges")?;
            table.entry((l, r)).or_insert(Merge { rank, merged });
        }
        Ok(Self { byte_tokens, merges: table })
    }

    /// Applies the merges to the raw bytes of one pre-token word and appends the ids to `out`.
    pub fn encode_word(&self, word: &[u8], out: &mut Vec<u32>) {
        let mut symbols: Vec<Symbol> = word
            .iter()
            .enumerate()
            .map(|(i, &b)| Symbol {
                id: self.byte_tokens[usize::from(b)],
                prev: i.checked_sub(1).unwrap_or(NONE),
                next: if i + 1 < word.len() { i + 1 } else { NONE },
            })
            .collect();
        let mut queue = BinaryHeap::new();
        for left in 0..symbols.len().saturating_sub(1) {
            self.push_pair(&symbols, left, &mut queue);
        }
        while let Some(Reverse(candidate)) = queue.pop() {
            if !candidate.is_current(&symbols) {
                continue;
            }
            let right = symbols[candidate.left].next;
            let after = symbols[right].next;
            symbols[candidate.left].id = candidate.merged;
            symbols[candidate.left].next = after;
            symbols[right].id = DEAD;
            if after != NONE {
                symbols[after].prev = candidate.left;
                self.push_pair(&symbols, candidate.left, &mut queue);
            }
            let prev = symbols[candidate.left].prev;
            if prev != NONE {
                self.push_pair(&symbols, prev, &mut queue);
            }
        }
        out.extend(symbols.iter().filter(|s| s.id != DEAD).map(|s| s.id));
    }

    fn push_pair(&self, symbols: &[Symbol], left: usize, queue: &mut BinaryHeap<Reverse<Candidate>>) {
        let right = symbols[left].next;
        let pair = (symbols[left].id, symbols[right].id);
        if let Some(merge) = self.merges.get(&pair) {
            queue.push(Reverse(Candidate {
                rank: merge.rank,
                left,
                left_id: pair.0,
                right_id: pair.1,
                merged: merge.merged,
            }));
        }
    }
}

/// Id given to symbols absorbed by a merge (never a real token: vocabularies are far smaller).
const DEAD: u32 = u32::MAX;

struct Symbol {
    id: u32,
    prev: usize,
    next: usize,
}

/// Ordered by rank, then leftmost position.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Candidate {
    rank: u32,
    left: usize,
    left_id: u32,
    right_id: u32,
    merged: u32,
}

impl Candidate {
    /// A queued pair is stale once either side has been merged into something else.
    fn is_current(&self, symbols: &[Symbol]) -> bool {
        let left = &symbols[self.left];
        left.id == self.left_id && left.next != NONE && symbols[left.next].id == self.right_id
    }
}

fn parse_merge(line: &str, byte_unicode: &ByteUnicode) -> Result<(Vec<u8>, Vec<u8>)> {
    let (left, right) = line
        .split_once(' ')
        .with_context(|| format!("malformed merge {line:?}"))?;
    let decode = |part: &str| {
        byte_unicode
            .decode(part)
            .with_context(|| format!("merge {line:?} is not byte-level text"))
    };
    Ok((decode(left)?, decode(right)?))
}
