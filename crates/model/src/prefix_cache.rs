//! Longest-prefix index over token sequences with an LRU byte budget: the bookkeeping of a
//! prefix cache, whatever a snapshot holds (a CPU state clone, a parked GPU slot, host copies…).
//!
//! Entries are keyed by `(scope, tokens)`. A lookup hashes every prefix of the query once and
//! probes the lengths that some entry has, longest first; a hash hit is confirmed by comparing
//! the tokens, so collisions cost time, never correctness.

use std::collections::{BTreeMap, HashMap};

/// FxHash multiplier (rustc's hasher): fast mixing, collisions are checked anyway.
const HASH_MULTIPLIER: u64 = 0x517c_c1b7_2722_0a95;
const HASH_ROTATION: u32 = 5;

fn mix(hash: u64, value: u64) -> u64 {
    (hash.rotate_left(HASH_ROTATION) ^ value).wrapping_mul(HASH_MULTIPLIER)
}

fn scope_hash(scope: &str) -> u64 {
    scope.bytes().fold(mix(0, scope.len() as u64), |h, b| mix(h, u64::from(b)))
}

/// Hash of the empty prefix and of every prefix of `tokens` (`tokens.len() + 1` values).
fn prefix_hashes(scope: &str, tokens: &[u32]) -> Vec<u64> {
    let mut hashes = Vec::with_capacity(tokens.len() + 1);
    let mut h = scope_hash(scope);
    hashes.push(h);
    for &t in tokens {
        h = mix(h, u64::from(t));
        hashes.push(h);
    }
    hashes
}

struct Entry<V> {
    scope: String,
    tokens: Vec<u32>,
    hash: u64,
    value: V,
    bytes: usize,
    last_used: u64,
}

pub struct PrefixCache<V> {
    budget: usize,
    used: usize,
    /// Logical time of the last insert or hit, for LRU.
    clock: u64,
    next_id: u64,
    entries: HashMap<u64, Entry<V>>,
    /// Key hash → ids of the entries with that hash.
    by_hash: HashMap<u64, Vec<u64>>,
    /// Key length → number of entries of that length.
    lengths: BTreeMap<usize, usize>,
}

impl<V> PrefixCache<V> {
    /// An empty cache holding at most `budget` bytes of snapshots.
    pub fn new(budget: usize) -> Self {
        Self { budget, used: 0, clock: 0, next_id: 0, entries: HashMap::new(), by_hash: HashMap::new(), lengths: BTreeMap::new() }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn used_bytes(&self) -> usize {
        self.used
    }

    /// Stores `value`, the snapshot after reading `tokens`, evicting the least recently used
    /// entries to stay within the budget. An entry with the same key is replaced. Returns false
    /// (and stores nothing) for an empty key or a snapshot larger than the whole budget.
    pub fn insert(&mut self, scope: &str, tokens: Vec<u32>, value: V, bytes: usize) -> bool {
        if tokens.is_empty() || bytes > self.budget {
            return false;
        }
        let hash = *prefix_hashes(scope, &tokens).last().expect("at least the empty prefix");
        if let Some(id) = self.find(hash, scope, &tokens) {
            self.remove(id);
        }
        while self.used + bytes > self.budget {
            let Some(oldest) = self.entries.iter().min_by_key(|(_, e)| e.last_used).map(|(&id, _)| id) else { break };
            self.remove(oldest);
        }
        self.clock += 1;
        let id = self.next_id;
        self.next_id += 1;
        *self.lengths.entry(tokens.len()).or_default() += 1;
        self.by_hash.entry(hash).or_default().push(id);
        self.used += bytes;
        self.entries.insert(id, Entry { scope: scope.to_string(), tokens, hash, value, bytes, last_used: self.clock });
        true
    }

    /// The longest entry of `scope` whose tokens are a prefix of `tokens` (possibly all of
    /// them): its length and value. Marks it as recently used.
    pub fn longest(&mut self, scope: &str, tokens: &[u32]) -> Option<(usize, &V)> {
        if tokens.is_empty() {
            return None;
        }
        let hashes = prefix_hashes(scope, tokens);
        let id = self.lengths.range(1..=tokens.len()).rev().find_map(|(&len, _)| self.find(hashes[len], scope, &tokens[..len]))?;
        self.clock += 1;
        let entry = self.entries.get_mut(&id).expect("indexed entries exist");
        entry.last_used = self.clock;
        Some((entry.tokens.len(), &entry.value))
    }

    fn find(&self, hash: u64, scope: &str, tokens: &[u32]) -> Option<u64> {
        let ids = self.by_hash.get(&hash)?;
        ids.iter().copied().find(|id| {
            let entry = &self.entries[id];
            entry.scope == scope && entry.tokens == tokens
        })
    }

    fn remove(&mut self, id: u64) {
        let Some(entry) = self.entries.remove(&id) else { return };
        self.used -= entry.bytes;
        if let Some(ids) = self.by_hash.get_mut(&entry.hash) {
            ids.retain(|&other| other != id);
            if ids.is_empty() {
                self.by_hash.remove(&entry.hash);
            }
        }
        let len = entry.tokens.len();
        if let Some(count) = self.lengths.get_mut(&len) {
            *count -= 1;
            if *count == 0 {
                self.lengths.remove(&len);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCOPE: &str = "alice";

    fn longest(cache: &mut PrefixCache<&'static str>, scope: &str, tokens: &[u32]) -> Option<(usize, &'static str)> {
        cache.longest(scope, tokens).map(|(len, &v)| (len, v))
    }

    #[test]
    fn finds_the_longest_stored_prefix() {
        let mut cache = PrefixCache::new(100);
        assert!(cache.insert(SCOPE, vec![1, 2], "short", 1));
        assert!(cache.insert(SCOPE, vec![1, 2, 3, 4], "long", 1));
        assert!(cache.insert(SCOPE, vec![1, 2, 9, 9, 9], "other branch", 1));
        assert_eq!(longest(&mut cache, SCOPE, &[1, 2, 3, 4, 5, 6]), Some((4, "long")));
        assert_eq!(longest(&mut cache, SCOPE, &[1, 2, 3, 4]), Some((4, "long")));
        assert_eq!(longest(&mut cache, SCOPE, &[1, 2, 3]), Some((2, "short")));
        assert_eq!(longest(&mut cache, SCOPE, &[1, 2, 9, 9]), Some((2, "short")));
        assert_eq!(longest(&mut cache, SCOPE, &[2, 2, 3, 4]), None);
        assert_eq!(longest(&mut cache, SCOPE, &[]), None);
    }

    #[test]
    fn scopes_are_isolated() {
        let mut cache = PrefixCache::new(100);
        cache.insert(SCOPE, vec![1, 2, 3], "alice", 1);
        assert_eq!(longest(&mut cache, "bob", &[1, 2, 3, 4]), None);
        cache.insert("bob", vec![1, 2], "bob", 1);
        assert_eq!(longest(&mut cache, "bob", &[1, 2, 3, 4]), Some((2, "bob")));
        assert_eq!(longest(&mut cache, SCOPE, &[1, 2, 3, 4]), Some((3, "alice")));
    }

    #[test]
    fn evicts_least_recently_used_within_the_byte_budget() {
        let mut cache = PrefixCache::new(10);
        cache.insert(SCOPE, vec![1], "a", 4);
        cache.insert(SCOPE, vec![2], "b", 4);
        // A hit on `a` makes `b` the oldest.
        assert!(longest(&mut cache, SCOPE, &[1, 5]).is_some());
        cache.insert(SCOPE, vec![3], "c", 4);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.used_bytes(), 8);
        assert_eq!(longest(&mut cache, SCOPE, &[2]), None);
        assert_eq!(longest(&mut cache, SCOPE, &[1]), Some((1, "a")));
        assert_eq!(longest(&mut cache, SCOPE, &[3]), Some((1, "c")));
    }

    #[test]
    fn replaces_a_key_and_rejects_what_cannot_fit() {
        let mut cache = PrefixCache::new(10);
        cache.insert(SCOPE, vec![1, 2], "old", 6);
        cache.insert(SCOPE, vec![1, 2], "new", 7);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.used_bytes(), 7);
        assert_eq!(longest(&mut cache, SCOPE, &[1, 2]), Some((2, "new")));
        assert!(!cache.insert(SCOPE, vec![3], "huge", 11));
        assert!(!cache.insert(SCOPE, Vec::new(), "empty", 1));
        assert_eq!(longest(&mut cache, SCOPE, &[1, 2]), Some((2, "new")));
    }
}
