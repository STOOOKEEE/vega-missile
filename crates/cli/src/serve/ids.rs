//! Unique ids (`chatcmpl-…`, `call_…`) and default seeds, without a random-number dependency.

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// A fresh, unpredictable-enough 64-bit value: std's randomly keyed hasher over a counter.
pub fn fresh_u64() -> u64 {
    RandomState::new().hash_one(COUNTER.fetch_add(1, Ordering::Relaxed))
}

pub fn completion_id() -> String {
    format!("chatcmpl-{:016x}", fresh_u64())
}

pub fn tool_call_id() -> String {
    format!("call_{:016x}", fresh_u64())
}

/// Unix time in seconds (`created`).
pub fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}
