//! The drafter's memory: for every target-verified position, the keys and values each draft
//! layer derives from the target features there (never from draft tokens). Only the last
//! `sliding_window` positions can be read.

use std::collections::VecDeque;

use anyhow::{ensure, Result};

/// Keys (normalized, rotated) and values of one position, for every draft layer.
#[derive(Clone)]
pub struct ContextRow {
    pub pos: usize,
    /// Per layer: `n_head_kv × head_dim` keys and values.
    pub kv: Vec<(Vec<f32>, Vec<f32>)>,
}

pub struct ContextCache {
    rows: VecDeque<ContextRow>,
    window: usize,
}

impl ContextCache {
    pub fn new(window: usize) -> Self {
        Self { rows: VecDeque::with_capacity(window + 1), window }
    }

    /// Position the next row must have.
    pub fn next_pos(&self) -> Option<usize> {
        self.rows.back().map(|r| r.pos + 1)
    }

    /// Appends the row of the next position and forgets the ones out of every window.
    pub fn push(&mut self, row: ContextRow) -> Result<()> {
        if let Some(next) = self.next_pos() {
            ensure!(row.pos == next, "context row for position {}, expected {next}", row.pos);
        }
        self.rows.push_back(row);
        while self.rows.len() > self.window {
            self.rows.pop_front();
        }
        Ok(())
    }

    /// The rows in position order, then `extra` (a not yet committed position).
    pub fn rows_with<'c>(&'c self, extra: Option<&'c ContextRow>) -> Vec<&'c ContextRow> {
        self.rows.iter().chain(extra).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(pos: usize) -> ContextRow {
        ContextRow { pos, kv: Vec::new() }
    }

    #[test]
    fn keeps_the_last_window_of_contiguous_rows() {
        const WINDOW: usize = 3;
        let mut cache = ContextCache::new(WINDOW);
        for pos in 0..5 {
            cache.push(row(pos)).expect("contiguous");
        }
        assert!(cache.push(row(9)).is_err(), "gap in positions");
        let extra = row(5);
        let positions: Vec<usize> = cache.rows_with(Some(&extra)).iter().map(|r| r.pos).collect();
        assert_eq!(positions, vec![2, 3, 4, 5]);
    }
}
