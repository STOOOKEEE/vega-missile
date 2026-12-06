//! How many tokens each sequence puts in a step: drafts of the decoding sequences, then prompt
//! chunks of the prefilling ones (docs/RESEARCH.md §9).

use missile_kernels::args::core::{GEMV_MAX_T, MAX_SNAPSHOTS, MAX_T};

/// Most drafts of one sequence in a round: its verification segment keeps GDN snapshots.
pub const MAX_DRAFTS: usize = MAX_SNAPSHOTS - 1;
/// Prompt tokens per step while other sequences decode: a decode step then takes about the time
/// of a 32-token prefill step, not of a full one.
pub const DEFAULT_PREFILL_CHUNK: usize = MAX_T / 2;

/// Drafts each of `decoding` sequences may verify in one step. The whole verification step
/// stays within `GEMV_MAX_T` tokens: up to there every weight is read once for all its tokens
/// (memory-bound GEMV), so drafts are almost free; beyond, the tiled GEMM and the extra experts
/// read by more tokens cost about what the drafts save. One sequence verifies up to 7 drafts,
/// two up to 3 each, three or four 1 each, five and more none.
pub fn drafts_per_sequence(decoding: usize, wanted: usize) -> usize {
    if decoding == 0 {
        return 0;
    }
    (GEMV_MAX_T / decoding).saturating_sub(1).min(wanted).min(MAX_DRAFTS)
}

/// Prompt tokens the prefilling sequences may add to a step that already holds
/// `decode_tokens` tokens of decoding sequences: the rest of the step, capped at `chunk` while
/// some sequence decodes (bounded decode latency).
pub fn prefill_budget(decode_tokens: usize, chunk: usize) -> usize {
    let room = MAX_T.saturating_sub(decode_tokens);
    if decode_tokens == 0 {
        room
    } else {
        room.min(chunk)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verification_steps_stay_in_one_gemv() {
        assert_eq!(drafts_per_sequence(0, 3), 0);
        assert_eq!(drafts_per_sequence(1, 2), 2);
        assert_eq!(drafts_per_sequence(1, 9), MAX_DRAFTS);
        assert_eq!(drafts_per_sequence(2, 7), 3);
        assert_eq!(drafts_per_sequence(4, 7), 1);
        assert_eq!(drafts_per_sequence(5, 7), 0);
        for decoding in 1..=MAX_T {
            assert!(decoding * (1 + drafts_per_sequence(decoding, MAX_DRAFTS)) <= GEMV_MAX_T.max(decoding));
        }
    }

    #[test]
    fn prefill_fills_the_step_only_without_decodes() {
        assert_eq!(prefill_budget(0, DEFAULT_PREFILL_CHUNK), MAX_T);
        assert_eq!(prefill_budget(3, DEFAULT_PREFILL_CHUNK), DEFAULT_PREFILL_CHUNK);
        assert_eq!(prefill_budget(MAX_T - 4, DEFAULT_PREFILL_CHUNK), 4);
        assert_eq!(prefill_budget(MAX_T, DEFAULT_PREFILL_CHUNK), 0);
    }
}
