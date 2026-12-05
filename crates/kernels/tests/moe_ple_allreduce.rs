//! Emulated `vm_allreduce2{,_inject}`: two "devices" (two host threads, two sets of host
//! buffers) exchange their partials through each other's receive buffers and flags.

mod moe_ple_util;

use std::thread;

use missile_kernels::args::core::{StepInfo, MAX_T};
use missile_kernels::args::moe_ple::{AllReduce2Args, AllReduce2InjectArgs, AllReduce2Link};
use missile_kernels::emu;

use moe_ple_util::{step_info, Rng};

const CARDS: usize = 2;
const N: usize = 100;
const N_TOKENS: usize = 3;
const HC: usize = 4;
/// Not a divisor of N: the last block's slice is short.
const BLOCKS: usize = 3;
const RECV_LEN: usize = 2 * MAX_T * N;
/// Two all-reduces per step: plain (epoch offset 0) then inject (offset 1).
const CALLS_PER_STEP: u32 = 2;
const PLAIN_CALL: u32 = 0;
const INJECT_CALL: u32 = 1;
const INJECT_TOL: f32 = 1e-6;

/// Host memory of one emulated card.
struct Card {
    recv: Vec<f32>,
    flags: Vec<u32>,
    /// Partials of the three calls: step 1 plain, step 1 inject, step 2 plain.
    partials: [Vec<f32>; 3],
    out: [Vec<f32>; 2],
    r: Vec<f32>,
    inject: Vec<f32>,
}

impl Card {
    fn new(rng: &mut Rng, r: &[f32], inject: &[f32]) -> Self {
        Self {
            recv: vec![f32::NAN; RECV_LEN],
            flags: vec![0; BLOCKS],
            partials: [0, 1, 2].map(|_| rng.vec(N_TOKENS * N, 1.0)),
            out: [0, 1].map(|_| vec![f32::NAN; N_TOKENS * N]),
            r: r.to_vec(),
            inject: inject.to_vec(),
        }
    }
}

/// Kernel arguments of one card; the raw pointers make it neither Send nor Sync.
struct CardArgs {
    steps: [StepInfo; 2],
    plain: [AllReduce2Args; 2],
    inject: AllReduce2InjectArgs,
}

// SAFETY: every pointer targets a `Card` that outlives the scoped threads; the only memory
// written by both threads is what the protocol under test synchronises (receive buffers and
// flags written by the peer, read after the flag).
unsafe impl Send for CardArgs {}

fn link(own: &Card, peer: &mut Card, rank: usize, call: u32) -> AllReduce2Link {
    AllReduce2Link {
        peer_recv: peer.recv.as_mut_ptr(),
        recv: own.recv.as_ptr(),
        peer_flags: peer.flags.as_mut_ptr(),
        flags: own.flags.as_ptr(),
        epoch_stride: CALLS_PER_STEP,
        epoch_offset: call,
        rank: rank as i32,
        n: N as i32,
        blocks: BLOCKS as i32,
        pad: 0,
    }
}

/// Arguments of `cards[rank]`; the step pointers are set once the struct has its final place.
fn card_args(cards: &mut [Card; CARDS], rank: usize) -> CardArgs {
    let (own, peer) = match cards {
        [a, b] if rank == 0 => (a as *mut Card, b),
        [a, b] => (b as *mut Card, a),
    };
    // SAFETY: `own` and `peer` are distinct elements of `cards`.
    let own = unsafe { &mut *own };
    let plain = |own: &mut Card, peer: &mut Card, call: usize| AllReduce2Args {
        step: std::ptr::null(),
        local: own.partials[if call == 0 { 0 } else { 2 }].as_ptr(),
        out: own.out[call].as_mut_ptr(),
        link: link(own, peer, rank, PLAIN_CALL),
    };
    CardArgs {
        steps: [step_info(N_TOKENS, 0, 1), step_info(N_TOKENS, 1, 2)],
        plain: [plain(own, peer, 0), plain(own, peer, 1)],
        inject: AllReduce2InjectArgs {
            step: std::ptr::null(),
            local: own.partials[1].as_ptr(),
            r: own.r.as_mut_ptr(),
            inject: own.inject.as_ptr(),
            link: link(own, peer, rank, INJECT_CALL),
            hc: HC as i32,
            pad: 0,
        },
    }
}

fn run_card(rank: usize, mut a: CardArgs) {
    a.plain[0].step = &a.steps[0];
    a.inject.step = &a.steps[0];
    a.plain[1].step = &a.steps[1];
    emu::run_on(rank, &a.plain[0]).unwrap();
    emu::run_on(rank, &a.inject).unwrap();
    emu::run_on(rank, &a.plain[1]).unwrap();
}

fn ordered_sum(cards: &[Card; CARDS], partial: usize) -> Vec<f32> {
    cards[0].partials[partial].iter().zip(&cards[1].partials[partial]).map(|(a, b)| a + b).collect()
}

#[test]
fn allreduce2_sums_in_card_order_over_two_steps() {
    let mut rng = Rng::new(0xa11_0002);
    let r = rng.vec(N_TOKENS * HC * N, 1.0);
    let inject = rng.vec(N_TOKENS * HC, 2.0);
    let mut cards = [Card::new(&mut rng, &r, &inject), Card::new(&mut rng, &r, &inject)];
    let args = [card_args(&mut cards, 0), card_args(&mut cards, 1)];
    thread::scope(|scope| {
        for (rank, a) in args.into_iter().enumerate() {
            scope.spawn(move || run_card(rank, a));
        }
    });

    for (out, partial) in [(0, 0), (1, 2)] {
        let expected = ordered_sum(&cards, partial);
        for card in &cards {
            let bits: Vec<u32> = card.out[out].iter().map(|v| v.to_bits()).collect();
            let expected_bits: Vec<u32> = expected.iter().map(|v| v.to_bits()).collect();
            assert_eq!(bits, expected_bits, "plain all-reduce {out}: card0 + card1, bit for bit");
        }
    }

    let y = ordered_sum(&cards, 1);
    let r0_bits: Vec<u32> = cards[0].r.iter().map(|v| v.to_bits()).collect();
    let r1_bits: Vec<u32> = cards[1].r.iter().map(|v| v.to_bits()).collect();
    assert_eq!(r0_bits, r1_bits, "both cards inject identical bits");
    for t in 0..N_TOKENS {
        for s in 0..HC {
            for c in 0..N {
                let i = (t * HC + s) * N + c;
                let expected = r[i] + inject[t * HC + s] * y[t * N + c];
                assert!((cards[0].r[i] - expected).abs() <= INJECT_TOL, "r[{t}][{s}][{c}]");
            }
        }
    }
}
