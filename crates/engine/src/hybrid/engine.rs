//! A GDN hybrid over one or two devices serving several sequences at once: a step is a list
//! of segments (one per sequence), so the weights are read once for every sequence of the step.
//! Per-sequence bookkeeping (positions, n-gram windows, MTP head slots), PLE rows from the host
//! table, the cross-device exchange, logits, speculative rollback and the MTP head.

use std::ops::Range;

use anyhow::{ensure, Context, Result};
use missile_gguf::GgufModel;
use missile_kernels::args::core::{StepInfo, MAX_SEQS, MAX_SNAPSHOTS, MAX_T};
use missile_model::qwen4::config::PleConfig;
use missile_model::qwen4::loop_adapter::LoopAdapter;
use missile_model::qwen4::ple::{gather, TokenWindow};
use missile_model::tensor::Matrix;
use rayon::prelude::*;

use super::buffers::Slots;
use super::exchange::Exchange;
use super::recurrence::RecurrenceMats;
use super::shard::{Head, MtpSource, ShardRunner};
use super::upload::DevWeights;
use super::weights::MtpMats;
use crate::arch::ArchDims;
use crate::gpu::Gpu;
use crate::placement::Shard;

/// Tensor-parallel widths the engine supports.
const MAX_WORLD: usize = 2;
/// First `StepInfo.epoch`: the cross-device flags start at 0 and a sum waits for `flag >= epoch`.
const FIRST_EPOCH: u32 = 1;
/// Graph keys, since launch grids follow the step size: MTP head calls by row count, with or
/// without the draft projection, then trunk steps by token count, with or without the
/// vocabulary head and GDN snapshots.
const GRAPH_MTP: u64 = 0;
const GRAPH_TRUNK: u64 = GRAPH_MTP + 2 * (MAX_T as u64 + 1);

fn trunk_graph(t: usize, head: bool, snapshots: bool) -> u64 {
    GRAPH_TRUNK + 4 * t as u64 + 2 * u64::from(head) + u64::from(snapshots)
}

fn head_graph(rows: usize, project: bool) -> u64 {
    GRAPH_MTP + 2 * rows as u64 + u64::from(project)
}

/// Name of the n-gram embedding table in Qwen4 GGUF files.
const PLE_TABLE: &str = "per_layer_token_embd.weight";

/// The n-gram table stays in host memory; its rows are gathered per step.
struct PleHost<'g> {
    table: Matrix<'g>,
    cfg: PleConfig,
}

impl<'g> PleHost<'g> {
    /// Maps the table and asks the kernel to load it in the background without read-ahead
    /// around each row: the rows a step needs are scattered over ~10 GiB.
    fn load(gguf: &'g GgufModel, cfg: &PleConfig) -> Result<Self> {
        let tensor = gguf.tensor(PLE_TABLE).with_context(|| format!("missing tensor {PLE_TABLE}"))?;
        gguf.prefetch_for_random_reads(tensor)?;
        Ok(Self { table: Matrix::load(gguf, PLE_TABLE)?, cfg: cfg.clone() })
    }
}

/// Host side of one sequence.
struct SequenceState {
    pos: usize,
    /// Cache slots of the MTP head holding verified positions.
    mtp_slots: usize,
    /// Last tokens for the n-gram embedding (PLE models).
    window: Option<TokenWindow>,
    /// Window before the last trunk step, to replay accepted tokens after a rollback.
    window_before: Option<TokenWindow>,
}

impl SequenceState {
    fn new(ple: Option<&PleHost>) -> Self {
        Self { pos: 0, mtp_slots: 0, window: ple.map(|p| TokenWindow::new(&p.cfg)), window_before: None }
    }
}

/// The tokens of one sequence in a step.
#[derive(Debug, Clone, Copy)]
pub struct SegmentInput<'a> {
    pub sequence: usize,
    pub tokens: &'a [u32],
}

/// One sequence's part of the last trunk step.
struct StepSegment {
    sequence: usize,
    /// Step row of its first token.
    first: usize,
    tokens: Vec<u32>,
}

/// The last trunk step: its segments and whether it kept GDN snapshots.
#[derive(Default)]
struct TrunkStep {
    segments: Vec<StepSegment>,
    snapshots: bool,
}

impl TrunkStep {
    fn segment(&self, seq: usize) -> Result<&StepSegment> {
        self.segments.iter().find(|s| s.sequence == seq).with_context(|| format!("sequence {seq} is not in the last step"))
    }
}

pub struct HybridEngine<'g> {
    pub arch: ArchDims,
    gguf: &'g GgufModel,
    shards: Vec<ShardRunner>,
    ple: Option<PleHost<'g>>,
    slots: Slots,
    sequences: Vec<SequenceState>,
    epoch: u32,
    trunk: TrunkStep,
    /// Rows and head of the last launch (trunk or MTP draft), for reading its logits.
    last_rows: usize,
    last_head: Head,
    /// Sequence of each row of the last MTP head call.
    head_sequences: Vec<usize>,
}

/// Where the MTP head reads its `h` from.
#[derive(Debug, Clone, Copy)]
pub enum HeadInput {
    /// MTP input of the sequence's last verified trunk position (kept across steps).
    Saved,
    /// MTP input after row `i` of the last trunk step.
    Trunk(usize),
    /// The head's own output for the same sequence in its previous call (chained drafts).
    Head,
}

/// A chain of MTP drafts to compute for one sequence.
#[derive(Debug, Clone, Copy)]
pub struct DraftStart {
    pub sequence: usize,
    /// Token at the sequence's current position (the first head input token).
    pub next: u32,
    /// Drafts to produce.
    pub n: usize,
}

/// One token of an MTP head call.
#[derive(Debug, Clone, Copy)]
pub struct HeadCall {
    pub sequence: usize,
    pub token: u32,
    /// Rotary position of `token`.
    pub pos: usize,
    /// Head cache slot of `token` in its sequence.
    pub slot: usize,
    pub input: HeadInput,
}

/// Consecutive tokens of one sequence fed to the MTP head in one call, at consecutive
/// positions and cache slots from `pos` and `slot`.
struct HeadSegment {
    sequence: usize,
    tokens: Vec<u32>,
    pos: usize,
    slot: usize,
    /// Where each token's `h` comes from.
    inputs: Vec<HeadInput>,
}

impl<'g> HybridEngine<'g> {
    /// Loads the model over `gpus` (1 or 2 devices, tensor parallel) for one sequence of
    /// `capacity` tokens.
    pub fn load(gguf: &'g GgufModel, gpus: Vec<Gpu>, capacity: usize) -> Result<Self> {
        Self::load_with(gguf, gpus, Slots::single(capacity), None)
    }

    /// Loads the model for `slots.sequences` sequences of `slots.capacity` tokens each; MTP
    /// drafts only among the first `draft_vocab` ids (all when `None`).
    pub fn load_with(gguf: &'g GgufModel, gpus: Vec<Gpu>, slots: Slots, draft_vocab: Option<usize>) -> Result<Self> {
        ensure!((1..=MAX_SEQS).contains(&slots.sequences), "{} sequences (1..={MAX_SEQS})", slots.sequences);
        ensure!(slots.capacity > 0, "empty context");
        let arch = ArchDims::from_gguf(gguf)?;
        let world = gpus.len();
        ensure!((1..=MAX_WORLD).contains(&world), "{world} devices: 1 or {MAX_WORLD} supported");
        let mut shards = Vec::with_capacity(world);
        for (rank, gpu) in gpus.into_iter().enumerate() {
            let draft = draft_vocab.unwrap_or(arch.vocab);
            let shard = Shard::new(rank, world)?;
            let weights = DevWeights::load(&gpu, gguf, &arch, shard, draft).with_context(|| format!("shard {rank}"))?;
            shards.push(ShardRunner::new(gpu, &arch, weights, shard, slots)?);
        }
        if world == MAX_WORLD {
            link(&mut shards, arch.n_embd)?;
        }
        let ple = match &arch.ple {
            Some(p) => Some(PleHost::load(gguf, p)?),
            None => None,
        };
        let sequences = (0..slots.sequences).map(|_| SequenceState::new(ple.as_ref())).collect();
        Ok(Self {
            arch,
            gguf,
            shards,
            ple,
            slots,
            sequences,
            epoch: FIRST_EPOCH,
            trunk: TrunkStep::default(),
            last_rows: 0,
            last_head: Head::Full,
            head_sequences: Vec::new(),
        })
    }

    /// Restarts every sequence at position 0 (same weights, buffers and recorded graphs).
    pub fn reset(&mut self) -> Result<()> {
        (0..self.slots.sequences).try_for_each(|seq| self.reset_sequence(seq))
    }

    /// Restarts sequence `seq` at position 0, reusing its buffers.
    pub fn reset_sequence(&mut self, seq: usize) -> Result<()> {
        self.check_sequence(seq)?;
        for shard in &mut self.shards {
            shard.reset_sequence(seq)?;
        }
        self.sequences[seq] = SequenceState::new(self.ple.as_ref());
        self.trunk.segments.retain(|s| s.sequence != seq);
        Ok(())
    }

    fn check_sequence(&self, seq: usize) -> Result<()> {
        ensure!(seq < self.slots.sequences, "sequence {seq} (the engine serves {})", self.slots.sequences);
        Ok(())
    }

    /// Bytes allocated on each device (weights, caches, activations).
    pub fn device_bytes(&self) -> Vec<usize> {
        self.shards.iter().map(|s| s.gpu.allocated_bytes()).collect()
    }

    /// Bytes of the per-sequence memory on each device, for all `sequences × capacity`.
    pub fn sequence_bytes(&self) -> Vec<usize> {
        self.shards.iter().map(ShardRunner::sequence_bytes).collect()
    }

    pub fn slots(&self) -> Slots {
        self.slots
    }

    /// Position of sequence 0 (single-sequence use).
    pub fn position(&self) -> usize {
        self.sequences[0].pos
    }

    /// Next position of sequence `seq`.
    pub fn sequence_position(&self, seq: usize) -> Result<usize> {
        self.check_sequence(seq)?;
        Ok(self.sequences[seq].pos)
    }

    /// Loads the MTP head from `gguf` (an `mtp-*.gguf` sidecar or the target file).
    pub fn attach_mtp(&mut self, gguf: &GgufModel) -> Result<()> {
        let world = self.shards.len();
        for (rank, shard) in self.shards.iter_mut().enumerate() {
            let mats = MtpMats::load(gguf, self.gguf, &self.arch, Shard::new(rank, world)?).with_context(|| format!("MTP head, shard {rank}"))?;
            shard.attach_mtp(&mats)?;
        }
        Ok(())
    }

    /// Runs the adapter's core layers `num_passes` times per token (Looped-Qwen4); before the
    /// first step, since the step graphs are recorded with or without the loop.
    pub fn attach_loop(&mut self, adapter: &LoopAdapter) -> Result<()> {
        ensure!(self.epoch == FIRST_EPOCH, "attach the loop adapter before the first step");
        let mats = RecurrenceMats::new(adapter, &self.arch)?;
        for shard in &mut self.shards {
            shard.attach_loop(&mats)?;
        }
        Ok(())
    }

    pub fn has_mtp(&self) -> bool {
        self.shards.iter().all(ShardRunner::has_mtp)
    }

    /// MTP head slots of sequence 0 holding verified positions (single-sequence use).
    pub fn mtp_slots(&self) -> usize {
        self.sequences[0].mtp_slots
    }

    /// Runs the MTP head on `token` of sequence 0 (rotary position `pos`, head cache slot
    /// `slot`) and returns its greedy draft for the next position.
    pub fn mtp_step(&mut self, token: u32, pos: usize, slot: usize, input: HeadInput) -> Result<u32> {
        Ok(self.mtp_heads(&[HeadCall { sequence: 0, token, pos, slot, input }])?[0])
    }

    /// One MTP head call over one token of each of several sequences; returns the greedy draft
    /// after each.
    pub fn mtp_heads(&mut self, calls: &[HeadCall]) -> Result<Vec<u32>> {
        let segments: Vec<HeadSegment> =
            calls.iter().map(|c| HeadSegment { sequence: c.sequence, tokens: vec![c.token], pos: c.pos, slot: c.slot, inputs: vec![c.input] }).collect();
        self.mtp_run(&segments, true)?;
        self.argmax()
    }

    /// Rows one MTP head call can take: the head's stream-wise projection sees `hc` rows per
    /// token in a step of at most `MAX_T` rows.
    fn mtp_rows(&self) -> usize {
        MAX_T / self.arch.hc
    }

    /// Runs the MTP head over `segments` (distinct sequences); with `project` its draft
    /// projection follows and the greedy drafts are readable, otherwise the call only fills the
    /// head's attention cache.
    fn mtp_run(&mut self, segments: &[HeadSegment], project: bool) -> Result<()> {
        let rows: usize = segments.iter().map(|s| s.tokens.len()).sum();
        let max_rows = self.mtp_rows();
        ensure!((1..=max_rows).contains(&rows), "{rows} tokens in an MTP head call (1..={max_rows})");
        let mut info = StepInfo::new(self.epoch);
        let mut sources = Vec::with_capacity(rows);
        let trunk_rows = self.trunk.segments.iter().map(|s| s.first + s.tokens.len()).max().unwrap_or(0);
        for s in segments {
            self.check_sequence(s.sequence)?;
            ensure!(s.inputs.len() == s.tokens.len(), "{} inputs for {} MTP tokens", s.inputs.len(), s.tokens.len());
            ensure!(s.slot + s.tokens.len() <= self.slots.capacity, "MTP cache of sequence {} full", s.sequence);
            s.tokens.iter().try_for_each(|&t| self.check_token(t))?;
            info.push_segment(s.sequence, s.pos, s.slot, &s.tokens)?;
            for &input in &s.inputs {
                sources.push(self.mtp_source(s.sequence, input, trunk_rows)?);
            }
        }
        for shard in &mut self.shards {
            shard.upload_mtp_step(&info)?;
            shard.gather_mtp_inputs(&sources)?;
        }
        run_all(&self.shards, |shard, _| shard.gpu.replay_or_record(head_graph(rows, project), || shard.enqueue_mtp(rows, project)))?;
        for shard in &self.shards {
            shard.gpu.synchronize()?;
        }
        self.epoch += 1;
        self.last_head = Head::Draft;
        if project {
            self.last_rows = rows;
            self.head_sequences = segments.iter().flat_map(|s| std::iter::repeat_n(s.sequence, s.tokens.len())).collect();
        } else {
            self.last_rows = 0;
            self.head_sequences.clear();
        }
        Ok(())
    }

    /// Where the head reads the `h` of a token of `sequence`.
    fn mtp_source(&self, sequence: usize, input: HeadInput, trunk_rows: usize) -> Result<MtpSource> {
        Ok(match input {
            HeadInput::Saved => MtpSource::Saved(sequence),
            HeadInput::Trunk(row) => {
                ensure!(row < trunk_rows, "row {row} of a {trunk_rows}-row trunk step");
                MtpSource::Trunk(row)
            }
            HeadInput::Head => MtpSource::Head(
                self.head_sequences.iter().position(|&s| s == sequence).with_context(|| format!("sequence {sequence} not in the previous head call"))?,
            ),
        })
    }

    /// Feeds the verified tokens of `sequences` in the last trunk step (their segments after
    /// any rollback, positions `pos - n..pos`) to the MTP head, then keeps the trunk MTP input
    /// of each sequence's last verified token for its next head call. Consecutive tokens go
    /// through the head together (up to [`Self::mtp_rows`] per call) and without the draft
    /// projection: a 64-token prompt chunk costs a few head calls, not 64.
    pub fn mtp_observe(&mut self, sequences: &[usize]) -> Result<()> {
        let max_rows = self.mtp_rows();
        let mut calls: Vec<Vec<HeadSegment>> = vec![Vec::new()];
        let mut rows = 0;
        let mut saves = Vec::with_capacity(sequences.len());
        for &seq in sequences {
            let seg = self.trunk.segment(seq)?;
            let (first, tokens) = (seg.first, seg.tokens.clone());
            let n = tokens.len();
            let state = &mut self.sequences[seq];
            let first_pos = state.pos - n;
            // The first token of a sequence has no previous position to read `h` from.
            let mut i = usize::from(first_pos == 0);
            while i < n {
                if rows == max_rows {
                    calls.push(Vec::new());
                    rows = 0;
                }
                let take = (n - i).min(max_rows - rows);
                let inputs = (i..i + take).map(|j| if j == 0 { HeadInput::Saved } else { HeadInput::Trunk(first + j - 1) }).collect();
                let call = calls.last_mut().context("no MTP call to fill")?;
                call.push(HeadSegment { sequence: seq, tokens: tokens[i..i + take].to_vec(), pos: first_pos + i, slot: state.mtp_slots, inputs });
                state.mtp_slots += take;
                rows += take;
                i += take;
            }
            saves.push((seq, first + n - 1));
        }
        for call in calls.iter().filter(|c| !c.is_empty()) {
            self.mtp_run(call, false)?;
        }
        for shard in &mut self.shards {
            for &(seq, row) in &saves {
                shard.save_mtp_input(seq, row)?;
            }
        }
        Ok(())
    }

    /// Greedy chains of MTP drafts: `start.n` drafts after `start.next` (the token at the
    /// sequence's current position), one head call per draft depth for all sequences.
    pub fn mtp_draft(&mut self, starts: &[DraftStart]) -> Result<Vec<Vec<u32>>> {
        let depth = starts.iter().map(|s| s.n).max().unwrap_or(0);
        let mut drafts: Vec<Vec<u32>> = starts.iter().map(|s| Vec::with_capacity(s.n)).collect();
        for j in 0..depth {
            let live: Vec<usize> = (0..starts.len()).filter(|&i| starts[i].n > j).collect();
            let mut calls = Vec::with_capacity(live.len());
            for &i in &live {
                let start = starts[i];
                self.check_sequence(start.sequence)?;
                let s = &self.sequences[start.sequence];
                let (token, input) = if j == 0 { (start.next, HeadInput::Saved) } else { (drafts[i][j - 1], HeadInput::Head) };
                calls.push(HeadCall { sequence: start.sequence, token, pos: s.pos + j, slot: s.mtp_slots + j, input });
            }
            for (&i, token) in live.iter().zip(self.mtp_heads(&calls)?) {
                drafts[i].push(token);
            }
        }
        Ok(drafts)
    }

    /// Runs `tokens` (≤ MAX_T) of sequence 0 through the model (see [`Self::step`]).
    pub fn forward(&mut self, tokens: &[u32], snapshots: bool) -> Result<()> {
        self.step(&[SegmentInput { sequence: 0, tokens }], snapshots)
    }

    /// Runs one step over `segments` (distinct sequences, ≤ MAX_T tokens in all), each at its
    /// sequence's next positions. With `snapshots` the GDN states after each token of the
    /// segments of at most `MAX_SNAPSHOTS` tokens are kept, so that [`Self::rollback`] can drop
    /// a rejected tail.
    pub fn step(&mut self, segments: &[SegmentInput], snapshots: bool) -> Result<()> {
        self.run_trunk(segments, true, snapshots)
    }

    /// [`Self::step`] for prompt chunks whose next token nobody needs: the vocabulary
    /// projection is skipped, so the step has no logits, greedy ids or candidates (the MTP head
    /// can still observe it).
    pub fn prefill_step(&mut self, segments: &[SegmentInput]) -> Result<()> {
        self.run_trunk(segments, false, false)
    }

    fn run_trunk(&mut self, segments: &[SegmentInput], head: bool, snapshots: bool) -> Result<()> {
        let mut info = StepInfo::new(self.epoch);
        for seg in segments {
            self.check_sequence(seg.sequence)?;
            let pos = self.sequences[seg.sequence].pos;
            let n = seg.tokens.len();
            ensure!(pos + n <= self.slots.capacity, "context of sequence {} full ({pos} + {n} > {})", seg.sequence, self.slots.capacity);
            seg.tokens.iter().try_for_each(|&t| self.check_token(t))?;
            info.push_segment(seg.sequence, pos, pos, seg.tokens)?;
        }
        let t = info.n_tokens as usize;
        ensure!((1..=MAX_T).contains(&t), "{t} tokens per step (1..={MAX_T})");
        let rows = self.ple_rows(segments)?;
        for shard in &mut self.shards {
            shard.upload_step(&info, rows.as_deref())?;
        }
        run_all(&self.shards, |shard, _| shard.gpu.replay_or_record(trunk_graph(t, head, snapshots), || shard.enqueue(t, head, snapshots)))?;
        for shard in &self.shards {
            shard.gpu.synchronize()?;
        }
        let mut first = 0;
        self.trunk = TrunkStep { segments: Vec::with_capacity(segments.len()), snapshots };
        for seg in segments {
            self.sequences[seg.sequence].pos += seg.tokens.len();
            self.trunk.segments.push(StepSegment { sequence: seg.sequence, first, tokens: seg.tokens.to_vec() });
            first += seg.tokens.len();
        }
        self.epoch += 1;
        self.last_rows = if head { t } else { 0 };
        self.last_head = Head::Full;
        Ok(())
    }

    fn check_token(&self, token: u32) -> Result<()> {
        ensure!((token as usize) < self.arch.vocab, "token {token} outside the vocabulary ({})", self.arch.vocab);
        Ok(())
    }

    /// Rows of sequence `seq` in the last trunk step.
    pub fn rows(&self, seq: usize) -> Result<Range<usize>> {
        let seg = self.trunk.segment(seq)?;
        Ok(seg.first..seg.first + seg.tokens.len())
    }

    /// Full-vocabulary logits of each row of the last step.
    pub fn logits(&self) -> Result<Vec<Vec<f32>>> {
        let t = self.last_rows;
        let head = self.last_head;
        let parts = self.shards.iter().map(|s| s.logits(t, head)).collect::<Result<Vec<_>>>()?;
        Ok((0..t)
            .map(|i| parts.iter().zip(&self.shards).flat_map(|(p, s)| p[i * s.head_rows(head)..(i + 1) * s.head_rows(head)].to_vec()).collect())
            .collect())
    }

    /// Greedy token after each row of the last step.
    pub fn argmax(&self) -> Result<Vec<u32>> {
        if let [only] = self.shards.as_slice() {
            return only.argmax(self.last_rows)?.into_iter().map(|i| u32::try_from(i).context("argmax id")).collect();
        }
        Ok(self.logits()?.iter().map(|l| missile_model::ops::argmax(l) as u32).collect())
    }

    /// The best candidates (token, logit) after each row of the last step, best first.
    pub fn candidates(&self) -> Result<Vec<Vec<(u32, f32)>>> {
        let t = self.last_rows;
        let mut merged: Vec<Vec<(u32, f32)>> = vec![Vec::new(); t];
        for shard in &self.shards {
            let offset = shard.vocab_offset(self.last_head) as u32;
            for (all, local) in merged.iter_mut().zip(shard.top_candidates(t)?) {
                all.extend(local.into_iter().map(|(id, v)| (offset + id as u32, v)));
            }
        }
        for c in &mut merged {
            c.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        }
        Ok(merged)
    }

    /// Keeps the first `keep` tokens of sequence `seq` in the last (snapshotted) step and drops
    /// the rest; the other sequences of the step are untouched.
    pub fn rollback(&mut self, seq: usize, keep: usize) -> Result<()> {
        let snapshots = self.trunk.snapshots;
        let seg = self.trunk.segments.iter_mut().find(|s| s.sequence == seq).with_context(|| format!("sequence {seq} is not in the last step"))?;
        let n = seg.tokens.len();
        ensure!((1..=n).contains(&keep), "rollback to {keep} kept tokens of a {n}-token segment");
        if keep == n {
            return Ok(());
        }
        ensure!(snapshots && n <= MAX_SNAPSHOTS, "no GDN snapshots for the {n}-token segment of sequence {seq}");
        for shard in &mut self.shards {
            shard.restore_snapshots(seq, keep)?;
        }
        seg.tokens.truncate(keep);
        let state = &mut self.sequences[seq];
        state.pos -= n - keep;
        if let (Some(ple), Some(before)) = (self.ple.as_ref(), state.window_before.take()) {
            let mut window = before;
            for &tok in &seg.tokens {
                window.push(&ple.cfg, tok);
            }
            state.window = Some(window);
        }
        Ok(())
    }

    /// `[T][embed_dim]` n-gram rows gathered on the host (each sequence's window advances). The
    /// rows of a step are read in parallel: each one may fault in pages of the mapped table.
    fn ple_rows(&mut self, segments: &[SegmentInput]) -> Result<Option<Vec<f32>>> {
        let Some(ple) = self.ple.as_ref() else { return Ok(None) };
        let mut contexts = Vec::with_capacity(MAX_T);
        for seg in segments {
            let state = &mut self.sequences[seg.sequence];
            let window = state.window.as_mut().context("sequence without an n-gram window")?;
            state.window_before = Some(window.clone());
            contexts.extend(seg.tokens.iter().map(|&tok| window.push(&ple.cfg, tok)));
        }
        let dim = ple.cfg.embed_dim();
        let mut rows = vec![0.0; contexts.len() * dim];
        rows.par_chunks_mut(dim).zip(contexts.par_iter()).try_for_each(|(out, context)| gather(&ple.table, &ple.cfg, context, out))?;
        Ok(Some(rows))
    }
}

/// Queues work on every device at once: under tensor parallelism the devices wait on each
/// other's flags, so (emulated) launches must not run one device after the other.
fn run_all(shards: &[ShardRunner], work: impl Fn(&ShardRunner, usize) -> Result<()> + Sync) -> Result<()> {
    if let [only] = shards {
        return work(only, 0);
    }
    std::thread::scope(|scope| {
        let work = &work;
        let handles: Vec<_> = shards.iter().enumerate().map(|(rank, s)| scope.spawn(move || work(s, rank))).collect();
        handles.into_iter().try_for_each(|h| h.join().map_err(|_| anyhow::anyhow!("device thread panicked"))?)
    })
}

/// Gives each of the two devices the address of the other's receive buffer and flags.
fn link(shards: &mut [ShardRunner], n_embd: usize) -> Result<()> {
    if !shards[0].gpu.is_emulated() {
        let (a, b) = (shards[0].gpu.index, shards[1].gpu.index);
        ensure!(
            missile_hip::enable_peer_access(a, b)?,
            "GPU {a} cannot write to GPU {b}: enable peer access (on X99, MMIOH base below 16 TiB, see docs/RESEARCH.md)"
        );
    }
    let own = shards.iter().map(|s| Exchange::alloc(&s.gpu, n_embd)).collect::<Result<Vec<_>>>()?;
    let addresses: Vec<(u64, u64)> = own.iter().map(Exchange::addresses).collect();
    for (rank, (shard, buffers)) in shards.iter_mut().zip(own).enumerate() {
        let (peer_recv, peer_flags) = addresses[1 - rank];
        shard.set_exchange(Exchange::new(buffers, peer_recv, peer_flags));
    }
    Ok(())
}
