//! Loop4-HC v3.0 (`0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B`, Apache-2.0), a recurrent-depth
//! adapter for Qwen4-35B-A3B: the core `L12..27` runs T times per token like Looped-Qwen4, with
//! Depth-AttnRes bridges ([`DepthAttnRes`]): a workspace entry before each extra pass, attending
//! over the anchor and every earlier pass's core exit, and mixers after the 4 QSA layers of the
//! core, attending over the same layer's output on the earlier passes. Optional LoopCD-Hidden
//! extrapolates the last core exit away from the first before the coda.
//!
//! A directory holds the sidecar (`loop4hc_*.safetensors` and its `.json` geometry, as published;
//! the FP32 file is preferred over the BF16 one) and optionally `loop4hc_runtime.json`, the
//! inference mode with the keys of the plugin's `loop4hc` config block:
//! `{"num_passes": 3, "prompt_split": false, "loop_cd_omega": 0.0}` (these are the defaults).

use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;

use super::depth_attn_res::{loop_cd_hidden, BridgeDims, DepthAttnRes, ENTRY_NAMES, MIXER_NAMES};
use super::loop_adapter::LoopConfig;
use super::looped::Recurrence;
use crate::safetensors::SafeTensors;

pub const RUNTIME_JSON: &str = "loop4hc_runtime.json";
const SIDECAR_PREFIX: &str = "loop4hc_";
const SIDECAR_EXTENSION: &str = "safetensors";
const PREFERRED_PRECISION: &str = "fp32";
const VERSION_PREFIX: &str = "loop4-hc-v3";
/// Only zero-LoRA sidecars: the base weights are used as they are.
const LORA_RANK_KEYS: [&str; 3] = ["lora_rank", "coda_lora_rank", "router_lora_rank"];
const ENTRY_PREFIX: &str = "workspace_entry.";
/// The vLLM plugin's default mode: uniform T = 3, no LoopCD.
const DEFAULT_PASSES: usize = 3;

/// Inference mode.
#[derive(Debug, Clone, Copy)]
pub struct Loop4HcRuntime {
    pub num_passes: usize,
    /// Prompt tokens run once (stock caches), generated tokens run the T passes.
    pub prompt_split: bool,
    /// LoopCD-Hidden weight ω (0 = off).
    pub cd_omega: f32,
}

impl Default for Loop4HcRuntime {
    fn default() -> Self {
        Self { num_passes: DEFAULT_PASSES, prompt_split: false, cd_omega: 0.0 }
    }
}

pub struct Loop4HcMixer {
    pub layer: usize,
    pub bridge: DepthAttnRes,
}

pub struct Loop4HcAdapter {
    pub cfg: LoopConfig,
    pub entry: DepthAttnRes,
    pub mixers: Vec<Loop4HcMixer>,
    pub runtime: Loop4HcRuntime,
    pub eps: f32,
}

fn read_json(path: &Path) -> Result<Value> {
    serde_json::from_slice(&std::fs::read(path).with_context(|| format!("read {}", path.display()))?).with_context(|| format!("parse {}", path.display()))
}

/// The sidecar of `dir`: a `loop4hc_*.safetensors` with its `.json`, FP32 first.
fn find_sidecar(dir: &Path) -> Result<PathBuf> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("list {}", dir.display()))? {
        let path = entry?.path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        if name.starts_with(SIDECAR_PREFIX) && path.extension().is_some_and(|e| e == SIDECAR_EXTENSION) && path.with_extension("json").exists() {
            found.push(path);
        }
    }
    found.sort_by_key(|p| (!p.to_string_lossy().contains(PREFERRED_PRECISION), p.clone()));
    match found.into_iter().next() {
        Some(path) => Ok(path),
        None => bail!("{}: no recurrent-depth adapter (neither loop_adapter_mlx.json nor {SIDECAR_PREFIX}*.{SIDECAR_EXTENSION} with its .json)", dir.display()),
    }
}

impl Loop4HcRuntime {
    /// `loop4hc_runtime.json` of `dir` over the defaults.
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join(RUNTIME_JSON);
        let mut runtime = Self::default();
        if !path.exists() {
            return Ok(runtime);
        }
        let meta = read_json(&path)?;
        if let Some(v) = meta.get("num_passes") {
            runtime.num_passes = v.as_u64().and_then(|v| usize::try_from(v).ok()).context("num_passes: expected a positive integer")?;
        }
        if let Some(v) = meta.get("prompt_split") {
            runtime.prompt_split = v.as_bool().context("prompt_split: expected a boolean")?;
        }
        if let Some(v) = meta.get("loop_cd_omega") {
            runtime.cd_omega = v.as_f64().context("loop_cd_omega: expected a number")? as f32;
        }
        Ok(runtime)
    }
}

impl Loop4HcAdapter {
    /// Loads the sidecar and the mode of `dir`; `eps` is the model's RMS epsilon.
    pub fn load(dir: &Path, eps: f32) -> Result<Self> {
        Self::from_sidecar(&find_sidecar(dir)?, Loop4HcRuntime::load(dir)?, eps)
    }

    pub fn from_sidecar(path: &Path, runtime: Loop4HcRuntime, eps: f32) -> Result<Self> {
        let meta = read_json(&path.with_extension("json"))?;
        let number = |key: &str| meta.get(key).and_then(Value::as_u64).and_then(|v| usize::try_from(v).ok()).with_context(|| format!("sidecar key {key}"));
        let version = meta.get("version").and_then(Value::as_str).context("sidecar key version")?;
        ensure!(version.starts_with(VERSION_PREFIX), "sidecar version {version} (expected {VERSION_PREFIX}*)");
        for key in LORA_RANK_KEYS {
            ensure!(number(key)? == 0, "{key} = {}: only zero-LoRA Loop4-HC sidecars are supported", number(key)?);
        }
        let mixer_layers = meta
            .get("mixer_layers")
            .and_then(Value::as_array)
            .context("sidecar key mixer_layers")?
            .iter()
            .map(|v| v.as_u64().and_then(|v| usize::try_from(v).ok()).context("mixer layer"))
            .collect::<Result<Vec<_>>>()?;
        let cfg = LoopConfig {
            num_passes: runtime.num_passes,
            core_start: number("core_start")?,
            core_end: number("core_end")?,
            hc: number("hc_count")?,
            n_embd: number("hidden_size")?,
            mixer_layers,
        };
        let trained = number("max_trained_passes")?;
        ensure!((1..=trained).contains(&cfg.num_passes), "{} passes requested, the adapter is trained for 1..={trained}", cfg.num_passes);
        ensure!(runtime.cd_omega.is_finite(), "LoopCD weight {} is not finite", runtime.cd_omega);
        ensure!(cfg.core_start < cfg.core_end, "loop geometry");
        ensure!(cfg.mixer_layers.iter().all(|l| (cfg.core_start..cfg.core_end).contains(l)), "mixer outside the core");

        let st = SafeTensors::open(path)?;
        // One slot per extra pass the adapter was trained for.
        let dims = BridgeDims { hc: cfg.hc, n_embd: cfg.n_embd, query_dim: number("query_dim")?, slots: trained.saturating_sub(1).max(1) };
        let entry = DepthAttnRes::load(&st, ENTRY_PREFIX, &ENTRY_NAMES, dims, cfg.num_passes, eps)?;
        let mixers = cfg
            .mixer_layers
            .iter()
            .map(|&layer| Ok(Loop4HcMixer { layer, bridge: DepthAttnRes::load(&st, &format!("cross_pass_mixers.{layer}."), &MIXER_NAMES, dims, cfg.num_passes, eps)? }))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { cfg, entry, mixers, runtime, eps })
    }

    fn mixer(&self, layer: usize) -> Option<&DepthAttnRes> {
        self.mixers.iter().find(|m| m.layer == layer).map(|m| &m.bridge)
    }
}

impl Recurrence for Loop4HcAdapter {
    fn config(&self) -> &LoopConfig {
        &self.cfg
    }

    fn prompt_split(&self) -> bool {
        self.runtime.prompt_split
    }

    fn tapped(&self, layer: usize) -> bool {
        self.mixer(layer).is_some()
    }

    fn enter(&self, pass: usize, anchor: &[f32], exits: &[Vec<f32>]) -> Vec<f32> {
        self.entry.apply(pass, anchor, exits)
    }

    fn before_layer(&self, _pass: usize, _layer: usize, _x: &mut [f32], _exits: &[Vec<f32>]) {}

    fn after_layer(&self, pass: usize, layer: usize, x: &mut Vec<f32>, taps: &[Vec<f32>]) {
        if let Some(mixer) = self.mixer(layer) {
            *x = mixer.apply(pass, x, taps);
        }
    }

    fn leave(&self, mut exits: Vec<Vec<f32>>) -> Vec<f32> {
        let last = exits.pop().expect("pass 0 always leaves an exit");
        match exits.first() {
            Some(first) if self.runtime.cd_omega != 0.0 => loop_cd_hidden(&last, first, self.runtime.cd_omega, self.cfg.n_embd, self.eps),
            _ => last,
        }
    }

    fn describe(&self) -> String {
        let r = &self.runtime;
        format!(
            "Loop4-HC v3.0: layers {}..{} run {} times, {}, LoopCD ω = {}",
            self.cfg.core_start,
            self.cfg.core_end,
            r.num_passes,
            if r.prompt_split { "prompt split (prompt once)" } else { "uniform" },
            r.cd_omega
        )
    }
}
