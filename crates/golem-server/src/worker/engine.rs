//! What the worker needs from an engine and from a model it has loaded. No
//! method has a default body: an engine that lacks a feature says so in its
//! own code, or it does not compile.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use golem_engine::config::EngineConfig;
use golem_engine::p3_glue::ExpertTierView;
use golem_engine::{
    EngineError, OutputParser, ParityStep, Rendered, SamplingParams, SlotEvent, TurnRequest,
};

use super::TurnSinks;
use crate::metrics::MetricsSnapshot;

/// Loads and unloads the served models, on the worker's thread. `i` is a
/// model's index in the worker's model order. An engine that dies outside a
/// turn sets the health `fatal` itself.
pub(super) trait Engine {
    /// A model in memory.
    type Model: LoadedModel;

    fn load(&mut self, i: usize, cfg: &EngineConfig) -> Result<Self::Model, EngineError>;

    /// Frees `model`; its memory is free on return.
    fn unload(&mut self, model: Self::Model);

    /// Before an idle unload of `model`: keeps what its next load can reuse.
    fn park(&mut self, i: usize, model: &mut Self::Model);

    /// Locked RAM [`Engine::park`] holds.
    fn parked_bytes(&self) -> u64;

    /// Time until the parked state is due for release; `None` = never.
    fn release_in(&self) -> Option<Duration>;

    /// Releases the parked state.
    fn release(&mut self);
}

/// One rendered request.
pub(super) struct Turn {
    pub rendered: Rendered,
    /// The answer goes through the render's parser.
    pub parsed: bool,
    pub sampling: SamplingParams,
    /// `None` = `EngineConfig::n_predict`.
    pub max_tokens: Option<u32>,
    pub stop: Vec<String>,
    /// Set by the client (disconnect) or drain.
    pub cancel: Arc<AtomicBool>,
    /// `Job::parity`.
    pub parity: Option<std::sync::mpsc::Sender<Vec<ParityStep>>>,
}

/// A loaded model with a fixed number of slots, one request in each.
pub(super) trait LoadedModel {
    fn render(&mut self, req: &TurnRequest<'_>) -> Result<Rendered, EngineError>;

    fn free_slots(&mut self) -> usize;

    /// Starts `turn` in a free slot and returns the slot. `Err`: the request
    /// is invalid and no slot was taken. Called only while a slot is free.
    fn admit(&mut self, turn: Turn) -> Result<usize, EngineError>;

    /// Advances every busy slot and reports text and finished turns by slot.
    /// `Err` leaves every slot unusable.
    fn step(&mut self, out: &mut dyn FnMut(usize, SlotEvent)) -> Result<(), EngineError>;

    /// The parser of a slot's current or just finished turn.
    fn parser(&self, slot: usize) -> Option<&OutputParser>;

    /// The model's files can no longer be read.
    fn storage_lost(&mut self) -> bool;

    /// Expert-cache K of a degraded step since the last call.
    fn take_degraded(&mut self) -> Option<u32>;

    /// Experts per layer in VRAM.
    fn device_cache_experts(&mut self) -> Option<u32>;

    /// Share of expert copies the device cache saved.
    fn skip_ratio(&mut self) -> Option<f64>;

    fn metrics(&mut self, m: &mut MetricsSnapshot);

    fn expert_tiers(&mut self) -> Option<ExpertTierView>;

    fn save_warm_state(&mut self) -> std::io::Result<()>;

    /// Writes the per-turn record files' headers, once after the load.
    fn start_records(&mut self, sinks: &mut TurnSinks) -> Result<(), EngineError>;

    /// Appends a finished turn's records; drops a failed one's.
    fn flush_records(&mut self, sinks: &mut TurnSinks, ok: bool);

    #[cfg(any(test, feature = "test-support"))]
    fn inject(&mut self, hooks: &super::TestHooks);
}
