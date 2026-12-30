//! GGUF models on llama.cpp.

use std::sync::Arc;
use std::time::{Duration, Instant};

use golem_engine::config::EngineConfig;
use golem_engine::p3_glue::ExpertTierView;
use golem_engine::snapshot::SnapshotCache;
use golem_engine::{
    EngineError, OutputParser, Rendered, Scheduler, Session, SlotEvent, SlotJob, TurnRequest,
};

use super::engine::{Engine, LoadedModel, Turn};
use super::{HealthState, TurnSinks};
use crate::metrics::MetricsSnapshot;

/// Identity of one GGUF file: a replaced or rewritten file changes at least
/// one field (ctime moves on every write and cannot be set back by `touch`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct FileStamp {
    dev: u64,
    ino: u64,
    len: u64,
    pub(super) mtime: (i64, i64),
    ctime: (i64, i64),
}

/// Stamps of every shard of `cfg`'s model (§8.1); `None` when one is unreadable.
pub(super) fn file_stamp(cfg: &EngineConfig) -> Option<Vec<FileStamp>> {
    use std::os::unix::fs::MetadataExt;
    golem_gguf::shards(&cfg.model_path)
        .ok()?
        .iter()
        .map(|p| {
            let m = std::fs::metadata(p).ok()?;
            Some(FileStamp {
                dev: m.dev(),
                ino: m.ino(),
                len: m.len(),
                mtime: (m.mtime(), m.mtime_nsec()),
                ctime: (m.ctime(), m.ctime_nsec()),
            })
        })
        .collect()
}

/// The snapshot cache of the model dropped by an idle unload, kept in RAM for
/// the next load of the same, unchanged files (§8.1). `cache` is `None` only
/// transiently, while a load owns it.
pub(super) struct Parked {
    model: usize,
    pub(super) stamp: Vec<FileStamp>,
    since: Instant,
    cache: Option<SnapshotCache>,
}

impl Parked {
    pub(super) fn new(
        model: usize,
        stamp: Vec<FileStamp>,
        cache: Option<SnapshotCache>,
    ) -> Option<Self> {
        Some(Self {
            model,
            stamp,
            since: Instant::now(),
            cache: Some(cache?),
        })
    }

    pub(super) fn arena_bytes(&self) -> u64 {
        self.cache.as_ref().map_or(0, SnapshotCache::arena_bytes)
    }
}

pub(super) struct LlamaEngine {
    pub(super) parked: Option<Parked>,
    /// Stamps of the loaded files, by model.
    pub(super) stamps: Vec<Option<Vec<FileStamp>>>,
    release_after: Option<Duration>,
    health: Arc<HealthState>,
}

impl LlamaEngine {
    pub(super) fn new(
        models: usize,
        release_after: Option<Duration>,
        health: Arc<HealthState>,
    ) -> Self {
        Self {
            parked: None,
            stamps: vec![None; models],
            release_after,
            health,
        }
    }

    /// Drops the parked cache and reports its locked RAM as released.
    fn drop_parked(&mut self, reason: &str) {
        if let Some(p) = self.parked.take() {
            tracing::info!(
                arena_bytes = p.arena_bytes(),
                reason,
                "dropped parked snapshot cache"
            );
            self.health
                .metrics
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .locked_ram_bytes = 0;
        }
    }
}

impl Engine for LlamaEngine {
    type Model = Scheduler;

    fn load(&mut self, i: usize, cfg: &EngineConfig) -> Result<Scheduler, EngineError> {
        // Stamped before the weights are read, so a file replaced while loaded
        // never matches the state it produced.
        let stamp = file_stamp(cfg);
        // Another model's or a changed file's cache is dropped before the load:
        // it never coexists with another model's weights.
        let reason = self.parked.as_ref().and_then(|p| {
            if p.model != i {
                Some("another model is loading")
            } else if stamp.as_ref() != Some(&p.stamp) {
                Some("model file changed")
            } else {
                None
            }
        });
        if let Some(reason) = reason {
            self.drop_parked(reason);
        }
        let mut reuse = self.parked.as_mut().and_then(|p| p.cache.take());
        let loaded = Session::with_snapshots(cfg, &mut reuse).and_then(Scheduler::new);
        if loaded.is_ok() {
            self.stamps[i] = stamp;
            self.parked = None;
        } else {
            // A cache the failed load did not consume stays parked.
            match (self.parked.as_mut(), reuse) {
                (Some(p), cache @ Some(_)) => p.cache = cache,
                _ => self.drop_parked("load failed"),
            }
        }
        loaded
    }

    fn unload(&mut self, model: Scheduler) {
        drop(model);
    }

    fn park(&mut self, i: usize, model: &mut Scheduler) {
        let cache = model.session().take_snapshots();
        self.parked = self.stamps[i]
            .clone()
            .and_then(|stamp| Parked::new(i, stamp, cache));
        if self.parked.is_none() {
            tracing::warn!("snapshot cache not parked: no file stamp or cache");
        }
    }

    fn parked_bytes(&self) -> u64 {
        self.parked.as_ref().map_or(0, Parked::arena_bytes)
    }

    fn release_in(&self) -> Option<Duration> {
        let since = self.parked.as_ref()?.since;
        Some(self.release_after?.saturating_sub(since.elapsed()))
    }

    fn release(&mut self) {
        self.drop_parked("release timeout");
    }
}

impl LoadedModel for Scheduler {
    fn render(&mut self, req: &TurnRequest<'_>) -> Result<Rendered, EngineError> {
        self.session().render(req)
    }

    fn free_slots(&mut self) -> usize {
        Scheduler::free_slots(self)
    }

    fn admit(&mut self, turn: Turn) -> Result<usize, EngineError> {
        if turn.parity.is_some() {
            return Err(EngineError::InvalidConfig(
                "parity steps come from Session::chat_turn_parity".into(),
            ));
        }
        let job = SlotJob {
            tokens: self.tokenize(&turn.rendered.prompt)?,
            sampling: turn.sampling,
            max_tokens: turn.max_tokens,
            stop: turn.stop,
            cancel: turn.cancel,
            // Kept for its parser; only tool-mode renders carry a grammar.
            rendered: turn.parsed.then_some(turn.rendered),
        };
        let Ok(slot) = Scheduler::admit(self, job) else {
            unreachable!("admit runs only while a slot is free");
        };
        Ok(slot)
    }

    fn step(&mut self, out: &mut dyn FnMut(usize, SlotEvent)) -> Result<(), EngineError> {
        Scheduler::step(self, out).map(|_| ())
    }

    fn parser(&self, slot: usize) -> Option<&OutputParser> {
        Scheduler::parser(self, slot)
    }

    fn storage_lost(&mut self) -> bool {
        self.session().storage_health() == Some(golem_store::InstanceHealth::FatalIo)
    }

    fn take_degraded(&mut self) -> Option<u32> {
        Scheduler::take_degraded(self)
    }

    fn device_cache_experts(&mut self) -> Option<u32> {
        self.session().device_cache_experts()
    }

    fn skip_ratio(&mut self) -> Option<f64> {
        self.session().device_cache_stats().map(|s| s.skip_ratio)
    }

    fn metrics(&mut self, m: &mut MetricsSnapshot) {
        m.refresh(self.session());
    }

    fn expert_tiers(&mut self) -> Option<ExpertTierView> {
        self.session().expert_tier_view()
    }

    fn save_warm_state(&mut self) -> std::io::Result<()> {
        self.session().save_warm_state()
    }

    fn start_records(&mut self, sinks: &mut TurnSinks) -> Result<(), EngineError> {
        // The header hashes the model file: paid at load, not by the first
        // request.
        if let Some(f) = sinks.trace.as_mut() {
            // Not the load self-check decode's records.
            self.session().discard_turn_records();
            self.session().write_routing_trace(f)?;
        }
        Ok(())
    }

    /// Best-effort like `run`'s: a write error is logged, never fails the
    /// request. A cancelled turn's partial rows are kept (the routing ran).
    fn flush_records(&mut self, sinks: &mut TurnSinks, ok: bool) {
        use std::io::{BufWriter, Write};
        let s = self.session();
        if !ok {
            s.discard_turn_records();
            return;
        }
        // One write(2) per turn, not per row (~21k trace rows per 511-step turn).
        if let Some(f) = sinks.timing.as_mut() {
            let mut w = BufWriter::new(f);
            if let Err(e) = s.write_timing(&mut w).and_then(|()| w.flush()) {
                tracing::warn!("timing csv: {e}");
            }
        }
        if let Some(f) = sinks.trace.as_mut() {
            let mut w = BufWriter::new(f);
            if let Err(e) = s.write_routing_trace(&mut w).and_then(|()| w.flush()) {
                tracing::warn!("routing trace: {e}");
            }
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    fn inject(&mut self, hooks: &super::TestHooks) {
        use std::sync::atomic::Ordering::SeqCst;
        if hooks.fail_storage.swap(false, SeqCst) {
            self.session().fail_storage_for_test();
        }
        if hooks.fail_storage_in_read.swap(false, SeqCst) {
            self.session().fail_storage_in_read_for_test();
        }
        if let n @ 1.. = hooks.fail_gen_step.swap(0, SeqCst) {
            self.session().fail_generation_step_for_test(n);
        }
        if hooks.fail_storage_in_stream_read.swap(false, SeqCst) {
            self.session().fail_storage_in_stream_read_for_test();
        }
    }
}
