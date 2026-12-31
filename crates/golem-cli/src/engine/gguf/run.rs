//! `golem run` through a llama.cpp session in this process, unless a running
//! instance can serve it.

use std::error::Error;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use golem_engine::FinishReason;
use golem_engine::TurnRequest;
use golem_engine::config::{EngineConfig, PrefetchMode};
use golem_engine::session::{ChatTurn, Session};
use golem_engine::timing::TimingRecorder;

use super::config::engine_config;
use super::nll::score_documents;
use super::parity;
use crate::run::{
    Admitted, RunArgs, Talk, attach_or_admit, fork_commit, one_shot, repl, resolved_config_line,
};

/// Loads the model, then either prints a single completion (`--prompt`) or
/// serves a multi-turn chat REPL on stdin until EOF.
pub(super) fn run(
    args: &RunArgs,
    model: &Path,
    layers: crate::config::Layers<'_>,
) -> Result<(), Box<dyn Error>> {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    let ram_free = if args.allow_overcommit {
        u64::MAX
    } else {
        sys.available_memory()
    };
    let (mut config, requested_snapshot) =
        engine_config(&args.engine, model, 1, &layers, ram_free)?;
    config.ignore_eos = args.ignore_eos;
    if args.nll_tokens.is_some() && config.kld_force.is_some() {
        return Err("--nll-tokens and --kld-force both choose the next token".into());
    }
    // A served instance samples with its own chain and was loaded with its
    // own page-in mode: an EOG-suppressed or role-major run must load
    // in-process.
    let needs_in_process =
        config.ignore_eos || config.role_major_pagein || args.nll_tokens.is_some();
    let model_name = model
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    // Session::new doesn't poll the shutdown flag, so a signal during model
    // load is honoured once it finishes; `stop` SIGKILLs after TEARDOWN.
    let Some(Admitted {
        shutdown, guard, ..
    }) = attach_or_admit(
        args,
        model_name,
        &config,
        requested_snapshot,
        args.parity_dump.is_none() && !needs_in_process,
        &layers,
    )?
    else {
        return Ok(());
    };
    // §11 CSV lifecycle: truncate before the load (fail fast), header once
    // the session reports its starting K, rows appended per turn end. A
    // failed load leaves the CSV empty.
    let mut timing_out = config
        .timing_csv
        .as_ref()
        .map(std::fs::File::create)
        .transpose()?;
    // Routing trace (§2.3 step 4): same turn-end flush lifecycle as the CSV.
    let mut trace_out = match &config.routing_trace {
        Some(path) => Some(std::fs::File::create(path)?),
        None => None,
    };
    // The timing recorder holds `n_predict` rows; a document can fill the context.
    if args.nll_tokens.is_some() {
        config.n_predict = config.n_ctx;
    }
    let mut session = Session::new(&config)?;
    guard.update(|i| i.health = "healthy".into());
    if let Some(k) = session.device_cache_experts() {
        eprintln!("golem: device cache {k} expert slots per layer");
    }
    if let Some(f) = timing_out.as_mut() {
        TimingRecorder::header(
            f,
            env!("CARGO_PKG_VERSION"),
            &fork_commit(),
            &resolved_config_line(&EngineConfig {
                device_cache_experts: session
                    .device_cache_experts()
                    .unwrap_or(config.device_cache_experts),
                ..config.clone()
            }),
        )?;
        f.flush()?;
    }

    let mut recorded = None;
    let result = if let (Some(input), Some(out)) = (&args.nll_tokens, &args.nll_out) {
        let mut sch = golem_engine::Scheduler::new(session)?;
        let scored = score_documents(
            &mut sch,
            model,
            &golem_plan::kv_cache_types(config.cache_type_k, config.cache_type_v),
            (input, out),
            &shutdown,
            &mut timing_out,
            &mut trace_out,
        );
        session = sch.into_session();
        scored
    } else {
        match (&args.prompt, &args.parity_dump) {
            (Some(prompt), Some(_)) => {
                parity::record(&mut session, prompt, &shutdown).map(|r| recorded = Some(r))
            }
            (Some(prompt), None) => one_shot(
                &mut Llama {
                    session: &mut session,
                    timing_out: &mut timing_out,
                    trace_out: &mut trace_out,
                },
                prompt,
                &shutdown,
            ),
            // The dump records exactly one prompt (header `prompt_tokens`), so a
            // multi-turn REPL dump would be ill-defined — refuse it up front.
            (None, Some(_)) => Err("--parity-dump requires --prompt".into()),
            (None, None) => {
                let mut lines = shutdown.stdin_lines();
                repl(
                    &mut Llama {
                        session: &mut session,
                        timing_out: &mut timing_out,
                        trace_out: &mut trace_out,
                    },
                    &shutdown,
                    || lines.next_line(),
                )
            }
        }
    };
    if let Err(e) = session.finish_kld() {
        eprintln!("error: kld dump: {e}");
        return Err(e.into());
    }
    if let Some((layers, replaced, skipped)) = session.miss_policy_stats()
        && config.miss_policy != golem_engine::config::MissPolicy::Off
    {
        eprintln!("golem: miss_policy layers={layers} replaced={replaced} skipped={skipped}");
    }
    // §6.5 metrics for the whole run: stderr, and the timing CSV's trailer.
    if let Some(stats) = session
        .prefetch_stats()
        .filter(|s| s.mode != PrefetchMode::Off)
    {
        eprintln!("golem: {stats}");
        // A trailer write failure must not mask the run's own result.
        if let Some(Err(e)) = timing_out
            .as_mut()
            .map(|f| writeln!(f, "# {stats}").and_then(|()| f.flush()))
        {
            eprintln!("golem: timing CSV trailer: {e}");
        }
    }
    if let Some([head, len, align]) = session.p3_hooks().and_then(|h| h.scratch_by_reason()) {
        let n = head + len + align;
        let line = format!("store scratch_planes={n} head={head} len={len} align={align}");
        eprintln!("golem: {line}");
        if let Some(Err(e)) = timing_out
            .as_mut()
            .map(|f| writeln!(f, "# {line}").and_then(|()| f.flush()))
        {
            eprintln!("golem: timing CSV trailer: {e}");
        }
    }
    if let Some(dc) = session.device_cache_stats() {
        let line = format!(
            "device_cache bytes_copied={} bytes_skipped={} evictions={} early_h2d_units={} \
             victim_ring_units={} victim_ring_full={}",
            dc.bytes_copied,
            dc.bytes_skipped,
            dc.evictions,
            dc.early_h2d_units,
            dc.victim_ring_units,
            dc.victim_ring_full
        );
        eprintln!("golem: {line}");
        if let Some(Err(e)) = timing_out
            .as_mut()
            .map(|f| writeln!(f, "# {line}").and_then(|()| f.flush()))
        {
            eprintln!("golem: timing CSV trailer: {e}");
        }
    }
    if let (Some(p), Some(h)) = (session.p3_stats(), session.p3_hooks()) {
        let line = pool_stats_line(
            p.split_units.load(std::sync::atomic::Ordering::Relaxed),
            h.ensure_calls(),
        );
        eprintln!("golem: {line}");
        if let Some(Err(e)) = timing_out
            .as_mut()
            .map(|f| writeln!(f, "# {line}").and_then(|()| f.flush()))
        {
            eprintln!("golem: timing CSV trailer: {e}");
        }
    }
    result?;
    // Frees the card and the pool before the long hash.
    drop(session);
    if let (Some(dump), Some(turn)) = (&args.parity_dump, recorded) {
        parity::write(&turn, model, dump, config.n_predict, &shutdown)?;
    }
    Ok(())
}

/// End-of-run RAM pool line (stderr and `# pool …` CSV trailer, §11).
fn pool_stats_line(split_units: u64, ensure_calls: usize) -> String {
    format!("pool split_units={split_units} ensure_calls={ensure_calls}")
}

/// The session and the files its turns append to.
struct Llama<'a> {
    session: &'a mut Session,
    timing_out: &'a mut Option<std::fs::File>,
    trace_out: &'a mut Option<std::fs::File>,
}

impl Talk for Llama<'_> {
    fn turn(
        &mut self,
        history: &[(&'static str, String)],
        cancel: &Arc<AtomicBool>,
        out: &mut dyn FnMut(&str),
    ) -> Result<FinishReason, Box<dyn Error>> {
        let turns: Vec<ChatTurn<'_>> = history
            .iter()
            .map(|(role, content)| ChatTurn { role, content })
            .collect();
        let req = TurnRequest::new(&turns).cancel(Some(cancel.clone()));
        Ok(self.session.turn(&req, out)?.finish)
    }

    /// Best-effort post-streaming: logs, does not fail the run.
    fn finished(&mut self) {
        if let Err(e) = flush_timing(self.session, self.timing_out) {
            eprintln!("error: timing csv: {e}");
        }
        if let Err(e) = flush_trace(self.session, self.trace_out) {
            eprintln!("error: routing trace: {e}");
        }
    }

    /// A failed turn leaves the session usable.
    fn lost(&self) -> bool {
        false
    }
}

/// §11: appends the turn's recorded rows to the CSV file (the recorder
/// survives the flush; it is reset by the engine at the next turn start).
pub(super) fn flush_timing(
    session: &mut Session,
    timing_out: &mut Option<std::fs::File>,
) -> Result<(), Box<dyn Error>> {
    if let Some(f) = timing_out.as_mut() {
        session.write_timing(f)?;
        f.flush()?;
    }
    Ok(())
}

/// Flushes the turn's buffered routing-trace records (ring resets for the
/// next turn). Best-effort like the CSV.
pub(super) fn flush_trace(
    session: &mut Session,
    trace_out: &mut Option<std::fs::File>,
) -> Result<(), Box<dyn Error>> {
    if let Some(f) = trace_out.as_mut() {
        session.write_routing_trace(f)?;
        f.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_stats_line_names_split_units_and_ensure_calls() {
        assert_eq!(pool_stats_line(3, 17), "pool split_units=3 ensure_calls=17");
    }
}
