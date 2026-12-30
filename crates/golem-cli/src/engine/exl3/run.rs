//! `golem run` through the EXL3 engine in this process, unless a running
//! instance can serve it.

use std::error::Error;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{RecvTimeoutError, sync_channel};
use std::time::Duration;

use golem_engine::FinishReason;
use golem_engine::config::EngineConfig;

use super::Exl3Engine;
use super::chat::Chat;
use super::config::command_config;
use crate::config::Layers;
use crate::engine::Engine as _;
use crate::engine::parity::{Dump, write_dump};
use crate::run::{Admitted, RunArgs, Talk, attach_or_admit, one_shot, repl};
use crate::sys::Shutdown;

/// Every field is named, so a new flag does not compile until it is sorted.
fn refuse_flags(args: &RunArgs) -> Result<(), String> {
    let RunArgs {
        model: _,
        prompt,
        parity_dump,
        keep: _,
        new: _,
        allow_overcommit: _,
        ignore_eos: _,
        nll_tokens,
        nll_out,
        engine: _, // sorted by config::refused
    } = args;
    // One prompt, as for GGUF: the dump's header has room for no more.
    if parity_dump.is_some() && prompt.is_none() {
        return Err("--parity-dump requires --prompt".into());
    }
    let found: Vec<_> = [
        ("--nll-tokens", nll_tokens.is_some()),
        ("--nll-out", nll_out.is_some()),
    ]
    .into_iter()
    .filter_map(|(flag, on)| on.then_some(flag))
    .collect();
    if found.is_empty() {
        return Ok(());
    }
    Err(format!("{}: not available in exl3 mode", found.join(", ")))
}

struct Exl3Talk<'a> {
    chat: &'a mut Chat,
    n_predict: u32,
}

impl Talk for Exl3Talk<'_> {
    fn turn(
        &mut self,
        history: &[(&'static str, String)],
        cancel: &Arc<AtomicBool>,
        out: &mut dyn FnMut(&str),
    ) -> Result<FinishReason, Box<dyn Error>> {
        let history: Vec<_> = history
            .iter()
            .map(|(role, content)| serde_json::json!({"role": role, "content": content}))
            .collect();
        Ok(self.chat.ask(&history, self.n_predict, cancel, out)?.finish)
    }

    /// `refused` leaves no timing or trace file to write.
    fn finished(&mut self) {}

    fn lost(&self) -> bool {
        self.chat.lost()
    }
}

/// `--prompt --parity-dump FILE`: one answer, its samples written to `dump`
/// instead of its text to stdout.
fn one_shot_parity(
    chat: &mut Chat,
    model: &Path,
    prompt: &str,
    dump: &Path,
    n_predict: u32,
    shutdown: &Shutdown,
) -> Result<(), Box<dyn Error>> {
    let (answer, steps) = chat.ask_parity(prompt, n_predict, &shutdown.cancel)?;
    if answer.finish == FinishReason::Cancelled {
        shutdown.check()?;
    }
    let files = Exl3Engine.weight_files(model)?;
    let written = write_dump(
        dump,
        &Dump {
            model: &files,
            // ExLlamaV3 computes on the card only.
            backend: "hip",
            offload: true,
            prompt_tokens: answer.prompt_tokens.into(),
            n_predict,
            steps: &steps,
        },
    );
    // The hash read every expert through the page cache.
    crate::optimize::evict(&files)?;
    written
}

/// [`Chat::load`], given up on a signal: a load cannot be stopped from
/// outside, so the caller must then exit the process, which frees the card.
fn load(
    name: String,
    config: EngineConfig,
    overcommit: bool,
    reserve: golem_server::Reserve,
    shutdown: &Shutdown,
) -> Result<Chat, Box<dyn Error>> {
    let (tx, rx) = sync_channel(1);
    std::thread::spawn(move || {
        let loaded = Chat::load(&name, config, overcommit, reserve).map_err(|e| e.to_string());
        let _ = tx.send(loaded);
    });
    loop {
        shutdown.check()?;
        match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(loaded) => return Ok(loaded?),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return Err("the exl3 load panicked".into()),
        }
    }
}

pub(super) fn run(args: &RunArgs, model: &Path, layers: Layers<'_>) -> Result<(), Box<dyn Error>> {
    refuse_flags(args)?;
    let name = Exl3Engine.default_name(model)?;
    let (mut config, requested_snapshot) =
        command_config(&name, model, &args.engine, &layers, &layers, 1)?;
    config.ignore_eos = args.ignore_eos;
    let n_predict = config.n_predict;
    let Some(Admitted {
        reg,
        guard,
        shutdown,
    }) = attach_or_admit(
        args,
        name.clone(),
        &config,
        requested_snapshot,
        // A running instance reports no samples and stops at an end token.
        args.parity_dump.is_none() && !args.ignore_eos,
        &layers,
    )?
    else {
        return Ok(());
    };
    let guard = Arc::new(guard);
    let reserve = crate::serve::reserve(
        &reg,
        &guard,
        Exl3Engine.machine().vram_total,
        args.allow_overcommit,
    );
    let mut chat = load(name, config, args.allow_overcommit, reserve, &shutdown)?;
    guard.update(|i| i.health = "healthy".into());
    let result = if let (Some(prompt), Some(dump)) = (&args.prompt, &args.parity_dump) {
        one_shot_parity(&mut chat, model, prompt, dump, n_predict, &shutdown)
    } else {
        let talk = &mut Exl3Talk {
            chat: &mut chat,
            n_predict,
        };
        match &args.prompt {
            Some(prompt) => one_shot(talk, prompt, &shutdown),
            None => {
                let mut lines = shutdown.stdin_lines();
                repl(talk, &shutdown, || lines.next_line())
            }
        }
    };
    let closed = chat.close();
    result.and(closed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run::tests::parse_run_args;

    #[test]
    fn flags_the_exl3_engine_cannot_honour_are_refused_by_name() {
        let refuse =
            |flags: &[&str]| refuse_flags(&parse_run_args(&[&["run", "m"], flags].concat())).err();
        let e = refuse(&["--nll-tokens", "f", "--nll-out", "g"]).unwrap();
        assert!(e.contains("--nll-tokens, --nll-out"), "{e}");
        let e = refuse(&["--parity-dump", "f"]).unwrap();
        assert_eq!(e, "--parity-dump requires --prompt");
        for flags in [
            &["--prompt", "hi"][..],
            &["--ignore-eos"],
            &["--prompt", "hi", "--parity-dump", "f", "--ignore-eos"],
        ] {
            assert_eq!(refuse(flags), None);
        }
    }
}
