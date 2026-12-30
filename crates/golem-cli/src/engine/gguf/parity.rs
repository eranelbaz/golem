//! `golem run --prompt --parity-dump` through a llama.cpp session.

use std::error::Error;
use std::path::Path;

use golem_engine::session::{ChatTurn, Session};
use golem_engine::{FinishReason, ParityStep, TurnRequest};
use golem_llama_sys::substrate_backend;

use crate::engine::parity::{Dump, write_dump};
use crate::sys::Shutdown;

/// A finished parity turn.
pub(super) struct Recorded {
    offload: bool,
    prompt_tokens: u32,
    steps: Vec<ParityStep>,
}

/// `--prompt --parity-dump <FILE>`: one parity turn (same greedy decode as
/// `chat_turn`, per-step token + top-2 logits recorded, no text streamed).
pub(super) fn record(
    session: &mut Session,
    prompt: &str,
    shutdown: &Shutdown,
) -> Result<Recorded, Box<dyn Error>> {
    let messages = [ChatTurn {
        role: "user",
        content: prompt,
    }];
    let req = TurnRequest::new(&messages).cancel(Some(shutdown.cancel.clone()));
    let mut steps = Vec::new();
    let out = session.turn_parity(&req, &mut steps)?;
    if out.finish == FinishReason::Cancelled {
        shutdown.check()?;
    }
    Ok(Recorded {
        offload: session.offloaded(),
        prompt_tokens: out.prompt_tokens,
        steps,
    })
}

/// Writes the JSONL dump of `turn` atomically.
pub(super) fn write(
    turn: &Recorded,
    model_path: &Path,
    dump_path: &Path,
    n_predict: u32,
    shutdown: &Shutdown,
) -> Result<(), Box<dyn Error>> {
    write_dump(
        dump_path,
        &Dump {
            model: &[model_path.to_owned()],
            backend: substrate_backend().as_str(),
            offload: turn.offload,
            prompt_tokens: turn.prompt_tokens.into(),
            n_predict,
            steps: &turn.steps,
        },
        || shutdown.check(),
    )
}
