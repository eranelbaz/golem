//! `golem run --prompt --parity-dump` through a llama.cpp session.

use std::error::Error;
use std::path::Path;

use golem_engine::session::{ChatTurn, Session};
use golem_llama_sys::substrate_backend;

use crate::engine::parity::{Dump, write_dump};
use crate::sys::Shutdown;

/// `--prompt --parity-dump <FILE>`: one parity turn (same greedy decode as
/// `chat_turn`, per-step token + top-2 logits recorded, no text streamed),
/// then the JSONL dump written atomically.
pub(super) fn one_shot_parity(
    session: &mut Session,
    model_path: &Path,
    prompt: &str,
    dump_path: &Path,
    n_predict: u32,
    shutdown: &Shutdown,
) -> Result<(), Box<dyn Error>> {
    let messages = [ChatTurn {
        role: "user",
        content: prompt,
    }];
    let mut steps = Vec::new();
    session.chat_turn_parity(&messages, &mut steps)?;
    write_dump(
        dump_path,
        &Dump {
            model: &[model_path.to_owned()],
            backend: substrate_backend().as_str(),
            offload: session.offloaded(),
            prompt_tokens: u64::try_from(session.last_prompt_tokens().len()).unwrap_or(u64::MAX),
            n_predict,
            steps: &steps,
        },
        || shutdown.check(),
    )
}
