//! `golem run --nll-tokens`: scores documents into an `--nll-out` file.

use std::error::Error;
use std::io::{Read, Seek, Write};
use std::path::Path;

use serde::Serialize;

use super::run::{flush_timing, flush_trace};

/// One `--nll-tokens` line.
#[derive(serde::Deserialize)]
struct NllDoc {
    id: String,
    domain: String,
    tokens: Vec<i32>,
}

/// One `--nll-out` line. `model`, `shards`, `cache_types` and `tokens` tie the
/// values to what was scored.
#[derive(Serialize, serde::Deserialize)]
struct NllRow {
    id: String,
    domain: String,
    model: String,
    shards: Vec<(String, u64, u64)>,
    cache_types: String,
    tokens: Vec<i32>,
    nll: Vec<f64>,
}

/// Whether `text`, which has no line end, is the start of an [`NllRow`] cut
/// short by an interrupted write: neither a whole row nor another file's
/// content.
fn is_cut_row(text: &str) -> bool {
    const START: &str = "{\"id\":";
    START.starts_with(text)
        || text.starts_with(START)
            && serde_json::from_str::<NllRow>(text).is_err_and(|e| e.is_eof())
}

/// Scores the documents of `input` that `out` does not hold yet, one flushed
/// line each. A partial last line (interrupted write) is dropped first.
pub(super) fn score_documents(
    sch: &mut golem_engine::Scheduler,
    model: &Path,
    cache_types: &str,
    (input, out): (&Path, &Path),
    shutdown: &crate::sys::Shutdown,
    timing_out: &mut Option<std::fs::File>,
    trace_out: &mut Option<std::fs::File>,
) -> Result<(), Box<dyn Error>> {
    let docs = std::fs::read_to_string(input)?
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<Vec<NllDoc>, _>>()?;
    let mut ids = std::collections::HashSet::new();
    for d in &docs {
        if !ids.insert(&d.id) {
            return Err(format!("{}: appears twice in {}", d.id, input.display()).into());
        }
        golem_engine::nll::check_document(sch, &d.tokens).map_err(|e| format!("{}: {e}", d.id))?;
    }

    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(out)?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    // A write cut inside a character leaves an unfinished one at the end.
    let valid = match std::str::from_utf8(&bytes) {
        Err(e) if e.error_len().is_none() => e.valid_up_to(),
        _ => bytes.len(),
    };
    bytes.truncate(valid);
    let mut text = String::from_utf8(bytes)
        .map_err(|e| format!("{}: not an --nll-out file: {e}", out.display()))?;
    let last = text.rfind('\n').map_or(0, |i| i + 1);
    if is_cut_row(&text[last..]) {
        text.truncate(last);
    }
    let done = text
        .lines()
        .map(|l| serde_json::from_str::<NllRow>(l).map(|r| (r.id.clone(), r)))
        .collect::<Result<std::collections::HashMap<_, _>, _>>()
        .map_err(|e| format!("{}: not an --nll-out file: {e}", out.display()))?;
    file.set_len(text.len() as u64)?;
    file.seek(std::io::SeekFrom::Start(text.len() as u64))?;
    if !text.is_empty() && !text.ends_with('\n') {
        writeln!(file)?;
    }

    let shards = golem_gguf::shard_stamps(model)?;
    let model = model.to_string_lossy();
    let total = docs.len();
    for (i, doc) in docs.into_iter().enumerate() {
        if let Some(row) = done.get(&doc.id) {
            if row.model != model
                || row.tokens != doc.tokens
                || row.shards != shards
                || row.cache_types != cache_types
            {
                return Err(format!(
                    "{}: {} holds it for another model, text or cache type",
                    doc.id,
                    out.display()
                )
                .into());
            }
            continue;
        }
        let t0 = std::time::Instant::now();
        let scored = golem_engine::nll::score_document(sch, &doc.tokens, &shutdown.cancel);
        if let Err(e) = flush_timing(sch.session(), timing_out) {
            eprintln!("error: timing csv: {e}");
        }
        if let Err(e) = flush_trace(sch.session(), trace_out) {
            eprintln!("error: routing trace: {e}");
        }
        shutdown.check()?;
        let nll = scored.map_err(|e| format!("{}: {e}", doc.id))?;
        eprintln!(
            "golem: scored {}/{total} {} mean_nll={:.4} s={:.0}",
            i + 1,
            doc.id,
            nll.iter().sum::<f64>() / nll.len() as f64,
            t0.elapsed().as_secs_f64()
        );
        let row = NllRow {
            id: doc.id,
            domain: doc.domain,
            model: model.to_string(),
            shards: shards.clone(),
            cache_types: cache_types.to_owned(),
            tokens: doc.tokens,
            nll,
        };
        writeln!(file, "{}", serde_json::to_string(&row)?)?;
        file.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_cut_row_is_dropped_from_the_nll_file() {
        let row = r#"{"id":"a","domain":"d","model":"m","shards":[["m",1,2]],"cache_types":"f16/f16","tokens":[1],"nll":[0.5]}"#;
        for n in 0..row.len() {
            assert!(is_cut_row(&row[..n]), "{}", &row[..n]);
        }
        for other in [
            row,
            &format!("{row}{row}"),
            r#"{"id":"a","domain":"d","tokens":[1]}"#,
            r#"{"model_type":"glm5_next"}"#,
            "text",
        ] {
            assert!(!is_cut_row(other), "{other}");
        }
    }
}
