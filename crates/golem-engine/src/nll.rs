//! Per-token negative log-likelihood of given documents, for comparing how
//! well two model files predict the same text.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crate::error::EngineError;
use crate::scheduler::{Scheduler, SlotEvent, SlotJob};
use crate::slot::SamplingParams;

/// `-log softmax(logits)[token]`.
///
/// # Errors
/// [`EngineError::Score`] if `token` has no logit or any logit is non-finite.
pub fn nll(logits: &[f32], token: usize) -> Result<f64, EngineError> {
    let own = logits
        .get(token)
        .filter(|_| logits.iter().all(|l| l.is_finite()));
    let Some(&own) = own else {
        return Err(EngineError::Score("missing or non-finite logits".into()));
    };
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits
        .iter()
        .map(|&l| (f64::from(l) - f64::from(max)).exp())
        .sum();
    Ok(sum.ln() - (f64::from(own) - f64::from(max)))
}

/// The document being scored: tokens to force, and the values so far.
pub(crate) struct Forced {
    tokens: Vec<i32>,
    nll: Result<Vec<f64>, EngineError>,
}

impl Forced {
    /// Scores the token after generation step `position` and returns it.
    pub(crate) fn step(&mut self, position: u32, logits: &[f32]) -> i32 {
        let token = self.tokens[position as usize + 1];
        if let Ok(v) = &mut self.nll {
            match nll(logits, token as usize) {
                Ok(x) => v.push(x),
                Err(e) => self.nll = Err(e),
            }
        }
        token
    }
}

/// Whether [`score_document`] accepts `tokens`.
///
/// # Errors
/// [`EngineError::Score`] if the document is too short or longer than the
/// context, or has unknown or end-of-generation tokens.
pub fn check_document(sch: &mut Scheduler, tokens: &[i32]) -> Result<(), EngineError> {
    let bad = |m: String| Err(EngineError::Score(m));
    let (inner, _) = sch.session().parts();
    let (n_ctx, n_vocab) = (inner.n_ctx_seq() as usize, inner.n_vocab());
    if !(2..=n_ctx).contains(&tokens.len()) {
        return bad(format!("{} tokens, expected 2..={n_ctx}", tokens.len()));
    }
    for &t in tokens {
        if !(0..n_vocab).contains(&t) || inner.is_eog(t) {
            return bad(format!("token {t} is unknown or ends the generation"));
        }
    }
    Ok(())
}

/// Feeds `tokens` through a fresh sequence one by one, without a chat
/// template: the NLL of every token after the first.
///
/// # Errors
/// As [`check_document`]; [`EngineError::Score`] if cancelled or on non-finite
/// logits; or the decode error that stopped it.
pub fn score_document(
    sch: &mut Scheduler,
    tokens: &[i32],
    cancel: &Arc<AtomicBool>,
) -> Result<Vec<f64>, EngineError> {
    check_document(sch, tokens)?;
    let (inner, _) = sch.session().parts();
    inner.nll = Some(Forced {
        tokens: tokens.to_vec(),
        nll: Ok(Vec::with_capacity(tokens.len() - 1)),
    });
    let ran = run(sch, tokens, cancel);
    let scored = sch.session().parts().0.nll.take();
    ran?;
    let values = scored.map_or_else(|| Ok(Vec::new()), |f| f.nll)?;
    if values.len() != tokens.len() - 1 {
        return Err(EngineError::Score(format!(
            "stopped after {} of {} tokens",
            values.len(),
            tokens.len() - 1
        )));
    }
    Ok(values)
}

fn run(sch: &mut Scheduler, tokens: &[i32], cancel: &Arc<AtomicBool>) -> Result<(), EngineError> {
    let job = SlotJob {
        tokens: tokens[..1].to_vec(),
        sampling: SamplingParams::default(),
        max_tokens: Some(tokens.len() as u32 - 1),
        stop: Vec::new(),
        cancel: cancel.clone(),
        rendered: None,
    };
    if sch.admit(job).is_err() {
        return Err(EngineError::Score("no free slot".into()));
    }
    let mut failed = None;
    while sch.step(&mut |_, e| {
        if let SlotEvent::Failed(e) = e {
            failed = Some(e);
        }
    })? {}
    failed.map_or(Ok(()), Err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_logits_give_ln_n() {
        assert!((nll(&[0.0; 4], 2).unwrap() - 4f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn large_logits_do_not_overflow() {
        let v = nll(&[1e4, 1e4 - 1.0], 1).unwrap();
        assert!((v - (1.0 + (-1f64).exp().ln_1p())).abs() < 1e-12);
    }

    #[test]
    fn non_finite_logits_are_an_error() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(nll(&[0.0, bad], 0).is_err());
        }
    }
}
