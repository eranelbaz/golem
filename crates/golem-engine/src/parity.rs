//! Parity dump support (T2 harness leg): the per-generation-step record
//! type and the top-2 logits fetch backing `Session::chat_turn_parity`.
//! The logits row itself is read in session.rs (FFI glue); this module is safe.

use golem_llama_sys::raw;
use serde::Serialize;

/// One generation step of a parity dump: the sampler's token choice plus the
/// two largest logits of the row it was sampled from. Serialized directly by
/// the `golem run` dump writer (frozen field order = declaration order).
#[derive(Serialize)]
pub struct ParityStep {
    /// 0-based generation-step index (not `llama_pos`).
    pub position: u32,
    /// Token id returned by `llama_sampler_sample` (greedy chain — never a
    /// recomputed argmax; tie-breaks belong to llama.cpp).
    pub token: i32,
    /// Largest logit of the sampled logits row.
    pub top1: f32,
    /// Second-largest logit (`0.0` when the row has fewer than two entries).
    pub top2: f32,
}

/// The two largest values of `logits` as a `(top1, top2)` pair with
/// `top1 >= top2`. Ties count twice (`[5, 5, 3]` → `(5.0, 5.0)`); fewer than
/// two entries yield `0.0` in the vacant slots; NaN entries and the `skip`
/// token ids (the sampler's suppressed EOG tokens, so the record matches
/// what it can emit) never rank.
pub(crate) fn top2_of(logits: &[f32], skip: &[raw::llama_logit_bias]) -> (f32, f32) {
    let mut top = [f32::NEG_INFINITY; 2];
    let ranked = logits
        .iter()
        .enumerate()
        .filter(|(i, _)| !skip.iter().any(|b| b.token as usize == *i));
    for (_, &v) in ranked {
        if v > top[0] {
            top[1] = top[0];
            top[0] = v;
        } else if v > top[1] {
            top[1] = v;
        }
    }
    match logits.len() {
        0 => (0.0, 0.0),
        1 => (top[0], 0.0),
        _ => (top[0], top[1]),
    }
}

#[cfg(test)]
mod tests {
    use super::{raw, top2_of};

    #[test]
    fn two_largest_in_order() {
        assert_eq!(top2_of(&[1.0, 7.0, 3.0], &[]), (7.0, 3.0));
        assert_eq!(top2_of(&[-1.0, -5.0], &[]), (-1.0, -5.0));
    }

    #[test]
    fn ties_count_twice() {
        assert_eq!(top2_of(&[5.0, 5.0, 3.0], &[]), (5.0, 5.0));
    }

    #[test]
    fn fewer_than_two_entries_zero_fill() {
        assert_eq!(top2_of(&[4.25], &[]), (4.25, 0.0));
        assert_eq!(top2_of(&[], &[]), (0.0, 0.0));
    }

    #[test]
    fn nan_never_ranks() {
        assert_eq!(top2_of(&[f32::NAN, 2.0, 9.0, f32::NAN], &[]), (9.0, 2.0));
    }

    #[test]
    fn skipped_tokens_never_rank() {
        let eog = [raw::llama_logit_bias {
            token: 1,
            bias: f32::NEG_INFINITY,
        }];
        assert_eq!(top2_of(&[1.0, 9.0, 3.0], &eog), (3.0, 1.0));
    }
}

/// `GKLD` file: magic, `n_vocab` (u32 LE), then per step a token (i32 LE) and
/// `n_vocab` logits (f32 LE).
pub const KLD_MAGIC: [u8; 4] = *b"GKLD";

/// Per-step logits dump and teacher forcing for the KLD evaluation.
pub(crate) struct KldIo {
    out: Option<std::io::BufWriter<std::fs::File>>,
    force: Vec<i32>,
    scratch: Vec<u8>,
    err: Option<std::io::Error>,
}

impl KldIo {
    pub(crate) fn open(
        dump: Option<&std::path::Path>,
        force: Option<&std::path::Path>,
        n_vocab: usize,
    ) -> std::io::Result<Self> {
        use std::io::Write;
        let out = match dump {
            Some(p) => {
                let mut w = std::io::BufWriter::new(std::fs::File::create(p)?);
                w.write_all(&KLD_MAGIC)?;
                w.write_all(&(n_vocab as u32).to_le_bytes())?;
                Some(w)
            }
            None => None,
        };
        let force = match force {
            Some(p) => read_kld_tokens(p, n_vocab)?,
            None => Vec::new(),
        };
        Ok(Self {
            out,
            force,
            scratch: Vec::with_capacity(n_vocab * 4),
            err: None,
        })
    }

    pub(crate) fn forced_len(&self) -> usize {
        self.force.len()
    }

    /// The token to continue with at generation step `position`.
    pub(crate) fn forced(&self, position: u32, sampled: i32) -> i32 {
        self.force
            .get(position as usize)
            .copied()
            .unwrap_or(sampled)
    }

    pub(crate) fn record(&mut self, token: i32, logits: &[f32]) {
        use std::io::Write;
        let Some(out) = self.out.as_mut() else {
            return;
        };
        if self.err.is_some() {
            return;
        }
        self.scratch.clear();
        self.scratch.extend_from_slice(&token.to_le_bytes());
        for l in logits {
            self.scratch.extend_from_slice(&l.to_le_bytes());
        }
        if let Err(e) = out.write_all(&self.scratch) {
            self.err = Some(e);
        }
    }

    pub(crate) fn finish(&mut self) -> std::io::Result<()> {
        use std::io::Write;
        if let Some(e) = self.err.take() {
            return Err(e);
        }
        match self.out.as_mut() {
            Some(w) => w.flush(),
            None => Ok(()),
        }
    }
}

fn read_kld_tokens(path: &std::path::Path, n_vocab: usize) -> std::io::Result<Vec<i32>> {
    use std::io::Read;
    let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_owned());
    let mut f = std::io::BufReader::new(std::fs::File::open(path)?);
    let mut head = [0u8; 8];
    f.read_exact(&mut head)?;
    if head[..4] != KLD_MAGIC {
        return Err(bad("not a GKLD file"));
    }
    if u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize != n_vocab {
        return Err(bad("GKLD n_vocab differs from the model's"));
    }
    let mut tokens = Vec::new();
    let mut tok = [0u8; 4];
    let mut skip = vec![0u8; n_vocab * 4];
    while f.read(&mut tok[..1])? == 1 {
        f.read_exact(&mut tok[1..])?;
        tokens.push(i32::from_le_bytes(tok));
        f.read_exact(&mut skip)?;
    }
    Ok(tokens)
}
