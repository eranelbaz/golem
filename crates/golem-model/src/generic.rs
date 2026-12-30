use crate::{Header, Model, ModelError, StateTerms, hybrid};

/// Any architecture without a family of its own.
pub(crate) struct Generic;

impl Model for Generic {
    fn name(&self) -> &'static str {
        "generic"
    }

    fn gguf_archs(&self) -> &'static [&'static str] {
        &[]
    }

    fn exl3_type(&self) -> Option<&'static str> {
        None
    }

    fn exl3_template(&self) -> Option<&'static str> {
        None
    }

    fn state(&self, h: &Header<'_>) -> Result<StateTerms, ModelError> {
        let heads_kv = hybrid::heads_kv(h)?;
        let lengths = hybrid::kv_lengths(h)?;
        let indexer = hybrid::pooling_indexer(h, h.type_k);
        let rs_len = hybrid::kda_state(h, &heads_kv)?;
        hybrid::terms(h, &heads_kv, lengths, &indexer, rs_len)
    }
}
