//! State arithmetic shared by the families: attention layers that cache K and
//! V, recurrent layers that keep a fixed state. Each family passes its own
//! facts.

use golem_gguf::{arch_kv_int, arch_kv_int_arr, arch_kv_per_layer};

use crate::{Header, KvCacheType, ModelError, StateTerms, hp_u32};

/// Bytes per element of the recurrent-state types `type_r`/`type_s` (f32).
pub(crate) const RS_ELEM: u64 = 4;

/// KV heads per layer; 0 marks a recurrent layer.
pub(crate) fn heads_kv(h: &Header<'_>) -> Result<Vec<u64>, ModelError> {
    arch_kv_per_layer(h.kvs, "attention.head_count_kv", h.n_layer)
        .ok_or_else(|| ModelError("missing attention.head_count_kv".into()))
}

/// [`heads_kv`] zeroed on the recurrent layers (llama hparams is_recr):
/// recurrent_layers wins, else every interval-th layer is attention, interval
/// defaulting to 4.
pub(crate) fn interval_heads_kv(h: &Header<'_>) -> Result<Vec<u64>, ModelError> {
    let mut heads_kv = heads_kv(h)?;
    let n_layer = h.n_layer;
    let recr: Vec<bool> = match arch_kv_per_layer(h.kvs, "attention.recurrent_layers", n_layer) {
        Some(v) => v.into_iter().map(|r| r != 0).collect(),
        None if arch_kv_int_arr(h.kvs, "attention.recurrent_layers").is_some() => {
            return Err(ModelError(format!(
                "attention.recurrent_layers has fewer than {n_layer} entries"
            )));
        }
        None => {
            let iv = arch_kv_int(h.kvs, "full_attention_interval").unwrap_or(4);
            if iv == 0 {
                return Err(ModelError("full_attention_interval is 0".into()));
            }
            (0..n_layer as u64)
                .map(|i| !(i + 1).is_multiple_of(iv))
                .collect()
        }
    };
    for (h, r) in heads_kv.iter_mut().zip(recr) {
        if r {
            *h = 0;
        }
    }
    Ok(heads_kv)
}

/// Elements one head caches per token, K and V; MLA caches K only.
pub(crate) fn kv_lengths(h: &Header<'_>) -> Result<(u64, u64), ModelError> {
    let k_len = u64::from(hp_u32(h.kvs, "attention.key_length")?);
    let mla = h.opt("attention.key_length_mla") > 0;
    if mla && h.type_k != h.type_v {
        return Err(ModelError(format!(
            "MLA model needs equal K and V cache types, got {} / {}",
            h.type_k, h.type_v
        )));
    }
    let v_len = if mla {
        0
    } else {
        arch_kv_int(h.kvs, "attention.value_length").unwrap_or(k_len)
    };
    Ok((k_len, v_len))
}

/// The sparse-attention indexer's cache.
pub(crate) struct Indexer {
    /// Tokens pooled into one key; 0 without pooling.
    pub kpool: u64,
    /// Cached rows per token, `attention.indexer.key_length` wide.
    pub heads: u64,
    /// Their cache type.
    pub cache_type: KvCacheType,
}

/// A pooling indexer caches 3 heads.
pub(crate) fn pooling_indexer(h: &Header<'_>, cache_type: KvCacheType) -> Indexer {
    let kpool = h.opt("attention.indexer.kpool");
    Indexer {
        kpool,
        heads: if kpool > 0 { 3 } else { 1 },
        cache_type,
    }
}

/// State elements of one KDA layer.
pub(crate) fn kda_state(h: &Header<'_>, heads_kv: &[u64]) -> Result<u64, ModelError> {
    let d_inner = h.opt("attention.head_count") * h.opt("kda.head_dim");
    if d_inner == 0 && heads_kv.contains(&0) {
        return Err(ModelError("recurrent layers without kda.head_dim".into()));
    }
    Ok(3 * h.opt("ssm.conv_kernel").saturating_sub(1) * d_inner + h.opt("kda.head_dim") * d_inner)
}

/// State elements of one gated-delta-net layer, Mamba-shaped (llama-hparams
/// n_embd_r/n_embd_s); 0 when no layer is recurrent.
pub(crate) fn gated_delta_state(h: &Header<'_>, heads_kv: &[u64]) -> Result<u64, ModelError> {
    if !heads_kv.contains(&0) {
        return Ok(0);
    }
    let (inner, state, groups, rank) = (
        h.opt("ssm.inner_size"),
        h.opt("ssm.state_size"),
        h.opt("ssm.group_count"),
        h.opt("ssm.time_step_rank"),
    );
    if inner == 0
        || state == 0
        || groups == 0
        || inner != state * rank
        || !rank.is_multiple_of(groups)
    {
        return Err(ModelError(format!(
            "inconsistent ssm dims: inner {inner}, state {state}, groups {groups}, rank {rank}"
        )));
    }
    Ok(h.opt("ssm.conv_kernel").saturating_sub(1) * (inner + 2 * groups * state) + state * inner)
}

/// Sums the layers: `rs_len` state elements per recurrent one, cached rows
/// per attention one.
pub(crate) fn terms(
    h: &Header<'_>,
    heads_kv: &[u64],
    (k_len, v_len): (u64, u64),
    indexer: &Indexer,
    rs_len: u64,
) -> Result<StateTerms, ModelError> {
    let idx_len = h.opt("attention.indexer.key_length");
    let mut s = StateTerms {
        dense_below_ctx: if indexer.kpool > 0 {
            u32::try_from(h.opt("attention.indexer.top_k") + indexer.kpool).unwrap_or(u32::MAX)
        } else {
            0
        },
        ..StateTerms::default()
    };
    for &heads in heads_kv {
        if heads == 0 {
            s.rs_bytes += rs_len * RS_ELEM;
        } else {
            s.sparse_attn_layers += 1;
            s.kv_per_token += heads * (h.type_k.row_bytes(k_len)? + h.type_v.row_bytes(v_len)?)
                + indexer.heads * indexer.cache_type.row_bytes(idx_len)?;
        }
    }
    Ok(s)
}
