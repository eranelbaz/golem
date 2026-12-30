//! What Golem knows about each LLM family, one file per family.

mod deepseek41;
mod generic;
mod glm5;
mod hybrid;
mod qwen35;
mod qwen4;

use golem_gguf::{KvVal, arch_kv_int, ggml_row_bytes};

/// An LLM family: what Golem must know about it, in every format it comes in.
/// No method has a default body.
pub trait Model: Sync {
    /// For messages.
    fn name(&self) -> &'static str;
    /// GGUF `general.architecture` values, `-` folded away.
    fn gguf_archs(&self) -> &'static [&'static str];
    /// `model_type` in an EXL3 folder's `config.json`.
    fn exl3_type(&self) -> Option<&'static str>;
    /// The chat template for an EXL3 folder whose own llama.cpp cannot run;
    /// `None` uses the folder's.
    fn exl3_template(&self) -> Option<&'static str>;
    /// Bytes of conversation state, from the GGUF header, mirroring the
    /// vendored llama.cpp allocation.
    ///
    /// # Errors
    /// A missing or contradictory hparam, or a cache type llama would refuse.
    fn state(&self, h: &Header<'_>) -> Result<StateTerms, ModelError>;
    /// A real model's header and what [`Self::state`] must make of it.
    #[cfg(test)]
    fn sample(&self) -> Sample;
}

/// See [`Model::sample`].
#[cfg(test)]
pub struct Sample {
    /// As [`Header::kvs`].
    pub kvs: Vec<(String, KvVal)>,
    /// As [`Header::n_layer`].
    pub n_layer: usize,
    /// With K and V at f16.
    pub f16: StateTerms,
    /// With K and V at a quantized type.
    pub quantized: (KvCacheType, StateTerms),
}

/// What [`Model::state`] reads.
#[derive(Debug, Clone, Copy)]
pub struct Header<'a> {
    /// The GGUF KV block.
    pub kvs: &'a [(String, KvVal)],
    /// Live layers (NextN/MTP blocks excluded).
    pub n_layer: usize,
    /// K cache type.
    pub type_k: KvCacheType,
    /// V cache type.
    pub type_v: KvCacheType,
}

impl Header<'_> {
    /// An optional arch-prefixed integer, 0 when absent.
    fn opt(&self, suffix: &str) -> u64 {
        arch_kv_int(self.kvs, suffix).unwrap_or(0)
    }
}

/// The state fields of `golem_plan::ModelFacts`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StateTerms {
    /// KV bytes per token per sequence, attention layers only.
    pub kv_per_token: u64,
    /// Recurrent-state bytes per sequence (constant in ctx).
    pub rs_bytes: u64,
    /// Live attention (non-recurrent) layers.
    pub sparse_attn_layers: u32,
    /// ctx below which attention runs dense; 0 without an indexer.
    pub dense_below_ctx: u32,
}

/// A header that lacks or contradicts a needed fact.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct ModelError(pub String);

/// A required arch-prefixed `u32`.
///
/// # Errors
/// The key is missing, not an integer or too large.
pub fn hp_u32(kvs: &[(String, KvVal)], suffix: &str) -> Result<u32, ModelError> {
    arch_kv_int(kvs, suffix)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| ModelError(format!("missing or invalid {suffix}")))
}

/// Every family but `Generic`.
pub static MODELS: &[&dyn Model] = &[
    &glm5::Glm5,
    &qwen35::Qwen35,
    &qwen4::Qwen4,
    &deepseek41::DeepSeek41,
];

/// The family of a GGUF `general.architecture`, `Generic` when unknown. Folds
/// '-' like `llm_arch_from_string` ("glm5-next").
#[must_use]
pub fn by_arch(arch: Option<&str>) -> &'static dyn Model {
    let arch = arch.unwrap_or_default().replace('-', "");
    MODELS
        .iter()
        .copied()
        .find(|m| m.gguf_archs().contains(&arch.as_str()))
        .unwrap_or(&generic::Generic)
}

/// The family of an EXL3 folder's `model_type`.
#[must_use]
pub fn by_exl3_type(model_type: &str) -> Option<&'static dyn Model> {
    MODELS
        .iter()
        .copied()
        .find(|m| m.exl3_type() == Some(model_type))
}

/// KV cache element type (`llama_context_params::type_k`/`type_v`); the set
/// llama.cpp's `--cache-type-k/v` accepts (common/arg.cpp `kv_cache_types`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvCacheType {
    /// 32-bit float.
    F32,
    /// 16-bit float (llama.cpp's default).
    #[default]
    F16,
    /// bfloat16.
    Bf16,
    /// 8-bit quant, block 32.
    Q8_0,
    /// 4-bit quant, block 32.
    Q4_0,
    /// 4-bit quant with minimum, block 32.
    Q4_1,
    /// 4-bit non-linear quant, block 32.
    Iq4Nl,
    /// 5-bit quant, block 32.
    Q5_0,
    /// 5-bit quant with minimum, block 32.
    Q5_1,
}

impl KvCacheType {
    const ALL: [Self; 9] = [
        Self::F32,
        Self::F16,
        Self::Bf16,
        Self::Q8_0,
        Self::Q4_0,
        Self::Q4_1,
        Self::Iq4Nl,
        Self::Q5_0,
        Self::Q5_1,
    ];

    /// ggml type name (`ggml_type_name`).
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::Q4_1 => "q4_1",
            Self::Iq4Nl => "iq4_nl",
            Self::Q5_0 => "q5_0",
            Self::Q5_1 => "q5_1",
        }
    }

    /// GGML type tag (ggml.h `GGML_TYPE_*`).
    #[must_use]
    pub fn ggml_type(self) -> u32 {
        match self {
            Self::F32 => golem_gguf::GGML_TYPE_F32,
            Self::F16 => golem_gguf::GGML_TYPE_F16,
            Self::Bf16 => golem_gguf::GGML_TYPE_BF16,
            Self::Q8_0 => golem_gguf::GGML_TYPE_Q8_0,
            Self::Q4_0 => golem_gguf::GGML_TYPE_Q4_0,
            Self::Q4_1 => golem_gguf::GGML_TYPE_Q4_1,
            Self::Iq4Nl => golem_gguf::GGML_TYPE_IQ4_NL,
            Self::Q5_0 => golem_gguf::GGML_TYPE_Q5_0,
            Self::Q5_1 => golem_gguf::GGML_TYPE_Q5_1,
        }
    }

    fn is_quantized(self) -> bool {
        !matches!(self, Self::F32 | Self::F16 | Self::Bf16)
    }

    /// Bytes of one cached row of `n` elements; an error when `n` is not a
    /// multiple of the block (llama refuses such a cache at context init).
    fn row_bytes(self, n: u64) -> Result<u64, ModelError> {
        ggml_row_bytes(self.ggml_type(), n).ok_or_else(|| {
            ModelError(format!(
                "{self} KV cache: head length {n} is not a multiple of the type's block"
            ))
        })
    }
}

impl std::fmt::Display for KvCacheType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// The `k/v` pair as logged, registered and saved in a profile (e.g.
/// `q8_0/f16`).
#[must_use]
pub fn kv_cache_types(type_k: KvCacheType, type_v: KvCacheType) -> String {
    format!("{type_k}/{type_v}")
}

impl std::str::FromStr for KvCacheType {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        Self::ALL
            .into_iter()
            .find(|t| t.name() == s)
            .ok_or_else(|| {
                let all: Vec<_> = Self::ALL.iter().map(|t| t.name()).collect();
                format!("want one of {}, got {s:?}", all.join(", "))
            })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashSet;

    use super::*;

    /// A header's KV block; `extra` without the architecture prefix.
    pub(crate) fn kvs(arch: &str, extra: &[(&str, KvVal)]) -> Vec<(String, KvVal)> {
        let mut v = vec![("general.architecture".to_owned(), KvVal::Str(arch.into()))];
        v.extend(
            extra
                .iter()
                .map(|(k, x)| (format!("{arch}.{k}"), x.clone())),
        );
        v
    }

    #[test]
    fn every_model_file_is_registered() {
        let src = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src"));
        let mut files: Vec<_> = std::fs::read_dir(src)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| {
                std::fs::read_to_string(p)
                    .unwrap()
                    .lines()
                    .any(|l| l.starts_with("impl") && l.contains("Model for "))
            })
            .map(|p| p.file_stem().unwrap().to_str().unwrap().to_owned())
            .filter(|name| name != "generic")
            .collect();
        files.sort();
        let lib = include_str!("lib.rs");
        let list = lib.split_once("static MODELS").unwrap().1;
        let list = list.split_once("];").unwrap().0;
        for name in &files {
            assert!(list.contains(&format!("&{name}::")), "{name} not in MODELS");
        }
        assert_eq!(files.len(), MODELS.len(), "{files:?}");
    }

    #[test]
    fn every_models_state_is_what_its_sample_expects() {
        for m in MODELS.iter().copied().chain([&generic::Generic as _]) {
            let (name, s) = (m.name(), m.sample());
            let arch = match &s.kvs[0] {
                (key, KvVal::Str(arch)) if key == "general.architecture" => arch,
                kv => panic!("{name}: {kv:?} is not the architecture"),
            };
            if !m.gguf_archs().is_empty() {
                assert_eq!(by_arch(Some(arch)).name(), name, "the sample's family");
            }
            let (quantized, terms) = s.quantized;
            assert!(quantized.is_quantized(), "{name}: {quantized}");
            for (t, want) in [(KvCacheType::F16, s.f16), (quantized, terms)] {
                assert_ne!(want, StateTerms::default(), "{name}: nothing expected");
                let h = Header {
                    kvs: &s.kvs,
                    n_layer: s.n_layer,
                    type_k: t,
                    type_v: t,
                };
                assert_eq!(m.state(&h), Ok(want), "{name} at {t}");
            }
        }
    }

    #[test]
    fn every_registered_name_is_unique_and_finds_its_model() {
        let (mut archs, mut types) = (HashSet::new(), HashSet::new());
        let mut names = HashSet::from([generic::Generic.name()]);
        for m in MODELS {
            assert!(names.insert(m.name()), "{} twice", m.name());
            assert!(
                !m.gguf_archs().is_empty() || m.exl3_type().is_some(),
                "{}: nothing finds it",
                m.name()
            );
            assert!(
                m.exl3_template().is_none() || m.exl3_type().is_some(),
                "{}: a template nothing uses",
                m.name()
            );
            for arch in m.gguf_archs() {
                assert!(archs.insert(*arch), "{arch} twice");
                assert_eq!(by_arch(Some(arch)).name(), m.name());
            }
            if let Some(t) = m.exl3_type() {
                assert!(types.insert(t), "{t} twice");
                assert_eq!(by_exl3_type(t).unwrap().name(), m.name());
            }
        }
        for t in ["glm5_next", "qwen4_moe", "deepseek_v41"] {
            assert!(types.contains(t), "{t}");
        }
    }

    #[test]
    fn hyphens_in_an_arch_are_ignored() {
        assert_eq!(by_arch(Some("glm5-next")).name(), glm5::Glm5.name());
    }

    #[test]
    fn unknown_names_have_no_family() {
        for arch in [None, Some(""), Some("minimax01")] {
            assert_eq!(by_arch(arch).name(), generic::Generic.name());
        }
        for t in ["", "other", "glm5next", "qwen3_5_moe"] {
            assert!(by_exl3_type(t).is_none(), "{t}");
        }
    }

    #[test]
    fn kv_cache_type_round_trips_its_name() {
        for t in KvCacheType::ALL {
            assert_eq!(t.name().parse::<KvCacheType>(), Ok(t));
        }
        assert!("q8".parse::<KvCacheType>().is_err());
    }
}
