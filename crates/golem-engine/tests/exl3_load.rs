//! EXL3 models load and decode with the RAM pool off (exl3_t3.rs has it on), and unusable ones are
//! refused.
mod common;

use golem_engine::config::EngineConfig;
use golem_engine::session::{ChatTurn, Session};
use xtask::tiny_exl3::{Broken, cached_broken, cached_fixture};

fn config() -> EngineConfig {
    EngineConfig {
        model_path: cached_fixture(),
        n_predict: 16,
        ..Default::default()
    }
}

fn logits(cfg: &EngineConfig) -> (u32, Vec<f32>) {
    let mut s = Session::new(cfg).unwrap();
    s.record_logits_for_test();
    let turns = [ChatTurn {
        role: "user",
        content: "hello",
    }];
    let n = s.chat_turn(&turns, &mut |_| {}).unwrap();
    (n, s.take_logits_for_test())
}

#[test]
fn decodes_with_finite_logits() {
    let (n, logits) = logits(&config());
    assert!(n > 0);
    assert!(!logits.is_empty() && logits.iter().all(|x| x.is_finite()));
}

fn refused(broken: Broken) {
    let cfg = EngineConfig {
        model_path: cached_broken(broken),
        ..Default::default()
    };
    assert!(Session::new(&cfg).is_err(), "{broken:?} loaded");
}

#[test]
fn refuses_missing_rotations() {
    refused(Broken::NoRotations);
}

#[test]
fn refuses_other_codebooks() {
    refused(Broken::Codebook);
}

#[test]
fn refuses_unsupported_types() {
    refused(Broken::Type257);
    refused(Broken::Type100);
}

#[test]
fn refuses_dims_off_the_block() {
    refused(Broken::Dim);
}

#[test]
fn refuses_other_architectures() {
    refused(Broken::Arch);
}

#[cfg(feature = "hip-tests")]
mod hip {
    use super::*;
    use golem_engine::error::EngineError;
    use golem_engine::session::expert_placement;

    #[test]
    fn refuses_cpu_expert_math() {
        let cfg = EngineConfig {
            ram_experts_gib: 1,
            cpu_expert_math: true,
            ..config()
        };
        match Session::new(&cfg) {
            Err(EngineError::InvalidConfig(e)) => {
                assert_eq!(e, "cpu_expert_math does not support EXL3 experts");
            }
            Err(e) => panic!("unexpected error: {e}"),
            Ok(_) => panic!("EXL3 loaded with CPU expert math"),
        }
    }

    /// Experts in VRAM, and experts in host memory with their rotations in VRAM:
    /// the load fails if a rotation of a host expert is not on the device.
    #[test]
    fn gpu_logits_match_the_cpu() {
        common::offload::require_process_per_test();
        let host_experts = EngineConfig {
            n_gpu_layers: 99,
            cpu_moe_layers: Some(99),
            ..config()
        };
        let all_gpu = EngineConfig {
            cpu_moe_layers: None,
            ..host_experts.clone()
        };
        // Host experts first: the first load sets the op-offload threshold.
        let runs = [host_experts, all_gpu].map(|c| {
            let before = expert_placement();
            let run = logits(&c);
            let after = expert_placement();
            assert!(after.on_gpu > before.on_gpu, "no expert node on the GPU");
            assert_eq!(after.on_cpu, before.on_cpu, "expert nodes on the CPU");
            run
        });
        let (n, want) = logits(&config());
        for (got_n, got) in runs {
            assert_eq!((got_n, got.len()), (n, want.len()));
            let err: f64 = got
                .iter()
                .zip(&want)
                .map(|(a, b)| f64::from(a - b).powi(2))
                .sum();
            let norm: f64 = want.iter().map(|b| f64::from(*b).powi(2)).sum();
            assert!(err / norm <= 1e-6, "NMSE {}", err / norm);
        }
    }
}
