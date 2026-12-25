//! Document scoring against an independent log-softmax of the same run's
//! `kld_dump` rows, and independence of the documents of one run.
mod common;

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use golem_engine::config::EngineConfig;
use golem_engine::nll::score_document;
use golem_engine::{Scheduler, Session};

fn config() -> EngineConfig {
    EngineConfig {
        model_path: xtask::tiny_hybrid::cached_fixture(),
        n_gpu_layers: 0,
        n_ctx: 128,
        ..EngineConfig::default()
    }
}

fn doc(seed: i32) -> Vec<i32> {
    (0..64).map(|i| 32 + (i * 7 + seed) % 90).collect()
}

fn score(sch: &mut Scheduler, d: &[i32]) -> Vec<f64> {
    score_document(sch, d, &Arc::new(AtomicBool::new(false))).unwrap()
}

#[test]
fn matches_the_logits_dump() {
    let path = std::env::temp_dir().join(format!("golem-nll-{}.gkld", std::process::id()));
    let cfg = EngineConfig {
        kld_dump: Some(path.clone()),
        ignore_eos: true,
        ..config()
    };
    let mut sch = Scheduler::new(Session::new(&cfg).unwrap()).unwrap();
    let d = doc(3);
    let got = score(&mut sch, &d);
    sch.session().finish_kld().unwrap();
    let raw = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let n_vocab = u32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
    let rows: Vec<_> = raw[8..].chunks((n_vocab + 1) * 4).collect();
    assert_eq!((got.len(), rows.len()), (63, 63));
    for ((row, &want), got) in rows.iter().zip(&d[1..]).zip(&got) {
        let v: Vec<f64> = row[4..]
            .chunks(4)
            .map(|b| f64::from(f32::from_le_bytes(b.try_into().unwrap())))
            .collect();
        assert_eq!(i32::from_le_bytes(row[..4].try_into().unwrap()), want);
        let nll = v.iter().map(|x| x.exp()).sum::<f64>().ln() - v[want as usize];
        assert!((nll - got).abs() < 1e-6, "{nll} vs {got}");
    }
}

#[test]
fn documents_do_not_affect_each_other() {
    let run = |docs: [i32; 2]| {
        let mut sch = Scheduler::new(Session::new(&config()).unwrap()).unwrap();
        docs.map(|s| score(&mut sch, &doc(s)))
    };
    let [a, b] = run([1, 2]);
    assert_eq!(run([2, 1]), [b.clone(), a.clone()]);
    assert_ne!(a, b);
}

/// A replayed decode neither drops nor repeats a value.
#[test]
fn a_failed_decode_is_replayed() {
    let mut sch = Scheduler::new(Session::new(&config()).unwrap()).unwrap();
    let want = score(&mut sch, &doc(5));
    sch.session().fail_generation_step_for_test(30);
    let got = score(&mut sch, &doc(5));
    assert_eq!(got.len(), 63);
    assert_ne!(got, want, "the injected failure did not fire");
    assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-2));
}

/// The one-token prefill reuses the graph of the load's self-check decode;
/// the pooled GPU placement check still has to see it.
#[cfg(feature = "hip-tests")]
#[test]
fn scores_through_the_expert_pool() {
    common::offload::require_process_per_test();
    let cfg = EngineConfig {
        n_gpu_layers: 99,
        cpu_moe_layers: Some(99),
        ram_experts_gib: 1,
        ..config()
    };
    let mut sch = Scheduler::new(Session::new(&cfg).unwrap()).unwrap();
    assert_eq!(score(&mut sch, &doc(7)).len(), 63);
    let s = sch.session();
    assert!(s.expert_mul_mat_id_on_gpu() > 0);
    assert_eq!(s.expert_mul_mat_id_off_gpu(), 0);
}

#[test]
fn refuses_documents_it_cannot_score_in_full() {
    let mut sch = Scheduler::new(Session::new(&config()).unwrap()).unwrap();
    let too_long = sch.session().n_ctx_seq() as usize + 1;
    for bad in [
        vec![40],
        vec![40; too_long],
        vec![40, -1],
        vec![40, 1 << 30],
    ] {
        assert!(score_document(&mut sch, &bad, &Arc::new(AtomicBool::new(false))).is_err());
    }
}
