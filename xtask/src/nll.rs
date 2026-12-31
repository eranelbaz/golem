//! Paired comparison of two `golem run --nll-out` files over the same
//! documents: mean NLL of A minus B per document, with a 95% interval.

use std::collections::BTreeMap;

/// Two-sided 95% Student t for `df` = 1..=31.
const T975: [f64; 31] = [
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160,
    2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
    2.052, 2.048, 2.045, 2.042, 2.040,
];
/// An interval within this many nats per token of 0 is a tie.
const TIE: f64 = 0.01;
/// Documents of the full run; the half-width is projected to it.
const FULL: usize = 32;
/// Positions from here on use the sparse attention indexer.
const SPARSE_FROM: usize = 2048;

#[derive(serde::Deserialize)]
struct Row {
    id: String,
    domain: String,
    cache_types: String,
    tokens: Vec<i32>,
    nll: Vec<f64>,
}

/// One document's values in file A and file B.
type Pair<'a> = (&'a [f64], &'a [f64]);

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// Mean, sample standard deviation and 95% half-width of at least 2 values.
fn interval(d: &[f64]) -> Option<(f64, f64, f64)> {
    let i = d.len().checked_sub(2)?;
    // Past the table: within 0.002 of the exact value.
    let t = T975
        .get(i)
        .copied()
        .unwrap_or_else(|| 1.96 + 2.4 / (i + 1) as f64);
    let m = mean(d);
    let var = d.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (d.len() - 1) as f64;
    Some((m, var.sqrt(), t * (var / d.len() as f64).sqrt()))
}

fn verdict(lo: f64, hi: f64) -> &'static str {
    if lo >= -TIE && hi <= TIE {
        "tie"
    } else if hi < 0.0 {
        "A wins"
    } else if lo > 0.0 {
        "A loses"
    } else {
        "inconclusive"
    }
}

fn parse(text: &str) -> Result<BTreeMap<String, Row>, String> {
    let mut rows = BTreeMap::new();
    for l in text.lines() {
        let r: Row = serde_json::from_str(l).map_err(|e| e.to_string())?;
        if let Some(r) = rows.insert(r.id.clone(), r) {
            return Err(format!("{} appears twice", r.id));
        }
    }
    Ok(rows)
}

fn line(name: &str, pairs: &[Pair]) -> Result<String, String> {
    let d: Vec<f64> = pairs.iter().map(|(a, b)| mean(a) - mean(b)).collect();
    let (m, _, half) =
        interval(&d).ok_or_else(|| format!("{name}: {} documents, expected 2 or more", d.len()))?;
    let side = |i: usize| {
        let v: Vec<f64> = pairs
            .iter()
            .map(|p| mean(if i == 0 { p.0 } else { p.1 }))
            .collect();
        mean(&v)
    };
    Ok(format!(
        "{name}: documents {} | A {:.4} | B {:.4} | A - B {m:+.4} [{:+.4}, {:+.4}] | {}",
        d.len(),
        side(0),
        side(1),
        m - half,
        m + half,
        verdict(m - half, m + half)
    ))
}

/// The report of file A against file B.
pub fn compare(a: &str, b: &str) -> Result<String, String> {
    let (a, b) = (parse(a)?, parse(b)?);
    if !a.keys().eq(b.keys()) {
        return Err("the files hold different documents".into());
    }
    let mut all = Vec::new();
    let mut domains: BTreeMap<&str, Vec<Pair>> = BTreeMap::new();
    for (x, y) in a.values().zip(b.values()) {
        if x.cache_types != y.cache_types {
            return Err(format!(
                "{}: scored with cache types {} and {}",
                x.id, x.cache_types, y.cache_types
            ));
        }
        if x.nll.is_empty() || x.nll.len() != y.nll.len() || x.tokens != y.tokens {
            return Err(format!("{}: the two rows do not match", x.id));
        }
        all.push((&x.nll[..], &y.nll[..]));
        domains.entry(&x.domain).or_default().push((&x.nll, &y.nll));
    }
    let mut out = vec![line("overall", &all)?];
    for (d, pairs) in &domains {
        out.push(if pairs.len() < 2 {
            format!("{d}: too few documents")
        } else {
            line(d, pairs)?
        });
    }
    let late: Vec<_> = all
        .iter()
        .filter(|(x, _)| x.len() > SPARSE_FROM)
        .map(|(x, y)| (&x[SPARSE_FROM..], &y[SPARSE_FROM..]))
        .collect();
    if late.len() > 1 {
        out.push(line("past token 2048", &late)?);
    }
    let d: Vec<f64> = all.iter().map(|(x, y)| mean(x) - mean(y)).collect();
    if let Some((_, sd, _)) = interval(&d) {
        out.push(format!(
            "expected half-width at {FULL} documents: {:.4}",
            T975[FULL - 2] * sd / (FULL as f64).sqrt()
        ));
    }
    Ok(out.join("\n"))
}

pub fn run(args: Vec<String>) {
    let [a, b] = &args[..] else {
        eprintln!("usage: xtask nll <A.jsonl> <B.jsonl>");
        std::process::exit(2);
    };
    let read = |p: &String| std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"));
    match read(a).and_then(|a| compare(&a, &read(b)?)) {
        Ok(report) => println!("{report}"),
        Err(e) => {
            eprintln!("nll: {e}");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interval_matches_a_hand_computed_one() {
        // mean 2, sd 1, t(2) = 4.303: 4.303 / sqrt(3) = 2.48434
        let (m, sd, half) = interval(&[1.0, 2.0, 3.0]).unwrap();
        assert_eq!((m, sd), (2.0, 1.0));
        assert!((half - 2.48434).abs() < 1e-5);
        assert!(interval(&[1.0]).is_none());
        // 61 values, past the table: t(60) = 2.000.
        let d: Vec<f64> = (0..61).map(|i| f64::from(i % 3) - 1.0).collect();
        let (_, sd, half) = interval(&d).unwrap();
        assert!((half * 61f64.sqrt() / sd - 2.000).abs() < 0.002);
    }

    #[test]
    fn verdicts() {
        assert_eq!(verdict(-0.03, -0.01), "A wins");
        assert_eq!(verdict(0.01, 0.03), "A loses");
        assert_eq!(verdict(-0.005, 0.005), "tie");
        assert_eq!(verdict(-0.0021, -0.002), "tie");
        assert_eq!(verdict(0.002, 0.0021), "tie");
        assert_eq!(verdict(-0.02, 0.005), "inconclusive");
    }

    fn file(token: i32, rows: &[(&str, &[f64])]) -> String {
        rows.iter()
            .map(|(id, nll)| {
                let row = serde_json::json!({"id": id, "domain": if *id == "z" { "chat" } else { "code" },
                    "cache_types": "f16/f16", "tokens": [token], "nll": nll});
                format!("{row}\n")
            })
            .collect()
    }

    #[test]
    fn refuses_a_pair_with_other_cache_types() {
        let a = file(1, &[("x", &[1.0]), ("y", &[2.0])]);
        let e = compare(&a, &a.replace("f16/f16", "q8_0/q8_0")).unwrap_err();
        assert!(e.contains("f16/f16 and q8_0/q8_0"), "{e}");
    }

    #[test]
    fn pairs_by_id_and_refuses_mismatches() {
        let a = file(1, &[("x", &[1.0, 1.0]), ("y", &[2.0, 2.0])]);
        let b = file(1, &[("y", &[3.0, 3.0]), ("x", &[2.0, 2.0])]);
        let r = compare(&a, &b).unwrap();
        assert!(r.starts_with("overall: documents 2 | A 1.5000 | B 2.5000 | A - B -1.0000"));
        assert!(r.contains("| A wins"));
        assert!(compare(&a, &file(2, &[("x", &[2.0, 2.0]), ("y", &[3.0, 3.0])])).is_err());
        let z = file(1, &[("x", &[1.0]), ("y", &[2.0]), ("z", &[3.0])]);
        assert!(compare(&z, &z).unwrap().contains("chat: too few documents"));
        assert!(compare(&a, &file(1, &[("x", &[1.0, 1.0])])).is_err());
        assert!(compare(&a, &file(1, &[("x", &[1.0]), ("y", &[2.0, 2.0])])).is_err());
    }
}
