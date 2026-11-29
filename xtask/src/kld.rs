//! KLD of a policy run against the unmodified model over `GKLD` logit dumps
//! (`golem run --kld-dump`; the policy run teacher-forces the baseline's
//! tokens with `--kld-force`): per-step KL(base || policy), mean and p99, and
//! top-1 agreement.

use std::io::Read;

const MAGIC: &[u8; 4] = b"GKLD";

fn read_header(r: &mut impl Read) -> Result<usize, String> {
    let mut h = [0u8; 8];
    r.read_exact(&mut h).map_err(|e| e.to_string())?;
    if &h[..4] != MAGIC {
        return Err("not a GKLD file".into());
    }
    Ok(u32::from_le_bytes([h[4], h[5], h[6], h[7]]) as usize)
}

fn read_row(r: &mut impl Read, buf: &mut [u8], row: &mut [f32]) -> Result<Option<i32>, String> {
    let mut tok = [0u8; 4];
    let n = r.read(&mut tok[..1]).map_err(|e| e.to_string())?;
    if n == 0 {
        return Ok(None);
    }
    r.read_exact(&mut tok[1..]).map_err(|e| e.to_string())?;
    r.read_exact(buf).map_err(|e| e.to_string())?;
    for (v, c) in row.iter_mut().zip(buf.chunks_exact(4)) {
        *v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
    }
    Ok(Some(i32::from_le_bytes(tok)))
}

fn log_softmax(row: &[f32]) -> Vec<f64> {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = row
        .iter()
        .map(|&x| (f64::from(x) - max).exp())
        .sum::<f64>()
        .ln()
        + max;
    row.iter().map(|&x| f64::from(x) - lse).collect()
}

fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best
}

/// `kl[i] = KL(base_i || other_i)` plus the top-1 agreement count.
pub fn compare(base: &mut impl Read, other: &mut impl Read) -> Result<(Vec<f64>, usize), String> {
    let (nb, no) = (read_header(base)?, read_header(other)?);
    if nb != no {
        return Err(format!("n_vocab differs: {nb} vs {no}"));
    }
    let (mut bb, mut ob) = (vec![0u8; nb * 4], vec![0u8; nb * 4]);
    let (mut br, mut or) = (vec![0f32; nb], vec![0f32; nb]);
    let (mut kl, mut agree) = (Vec::new(), 0);
    while let Some(bt) = read_row(base, &mut bb, &mut br)? {
        let ot = read_row(other, &mut ob, &mut or)?.ok_or("policy dump has fewer steps")?;
        if bt != ot {
            return Err(format!(
                "step {}: tokens differ ({bt} vs {ot}); run the policy with --kld-force",
                kl.len()
            ));
        }
        let (lp, lq) = (log_softmax(&br), log_softmax(&or));
        kl.push(
            lp.iter()
                .zip(&lq)
                .map(|(p, q)| {
                    if *p == f64::NEG_INFINITY {
                        0.0
                    } else {
                        p.exp() * (p - q)
                    }
                })
                .sum::<f64>()
                .max(0.0),
        );
        agree += usize::from(argmax(&br) == argmax(&or));
    }
    if read_row(other, &mut ob, &mut or)?.is_some() {
        return Err("policy dump has more steps than the baseline".into());
    }
    Ok((kl, agree))
}

pub fn run(args: Vec<String>) {
    let [base, other] = &args[..] else {
        eprintln!("usage: xtask kld <baseline.gkld> <policy.gkld>");
        std::process::exit(2);
    };
    let open = |p: &String| {
        std::fs::File::open(p)
            .map(std::io::BufReader::new)
            .unwrap_or_else(|e| {
                eprintln!("kld: {p}: {e}");
                std::process::exit(2)
            })
    };
    let (kl, agree) = compare(&mut open(base), &mut open(other)).unwrap_or_else(|e| {
        eprintln!("kld: {e}");
        std::process::exit(2)
    });
    if kl.is_empty() {
        eprintln!("kld: no steps");
        std::process::exit(2);
    }
    let mut s = kl.clone();
    s.sort_by(f64::total_cmp);
    println!(
        "steps {} | mean KLD {:.6} | p99 KLD {:.6} | top-1 agreement {:.2}%",
        kl.len(),
        kl.iter().sum::<f64>() / kl.len() as f64,
        s[(s.len() * 99 / 100).min(s.len() - 1)],
        100.0 * agree as f64 / kl.len() as f64
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dump(rows: &[(i32, [f32; 3])]) -> Vec<u8> {
        let mut v = MAGIC.to_vec();
        v.extend_from_slice(&3u32.to_le_bytes());
        for (t, r) in rows {
            v.extend_from_slice(&t.to_le_bytes());
            for x in r {
                v.extend_from_slice(&x.to_le_bytes());
            }
        }
        v
    }

    #[test]
    fn identical_rows_have_zero_kld_and_full_agreement() {
        let d = dump(&[(1, [1.0, 2.0, 0.0]), (2, [0.0, 0.0, 5.0])]);
        let (kl, agree) = compare(&mut &d[..], &mut &d[..]).unwrap();
        assert!(kl.iter().all(|k| *k < 1e-12));
        assert_eq!(agree, 2);
    }

    #[test]
    fn a_flipped_top1_has_positive_kld_and_disagrees() {
        let a = dump(&[(1, [3.0, 0.0, 0.0])]);
        let b = dump(&[(1, [0.0, 3.0, 0.0])]);
        let (kl, agree) = compare(&mut &a[..], &mut &b[..]).unwrap();
        assert!(kl[0] > 1.0 && agree == 0);
    }

    #[test]
    fn different_tokens_are_refused() {
        let a = dump(&[(1, [1.0, 0.0, 0.0])]);
        let b = dump(&[(2, [1.0, 0.0, 0.0])]);
        assert!(compare(&mut &a[..], &mut &b[..]).is_err());
    }
}
