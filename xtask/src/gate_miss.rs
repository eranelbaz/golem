//! Gate-weight vs miss-byte report over `# golem-routing-trace v2` files:
//! what dropping decode misses whose normalized gate weight is below t would
//! save in bytes and projected decode time (no quality term; KLD needs the
//! engine). Projected tok/s assumes miss transfers are fully serialized on
//! the critical path (an upper bound on the saving).

use std::fmt::Write as _;
use std::path::Path;

use crate::replay::{Geo, lead_of};

/// Measured pinned PCIe rate.
const PCIE_BPS: f64 = 27e9;
/// Measured shared-queue disk rate at QD1 (docs/baselines/m3.3-store-bench.md).
const DISK_BPS: f64 = 4.73e9;
const THRESHOLDS: [f32; 7] = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3];

#[derive(Debug, Clone, Copy, PartialEq)]
enum Tier {
    Vram,
    Ram,
    Disk,
    Cpu,
}

struct Item {
    rank: usize,
    weight: f32,
    tier: Tier,
    bytes: u64,
}

/// Decode items with a read weight and a known tier, plus the decode step
/// count and the items that had no weight or tier.
#[derive(Default)]
pub struct Items {
    items: Vec<Item>,
    steps: u64,
    unread: u64,
    top_k: usize,
    gate: Vec<String>,
}

impl Items {
    /// Parses one v2 trace; `lead` maps blk to expert layers, `unit[l]` is a
    /// layer's bytes per routed expert (gate + up + down).
    pub fn parse(&mut self, name: &str, text: &str, lead: u32, unit: &[u64]) -> Result<(), String> {
        let mut lines = text.lines();
        let header = lines.next().ok_or("empty trace")?;
        if !header.starts_with("# golem-routing-trace v2") {
            return Err(format!("{name}: not a v2 routing trace: {header}"));
        }
        if let Some(g) = header
            .split_whitespace()
            .find_map(|t| t.strip_prefix("gate="))
            && !self.gate.iter().any(|x| x == g)
        {
            self.gate.push(g.into());
        }
        let mut last_step = None;
        for (n, line) in lines.enumerate() {
            let cols: Vec<&str> = line.trim_end_matches('\r').split('\t').collect();
            let bad = |why: &str| format!("{name}:{}: {why}: {line}", n + 2);
            let [step, phase, blk, ids] = cols[..] else {
                if line.is_empty() {
                    continue;
                }
                return Err(bad("want 4 columns"));
            };
            if phase != "dc" {
                continue;
            }
            let step: u64 = step.parse().map_err(|_| bad("step"))?;
            if last_step != Some(step) {
                last_step = Some(step);
                self.steps += 1;
            }
            let blk: u32 = blk.parse().map_err(|_| bad("blk"))?;
            let bytes = blk
                .checked_sub(lead)
                .and_then(|l| unit.get(l as usize))
                .copied()
                .ok_or_else(|| bad("blk outside the live expert layers"))?;
            for (rank, item) in ids.split(',').enumerate() {
                let f: Vec<&str> = item.split(':').collect();
                let [_, w, t] = f[..] else {
                    return Err(bad("want id:weight:tier"));
                };
                let tier = match t {
                    "v" => Tier::Vram,
                    "r" => Tier::Ram,
                    "d" => Tier::Disk,
                    "c" => Tier::Cpu,
                    _ => {
                        self.unread += 1;
                        continue;
                    }
                };
                let Ok(weight) = w.parse::<f32>() else {
                    self.unread += 1;
                    continue;
                };
                self.top_k = self.top_k.max(rank + 1);
                self.items.push(Item {
                    rank,
                    weight,
                    tier,
                    bytes,
                });
            }
        }
        Ok(())
    }

    /// The report: weight by rank, then one row per threshold.
    pub fn report(&self, base_tps: Option<f64>) -> String {
        let mut o = String::new();
        if self.steps == 0 || self.items.is_empty() {
            return "no decode items with a gate weight and tier (device-wait, --cpu-expert-math and batched decode record none)\n".into();
        }
        let miss = |i: &&Item| matches!(i.tier, Tier::Ram | Tier::Disk);
        let _ = writeln!(
            o,
            "gate weights: {} (t compares only within one kind)\ndecode steps {}, items {} ({} unread: no weight or tier)\n",
            self.gate.join("+"),
            self.steps,
            self.items.len(),
            self.unread
        );
        let _ = writeln!(
            o,
            "| rank | n | mean w | p50 w | p99 w | miss % |\n|---|---|---|---|---|---|"
        );
        for r in 0..self.top_k {
            let mut w: Vec<f32> = self
                .items
                .iter()
                .filter(|i| i.rank == r)
                .map(|i| i.weight)
                .collect();
            if w.is_empty() {
                continue;
            }
            w.sort_by(f32::total_cmp);
            let nmiss = self
                .items
                .iter()
                .filter(|i| i.rank == r)
                .filter(miss)
                .count();
            let _ = writeln!(
                o,
                "| {} | {} | {:.4} | {:.4} | {:.4} | {:.1} |",
                r + 1,
                w.len(),
                w.iter().map(|&x| f64::from(x)).sum::<f64>() / w.len() as f64,
                w[w.len() / 2],
                w[(w.len() * 99 / 100).min(w.len() - 1)],
                100.0 * nmiss as f64 / w.len() as f64
            );
        }
        let secs = |ram: u64, disk: u64| ram as f64 / PCIE_BPS + disk as f64 / DISK_BPS;
        let bytes_of = |t: Tier, below: f32| -> u64 {
            self.items
                .iter()
                .filter(|i| i.tier == t && i.weight < below)
                .map(|i| i.bytes)
                .sum()
        };
        let (ram, disk) = (
            bytes_of(Tier::Ram, f32::INFINITY),
            bytes_of(Tier::Disk, f32::INFINITY),
        );
        let steps = self.steps.max(1) as f64;
        let _ = writeln!(
            o,
            "\nMiss bytes per token: RAM {:.1} MB, disk {:.1} MB; serialized PCIe {PCIE_BPS:e} B/s + disk {DISK_BPS:e} B/s = {:.1} ms.\n",
            ram as f64 / steps / 1e6,
            disk as f64 / steps / 1e6,
            secs(ram, disk) / steps * 1e3
        );
        let _ = writeln!(
            o,
            "| t | misses dropped % | miss bytes saved % | ms/token saved | projected tok/s |\n|---|---|---|---|---|"
        );
        let nmiss = self.items.iter().filter(miss).count().max(1);
        for t in THRESHOLDS {
            let (r, d) = (bytes_of(Tier::Ram, t), bytes_of(Tier::Disk, t));
            let dropped = self
                .items
                .iter()
                .filter(miss)
                .filter(|i| i.weight < t)
                .count();
            let saved_ms = secs(r, d) / steps * 1e3;
            let proj = base_tps.map_or("-".into(), |b| {
                format!(
                    "{:.2}",
                    1.0 / (1.0 / b - saved_ms / 1e3).max(f64::MIN_POSITIVE)
                )
            });
            let _ = writeln!(
                o,
                "| {t} | {:.1} | {:.1} | {saved_ms:.2} | {proj} |",
                100.0 * dropped as f64 / nmiss as f64,
                100.0 * (r + d) as f64 / (ram + disk).max(1) as f64
            );
        }
        o
    }
}

/// `xtask gate-miss --model <shard-1.gguf> [--base-tps <tok/s>] <trace.tsv>...`
pub fn run(args: Vec<String>) {
    let die = |m: String| -> ! {
        eprintln!("gate-miss: {m}");
        std::process::exit(2);
    };
    let (mut model, mut base, mut paths) = (None, None, Vec::new());
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--model" => model = it.next(),
            "--base-tps" => {
                let v = it.next().unwrap_or_default();
                base = Some(
                    v.parse::<f64>()
                        .ok()
                        .filter(|b| *b > 0.0)
                        .unwrap_or_else(|| die(format!("--base-tps {v:?}: want tok/s > 0"))),
                );
            }
            f if f.starts_with("--") => die(format!("unknown flag {f}")),
            _ => paths.push(a),
        }
    }
    let model = model.unwrap_or_else(|| die("--model <shard-1.gguf> is required".into()));
    if paths.is_empty() {
        die("no trace files".into());
    }
    let geo = Geo::from_gguf(Path::new(&model)).unwrap_or_else(|e| die(e));
    let lead = lead_of(Path::new(&model)).unwrap_or_else(|e| die(e));
    let mut items = Items::default();
    for p in &paths {
        let text = std::fs::read_to_string(p).unwrap_or_else(|e| die(format!("{p}: {e}")));
        items
            .parse(p, &text, lead, &geo.unit)
            .unwrap_or_else(|e| die(e));
    }
    print!("{}", items.report(base));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drops_only_weak_misses_and_counts_their_bytes() {
        let text = "# golem-routing-trace v2 model=x layers=1 top_k=2\n\
                    0\tpf\t3\t1,2\n\
                    0\tdc\t3\t1:0.9:v,2:0.1:d\n\
                    1\tdc\t3\t1:0.8:r,2:0.2:r\n\
                    2\tdc\t3\t1:-:-,2:-:-\n";
        let mut it = Items::default();
        it.parse("t", text, 3, &[1_000_000]).unwrap();
        assert_eq!((it.steps, it.items.len(), it.unread), (3, 4, 2));
        let r = it.report(Some(10.0));
        // t = 0.15 drops the 0.1 disk miss: 1 of 3 misses, 1/3 of bytes.
        assert!(r.contains("| 0.15 | 33.3 | 33.3 |"), "{r}");
        assert!(r.contains("| 0.3 | 66.7 | 66.7 |"), "{r}");
        assert!(
            Items::default()
                .parse("t", "# golem-routing-trace v1\n", 3, &[1])
                .is_err()
        );
    }
}
