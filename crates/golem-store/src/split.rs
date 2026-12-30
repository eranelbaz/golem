//! Assigns expert reads to copies so that bytes follow the ratios, whatever
//! the disks' momentary load.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::{ReadCopy, bytes_counter};

struct Share {
    ratio: u32,
    assigned: AtomicU64,
    served: Arc<AtomicU64>,
}

pub(crate) struct Split(Vec<Share>);

impl Split {
    pub fn new(copies: &[ReadCopy]) -> Self {
        Self(
            copies
                .iter()
                .map(|c| Share {
                    ratio: c.ratio,
                    assigned: AtomicU64::new(0),
                    served: bytes_counter(&c.alias),
                })
                .collect(),
        )
    }

    /// The eligible copy furthest behind its share; ties go to the first.
    pub fn pick(&self, eligible: u32, len: u64) -> Option<usize> {
        let after = |r: usize, other: usize| {
            u128::from(self.0[r].assigned.load(Ordering::Relaxed) + len)
                * u128::from(self.0[other].ratio)
        };
        let r = (0..self.0.len())
            .filter(|&r| eligible & (1 << r) != 0)
            .min_by(|&a, &b| after(a, b).cmp(&after(b, a)))?;
        self.0[r].assigned.fetch_add(len, Ordering::Relaxed);
        Some(r)
    }

    pub fn served(&self, r: usize, len: u64) {
        self.0[r].served.fetch_add(len, Ordering::Relaxed);
    }
}
