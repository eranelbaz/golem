//! Golem store (tech design §5): multi-disk mirrored storage, striped reads,
//! checksummed shards, manifest-driven model layout.
//!
//! Design coverage:
//! - §5.1 replica registry: per-slot health, same-drive detection
//!   ([`replica`], [`ReplicaRegistry::shared_device_warnings`]).
//! - §5.2 shared-queue striping ([`queue`], [`stripe`]): one queue of chunk
//!   reads drained demand-first by per-drive reader threads from persistent
//!   crews ([`readers`]), with exclude-mask requeue onto the drain-local work
//!   list.
//! - §5.3 CRC32C validation against the caller-supplied per-plane digest
//!   ([`PageRead::expected_crc`]); mismatch degrades the serving replicas and
//!   surfaces [`StoreError::Crc`] (never silent corruption).
//! - §5.4 per-chunk failover to the next healthy replica with one-way
//!   [`ReplicaHealth::Degraded`] marking; all replicas down →
//!   [`StoreError::Unavailable`] (never silent corruption).
//!
//! Scope: [`StoreError`], manifest types + validating loader ([`manifest`]),
//! replica I/O, striping, and the pread engine ([`engine`]).

mod copies;
/// A test value that lives in a temp folder, removed with it.
#[cfg(all(test, not(loom)))]
pub(crate) struct InTemp<T>(pub T, #[allow(dead_code)] pub tempfile::TempDir);

#[cfg(all(test, not(loom)))]
impl<T> std::ops::Deref for InTemp<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

/// §4.3 R-8 shard digests: full and sampled SHA-256.
pub mod digest;
pub mod disk;
mod engine;
/// Instance-level health state machine (§5.2, §11): per-replica health +
/// checksum degradation → one classification, with transition surfacing.
pub mod health;
mod manifest;
/// §5.2 shared chunk queue: demand-first drain scheduling with per-drive
/// reader threads.
mod queue;
/// §5.2 persistent reader crews; one lifetime-erasing `unsafe` (scope-style
/// task hand-off), nothing public.
#[allow(unsafe_code)]
mod readers;
mod replica;
mod split;
mod stripe;

/// Raw syscall wrappers; with [`readers`] the only `unsafe` in this crate.
#[allow(unsafe_code)]
pub mod sys;

pub use copies::{ReadCopy, bytes_by_alias, bytes_counter, check_copies};
pub use engine::{ChunkSource, DEFAULT_IO_THREADS, IoEngine, PageRead, ShardSources};
pub use health::{InstanceHealth, instance_health};
pub use manifest::{ExpertIndexEntry, ModelManifest, ShardEntry, load_manifest};
pub use queue::{
    ChunkQueue, DEFAULT_IO_DEPTH, ReadBatch, ReadHandle, ReadJob, recycle, resolve_io_depth,
};
pub use replica::{ReplicaHealth, ReplicaRegistry, ReplicaSlot, ShardReplicas};
pub use stripe::{CHUNK, plan_aligned};

use std::path::PathBuf;

/// The one reader of `GOLEM_DATA_DIR` (§4.2): root for manifests, models,
/// and warm-start score files (`journals/<instance>/`). `None` when unset or non-UTF-8.
#[must_use]
pub fn data_dir() -> Option<PathBuf> {
    std::env::var_os("GOLEM_DATA_DIR").map(PathBuf::from)
}

/// Errors surfaced by the store.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("manifest {path}: {msg}")]
    /// Invalid or unreadable manifest.
    Manifest {
        /// Manifest file path.
        path: PathBuf,
        /// What was wrong.
        msg: String,
    },
    #[error("io error on replica {replica} ({shard}): {source}")]
    /// I/O failure against one replica.
    Io {
        /// Shard file name.
        shard: String,
        /// Replica root the failure occurred on.
        replica: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },
    #[error("data corruption in replica {replica} ({shard}) at offset {offset}: {msg}")]
    /// Checksum or structure mismatch in replica data.
    Rot {
        /// Shard file name.
        shard: String,
        /// Replica root the corruption was found in.
        replica: PathBuf,
        /// Byte offset of the corruption.
        offset: u64,
        /// Details of the mismatch.
        msg: String,
    },
    #[error("invalid read: {msg}")]
    /// Caller violated a read contract (e.g. destination length ≠ the
    /// aligned covering region, or a shard with more than 32 replicas).
    Invalid {
        /// What was wrong.
        msg: String,
    },
    #[error("all replicas of shard {shard} unreadable")]
    /// Every replica of a shard failed.
    Unavailable {
        /// Shard file name.
        shard: String,
    },
    #[error("crc mismatch in shard {shard}")]
    /// §5.3: replica data failed its checksum; the serving replicas were
    /// marked degraded.
    Crc {
        /// Shard file name.
        shard: String,
    },
}
