//! EXL3 models on `engine/golem_exl3.py`, which sits in this process at the
//! other end of a socket pair and speaks one JSON object per line.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Error, ErrorKind, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use golem_engine::config::EngineConfig;
use golem_engine::p3_glue::ExpertTierView;
use golem_engine::verify::{verify_manifest_copies, verify_shards};
use golem_engine::{
    ChatTemplates, EngineError, FinishReason, OutputParser, ParityStep, Rendered, SlotEvent,
    TurnOutcome, TurnRequest,
};
use golem_llama_sys::raw::LLAMA_DEFAULT_SEED;
use golem_store::{ReadCopy, ReplicaRegistry, bytes_counter, check_copies, load_manifest};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::engine::{Engine, LoadedModel, Turn};
use super::{HealthState, ServeState, TurnSinks, WorkerHandle};
use crate::metrics::MetricsSnapshot;

/// Called with the (VRAM, RAM) in use, or `None` before a load; returns what
/// other instances have planned.
pub type Reserve = Box<dyn Fn(Option<(u64, u64)>) -> (u64, u64) + Send>;

/// How often a running request's cancel flag is checked.
const POLL: Duration = Duration::from_millis(100);

/// Prompts in a row that may run out of memory before the engine counts as
/// broken. Repeats of one prompt count once: clients retry.
const MEMORY_FAILURES: usize = 3;

#[derive(Debug)]
struct Template {
    src: String,
    bos: String,
    eos: String,
    add_bos: bool,
}

fn template(dir: &Path) -> Result<Template, String> {
    let json = |name: &str| {
        std::fs::read(dir.join(name))
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .unwrap_or_default()
    };
    if let Some(src) = json("config.json")["model_type"]
        .as_str()
        .and_then(golem_model::by_exl3_type)
        .and_then(|m| m.exl3_template())
    {
        return Ok(Template {
            src: src.into(),
            bos: String::new(),
            eos: String::new(),
            add_bos: false,
        });
    }
    let path = dir.join("chat_template.jinja");
    let src = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let config = json("tokenizer_config.json");
    let token = |key: &str| {
        let v = &config[key];
        v.as_str()
            .or_else(|| v["content"].as_str())
            .unwrap_or_default()
            .to_owned()
    };
    let t = Template {
        bos: token("bos_token"),
        eos: token("eos_token"),
        add_bos: config["add_bos_token"] == true,
        src,
    };
    for (name, value, used) in [
        (
            "bos_token",
            &t.bos,
            t.src.contains("bos_token") || t.add_bos,
        ),
        ("eos_token", &t.eos, t.src.contains("eos_token")),
    ] {
        if used && value.is_empty() {
            return Err(format!(
                "{}: its prompts need {name}, which tokenizer_config.json lacks",
                path.display()
            ));
        }
    }
    Ok(t)
}

fn safetensors(dir: &Path) -> std::io::Result<Vec<String>> {
    let mut files = Vec::new();
    for e in std::fs::read_dir(dir)? {
        let e = e?;
        if e.path().extension().is_some_and(|x| x == "safetensors") {
            files.push(e.file_name().to_string_lossy().into_owned());
        }
    }
    files.sort();
    Ok(files)
}

/// Shard file → the folders holding a copy of it.
type Replicas = BTreeMap<String, Vec<PathBuf>>;

/// A stale manifest in the folder must be named, or the failure looks like the
/// model's.
fn manifest_error(path: &Path, e: &dyn std::fmt::Display) -> EngineError {
    EngineError::InvalidConfig(format!("manifest {}: {e}", path.display()))
}

/// A manifest check's error; its own text calls every model GGUF.
fn manifest_check_error(path: &Path, e: EngineError) -> EngineError {
    match e {
        EngineError::InvalidModel(m) => manifest_error(path, &m),
        e => manifest_error(path, &e),
    }
}

/// The copies by `read_paths`, which come with their ratios' list, else by the
/// model's manifest.
fn replicas(cfg: &EngineConfig) -> Result<(Replicas, Vec<ReadCopy>), EngineError> {
    if cfg.full_verify && cfg.manifest_path.is_none() {
        tracing::warn!("no manifest: full_verify has nothing to check");
    }
    if !cfg.read_paths.is_empty() {
        let bad = |e: &dyn std::fmt::Display| EngineError::InvalidConfig(e.to_string());
        check_copies(&cfg.read_paths, &safetensors).map_err(|e| bad(&e))?;
        let warnings = verify_manifest_copies(cfg).map_err(|e| match &cfg.manifest_path {
            Some(path) => manifest_check_error(path, e),
            None => e,
        })?;
        for warning in warnings {
            tracing::warn!("{warning}");
        }
        let dirs: Vec<_> = cfg.read_paths.iter().map(|c| c.dir.clone()).collect();
        let files = safetensors(&cfg.model_path).map_err(|e| bad(&e))?;
        // As in gguf mode, a manifest lists every weight file.
        if let Some(path) = &cfg.manifest_path {
            let listed = load_manifest(path).map_err(|e| manifest_error(path, &e))?;
            if let Some(f) = files
                .iter()
                .find(|f| !listed.shards.iter().any(|s| s.file == **f))
            {
                return Err(manifest_error(path, &format!("does not list {f}")));
            }
        }
        let map = files.into_iter().map(|f| (f, dirs.clone())).collect();
        return Ok((map, cfg.read_paths.clone()));
    }
    let Some(path) = &cfg.manifest_path else {
        return Ok(Default::default());
    };
    let bad = |e: &dyn std::fmt::Display| manifest_error(path, e);
    let manifest = load_manifest(path).map_err(|e| bad(&e))?;
    let copies = ReplicaRegistry::open(&manifest).map_err(|e| bad(&e))?;
    for warning in verify_shards(&cfg.model_path, &manifest, cfg.full_verify)
        .map_err(|e| manifest_check_error(path, e))?
        .into_iter()
        .chain(copies.shared_device_warnings())
    {
        tracing::warn!("{warning}");
    }
    // Another model's shards can match in name and size.
    let folder = cfg.model_path.canonicalize().map_err(|e| bad(&e))?;
    let is_folder = |p: &PathBuf| p.canonicalize().is_ok_and(|p| p == folder);
    if !manifest
        .shards
        .iter()
        .all(|s| s.replicas.iter().any(is_folder))
    {
        return Err(bad(&format!(
            "does not list the model folder {}",
            folder.display()
        )));
    }
    let map = manifest
        .shards
        .into_iter()
        .map(|s| (s.file, s.replicas))
        .collect();
    Ok((map, Vec::new()))
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Finish {
    Stop,
    Length,
    Cancelled,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
enum Reply {
    /// Sent once, when the engine is up.
    Ready,
    Loaded {
        notes: Vec<String>,
        locked: u64,
        #[serde(default)]
        vram: u64,
        #[serde(default)]
        ram: u64,
    },
    Unloaded,
    Planned(Exl3Plan),
    /// Within a load or plan: the engine waits for [`golem_plan::exl3_fit_ram`].
    Fit {
        available: u64,
        lockable: u64,
        experts: u64,
        state: u64,
    },
    Progress {
        id: usize,
    },
    Text {
        id: usize,
        text: String,
    },
    Done {
        id: usize,
        finish: Finish,
        prompt_tokens: u32,
        completion_tokens: u32,
        stop_index: Option<u32>,
        tiers: Option<Tiers>,
        /// Only for a request with `parity`: token, largest and second largest
        /// logit of each sample; `None` for a logit that is not finite.
        #[serde(default)]
        steps: Vec<(i32, Option<f32>, Option<f32>)>,
    },
    Overflow {
        id: usize,
        prompt_tokens: u32,
        ctx: u32,
    },
    Error {
        /// Of a request; `load` and `unload` have none.
        id: Option<usize>,
        message: String,
        kind: Kind,
    },
}

/// `Engine.plan` in `engine/golem_exl3.py`, in bytes.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Exl3Plan {
    /// The card's VRAM.
    pub total: u64,
    /// VRAM counted as used by others, the desktop included.
    pub others: u64,
    /// VRAM held back.
    pub reserve: u64,
    /// Driver memory PyTorch does not count.
    pub driver: u64,
    /// PyTorch work buffers.
    pub work: u64,
    /// Weights that are not experts.
    pub other_weights: u64,
    /// Every conversation's state.
    pub state: u64,
    /// Experts on the card.
    pub experts_vram: u64,
    /// Experts per layer on the card.
    pub per_layer: u64,
    /// Experts per layer of the model.
    pub count: u64,
    /// RAM expert pool.
    pub pool: u64,
    /// Saved state in RAM.
    pub snapshots: u64,
    /// Other RAM of the process.
    pub host: u64,
    /// Settings that could not be met as given.
    pub notes: Vec<String>,
}

/// `Engine.tiers` in `engine/golem_exl3.py`.
#[derive(Debug, Clone, Deserialize)]
struct Tiers {
    vram_free: u64,
    vram_total: u64,
    /// `None`, like `experts`, when the model is on the card whole.
    ram_fill: Option<f64>,
    experts: Option<Experts>,
}

/// Counts since the model's load.
#[derive(Debug, Clone, Deserialize)]
struct Experts {
    needed: u64,
    vram_hits: u64,
    ram_hits: u64,
    disk_reads: u64,
    /// Per copy of `read_paths`; empty without.
    #[serde(default)]
    read_bytes: Vec<u64>,
}

/// `failure` in `engine/golem_exl3.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Kind {
    /// Later requests would fail too.
    Fatal,
    /// A model file cannot be read any more.
    Storage,
    Memory,
    /// This request can never be served.
    Invalid,
    /// Only this request is affected.
    Request,
    /// The model does not fit.
    Infeasible,
}

/// The engine's socket. Every error means the engine is gone, makes the
/// worker fatal and is final.
struct Link {
    out: UnixStream,
    lines: BufReader<UnixStream>,
    line: Vec<u8>,
    health: Arc<HealthState>,
}

impl Link {
    fn new(s: UnixStream, health: Arc<HealthState>) -> std::io::Result<Self> {
        s.set_read_timeout(Some(POLL))?;
        Ok(Self {
            lines: BufReader::new(s.try_clone()?),
            out: s,
            line: Vec::new(),
            health,
        })
    }

    fn lost(&self, why: impl std::fmt::Display) -> EngineError {
        tracing::error!("exl3 engine lost: {why}");
        self.health.set(ServeState::Fatal);
        EngineError::Exl3(why.to_string())
    }

    fn unexpected(&self, r: &Reply) -> EngineError {
        self.lost(format!("unexpected reply: {r:?}"))
    }

    fn alive(&self) -> Result<(), EngineError> {
        if self.health.get() == ServeState::Fatal {
            return Err(EngineError::Exl3("the engine is gone".into()));
        }
        Ok(())
    }

    fn send(&mut self, m: &Value) -> Result<(), EngineError> {
        self.alive()?;
        self.out
            .write_all(format!("{m}\n").as_bytes())
            .map_err(|e| self.lost(e))
    }

    /// The next reply, or `None` when none is complete within [`POLL`].
    fn recv(&mut self) -> Result<Option<Reply>, EngineError> {
        self.alive()?;
        // On a timeout the bytes read so far stay in `line`.
        let read = match self.lines.read_until(b'\n', &mut self.line) {
            Ok(_) if self.line.ends_with(b"\n") => {
                let r = serde_json::from_slice(&self.line).map_err(Error::from);
                self.line.clear();
                r.map(Some)
            }
            Ok(_) => Err(ErrorKind::UnexpectedEof.into()),
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => Ok(None),
            Err(e) => Err(e),
        };
        read.map_err(|e| self.lost(e))
    }

    fn wait(&mut self) -> Result<Reply, EngineError> {
        loop {
            if let Some(r) = self.recv()? {
                return Ok(r);
            }
        }
    }

    /// The reply to a load or plan of `cfg`.
    fn wait_fitting(&mut self, cfg: &EngineConfig, overcommit: bool) -> Result<Reply, EngineError> {
        loop {
            match self.wait()? {
                Reply::Fit {
                    available,
                    lockable,
                    experts,
                    state,
                } => {
                    let fitted = golem_plan::exl3_fit_ram(&golem_plan::Exl3Ram {
                        available,
                        lockable,
                        experts,
                        state,
                        wanted_gib: cfg.ram_experts_gib,
                        snapshot_ram: cfg.snapshot_ram_bytes,
                        overcommit,
                    });
                    self.send(&match fitted {
                        Ok((pool, snapshots, notes)) => json!({"op": "fit", "pool": pool,
                            "snapshots": snapshots, "notes": notes}),
                        Err(why) => json!({"op": "fit", "error": why}),
                    })?;
                }
                r => return Ok(r),
            }
        }
    }
}

/// Tokens of a prompt the engine processes at once. It always works in chunks,
/// so `prefill_stream` does not matter.
pub fn exl3_chunk(cfg: &EngineConfig) -> u32 {
    match cfg.prefill_ubatch {
        0 => 2048,
        n => n,
    }
}

fn load_message(
    cfg: &EngineConfig,
    name: &str,
    others: (u64, u64),
    coresident: bool,
) -> Result<(Value, Vec<ReadCopy>), EngineError> {
    let (replicas, copies) = replicas(cfg)?;
    let message = json!({
        "op": "load",
        "model": name,
        "path": cfg.model_path.to_string_lossy(),
        "engram_dir": cfg.engram_dir,
        "ctx": cfg.n_ctx,
        "device_cache_experts": cfg.device_cache_experts,
        "vram_experts_frac": cfg.vram_experts_frac,
        "vram_reserve": cfg.vram_reserve_bytes,
        "cache_types": format!("{}/{}", cfg.cache_type_k, cfg.cache_type_v),
        "prefill_ubatch": exl3_chunk(cfg),
        "parallel": cfg.parallel,
        "coresident": coresident,
        "others": [others.0, others.1],
        "replicas": replicas,
        "ratios": copies.iter().map(|c| c.ratio).collect::<Vec<_>>(),
        "host": golem_plan::HOST_RAM,
    });
    Ok((message, copies))
}

fn check_coresident<'a>(
    coresident: bool,
    mut configs: impl Iterator<Item = &'a EngineConfig>,
) -> Result<(), EngineError> {
    if coresident && configs.any(|c| c.ram_experts_gib > 0 || !c.read_paths.is_empty()) {
        return Err(EngineError::InvalidConfig(
            "coresident models cannot use ram_experts_gib or read_paths: they must fit on the card \
             whole"
                .into(),
        ));
    }
    Ok(())
}

/// What [`exl3_plan`] assumes instead of this machine's card, in bytes.
#[derive(Debug, Clone, Copy, Default)]
pub struct Exl3Card {
    /// Size of a card that only Golem instances use.
    pub vram_total: Option<u64>,
    /// The most VRAM the experts may take.
    pub vram_experts: Option<u64>,
}

/// What a load of `cfg` would use, asked of the engine behind `link`; loads
/// no weights. `others` is what other instances have planned.
pub fn exl3_plan(
    cfg: &EngineConfig,
    others: (u64, u64),
    coresident: bool,
    card: Exl3Card,
    link: UnixStream,
) -> Result<Exl3Plan, EngineError> {
    let mut link = Link::new(link, Arc::new(HealthState::new()))
        .map_err(|e| EngineError::Exl3(e.to_string()))?;
    match link.wait() {
        Ok(Reply::Ready) => {}
        Ok(r) => return Err(link.unexpected(&r)),
        Err(_) => {
            return Err(EngineError::Exl3(
                "the engine did not start (see the log)".into(),
            ));
        }
    }
    check_coresident(coresident, std::iter::once(cfg))?;
    let (mut message, _) = load_message(cfg, "", others, coresident)?;
    message["op"] = "plan".into();
    for (key, bytes) in [
        ("vram_total", card.vram_total),
        ("vram_experts", card.vram_experts),
    ] {
        if let Some(b) = bytes {
            message[key] = b.into();
        }
    }
    link.send(&message)?;
    match link.wait_fitting(cfg, false)? {
        Reply::Planned(plan) => Ok(plan),
        Reply::Error {
            message,
            kind: Kind::Infeasible,
            ..
        } => Err(EngineError::Exl3Infeasible(message)),
        Reply::Error { message, .. } => Err(EngineError::Exl3(message)),
        r => Err(link.unexpected(&r)),
    }
}

struct OnExit<F: FnOnce()>(Option<F>);

impl<F: FnOnce()> Drop for OnExit<F> {
    fn drop(&mut self) {
        if let Some(f) = self.0.take() {
            f();
        }
    }
}

struct Exl3Engine<F: FnOnce()> {
    link: Rc<RefCell<Link>>,
    names: Vec<String>,
    coresident: bool,
    overcommit: bool,
    reserve: Reserve,
    /// What the last load reported.
    used: Option<(u64, u64)>,
    /// `Exl3Model::locked` of all loaded models.
    locked: Rc<Cell<u64>>,
    /// `MetricsSnapshot::exl3_experts`.
    experts: Rc<Cell<[u64; 4]>>,
    /// Dropped after `link`, whose end ends the Python loop.
    _exit: OnExit<F>,
}

impl<F: FnOnce()> Engine for Exl3Engine<F> {
    type Model = Exl3Model;

    fn load(&mut self, i: usize, cfg: &EngineConfig) -> Result<Exl3Model, EngineError> {
        let name = &self.names[i];
        let t = template(&cfg.model_path).map_err(EngineError::InvalidConfig)?;
        let chat = ChatTemplates::from_source_with(&t.src, &t.bos, &t.eos)?;
        let (mut message, copies) = load_message(cfg, name, (0, 0), self.coresident)?;
        let others = (self.reserve)(None);
        message["others"] = json!([others.0, others.1]);
        let mut link = self.link.borrow_mut();
        link.send(&message)?;
        let locked = match link.wait_fitting(cfg, self.overcommit)? {
            Reply::Loaded {
                notes,
                locked,
                vram,
                ram,
            } => {
                self.used = Some((vram, ram));
                (self.reserve)(self.used);
                for note in notes {
                    tracing::warn!("model `{name}`: {note}");
                }
                locked
            }
            Reply::Error {
                message,
                kind: Kind::Fatal,
                ..
            } => return Err(link.lost(message)),
            Reply::Error { message, kind, .. } => {
                if self.used.is_some() {
                    (self.reserve)(self.used);
                }
                return Err(match kind {
                    Kind::Infeasible => EngineError::Exl3Infeasible(message),
                    _ => EngineError::Exl3(message),
                });
            }
            r => return Err(link.unexpected(&r)),
        };
        drop(link);
        // The metric series exists from the load on.
        for c in &copies {
            bytes_counter(&c.alias);
        }
        self.locked.set(self.locked.get() + locked);
        Ok(Exl3Model {
            link: self.link.clone(),
            name: name.clone(),
            chat,
            bos: t.add_bos.then_some(t.bos),
            n_predict: cfg.n_predict,
            ignore_eos: cfg.ignore_eos,
            locked,
            all_locked: self.locked.clone(),
            experts: self.experts.clone(),
            last: [0; 4],
            read_bytes: vec![0; copies.len()],
            copies,
            tiers: None,
            slots: (0..cfg.parallel).map(|_| None).collect(),
            parsers: (0..cfg.parallel).map(|_| None).collect(),
            short: Vec::new(),
            storage_lost: false,
        })
    }

    fn unload(&mut self, model: Exl3Model) {
        self.locked.set(self.locked.get() - model.locked);
        let mut link = self.link.borrow_mut();
        // An error has made the worker fatal: what stays allocated is unknown,
        // and no other model may load.
        if link
            .send(&json!({"op": "unload", "model": model.name}))
            .is_ok()
        {
            match link.wait() {
                Ok(Reply::Unloaded) | Err(_) => {}
                Ok(r) => drop(link.unexpected(&r)),
            }
        }
    }

    /// The fork's saved state goes with the model.
    fn park(&mut self, _: usize, _: &mut Exl3Model) {}

    fn parked_bytes(&self) -> u64 {
        0
    }

    fn release_in(&self) -> Option<Duration> {
        None
    }

    fn release(&mut self) {}
}

struct Running {
    cancel: Arc<AtomicBool>,
    cancel_sent: bool,
    prompt: String,
    /// It has sent text.
    spoke: bool,
    parity: Option<std::sync::mpsc::Sender<Vec<ParityStep>>>,
}

/// A model of the Python engine. A slot's index is its request's `id`.
struct Exl3Model {
    link: Rc<RefCell<Link>>,
    name: String,
    chat: ChatTemplates,
    /// What the tokenizer puts before a prompt.
    bos: Option<String>,
    n_predict: u32,
    ignore_eos: bool,
    /// Bytes of the expert pool and the saved K/V pages.
    locked: u64,
    all_locked: Rc<Cell<u64>>,
    experts: Rc<Cell<[u64; 4]>>,
    /// This model's share of `experts`.
    last: [u64; 4],
    /// Of `read_paths`; empty without.
    copies: Vec<ReadCopy>,
    /// Bytes read from each of `copies`, as last reported.
    read_bytes: Vec<u64>,
    /// Of the last finished turn.
    tiers: Option<Tiers>,
    slots: Vec<Option<Running>>,
    /// Of the running or just finished turns.
    parsers: Vec<Option<OutputParser>>,
    /// Prompts that ran out of memory since the last answer.
    short: Vec<String>,
    storage_lost: bool,
}

impl LoadedModel for Exl3Model {
    fn render(&mut self, req: &TurnRequest<'_>) -> Result<Rendered, EngineError> {
        let mut rendered = golem_engine::session::render(&self.chat, req)?;
        if let Some(bos) = &self.bos
            && !rendered.prompt.starts_with(bos.as_str())
        {
            rendered.prompt.insert_str(0, bos);
        }
        Ok(rendered)
    }

    fn free_slots(&mut self) -> usize {
        self.slots.iter().filter(|s| s.is_none()).count()
    }

    fn admit(&mut self, turn: Turn) -> Result<usize, EngineError> {
        let id = self
            .slots
            .iter()
            .position(Option::is_none)
            .ok_or_else(|| EngineError::Exl3("no free slot".into()))?;
        let tools = turn.rendered.tool_grammar()?;
        let s = &turn.sampling;
        let mut request = json!({
            "op": "generate",
            "id": id,
            "model": self.name,
            "prompt": turn.rendered.prompt,
            "max_tokens": turn.max_tokens.unwrap_or(self.n_predict),
            "stop": turn.stop,
            "seed": (s.seed != LLAMA_DEFAULT_SEED).then_some(s.seed),
            "temperature": s.temperature,
            "top_p": s.top_p,
            // The engine takes a C int; `Sampler::from_params` clamps alike.
            "top_k": s.top_k.min(i32::MAX as u32),
            "frequency_penalty": s.frequency_penalty,
            "presence_penalty": s.presence_penalty,
            "tool_grammar": tools.map(|t| json!({
                "grammar": t.grammar,
                "trigger": t.trigger,
                "prefix": t.prefix,
            })),
        });
        for (key, on) in [
            ("ignore_eos", self.ignore_eos),
            ("parity", turn.parity.is_some()),
        ] {
            if on {
                request[key] = true.into();
            }
        }
        // A lost engine is not the request's fault: `step` reports it.
        let _ = self.link.borrow_mut().send(&request);
        self.parsers[id] = turn.parsed.then_some(turn.rendered.parser);
        self.slots[id] = Some(Running {
            cancel: turn.cancel,
            cancel_sent: false,
            prompt: turn.rendered.prompt,
            spoke: false,
            parity: turn.parity,
        });
        Ok(id)
    }

    /// Waits for one reply, so a silent engine shows as stalled.
    fn step(&mut self, out: &mut dyn FnMut(usize, SlotEvent)) -> Result<(), EngineError> {
        if self.slots.iter().all(Option::is_none) {
            return Ok(());
        }
        let mut link = self.link.borrow_mut();
        let reply = loop {
            for (id, turn) in self.slots.iter_mut().enumerate() {
                if let Some(t) = turn
                    && !t.cancel_sent
                    && t.cancel.load(Ordering::SeqCst)
                {
                    link.send(&json!({"op": "cancel", "id": id}))?;
                    t.cancel_sent = true;
                }
            }
            if let Some(r) = link.recv()? {
                break r;
            }
        };
        let id = match &reply {
            Reply::Progress { id }
            | Reply::Text { id, .. }
            | Reply::Done { id, .. }
            | Reply::Overflow { id, .. } => Some(*id),
            Reply::Error { id, .. } => *id,
            _ => None,
        };
        let answering = self
            .slots
            .iter()
            .enumerate()
            .any(|(i, s)| Some(i) != id && s.as_ref().is_some_and(|t| t.spoke));
        let Some((id, turn)) = id.and_then(|id| Some((id, self.slots.get_mut(id)?.as_mut()?)))
        else {
            return Err(link.unexpected(&reply));
        };
        let end = match reply {
            Reply::Progress { .. } => return Ok(()),
            Reply::Text { text, .. } => {
                turn.spoke = true;
                out(id, SlotEvent::Text(text));
                return Ok(());
            }
            Reply::Done {
                finish,
                prompt_tokens,
                completion_tokens,
                stop_index,
                tiers,
                steps,
                ..
            } => {
                if let Some(parity) = &turn.parity {
                    let logit = |l: Option<f32>| l.unwrap_or(f32::NEG_INFINITY);
                    let steps = (0..).zip(steps).map(|(position, (token, top1, top2))| {
                        let (top1, top2) = (logit(top1), logit(top2));
                        ParityStep {
                            position,
                            token,
                            top1,
                            top2,
                        }
                    });
                    // Before `Done`, which says they are there.
                    let _ = parity.send(steps.collect());
                }
                if let Some(e) = tiers.as_ref().and_then(|t| t.experts.as_ref()) {
                    let waited = e.needed.saturating_sub(e.vram_hits + e.ram_hits);
                    let now = [e.vram_hits, e.ram_hits, waited, e.disk_reads];
                    let mut total = self.experts.get();
                    for ((sum, now), last) in total.iter_mut().zip(now).zip(self.last) {
                        *sum += now.saturating_sub(last);
                    }
                    self.experts.set(total);
                    self.last = now;
                    for ((copy, last), &now) in self
                        .copies
                        .iter()
                        .zip(&mut self.read_bytes)
                        .zip(&e.read_bytes)
                    {
                        bytes_counter(&copy.alias)
                            .fetch_add(now.saturating_sub(*last), Ordering::Relaxed);
                        *last = now;
                    }
                }
                self.tiers = tiers;
                let finish = match finish {
                    Finish::Stop => FinishReason::Stop,
                    Finish::Length => FinishReason::Length,
                    Finish::Cancelled => FinishReason::Cancelled,
                };
                if finish != FinishReason::Cancelled {
                    self.short.clear();
                }
                SlotEvent::Done(TurnOutcome {
                    prompt_tokens,
                    completion_tokens,
                    finish,
                    stop_sequence: stop_index,
                })
            }
            Reply::Overflow {
                prompt_tokens, ctx, ..
            } => SlotEvent::Failed(EngineError::ContextOverflow {
                prompt: prompt_tokens,
                n_ctx: ctx,
            }),
            Reply::Error { message, kind, .. } => match kind {
                Kind::Fatal => return Err(link.lost(message)),
                Kind::Storage => {
                    tracing::error!("model `{}`: {message}", self.name);
                    self.storage_lost = true;
                    return Err(EngineError::StorageUnavailable);
                }
                Kind::Memory => {
                    // The engine works: another request is answering.
                    if answering {
                        self.short.clear();
                    }
                    if !self.short.contains(&turn.prompt) {
                        self.short.push(std::mem::take(&mut turn.prompt));
                    }
                    if self.short.len() >= MEMORY_FAILURES {
                        return Err(link.lost(format!(
                            "{MEMORY_FAILURES} requests in a row ran out of memory: {message}"
                        )));
                    }
                    SlotEvent::Failed(EngineError::Exl3(message))
                }
                Kind::Invalid => SlotEvent::Failed(EngineError::Exl3Refused(message)),
                Kind::Request | Kind::Infeasible => SlotEvent::Failed(EngineError::Exl3(message)),
            },
            r => return Err(link.unexpected(&r)),
        };
        drop(link);
        self.slots[id] = None;
        out(id, end);
        Ok(())
    }

    fn parser(&self, slot: usize) -> Option<&OutputParser> {
        self.parsers[slot].as_ref()
    }

    fn storage_lost(&mut self) -> bool {
        self.storage_lost
    }

    /// The engine's cache does not degrade: it has the slots it needs or the
    /// load fails.
    fn take_degraded(&mut self) -> Option<u32> {
        None
    }

    /// In the log only.
    fn device_cache_experts(&mut self) -> Option<u32> {
        None
    }

    fn skip_ratio(&mut self) -> Option<f64> {
        let e = self.tiers.as_ref()?.experts.as_ref()?;
        (e.needed > 0).then(|| e.vram_hits as f64 / e.needed as f64)
    }

    fn metrics(&mut self, m: &mut MetricsSnapshot) {
        m.locked_ram_bytes = self.all_locked.get();
        m.exl3_experts = Some(self.experts.get());
        m.vram_free = self.tiers.as_ref().map(|t| t.vram_free);
        m.vram_total = self.tiers.as_ref().map(|t| t.vram_total);
        m.ram_fill = self.tiers.as_ref().and_then(|t| t.ram_fill);
    }

    fn expert_tiers(&mut self) -> Option<ExpertTierView> {
        None
    }

    /// Every start is cold.
    fn save_warm_state(&mut self) -> std::io::Result<()> {
        Ok(())
    }

    /// `serve` refuses `timing_csv` and `routing_trace` in `exl3` mode.
    fn start_records(&mut self, _: &mut TurnSinks) -> Result<(), EngineError> {
        Ok(())
    }

    fn flush_records(&mut self, _: &mut TurnSinks, _: bool) {}

    /// Tests script the engine's end of the socket instead.
    #[cfg(any(test, feature = "test-support"))]
    fn inject(&mut self, _: &super::TestHooks) {}
}

/// [`super::spawn_worker_models`] on the Python engine behind `link`.
/// `overcommit` skips the engine's RAM fit. The engine ends when the worker
/// drops `link`; `on_exit` then runs on the worker thread and returns once the
/// card is free, so that [`WorkerHandle::shutdown`] covers it.
#[allow(clippy::too_many_arguments)]
pub fn spawn_exl3_worker(
    models: Vec<(String, EngineConfig)>,
    idle_unload: Option<Duration>,
    preload: bool,
    coresident: bool,
    overcommit: bool,
    link: UnixStream,
    on_exit: impl FnOnce() + Send + 'static,
    reserve: Reserve,
) -> Result<WorkerHandle, EngineError> {
    let health = HealthState::new();
    start(
        models,
        idle_unload,
        preload,
        coresident,
        overcommit,
        link,
        on_exit,
        health,
        reserve,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn start(
    models: Vec<(String, EngineConfig)>,
    idle_unload: Option<Duration>,
    preload: bool,
    coresident: bool,
    overcommit: bool,
    link: UnixStream,
    on_exit: impl FnOnce() + Send + 'static,
    health: HealthState,
    reserve: Reserve,
) -> Result<WorkerHandle, EngineError> {
    check_coresident(coresident, models.iter().map(|(_, c)| c))?;
    let names = models.iter().map(|(n, _)| n.clone()).collect();
    super::spawn(
        move |health| {
            let engine = Exl3Engine {
                link: Rc::new(RefCell::new(Link::new(link, health)?)),
                names,
                coresident,
                overcommit,
                reserve,
                used: None,
                locked: Rc::default(),
                experts: Rc::default(),
                _exit: OnExit(Some(on_exit)),
            };
            let ready = engine.link.borrow_mut().wait();
            match ready {
                Ok(Reply::Ready) => Ok(engine),
                Ok(r) => Err(engine.link.borrow().unexpected(&r)),
                Err(_) => Err(EngineError::Exl3(
                    "the engine did not start (see the log)".into(),
                )),
            }
        },
        models,
        idle_unload,
        preload,
        coresident,
        health,
        TurnSinks::default(),
    )
}

#[cfg(test)]
pub(super) mod tests {
    use std::sync::atomic::AtomicUsize;
    use std::time::Instant;

    use golem_api::ErrorCode;
    use golem_api::chat::ToolCall;

    use super::super::{EVENT_CAPACITY, Event, Job, ReasoningMode};
    use super::*;

    const CALL: &str = "hmm</think><tool_call>get_weather<arg_key>city</arg_key>\
                        <arg_value>Paris</arg_value></tool_call>";

    thread_local! {
        /// Removed when the test's thread ends.
        static FOLDERS: RefCell<Vec<tempfile::TempDir>> = RefCell::default();
    }

    fn folder(name: &str, config: Value, template: &str) -> (String, EngineConfig) {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().to_owned();
        FOLDERS.with_borrow_mut(|f| f.push(tmp));
        std::fs::write(path.join("config.json"), config.to_string()).unwrap();
        std::fs::write(path.join("chat_template.jinja"), template).unwrap();
        let config = EngineConfig {
            model_path: path,
            n_ctx: 4096,
            n_predict: 64,
            ..Default::default()
        };
        (name.into(), config)
    }

    /// As GLM's folder: its own template uses a filter llama.cpp lacks.
    pub fn model(name: &str) -> (String, EngineConfig) {
        folder(
            name,
            json!({"model_type": "glm5_next"}),
            "{{ messages | unique(case_sensitive=true) }}",
        )
    }

    fn spawn(
        models: Vec<(String, EngineConfig)>,
        idle: Option<Duration>,
        preload: bool,
        coresident: bool,
        link: UnixStream,
    ) -> Result<WorkerHandle, EngineError> {
        spawn_exl3_worker(
            models,
            idle,
            preload,
            coresident,
            false,
            link,
            || {},
            Box::new(|_| (0, 0)),
        )
    }

    /// Only `[models.*]` entries: nothing loads at start.
    fn start(models: Vec<(String, EngineConfig)>, link: UnixStream) -> WorkerHandle {
        spawn(models, None, false, false, link).unwrap()
    }

    /// Answers each message with `replies(message)`; returns all messages.
    pub fn engine(
        replies: impl Fn(&Value) -> Vec<Value> + Send + 'static,
    ) -> (UnixStream, std::thread::JoinHandle<Vec<Value>>) {
        let (ours, theirs) = UnixStream::pair().unwrap();
        let t = std::thread::spawn(move || {
            let mut seen = Vec::new();
            writeln!(&theirs, "{}", json!({"event": "ready"})).unwrap();
            for line in BufReader::new(theirs.try_clone().unwrap()).lines() {
                let m: Value = serde_json::from_str(&line.unwrap()).unwrap();
                for mut r in replies(&m) {
                    if let (Some(id), Some(o)) = (m.get("id"), r.as_object_mut()) {
                        o.insert("id".into(), id.clone());
                    }
                    // The worker may be gone already.
                    let _ = writeln!(&theirs, "{r}");
                }
                seen.push(m);
            }
            seen
        });
        (ours, t)
    }

    pub fn done(finish: &str) -> Value {
        json!({"event": "done", "finish": finish, "prompt_tokens": 5, "completion_tokens": 2,
            "stop_index": null, "tiers": {"vram_free": 1, "vram_total": 4, "ram_fill": 0.5,
            "experts": {"needed": 10, "vram_hits": 7, "ram_hits": 2, "disk_reads": 3}}})
    }

    fn error(message: &str, kind: &str) -> Vec<Value> {
        vec![json!({"event": "error", "message": message, "kind": kind})]
    }

    pub fn usual(m: &Value) -> Vec<Value> {
        match m["op"].as_str().unwrap() {
            "load" => vec![
                json!({"event": "loaded", "notes": ["a note"], "locked": 4096, "vram": 1234, "ram": 99}),
            ],
            "unload" => vec![json!({"event": "unloaded"})],
            "generate" if !m["tool_grammar"].is_null() => {
                vec![json!({"event": "text", "text": CALL}), done("stop")]
            }
            "generate" => vec![
                json!({"event": "progress"}),
                json!({"event": "text", "text": "hmm</think>It is"}),
                json!({"event": "text", "text": " sunny."}),
                done("stop"),
            ],
            _ => vec![],
        }
    }

    fn send(
        w: &WorkerHandle,
        body: Value,
    ) -> (Arc<AtomicBool>, tokio::sync::mpsc::Receiver<Event>) {
        let (events, rx) = tokio::sync::mpsc::channel(EVENT_CAPACITY);
        let cancel = Arc::new(AtomicBool::new(false));
        w.health.queued.fetch_add(1, Ordering::SeqCst);
        w.jobs
            .send(Job {
                req: serde_json::from_value(body).unwrap(),
                cancel: cancel.clone(),
                events,
                reasoning: ReasoningMode::Separate,
                parity: None,
            })
            .unwrap();
        (cancel, rx)
    }

    fn ask(model: &str) -> Value {
        json!({"model": model, "messages": [{"role": "user", "content": "weather?"}],
            "temperature": 0.0})
    }

    fn with_tools(choice: Value) -> Value {
        let mut body = ask("a");
        body["tools"] = json!([{"type": "function", "function": {"name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                "required": ["city"]}}}]);
        body["tool_choice"] = choice;
        body
    }

    /// (reasoning, text, tool calls, terminal event)
    fn collect(
        mut rx: tokio::sync::mpsc::Receiver<Event>,
    ) -> (String, String, Vec<ToolCall>, Option<Event>) {
        let (mut reasoning, mut text, mut calls) = (String::new(), String::new(), Vec::new());
        while let Some(e) = rx.blocking_recv() {
            match e {
                Event::Reasoning(t) => reasoning += &t,
                Event::Text(t) => text += &t,
                Event::ToolCall(c) => calls.push(c),
                e => return (reasoning, text, calls, Some(e)),
            }
        }
        (reasoning, text, calls, None)
    }

    fn finished(w: &WorkerHandle, body: Value) -> TurnOutcome {
        match collect(send(w, body).1).3 {
            Some(Event::Done(o)) => o,
            e => panic!("expected an answer, got {e:?}"),
        }
    }

    fn failure(w: &WorkerHandle, body: Value) -> (ErrorCode, String) {
        match collect(send(w, body).1).3 {
            Some(Event::Failed(e)) => (e.error.code, e.error.message),
            e => panic!("expected a failure, got {e:?}"),
        }
    }

    pub fn until(what: &str, ok: impl Fn() -> bool) {
        let end = Instant::now() + Duration::from_secs(10);
        while !ok() {
            assert!(Instant::now() < end, "{what}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn stop(w: WorkerHandle) {
        w.shutdown(|| {}, Duration::from_secs(10)).unwrap();
    }

    fn ops(seen: &[Value]) -> Vec<String> {
        seen.iter()
            .map(|m| {
                let word = |k: &str| m[k].as_str().unwrap_or_default().to_owned();
                format!("{} {}", word("op"), word("model"))
            })
            .collect()
    }

    #[test]
    fn loads_on_the_first_request_and_splits_reasoning() {
        let (link, t) = engine(usual);
        let w = start(vec![model("a")], link);
        assert_eq!(w.health.get(), ServeState::Idle);
        let (reasoning, text, _, end) = collect(send(&w, ask("a")).1);
        assert_eq!((reasoning.as_str(), text.as_str()), ("hmm", "It is sunny."));
        let Some(Event::Done(o)) = end else {
            panic!("{end:?}")
        };
        assert_eq!(
            (o.prompt_tokens, o.completion_tokens, o.finish),
            (5, 2, FinishReason::Stop)
        );
        assert_eq!(
            (w.health.get(), w.health.loaded()),
            (ServeState::Healthy, Some(0))
        );
        until("not pending", || !w.health.pending());
        until("locked RAM", || {
            w.health.metrics.lock().unwrap().locked_ram_bytes == 4096
        });
        stop(w);
        let seen = t.join().unwrap();
        assert_eq!(ops(&seen), ["load a", "generate a"]);
        assert_eq!(
            (&seen[0]["ctx"], &seen[0]["prefill_ubatch"]),
            (&json!(4096), &json!(2048))
        );
        assert!(seen[1]["prompt"].as_str().unwrap().contains("weather?"));
        assert_eq!(
            (&seen[1]["max_tokens"], &seen[1]["seed"]),
            (&json!(64), &Value::Null)
        );
    }

    #[test]
    fn every_models_template_renders_the_users_words() {
        for m in golem_model::MODELS {
            let Some(src) = m.exl3_template() else {
                continue;
            };
            let chat =
                ChatTemplates::from_source(src).unwrap_or_else(|e| panic!("{}: {e}", m.name()));
            let turns = [golem_engine::session::ChatTurn {
                role: "user",
                content: "weather?",
            }];
            let r = golem_engine::session::render(&chat, &TurnRequest::new(&turns))
                .unwrap_or_else(|e| panic!("{}: {e}", m.name()));
            // llama.cpp replaces an empty template by one of its own.
            assert!(!src.trim().is_empty(), "{}: empty template", m.name());
            assert!(r.prompt.contains("weather?"), "{}: {}", m.name(), r.prompt);
        }
    }

    #[test]
    fn the_chunk_is_prefill_ubatch_with_and_without_streaming() {
        for prefill_stream in [false, true] {
            for (prefill_ubatch, chunk) in [(0, 2048), (1024, 1024)] {
                let config = EngineConfig {
                    prefill_stream,
                    prefill_ubatch,
                    ..model("a").1
                };
                let (m, _) = load_message(&config, "", (0, 0), false).unwrap();
                assert_eq!(m["prefill_ubatch"], chunk, "{prefill_stream}");
            }
        }
    }

    #[test]
    fn only_a_turn_that_asks_gets_steps_and_no_end_token() {
        let (link, t) = engine(|m| {
            let mut r = usual(m);
            if m["parity"] == true {
                r.last_mut().unwrap()["steps"] = json!([[7, 2.5, 1.25], [-3, 0.5, null]]);
            }
            r
        });
        let (name, mut config) = model("a");
        config.ignore_eos = true;
        let w = start(vec![(name, config)], link);
        let (tx, steps) = std::sync::mpsc::channel();
        let (events, rx) = tokio::sync::mpsc::channel(EVENT_CAPACITY);
        assert!(w.submit(Job {
            req: serde_json::from_value(ask("a")).unwrap(),
            cancel: Arc::default(),
            events,
            reasoning: ReasoningMode::Inline,
            parity: Some(tx),
        }));
        assert!(matches!(collect(rx).3, Some(Event::Done(_))));
        let got: Vec<_> = steps
            .try_recv()
            .unwrap()
            .iter()
            .map(|s| (s.position, s.token, s.top1, s.top2))
            .collect();
        assert_eq!(got, [(0, 7, 2.5, 1.25), (1, -3, 0.5, f32::NEG_INFINITY)]);
        finished(&w, ask("a"));
        stop(w);
        let seen = t.join().unwrap();
        assert_eq!(
            (&seen[1]["parity"], &seen[1]["ignore_eos"]),
            (&json!(true), &json!(true))
        );
        assert!(seen[2].get("parity").is_none());
    }

    fn planned() -> Value {
        json!({"event": "planned", "total": 24, "others": 1, "reserve": 2, "driver": 3, "work": 4,
            "other_weights": 5, "state": 6, "experts_vram": 7, "per_layer": 8, "count": 9,
            "pool": 10, "snapshots": 11, "host": 12, "notes": ["n"]})
    }

    #[test]
    fn a_plan_sends_the_load_settings_and_reads_the_sizes() {
        let (link, t) = engine(|_| vec![planned()]);
        let (_, config) = model("a");
        let plan = exl3_plan(&config, (5, 6), true, Exl3Card::default(), link).unwrap();
        let mut want = planned();
        want.as_object_mut().unwrap().remove("event");
        assert_eq!(serde_json::to_value(&plan).unwrap(), want);
        let seen = t.join().unwrap();
        let (mut load, _) = load_message(&config, "", (5, 6), true).unwrap();
        load["op"] = "plan".into();
        assert_eq!(seen, [load.clone()]);
        let (link, t) = engine(|_| vec![planned()]);
        let card = Exl3Card {
            vram_total: Some(16),
            vram_experts: Some(4),
        };
        exl3_plan(&config, (5, 6), true, card, link).unwrap();
        load["vram_total"] = 16.into();
        load["vram_experts"] = 4.into();
        assert_eq!(t.join().unwrap(), [load]);
    }

    #[test]
    fn a_plan_refuses_a_coresident_expert_pool_as_serve_does() {
        let (link, t) = engine(|_| vec![planned()]);
        let (_, mut config) = model("a");
        config.ram_experts_gib = 40;
        let e = exl3_plan(&config, (0, 0), true, Exl3Card::default(), link).unwrap_err();
        assert!(e.to_string().contains("coresident"), "{e}");
        assert!(t.join().unwrap().is_empty());
    }

    #[test]
    fn only_an_infeasible_plan_reads_as_not_fitting() {
        for (kind, infeasible) in [("infeasible", true), ("request", false), ("fatal", false)] {
            let (link, t) = engine(move |_| error("no", kind));
            let e = exl3_plan(&model("a").1, (0, 0), false, Exl3Card::default(), link).unwrap_err();
            assert_eq!(
                matches!(e, EngineError::Exl3Infeasible(_)),
                infeasible,
                "{e}"
            );
            t.join().unwrap();
        }
    }

    #[test]
    fn a_load_that_does_not_fit_is_told_apart_at_start_and_on_a_request() {
        for (kind, code) in [
            ("infeasible", ErrorCode::PlanInfeasible),
            ("request", ErrorCode::BackendUnavailable),
        ] {
            let refuse = move |m: &Value| match m["op"].as_str() {
                Some("load") => error("too big", kind),
                _ => vec![],
            };
            let (link, t) = engine(refuse);
            let e = spawn(vec![model("a")], None, true, false, link)
                .err()
                .unwrap();
            assert_eq!(e.to_string(), "exl3 engine: too big");
            assert_eq!(
                matches!(e, EngineError::Exl3Infeasible(_)),
                kind == "infeasible"
            );
            t.join().unwrap();
            let (link, t) = engine(refuse);
            let w = start(vec![model("a")], link);
            let (got, message) = failure(&w, ask("a"));
            assert_eq!(got, code);
            assert!(message.contains("too big"), "{message}");
            stop(w);
            t.join().unwrap();
        }
    }

    #[test]
    fn expert_counts_are_current_when_an_answer_is_done() {
        let (link, t) = engine(usual);
        let w = spawn(vec![model("a")], None, true, false, link).unwrap();
        let held = w.health.metrics.lock().unwrap();
        let (events, mut rx) = tokio::sync::mpsc::channel(EVENT_CAPACITY);
        assert!(w.submit(Job {
            req: serde_json::from_value(ask("a")).unwrap(),
            cancel: Arc::default(),
            events,
            reasoning: ReasoningMode::Inline,
            parity: None,
        }));
        std::thread::sleep(Duration::from_millis(200));
        while let Ok(e) = rx.try_recv() {
            assert!(!matches!(e, Event::Done(_)), "done before the counts");
        }
        drop(held);
        assert!(matches!(collect(rx).3, Some(Event::Done(_))));
        assert_eq!(w.health.exl3_experts(), Some([7, 2, 1, 3]));
        stop(w);
        t.join().unwrap();
    }

    /// Asks for room before it answers a load or plan, then echoes golem's error.
    fn fitting(m: &Value) -> Vec<Value> {
        match m["op"].as_str().unwrap() {
            "load" | "plan" => vec![json!({"event": "fit", "available": 86_u64 << 30,
                "lockable": i64::MAX, "experts": 80_u64 << 30, "state": 1_u64 << 30})],
            "fit" => match m["error"].as_str() {
                Some(why) => error(why, "infeasible"),
                None if m.get("pool").is_some() => usual(&json!({"op": "load"})),
                None => vec![],
            },
            _ => usual(m),
        }
    }

    #[test]
    fn a_load_is_given_the_room_golems_rules_leave() {
        let (link, t) = engine(fitting);
        let (name, mut config) = model("a");
        config.ram_experts_gib = 80;
        config.snapshot_ram_bytes = Some(4 << 30);
        let w = start(vec![(name, config)], link);
        finished(&w, ask("a"));
        stop(w);
        let seen = t.join().unwrap();
        assert_eq!(
            seen[1],
            json!({"op": "fit", "pool": 74_u64 << 30, "snapshots": 4_u64 << 30,
                "notes": ["RAM short: expert pool shrunk 80 -> 74 GiB"]})
        );
    }

    #[test]
    fn a_plan_is_given_the_room_or_told_why_not() {
        let (link, t) = engine(|m| match m["op"].as_str().unwrap() {
            "fit" if m["error"].is_null() => vec![planned()],
            _ => fitting(m),
        });
        let (_, mut config) = model("a");
        config.snapshot_ram_bytes = None;
        exl3_plan(&config, (0, 0), false, Exl3Card::default(), link).unwrap();
        assert_eq!(
            t.join().unwrap()[1],
            json!({"op": "fit", "pool": 64_u64 << 30, "snapshots": 2_u64 << 30, "notes": []})
        );
        let (link, t) = engine(fitting);
        config.snapshot_ram_bytes = Some(1);
        let e = exl3_plan(&config, (0, 0), false, Exl3Card::default(), link).unwrap_err();
        assert!(matches!(e, EngineError::Exl3Infeasible(_)), "{e}");
        assert!(e.to_string().contains("below one full conversation"), "{e}");
        assert!(t.join().unwrap()[1]["error"].is_string());
    }

    /// The other end's list is in `tests/test_golem_exl3.py`.
    #[test]
    fn every_setting_reaches_the_engine() {
        let (link, t) = engine(usual);
        let (name, config) = model("a");
        let config = EngineConfig {
            ram_experts_gib: 40,
            device_cache_experts: 22,
            vram_experts_frac: 0.5,
            vram_reserve_bytes: Some(4 << 30),
            cache_type_k: "q8_0".parse().unwrap(),
            cache_type_v: "q4_0".parse().unwrap(),
            prefill_stream: true,
            prefill_ubatch: 0,
            snapshot_ram_bytes: Some(3 << 30),
            parallel: 2,
            engram_dir: Some("/e".into()),
            ..config
        };
        let path = config.model_path.clone();
        let w = start(vec![(name, config)], link);
        let mut body = ask("a");
        for (k, v) in [
            ("max_tokens", json!(9)),
            ("stop", json!(["x"])),
            ("seed", json!(3)),
            ("temperature", json!(0.5)),
            ("top_p", json!(0.25)),
            ("top_k", json!(7)),
            ("frequency_penalty", json!(0.5)),
            ("presence_penalty", json!(0.25)),
        ] {
            body[k] = v;
        }
        finished(&w, body);
        stop(w);
        let seen = t.join().unwrap();
        assert_eq!(
            seen[0],
            json!({"op": "load", "model": "a", "path": path, "engram_dir": "/e", "ctx": 4096,
                "device_cache_experts": 22, "vram_experts_frac": 0.5,
                "vram_reserve": 4_u64 << 30, "cache_types": "q8_0/q4_0", "prefill_ubatch": 2048,
                "parallel": 2, "coresident": false,
                "others": [0, 0], "replicas": {}, "ratios": [], "host": 4_u64 << 30})
        );
        assert_eq!(
            seen[1],
            json!({"op": "generate", "id": 0, "model": "a", "prompt": seen[1]["prompt"], "max_tokens": 9,
                "stop": ["x"], "seed": 3, "temperature": 0.5, "top_p": 0.25, "top_k": 7,
                "frequency_penalty": 0.5, "presence_penalty": 0.25, "tool_grammar": null})
        );
    }

    /// Model `a` with one shard and a manifest naming its folder and a copy of
    /// `copy_len` bytes.
    fn copied(copy_len: usize) -> ((String, EngineConfig), std::path::PathBuf) {
        let (name, mut config) = model("a");
        let copy = config.model_path.join("copy");
        std::fs::create_dir_all(&copy).unwrap();
        std::fs::write(config.model_path.join("m.safetensors"), [0; 8]).unwrap();
        std::fs::write(copy.join("m.safetensors"), vec![0; copy_len]).unwrap();
        let manifest = config.model_path.join("manifest.json");
        let body = json!({"name": "a", "shards": [{"file": "m.safetensors", "bytes": 8,
            "sha256": "0".repeat(64), "replicas": [config.model_path, copy]}]});
        std::fs::write(&manifest, body.to_string()).unwrap();
        config.manifest_path = Some(manifest);
        ((name, config), copy)
    }

    #[test]
    fn the_manifests_copies_reach_the_engine() {
        let (link, t) = engine(usual);
        let (model, copy) = copied(8);
        let path = model.1.model_path.clone();
        let w = start(vec![model], link);
        finished(&w, ask("a"));
        stop(w);
        assert_eq!(
            t.join().unwrap()[0]["replicas"],
            json!({"m.safetensors": [path, copy]})
        );
    }

    /// Model `a` with a second copy of `copy`, split 2:1.
    fn split(tag: &str, copy: &[u8]) -> (String, EngineConfig) {
        let (name, mut config) = model("a");
        let second = config.model_path.join("copy");
        std::fs::create_dir_all(&second).unwrap();
        std::fs::write(config.model_path.join("m.safetensors"), [0; 8]).unwrap();
        std::fs::write(second.join("m.safetensors"), copy).unwrap();
        let at = golem_store::disk::mount_point(&second).unwrap();
        config.read_paths = [("x", config.model_path.clone(), 2), ("y", second, 1)]
            .map(|(a, dir, ratio)| golem_store::ReadCopy {
                alias: format!("{tag}-{a}"),
                at: at.clone(),
                dir,
                ratio,
            })
            .into();
        (name, config)
    }

    #[test]
    fn read_paths_reach_the_engine_with_their_ratios() {
        let (link, t) = engine(usual);
        let model = split("load", &[0; 8]);
        let dirs: Vec<_> = model.1.read_paths.iter().map(|c| c.dir.clone()).collect();
        let w = start(vec![model], link);
        finished(&w, ask("a"));
        stop(w);
        let load = &t.join().unwrap()[0];
        assert_eq!(load["replicas"], json!({"m.safetensors": dirs}));
        assert_eq!(load["ratios"], json!([2, 1]));
    }

    #[test]
    fn a_copy_that_differs_fails_the_load_by_alias() {
        let (link, t) = engine(usual);
        let w = start(vec![split("differs", &[1; 8])], link);
        let (_, message) = failure(&w, ask("a"));
        assert!(message.contains("differs-y"), "{message}");
        stop(w);
        assert!(t.join().unwrap().iter().all(|m| m["op"] != "load"));
    }

    /// As in gguf mode: the manifest's checks apply to every copy, `read_paths`
    /// replaces its list of copies.
    #[test]
    fn a_manifest_beside_read_paths_checks_every_copy() {
        let (_, mut config) = split("checked", &[0; 8]);
        let manifest = config.model_path.join("manifest.json");
        config.manifest_path = Some(manifest.clone());
        let write = |bytes: u64| {
            let text = json!({"name": "m", "repo": "r", "revision": "v", "quant": "q",
                "shards": [{"file": "m.safetensors", "bytes": bytes, "sha256": "0".repeat(64),
                    "replicas": ["/elsewhere"]}]});
            std::fs::write(&manifest, text.to_string()).unwrap();
        };
        write(8);
        let (map, _) = super::replicas(&config).unwrap();
        assert_eq!(map["m.safetensors"].len(), 2);
        write(9);
        let e = super::replicas(&config).unwrap_err().to_string();
        assert!(e.contains("size 8 != manifest 9"), "{e}");
        for c in &config.read_paths {
            std::fs::write(c.dir.join("n.safetensors"), [0; 8]).unwrap();
        }
        write(8);
        let e = super::replicas(&config).unwrap_err().to_string();
        assert!(e.contains("does not list n.safetensors"), "{e}");
    }

    #[test]
    fn full_verify_rehashes_the_model_folder_and_every_copy() {
        let ((_, mut single), _) = copied(8);
        let (_, mut split) = split("full", &[0; 8]);
        split.manifest_path = single.manifest_path.clone();
        for config in [&mut single, &mut split] {
            super::replicas(config).unwrap();
            config.full_verify = true;
            let e = super::replicas(config).unwrap_err().to_string();
            assert!(e.contains("sha256"), "{e}");
        }
    }

    #[test]
    fn bytes_read_are_counted_per_alias() {
        let (link, t) = engine(|m| match m["op"].as_str().unwrap() {
            "generate" => {
                let mut reply = done("stop");
                reply["tiers"]["experts"]["read_bytes"] = json!([20, 10]);
                vec![reply]
            }
            _ => usual(m),
        });
        let w = start(vec![split("count", &[0; 8])], link);
        finished(&w, ask("a"));
        finished(&w, ask("a"));
        let bytes = |a: &str| golem_store::bytes_counter(a).load(Ordering::Relaxed);
        assert_eq!((bytes("count-x"), bytes("count-y")), (20, 10));
        stop(w);
        drop(t.join().unwrap());
    }

    #[test]
    fn coresident_models_cannot_use_read_paths() {
        let (link, _t) = engine(usual);
        let model = split("coresident", &[0; 8]);
        assert_eq!(model.1.ram_experts_gib, 0);
        let Err(e) = spawn(vec![model], None, false, true, link) else {
            panic!("spawned");
        };
        assert!(e.to_string().contains("coresident"), "{e}");
    }

    #[test]
    fn a_copy_of_another_size_fails_the_load() {
        let (link, t) = engine(usual);
        let w = start(vec![copied(7).0], link);
        let (_, message) = failure(&w, ask("a"));
        assert!(message.contains("size mismatch"), "{message}");
        stop(w);
        assert!(t.join().unwrap().iter().all(|m| m["op"] != "load"));
    }

    #[test]
    fn a_manifest_of_other_folders_fails_the_load() {
        let (link, t) = engine(usual);
        let ((name, mut config), _) = copied(8);
        // Another model with shards of the same names and sizes.
        let other = model("b").1.model_path;
        std::fs::write(other.join("m.safetensors"), [0; 8]).unwrap();
        config.model_path = other;
        let w = start(vec![(name, config)], link);
        let (_, message) = failure(&w, ask("a"));
        assert!(
            message.contains("manifest.json") && message.contains("does not list the model folder"),
            "{message}"
        );
        stop(w);
        assert!(t.join().unwrap().iter().all(|m| m["op"] != "load"));
    }

    #[test]
    fn a_model_folder_that_differs_from_the_manifest_fails_the_load() {
        let (link, t) = engine(usual);
        let (model, copy) = copied(8);
        let folder = model.1.model_path.clone();
        let body = json!({"name": "a", "shards": [{"file": "m.safetensors", "bytes": 8,
            "sha256": "0".repeat(64), "sampled_sha256": vec!["0".repeat(64); 16],
            "replicas": [folder, copy]}]});
        std::fs::write(model.1.manifest_path.as_ref().unwrap(), body.to_string()).unwrap();
        let w = start(vec![model], link);
        let (_, message) = failure(&w, ask("a"));
        assert!(message.contains("sampled sha256"), "{message}");
        stop(w);
        assert!(t.join().unwrap().iter().all(|m| m["op"] != "load"));
    }

    #[test]
    fn a_malformed_manifest_fails_the_load_by_name() {
        let (link, t) = engine(usual);
        let (model, _) = copied(8);
        std::fs::write(model.1.manifest_path.as_ref().unwrap(), "{").unwrap();
        let w = start(vec![model], link);
        let (_, message) = failure(&w, ask("a"));
        assert!(
            message.contains("manifest.json") && message.contains("parse"),
            "{message}"
        );
        stop(w);
        assert!(t.join().unwrap().iter().all(|m| m["op"] != "load"));
    }

    /// A prompt with `forever` runs until cancelled, sending `progress` as the
    /// real engine does; other words make that request fail.
    fn busy_engine() -> (UnixStream, std::thread::JoinHandle<Vec<Value>>) {
        let (ours, theirs) = UnixStream::pair().unwrap();
        theirs
            .set_read_timeout(Some(Duration::from_millis(5)))
            .unwrap();
        let t = std::thread::spawn(move || {
            let (mut seen, mut held) = (Vec::new(), Vec::<Value>::new());
            let mut lines = BufReader::new(theirs.try_clone().unwrap());
            let mut line = Vec::new();
            let say = |mut r: Value, id: &Value| {
                if !id.is_null() {
                    r["id"] = id.clone();
                }
                let _ = writeln!(&theirs, "{r}");
            };
            say(json!({"event": "ready"}), &Value::Null);
            loop {
                match lines.read_until(b'\n', &mut line) {
                    Ok(0) => return seen,
                    Ok(_) => {}
                    Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                        for id in &held {
                            say(json!({"event": "progress"}), id);
                        }
                        continue;
                    }
                    Err(_) => return seen,
                }
                let m: Value = serde_json::from_slice(&line).unwrap();
                line.clear();
                let id = m["id"].clone();
                let prompt = m["prompt"].as_str().unwrap_or_default();
                let replies = if m["op"] == "cancel" {
                    held.retain(|h| *h != id);
                    vec![done("cancelled")]
                } else if prompt.contains("forever") {
                    held.push(id.clone());
                    vec![json!({"event": "text", "text": "hmm"})]
                } else if prompt.contains("overflow") {
                    vec![json!({"event": "overflow", "prompt_tokens": 5000, "ctx": 4096})]
                } else if prompt.contains("crowded") {
                    error("no room", "memory")
                } else if prompt.contains("bad") {
                    error("no", "request")
                } else if prompt.contains("die") {
                    error("HIP error", "fatal")
                } else if prompt.contains("disk") {
                    error("short read", "storage")
                } else {
                    usual(&m)
                };
                for r in replies {
                    say(r, &id);
                }
                seen.push(m);
            }
        });
        (ours, t)
    }

    fn two(name: &str) -> (String, EngineConfig) {
        let mut m = model(name);
        m.1.parallel = 2;
        m
    }

    fn said(model: &str, text: &str) -> Value {
        let mut body = ask(model);
        body["messages"][0]["content"] = json!(text);
        body
    }

    fn held(w: &WorkerHandle) -> (Arc<AtomicBool>, tokio::sync::mpsc::Receiver<Event>) {
        let (cancel, mut rx) = send(w, said("a", "forever"));
        assert!(matches!(rx.blocking_recv(), Some(Event::Reasoning(_))));
        (cancel, rx)
    }

    fn cancelled(rx: tokio::sync::mpsc::Receiver<Event>) {
        let end = collect(rx).3;
        assert!(matches!(end, Some(Event::Done(o)) if o.finish == FinishReason::Cancelled));
    }

    #[test]
    fn two_requests_run_and_a_third_waits_for_a_slot() {
        let (link, t) = busy_engine();
        let w = start(vec![two("a")], link);
        let ((c0, rx0), (c1, rx1)) = (held(&w), held(&w));
        let (_, mut third) = send(&w, ask("a"));
        std::thread::sleep(Duration::from_millis(100));
        assert!(third.try_recv().is_err(), "admitted without a free slot");
        c0.store(true, Ordering::SeqCst);
        cancelled(rx0);
        assert!(matches!(collect(third).3, Some(Event::Done(_))));
        c1.store(true, Ordering::SeqCst);
        cancelled(rx1);
        stop(w);
        let ids: Vec<_> = t
            .join()
            .unwrap()
            .iter()
            .filter(|m| m["op"] == "generate")
            .map(|m| m["id"].clone())
            .collect();
        assert_eq!(ids, [json!(0), json!(1), json!(0)]);
    }

    #[test]
    fn a_model_switch_waits_for_every_slot() {
        let (link, t) = busy_engine();
        let w = start(vec![two("a"), two("b")], link);
        let ((c0, rx0), (c1, rx1)) = (held(&w), held(&w));
        let (_, mut other) = send(&w, ask("b"));
        c0.store(true, Ordering::SeqCst);
        cancelled(rx0);
        std::thread::sleep(Duration::from_millis(100));
        assert!(other.try_recv().is_err(), "switched with a request running");
        c1.store(true, Ordering::SeqCst);
        cancelled(rx1);
        assert!(matches!(collect(other).3, Some(Event::Done(_))));
        stop(w);
        let seen = ops(&t.join().unwrap());
        let unload = seen.iter().position(|o| o == "unload a").unwrap();
        assert_eq!(
            seen[..unload]
                .iter()
                .filter(|o| o.starts_with("cancel"))
                .count(),
            2
        );
    }

    #[test]
    fn a_drain_cancels_both_requests() {
        let (link, t) = busy_engine();
        let w = start(vec![two("a")], link);
        let ((_, rx0), (_, rx1)) = (held(&w), held(&w));
        w.health.begin_drain();
        for rx in [rx0, rx1] {
            let end = collect(rx).3;
            assert!(
                matches!(&end, Some(Event::Failed(e)) if e.error.code == ErrorCode::Busy),
                "{end:?}"
            );
        }
        stop(w);
        t.join().unwrap();
    }

    #[test]
    fn a_drain_refuses_a_request_for_another_model() {
        let (link, t) = busy_engine();
        let w = start(vec![two("a"), two("b")], link);
        let (cancel, rx) = held(&w);
        let (_, other) = send(&w, ask("b"));
        w.health.set(ServeState::Draining);
        let end = collect(other).3;
        assert!(
            matches!(&end, Some(Event::Failed(e)) if e.error.code == ErrorCode::Busy),
            "{end:?}"
        );
        cancel.store(true, Ordering::SeqCst);
        cancelled(rx);
        stop(w);
        t.join().unwrap();
    }

    #[test]
    fn one_requests_failure_leaves_the_other_running() {
        let (link, t) = busy_engine();
        let w = start(vec![two("a")], link);
        let (cancel, rx) = held(&w);
        assert_eq!(
            failure(&w, said("a", "overflow")).0,
            ErrorCode::InvalidRequest
        );
        assert_eq!(
            failure(&w, said("a", "bad")).0,
            ErrorCode::BackendUnavailable
        );
        cancel.store(true, Ordering::SeqCst);
        cancelled(rx);
        stop(w);
        t.join().unwrap();
    }

    #[test]
    fn a_fatal_or_storage_error_ends_both_requests() {
        for (word, state) in [("die", ServeState::Fatal), ("disk", ServeState::FatalIo)] {
            let (link, t) = busy_engine();
            let w = start(vec![two("a")], link);
            let (_, rx0) = held(&w);
            let (_, rx1) = send(&w, said("a", word));
            for rx in [rx0, rx1] {
                let end = collect(rx).3;
                match state {
                    // The stream closes without a terminal event.
                    ServeState::Fatal => assert!(end.is_none(), "{end:?}"),
                    _ => assert!(
                        matches!(&end, Some(Event::Failed(e)) if e.error.code == ErrorCode::StorageUnavailable)
                    ),
                }
            }
            assert_eq!(w.health.get(), state);
            stop(w);
            t.join().unwrap();
        }
    }

    #[test]
    fn shortages_beside_a_running_answer_are_not_fatal() {
        let (link, t) = busy_engine();
        let w = start(vec![two("a")], link);
        let (cancel, rx) = held(&w);
        for text in ["crowded 1", "crowded 2", "crowded 3"] {
            assert_eq!(
                failure(&w, said("a", text)).0,
                ErrorCode::BackendUnavailable
            );
        }
        assert_eq!(w.health.get(), ServeState::Healthy);
        cancel.store(true, Ordering::SeqCst);
        cancelled(rx);
        stop(w);
        t.join().unwrap();
    }

    #[test]
    fn a_request_reports_the_engines_counters() {
        let (link, t) = engine(usual);
        let w = start(vec![model("a")], link);
        finished(&w, ask("a"));
        until("published", || {
            w.health.metrics.lock().unwrap().exl3_experts == Some([7, 2, 1, 3])
        });
        let m = *w.health.metrics.lock().unwrap();
        assert_eq!((m.ram_fill, m.vram_fill()), (Some(0.5), Some(0.75)));
        assert_eq!(w.health.snapshot().device_cache_skip_ratio, Some(0.7));
        stop(w);
        t.join().unwrap();
    }

    #[test]
    fn expert_counts_survive_switches_and_idle_unloads() {
        let (link, t) = engine(usual);
        let idle = Some(Duration::from_millis(300));
        let w = spawn(vec![model("a"), model("b")], idle, true, false, link).unwrap();
        for m in ["a", "b", "a"] {
            finished(&w, ask(m));
        }
        let all = || w.health.metrics.lock().unwrap().exl3_experts == Some([21, 6, 3, 9]);
        until("published", all);
        until("idle", || w.health.get() == ServeState::Idle);
        assert!(all());
        stop(w);
        t.join().unwrap();
    }

    #[test]
    fn no_needed_experts_is_no_ratio() {
        let (link, t) = engine(|m| {
            let mut r = usual(m);
            if m["op"] == "generate" {
                r.last_mut().unwrap()["tiers"]["experts"]["needed"] = json!(0);
            }
            r
        });
        let w = start(vec![model("a")], link);
        finished(&w, ask("a"));
        until("published", || {
            w.health.metrics.lock().unwrap().exl3_experts == Some([7, 2, 0, 3])
        });
        assert_eq!(w.health.snapshot().device_cache_skip_ratio, None);
        stop(w);
        t.join().unwrap();
    }

    #[test]
    fn locked_ram_covers_every_resident_model() {
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let (link, t) = engine(move |m| {
            if m["op"] == "load" && m["model"] == "b" {
                wait.recv().unwrap();
            }
            usual(m)
        });
        let w = spawn(vec![model("a"), model("b")], None, false, true, link).unwrap();
        let locked = || w.health.metrics.lock().unwrap().locked_ram_bytes;
        finished(&w, ask("a"));
        let (_, rx) = send(&w, ask("b"));
        until("loading", || w.health.get() == ServeState::Loading);
        let during = locked();
        go.send(()).unwrap();
        assert_eq!(during, 4096);
        assert!(matches!(collect(rx).3, Some(Event::Done(_))));
        until("both", || locked() == 8192);
        stop(w);
        t.join().unwrap();
    }

    #[test]
    fn a_failed_load_leaves_no_locked_ram_behind() {
        let (link, t) = engine(|m| {
            if m["op"] == "load" && m["model"] == "b" {
                return error("no room", "memory");
            }
            usual(m)
        });
        let w = spawn(vec![model("a"), model("b")], None, false, true, link).unwrap();
        finished(&w, ask("a"));
        failure(&w, ask("b"));
        assert_eq!(w.health.metrics.lock().unwrap().locked_ram_bytes, 0);
        stop(w);
        t.join().unwrap();
    }

    type Calls = Vec<Option<(u64, u64)>>;

    #[test]
    fn a_load_reserves_the_card_and_then_what_it_uses() {
        let calls = Arc::new(std::sync::Mutex::new(Calls::new()));
        let seen = calls.clone();
        let reserve: Reserve = Box::new(move |used| {
            seen.lock().unwrap().push(used);
            (5, 6)
        });
        let (link, t) = engine(|m| match m["model"].as_str() {
            Some("c") => error("no room", "memory"),
            _ => usual(m),
        });
        let models = vec![model("c"), model("a"), model("b")];
        let w = spawn_exl3_worker(models, None, false, false, false, link, || {}, reserve).unwrap();
        failure(&w, ask("c"));
        assert_eq!(*calls.lock().unwrap(), [None]);
        for m in ["a", "b"] {
            finished(&w, ask(m));
        }
        let used = Some((1234, 99));
        assert_eq!(calls.lock().unwrap()[1..], [None, used, None, used]);
        failure(&w, ask("c"));
        assert_eq!(calls.lock().unwrap()[5..], [None, used]);
        stop(w);
        for m in t.join().unwrap().iter().filter(|m| m["op"] == "load") {
            assert_eq!(m["others"], json!([5, 6]));
        }
    }

    #[test]
    fn tool_calls_work_although_the_folders_template_cannot_render_them() {
        let (link, t) = engine(usual);
        let w = start(vec![model("a")], link);
        for choice in [json!("auto"), json!("required")] {
            let (_, text, calls, end) = collect(send(&w, with_tools(choice)).1);
            assert_eq!((text.as_str(), calls.len()), ("", 1), "{end:?}");
            assert_eq!(calls[0].function.name.as_deref(), Some("get_weather"));
            assert!(
                matches!(end, Some(Event::Done(o)) if o.finish == FinishReason::ToolCalls),
                "{end:?}"
            );
        }
        let mut follow_up = with_tools(json!("auto"));
        follow_up["messages"] = json!([
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
            {"role": "tool", "tool_call_id": "c", "content": "rainy"}
        ]);
        finished(&w, follow_up);
        stop(w);
        let seen = t.join().unwrap();
        let tools = |i: usize, k: &str| seen[i]["tool_grammar"][k].as_str().unwrap().to_owned();
        assert_eq!(
            (tools(1, "trigger").trim(), tools(2, "trigger").as_str()),
            ("<tool_call>", "")
        );
        assert!(tools(2, "prefix").contains("<|assistant|>"));
        assert!(tools(1, "grammar").contains("root ::="));
        assert!(seen[3]["prompt"].as_str().unwrap().contains("rainy"));
    }

    #[test]
    fn another_model_unloads_the_first() {
        let (link, t) = engine(usual);
        let w = start(vec![model("a"), model("b")], link);
        for m in ["a", "b", "b"] {
            finished(&w, ask(m));
        }
        stop(w);
        assert_eq!(
            ops(&t.join().unwrap()),
            [
                "load a",
                "generate a",
                "unload a",
                "load b",
                "generate b",
                "generate b"
            ]
        );
    }

    #[test]
    fn a_cancelled_request_is_cancelled_once() {
        let (link, t) = engine(|m| match m["op"].as_str().unwrap() {
            "generate" if m["prompt"].as_str().unwrap().contains("forever") => {
                vec![json!({"event": "text", "text": "hmm"})]
            }
            "cancel" => vec![done("cancelled")],
            _ => usual(m),
        });
        let w = start(vec![model("a")], link);
        let mut body = ask("a");
        body["messages"][0]["content"] = json!("forever");
        let (cancel, mut rx) = send(&w, body);
        assert!(matches!(rx.blocking_recv(), Some(Event::Reasoning(_))));
        cancel.store(true, Ordering::SeqCst);
        let end = collect(rx).3;
        assert!(
            matches!(end, Some(Event::Done(o)) if o.finish == FinishReason::Cancelled),
            "{end:?}"
        );
        finished(&w, ask("a"));
        stop(w);
        let seen = t.join().unwrap();
        assert_eq!(seen.iter().filter(|m| m["op"] == "cancel").count(), 1);
    }

    #[test]
    fn errors_answer_their_request_and_the_server_stays_up() {
        let (link, t) = engine(|m| match m["op"].as_str().unwrap() {
            "load" if m["model"] == "broken" => error("AssertionError: no", "request"),
            "generate" if m["max_tokens"] == 7 => {
                vec![json!({"event": "overflow", "prompt_tokens": 5000, "ctx": 4096})]
            }
            "generate" if m["max_tokens"] == 8 => error("OutOfMemoryError: no", "memory"),
            "generate" if m["max_tokens"] == 9 => error("tool calls: no", "invalid"),
            "generate" if m["max_tokens"] == 10 => error("OSError: disk full", "request"),
            _ => usual(m),
        });
        let bare = folder("bare", json!({}), "");
        std::fs::remove_file(bare.1.model_path.join("chat_template.jinja")).unwrap();
        let bos = folder("bos", json!({}), "{{ bos_token }}");
        let w = start(vec![model("broken"), bare, bos, model("a")], link);
        for (m, why) in [
            ("broken", "AssertionError: no"),
            ("bare", "chat_template.jinja"),
            ("bos", "bos_token"),
        ] {
            let (code, message) = failure(&w, ask(m));
            assert_eq!(code, ErrorCode::BackendUnavailable);
            assert!(message.contains(why), "{message}");
            until("idle", || w.health.get() == ServeState::Idle);
        }
        for (max_tokens, code) in [
            (7, ErrorCode::InvalidRequest),
            (8, ErrorCode::BackendUnavailable),
            (9, ErrorCode::InvalidRequest),
            (10, ErrorCode::BackendUnavailable),
        ] {
            let mut body = ask("a");
            body["max_tokens"] = json!(max_tokens);
            assert_eq!(failure(&w, body).0, code);
        }
        finished(&w, ask("a"));
        stop(w);
        t.join().unwrap();
    }

    #[test]
    fn a_fatal_error_ends_the_worker() {
        let (link, t) = engine(|m| match m["op"].as_str().unwrap() {
            "generate" => error("RuntimeError: HIP error", "fatal"),
            _ => usual(m),
        });
        let w = start(vec![model("a")], link);
        // As for GGUF: the stream closes without a terminal event.
        assert!(collect(send(&w, ask("a")).1).3.is_none());
        assert_eq!(w.health.get(), ServeState::Fatal);
        stop(w);
        t.join().unwrap();
    }

    #[test]
    fn a_card_that_dies_during_a_load_is_fatal() {
        let (link, t) = engine(|_| error("RuntimeError: HIP error", "fatal"));
        let w = start(vec![model("a")], link);
        for _ in 0..2 {
            assert_eq!(failure(&w, ask("a")).0, ErrorCode::BackendUnavailable);
            assert_eq!(w.health.get(), ServeState::Fatal);
        }
        stop(w);
        assert_eq!(ops(&t.join().unwrap()), ["load a"]);
    }

    #[test]
    fn a_card_that_dies_beside_a_resident_model_is_not_retried() {
        let (link, t) = engine(|m| match m["op"].as_str().unwrap() {
            "load" if m["model"] == "b" => error("RuntimeError: HIP error", "fatal"),
            _ => usual(m),
        });
        let w = spawn(vec![model("a"), model("b")], None, false, true, link).unwrap();
        finished(&w, ask("a"));
        assert!(failure(&w, ask("b")).1.contains("HIP error"));
        assert_eq!(w.health.get(), ServeState::Fatal);
        stop(w);
        assert_eq!(ops(&t.join().unwrap()), ["load a", "generate a", "load b"]);
    }

    #[test]
    fn a_lost_disk_is_fatal_io_and_the_server_keeps_answering() {
        let (link, t) = engine(|m| match m["op"].as_str().unwrap() {
            "generate" => error("OSError: expert 7: short read", "storage"),
            _ => usual(m),
        });
        let w = start(vec![model("a")], link);
        for _ in 0..2 {
            assert_eq!(failure(&w, ask("a")).0, ErrorCode::StorageUnavailable);
            assert_eq!(w.health.get(), ServeState::FatalIo);
        }
        until("not pending", || !w.health.pending());
        stop(w);
        assert_eq!(ops(&t.join().unwrap()), ["load a", "generate a"]);
    }

    #[test]
    fn three_different_prompts_out_of_memory_in_a_row_are_fatal() {
        let (link, t) = engine(|m| match m["op"].as_str().unwrap() {
            "generate" if m["max_tokens"] == 8 => error("OutOfMemoryError: no", "memory"),
            _ => usual(m),
        });
        let w = start(vec![model("a")], link);
        let big = |text: &str| {
            let mut body = ask("a");
            body["max_tokens"] = json!(8);
            body["messages"][0]["content"] = json!(text);
            body
        };
        for text in ["1", "2", "2", "2"] {
            failure(&w, big(text));
        }
        finished(&w, ask("a"));
        for text in ["1", "2"] {
            failure(&w, big(text));
        }
        assert_eq!(w.health.get(), ServeState::Healthy);
        assert!(collect(send(&w, big("3")).1).3.is_none());
        assert_eq!(w.health.get(), ServeState::Fatal);
        stop(w);
        t.join().unwrap();
    }

    #[test]
    fn a_lost_engine_is_fatal_and_leaves_nothing_pending() {
        let (link, theirs) = UnixStream::pair().unwrap();
        writeln!(&theirs, "{}", json!({"event": "ready"})).unwrap();
        drop(theirs);
        let w = start(vec![model("a")], link);
        assert_eq!(failure(&w, ask("a")).0, ErrorCode::BackendUnavailable);
        assert_eq!(w.health.get(), ServeState::Fatal);
        until("not pending", || !w.health.pending());
        stop(w);
    }

    #[test]
    fn an_engine_that_does_not_start_is_a_startup_error() {
        let (link, theirs) = UnixStream::pair().unwrap();
        drop(theirs);
        let e = spawn(vec![model("a")], None, false, false, link)
            .err()
            .unwrap();
        assert!(e.to_string().contains("did not start"), "{e}");
    }

    #[test]
    fn deepseek_v41_gets_a_template_that_parses() {
        const DEEPSEEK41: &str =
            include_str!("../../../golem-model/templates/deepseek-v4.1-flash-1214.jinja");
        let (_, config) = folder(
            "ds41",
            json!({"model_type": "deepseek_v41"}),
            "{{ a ** b }}",
        );
        assert_eq!(template(&config.model_path).unwrap().src, DEEPSEEK41);
    }

    #[test]
    fn templates_get_the_folders_special_tokens() {
        let (_, c) = folder(
            "tok",
            json!({"model_type": "other"}),
            "{{ bos_token }}x{{ eos_token }}",
        );
        std::fs::write(
            c.model_path.join("tokenizer_config.json"),
            r#"{"bos_token": {"content": "<s>"}, "eos_token": "</s>", "add_bos_token": true}"#,
        )
        .unwrap();
        let t = template(&c.model_path).unwrap();
        assert_eq!(
            (t.bos.as_str(), t.eos.as_str(), t.add_bos),
            ("<s>", "</s>", true)
        );
    }

    #[test]
    fn a_template_whose_token_the_folder_lacks_is_refused() {
        let (_, c) = folder("no-eos", json!({"model_type": "other"}), "{{ eos_token }}");
        let e = template(&c.model_path).err().unwrap();
        assert!(e.contains("eos_token"), "{e}");
    }

    #[test]
    fn prompts_carry_the_folders_special_tokens() {
        let with_tokens = |name: &str, template: &str, add_bos: bool| {
            let m = folder(name, json!({"model_type": "other"}), template);
            let config = json!({"bos_token": "<s>", "eos_token": "</s>", "add_bos_token": add_bos});
            std::fs::write(
                m.1.model_path.join("tokenizer_config.json"),
                config.to_string(),
            )
            .unwrap();
            m
        };
        let (link, t) = engine(usual);
        let w = start(
            vec![
                with_tokens("named", "{{ bos_token }}x{{ eos_token }}", false),
                with_tokens("added", "x", true),
                with_tokens("both", "{{ bos_token }}x", true),
            ],
            link,
        );
        for m in ["named", "added", "both"] {
            finished(&w, ask(m));
        }
        stop(w);
        let seen = t.join().unwrap();
        let prompts: Vec<_> = seen
            .iter()
            .filter(|m| m["op"] == "generate")
            .map(|m| m["prompt"].as_str().unwrap())
            .collect();
        assert_eq!(prompts, ["<s>x</s>", "<s>x", "<s>x"]);
    }

    #[test]
    fn idle_models_are_unloaded() {
        let (link, t) = engine(usual);
        let idle = Some(Duration::from_millis(50));
        let w = spawn(vec![model("a")], idle, true, false, link).unwrap();
        finished(&w, ask("a"));
        until("idle", || w.health.get() == ServeState::Idle);
        stop(w);
        assert_eq!(
            ops(&t.join().unwrap()),
            ["load a", "generate a", "unload a"]
        );
    }

    #[test]
    fn a_top_level_model_loads_at_start_and_its_failure_is_returned() {
        let (link, t) = engine(usual);
        let w = spawn(vec![model("a"), model("b")], None, true, false, link).unwrap();
        assert_eq!(
            (w.health.get(), w.health.loaded()),
            (ServeState::Healthy, Some(0))
        );
        stop(w);
        assert_eq!(t.join().unwrap().len(), 1);
        let (link, t) = engine(|_| error("no room", "memory"));
        let e = spawn(vec![model("a")], None, true, false, link)
            .err()
            .unwrap();
        assert!(e.to_string().contains("no room"), "{e}");
        t.join().unwrap();
    }

    #[test]
    fn coresident_models_stay_loaded_and_make_room_when_a_load_fails() {
        let loaded = AtomicUsize::new(0);
        // `c` loads only on an empty card.
        let (link, t) = engine(move |m| {
            match m["op"].as_str().unwrap() {
                "load" if m["model"] == "c" && loaded.load(Ordering::SeqCst) > 0 => {
                    return error("no room", "memory");
                }
                "load" => loaded.fetch_add(1, Ordering::SeqCst),
                "unload" => loaded.fetch_sub(1, Ordering::SeqCst),
                _ => 0,
            };
            usual(m)
        });
        let models = vec![model("a"), model("b"), model("c")];
        let w = spawn(models, None, false, true, link).unwrap();
        for (i, m) in [(0, "a"), (1, "b"), (0, "a"), (2, "c")] {
            finished(&w, ask(m));
            assert_eq!(w.health.loaded(), Some(i));
        }
        stop(w);
        assert_eq!(
            ops(&t.join().unwrap()),
            [
                "load a",
                "generate a",
                "load b",
                "generate b",
                "generate a",
                "load c",
                "unload a",
                "unload b",
                "load c",
                "generate c"
            ]
        );
        let (link, _theirs) = UnixStream::pair().unwrap();
        let mut a = model("a");
        a.1.ram_experts_gib = 1;
        assert!(spawn(vec![a], None, false, true, link).is_err());
    }

    #[test]
    fn the_worker_outlives_the_engines_cleanup() {
        let freed = Arc::new(AtomicBool::new(false));
        let (link, t) = engine(usual);
        let f = freed.clone();
        let on_exit = move || {
            // The socket is closed by now, or this would never return.
            t.join().unwrap();
            std::thread::sleep(Duration::from_millis(50));
            f.store(true, Ordering::SeqCst);
        };
        let w = spawn_exl3_worker(
            vec![model("a")],
            None,
            false,
            false,
            false,
            link,
            on_exit,
            Box::new(|_| (0, 0)),
        );
        let w = w.unwrap();
        finished(&w, ask("a"));
        stop(w);
        assert!(freed.load(Ordering::SeqCst));
    }

    #[test]
    fn qwen4_folders_use_golems_template() {
        let (link, t) = engine(usual);
        let q = folder("q", json!({"model_type": "qwen4_moe"}), "unused");
        let w = start(vec![q], link);
        finished(&w, ask("q"));
        stop(w);
        let prompt = t.join().unwrap()[1]["prompt"].as_str().unwrap().to_owned();
        assert!(prompt.contains("<|im_start|>user\nweather?"), "{prompt}");
    }
}
