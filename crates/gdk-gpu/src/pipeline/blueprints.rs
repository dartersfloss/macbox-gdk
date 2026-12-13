//! Clean-room, title-agnostic PSO blueprint recorder and offline store.
//!
//! Records standard D3D12 pipeline state creation inputs (shader container
//! bytes keyed by BLAKE3 + serialized [`GraphicsState`]) into append-only
//! pack files under `<pipeline_cache>/blueprints/` so `gdk-run prebuild` can
//! translate shaders and compile Metal binary archive shards completely
//! outside the title process.

use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::GraphicsState;

const SUBDIR: &str = "blueprints";
const CONTAINERS_PACK: &str = "containers.pack";
const CONTAINERS_IDX: &str = "containers.idx";
const BLUEPRINTS_PACK: &str = "blueprints.pack";

const CONTAINER_MAGIC: &[u8; 4] = b"MBSC";
const BLUEPRINT_MAGIC: &[u8; 4] = b"MBPB";
const CONTAINER_HEADER_LEN: usize = 4 + 1 + 4 + 32;
const CONTAINER_IDX_ENTRY_LEN: usize = 32 + 8 + 4;
const BLUEPRINT_HEADER_LEN: usize = 4 + 4;
const BLUEPRINT_VERSION: u8 = 1;

const MAX_CONTAINER_BYTES: usize = 64 << 20;
const MAX_BLUEPRINT_BYTES: usize = 1 << 20;
const CHANNEL_CAPACITY: usize = 4096;

fn stage_to_id(stage: &str) -> Option<u8> {
    match stage {
        "compute" => Some(0),
        "vertex" => Some(1),
        "pixel" => Some(2),
        "domain" => Some(3),
        "hull" => Some(4),
        "geometry" => Some(5),
        "amplification" => Some(6),
        "mesh" => Some(7),
        _ => None,
    }
}

fn id_to_stage(id: u8) -> Option<&'static str> {
    match id {
        0 => Some("compute"),
        1 => Some("vertex"),
        2 => Some("pixel"),
        3 => Some("domain"),
        4 => Some("hull"),
        5 => Some("geometry"),
        6 => Some("amplification"),
        7 => Some("mesh"),
        _ => None,
    }
}

/// Encodes a compute blueprint payload.
pub fn encode_compute_payload(hash: [u8; 32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(3 + 33);
    out.push(BLUEPRINT_VERSION);
    out.push(0); // compute
    out.push(1); // stage_count
    out.push(0); // compute stage_id
    out.extend_from_slice(&hash);
    out
}

/// Encodes a graphics blueprint payload from `(stage, full_hash)` pairs and
/// serialized [`GraphicsState`] bytes.
pub fn encode_graphics_payload(
    stages: &[(&str, [u8; 32])],
    state_bytes: &[u8],
) -> Option<Vec<u8>> {
    if stages.is_empty() || stages.len() > 8 {
        return None;
    }
    let mut out = Vec::with_capacity(3 + stages.len() * 33 + state_bytes.len());
    out.push(BLUEPRINT_VERSION);
    out.push(1); // graphics
    out.push(stages.len() as u8);
    for &(stage, hash) in stages {
        out.push(stage_to_id(stage)?);
        out.extend_from_slice(&hash);
    }
    out.extend_from_slice(state_bytes);
    Some(out)
}

/// One decoded PSO blueprint entry from `blueprints.pack`.
#[derive(Clone, Debug)]
pub struct BlueprintRecord {
    pub compute: bool,
    pub stages: Vec<(&'static str, [u8; 32])>,
    pub graphics_bytes: Option<Vec<u8>>,
}

fn decode_blueprint_payload(payload: &[u8]) -> Option<BlueprintRecord> {
    if payload.len() < 3 || payload[0] != BLUEPRINT_VERSION {
        return None;
    }
    let kind = payload[1];
    let stage_count = payload[2] as usize;
    if stage_count == 0 || stage_count > 8 {
        return None;
    }
    let mut at = 3usize;
    let mut stages = Vec::with_capacity(stage_count);
    for _ in 0..stage_count {
        let stage = id_to_stage(*payload.get(at)?)?;
        at += 1;
        let hash: [u8; 32] = payload.get(at..at + 32)?.try_into().ok()?;
        at += 32;
        stages.push((stage, hash));
    }
    match kind {
        0 => {
            if at != payload.len() || stages.len() != 1 || stages[0].0 != "compute" {
                return None;
            }
            Some(BlueprintRecord {
                compute: true,
                stages,
                graphics_bytes: None,
            })
        }
        1 => {
            let state_bytes = payload.get(at..)?.to_vec();
            if state_bytes.is_empty() {
                return None;
            }
            Some(BlueprintRecord {
                compute: false,
                stages,
                graphics_bytes: Some(state_bytes),
            })
        }
        _ => None,
    }
}

/// Scans `containers.pack` sequentially (seeking over payloads) and returns
/// `(index, valid_eof_offset)`. Stops cleanly at the first truncated or
/// malformed record.
fn scan_containers_pack(pack_path: &Path) -> io::Result<(HashMap<[u8; 32], (u64, u32)>, u64)> {
    let mut map = HashMap::new();
    let mut file = match File::open(pack_path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok((map, 0)),
        Err(e) => return Err(e),
    };
    let file_len = file.metadata()?.len();
    let mut offset = 0u64;
    let mut hdr = [0u8; CONTAINER_HEADER_LEN];
    while offset + (CONTAINER_HEADER_LEN as u64) <= file_len {
        file.seek(SeekFrom::Start(offset))?;
        if file.read_exact(&mut hdr).is_err() {
            break;
        }
        if &hdr[0..4] != CONTAINER_MAGIC || hdr[4] != 0 {
            break;
        }
        let len = u32::from_le_bytes(hdr[5..9].try_into().expect("4"));
        if len == 0 || (len as usize) > MAX_CONTAINER_BYTES {
            break;
        }
        let payload_offset = offset + (CONTAINER_HEADER_LEN as u64);
        let Some(next_offset) = payload_offset.checked_add(u64::from(len)) else {
            break;
        };
        if next_offset > file_len {
            break;
        }
        let hash: [u8; 32] = hdr[9..41].try_into().expect("32");
        map.entry(hash).or_insert((payload_offset, len));
        offset = next_offset;
    }
    Ok((map, offset))
}

/// Loads `containers.idx` if it exists, is structurally valid, and covers
/// `pack_len` without out-of-bounds offsets.
fn load_containers_idx(
    idx_path: &Path,
    pack_len: u64,
) -> Option<HashMap<[u8; 32], (u64, u32)>> {
    let bytes = std::fs::read(idx_path).ok()?;
    if bytes.len() % CONTAINER_IDX_ENTRY_LEN != 0 {
        return None;
    }
    let count = bytes.len() / CONTAINER_IDX_ENTRY_LEN;
    let mut map = HashMap::with_capacity(count);
    let mut max_end = 0u64;
    for chunk in bytes.chunks_exact(CONTAINER_IDX_ENTRY_LEN) {
        let hash: [u8; 32] = chunk[0..32].try_into().ok()?;
        let payload_offset = u64::from_le_bytes(chunk[32..40].try_into().ok()?);
        let len = u32::from_le_bytes(chunk[40..44].try_into().ok()?);
        if len == 0 || (len as usize) > MAX_CONTAINER_BYTES {
            return None;
        }
        let end = payload_offset.checked_add(u64::from(len))?;
        if end > pack_len {
            return None;
        }
        max_end = max_end.max(end);
        map.entry(hash).or_insert((payload_offset, len));
    }
    if pack_len > 0 && max_end < pack_len {
        // Index lags behind pack EOF (e.g., crash between pack and idx write);
        // fall back to scanning `containers.pack`.
        return None;
    }
    Some(map)
}

/// Scans `blueprints.pack` and returns `(records, known_ids, valid_eof_offset)`.
fn scan_blueprints_pack(
    bp_path: &Path,
) -> io::Result<(Vec<BlueprintRecord>, HashSet<[u8; 32]>, u64)> {
    let mut records = Vec::new();
    let mut seen = HashSet::new();
    let file = match File::open(bp_path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok((records, seen, 0)),
        Err(e) => return Err(e),
    };
    let file_len = file.metadata()?.len();
    let mut reader = BufReader::with_capacity(128 << 10, file);
    let mut offset = 0u64;
    let mut hdr = [0u8; BLUEPRINT_HEADER_LEN];
    while offset + (BLUEPRINT_HEADER_LEN as u64) <= file_len {
        if reader.read_exact(&mut hdr).is_err() {
            break;
        }
        if &hdr[0..4] != BLUEPRINT_MAGIC {
            break;
        }
        let len = u32::from_le_bytes(hdr[4..8].try_into().expect("4")) as usize;
        if len == 0 || len > MAX_BLUEPRINT_BYTES {
            break;
        }
        let Some(next_offset) = offset
            .checked_add(BLUEPRINT_HEADER_LEN as u64)
            .and_then(|o| o.checked_add(len as u64))
        else {
            break;
        };
        if next_offset > file_len {
            break;
        }
        let mut payload = vec![0u8; len];
        if reader.read_exact(&mut payload).is_err() {
            break;
        }
        offset = next_offset;
        let id = *blake3::hash(&payload).as_bytes();
        if !seen.insert(id) {
            continue;
        }
        if let Some(rec) = decode_blueprint_payload(&payload) {
            records.push(rec);
        }
    }
    Ok((records, seen, offset))
}

/// Read-only handle over captured PSO blueprints and shader containers.
pub struct BlueprintStore {
    dir: PathBuf,
    pack_path: PathBuf,
    containers: HashMap<[u8; 32], (u64, u32)>,
    blueprints: Vec<BlueprintRecord>,
}

impl BlueprintStore {
    /// Opens `<pipeline_cache_dir>/blueprints/`. Returns an empty store if the
    /// directory does not exist yet.
    pub fn open(pipeline_cache_dir: &Path) -> io::Result<Self> {
        let dir = pipeline_cache_dir.join(SUBDIR);
        let pack_path = dir.join(CONTAINERS_PACK);
        if !dir.is_dir() {
            return Ok(Self {
                dir,
                pack_path,
                containers: HashMap::new(),
                blueprints: Vec::new(),
            });
        }
        let pack_len = std::fs::metadata(&pack_path).map_or(0, |m| m.len());
        let containers = load_containers_idx(&dir.join(CONTAINERS_IDX), pack_len)
            .unwrap_or_else(|| scan_containers_pack(&pack_path).map(|(m, _)| m).unwrap_or_default());
        let (blueprints, _, _) = scan_blueprints_pack(&dir.join(BLUEPRINTS_PACK))?;
        Ok(Self {
            dir,
            pack_path,
            containers,
            blueprints,
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn blueprints(&self) -> &[BlueprintRecord] {
        &self.blueprints
    }

    pub fn containers_len(&self) -> usize {
        self.containers.len()
    }

    pub fn container_len(&self, hash: &[u8; 32]) -> Option<u32> {
        self.containers.get(hash).map(|&(_, len)| len)
    }

    pub fn container_loc(&self, hash: &[u8; 32]) -> Option<(u64, u32)> {
        self.containers.get(hash).copied()
    }

    /// Opens `containers.pack` read-only for parallel per-worker container reads.
    pub fn open_pack(&self) -> io::Result<File> {
        File::open(&self.pack_path)
    }

    /// Reads and BLAKE3-verifies one container payload from an open
    /// `containers.pack` handle.
    pub fn read_container(
        file: &mut File,
        loc: (u64, u32),
        expected_hash: &[u8; 32],
    ) -> Option<Vec<u8>> {
        let (offset, len) = loc;
        if len == 0 || (len as usize) > MAX_CONTAINER_BYTES {
            return None;
        }
        file.seek(SeekFrom::Start(offset)).ok()?;
        let mut buf = vec![0u8; len as usize];
        file.read_exact(&mut buf).ok()?;
        if blake3::hash(&buf).as_bytes() != expected_hash {
            return None;
        }
        Some(buf)
    }
}

/// Append-only crash-safe writer for `<pipeline_cache_dir>/blueprints/`.
pub struct BlueprintWriter {
    pack_writer: BufWriter<File>,
    idx_writer: BufWriter<File>,
    bp_writer: BufWriter<File>,
    pack_offset: u64,
    known_containers: HashSet<[u8; 32]>,
    known_blueprints: HashSet<[u8; 32]>,
    dirty: bool,
}

impl BlueprintWriter {
    /// Opens or creates `<pipeline_cache_dir>/blueprints/`, recovering and
    /// truncating any trailing torn records from prior crashes.
    pub fn open(pipeline_cache_dir: &Path) -> io::Result<Self> {
        let dir = pipeline_cache_dir.join(SUBDIR);
        gdk_core::ensure_outside_repo(&dir)
            .map_err(|e| io::Error::new(io::ErrorKind::PermissionDenied, e.to_string()))?;
        crate::make_dir(&dir)?;

        let pack_path = dir.join(CONTAINERS_PACK);
        let idx_path = dir.join(CONTAINERS_IDX);
        let bp_path = dir.join(BLUEPRINTS_PACK);

        let (existing_containers, pack_valid_end) = scan_containers_pack(&pack_path)?;
        let mut pack_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&pack_path)?;
        if pack_file.metadata()?.len() != pack_valid_end {
            pack_file.set_len(pack_valid_end)?;
        }
        pack_file.seek(SeekFrom::Start(pack_valid_end))?;

        // Rewrite `containers.idx` if it was missing or out of sync with `containers.pack`.
        let idx_ok = load_containers_idx(&idx_path, pack_valid_end)
            .is_some_and(|m| m.len() == existing_containers.len());
        let idx_file = if idx_ok {
            OpenOptions::new().create(true).append(true).open(&idx_path)?
        } else {
            let mut f = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&idx_path)?;
            {
                let mut w = BufWriter::with_capacity(64 << 10, &mut f);
                for (&hash, &(off, len)) in &existing_containers {
                    w.write_all(&hash)?;
                    w.write_all(&off.to_le_bytes())?;
                    w.write_all(&len.to_le_bytes())?;
                }
                w.flush()?;
            }
            f
        };

        let (_, known_blueprints, bp_valid_end) = scan_blueprints_pack(&bp_path)?;
        let mut bp_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&bp_path)?;
        if bp_file.metadata()?.len() != bp_valid_end {
            bp_file.set_len(bp_valid_end)?;
        }
        bp_file.seek(SeekFrom::Start(bp_valid_end))?;

        let known_containers = existing_containers.into_keys().collect();
        Ok(Self {
            pack_writer: BufWriter::with_capacity(256 << 10, pack_file),
            idx_writer: BufWriter::with_capacity(64 << 10, idx_file),
            bp_writer: BufWriter::with_capacity(128 << 10, bp_file),
            pack_offset: pack_valid_end,
            known_containers,
            known_blueprints,
            dirty: false,
        })
    }

    /// Appends one shader container if `hash` is not already stored.
    pub fn write_container(&mut self, hash: [u8; 32], bytes: &[u8]) -> io::Result<bool> {
        if bytes.is_empty() || bytes.len() > MAX_CONTAINER_BYTES {
            return Ok(false);
        }
        if !self.known_containers.insert(hash) {
            return Ok(false);
        }
        let len = bytes.len() as u32;
        self.pack_writer.write_all(CONTAINER_MAGIC)?;
        self.pack_writer.write_all(&[0u8])?;
        self.pack_writer.write_all(&len.to_le_bytes())?;
        self.pack_writer.write_all(&hash)?;
        let payload_offset = self.pack_offset + (CONTAINER_HEADER_LEN as u64);
        self.pack_writer.write_all(bytes)?;
        self.pack_offset = payload_offset + u64::from(len);

        self.idx_writer.write_all(&hash)?;
        self.idx_writer.write_all(&payload_offset.to_le_bytes())?;
        self.idx_writer.write_all(&len.to_le_bytes())?;
        self.dirty = true;
        Ok(true)
    }

    /// Appends one blueprint payload if `id` (`blake3::hash(payload)`) is new.
    pub fn write_blueprint(&mut self, id: [u8; 32], payload: &[u8]) -> io::Result<bool> {
        if payload.is_empty() || payload.len() > MAX_BLUEPRINT_BYTES {
            return Ok(false);
        }
        if !self.known_blueprints.insert(id) {
            return Ok(false);
        }
        let len = payload.len() as u32;
        self.bp_writer.write_all(BLUEPRINT_MAGIC)?;
        self.bp_writer.write_all(&len.to_le_bytes())?;
        self.bp_writer.write_all(payload)?;
        self.dirty = true;
        Ok(true)
    }

    /// Convenience helper for recording a compute blueprint directly.
    pub fn write_compute(&mut self, hash: [u8; 32]) -> io::Result<bool> {
        let payload = encode_compute_payload(hash);
        let id = *blake3::hash(&payload).as_bytes();
        self.write_blueprint(id, &payload)
    }

    /// Convenience helper for recording a graphics blueprint directly.
    pub fn write_graphics(
        &mut self,
        stages: &[(&str, [u8; 32])],
        state_bytes: &[u8],
    ) -> io::Result<bool> {
        let Some(payload) = encode_graphics_payload(stages, state_bytes) else {
            return Ok(false);
        };
        let id = *blake3::hash(&payload).as_bytes();
        self.write_blueprint(id, &payload)
    }

    /// Flushes all buffered writers to the OS.
    pub fn flush(&mut self) -> io::Result<()> {
        if !self.dirty {
            return Ok(());
        }
        self.pack_writer.flush()?;
        self.idx_writer.flush()?;
        self.bp_writer.flush()?;
        self.dirty = false;
        Ok(())
    }

    /// Returns `(blueprints_count, containers_count)`.
    pub fn counts(&self) -> (usize, usize) {
        (self.known_blueprints.len(), self.known_containers.len())
    }
}

enum Msg {
    Container([u8; 32], Vec<u8>),
    Blueprint([u8; 32], Vec<u8>),
    Flush(Arc<(Mutex<bool>, Condvar)>),
}

static DIR: OnceLock<PathBuf> = OnceLock::new();
static SENDER: Mutex<Option<SyncSender<Msg>>> = Mutex::new(None);
static DISABLED: AtomicBool = AtomicBool::new(false);
static SESSION_CONTAINERS: Mutex<Option<HashSet<[u8; 32]>>> = Mutex::new(None);
static SESSION_BLUEPRINTS: Mutex<Option<HashSet<[u8; 32]>>> = Mutex::new(None);

fn recording_enabled() -> bool {
    if DISABLED.load(Ordering::Relaxed) || super::prebuild_mode() {
        return false;
    }
    static ENV_ON: OnceLock<bool> = OnceLock::new();
    *ENV_ON.get_or_init(|| {
        !matches!(
            std::env::var("MACBOX_PSO_BLUEPRINTS").ok().as_deref(),
            Some("0" | "off" | "false" | "no")
        )
    })
}

fn capture_only_logging() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("MACBOX_PSO_CAPTURE_ONLY").as_deref() == Ok("1"))
}

/// Configures `<pipeline_cache_dir>` for async PSO blueprint recording.
/// Spawns no background thread until the first container or blueprint arrives.
pub(crate) fn init(pipeline_cache_dir: PathBuf) {
    if !recording_enabled() {
        return;
    }
    if gdk_core::ensure_outside_repo(&pipeline_cache_dir).is_err() {
        DISABLED.store(true, Ordering::Relaxed);
        return;
    }
    let _ = DIR.set(pipeline_cache_dir);
}

fn sender() -> Option<SyncSender<Msg>> {
    if !recording_enabled() {
        return None;
    }
    let dir = DIR.get()?.clone();
    let mut guard = SENDER.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(tx) = guard.as_ref() {
        return Some(tx.clone());
    }
    let (tx, rx) = mpsc::sync_channel::<Msg>(CHANNEL_CAPACITY);
    let spawned = std::thread::Builder::new()
        .name("pso-blueprints".into())
        .spawn(move || writer_loop(dir, rx));
    match spawned {
        Ok(_) => {
            *guard = Some(tx.clone());
            Some(tx)
        }
        Err(e) => {
            tracing::warn!(error = %e, "pso blueprint writer thread could not start");
            DISABLED.store(true, Ordering::Relaxed);
            None
        }
    }
}

fn writer_loop(dir: PathBuf, rx: mpsc::Receiver<Msg>) {
    let mut writer = match BlueprintWriter::open(&dir) {
        Ok(w) => w,
        Err(e) => {
            tracing::warn!(dir = %dir.display(), error = %e, "pso blueprint store could not be opened");
            DISABLED.store(true, Ordering::Relaxed);
            while let Ok(msg) = rx.recv() {
                if let Msg::Flush(done) = msg {
                    let (lock, cv) = &*done;
                    *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
                    cv.notify_all();
                }
            }
            return;
        }
    };
    let capture = capture_only_logging();
    let (mut last_logged_bp, _) = writer.counts();
    let mut last_log = Instant::now();
    let mut added_bp = 0usize;
    let mut added_containers = 0usize;

    let maybe_log_capture = |writer: &BlueprintWriter,
                             last_logged_bp: &mut usize,
                             last_log: &mut Instant,
                             force: bool| {
        if !capture {
            return;
        }
        let (bp, ct) = writer.counts();
        if force
            || bp >= *last_logged_bp + 250
            || (bp > *last_logged_bp && last_log.elapsed() >= Duration::from_secs(2))
        {
            tracing::info!(blueprints = bp, containers = ct, "pso blueprints captured");
            *last_logged_bp = bp;
            *last_log = Instant::now();
        }
    };

    let handle_msg = |msg: Msg,
                      writer: &mut BlueprintWriter,
                      added_bp: &mut usize,
                      added_containers: &mut usize,
                      last_logged_bp: &mut usize,
                      last_log: &mut Instant| {
        match msg {
            Msg::Container(hash, bytes) => {
                if let Ok(true) = writer.write_container(hash, &bytes) {
                    *added_containers += 1;
                }
            }
            Msg::Blueprint(id, payload) => {
                if let Ok(true) = writer.write_blueprint(id, &payload) {
                    *added_bp += 1;
                }
            }
            Msg::Flush(done) => {
                let _ = writer.flush();
                let (bp, ct) = writer.counts();
                if capture {
                    maybe_log_capture(writer, last_logged_bp, last_log, true);
                } else if *added_bp > 0 || *added_containers > 0 {
                    tracing::info!(
                        blueprints = bp,
                        containers = ct,
                        added_blueprints = *added_bp,
                        added_containers = *added_containers,
                        "pso blueprints saved"
                    );
                    *added_bp = 0;
                    *added_containers = 0;
                }
                let (lock, cv) = &*done;
                *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
                cv.notify_all();
            }
        }
    };

    while let Ok(first) = rx.recv() {
        handle_msg(
            first,
            &mut writer,
            &mut added_bp,
            &mut added_containers,
            &mut last_logged_bp,
            &mut last_log,
        );
        while let Ok(next) = rx.try_recv() {
            handle_msg(
                next,
                &mut writer,
                &mut added_bp,
                &mut added_containers,
                &mut last_logged_bp,
                &mut last_log,
            );
        }
        let _ = writer.flush();
        maybe_log_capture(&writer, &mut last_logged_bp, &mut last_log, false);
    }
    let _ = writer.flush();
}

/// Records raw shader container bytes if unseen in this session.
pub(crate) fn record_container(hash: [u8; 32], bytes: &[u8]) {
    if bytes.is_empty() || bytes.len() > MAX_CONTAINER_BYTES || !recording_enabled() || DIR.get().is_none() {
        return;
    }
    {
        let mut seen = SESSION_CONTAINERS.lock().unwrap_or_else(|e| e.into_inner());
        if !seen.get_or_insert_with(HashSet::new).insert(hash) {
            return;
        }
    }
    if let Some(tx) = sender() {
        let _ = tx.send(Msg::Container(hash, bytes.to_vec()));
    }
}

/// Records a compute PSO blueprint if unseen in this session.
pub(crate) fn record_compute(shaders: &[Arc<Shader>]) {
    if !recording_enabled() || DIR.get().is_none() {
        return;
    }
    let [cs] = shaders else { return };
    if cs.stage != "compute" {
        return;
    }
    let payload = encode_compute_payload(cs.full_hash);
    enqueue_blueprint(payload);
}

/// Records a graphics PSO blueprint (from raw, pre-`no_depth_write` state) if
/// its stages are compilable and unseen in this session.
pub(crate) fn record_graphics(shaders: &[Arc<Shader>], graphics: &GraphicsState) {
    if !recording_enabled() || DIR.get().is_none() || shaders.is_empty() {
        return;
    }
    if shaders
        .iter()
        .any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh"))
    {
        return;
    }
    if !shaders.iter().any(|s| matches!(s.stage, "vertex" | "mesh")) {
        return;
    }
    let stages: Vec<(&str, [u8; 32])> = shaders.iter().map(|s| (s.stage, s.full_hash)).collect();
    let mut state_bytes = Vec::with_capacity(512);
    graphics.encode(&mut state_bytes);
    let Some(payload) = encode_graphics_payload(&stages, &state_bytes) else {
        return;
    };
    enqueue_blueprint(payload);
}

fn enqueue_blueprint(payload: Vec<u8>) {
    let id = *blake3::hash(&payload).as_bytes();
    {
        let mut seen = SESSION_BLUEPRINTS.lock().unwrap_or_else(|e| e.into_inner());
        if !seen.get_or_insert_with(HashSet::new).insert(id) {
            return;
        }
    }
    if let Some(tx) = sender() {
        let _ = tx.send(Msg::Blueprint(id, payload));
    }
}

/// Waits for all queued blueprint and container records to flush to disk.
pub(crate) fn flush() {
    let tx = SENDER.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let Some(tx) = tx else { return };
    let done = Arc::new((Mutex::new(false), Condvar::new()));
    if tx.send(Msg::Flush(done.clone())).is_err() {
        return;
    }
    let (lock, cv) = &*done;
    let mut finished = lock.lock().unwrap_or_else(|e| e.into_inner());
    while !*finished {
        finished = cv.wait(finished).unwrap_or_else(|e| e.into_inner());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blueprint_store_dedups_recovers_torn_writes_and_verifies_hashes() {
        let tmp = tempfile::tempdir().unwrap();
        let cs_bytes = b"DXBC_SYNTHETIC_COMPUTE_CONTAINER_BYTES_0123456789".to_vec();
        let vs_bytes = b"DXBC_SYNTHETIC_VERTEX_CONTAINER_BYTES_ABCDEFGHIJ".to_vec();
        let ps_bytes = b"DXBC_SYNTHETIC_PIXEL_CONTAINER_BYTES_9876543210".to_vec();
        let cs_hash = *blake3::hash(&cs_bytes).as_bytes();
        let vs_hash = *blake3::hash(&vs_bytes).as_bytes();
        let ps_hash = *blake3::hash(&ps_bytes).as_bytes();

        let mut g = GraphicsState::default();
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(28);
        let mut g_bytes = Vec::new();
        g.encode(&mut g_bytes);

        {
            let mut w = BlueprintWriter::open(tmp.path()).unwrap();
            assert!(w.write_container(cs_hash, &cs_bytes).unwrap());
            assert!(!w.write_container(cs_hash, &cs_bytes).unwrap(), "duplicate container");
            assert!(w.write_container(vs_hash, &vs_bytes).unwrap());
            assert!(w.write_container(ps_hash, &ps_bytes).unwrap());

            assert!(w.write_compute(cs_hash).unwrap());
            assert!(!w.write_compute(cs_hash).unwrap(), "duplicate compute blueprint");
            assert!(w.write_graphics(&[("vertex", vs_hash), ("pixel", ps_hash)], &g_bytes).unwrap());
            assert!(!w.write_graphics(&[("vertex", vs_hash), ("pixel", ps_hash)], &g_bytes).unwrap());
            w.flush().unwrap();
            assert_eq!(w.counts(), (2, 3));
        }

        // Simulate a hard crash leaving torn partial records at EOF and a missing index.
        let bp_dir = tmp.path().join(SUBDIR);
        {
            let mut f = OpenOptions::new().append(true).open(bp_dir.join(CONTAINERS_PACK)).unwrap();
            f.write_all(b"MBSC\x00\xff\x00\x00\x00truncated").unwrap();
        }
        {
            let mut f = OpenOptions::new().append(true).open(bp_dir.join(BLUEPRINTS_PACK)).unwrap();
            f.write_all(b"MBPB\x80\x00\x00\x00partial").unwrap();
        }
        std::fs::remove_file(bp_dir.join(CONTAINERS_IDX)).unwrap();

        // Reader must recover cleanly without `containers.idx`.
        let store = BlueprintStore::open(tmp.path()).unwrap();
        assert_eq!(store.containers_len(), 3);
        assert_eq!(store.blueprints().len(), 2);
        let mut pack = store.open_pack().unwrap();
        for (hash, expected) in [
            (cs_hash, &cs_bytes),
            (vs_hash, &vs_bytes),
            (ps_hash, &ps_bytes),
        ] {
            let loc = store.container_loc(&hash).expect("container indexed");
            assert_eq!(
                BlueprintStore::read_container(&mut pack, loc, &hash).as_deref(),
                Some(expected.as_slice())
            );
            let wrong = [0xffu8; 32];
            assert!(BlueprintStore::read_container(&mut pack, loc, &wrong).is_none());
        }

        // Re-opening writer truncates the torn tails, rebuilds `containers.idx`, and accepts new records.
        let extra = b"DXBC_EXTRA_SHADER_CONTAINER".to_vec();
        let extra_hash = *blake3::hash(&extra).as_bytes();
        {
            let mut w = BlueprintWriter::open(tmp.path()).unwrap();
            assert_eq!(w.counts(), (2, 3));
            assert!(w.write_container(extra_hash, &extra).unwrap());
            assert!(w.write_compute(extra_hash).unwrap());
            w.flush().unwrap();
            assert_eq!(w.counts(), (3, 4));
        }
        assert!(bp_dir.join(CONTAINERS_IDX).is_file());
        let store2 = BlueprintStore::open(tmp.path()).unwrap();
        assert_eq!(store2.containers_len(), 4);
        assert_eq!(store2.blueprints().len(), 3);
        let mut pack2 = store2.open_pack().unwrap();
        let loc = store2.container_loc(&extra_hash).unwrap();
        assert_eq!(
            BlueprintStore::read_container(&mut pack2, loc, &extra_hash).as_deref(),
            Some(extra.as_slice())
        );
    }
}
