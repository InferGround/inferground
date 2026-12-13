//! The reservation model: request -> device memory it needs, as separate items.
//!
//! Items:
//! - `rows_per_rank`: DiT rows per rank of the packed sequence [text | cond | audio | video], aligned up to 64
//!   and split over the sequence-parallel world. The resident service reserves its DiT buffers for one row count.
//! - `encode_ws_bytes`: the encode-stage workspace (vision-tower SDPA and VAE-encoder conv3d, cuDNN's choice
//!   with ample memory), an item of its own. It is live on top of the resident
//!   reservation while the encoders run, so the G8b swap-out trigger must count it.
//!
//! Encode workspace values are the measured per-call peaks beyond the inputs (H0a segment P, job
//! G2-h0a-9501bf717, upper bounds: they include the output). The VAE encoder runs fixed 256x256 tiles, so the
//! value does not depend on the canvas. Per task, worst shape of the task's sources:
//! - fl2va: conv3d 164 MiB (encoder.down.0.block.0.conv1, one-frame tile), vision SDPA 11.7 MiB (two key frames).
//! - ref2va: conv3d 1,708 MiB (17-frame video tile), vision SDPA 162 MiB (diffusers-size image); re-checked in G8a.
//! - t2va: no image encoders.
//! The two encoders run one after the other; the item is their sum (conservative).
//!
//! A request whose demand exceeds the reservation is refused at the front door with the existing capacity
//! error; mxh3 never swaps engines or falls back when memory runs short.
//! English-only code.

const MIB: u64 = 1 << 20;
pub const SEQ_ALIGN: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Task {
    T2va,
    Fl2va,
    Ref2va,
}

impl Task {
    pub fn parse(s: &str) -> Option<Task> {
        match s {
            "t2va" => Some(Task::T2va),
            "fl2va" => Some(Task::Fl2va),
            "ref2va" => Some(Task::Ref2va),
            _ => None,
        }
    }

    /// Encode-stage workspace of the task's worst shape (see the module notes).
    pub fn encode_ws_bytes(self) -> u64 {
        match self {
            Task::T2va => 0,
            Task::Fl2va => 164 * MIB + 12 * MIB,
            Task::Ref2va => 1708 * MIB + 162 * MIB,
        }
    }
}

/// The DiT a task denoises with: t2va and fl2va share the FL2VA pipeline's DiT,
/// ref2va has its own. The serving process keys its DiT handles by this; G2 loads FL2VA's only, and a task whose
/// DiT is not resident is refused by name (no fallback). Releasing a handle and rebuilding it from a pinned host
/// copy is G8b's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DitModel {
    Fl2va,
    Ref2va,
}

impl DitModel {
    /// The pipeline directory under the MiniMax-H3 model root that holds this DiT (`<dir>/transformer`).
    pub fn pipeline_dir(self) -> &'static str {
        match self {
            DitModel::Fl2va => "FL2VA",
            DitModel::Ref2va => "Ref2VA",
        }
    }
}

impl Task {
    pub fn dit(self) -> DitModel {
        match self {
            Task::T2va | Task::Fl2va => DitModel::Fl2va,
            Task::Ref2va => DitModel::Ref2va,
        }
    }
}

/// Row counts of one request's packed sequence (all known after prep).
#[derive(Clone, Copy, Debug)]
pub struct Rows {
    pub text: usize,
    pub cond: usize,
    pub audio: usize,
    pub video: usize,
}

impl Rows {
    pub fn used(&self) -> usize {
        self.text + self.cond + self.audio + self.video
    }
    pub fn seq(&self) -> usize {
        self.used().div_ceil(SEQ_ALIGN) * SEQ_ALIGN
    }
    /// Rows past the live ones (the attention pad segment).
    pub fn pad(&self) -> usize {
        self.seq() - self.used()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Demand {
    pub task: Task,
    pub seq: usize,
    pub rows_per_rank: usize,
    pub encode_ws_bytes: u64,
}

pub fn demand(task: Task, rows: &Rows, world: usize) -> Result<Demand, String> {
    let seq = rows.seq();
    if world == 0 || seq % world != 0 {
        return Err(format!("seq {seq} does not split over {world} ranks"));
    }
    Ok(Demand { task, seq, rows_per_rank: seq / world, encode_ws_bytes: task.encode_ws_bytes() })
}

/// What the resident service set aside at startup.
#[derive(Clone, Copy, Debug)]
pub struct Reservation {
    pub rows_per_rank: usize,
    pub encode_ws_bytes: u64,
}

impl Reservation {
    /// Ok when the request fits every item; otherwise the front door's capacity error.
    pub fn check(&self, d: &Demand) -> Result<(), String> {
        if d.rows_per_rank > self.rows_per_rank {
            return Err(format!("request of seq {} ({} rows per rank) exceeds the server's capacity ({} rows per rank)",
                               d.seq, d.rows_per_rank, self.rows_per_rank));
        }
        if d.encode_ws_bytes > self.encode_ws_bytes {
            return Err(format!("request needs {} MiB of encode workspace, exceeds the server's capacity ({} MiB)",
                               d.encode_ws_bytes / MIB, self.encode_ws_bytes / MIB));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h0a_layouts_reproduce() {
        // H0a request 1: 1344x768 (latent 48x84 -> 24x42 rows per frame), one key frame, 37 latent frames,
        // audio_t 207, text 1,025 -> SGLang seq 39,744.
        let r = Rows { text: 1025, cond: 1008, audio: 2 * 207, video: 37 * 1008 };
        assert_eq!((r.seq(), r.pad()), (39744, 1));
        let d = demand(Task::Fl2va, &r, 8).unwrap();
        assert_eq!(d.rows_per_rank, 4968);
        assert_eq!(d.encode_ws_bytes, 176 << 20);
    }

    #[test]
    fn largest_fl2va_needs_more_than_the_t2va_reservation() {
        // H0a request 11: SGLang seq 115,456 -> 14,432 rows per rank.
        let t2va = Reservation { rows_per_rank: 13912, encode_ws_bytes: Task::T2va.encode_ws_bytes() };
        let d = Demand { task: Task::Fl2va, seq: 115456, rows_per_rank: 14432, encode_ws_bytes: Task::Fl2va.encode_ws_bytes() };
        assert!(t2va.check(&d).unwrap_err().contains("exceeds the server's capacity"));
        let fl2va = Reservation { rows_per_rank: 14432, encode_ws_bytes: Task::Fl2va.encode_ws_bytes() };
        assert!(fl2va.check(&d).is_ok());
        let ref2va = Demand { task: Task::Ref2va, encode_ws_bytes: Task::Ref2va.encode_ws_bytes(), ..d };
        assert!(fl2va.check(&ref2va).unwrap_err().contains("encode workspace"));
    }

    #[test]
    fn tasks_map_to_their_dit() {
        assert_eq!(Task::T2va.dit(), DitModel::Fl2va);
        assert_eq!(Task::Fl2va.dit(), DitModel::Fl2va);
        assert_eq!(Task::Ref2va.dit(), DitModel::Ref2va);
        assert_eq!((DitModel::Fl2va.pipeline_dir(), DitModel::Ref2va.pipeline_dir()), ("FL2VA", "Ref2VA"));
    }

    #[test]
    fn split_must_be_exact() {
        let r = Rows { text: 10, cond: 0, audio: 0, video: 0 };
        assert!(demand(Task::T2va, &r, 8).is_ok());
        assert!(demand(Task::T2va, &r, 3).is_err());
        assert_eq!(Task::parse("fl2va"), Some(Task::Fl2va));
        assert_eq!(Task::parse("i2v"), None);
    }
}
