//! Complete actual FFN boundary observation; inactive in normal serving.
use crate::forward_device::sync_kernel_writes;
use crate::{Error, Result};
use hy4f_kernels::host::{DeviceBuf, Stream};
use std::io::Write;

fn error(value: impl std::fmt::Display) -> Error {
    Error::new(format!("capacity-moe-observation: {value}"))
}

/// A run id that is one safe path component: 1 to 64 of `[A-Za-z0-9._-]`, not `.` or `..`.
fn run_id(id: &str) -> bool {
    (1..=64).contains(&id.len())
        && id != "."
        && id != ".."
        && id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

pub(super) fn requested() -> Result<bool> {
    match std::env::var("HY4F_CAPACITY_MOE_OBSERVE").as_deref() {
        Ok("1") => Ok(true),
        Ok("0") | Err(std::env::VarError::NotPresent) => Ok(false),
        _ => Err(error("observation switch must be 0 or 1")),
    }
}

pub(super) fn capture(
    stream: &Stream,
    rank: i32,
    epoch: u64,
    layer: u16,
    name: &str,
    value: &DeviceBuf,
) -> Result<()> {
    // The run the observation belongs to: one path component under `.b200-out`.
    let job = std::env::var("HY4F_RUN_ID").map_err(error)?;
    if !run_id(&job)
        || !(0..8).contains(&rank)
        || epoch != 1
        || layer != crate::hy4f_contract::FIRST_DENSE
        || !matches!(name, "shared" | "routed" | "merged")
        || value.bytes() == 0
        || !value.bytes().is_multiple_of(6144 * 4)
    {
        return Err(error("run identity or complete FFN frame refused"));
    }
    if sync_kernel_writes(stream, "actual FFN boundary observation").is_err() {
        eprintln!("capacity-moe-observation: unknown completion; abort with all owners live");
        std::process::abort();
    }
    let mut bytes = vec![0; value.bytes()];
    value.read(0, &mut bytes).map_err(error)?;
    let path = std::env::current_dir()
        .map_err(error)?
        .join(".b200-out")
        .join(job)
        .join(format!("rank-{rank}"))
        .join(format!("moe-epoch-{epoch}-layer-{layer}-{name}.f32"));
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(error)?;
    file.write_all(&bytes).map_err(error)
}
