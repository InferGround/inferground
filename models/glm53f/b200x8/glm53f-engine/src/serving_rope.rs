//! Exact pinned SGLang cold-cache bytes with an actor-local eager GPU owner.
use crate::forward_device::sync_kernel_writes;
use crate::mtp_head::sha256_hex;
use crate::r4_qualified_library::Module;
use crate::{Error, Result};
use glm53f_kernels::host::{current_device_index, h2d_async, DeviceBuf, Stream};
use glm53f_kernels::CaptureGuard;
use serde_json::Value;
use std::ffi::c_void;
use std::io::Read;
use std::marker::PhantomData;
use std::path::{Component, Path};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

pub const POSITIONS: u32 = 1_048_576;
pub const COLUMNS: usize = 64;
pub const CACHE_BYTES: usize = POSITIONS as usize * COLUMNS * 4;
pub const CACHE_SHA256: &str = "b98b6f2fbf5d27b26d8958ef70123f7bc550150694897c5c59752666d2e7ca62";
const CONFIG_SHA256: &str = crate::flash_contract::CONFIG_SHA;
const SOURCE_SHA256: &str = "55f45802ee9db2548595b55d0578b5e1c37c08ab5529d64583579ebfd87564af";

fn error(message: impl std::fmt::Display) -> Error {
    Error::new(format!("serving-rope: {message}"))
}

fn profile(config: &Value, manifest: &Value) -> Result<()> {
    if config["max_position_embeddings"].as_u64() != Some(u64::from(POSITIONS))
        || config["qk_rope_head_dim"].as_u64() != Some(64)
        || config["rope_parameters"]["rope_theta"].as_f64() != Some(8_000_000.0)
        || config["rope_parameters"]["rope_type"].as_str() != Some("default")
        || !config["rope_scaling"].is_null()
    {
        return Err(error(
            "checkpoint differs from the qualified full-cache profile",
        ));
    }
    if manifest["name"].as_str() != Some("rope-cache.bin")
        || manifest["bytes"].as_u64() != Some(CACHE_BYTES as u64)
        || manifest["sha256"].as_str() != Some(CACHE_SHA256)
        || manifest["source_sha256"].as_str() != Some(SOURCE_SHA256)
        || manifest["config_sha256"].as_str() != Some(CONFIG_SHA256)
    {
        return Err(error("cache manifest differs from the qualified producer"));
    }
    Ok(())
}

fn read_verified(path: &Path, bytes: usize, expected: &str) -> Result<Vec<u8>> {
    let metadata = std::fs::symlink_metadata(path).map_err(error)?;
    if !metadata.file_type().is_file() || metadata.len() != bytes as u64 {
        return Err(error(
            "cache must be a regular file with its exact qualified extent",
        ));
    }
    let mut file = std::fs::File::open(path).map_err(error)?;
    if file.metadata().map_err(error)?.len() != bytes as u64 {
        return Err(error("opened cache extent changed"));
    }
    let mut raw = Vec::with_capacity(bytes);
    file.read_to_end(&mut raw).map_err(error)?;
    if raw.len() != bytes || sha256_hex(&raw) != expected {
        return Err(error(
            "actual cache bytes differ from the qualified SHA-256",
        ));
    }
    Ok(raw)
}

pub struct FullCache {
    table: DeviceBuf,
    _stream: Arc<Mutex<Stream>>,
    stream_pointer: usize,
    actor: ThreadId,
    device: i32,
    _not_send_or_sync: PhantomData<Rc<()>>,
}

impl FullCache {
    /// Load and fence the exact cache outside capture on the eventual consumer stream.
    ///
    /// # Safety
    /// Successful construction requires the actual owning Stream in the Arc;
    /// a from_raw alias is insufficient. The Stream value must not be replaced until
    /// this owner is dropped. Do not hold its mutex while calling open. All
    /// readers must use that stream and retain this
    /// owner until their final read is submitted. Captured readers are not yet
    /// qualified. A non-owning DeviceBuf view must not outlive this allocation.
    pub unsafe fn open(
        directory: &Path,
        checkpoint_config: &Path,
        stream: Arc<Mutex<Stream>>,
        rank: u8,
    ) -> Result<Self> {
        if glm53f_kernels::is_stub_build() {
            return Err(error("a CUDA build is required for the full cache owner"));
        }
        if rank >= 8 || current_device_index() != i32::from(rank) || CaptureGuard::active() {
            return Err(error(
                "cold owner requires its actual DP8 device outside capture",
            ));
        }
        let guard = stream.lock().map_err(error)?;
        if guard.as_raw().is_null() || guard.is_capturing().map_err(error)? {
            return Err(error("cold upload requires the actual eager stream"));
        }
        type StreamDevice = unsafe extern "C" fn(*mut c_void, *mut i32) -> i32;
        let stream_device = unsafe {
            std::mem::transmute::<*mut c_void, StreamDevice>(Module::process_symbol(
                b"cudaStreamGetDevice\0",
            )?)
        };
        let mut actual_device = -1;
        let status = unsafe { stream_device(guard.as_raw(), &mut actual_device) };
        if status != 0 || actual_device != i32::from(rank) {
            return Err(error(format!(
                "actual stream device differs from rank: device={actual_device} status={status}"
            )));
        }
        let pointer = guard.as_raw() as usize;
        if !directory.is_absolute()
            || directory
                .components()
                .any(|part| matches!(part, Component::ParentDir))
            || std::fs::symlink_metadata(directory)
                .map_err(error)?
                .file_type()
                .is_symlink()
        {
            return Err(error(
                "cache directory must be absolute and cannot be a symlink",
            ));
        }
        let config_raw = std::fs::read(checkpoint_config).map_err(error)?;
        let config: Value = serde_json::from_slice(&config_raw).map_err(error)?;
        let text_cfg = config.get("text_config").filter(|v| v.is_object()).unwrap_or(&config);
        if text_cfg["qk_rope_head_dim"].as_u64() == Some(0) {
            // GLM-5.3-Flash text trunk is strictly NoPE (qk_rope_head_dim = 0); no RoPE table needed.
            let table = DeviceBuf::alloc(4096).map_err(error)?;
            drop(guard);
            return Ok(Self {
                table,
                _stream: stream,
                stream_pointer: pointer,
                actor: thread::current().id(),
                device: current_device_index(),
                _not_send_or_sync: PhantomData,
            });
        }
        if sha256_hex(&config_raw) != CONFIG_SHA256 {
            return Err(error("actual checkpoint configuration SHA-256 changed"));
        }
        let manifest: Value =
            serde_json::from_slice(&std::fs::read(directory.join("manifest.json")).map_err(error)?)
                .map_err(error)?;
        profile(&config, &manifest)?;
        let raw = read_verified(&directory.join("rope-cache.bin"), CACHE_BYTES, CACHE_SHA256)?;
        let mut table = DeviceBuf::alloc(CACHE_BYTES).map_err(error)?;
        let stage = DeviceBuf::alloc_pinned(CACHE_BYTES).map_err(error)?;
        let result = h2d_async(&mut table, 0, &raw, &stage, 0, &guard);
        // Both real allocations remain live even if the copy API returned Err.
        if sync_kernel_writes(&guard, "full RoPE cold upload").is_err() {
            eprintln!("serving-rope: unknown cold completion; aborting with owners live");
            std::process::abort();
        }
        result.map_err(error)?;
        drop(guard);
        Ok(Self {
            table,
            _stream: stream,
            stream_pointer: pointer,
            actor: thread::current().id(),
            device: current_device_index(),
            _not_send_or_sync: PhantomData,
        })
    }

    fn check_owner(&self, stream: &Stream) -> Result<()> {
        if self.actor != thread::current().id()
            || self.device != current_device_index()
            || self.stream_pointer != stream.as_raw() as usize
        {
            return Err(error(
                "actor, device or actual stream differs from the cold owner",
            ));
        }
        if CaptureGuard::refuses(stream).map_err(error)? {
            return Err(error("captured full-cache readers are not yet qualified"));
        }
        Ok(())
    }

    /// Borrow the full `[position, cos32 + sin32]` F32 table without recomputation.
    ///
    /// # Safety
    /// Consumers must obey `open`'s stream and backing-allocation lifetime
    /// contract. The table is immutable and cannot be used by a retained graph.
    pub unsafe fn device_table(&self, stream: &Stream) -> Result<&DeviceBuf> {
        self.check_owner(stream)?;
        Ok(&self.table)
    }

    pub fn positions(&self) -> u32 {
        POSITIONS
    }

    pub fn bytes(&self) -> usize {
        self.table.bytes()
    }
}

impl Drop for FullCache {
    fn drop(&mut self) {
        // The actual stream owner remains retained; open's unsafe contract forbids
        // replacing it. Do not recursively lock a caller-held stream mutex here.
        let stream = Stream::from_raw(self.stream_pointer as *mut c_void);
        if self.check_owner(&stream).is_err()
            || sync_kernel_writes(&stream, "full RoPE final reader").is_err()
        {
            eprintln!("serving-rope: unknown final reader completion; aborting with owners live");
            std::process::abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn config() -> Value {
        serde_json::json!({"max_position_embeddings":1048576,"qk_rope_head_dim":64,
            "rope_parameters":{"rope_theta":8000000,"rope_type":"default"}})
    }
    fn manifest() -> Value {
        serde_json::json!({"name":"rope-cache.bin","bytes":CACHE_BYTES,"sha256":CACHE_SHA256,
            "source_sha256":SOURCE_SHA256,"config_sha256":CONFIG_SHA256})
    }
    #[test]
    fn metadata_accepts_only_the_actual_full_cache_profile() {
        profile(&config(), &manifest()).unwrap();
        for key in ["sha256", "source_sha256", "config_sha256", "name"] {
            let mut bad = manifest();
            bad[key] = Value::String("changed".into());
            assert!(profile(&config(), &bad).is_err());
        }
        let mut short = manifest();
        short["bytes"] = Value::from(CACHE_BYTES - 4);
        assert!(profile(&config(), &short).is_err());
    }
    #[test]
    fn metadata_refuses_short_context_other_theta_and_scaled_rope() {
        for context in [128, 32768, 1048575, 1048577] {
            let mut bad = config();
            bad["max_position_embeddings"] = Value::from(context);
            assert!(profile(&bad, &manifest()).is_err());
        }
        let mut bad = config();
        bad["rope_parameters"]["rope_theta"] = Value::from(10000);
        assert!(profile(&bad, &manifest()).is_err());
        let mut bad = config();
        bad["rope_scaling"] = serde_json::json!({"factor":2});
        assert!(profile(&bad, &manifest()).is_err());
    }
    #[test]
    fn actual_file_identity_refuses_corruption_short_data_and_symlinks() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory =
            std::env::temp_dir().join(format!("glm53f-full-rope-{}-{unique}", std::process::id()));
        std::fs::create_dir(&directory).unwrap();
        let path = directory.join("fixture.bin");
        let bytes = b"exact cache identity fixture";
        std::fs::write(&path, bytes).unwrap();
        assert_eq!(
            read_verified(&path, bytes.len(), &sha256_hex(bytes)).unwrap(),
            bytes.to_vec()
        );
        assert!(read_verified(&path, bytes.len() - 1, &sha256_hex(bytes)).is_err());
        assert!(read_verified(&path, bytes.len(), &sha256_hex(b"other data")).is_err());
        #[cfg(unix)]
        {
            let link = directory.join("link.bin");
            std::os::unix::fs::symlink(&path, &link).unwrap();
            assert!(read_verified(&link, bytes.len(), &sha256_hex(bytes)).is_err());
        }
        assert_eq!(directory.parent(), Some(std::env::temp_dir().as_path()));
        std::fs::remove_dir_all(directory).unwrap();
    }
    #[test]
    fn stub_refuses_before_file_or_device_allocation() {
        if !glm53f_kernels::is_stub_build() {
            return;
        }
        let stream = Arc::new(Mutex::new(Stream::from_raw(
            std::ptr::dangling_mut::<c_void>(),
        )));
        // No stream replacement or GPU reader can occur in this stub refusal.
        let result = unsafe {
            FullCache::open(
                Path::new("/missing/cache"),
                Path::new("/missing/config"),
                stream,
                0,
            )
        };
        assert!(result
            .err()
            .unwrap()
            .to_string()
            .contains("CUDA build is required"));
    }
}
