//! R1: the per-rank NUMA binding of SGLang 0.5.23's diffusion GPU workers, reproduced for the mxh3 rank
//! processes (same mechanism, same defaults; not a tuning of one side).
//!
//! SGLang (`multimodal_gen/runtime/managers/gpu_worker.py::_bind_worker_to_gpu_numa_node`, called first
//! thing in each rank's scheduler process, before CUDA init and model load; `SGLANG_AUTO_NUMA_BIND`
//! defaults to on) does, via `srt/utils/numa_utils.py`:
//!   1. skip unless `/sys/devices/system/node/node1` exists (a NUMA host);
//!   2. node = first node of `nvmlDeviceGetMemoryAffinity(handle, ceil(nodes / 64), NVML_AFFINITY_SCOPE_NODE)`
//!      for the GPU, the CUDA logical index mapped to the NVML index through CUDA_VISIBLE_DEVICES
//!      (`torch.cuda._get_nvml_device_index`);
//!   3. `sched_setaffinity(0, cpus(node) & sched_getaffinity(0))` (libnuma `numa_node_to_cpus` = the node's
//!      sysfs cpumap);
//!   4. if `get_mempolicy` is permitted, `numa_set_preferred(node)` = `set_mempolicy(MPOL_PREFERRED, {node})`.
//! Every thread and child process created afterwards (the rank's workers, rank 0's ffmpeg) inherits the
//! CPU mask and the memory policy, so first-touch host memory (frame staging, pinned buffers, ffmpeg's
//! own buffers) lands on the GPU's node.
//!
//! `IG_MXH3_NUMA_BIND=0` turns it off (the counterpart of `SGLANG_AUTO_NUMA_BIND=0`). English-only code.

use std::ffi::{c_char, c_int, c_uint, c_ulong, c_void, CString};

/// What [`bind_to_gpu_node`] did, for the log line.
#[derive(Debug, PartialEq, Eq)]
pub enum Outcome {
    Bound { node: usize, cpus: usize, mempolicy: bool },
    Skipped(String),
}

impl std::fmt::Display for Outcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Outcome::Bound { node, cpus, mempolicy } => {
                write!(f, "node={node} cpus={cpus} mempolicy={}", if *mempolicy { "preferred" } else { "cpu-only" })
            }
            Outcome::Skipped(why) => write!(f, "skipped ({why})"),
        }
    }
}

/// How CUDA_VISIBLE_DEVICES names the GPU behind a CUDA logical index.
#[derive(Debug, PartialEq, Eq)]
pub enum NvmlDevice {
    Index(u32),
    Uuid(String),
}

/// The NVML device of CUDA logical index `cuda` (torch's `_get_nvml_device_index` / `_parse_visible_devices`:
/// unset = identity; a comma list of integers stops at the first negative or non-integer entry; a list of
/// `GPU-...` UUIDs addresses by UUID). `None` = the index is not visible (e.g. CUDA_VISIBLE_DEVICES="").
pub fn nvml_device(cuda: usize, visible: Option<&str>) -> Option<NvmlDevice> {
    let Some(v) = visible else {
        return Some(NvmlDevice::Index(cuda as u32));
    };
    let entries: Vec<&str> = v.split(',').map(str::trim).filter(|e| !e.is_empty()).collect();
    if entries.first().is_some_and(|e| e.starts_with("GPU-")) {
        let uuids: Vec<&str> = entries.into_iter().take_while(|e| e.starts_with("GPU-")).collect();
        return uuids.get(cuda).map(|u| NvmlDevice::Uuid(u.to_string()));
    }
    let mut ids = Vec::new();
    for e in entries {
        // torch's _strtoul: leading digits of the entry; a non-digit start or a negative ends the list
        let digits: String = e.chars().take_while(|c| c.is_ascii_digit()).collect();
        if digits.is_empty() {
            break;
        }
        ids.push(digits.parse::<u32>().ok()?);
    }
    ids.get(cuda).map(|&i| NvmlDevice::Index(i))
}

/// A sysfs cpulist ("0-63,128-191") as CPU numbers.
pub fn parse_cpulist(s: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for part in s.trim().split(',').filter(|p| !p.is_empty()) {
        let (a, b) = match part.split_once('-') {
            Some((a, b)) => (a, b),
            None => (part, part),
        };
        let a: usize = a.parse().map_err(|_| format!("bad cpulist {s:?}"))?;
        let b: usize = b.parse().map_err(|_| format!("bad cpulist {s:?}"))?;
        out.extend(a..=b);
    }
    Ok(out)
}

const CPU_WORDS: usize = 1024 / 64; // a cpu_set_t of 1024 CPUs (glibc CPU_SETSIZE)
const SYS_SET_MEMPOLICY: i64 = 238; // x86_64
const SYS_GET_MEMPOLICY: i64 = 239;
const MPOL_PREFERRED: c_int = 1;

extern "C" {
    fn sched_getaffinity(pid: c_int, size: usize, mask: *mut c_ulong) -> c_int;
    fn sched_setaffinity(pid: c_int, size: usize, mask: *const c_ulong) -> c_int;
    fn syscall(num: i64, ...) -> i64;
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}

/// The calling thread's allowed CPUs.
fn allowed_cpus() -> Result<Vec<usize>, String> {
    let mut mask = [0 as c_ulong; CPU_WORDS];
    if unsafe { sched_getaffinity(0, std::mem::size_of_val(&mask), mask.as_mut_ptr()) } != 0 {
        return Err(format!("sched_getaffinity: {}", std::io::Error::last_os_error()));
    }
    Ok((0..CPU_WORDS * 64).filter(|&c| mask[c / 64] >> (c % 64) & 1 == 1).collect())
}

fn set_affinity(cpus: &[usize]) -> Result<(), String> {
    let mut mask = [0 as c_ulong; CPU_WORDS];
    for &c in cpus {
        if c >= CPU_WORDS * 64 {
            return Err(format!("cpu {c} past the {}-CPU mask", CPU_WORDS * 64));
        }
        mask[c / 64] |= 1 << (c % 64);
    }
    if unsafe { sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr()) } != 0 {
        return Err(format!("sched_setaffinity: {}", std::io::Error::last_os_error()));
    }
    Ok(())
}

/// libnuma `_can_set_mempolicy`: get_mempolicy(&mode, NULL, 0, NULL, 0) == 0.
fn can_set_mempolicy() -> bool {
    let mut mode: c_int = 0;
    unsafe { syscall(SYS_GET_MEMPOLICY, &mut mode as *mut c_int, std::ptr::null_mut::<c_ulong>(), 0u64,
                     std::ptr::null_mut::<c_void>(), 0u64) == 0 }
}

/// libnuma `numa_set_preferred(node)`.
fn set_preferred(node: usize) -> Result<(), String> {
    let mut mask = [0 as c_ulong; 16];
    if node >= mask.len() * 64 {
        return Err(format!("node {node} past the nodemask"));
    }
    mask[node / 64] |= 1 << (node % 64);
    let maxnode = (mask.len() * 64 + 1) as u64;
    if unsafe { syscall(SYS_SET_MEMPOLICY, MPOL_PREFERRED, mask.as_ptr(), maxnode) } != 0 {
        return Err(format!("set_mempolicy(MPOL_PREFERRED, {node}): {}", std::io::Error::last_os_error()));
    }
    Ok(())
}

type NvmlRet = c_int;

/// The NUMA nodes NVML reports for the device (NVML_AFFINITY_SCOPE_NODE), via the driver's libnvidia-ml.
fn nvml_memory_affinity(dev: &NvmlDevice, nodes: usize) -> Result<Vec<usize>, String> {
    unsafe {
        let lib = CString::new("libnvidia-ml.so.1").unwrap();
        let h = dlopen(lib.as_ptr(), 2 /* RTLD_NOW */);
        if h.is_null() {
            return Err("dlopen libnvidia-ml.so.1 failed".into());
        }
        let sym = |n: &str| -> Result<*mut c_void, String> {
            let c = CString::new(n).unwrap();
            let p = dlsym(h, c.as_ptr());
            if p.is_null() { Err(format!("libnvidia-ml has no {n}")) } else { Ok(p) }
        };
        let init: extern "C" fn() -> NvmlRet = std::mem::transmute(sym("nvmlInit_v2")?);
        let shutdown: extern "C" fn() -> NvmlRet = std::mem::transmute(sym("nvmlShutdown")?);
        let affinity: extern "C" fn(*mut c_void, c_uint, *mut c_ulong, c_uint) -> NvmlRet =
            std::mem::transmute(sym("nvmlDeviceGetMemoryAffinity")?);
        let r = init();
        if r != 0 {
            return Err(format!("nvmlInit_v2 returned {r}"));
        }
        let result = (|| {
            let mut handle: *mut c_void = std::ptr::null_mut();
            let r = match dev {
                NvmlDevice::Index(i) => {
                    let f: extern "C" fn(c_uint, *mut *mut c_void) -> NvmlRet =
                        std::mem::transmute(sym("nvmlDeviceGetHandleByIndex_v2")?);
                    f(*i, &mut handle)
                }
                NvmlDevice::Uuid(u) => {
                    let f: extern "C" fn(*const c_char, *mut *mut c_void) -> NvmlRet =
                        std::mem::transmute(sym("nvmlDeviceGetHandleByUUID")?);
                    let c = CString::new(u.as_str()).unwrap();
                    f(c.as_ptr(), &mut handle)
                }
            };
            if r != 0 {
                return Err(format!("nvmlDeviceGetHandle({dev:?}) returned {r}"));
            }
            let words = nodes.div_ceil(64).max(1);
            let mut set = vec![0 as c_ulong; words];
            let r = affinity(handle, words as c_uint, set.as_mut_ptr(), 0 /* NVML_AFFINITY_SCOPE_NODE */);
            if r != 0 {
                return Err(format!("nvmlDeviceGetMemoryAffinity returned {r}"));
            }
            Ok((0..nodes).filter(|&n| set[n / 64] >> (n % 64) & 1 == 1).collect())
        })();
        shutdown();
        result
    }
}

/// Bind the calling thread (call it first in `main`, before any thread or CUDA context exists) to the NUMA
/// node of CUDA logical device `cuda`, as SGLang binds each GPU worker. Never fails the process: anything
/// SGLang would skip on (or warn and skip on) comes back as [`Outcome::Skipped`].
pub fn bind_to_gpu_node(cuda: usize) -> Outcome {
    if std::env::var("IG_MXH3_NUMA_BIND").is_ok_and(|v| v == "0") {
        return Outcome::Skipped("IG_MXH3_NUMA_BIND=0".into());
    }
    if !std::path::Path::new("/sys/devices/system/node/node1").is_dir() {
        return Outcome::Skipped("not a NUMA host".into());
    }
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    let Some(dev) = nvml_device(cuda, visible.as_deref()) else {
        return Outcome::Skipped(format!("CUDA device {cuda} not visible (CUDA_VISIBLE_DEVICES={visible:?})"));
    };
    let nodes = std::fs::read_dir("/sys/devices/system/node")
        .map(|d| d.filter_map(|e| e.ok()).filter(|e| {
            let n = e.file_name().to_string_lossy().to_string();
            n.len() > 4 && n.starts_with("node") && n[4..].chars().all(|c| c.is_ascii_digit())
        }).count())
        .unwrap_or(0);
    let node = match nvml_memory_affinity(&dev, nodes) {
        Ok(v) if !v.is_empty() => v[0],
        Ok(_) => return Outcome::Skipped("NVML reports no memory affinity".into()),
        Err(e) => return Outcome::Skipped(e),
    };
    let node_cpus = std::fs::read_to_string(format!("/sys/devices/system/node/node{node}/cpulist"))
        .map_err(|e| e.to_string()).and_then(|s| parse_cpulist(&s));
    let cpus = match (node_cpus, allowed_cpus()) {
        (Ok(n), Ok(a)) => n.into_iter().filter(|c| a.contains(c)).collect::<Vec<_>>(),
        (Err(e), _) | (_, Err(e)) => return Outcome::Skipped(e),
    };
    if cpus.is_empty() {
        return Outcome::Skipped(format!("no allowed CPU on node {node}"));
    }
    if let Err(e) = set_affinity(&cpus) {
        return Outcome::Skipped(e);
    }
    let mempolicy = can_set_mempolicy() && set_preferred(node).is_ok();
    Outcome::Bound { node, cpus: cpus.len(), mempolicy }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvml_device_follows_torchs_visible_devices_parse() {
        assert_eq!(nvml_device(3, None), Some(NvmlDevice::Index(3)));
        assert_eq!(nvml_device(0, Some("")), None);
        assert_eq!(nvml_device(1, Some("4,5,6")), Some(NvmlDevice::Index(5)));
        assert_eq!(nvml_device(2, Some("4,5,-1,6")), None);
        assert_eq!(nvml_device(1, Some("2, 7")), Some(NvmlDevice::Index(7)));
        assert_eq!(nvml_device(1, Some("GPU-aa,GPU-bb")), Some(NvmlDevice::Uuid("GPU-bb".into())));
        assert_eq!(nvml_device(7, Some("0,1,2,3,4,5,6,7")), Some(NvmlDevice::Index(7)));
    }

    #[test]
    fn cpulist_parses_ranges_and_singles() {
        assert_eq!(parse_cpulist("0-2,5,7-8\n").unwrap(), vec![0, 1, 2, 5, 7, 8]);
        assert_eq!(parse_cpulist("64-127,192-255").unwrap().len(), 128);
        assert!(parse_cpulist("x").is_err());
    }

    /// The bind steps after the NVML query, on a scratch thread (affinity and mempolicy are per thread): the
    /// mask and the preferred node are in force and a child process (like rank 0's ffmpeg) inherits both.
    #[test]
    fn affinity_and_preferred_node_are_inherited_by_children() {
        if !std::path::Path::new("/sys/devices/system/node/node1").is_dir() {
            return;
        }
        std::thread::spawn(|| {
            let node = 1;
            let want: Vec<usize> = parse_cpulist(&std::fs::read_to_string("/sys/devices/system/node/node1/cpulist")
                .unwrap()).unwrap().into_iter().filter(|c| allowed_cpus().unwrap().contains(c)).collect();
            if want.is_empty() {
                return;
            }
            set_affinity(&want).unwrap();
            assert_eq!(allowed_cpus().unwrap(), want);
            assert!(can_set_mempolicy());
            set_preferred(node).unwrap();
            let mut mode: c_int = -1;
            let mut mask = [0 as c_ulong; 16];
            let r = unsafe { syscall(SYS_GET_MEMPOLICY, &mut mode as *mut c_int, mask.as_mut_ptr(), 1025u64,
                                     std::ptr::null_mut::<c_void>(), 0u64) };
            assert_eq!((r, mode, mask[0]), (0, MPOL_PREFERRED, 1 << node));
            let out = std::process::Command::new("cat").arg("/proc/self/status").output().unwrap();
            let status = String::from_utf8_lossy(&out.stdout).to_string();
            let line = status.lines().find(|l| l.starts_with("Cpus_allowed_list:")).unwrap();
            assert_eq!(parse_cpulist(line.split_once(':').unwrap().1.trim()).unwrap(), want);
            let out = std::process::Command::new("sh").arg("-c").arg("grep -m1 ' stack' /proc/self/numa_maps")
                .output().unwrap();
            let maps = String::from_utf8_lossy(&out.stdout).to_string();
            assert!(maps.contains("prefer:1"), "child numa_maps: {maps}");
            println!("CHILD_INHERITS cpus={} numa_maps={}", want.len(), maps.trim());
        }).join().unwrap();
    }

    #[test]
    fn skip_when_the_device_is_hidden() {
        // the CPU test environment runs with CUDA_VISIBLE_DEVICES="" (never touches NVML or the affinity)
        if std::env::var("CUDA_VISIBLE_DEVICES").is_ok_and(|v| v.is_empty()) {
            assert!(matches!(bind_to_gpu_node(0), Outcome::Skipped(_)));
        }
    }
}
