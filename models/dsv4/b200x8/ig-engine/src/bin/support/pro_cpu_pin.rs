//! R2 D-3e: CPU placement of the host control threads.
//!
//! Waking on a pipe read lets the scheduler pull every worker's main thread
//! next to the coordinator, onto shared cores and the far NUMA node, which
//! makes the per-step JSON decode uneven across ranks. A listed CPU pins one
//! control thread to its own core; the rest of the process stays on that
//! core's NUMA node.
#![allow(dead_code)]

/// `0-63,128-191` style list.
pub fn parse_list(text: &str) -> Option<Vec<usize>> {
    let mut cpus = Vec::new();
    for part in text.trim().split(',').filter(|part| !part.is_empty()) {
        match part.split_once('-') {
            Some((low, high)) => cpus.extend(low.parse::<usize>().ok()?..=high.parse::<usize>().ok()?),
            None => cpus.push(part.parse().ok()?),
        }
    }
    Some(cpus)
}

/// Entry `index` of the comma list in `variable`.
pub fn listed_cpu(variable: &str, index: usize) -> Option<usize> {
    ig_engine::pro_host::settings::var(variable)?.split(',').nth(index)?.trim().parse().ok()
}

/// The CPUs of the NUMA node that holds `cpu`.
pub fn node_cpus(cpu: usize) -> Option<Vec<usize>> {
    for entry in std::fs::read_dir("/sys/devices/system/node").ok()?.flatten() {
        let name = entry.file_name();
        if !name.to_string_lossy().starts_with("node") {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(entry.path().join("cpulist")) else { continue };
        if let Some(cpus) = parse_list(&text).filter(|cpus| cpus.contains(&cpu)) {
            return Some(cpus);
        }
    }
    None
}

/// The online CPUs.
pub fn online() -> Option<Vec<usize>> {
    parse_list(&std::fs::read_to_string("/sys/devices/system/cpu/online").ok()?)
}

/// `cpus` without the control CPUs listed in `R2_PRO_RESERVED_CPUS`, which
/// then run only the threads pinned to them.
pub fn without_reserved(cpus: Vec<usize>) -> Vec<usize> {
    let reserved: Vec<usize> = ig_engine::pro_host::settings::var("R2_PRO_RESERVED_CPUS")
        .and_then(|text| parse_list(&text)).unwrap_or_default();
    cpus.into_iter().filter(|cpu| !reserved.contains(cpu)).collect()
}

/// R2 E-19b: CPUs for a rank's helper threads: the NUMA node of its listed
/// control CPU without any listed control CPU (`IG_PRO_MAIN_CPUS`,
/// `R2_PRO_SERVE_CPU`) or reserved CPU.
pub fn helper_cpus(rank: usize) -> Option<Vec<usize>> {
    let control: Vec<usize> = ["IG_PRO_MAIN_CPUS", "R2_PRO_SERVE_CPU"].iter()
        .filter_map(|variable| ig_engine::pro_host::settings::var(variable))
        .flat_map(|text| parse_list(&text).unwrap_or_default())
        .collect();
    let cpus: Vec<usize> = without_reserved(node_cpus(listed_cpu("IG_PRO_MAIN_CPUS", rank)?)?)
        .into_iter().filter(|cpu| !control.contains(cpu)).collect();
    (!cpus.is_empty()).then_some(cpus)
}

/// Restrict the calling thread (and threads it creates later) to `cpus`.
pub fn pin_current_thread(cpus: &[usize]) -> Result<(), String> {
    // SAFETY: cpu_set_t is plain data; CPU_SET bounds-checks against its size
    // and sched_setaffinity(0, ..) targets only the calling thread.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for &cpu in cpus {
            libc::CPU_SET(cpu, &mut set);
        }
        if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) != 0 {
            return Err(format!("sched_setaffinity {cpus:?}: {}", std::io::Error::last_os_error()));
        }
    }
    Ok(())
}
