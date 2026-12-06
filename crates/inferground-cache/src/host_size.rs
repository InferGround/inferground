//! Size of the host tier when the user gives none: the smaller of a fixed
//! cap and half of the host memory left after the model's own use.
//!
//! One computation per server, before any worker pins memory. Every model
//! uses these numbers, so the default means the same everywhere:
//!
//! ```text
//! headroom = max(0, available - reserve - FLOOR)
//! total    = min(AUTO_CAP, headroom / 2), whole pages on every rank
//! off when total < MIN_TOTAL
//! ```
//!
//! `available` is the smaller of `MemAvailable` and the cgroup's remaining
//! limit; `reserve` is the model's own peak host memory with the host tier
//! off (a constant of the model). Pinned memory cannot be swapped or
//! reclaimed, so half of the headroom stays for everything the reserve does
//! not cover. A pin that fails is retried smaller ([`pin_attempts`]) and the
//! tier is turned off after the last attempt; the server keeps serving.

use std::path::Path;

const GIB: u64 = 1 << 30;

/// Largest automatic host tier for the whole server.
pub const AUTO_CAP: u64 = 512 * GIB;
/// Host memory always left out: page cache for weight loading and the disk
/// tier, and the operating system.
pub const FLOOR: u64 = 64 * GIB;
/// Below this total the automatic tier is not worth its bookkeeping: off.
pub const MIN_TOTAL: u64 = 8 * GIB;

/// Host memory the server may still use, read at start-up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostMemory {
    /// `MemAvailable` from `/proc/meminfo`, in bytes.
    pub mem_available: u64,
    /// The cgroup (v2) `memory.max`; `None` when it is `max` or unreadable.
    pub cgroup_max: Option<u64>,
    /// The cgroup (v2) `memory.current`; `None` when unreadable.
    pub cgroup_current: Option<u64>,
}

impl HostMemory {
    /// The bytes the automatic size starts from: `MemAvailable`, or the
    /// cgroup's remaining limit when that is lower.
    pub fn available(&self) -> u64 {
        match (self.cgroup_max, self.cgroup_current) {
            (Some(max), Some(current)) => self.mem_available.min(max.saturating_sub(current)),
            (Some(max), None) => self.mem_available.min(max),
            _ => self.mem_available,
        }
    }
}

/// Read `MemAvailable` from `/proc/meminfo` and the process's cgroup (v2)
/// `memory.max` and `memory.current`.
pub fn read_host_memory() -> std::io::Result<HostMemory> {
    let meminfo = std::fs::read_to_string("/proc/meminfo")?;
    let mem_available = parse_mem_available(&meminfo).ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, "MemAvailable missing from /proc/meminfo")
    })?;
    let dir = std::fs::read_to_string("/proc/self/cgroup")
        .ok()
        .and_then(|c| cgroup_v2_path(&c))
        .map(|rel| Path::new("/sys/fs/cgroup").join(rel.trim_start_matches('/')));
    let read = |name: &str| -> Option<u64> {
        let text = std::fs::read_to_string(dir.as_ref()?.join(name)).ok()?;
        text.trim().parse().ok()
    };
    Ok(HostMemory {
        mem_available,
        cgroup_max: read("memory.max"),
        cgroup_current: read("memory.current"),
    })
}

/// `MemAvailable` in bytes from the text of `/proc/meminfo`.
pub fn parse_mem_available(meminfo: &str) -> Option<u64> {
    meminfo.lines().find_map(|line| {
        let rest = line.strip_prefix("MemAvailable:")?;
        let kib: u64 = rest.trim().strip_suffix("kB")?.trim().parse().ok()?;
        kib.checked_mul(1024)
    })
}

/// The unified (v2) cgroup path from the text of `/proc/self/cgroup`.
fn cgroup_v2_path(text: &str) -> Option<String> {
    text.lines().find_map(|l| l.strip_prefix("0::").map(str::to_string))
}

/// The host tier the server asks every rank to pin.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostTierPlan {
    /// `per_rank` times the ranks; 0 when the tier is off.
    pub total: u64,
    /// Bytes per rank; 0 when the tier is off.
    pub per_rank: u64,
    /// `HostMemory::available()` the plan started from (0 for a user size).
    pub available: u64,
    /// Why the tier is off, when it is.
    pub off_reason: Option<String>,
}

impl HostTierPlan {
    pub fn is_off(&self) -> bool {
        self.per_rank == 0
    }
}

/// Round `bytes` down to whole pages of `page_bytes` (no rounding when 0).
fn whole_pages(bytes: u64, page_bytes: u64) -> u64 {
    bytes.checked_div(page_bytes).map_or(bytes, |pages| pages * page_bytes)
}

/// The automatic host tier for `ranks` ranks. `reserve` is the model's own
/// peak host memory; `page_bytes` is one host page of a rank across all its
/// pools (0: no rounding, for a caller that does not know the page size).
pub fn auto_host_tier(mem: &HostMemory, reserve: u64, page_bytes: u64, ranks: u32) -> HostTierPlan {
    let ranks = u64::from(ranks.max(1));
    let available = mem.available();
    let headroom = available.saturating_sub(reserve).saturating_sub(FLOOR);
    let per_rank = whole_pages(AUTO_CAP.min(headroom / 2) / ranks, page_bytes);
    let total = per_rank * ranks;
    if total < MIN_TOTAL {
        let reason = format!(
            "automatic size {total} B is below {MIN_TOTAL} B (available {available} B, reserve {reserve} B, floor {FLOOR} B)"
        );
        return HostTierPlan { total: 0, per_rank: 0, available, off_reason: Some(reason) };
    }
    HostTierPlan { total, per_rank, available, off_reason: None }
}

/// The host tier for a size the user gave for the whole server
/// (`--kv-host-cache-size`); 0 turns it off.
pub fn user_host_tier(total: u64, page_bytes: u64, ranks: u32) -> HostTierPlan {
    let ranks = u64::from(ranks.max(1));
    let per_rank = whole_pages(total / ranks, page_bytes);
    let off_reason = if total == 0 {
        Some("--kv-host-cache-size is 0".to_string())
    } else if per_rank == 0 {
        Some(format!("--kv-host-cache-size {total} is less than one page per rank"))
    } else {
        None
    };
    HostTierPlan { total: per_rank * ranks, per_rank, available: 0, off_reason }
}

/// Sizes to try pinning on one rank, largest first: the plan, half, a
/// quarter, each in whole pages and none of them zero. After the last one
/// fails the rank runs without the host tier.
pub fn pin_attempts(per_rank: u64, page_bytes: u64) -> Vec<u64> {
    let mut sizes: Vec<u64> = [per_rank, per_rank / 2, per_rank / 4]
        .into_iter()
        .map(|b| whole_pages(b, page_bytes))
        .filter(|&b| b > 0)
        .collect();
    sizes.dedup();
    sizes
}

/// The start-up log line of one rank after its pin, the same on every model.
/// `source` is `auto` or `user`; `reserve` is the model's reserve for an
/// automatic size; `pinned` 0 means the rank runs without the host tier.
pub fn host_tier_log_line(
    rank: u32,
    plan: &HostTierPlan,
    source: &str,
    reserve: Option<u64>,
    pinned: u64,
    pin_ms: u64,
) -> String {
    if pinned == 0 {
        let reason = plan.off_reason.as_deref().unwrap_or("pinning host memory failed");
        return format!("HOST_TIER rank={rank} off source={source} reason={reason}");
    }
    let mut line = format!("HOST_TIER rank={rank} bytes={pinned} requested={} source={source}", plan.per_rank);
    if let Some(reserve) = reserve {
        line.push_str(&format!(" available={} reserve={reserve}", plan.available));
    }
    line.push_str(&format!(" pin_ms={pin_ms}"));
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mem(gib: u64) -> HostMemory {
        HostMemory { mem_available: gib * GIB, cgroup_max: None, cgroup_current: None }
    }

    #[test]
    fn a_large_host_gets_the_cap() {
        // 2 TiB available, 560 GiB reserve: (2048 - 560 - 64) / 2 = 712 GiB > 512.
        let p = auto_host_tier(&mem(2048), 560 * GIB, 0, 8);
        assert_eq!((p.total, p.per_rank, p.available), (512 * GIB, 64 * GIB, 2048 * GIB));
        assert_eq!(p.off_reason, None);
    }

    #[test]
    fn a_smaller_host_gets_half_of_its_headroom() {
        // (1024 - 400 - 64) / 2 = 280 GiB, 35 GiB per rank.
        let p = auto_host_tier(&mem(1024), 400 * GIB, 0, 8);
        assert_eq!((p.total, p.per_rank), (280 * GIB, 35 * GIB));
    }

    #[test]
    fn too_little_headroom_turns_the_tier_off() {
        // (590 - 520 - 64) / 2 = 3 GiB < 8 GiB.
        let p = auto_host_tier(&mem(590), 520 * GIB, 0, 8);
        assert!(p.is_off());
        assert_eq!(p.total, 0);
        assert!(p.off_reason.unwrap().contains("below"));
        // A reserve above the available memory is no error either.
        assert!(auto_host_tier(&mem(100), 500 * GIB, 0, 8).is_off());
    }

    #[test]
    fn the_cgroup_limit_wins_when_it_is_lower() {
        let m = HostMemory { mem_available: 2048 * GIB, cgroup_max: Some(900 * GIB), cgroup_current: Some(200 * GIB) };
        assert_eq!(m.available(), 700 * GIB);
        // (700 - 100 - 64) / 2 = 268 GiB.
        assert_eq!(auto_host_tier(&m, 100 * GIB, 0, 8).total, 268 * GIB);
        let no_limit = HostMemory { cgroup_max: None, ..m };
        assert_eq!(no_limit.available(), 2048 * GIB);
    }

    #[test]
    fn each_rank_gets_whole_pages() {
        let page = 3 << 20; // 3 MiB pages
        let p = auto_host_tier(&mem(1024), 400 * GIB, page, 8);
        assert_eq!(p.per_rank % page, 0);
        assert!(p.per_rank <= 35 * GIB && 35 * GIB - p.per_rank < page);
        assert_eq!(p.total, p.per_rank * 8);
    }

    #[test]
    fn a_user_size_is_used_as_given() {
        let p = user_host_tier(1024 * GIB, 0, 8);
        assert_eq!((p.total, p.per_rank, p.available), (1024 * GIB, 128 * GIB, 0));
        let off = user_host_tier(0, 0, 8);
        assert!(off.is_off());
        assert!(off.off_reason.unwrap().contains("is 0"));
        assert!(user_host_tier(4096, 1 << 20, 8).is_off(), "less than a page per rank");
    }

    #[test]
    fn pin_attempts_halve_twice_in_whole_pages() {
        assert_eq!(pin_attempts(64 * GIB, 0), vec![64 * GIB, 32 * GIB, 16 * GIB]);
        assert_eq!(pin_attempts(10, 4), vec![8, 4]);
        assert_eq!(pin_attempts(3, 4), Vec::<u64>::new());
    }

    #[test]
    fn meminfo_and_cgroup_text_parse() {
        let text = "MemTotal:       2113325696 kB\nMemFree:  1 kB\nMemAvailable:   1966294576 kB\n";
        assert_eq!(parse_mem_available(text), Some(1_966_294_576 * 1024));
        assert_eq!(parse_mem_available("MemTotal: 1 kB\n"), None);
        assert_eq!(cgroup_v2_path("0::/user.slice/x.scope\n"), Some("/user.slice/x.scope".into()));
        assert_eq!(cgroup_v2_path("1:memory:/a\n"), None);
    }

    #[test]
    fn the_log_line_names_size_source_and_inputs() {
        let p = auto_host_tier(&mem(2048), 560 * GIB, 0, 8);
        assert_eq!(
            host_tier_log_line(3, &p, "auto", Some(560 * GIB), 32 * GIB, 900),
            format!(
                "HOST_TIER rank=3 bytes={} requested={} source=auto available={} reserve={} pin_ms=900",
                32 * GIB,
                64 * GIB,
                2048 * GIB,
                560 * GIB
            )
        );
        let off = user_host_tier(0, 0, 8);
        assert_eq!(
            host_tier_log_line(0, &off, "user", None, 0, 0),
            "HOST_TIER rank=0 off source=user reason=--kv-host-cache-size is 0"
        );
        assert_eq!(
            host_tier_log_line(1, &p, "auto", Some(560 * GIB), 0, 0),
            "HOST_TIER rank=1 off source=auto reason=pinning host memory failed"
        );
    }

    #[test]
    fn reading_this_host_works() {
        let m = read_host_memory().expect("linux meminfo");
        assert!(m.available() > 0);
    }
}
