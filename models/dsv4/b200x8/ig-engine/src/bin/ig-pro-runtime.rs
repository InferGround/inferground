//! Native Pro worker used by the eight-owner request coordinator.
// The worker loop lives in the library so that `inferground worker`
// runs the same code.
#[cfg(target_os = "linux")]
use ig_engine::pro_host::runtime::runtime_worker;
/// R2 D-3e (feature `mimalloc`): the per-step JSON allocates and frees
/// thousands of small values; mimalloc keeps those off glibc's arena locks.
#[cfg(all(target_os = "linux", feature = "mimalloc"))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[cfg(target_os = "linux")]
fn main() {
    // Profile only (R2 C1): let an external stack sampler attach under Yama
    // ptrace_scope=1, where only descendants could otherwise trace this worker.
    if std::env::var("IG_PRO_ALLOW_PTRACE").as_deref() == Ok("1") {
        // SAFETY: prctl with integer arguments only.
        unsafe { libc::prctl(libc::PR_SET_PTRACER, libc::PR_SET_PTRACER_ANY, 0, 0, 0) };
    }
    if let Err(error) = runtime_worker::run() {
        eprintln!("ig-pro-runtime: {error}");
        std::process::exit(1);
    }
}
#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("ig-pro-runtime requires Linux and CUDA");
    std::process::exit(1);
}
