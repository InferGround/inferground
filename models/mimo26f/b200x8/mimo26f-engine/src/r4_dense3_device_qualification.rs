//! Broker-only native3 projection, original quantizer, capture, and pending-reader gate.
use super::*;
use std::ffi::{c_char, c_void, CString};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;

#[link(name = "dl")]
extern "C" {
    fn dlopen(path: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
}
struct Module(NonNull<c_void>);
impl Module {
    fn new(path: &Path) -> Self {
        assert!(path.is_absolute());
        let path = CString::new(path.to_str().unwrap()).unwrap();
        Self(
            NonNull::new(unsafe { dlopen(path.as_ptr(), 2) })
                .expect("qualified measurement library"),
        )
    }
    fn symbol(&self, name: &str) -> *mut c_void {
        let name = CString::new(name).unwrap();
        NonNull::new(unsafe { dlsym(self.0.as_ptr(), name.as_ptr()) })
            .expect("measurement symbol")
            .as_ptr()
    }
}
impl Drop for Module {
    fn drop(&mut self) {
        unsafe {
            dlclose(self.0.as_ptr());
        }
    }
}
type Push = unsafe extern "C" fn(*const c_char) -> i32;
type Pop = unsafe extern "C" fn() -> i32;
type Delay = unsafe extern "C" fn(*mut c_void, u64) -> i32;
type Begin = unsafe extern "C" fn(*mut c_void, i32) -> i32;
type End = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32;
type Nodes = unsafe extern "C" fn(*mut c_void, *mut *mut c_void, *mut usize) -> i32;
type Destroy = unsafe extern "C" fn(*mut c_void) -> i32;
pub(super) struct Probe {
    push: Push,
    pop: Pop,
    pub(super) delay: Delay,
    pub(super) begin: Begin,
    pub(super) end: End,
    pub(super) nodes: Nodes,
    pub(super) destroy: Destroy,
    _modules: [Module; 3],
}
impl Probe {
    pub(super) fn new() -> Self {
        let nvtx = Module::new(&PathBuf::from(
            std::env::var_os("IG_MIMO26F_R4_NVTX_LIBRARY").unwrap(),
        ));
        let delay = Module::new(&PathBuf::from(
            std::env::var_os("IG_MIMO26F_R4_DELAY_LIBRARY").unwrap(),
        ));
        let runtime = Module::new(Path::new("/usr/local/cuda-13.0/lib64/libcudart.so.13"));
        macro_rules! symbol {
            ($module:expr,$name:literal,$ty:ty) => {
                unsafe { std::mem::transmute::<*mut c_void, $ty>($module.symbol($name)) }
            };
        }
        Self {
            push: symbol!(nvtx, "mimo26f_r4_nvtx_push", Push),
            pop: symbol!(nvtx, "mimo26f_r4_nvtx_pop", Pop),
            delay: symbol!(delay, "mimo26f_r4_probe_delay", Delay),
            begin: symbol!(runtime, "cudaStreamBeginCapture", Begin),
            end: symbol!(runtime, "cudaStreamEndCapture", End),
            nodes: symbol!(runtime, "cudaGraphGetNodes", Nodes),
            destroy: symbol!(runtime, "cudaGraphDestroy", Destroy),
            _modules: [nvtx, delay, runtime],
        }
    }
    pub(super) fn range(&self, label: String) -> Range<'_> {
        let label = CString::new(label).unwrap();
        unsafe {
            (self.push)(label.as_ptr());
        }
        Range {
            probe: self,
            _label: label,
        }
    }
}
pub(super) struct Range<'a> {
    probe: &'a Probe,
    _label: CString,
}
impl Drop for Range<'_> {
    fn drop(&mut self) {
        unsafe {
            (self.probe.pop)();
        }
    }
}
fn bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}
fn upload(raw: &[u8]) -> DeviceBuf {
    let mut buffer = DeviceBuf::alloc(raw.len()).unwrap();
    buffer.write(0, raw).unwrap();
    buffer
}
fn read(buffer: &DeviceBuf, count: usize) -> Vec<u8> {
    let mut raw = vec![0; count];
    buffer.read(0, &mut raw).unwrap();
    raw
}
struct Fixture<'a> {
    weight: DeviceBuf,
    scale: DeviceBuf,
    a: DeviceBuf,
    b: DeviceBuf,
    a_storage: DeviceBuf,
    b_storage: DeviceBuf,
    after_storage: DeviceBuf,
    first: &'a Stream,
    second: &'a Stream,
}
impl Drop for Fixture<'_> {
    fn drop(&mut self) {
        if sync_kernel_writes(self.first, "native3 qualification storage first drain")
            .and_then(|_| {
                sync_kernel_writes(self.second, "native3 qualification storage second drain")
            })
            .is_err()
        {
            eprintln!("native3 qualification final drain failed; aborting with owned storage live");
            std::process::abort();
        }
    }
}

#[test]
fn r4_dense3_actual_projection_device_qualification() {
    if mimo26f_kernels::is_stub_build()
        || std::env::var("IG_MIMO26F_R4_DENSE3_QUALIFY").as_deref() != Ok("1")
    {
        return;
    }
    let job = std::env::var("IG_MIMO26F_RUN_ID").expect("IG_MIMO26F_RUN_ID: the qualification run id");
    assert!(!job.is_empty());
    assert_eq!(
        std::env::var("CUDA_VISIBLE_DEVICES").unwrap(),
        "0,1,2,3,4,5,6,7"
    );
    let rank: i32 = std::env::var("IG_MIMO26F_R4_QUALIFY_RANK")
        .unwrap()
        .parse()
        .unwrap();
    assert!((0..8).contains(&rank));
    let root = PathBuf::from(std::env::var_os("IG_MIMO26F_R4_QUALIFY_OUTPUT").unwrap());
    assert!(root.is_absolute());
    std::fs::create_dir_all(&root).unwrap();
    mimo26f_kernels::set_device(rank).unwrap();
    let plan = ResidencyPlan {
        layers: vec![crate::resident::LayerPlan {
            layer: 0,
            resident: vec![],
            streamed: vec![],
            streamed_bytes: 0,
        }],
        resident_bytes: 0,
        streamed_peak_bytes: 0,
        streamed_bytes: 0,
        resident_arena_bytes: 4096,
        streamed_arena_bytes: 4096,
    };
    let mut shapes = ShapeIndex::default();
    shapes.shapes.insert(
        "qualified.max_width".into(),
        TensorShape {
            out_dim: 6144,
            in_dim: 16384,
        },
    );
    let cfg = ForwardDeviceConfig::for_plan(&plan);
    let mut forward = EagerForwardDevice::new(plan, shapes, cfg).unwrap();
    assert!(forward.configure_r4_dense().unwrap());
    assert!(forward.configure_r4_dense3().unwrap());
    let first = Stream::new_nonblocking().unwrap();
    let second = Stream::new_nonblocking().unwrap();
    let probe = Probe::new();
    let mut records = Vec::new();
    let sentinel = -9876543.0f32;
    for (n, k) in [(2048u32, 6144u32), (6144, 2048), (576, 6144), (28672, 512)] {
        let row_values = [1.0, -2.0, 4.0];
        let b_values = [-4.0, 1.0, -0.5];
        let a_values: Vec<f32> = row_values
            .iter()
            .flat_map(|&v| std::iter::repeat_n(v, k as usize))
            .collect();
        let b_values_flat: Vec<f32> = b_values
            .iter()
            .flat_map(|&v| std::iter::repeat_n(v, k as usize))
            .collect();
        let values = 3 * n as usize;
        let guarded = bytes(&vec![sentinel; values + 32]);
        let fixture = Fixture {
            weight: upload(&vec![0x38; n as usize * k as usize]),
            scale: upload(&bytes(&vec![
                1.0;
                n.div_ceil(128) as usize * (k / 128) as usize
            ])),
            a: upload(&bytes(&a_values)),
            b: upload(&bytes(&b_values_flat)),
            a_storage: upload(&guarded),
            b_storage: upload(&guarded),
            after_storage: upload(&guarded),
            first: &first,
            second: &second,
        };
        let view =
            |buffer: &DeviceBuf| DeviceBuf::from_dev_ptr(buffer.ptr_at(64).cast_mut(), values * 4);
        let mut a = view(&fixture.a_storage);
        let mut b = view(&fixture.b_storage);
        let mut after = view(&fixture.after_storage);
        let begin = unsafe { (probe.begin)(first.as_raw(), 1) };
        assert_eq!(begin, 0);
        let capture_result = {
            let _range = probe.range(format!("R4_NATIVE3_RUST_REFUSED:n{n}-k{k}-capture"));
            forward.fp8_linear_gemm(
                &first,
                &fixture.weight,
                &fixture.scale,
                &fixture.a,
                3,
                k,
                n,
                &mut a,
            )
        };
        let mut graph = std::ptr::null_mut();
        let end = unsafe { (probe.end)(first.as_raw(), &mut graph) };
        let mut nodes = 0usize;
        let node_status = if end == 0 && !graph.is_null() {
            unsafe { (probe.nodes)(graph, std::ptr::null_mut(), &mut nodes) }
        } else {
            0
        };
        let destroy = if graph.is_null() {
            0
        } else {
            unsafe { (probe.destroy)(graph) }
        };
        let inactive = matches!(first.is_capturing(), Ok(false));
        if end != 0 || destroy != 0 || node_status != 0 || !inactive {
            eprintln!("native3 capture cleanup failed: end={end} destroy={destroy} nodes_status={node_status} inactive={inactive}");
            std::process::abort();
        }
        assert_eq!(nodes, 0);
        assert!(capture_result
            .unwrap_err()
            .to_string()
            .contains("explicit eager caller stream"));
        assert_eq!(read(&fixture.a_storage, guarded.len()), guarded);
        {
            let _range = probe.range(format!("R4_NATIVE3_RUST_REFUSED:n{n}-k{k}-rows8"));
            assert!(forward
                .fp8_linear_gemm(
                    &first,
                    &fixture.weight,
                    &fixture.scale,
                    &fixture.a,
                    8,
                    k,
                    n,
                    &mut a
                )
                .is_err());
        }
        {
            let _range = probe.range(format!("R4_NATIVE3_RUST_HOT:n{n}-k{k}-A"));
            forward
                .fp8_linear_gemm(
                    &first,
                    &fixture.weight,
                    &fixture.scale,
                    &fixture.a,
                    3,
                    k,
                    n,
                    &mut a,
                )
                .unwrap();
        }
        let marker = Event::new_disable_timing().unwrap();
        assert_eq!(unsafe { (probe.delay)(second.as_raw(), 750000000) }, 0);
        marker.record(&second).unwrap();
        {
            let _range = probe.range(format!("R4_NATIVE3_RUST_HOT:n{n}-k{k}-B"));
            forward
                .fp8_linear_gemm(
                    &second,
                    &fixture.weight,
                    &fixture.scale,
                    &fixture.b,
                    3,
                    k,
                    n,
                    &mut b,
                )
                .unwrap();
        }
        {
            let _range = probe.range(format!("R4_NATIVE3_RUST_HOT:n{n}-k{k}-A-after"));
            forward
                .fp8_linear_gemm(
                    &first,
                    &fixture.weight,
                    &fixture.scale,
                    &fixture.a,
                    3,
                    k,
                    n,
                    &mut after,
                )
                .unwrap();
        }
        let pending = !marker.query().unwrap();
        assert!(
            pending,
            "predecessor must still be pending before final reader drain"
        );
        forward.finish_r4_dense3().unwrap();
        assert!(marker.query().unwrap());
        let mut outputs = Vec::new();
        for (label, storage, expected_values) in [
            ("A", &fixture.a_storage, row_values),
            ("B", &fixture.b_storage, b_values),
            ("A-after", &fixture.after_storage, row_values),
        ] {
            let raw = read(storage, guarded.len());
            assert_eq!(&raw[..64], &guarded[..64]);
            assert_eq!(&raw[64 + values * 4..], &guarded[64 + values * 4..]);
            let expected: Vec<f32> = expected_values
                .iter()
                .flat_map(|&v| std::iter::repeat_n(v * k as f32, n as usize))
                .collect();
            assert_eq!(&raw[64..64 + values * 4], bytes(&expected));
            let output = format!("n{n}-k{k}-{label}.f32");
            let halo = format!("n{n}-k{k}-{label}-halo.f32");
            std::fs::write(root.join(&output), &raw[64..64 + values * 4]).unwrap();
            std::fs::write(root.join(&halo), raw).unwrap();
            outputs.push(serde_json::json!({"label":label,"output":output,"halo":halo}));
        }
        let (q, sa, packed) = crate::r4_dense3::snapshot(k).unwrap();
        let groups = (k / 128) as usize;
        let expected_q: Vec<u8> = [0x7e, 0xfe, 0x7e]
            .iter()
            .flat_map(|&v| std::iter::repeat_n(v, k as usize))
            .collect();
        assert_eq!(q, expected_q);
        let expected_sa: Vec<f32> = row_values
            .iter()
            .flat_map(|v| std::iter::repeat_n(v.abs() / 448.0, groups))
            .collect();
        assert_eq!(sa, bytes(&expected_sa));
        let expected_pack: Vec<f32> = (0..groups)
            .flat_map(|_| row_values.iter().map(|v| v.abs() / 448.0))
            .collect();
        assert_eq!(packed, bytes(&expected_pack));
        let q_file = format!("n{n}-k{k}-q.fp8");
        let sa_file = format!("n{n}-k{k}-sa.f32");
        let pack_file = format!("n{n}-k{k}-packed.f32");
        std::fs::write(root.join(&q_file), q).unwrap();
        std::fs::write(root.join(&sa_file), sa).unwrap();
        std::fs::write(root.join(&pack_file), packed).unwrap();
        records.push(serde_json::json!({"m":3,"n":n,"k":k,"outputs":outputs,"q":q_file,"sa":sa_file,"packed":pack_file,
            "capture_begin":begin,"capture_end":end,"capture_destroy":destroy,"capture_nodes_status":node_status,"capture_nodes":nodes,
            "capture_inactive_after_end":inactive,"capture_refused_before_quantizer":true,"rows8_refused":true,
            "predecessor_pending_before_finish":pending,"predecessor_complete_after_finish":true,"intermediate_host_fences":0}));
    }
    let witness = forward.r4_dense3_line().unwrap().unwrap();
    assert!(
        witness.contains("calls=12 ")
            && witness.contains("pack_launches=12 gemm_launches=12 total_launches=24")
    );
    let lane = forward.w8a8_lane.get();
    let lane_witness = lane.line(w8a8::switches().unwrap());
    assert!(lane_witness.contains("kernel_used=cutlass_sm100_dense_fp8_native3"));
    assert_eq!(lane.arm(), w8a8::ArmState::Unrecorded);
    let report = serde_json::json!({"job_id":job,"rank":rank,"cases":records,"witness":witness,"lane_witness":lane_witness,
        "scope":"synthetic actual Rust native3 projection; not model quality or performance","quality":"UNJUDGED"});
    std::fs::write(
        root.join("report.json"),
        serde_json::to_vec_pretty(&report).unwrap(),
    )
    .unwrap();
    println!("R4_NATIVE3_ACTUAL_PROJECTION {}", report);
}
