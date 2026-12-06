//! Same-input regression against frozen actual port and native teacher scores.
//! The broker payload verifies every fixture SHA before invoking this example.

#[cfg(not(all(feature = "cuda-ops", feature = "cuda-mem")))]
fn main() {
    panic!("This probe requires cuda-ops,cuda-mem and a GPU");
}

#[cfg(all(feature = "cuda-ops", feature = "cuda-mem"))]
mod probe {
    use ds41f_shim::w6_indexer::{self, IndexerArgs};
    use ds41f_sys::abi::{dtype, Tensor};
    use serde_json::json;
    use std::{ffi::c_void, path::Path};

    extern "C" {
        fn cudaMalloc(p: *mut *mut c_void, bytes: usize) -> i32;
        fn cudaMemcpyAsync(
            d: *mut c_void,
            s: *const c_void,
            bytes: usize,
            kind: i32,
            stream: *mut c_void,
        ) -> i32;
        fn cudaFree(p: *mut c_void) -> i32;
        fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, flags: u32) -> i32;
        fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
        fn cudaStreamDestroy(stream: *mut c_void) -> i32;
    }
    // Same ownership/install order as cudamem::install_stream and graphprobe.
    struct OwnedStream(*mut c_void);
    impl OwnedStream {
        fn new() -> Self {
            let mut stream = std::ptr::null_mut();
            assert_eq!(unsafe { cudaStreamCreateWithFlags(&mut stream, 1) }, 0);
            assert!(!stream.is_null());
            Self(stream)
        }
    }
    impl Drop for OwnedStream {
        fn drop(&mut self) {
            assert_eq!(unsafe { cudaStreamSynchronize(self.0) }, 0);
            assert_eq!(unsafe { cudaStreamDestroy(self.0) }, 0);
        }
    }
    struct Dev(*mut c_void, usize);
    impl Dev {
        fn new(raw: &[u8]) -> Self {
            let mut p = std::ptr::null_mut();
            assert_eq!(unsafe { cudaMalloc(&mut p, raw.len()) }, 0);
            let value = Self(p, raw.len());
            value.put(raw);
            value
        }
        fn put(&self, raw: &[u8]) {
            assert_eq!(raw.len(), self.1);
            assert_eq!(
                unsafe {
                    cudaMemcpyAsync(
                        self.0,
                        raw.as_ptr().cast(),
                        raw.len(),
                        1,
                        ds41f_shim::stream::current(),
                    )
                },
                0
            );
            // The host slice may be temporary; finish its copy before it is dropped.
            assert_eq!(
                unsafe { cudaStreamSynchronize(ds41f_shim::stream::current()) },
                0
            );
        }
        fn get(&self) -> Vec<u8> {
            let mut out = vec![0; self.1];
            assert_eq!(
                unsafe {
                    cudaMemcpyAsync(
                        out.as_mut_ptr().cast(),
                        self.0,
                        out.len(),
                        2,
                        ds41f_shim::stream::current(),
                    )
                },
                0
            );
            assert_eq!(
                unsafe { cudaStreamSynchronize(ds41f_shim::stream::current()) },
                0
            );
            out
        }
    }
    impl Drop for Dev {
        fn drop(&mut self) {
            assert_eq!(unsafe { cudaFree(self.0) }, 0);
        }
    }
    fn tensor(p: &Dev, shape: &[i64], dt: i32, row_stride: usize) -> Tensor {
        let mut t = Tensor {
            data: p.0,
            dtype: dt,
            ndim: shape.len() as i32,
            shape: [0; 4],
            stride: [0; 4],
        };
        let mut stride = 1;
        for axis in (0..shape.len()).rev() {
            t.shape[axis] = shape[axis];
            t.stride[axis] = stride;
            stride *= shape[axis];
        }
        t.stride[0] = row_stride as i64;
        t
    }
    fn fixture(root: &Path, name: &str, bytes: usize) -> Vec<u8> {
        let raw = std::fs::read(root.join(format!("{name}.bin"))).unwrap();
        assert_eq!(raw.len(), bytes, "{name}");
        raw
    }
    fn bf16(raw: &[u8]) -> Vec<u16> {
        raw.chunks_exact(2)
            .map(|x| u16::from_le_bytes([x[0], x[1]]))
            .collect()
    }
    fn pack_rows(raw: &[u8], width: usize, rows: usize, stride: usize, count: usize) -> Vec<u8> {
        assert_eq!(raw.len(), width * rows);
        let mut out = vec![0xff; stride * count];
        for row in 0..rows {
            out[row * stride..row * stride + width]
                .copy_from_slice(&raw[row * width..(row + 1) * width]);
        }
        out
    }
    pub fn run() {
        assert_eq!(
            w6_indexer::dispatch_kind(),
            w6_indexer::Dispatch::CompiledKernel
        );
        let device_stream = OwnedStream::new();
        let installed =
            ds41f_shim::stream::install(device_stream.0).expect("owned non-default stream");
        assert_eq!(ds41f_shim::stream::current(), device_stream.0);
        let _installed = installed;
        let root_arg = std::env::args().nth(1).expect("fixture directory");
        let root = Path::new(&root_arg);
        let q = fixture(root, "indexer_q", 2048);
        let qsf = fixture(root, "indexer_q_sf", 128);
        let k = fixture(root, "indexer_k", 513 * 64);
        let ksf = fixture(root, "indexer_k_sf", 513 * 4);
        let w = fixture(root, "indexer_weights", 64);
        let legacy = bf16(&fixture(root, "legacy_scores", 513 * 2));
        let native = bf16(&fixture(root, "native_scores", 513 * 2));
        assert_ne!(
            legacy, native,
            "Fixture must distinguish the arithmetic paths"
        );
        let mut arms = Vec::new();
        for padded in [false, true] {
            let rows = if padded { 2 } else { 1 };
            let capacity = if padded { 528 } else { 513 };
            let qstride = if padded { 2080 } else { 2048 };
            let sfstride = if padded { 40 } else { 32 };
            let kstride = if padded { 80 } else { 64 };
            let wstride = if padded { 48 } else { 32 };
            let scorestride = if padded { 544 } else { 513 };
            let topstride = if padded { 528 } else { 512 };
            let repeat = |raw: &[u8], stride: usize| {
                let mut out = vec![0xff; stride * rows];
                for row in 0..rows {
                    out[row * stride..row * stride + raw.len()].copy_from_slice(raw);
                }
                out
            };
            let dq = Dev::new(&repeat(&q, qstride));
            let dqsf = Dev::new(&repeat(&qsf, sfstride * 4));
            let dk = Dev::new(&pack_rows(&k, 64, 513, kstride, capacity));
            let dksf = Dev::new(&pack_rows(&ksf, 4, 513, 4, capacity));
            let dw = Dev::new(&repeat(&w, wstride * 2));
            let starts: Vec<i32> = (0..rows).map(|r| if r == 0 { 0 } else { 3 }).collect();
            let ends: Vec<i32> = (0..rows).map(|r| if r == 0 { 513 } else { 505 }).collect();
            let bytes = |x: &[i32]| x.iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<_>>();
            let ds = Dev::new(&bytes(&starts));
            let de = Dev::new(&bytes(&ends));
            let poison_scores = vec![0xa5; rows * scorestride * 2];
            let poison_top = vec![0xa5; rows * topstride * 4];
            let dout = Dev::new(&poison_scores);
            let dtop = Dev::new(&poison_top);
            let tq = tensor(&dq, &[rows as i64, 32, 64], dtype::U8, qstride);
            let tqsf = tensor(&dqsf, &[rows as i64, 32], dtype::I32, sfstride);
            let tk = tensor(&dk, &[capacity as i64, 64], dtype::U8, kstride);
            let tksf = tensor(&dksf, &[capacity as i64], dtype::I32, 1);
            let tw = tensor(&dw, &[rows as i64, 32], dtype::BF16, wstride);
            let ts = tensor(&ds, &[rows as i64], dtype::I32, 1);
            let te = tensor(&de, &[rows as i64], dtype::I32, 1);
            let mut to = tensor(
                &dout,
                &[rows as i64, capacity as i64],
                dtype::BF16,
                scorestride,
            );
            let mut tt = tensor(&dtop, &[rows as i64, 512], dtype::I32, topstride);
            let args = IndexerArgs {
                q: &tq,
                q_sf: &tqsf,
                k: &tk,
                k_sf: &tksf,
                weights: &tw,
                cu_seq_len_k_start: &ts,
                cu_seq_len_k_end: &te,
                scores: &mut to,
                topk_indices: &mut tt,
                top_k: 512,
                softmax_scale: w6_indexer::SOFTMAX_SCALE,
                head_scale: w6_indexer::HEAD_SCALE,
            };
            for mode in [None, Some("0"), Some("1")] {
                match mode {
                    Some(v) => std::env::set_var("DS41F_INDEXER_NATIVE_BF16", v),
                    None => std::env::remove_var("DS41F_INDEXER_NATIVE_BF16"),
                }
                dout.put(&poison_scores);
                dtop.put(&poison_top);
                w6_indexer::indexer(&args).expect("actual same-input indexer");
                let scores = bf16(&dout.get());
                let indices: Vec<i32> = dtop
                    .get()
                    .chunks_exact(4)
                    .map(|x| i32::from_le_bytes(x.try_into().unwrap()))
                    .collect();
                let golden = if mode == Some("1") { &native } else { &legacy };
                for row in 0..rows {
                    let start = starts[row] as usize;
                    let end = ends[row] as usize;
                    for col in 0..capacity {
                        let want = if col >= start && col < end {
                            golden[col]
                        } else {
                            0xff80
                        };
                        assert_eq!(
                            scores[row * scorestride + col],
                            want,
                            "mode{mode:?} row{row} col{col}"
                        );
                    }
                    assert!(
                        scores[row * scorestride + capacity..(row + 1) * scorestride]
                            .iter()
                            .all(|x| *x == 0xa5a5)
                    );
                    let mut selected: Vec<usize> = (start..end).collect();
                    let value = |col: usize| f32::from_bits((golden[col] as u32) << 16);
                    selected.sort_by(|a, b| value(*b).total_cmp(&value(*a)).then(a.cmp(b)));
                    selected.truncate(512);
                    selected.sort_unstable();
                    let mut expected: Vec<i32> = selected.into_iter().map(|x| x as i32).collect();
                    expected.resize(512, -1);
                    assert_eq!(&indices[row * topstride..row * topstride + 512], expected);
                    assert!(indices[row * topstride + 512..(row + 1) * topstride]
                        .iter()
                        .all(|x| *x == i32::from_le_bytes([0xa5; 4])));
                }
                arms.push(json!({"mode":mode,"padded":padded,"rows":rows,"scores_exact":true,"selection_exact":true,"masked_padding_exact":true}));
            }
            for invalid in ["2", "true", "-1"] {
                std::env::set_var("DS41F_INDEXER_NATIVE_BF16", invalid);
                dout.put(&poison_scores);
                dtop.put(&poison_top);
                assert!(w6_indexer::indexer(&args)
                    .unwrap_err()
                    .contains("must be 0 or 1"));
                assert_eq!(dout.get(), poison_scores);
                assert_eq!(dtop.get(), poison_top);
            }
        }
        std::env::remove_var("DS41F_INDEXER_NATIVE_BF16");
        println!(
            "{}",
            json!({"verdict":"ACTUAL_INDEXER_NATIVE_BF16_REPLAY_PASS","arms":arms,"invalid_modes_refused_before_write":true,"timing_qualified":false})
        );
    }
}

#[cfg(all(feature = "cuda-ops", feature = "cuda-mem"))]
fn main() {
    probe::run();
}
