//! GPU self-test: device -> host (all layers) then host -> device
//! (per layer) is byte-exact, for both kernels, both host layouts, split K/V
//! and single-buffer (MLA) pools, and both index widths.
//!
//! Needs a CUDA device; ignored by default. Run with
//! `cargo test --release --test gpu_roundtrip -- --ignored --nocapture`.

#![cfg(not(kvio_no_cuda))]
// The checks index several parallel per-layer arrays by layer.
#![allow(clippy::needless_range_loop)]

use std::ffi::c_void;

use inferground_kvio_cuda::{
    kernel_for, transfer_all_layer, transfer_items, transfer_one_layer, AllLayer, HostLayout,
    IndexType, ItemAddr, Items, Kernel, LayerBuf, OneLayer,
};

#[allow(non_camel_case_types)]
type cudaError_t = i32;

extern "C" {
    fn cudaMalloc(p: *mut *mut c_void, n: usize) -> cudaError_t;
    fn cudaFree(p: *mut c_void) -> cudaError_t;
    fn cudaHostAlloc(p: *mut *mut c_void, n: usize, flags: u32) -> cudaError_t;
    fn cudaFreeHost(p: *mut c_void) -> cudaError_t;
    fn cudaHostGetDevicePointer(d: *mut *mut c_void, h: *mut c_void, flags: u32) -> cudaError_t;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, n: usize, kind: i32) -> cudaError_t;
    fn cudaMemset(p: *mut c_void, v: i32, n: usize) -> cudaError_t;
    fn cudaStreamCreate(s: *mut *mut c_void) -> cudaError_t;
    fn cudaStreamSynchronize(s: *mut c_void) -> cudaError_t;
    fn cudaStreamDestroy(s: *mut c_void) -> cudaError_t;
}

const H2D: i32 = 1;
const D2H: i32 = 2;
const HOST_ALLOC_MAPPED: u32 = 2;

fn ok(e: cudaError_t, what: &str) {
    assert_eq!(e, 0, "{what} failed with cudaError {e}");
}

struct DevBuf(*mut c_void, usize);

impl DevBuf {
    fn new(n: usize) -> Self {
        let mut p = std::ptr::null_mut();
        ok(unsafe { cudaMalloc(&mut p, n.max(1)) }, "cudaMalloc");
        ok(unsafe { cudaMemset(p, 0, n.max(1)) }, "cudaMemset");
        DevBuf(p, n)
    }
    fn addr(&self) -> u64 {
        self.0 as u64
    }
    fn upload(&self, bytes: &[u8]) {
        assert!(bytes.len() <= self.1);
        ok(unsafe { cudaMemcpy(self.0, bytes.as_ptr().cast(), bytes.len(), H2D) }, "upload");
    }
    fn download(&self) -> Vec<u8> {
        let mut v = vec![0u8; self.1];
        ok(unsafe { cudaMemcpy(v.as_mut_ptr().cast(), self.0, self.1, D2H) }, "download");
        v
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        unsafe { cudaFree(self.0) };
    }
}

/// Pinned, mapped host memory; `dev` is its device-accessible address.
struct HostBuf {
    host: *mut c_void,
    dev: u64,
    len: usize,
}

impl HostBuf {
    fn new(n: usize) -> Self {
        let mut h = std::ptr::null_mut();
        ok(unsafe { cudaHostAlloc(&mut h, n, HOST_ALLOC_MAPPED) }, "cudaHostAlloc");
        unsafe { std::ptr::write_bytes(h.cast::<u8>(), 0, n) };
        let mut d = std::ptr::null_mut();
        ok(unsafe { cudaHostGetDevicePointer(&mut d, h, 0) }, "cudaHostGetDevicePointer");
        HostBuf { host: h, dev: d as u64, len: n }
    }
    fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.host.cast::<u8>(), self.len) }
    }
}

impl Drop for HostBuf {
    fn drop(&mut self) {
        unsafe { cudaFreeHost(self.host) };
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
    /// `n` distinct values below `bound`.
    fn distinct(&mut self, n: usize, bound: usize) -> Vec<u64> {
        let mut all: Vec<u64> = (0..bound as u64).collect();
        for i in 0..n {
            let j = i + (self.next() as usize) % (bound - i);
            all.swap(i, j);
        }
        all.truncate(n);
        all
    }
}

fn index_bytes(idx: &[u64], t: IndexType) -> Vec<u8> {
    match t {
        IndexType::I32 => idx.iter().flat_map(|&i| (i as i32).to_le_bytes()).collect(),
        IndexType::I64 => idx.iter().flat_map(|&i| (i as i64).to_le_bytes()).collect(),
    }
}

struct Case {
    row_bytes: usize,
    /// Device row stride (>= row_bytes; > row_bytes for strided views).
    device_stride: usize,
    page_size: u32,
    layers: usize,
    split_kv: bool,
    layout: HostLayout,
    index: IndexType,
    expect: Kernel,
}

fn run(case: &Case, seed: u64) {
    let mut rng = Rng(seed);
    let (rb, ds, nl) = (case.row_bytes, case.device_stride, case.layers);
    let device_rows = 96usize;
    let host_slots = 128usize;
    let n = 40usize;
    let sides = if case.split_kv { 2 } else { 1 };

    // Device pools: one buffer per layer per side, filled with random bytes.
    let src: Vec<Vec<DevBuf>> = (0..sides)
        .map(|_| (0..nl).map(|_| DevBuf::new(device_rows * ds)).collect())
        .collect();
    let src_bytes: Vec<Vec<Vec<u8>>> = src
        .iter()
        .map(|side| {
            side.iter()
                .map(|b| {
                    let bytes = rng.bytes(device_rows * ds);
                    b.upload(&bytes);
                    bytes
                })
                .collect()
        })
        .collect();
    // Host pool per side: nl layers x host_slots rows, packed rows.
    let host: Vec<HostBuf> = (0..sides).map(|_| HostBuf::new(nl * host_slots * rb)).collect();

    let dev_rows = rng.distinct(n, device_rows);
    let host_rows = rng.distinct(n, host_slots);
    let d_idx = DevBuf::new(n * 8);
    d_idx.upload(&index_bytes(&dev_rows, case.index));
    let h_idx = DevBuf::new(n * 8);
    h_idx.upload(&index_bytes(&host_rows, case.index));

    assert_eq!(kernel_for(rb as i64, case.page_size, 0).unwrap(), case.expect, "kernel choice");

    let mut stream = std::ptr::null_mut();
    ok(unsafe { cudaStreamCreate(&mut stream) }, "cudaStreamCreate");

    // D2H, all layers: pointer tables of per-layer bases.
    let table = |addrs: Vec<u64>| {
        let t = DevBuf::new(addrs.len() * 8);
        t.upload(&addrs.iter().flat_map(|a| a.to_le_bytes()).collect::<Vec<u8>>());
        t
    };
    let views = |hb: &HostBuf| -> Vec<(u64, i64)> {
        (0..nl as u32)
            .map(|l| case.layout.layer_view(hb.dev, l, nl as u32, host_slots as u64, rb as i64))
            .collect()
    };
    let host_views: Vec<Vec<(u64, i64)>> = host.iter().map(views).collect();
    let host_stride = host_views[0][0].1;
    let dst_k = table(host_views[0].iter().map(|v| v.0).collect());
    let src_k = table(src[0].iter().map(DevBuf::addr).collect());
    let (dst_v, src_v) = if case.split_kv {
        (
            Some(table(host_views[1].iter().map(|v| v.0).collect())),
            Some(table(src[1].iter().map(DevBuf::addr).collect())),
        )
    } else {
        (None, None)
    };
    let all = AllLayer {
        dst_k_ptrs: dst_k.addr(),
        dst_v_ptrs: dst_v.as_ref().map(DevBuf::addr),
        src_k_ptrs: src_k.addr(),
        src_v_ptrs: src_v.as_ref().map(DevBuf::addr),
        dst_indices: h_idx.addr(),
        src_indices: d_idx.addr(),
        index_type: case.index,
        len: n as u32,
        num_layers: nl as u32,
        dst_stride_bytes: host_stride,
        src_stride_bytes: ds as i64,
        row_bytes: rb as i64,
        page_size: case.page_size,
    };
    unsafe { transfer_all_layer(&all, stream) }.expect("D2H all-layer");
    ok(unsafe { cudaStreamSynchronize(stream) }, "sync D2H");

    // Host bytes land exactly where the layout puts them.
    for s in 0..sides {
        let hb = host[s].bytes();
        for l in 0..nl {
            let (base, stride) = host_views[s][l];
            for i in 0..n {
                let off = (base - host[s].dev) as usize + host_rows[i] as usize * stride as usize;
                let want = &src_bytes[s][l][dev_rows[i] as usize * ds..][..rb];
                assert_eq!(&hb[off..off + rb], want, "host side {s} layer {l} row {i}");
            }
        }
    }

    // H2D, per layer, into fresh device pools at other rows.
    let back: Vec<Vec<DevBuf>> = (0..sides)
        .map(|_| (0..nl).map(|_| DevBuf::new(device_rows * ds)).collect())
        .collect();
    let back_rows = rng.distinct(n, device_rows);
    let b_idx = DevBuf::new(n * 8);
    b_idx.upload(&index_bytes(&back_rows, case.index));
    for l in 0..nl {
        let one = OneLayer {
            dst: LayerBuf {
                k: back[0][l].addr(),
                v: case.split_kv.then(|| back[1][l].addr()),
                row_stride_bytes: ds as i64,
            },
            src: LayerBuf {
                k: host_views[0][l].0,
                v: case.split_kv.then(|| host_views[1][l].0),
                row_stride_bytes: host_stride,
            },
            dst_indices: b_idx.addr(),
            src_indices: h_idx.addr(),
            index_type: case.index,
            len: n as u32,
            row_bytes: rb as i64,
            src_rows: host_slots as i64,
            page_size: case.page_size,
        };
        unsafe { transfer_one_layer(&one, stream) }.expect("H2D one-layer");
    }
    ok(unsafe { cudaStreamSynchronize(stream) }, "sync H2D");

    for s in 0..sides {
        for l in 0..nl {
            let got = back[s][l].download();
            for i in 0..n {
                let g = &got[back_rows[i] as usize * ds..][..rb];
                let want = &src_bytes[s][l][dev_rows[i] as usize * ds..][..rb];
                assert_eq!(g, want, "round trip side {s} layer {l} row {i}");
            }
        }
    }
    ok(unsafe { cudaStreamDestroy(stream) }, "cudaStreamDestroy");
}

fn cases() -> Vec<Case> {
    let mut v = Vec::new();
    // (row bytes, page size, expected kernel): 656 B MLA-like rows and 576 B
    // rows only fit TMA; 1024 B with page 8 is not a multiple of the TMA
    // chunk (32 rows on the 32 KiB ring, 16 rows on the 24 KiB compact ring),
    // so it takes the register kernel; 1024 B page 128 TMA.
    let shapes = [
        (656usize, 128u32, Kernel::Tma),
        (576, 64, Kernel::Tma),
        (1024, 128, Kernel::Tma),
        (1024, 8, Kernel::Register),
        (128, 2, Kernel::Register),
        // Reported pool shapes: 576 B latent rows, 128 per page; 8448 B
        // indexer blocks (64 tokens each), 2 per page.
        (576, 128, Kernel::Tma),
        (8448, 2, Kernel::Tma),
        // 8448 B with a page size TMA cannot tile falls back to the register kernel.
        (8448, 3, Kernel::Register),
    ];
    for &(rb, page, expect) in &shapes {
        for layout in [HostLayout::LayerFirst, HostLayout::PageFirst] {
            for split_kv in [false, true] {
                for index in [IndexType::I32, IndexType::I64] {
                    for device_stride in [rb, rb + 128] {
                        v.push(Case {
                            row_bytes: rb,
                            device_stride,
                            page_size: page,
                            layers: 3,
                            split_kv,
                            layout,
                            index,
                            expect,
                        });
                    }
                }
            }
        }
    }
    v
}

#[test]
#[ignore = "needs a CUDA device"]
fn device_host_round_trip_is_byte_exact() {
    let cases = cases();
    for (i, c) in cases.iter().enumerate() {
        run(c, 1000 + i as u64);
    }
    println!("KVIO_ROUNDTRIP_OK cases={}", cases.len());
}

/// Whole-page pools: device per-layer buffers of packed items, a host pool
/// laid out layer-first or page-first. Backup through layer tables, then
/// per-layer load-back, byte-exact.
fn run_items(item: usize, layers: usize, split_kv: bool, page_first: bool, seed: u64) {
    let mut rng = Rng(seed);
    let device_items = 12usize;
    let host_items = 16usize;
    let n = 7usize;
    let sides = if split_kv { 2 } else { 1 };
    let src: Vec<Vec<DevBuf>> = (0..sides)
        .map(|_| (0..layers).map(|_| DevBuf::new(device_items * item)).collect())
        .collect();
    let src_bytes: Vec<Vec<Vec<u8>>> = src
        .iter()
        .map(|side| {
            side.iter()
                .map(|b| {
                    let bytes = rng.bytes(device_items * item);
                    b.upload(&bytes);
                    bytes
                })
                .collect()
        })
        .collect();
    let host: Vec<HostBuf> = (0..sides).map(|_| HostBuf::new(layers * host_items * item)).collect();
    let dev_ids: Vec<u64> = rng.distinct(n, device_items);
    let host_ids: Vec<u64> = rng.distinct(n, host_items);
    let d_idx = DevBuf::new(n * 8);
    d_idx.upload(&index_bytes(&dev_ids, IndexType::I64));
    let h_idx = DevBuf::new(n * 8);
    h_idx.upload(&index_bytes(&host_ids, IndexType::I64));
    let table = |addrs: Vec<u64>| {
        let t = DevBuf::new(addrs.len() * 8);
        t.upload(&addrs.iter().flat_map(|a| a.to_le_bytes()).collect::<Vec<u8>>());
        t
    };
    let k_tbl = table(src[0].iter().map(DevBuf::addr).collect());
    let v_tbl = split_kv.then(|| table(src[1].iter().map(DevBuf::addr).collect()));
    let host_addr = || {
        if page_first {
            ItemAddr::PageFirst {
                k: host[0].dev,
                v: split_kv.then(|| host[1].dev),
                item_dim_bytes: (layers * item) as i64,
            }
        } else {
            ItemAddr::LayerFirst {
                k: host[0].dev,
                v: split_kv.then(|| host[1].dev),
                layer_dim_bytes: (host_items * item) as i64,
            }
        }
    };
    let mut stream = std::ptr::null_mut();
    ok(unsafe { cudaStreamCreate(&mut stream) }, "cudaStreamCreate");
    let backup = Items {
        src: ItemAddr::Table {
            k_table: k_tbl.addr(),
            v_table: v_tbl.as_ref().map(DevBuf::addr),
        },
        dst: host_addr(),
        src_indices: d_idx.addr(),
        dst_indices: h_idx.addr(),
        num_items: n as i64,
        item_bytes: item as i64,
        start_layer: 0,
        num_layers: layers as i64,
    };
    unsafe { transfer_items(&backup, stream) }.expect("item backup");
    ok(unsafe { cudaStreamSynchronize(stream) }, "sync backup");
    for s in 0..sides {
        let hb = host[s].bytes();
        for l in 0..layers {
            for i in 0..n {
                let off = if page_first {
                    host_ids[i] as usize * layers * item + l * item
                } else {
                    l * host_items * item + host_ids[i] as usize * item
                };
                let want = &src_bytes[s][l][dev_ids[i] as usize * item..][..item];
                assert_eq!(&hb[off..off + item], want, "item host side {s} layer {l} item {i}");
            }
        }
    }
    let back: Vec<Vec<DevBuf>> = (0..sides)
        .map(|_| (0..layers).map(|_| DevBuf::new(device_items * item)).collect())
        .collect();
    let back_ids: Vec<u64> = rng.distinct(n, device_items);
    let b_idx = DevBuf::new(n * 8);
    b_idx.upload(&index_bytes(&back_ids, IndexType::I64));
    for l in 0..layers {
        let load = Items {
            src: host_addr(),
            dst: ItemAddr::LayerFirst {
                k: back[0][l].addr(),
                v: split_kv.then(|| back[1][l].addr()),
                layer_dim_bytes: 0,
            },
            src_indices: h_idx.addr(),
            dst_indices: b_idx.addr(),
            num_items: n as i64,
            item_bytes: item as i64,
            start_layer: l as i64,
            num_layers: 1,
        };
        unsafe { transfer_items(&load, stream) }.expect("item load-back");
    }
    ok(unsafe { cudaStreamSynchronize(stream) }, "sync load-back");
    for s in 0..sides {
        for l in 0..layers {
            let got = back[s][l].download();
            for i in 0..n {
                let g = &got[back_ids[i] as usize * item..][..item];
                let want = &src_bytes[s][l][dev_ids[i] as usize * item..][..item];
                assert_eq!(g, want, "item round trip side {s} layer {l} item {i}");
            }
        }
    }
    ok(unsafe { cudaStreamDestroy(stream) }, "cudaStreamDestroy");
}

#[test]
#[ignore = "needs a CUDA device"]
fn whole_page_items_round_trip_is_byte_exact() {
    // Item sizes reported by the model sessions (bytes per page per layer).
    let sizes = [
        149_760usize, 37_440, 8_448, 1_728, 4_096, 131_072, 32_768, 8_192, 114_048, 70_752,
        18_432,
    ];
    let mut cases = 0;
    for (k, &item) in sizes.iter().enumerate() {
        for page_first in [false, true] {
            for split_kv in [false, true] {
                run_items(item, 3, split_kv, page_first, 5000 + k as u64 * 4 + cases);
                cases += 1;
            }
        }
    }
    assert!(kernel_for(149_760, 0, 0).unwrap() != Kernel::Tma, "wide rows never pick TMA");
    println!("KVIO_ITEMS_ROUNDTRIP_OK cases={cases}");
}
