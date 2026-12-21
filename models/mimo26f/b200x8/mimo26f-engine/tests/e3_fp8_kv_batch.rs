//! The device FP8 KV **batch** write/read, judged byte-for-byte against the
//! host twin.
//!
//! The packed MLA row is the corrected 656-byte layout (`512` NoPE payload + `16` bytes of
//! four f32 block scales + `128` bytes of never-quantized RoPE). The legacy 576-byte
//! arrangement (512 + no scale slot + 64) must be refused, and the byte gate must have
//! teeth: a perturbed host twin has to break it.
//!
//! # What runs where
//!
//! Sandbox (`IG_NO_CUDA=1`):
//!   * the host twin (`KvHost`) writes several tokens across two requests and two physical
//!     blocks and reads every segment back byte for byte;
//!   * the 656-byte row layout, including the absolute offset of the scale segment;
//!   * the legacy 576-byte geometry is refused by name (the sandbox-red negative);
//!   * the declarations-only `KvDevice` refusal, so a green device line needs a CUDA build.
//!
//! Node (`IG_MIMO26F_REQUIRE_DEVICE=1` turns the loud SKIP into a hard failure):
//!   * `KvDevice::{write_mla_params, read_mla_params, write_indexer_k_params}` driven through
//!     the 16-byte parameter slot for every (request, position) cell, then every physical
//!     block compared to the `KvHost` twin byte for byte, scale segment included.
//!
//! This is the `S > 1` write half of G-E3-11's KV story; the attention read half is the
//! sparse MLA device line in `mimo26f-kernels/tests/e3_batch_device.rs`.

#![allow(clippy::needless_range_loop)]

use mimo26f_engine::kv::{KvConfig, KvDtype, KvHost};
use mimo26f_kernels::act_quant::act_quant_dynamic_host;
use mimo26f_kernels::decode::StepParams;
use mimo26f_kernels::dequant::f32_to_bf16_rne;
use mimo26f_kernels::host::{DeviceBuf, Event, Stream};
use mimo26f_kernels::indexer_k::encode_row;
use mimo26f_kernels::kv_dev::{KvDevice, KvGeometry, KvTables};
use mimo26f_kernels::{Fp8Error, Fp8ScaleFmt, ROPE_DIM};

const LAYERS: u32 = 3;
const FULL_LAYERS: [u16; 2] = [0, 2];
const BLOCK_TOKENS: u32 = 128;
const MAX_TOKENS: u32 = 256;
const KV_LORA: u32 = 512;
const IDX_DIM: u32 = 128;
const PHYSICAL_BLOCKS: u32 = 4;
const TABLE_STRIDE: u32 = 2;

/// The **physical** blocks each request attaches, in request order. `attach_request` takes
/// physical ids; `fill_blocks`/`spill_blocks` take **logical** ids.
const REQ_TABLES: [[u32; TABLE_STRIDE as usize]; 2] = [[0, 1], [2, 3]];

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// The logical block ids `fill_blocks`/`spill_blocks` take for one attached request,
/// derived from its physical table through the same `KvTables` bookkeeping the device path
/// uses. Deriving instead of hardcoding is what keeps a physical id out of a logical slot:
/// request 1 maps logical `0,1` -> physical `2,3`, so `[2, 3]` is not a valid logical list.
fn logical_blocks_for(physical: &[u32]) -> Vec<u32> {
    let mut tables = KvTables::new(PHYSICAL_BLOCKS, TABLE_STRIDE, BLOCK_TOKENS).expect("tables");
    tables.attach(physical).expect("attach physical table");
    let logical: Vec<u32> = (0..physical.len() as u32).collect();
    let resolved = tables
        .spill_list(0, &logical)
        .expect("logical ids must resolve through the request's table");
    assert_eq!(
        resolved,
        physical.to_vec(),
        "logical ids {logical:?} must resolve to the attached physical blocks {physical:?}"
    );
    logical
}

fn dev_buf(bytes: usize) -> DeviceBuf {
    DeviceBuf::alloc_pinned(bytes).expect("pinned allocation")
}

/// `true` when a real device is present; otherwise skip loudly, or fail hard when the lane
/// demands device numerics (`IG_MIMO26F_REQUIRE_DEVICE=1`).
fn device_or_skip(name: &str) -> bool {
    if !mimo26f_kernels::is_stub_build() {
        return true;
    }
    if std::env::var("IG_MIMO26F_REQUIRE_DEVICE").as_deref() == Ok("1") {
        panic!(
            "mimo26f-e3-12-{name}: device numerics are required (IG_MIMO26F_REQUIRE_DEVICE=1) but \
             this is a declarations-only build"
        );
    }
    eprintln!(
        "mimo26f-e3-12-{name} SKIP: declarations-only build; the device numerics need a node GPU run"
    );
    false
}

fn sync_stream(stream: &Stream) {
    let ev = Event::new_disable_timing().expect("event");
    ev.record(stream).expect("record");
    ev.sync().expect("event sync");
}

fn signal(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let u = ((s >> 8) & 0xFFFF) as f32 / 32768.0 - 1.0;
            u * (1.0 + (s & 7) as f32)
        })
        .collect()
}

/// A per-cell seed so every (layer, request, position) writes **different** bytes; a
/// position or stride mistake then cannot hide behind identical payloads.
fn cell_seed(tag: u32, layer: u32, req: u32, pos: u32) -> u32 {
    tag ^ (layer << 16) ^ (req << 12) ^ pos
}

fn fp8_cfg() -> KvConfig {
    KvConfig {
        layers: LAYERS,
        full_layers: FULL_LAYERS.to_vec(),
        block_tokens: BLOCK_TOKENS,
        max_tokens: MAX_TOKENS,
        dtype: KvDtype::Fp8E4M3,
    }
}

fn geometry() -> KvGeometry {
    fp8_cfg()
        .geometry(PHYSICAL_BLOCKS, TABLE_STRIDE)
        .expect("small FP8 geometry")
}

/// One token's packed MLA row produced exactly like `forward::write_mla_row`'s FP8 arm:
/// narrow to bf16, dynamic e4m3 block quantization, and the bf16 RoPE slice.
fn mla_row_fp8(layer: u32, req: u32, pos: u32) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let k_pass = signal(KV_LORA as usize, cell_seed(0x1000, layer, req, pos));
    let k_rot = signal(ROPE_DIM as usize, cell_seed(0x2000, layer, req, pos));
    let as_bf16: Vec<u16> = k_pass.iter().map(|v| f32_to_bf16_rne(*v)).collect();
    let mut payload = vec![0u8; KV_LORA as usize];
    let groups = (KV_LORA / 128) as usize;
    let mut scales = vec![0.0f32; groups];
    act_quant_dynamic_host(
        &as_bf16,
        &mut payload,
        &mut scales,
        1,
        KV_LORA,
        Fp8ScaleFmt::F32,
    )
    .expect("host NoPE quantization");
    let scale_bytes: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
    let rot: Vec<u8> = k_rot
        .iter()
        .flat_map(|v| f32_to_bf16_rne(*v).to_le_bytes())
        .collect();
    (payload, scale_bytes, rot)
}

/// One indexer K row for a full layer, per cell.
fn indexer_row(fi: u32, req: u32, pos: u32) -> Vec<u8> {
    let k = signal(IDX_DIM as usize, cell_seed(0x3000 + fi, fi, req, pos));
    let mut row = vec![0u8; 132];
    encode_row(&k, &mut row).expect("host indexer encode");
    row
}

/// The cells this test writes: two requests, several positions each, spanning a block
/// boundary (`pos = 128`) so the block-table arithmetic is exercised.
fn works() -> Vec<(u32, u32)> {
    vec![(0, 0), (0, 5), (0, 127), (0, 128), (0, 200), (1, 3), (1, 129), (1, 201)]
}

/// Build the host twin: the same cells through `KvHost::write_mla` / `write_indexer_k`.
fn host_twin() -> KvHost {
    let mut host = KvHost::with_blocks(fp8_cfg(), PHYSICAL_BLOCKS).expect("host twin");
    // The same physical tables the device arena attaches, so request 1 is non-identity.
    host.attach_request(REQ_TABLES[0].to_vec()).expect("attach req 0");
    host.attach_request(REQ_TABLES[1].to_vec()).expect("attach req 1");
    for &(req, pos) in &works() {
        for layer in 0..LAYERS {
            let (pass, scale, rot) = mla_row_fp8(layer, req, pos);
            host.write_mla(req, layer, pos, &pass, &scale, &rot)
                .expect("host MLA write");
        }
        for (fi, layer) in FULL_LAYERS.iter().enumerate() {
            let row = indexer_row(fi as u32, req, pos);
            host.write_indexer_k(req, *layer, pos, &row)
                .expect("host indexer write");
        }
    }
    host
}

fn first_byte_difference(a: &[u8], b: &[u8]) -> Option<(usize, u8, u8)> {
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if x != y {
            return Some((i, *x, *y));
        }
    }
    if a.len() != b.len() {
        return Some((a.len().min(b.len()), 0, 0));
    }
    None
}

// ===========================================================================
// Sandbox
// ===========================================================================

/// G-E3-12 layout: the packed MLA row is 656 B with a 16-byte scale segment at offset 512,
/// and `KvHost` writes the scale exactly at `KvGeometry::mla_scale_offset`.
#[test]
fn e3_fp8_kv_row_layout_is_656_with_the_scale_segment() {
    assert_eq!(KvDtype::Fp8E4M3.mla_bytes(), 656);
    assert_eq!(KvDtype::Fp8E4M3.k_pass_bytes(), 512);
    assert_eq!(KvDtype::Fp8E4M3.mla_scale_bytes(), 16);
    assert_eq!(KvDtype::Fp8E4M3.k_rot_bytes(), 128);
    assert_eq!(KvDtype::Fp8E4M3.indexer_row_bytes(), 132);

    let geom = geometry();
    assert_eq!(geom.per_token_mla, 656);
    assert_eq!(geom.mla_segment_offsets(), (0, 512, 528));
    let (layer, pos) = (2u32, 3u32);
    let within = (pos as u64 * LAYERS as u64 + layer as u64) * 656 + 512;
    assert_eq!(
        geom.mla_scale_offset(1, layer, pos).unwrap(),
        geom.block_bytes + within,
        "the scale offset must follow the declared block layout at a non-zero physical block"
    );

    // The host twin must place the scale bytes at that within-block offset.
    let mut host = KvHost::with_blocks(fp8_cfg(), PHYSICAL_BLOCKS).expect("host");
    host.attach_request(vec![0, 1]).expect("attach");
    let (pass, scale, rot) = mla_row_fp8(layer, 0, pos);
    host.write_mla(0, layer, pos, &pass, &scale, &rot).expect("write");
    let block = host.block_bytes(0).expect("block bytes");
    assert_eq!(
        &block[within as usize..within as usize + 16],
        &scale[..],
        "the 16-byte scale segment must sit at the declared offset"
    );
    assert_eq!(block.len(), geom.block_bytes as usize);
    eprintln!(
        "mimo26f-e3-12-layout OK row_bytes=656 pass=512 scale_offset=512 scale_bytes=16 \
         rot=128 indexer_row=132 block_bytes={} layers={LAYERS} full={}",
        geom.block_bytes,
        FULL_LAYERS.len()
    );
}

/// G-E3-12 negative: the legacy FP8 arrangement (512 B NoPE, no scale slot -> 576 B total)
/// must be refused by name, and a geometry that keeps the 656 row but mis-declares the
/// block regions must be refused too.
#[test]
fn e3_fp8_kv_legacy_576_row_is_refused() {
    let legacy = KvGeometry {
        blocks: 4,
        table_stride: 2,
        block_tokens: BLOCK_TOKENS,
        layers: LAYERS,
        full_layers: FULL_LAYERS.len() as u32,
        per_token_mla: 576,
        pass_bytes: 512,
        scale_bytes: 0,
        rot_bytes: 64,
        mla_region_bytes: BLOCK_TOKENS as u64 * LAYERS as u64 * 576,
        row_bytes: 132,
        block_bytes: BLOCK_TOKENS as u64 * LAYERS as u64 * 576
            + BLOCK_TOKENS as u64 * FULL_LAYERS.len() as u64 * 132,
    };
    let err = legacy.validate().expect_err("the legacy 576-byte row must be refused");
    let text = err.to_string();
    assert!(
        text.contains("656") && text.contains("scale"),
        "the legacy refusal must name the 656-byte row and the missing scale slot: {text}"
    );

    // A wrong block-region declaration over the correct 656 row is a different refusal.
    let bad_regions = KvGeometry { mla_region_bytes: 1, ..geometry() };
    assert!(bad_regions.validate().is_err(), "a wrong MLA region must be refused");
    eprintln!("mimo26f-e3-12-legacy OK refused=1 row=576 msg=\"{text}\"");
}

/// G-E3-12 sizing guard: the device block table is `table_stride` requests x
/// `table_stride` u32 entries, so the engine's arena has to hold every request's upload
/// window. This is the pure-Rust twin of `KvDevice::upload_table`'s write window and of
/// the allocation in `KvDevice::new`; it catches the one-row sizing defect (and its class)
/// with no GPU, which is why the byte gate no longer needs hardware to find it.
#[test]
fn e3_fp8_kv_device_table_is_stride_squared() {
    let geom = geometry();
    let stride = TABLE_STRIDE as usize;
    let need = geom.table_bytes();
    assert_eq!(
        need as usize,
        stride * stride * 4,
        "the device table is table_stride rows of table_stride u32 entries"
    );

    // Every request's row window fits the geometry-derived allocation.
    geom.check_table_allocation(need as usize)
        .expect("the stride-squared allocation must hold every request's row");
    for req in 0..geom.table_stride {
        let (off, len) = geom.table_row_window(req).expect("row window");
        assert_eq!(len, stride * 4, "one row is table_stride u32 entries");
        assert!(off + len <= need as usize, "request {req} row must fit");
    }

    // The defect this guard was added for: the old one-row allocation
    // (`table_stride * 4`) covered request 0 only, so request 1's window overran it --
    // exactly the `device write out of range` panic at host.rs:260.
    let one_row = stride * 4;
    let (off1, len1) = geom.table_row_window(1).expect("row window 1");
    assert!(
        off1 + len1 > one_row,
        "the old one-row table ({one_row} B) must not hold request 1's window"
    );
    assert!(
        geom.check_table_allocation(one_row).is_err(),
        "the sizing guard must reject an allocation of one row"
    );
    eprintln!(
        "mimo26f-e3-12-table OK requests={} stride={stride} table_bytes={need} row_bytes={} \
         one_row_refused=1",
        geom.table_stride,
        stride * 4
    );
}

/// G-E3-12 mapping guard (sandbox): `attach_request` takes the **physical** block table
/// while `fill_blocks`/`spill_blocks` take **logical** block ids. For request 1 the two
/// differ (`[2, 3]` vs `[0, 1]`), so mixing them is a mistake the byte layout cannot show
/// until a device run. This proves the meanings are distinct and that passing physical ids
/// where logical ones belong is refused by the same `KvTables` bookkeeping the device path
/// uses, so the class is caught with no GPU.
#[test]
fn e3_fp8_kv_logical_and_physical_blocks_are_distinct() {
    let mut tables = KvTables::new(PHYSICAL_BLOCKS, TABLE_STRIDE, BLOCK_TOKENS).expect("tables");
    tables.attach(&REQ_TABLES[0]).expect("attach req 0");
    let r1 = tables.attach(&REQ_TABLES[1]).expect("attach req 1");
    assert_eq!(r1, 1);

    // Request 1's logical ids are 0,1 and resolve to its physical blocks 2,3.
    let logical = logical_blocks_for(&REQ_TABLES[1]);
    assert_eq!(logical, vec![0, 1], "logical ids are 0..blocks_per_request, not the physical table");
    assert_eq!(
        tables.spill_list(r1, &logical).expect("logical list resolves"),
        REQ_TABLES[1].to_vec()
    );

    // The node failure: the physical table is not a logical list (logical 2 and 3 are
    // unmapped), so it must be refused -- exactly the named error the lane reported.
    assert!(
        tables.spill_list(r1, &REQ_TABLES[1]).is_err(),
        "physical ids must not be accepted where logical ids are required"
    );

    eprintln!(
        "mimo26f-e3-12-mapping OK req1 physical={:?} logical={logical:?} \
         physical_as_logical_refused=1",
        REQ_TABLES[1]
    );
}

/// G-E3-12 host half: the host twin writes several tokens across two requests and reads
/// every segment back byte for byte, with each cell distinct.
#[test]
fn e3_fp8_kv_host_batch_write_and_read_back() {
    let host = host_twin();
    for &(req, pos) in &works() {
        for layer in 0..LAYERS {
            let (pass, scale, rot) = mla_row_fp8(layer, req, pos);
            let mut got_pass = vec![0u8; KV_LORA as usize];
            let mut got_scale = vec![0u8; 16];
            let mut got_rot = vec![0u8; KvDtype::Fp8E4M3.k_rot_bytes() as usize];
            host.read_mla(req, layer, pos, &mut got_pass, &mut got_scale, &mut got_rot)
                .expect("read MLA");
            assert_eq!(got_pass, pass, "req {req} pos {pos} layer {layer}: payload");
            assert_eq!(got_scale, scale, "req {req} pos {pos} layer {layer}: scale segment");
            assert_eq!(got_rot, rot, "req {req} pos {pos} layer {layer}: rot slice");
        }
        for (fi, layer) in FULL_LAYERS.iter().enumerate() {
            let row = indexer_row(fi as u32, req, pos);
            let mut got = vec![0u8; 132];
            host.read_indexer_k(req, *layer, pos, &mut got).expect("read indexer K");
            assert_eq!(got, row, "req {req} pos {pos} layer {layer}: indexer row");
        }
    }
    // The cells must actually differ, otherwise the round trip would pass on a constant.
    let (p0, _, _) = mla_row_fp8(0, 0, 0);
    let (p1, _, _) = mla_row_fp8(0, 0, 1);
    assert_ne!(p0, p1, "adjacent cells must carry different payloads");
    eprintln!(
        "mimo26f-e3-12-host OK requests=2 positions={} write_read=EXACT scale_segment=EXACT",
        works().len()
    );
}

/// The declarations-only refusal: a stub build cannot allocate the device arena.
#[test]
fn e3_fp8_kv_device_is_a_named_refusal_in_stub() {
    if !mimo26f_kernels::is_stub_build() {
        eprintln!("mimo26f-e3-12-stub SKIP: this is a CUDA build; the byte gate is the node line");
        return;
    }
    let err = match KvDevice::new(geometry()) {
        Ok(_) => panic!("a declarations-only build must not produce a device KV arena"),
        Err(e) => e,
    };
    assert!(
        matches!(&err, Fp8Error::Unsupported(m) if m.contains("CUDA build")),
        "the refusal must name the missing CUDA build, got {err:?}"
    );
    eprintln!("mimo26f-e3-12-stub OK refusal=\"device KV requires a CUDA build\"");
}

// ===========================================================================
// Node: device batch write/read vs the host twin, byte for byte
// ===========================================================================

#[test]
fn e3_fp8_kv_batch_device_matches_host_byte_for_byte() {
    if !device_or_skip("kv") {
        return;
    }
    let stream = Stream::new_nonblocking().expect("stream");
    let geom = geometry();

    let mut dev = KvDevice::new(geom).expect("device KV");
    let r0 = dev.attach_request(&REQ_TABLES[0]).expect("attach req 0");
    let r1 = dev.attach_request(&REQ_TABLES[1]).expect("attach req 1");
    assert_eq!((r0, r1), (0, 1));
    let zero = vec![0u8; geom.block_bytes as usize];
    // `fill_blocks` takes logical ids, so derive them from each request's physical table;
    // request 1 maps logical 0,1 -> physical 2,3 and must not be given `[2, 3]`.
    let logical0 = logical_blocks_for(&REQ_TABLES[0]);
    let logical1 = logical_blocks_for(&REQ_TABLES[1]);
    dev.fill_blocks(0, &logical0, &[zero.clone(), zero.clone()]).expect("zero req 0");
    dev.fill_blocks(1, &logical1, &[zero.clone(), zero.clone()]).expect("zero req 1");

    let mut params = dev_buf(16);
    for &(req, pos) in &works() {
        let sp = StepParams { request: req, position: pos, valid_len: pos + 1 };
        params.write(0, &sp.to_le_bytes()).expect("upload params");
        for layer in 0..LAYERS {
            let (pass, scale, rot) = mla_row_fp8(layer, req, pos);
            let mut pd = dev_buf(pass.len());
            let mut sd = dev_buf(scale.len());
            let mut rd = dev_buf(rot.len());
            pd.write(0, &pass).expect("upload payload");
            sd.write(0, &scale).expect("upload scale");
            rd.write(0, &rot).expect("upload rot");
            dev.write_mla_params(&stream, &params, layer, &pd, &sd, &rd)
                .expect("device MLA write");
        }
        for (fi, _layer) in FULL_LAYERS.iter().enumerate() {
            let row = indexer_row(fi as u32, req, pos);
            let mut rowd = dev_buf(row.len());
            rowd.write(0, &row).expect("upload indexer row");
            dev.write_indexer_k_params(&stream, &params, fi as u32, &rowd)
                .expect("device indexer write");
        }
        // The parameter slot is rewritten per cell; order the queued work before the next
        // upload so the write is not raced by the kernels reading the old slot.
        sync_stream(&stream);
    }

    // Read one cell back through the parameter path and check the scale segment exactly.
    let sp = StepParams { request: 0, position: 200, valid_len: 201 };
    params.write(0, &sp.to_le_bytes()).expect("upload params");
    let mut back_pass = dev_buf(512);
    let mut back_scale = dev_buf(16);
    let mut back_rot = dev_buf(128);
    dev.read_mla_params(&stream, &params, 2, &mut back_pass, &mut back_scale, &mut back_rot)
        .expect("device MLA read");
    sync_stream(&stream);
    let (want_pass, want_scale, want_rot) = mla_row_fp8(2, 0, 200);
    let mut got_scale = vec![0u8; 16];
    back_scale.read(0, &mut got_scale).expect("read scale");
    assert_eq!(got_scale, want_scale, "the 16-byte scale segment must round trip byte for byte");
    let mut got_pass = vec![0u8; 512];
    back_pass.read(0, &mut got_pass).expect("read payload");
    assert_eq!(got_pass, want_pass, "the payload must round trip byte for byte");
    let mut got_rot = vec![0u8; 128];
    back_rot.read(0, &mut got_rot).expect("read rot");
    assert_eq!(got_rot, want_rot, "the rot slice must round trip byte for byte");

    // Whole-block comparison against the host twin.
    let host = host_twin();
    for physical in 0..PHYSICAL_BLOCKS {
        let device = dev.read_block(physical).expect("read device block");
        let want = host.block_bytes(physical).expect("read host block");
        if let Some((i, d, h)) = first_byte_difference(&device, want) {
            panic!(
                "mimo26f-e3-12-kv: device block {physical} differs from the host twin at byte {i}: \
                 device=0x{d:02x} host=0x{h:02x} (the batch write must be byte-identical, scale \
                 segment included)"
            );
        }
    }

    // Teeth: zeroing one position's 16-byte scale segment in the host image must break the
    // byte comparison.
    let off = geom.mla_scale_offset(0, 0, 0).unwrap() as usize;
    let mut perturbed0 = host.block_bytes(0).expect("host block 0").to_vec();
    for b in &mut perturbed0[off..off + 16] {
        *b = 0;
    }
    let device0 = dev.read_block(0).expect("read device block");
    let diff = first_byte_difference(&device0, &perturbed0);
    assert!(
        diff.is_some(),
        "a zeroed scale segment must differ from the device arena; if not the byte gate is blind"
    );
    eprintln!("mimo26f-e3-12-kv-perturb OK compare=MISMATCH first_diff={}", diff.unwrap().0);

    eprintln!(
        "mimo26f-e3-12-kv detail requests=2 positions={} layers={LAYERS} full={} block_bytes={} \
         row_bytes=656 scale_bytes=16 host_compare=EXACT",
        works().len(),
        FULL_LAYERS.len(),
        geom.block_bytes
    );
}
