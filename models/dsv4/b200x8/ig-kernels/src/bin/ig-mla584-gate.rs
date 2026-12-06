//! E3 real-machine gate for the N1 584 B fp8_ds_mla store slice.
//!
//! Runs the default-off 584 B store on a device and compares the readback with
//! the frozen N0 byte vectors, byte for byte.  One compact JSON line per run;
//! non-zero exit on any failure.  The payload
//! (scripts/dsv4/stage2-n1-mla584-e3-payload.sh) drives the arms and merges
//! their JSON into result.json.
//!
//! Modes:
//!   arm-a            IG_KV_MLA584=1: single 584 B pool, 18 vectors stored at
//!                    pos0 (default 13) with row_stride (default 640, i.e.
//!                    padded > 584 so the addressing legs are exercised),
//!                    D2H readback, byte compare, host-twin compare, U1 probe
//!                    and three negative ABI-shape controls.
//!   arm-b            control arm with the switch unset: the 584 B pool must not
//!                    exist, and the legacy device gates (mla_selftest,
//!                    paged_kv_selftest) must still pass.
//!   --check-vectors  pure CPU: parse the frozen vectors and print the embedded
//!                    FNV-1a the payload compares against the on-disk file.
//!
//! ig_no_cuda builds print SKIP for the two device arms: the kernel symbols are
//! declarations-only there and cannot be linked.
//!
//! English-only code (gate: scripts/check-code-english.sh).

const NOPE_DIM: usize = 448;
const ROPE_DIM: usize = 64;
const ROW_DIM: usize = NOPE_DIM + ROPE_DIM;
const ROW_BYTES: usize = 584;
/// vLLM ue8m0 scale byte for the 1e-4 floor (scale 2^-22).
const PAD_BYTE: u8 = 0;
const POOL_FILL: u8 = 0xAA;

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Lower-case hex of a byte slice (the dump artifact).
fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Lower-case hex of the f32 bit patterns of a value slice.
fn hex_f32(values: &[f32]) -> String {
    let mut s = String::with_capacity(values.len() * 8);
    for v in values {
        s.push_str(&format!("{:08x}", v.to_bits()));
    }
    s
}

fn fail(mode: &str, reason: &str) -> ! {
    println!("{{\"mode\":\"{mode}\",\"verdict\":\"FAIL\",\"reason\":\"{reason}\"}}");
    std::process::exit(1);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = args.first().cloned().unwrap_or_else(|| "arm-a".to_string());
    match mode.as_str() {
        "--check-vectors" => check_vectors(),
        "arm-a" | "arm-b" => device_main(&mode),
        other => {
            println!("{{\"verdict\":\"FAIL\",\"reason\":\"unknown mode {other}\"}}");
            std::process::exit(2);
        }
    }
}

/// CPU-only: the vectors parse, have the frozen widths, and the FNV-1a of the
/// embedded copy is what the payload recomputes from the on-disk file.
fn check_vectors() {
    match ig_kernels::mla584::load_vectors() {
        Ok(vecs) => {
            let widths_ok = vecs.iter().all(|v| {
                v.row.len() == ROW_BYTES && v.nope.len() == NOPE_DIM && v.rope.len() == ROPE_DIM
            });
            let ok = widths_ok && vecs.len() >= 16;
            println!(
                "{{\"mode\":\"check-vectors\",\"vectors\":{},\"row_bytes\":{ROW_BYTES},\"widths_ok\":{widths_ok},\"fnv_embedded\":\"0x{:016x}\",\"verdict\":\"{}\"}}",
                vecs.len(),
                ig_kernels::mla584::vectors_fnv1a(),
                if ok { "PASS" } else { "FAIL" }
            );
            std::process::exit(if ok { 0 } else { 1 });
        }
        Err(e) => fail("check-vectors", &format!("vector parse: {e}")),
    }
}

#[cfg(ig_no_cuda)]
fn device_main(mode: &str) {
    println!(
        "{{\"mode\":\"{mode}\",\"gate\":\"{}\",\"verdict\":\"SKIP\",\"reason\":\"ig_no_cuda\"}}",
        if ig_kernels::mla584::enabled() { "on" } else { "off" }
    );
}

#[cfg(ig_no_cuda)]
fn arm_a() {}
#[cfg(ig_no_cuda)]
fn arm_b() {}

#[cfg(not(ig_no_cuda))]
fn device_main(mode: &str) {
    if mode == "arm-a" {
        arm_a();
    } else {
        arm_b();
    }
}

/// arm-a: store the frozen vectors and compare the device bytes.
#[cfg(not(ig_no_cuda))]
fn arm_a() {
    use ig_kernels::mla584;
    if !mla584::enabled() {
        fail("arm-a", "IG_KV_MLA584 is not 1");
    }
    let vecs = match mla584::load_vectors() {
        Ok(v) => v,
        Err(e) => fail("arm-a", &format!("vector parse: {e}")),
    };
    let pos0 = env_usize("MLA584_POS0", 13) as u32;
    let stride = env_usize("MLA584_ROW_STRIDE", 640).max(ROW_BYTES);
    let rows = env_usize("MLA584_ROWS", 64).max(pos0 as usize + vecs.len());
    let n_tok = vecs.len() as u32;
    let pool_bytes = rows * stride;

    let mut pool = match ig_kernels::DeviceBuf::alloc(pool_bytes) {
        Ok(b) => b,
        Err(e) => fail("arm-a", &format!("pool alloc: {e:?}")),
    };
    if let Err(e) = pool.write(0, &vec![POOL_FILL; pool_bytes]) {
        fail("arm-a", &format!("pool fill: {e:?}"));
    }
    let mut input = vec![0f32; vecs.len() * ROW_DIM];
    for (i, v) in vecs.iter().enumerate() {
        input[i * ROW_DIM..i * ROW_DIM + NOPE_DIM].copy_from_slice(&v.nope);
        input[i * ROW_DIM + NOPE_DIM..(i + 1) * ROW_DIM].copy_from_slice(&v.rope);
    }
    let mut src = match ig_kernels::DeviceBuf::alloc(input.len() * 4) {
        Ok(b) => b,
        Err(e) => fail("arm-a", &format!("input alloc: {e:?}")),
    };
    if let Err(e) = src.write(0, ig_kernels::as_bytes(&input)) {
        fail("arm-a", &format!("input upload: {e:?}"));
    }

    if let Err(e) = ig_kernels::mla_store_compact_kv_584(
        &mut pool,
        &src,
        pos0,
        n_tok,
        rows as u32,
        ROW_DIM as u32,
        NOPE_DIM as u32,
        ROPE_DIM as u32,
        stride as u64,
    ) {
        fail("arm-a", &format!("store launch: {e:?}"));
    }
    if let Err(e) = ig_kernels::sync() {
        fail("arm-a", &format!("sync: {e:?}"));
    }
    let mut got = vec![0u8; pool_bytes];
    if let Err(e) = pool.read(0, &mut got) {
        fail("arm-a", &format!("readback: {e:?}"));
    }

    // Compare every frozen vector byte for byte, and compare the device bytes
    // with the Rust host twin (mla584::enc_row) on the same inputs.
    let mut pass = 0usize;
    let mut fail_v: Vec<&str> = Vec::new();
    let mut diff_bytes = 0usize;
    let mut host_twin_pass = 0usize;
    let mut host_twin_fail: Vec<&str> = Vec::new();
    let mut extracted = Vec::with_capacity(vecs.len() * ROW_BYTES);
    // Field-resolved diff counters: which part of the frozen row diverges.
    // Needed because the first E3 attempt could only report a total.
    let (mut d_nope, mut d_rope, mut d_scale) = (0usize, 0usize, 0usize);
    let mut detail: Vec<String> = Vec::new();
    // MLA584_DUMP=<path>: write the device rows as TSV so the readback can be
    // diffed offline byte for byte (the narrow fetch picks up .tsv).
    let dump_path = std::env::var("MLA584_DUMP").ok();
    let mut dump = String::new();
    for (i, v) in vecs.iter().enumerate() {
        let off = (pos0 as usize + i) * stride;
        let row = &got[off..off + ROW_BYTES];
        extracted.extend_from_slice(row);
        let d = (0..ROW_BYTES).filter(|&k| row[k] != v.row[k]).count();
        if d == 0 {
            pass += 1;
        } else {
            diff_bytes += d;
            fail_v.push(&v.id);
            let (mut a, mut b, mut c) = (0usize, 0usize, 0usize);
            for k in 0..NOPE_DIM {
                if row[k] != v.row[k] {
                    a += 1;
                }
            }
            for k in 0..ROPE_DIM * 2 {
                if row[NOPE_DIM + k] != v.row[NOPE_DIM + k] {
                    b += 1;
                }
            }
            for k in 0..8 {
                if row[NOPE_DIM + ROPE_DIM * 2 + k] != v.row[NOPE_DIM + ROPE_DIM * 2 + k] {
                    c += 1;
                }
            }
            d_nope += a;
            d_rope += b;
            d_scale += c;
            detail.push(format!("{}:nope={a},rope={b},scale={c}", v.id));
        }
        if dump_path.is_some() {
            dump.push_str(&format!(
                "{}\t{}\t{}\t{}\t{}\t{}\n",
                v.id,
                pos0 as usize + i,
                hex_f32(&v.nope),
                hex_f32(&v.rope),
                hex(row),
                hex(&v.row)
            ));
        }
        let twin = mla584::enc_row(&v.nope, &v.rope);
        if twin[..] == row[..] {
            host_twin_pass += 1;
        } else {
            host_twin_fail.push(&v.id);
        }
    }
    if let (Some(path), false) = (dump_path, dump.is_empty()) {
        let header = format!(
            "# mla584-dump v1 mode=arm-a pos0={pos0} row_stride={stride} rows={rows} pool_bytes={pool_bytes}\n"
        );
        let cols = "# columns: id\trow_index\tnope_hex[448 f32]\trope_hex[64 f32]\tdevice_hex[584]\texpected_hex[584]\n";
        if let Err(e) = std::fs::write(&path, format!("{header}{cols}{dump}")) {
            fail("arm-a", &format!("dump write {path}: {e}"));
        }
    }
    // Overrun guards: the intra-row padding of every written row and every
    // byte outside the written rows must still carry the fill pattern.
    let mut pad_untouched = true;
    for i in 0..vecs.len() {
        let off = (pos0 as usize + i) * stride + ROW_BYTES;
        if got[off..off + (stride - ROW_BYTES)].iter().any(|&b| b != POOL_FILL) {
            pad_untouched = false;
        }
    }
    let mut outside_untouched = true;
    for r in 0..rows {
        if r >= pos0 as usize && r < pos0 as usize + vecs.len() {
            continue;
        }
        let off = r * stride;
        if got[off..off + stride].iter().any(|&b| b != POOL_FILL) {
            outside_untouched = false;
        }
    }
    // U1: the frozen V003 vector stores -0.0 at NoPE dims 3 and 64 and a whole
    // -0.0 RoPE tail, so the readback pins the hardware sign of zero.
    let u1_neg_zero = vecs.iter().position(|v| v.id.starts_with("V003")).map_or(false, |i| {
        let off = (pos0 as usize + i) * stride;
        got[off + 3] == 0x80 && got[off + 64] == 0x80 && got[off + 448] == 0x00 && got[off + 449] == 0x80
    });
    // Negative controls: the C ABI must reject shapes that violate the frozen
    // contract instead of storing a silently wrong row.
    let bad = [
        ("rope_dim", ig_kernels::mla_store_compact_kv_584(&mut pool, &src, pos0, n_tok, rows as u32, ROW_DIM as u32, NOPE_DIM as u32, 32, stride as u64)),
        ("overflow", ig_kernels::mla_store_compact_kv_584(&mut pool, &src, (rows as u32) - 2, n_tok, rows as u32, ROW_DIM as u32, NOPE_DIM as u32, ROPE_DIM as u32, stride as u64)),
        ("stride", ig_kernels::mla_store_compact_kv_584(&mut pool, &src, pos0, n_tok, rows as u32, ROW_DIM as u32, NOPE_DIM as u32, ROPE_DIM as u32, (ROW_BYTES - 1) as u64)),
    ];
    let guard_pass = bad.iter().filter(|(_, r)| r.is_err()).count();
    let guard_names: Vec<&str> = bad.iter().filter(|(_, r)| r.is_ok()).map(|(n, _)| *n).collect();

    let ok = pass == vecs.len()
        && diff_bytes == 0
        && host_twin_pass == vecs.len()
        && pad_untouched
        && outside_untouched
        && guard_pass == bad.len()
        && u1_neg_zero;
    println!(
        "{{\"mode\":\"arm-a\",\"gate\":\"on\",\"vectors\":{},\"pos0\":{pos0},\"row_stride\":{stride},\"rows\":{rows},\"pool_bytes\":{pool_bytes},\"vector_pass\":{pass},\"vector_fail\":{},\"diff_bytes\":{diff_bytes},\"host_twin_pass\":{host_twin_pass},\"host_twin_fail\":{},\"pad_untouched\":{pad_untouched},\"outside_untouched\":{outside_untouched},\"abi_guard_pass\":{guard_pass},\"abi_guard_failed\":\"{}\",\"diff_nope\":{},\"diff_rope\":{},\"diff_scale\":{},\"diff_detail\":\"{}\",\"u1_neg_zero\":{u1_neg_zero},\"u5_device_eq_frozen\":{},\"u5_device_eq_host_twin\":{},\"fnv_row_bytes\":\"0x{:016x}\",\"pad_byte\":{PAD_BYTE},\"failed_ids\":\"{}\",\"verdict\":\"{}\"}}",
        vecs.len(),
        fail_v.len(),
        host_twin_fail.len(),
        guard_names.join(","),
        d_nope,
        d_rope,
        d_scale,
        detail.join(";"),
        diff_bytes == 0,
        host_twin_fail.is_empty(),
        mla584::fnv1a(&extracted),
        fail_v.join(","),
        if ok { "PASS" } else { "FAIL" }
    );
    std::process::exit(if ok { 0 } else { 1 });
}

/// arm-b: with the switch unset there is no 584 B pool, and the legacy device
/// gates must still pass (default path unchanged on hardware).
#[cfg(not(ig_no_cuda))]
fn arm_b() {
    if ig_kernels::mla584::enabled() {
        fail("arm-b", "IG_KV_MLA584 must be unset for the control arm");
    }
    let mla = ig_kernels::mla_selftest();
    let paged = ig_kernels::paged_kv_selftest();
    let ok = mla && paged;
    println!(
        "{{\"mode\":\"arm-b\",\"gate\":\"off\",\"gate_enabled\":false,\"mla584_pool_bytes\":0,\"mla_selftest\":{mla},\"paged_kv_selftest\":{paged},\"verdict\":\"{}\"}}",
        if ok { "PASS" } else { "FAIL" }
    );
    std::process::exit(if ok { 0 } else { 1 });
}
