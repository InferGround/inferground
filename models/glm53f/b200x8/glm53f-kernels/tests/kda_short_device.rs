//! GPU test of the KDA kernels for short sequences (one-row decode, the last piece of a prompt,
//! verify rows): with its own output slot a sequence's outputs and new state are, bit for bit,
//! those it gets alone, whatever shares the launch, and the slot it reads is left as it was.
//! Compiles everywhere; run on a CUDA build of a GPU host:
//! `cargo test -p glm53f-kernels --test kda_short_device -- --ignored`.
#![cfg(target_os = "linux")]

use glm53f_kernels::glm53f::flash_ops::kda_splitv_decode;
use glm53f_kernels::host::{DeviceBuf, Event, Stream};

const PROJ: usize = 64 * 128;
const QKV_STRIDE: usize = 24_896;
const CONV_BYTES: usize = 3 * 3 * PROJ * 2;
const SSM_BYTES: usize = 64 * 128 * 128 * 4;
const MAX_SEQS: usize = 32;
const MAX_ROWS: usize = 160;

struct Noise(u64);
impl Noise {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u32 << 23) as f32 - 1.0
    }
    fn bf16(&mut self, n: usize, scale: f32) -> Vec<u8> {
        (0..n).flat_map(|_| (((self.next() * scale).to_bits() >> 16) as u16).to_le_bytes()).collect()
    }
    fn f32(&mut self, n: usize, scale: f32, at: f32) -> Vec<u8> {
        (0..n).flat_map(|_| (at + self.next() * scale).to_le_bytes()).collect()
    }
}
fn dev(bytes: &[u8]) -> DeviceBuf {
    let mut buf = DeviceBuf::alloc(bytes.len().max(16)).unwrap();
    buf.write(0, bytes).unwrap();
    buf
}
fn ints(v: &[i32]) -> DeviceBuf {
    dev(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
}
fn bytes(buf: &DeviceBuf, at: usize, n: usize) -> Vec<u8> {
    let mut out = vec![0u8; n];
    buf.read(at, &mut out).unwrap();
    out
}

/// One sequence of a launch: its number (its rows and its state) and its rows.
#[derive(Clone, Copy)]
struct Seq(usize, usize);

/// What a sequence gets: outputs, new convolution history, new recurrent state.
type Got = (Vec<u8>, Vec<u8>, Vec<u8>);

/// Host copies of the inputs, a row of each per (sequence, row), and the device weights.
struct Inputs {
    qkv: Vec<u8>,
    gate: Vec<u8>,
    o_gate: Vec<u8>,
    conv0: Vec<u8>,
    ssm0: Vec<u8>,
    conv_w: DeviceBuf,
    a_log: DeviceBuf,
    dt_bias: DeviceBuf,
    norm_w: DeviceBuf,
}

/// Rows kept per sequence.
const ROWS: usize = 15;

fn inputs() -> Inputs {
    let mut n = Noise(0x9E37_79B9_7F4A_7C15);
    Inputs {
        qkv: n.bf16(MAX_SEQS * ROWS * QKV_STRIDE, 2.0),
        gate: n.bf16(MAX_SEQS * ROWS * PROJ, 2.0),
        o_gate: n.bf16(MAX_SEQS * ROWS * PROJ, 2.0),
        conv0: n.bf16(MAX_SEQS * CONV_BYTES / 2, 2.0),
        ssm0: n.f32(MAX_SEQS * SSM_BYTES / 4, 0.3, 0.0),
        conv_w: dev(&n.f32(3 * PROJ * 4, 0.6, 0.1)),
        a_log: dev(&n.f32(64, 0.5, 0.0)),
        dt_bias: dev(&n.f32(PROJ, 1.0, -1.0)),
        norm_w: dev(&n.f32(128, 0.2, 1.0)),
    }
}

/// Launch `seqs` together, sequence `i` reading slot `i` and writing slot `MAX_SEQS + i`.
fn launch(stream: &Stream, x: &Inputs, seqs: &[Seq]) -> Vec<Got> {
    let gather = |all: &[u8], row_bytes: usize| -> Vec<u8> {
        seqs.iter()
            .flat_map(|&Seq(s, rows)| all[s * ROWS * row_bytes..(s * ROWS + rows) * row_bytes].iter().copied())
            .collect()
    };
    let state = |all: &[u8], slot_bytes: usize| {
        let mut buf = DeviceBuf::alloc(2 * MAX_SEQS * slot_bytes).unwrap();
        for (i, &Seq(s, _)) in seqs.iter().enumerate() {
            buf.write(i * slot_bytes, &all[s * slot_bytes..(s + 1) * slot_bytes]).unwrap();
        }
        buf
    };
    let mut ends = vec![0i32];
    for &Seq(_, rows) in seqs {
        ends.push(ends.last().unwrap() + rows as i32);
    }
    let total = *ends.last().unwrap() as usize;
    assert!(total <= MAX_ROWS);
    let batch = seqs.len();
    let (qkv, gate) = (dev(&gather(&x.qkv, QKV_STRIDE * 2)), dev(&gather(&x.gate, PROJ * 2)));
    let o_gate = dev(&gather(&x.o_gate, PROJ * 2));
    let (mut conv, mut ssm) = (state(&x.conv0, CONV_BYTES), state(&x.ssm0, SSM_BYTES));
    let mut raw = DeviceBuf::alloc(total * PROJ * 4).unwrap();
    let mut out = DeviceBuf::alloc(total * PROJ * 2).unwrap();
    let longest = seqs.iter().map(|s| s.1).max().unwrap();
    kda_splitv_decode(
        stream,
        &qkv,
        QKV_STRIDE as i32,
        &gate,
        &qkv,
        QKV_STRIDE as i32,
        (3 * PROJ) as i32,
        &o_gate,
        &x.conv_w,
        &x.a_log,
        &x.dt_bias,
        &x.norm_w,
        &mut conv,
        &mut ssm,
        &ints(&(0..batch as i32).collect::<Vec<_>>()),
        &ints(&(0..batch).map(|i| (MAX_SEQS + i) as i32).collect::<Vec<_>>()),
        &ints(&ends),
        &mut raw,
        &mut out,
        batch,
        total,
        -5.0,
        1e-5,
        false,
        if longest <= 4 { 4 } else { 15 },
    )
    .unwrap();
    let done = Event::new_disable_timing().unwrap();
    done.record(stream).unwrap();
    done.sync().unwrap();
    seqs.iter()
        .enumerate()
        .map(|(i, &Seq(s, rows))| {
            assert_eq!(bytes(&conv, i * CONV_BYTES, CONV_BYTES), x.conv0[s * CONV_BYTES..(s + 1) * CONV_BYTES], "history read");
            assert_eq!(bytes(&ssm, i * SSM_BYTES, SSM_BYTES), x.ssm0[s * SSM_BYTES..(s + 1) * SSM_BYTES], "state read");
            let slot = MAX_SEQS + i;
            (
                bytes(&out, ends[i] as usize * PROJ * 2, rows * PROJ * 2),
                bytes(&conv, slot * CONV_BYTES, CONV_BYTES),
                bytes(&ssm, slot * SSM_BYTES, SSM_BYTES),
            )
        })
        .collect()
}

#[test]
#[ignore = "needs a GPU: run with --ignored on a CUDA build"]
fn a_short_sequence_gets_what_it_gets_alone() {
    let stream = Stream::new_nonblocking().unwrap();
    let x = inputs();
    // One row each, then a prompt's last piece beside verify rows. The longest sequence decides
    // which kernel runs, so with more than four rows only that one is compared: alone, the
    // others would take the kernel for up to four rows.
    for longest in [1, 4, 7, 15] {
        for batch in [1, 2, 3, 4, 8, 16, 32] {
            let seqs: Vec<Seq> =
                (0..batch).map(|s| Seq(s, if s == 0 { longest } else { longest.min(4) })).collect();
            let together = launch(&stream, &x, &seqs);
            for (i, got) in together.iter().enumerate() {
                if i > 0 && longest > 4 {
                    continue;
                }
                let alone = launch(&stream, &x, &seqs[i..=i]);
                assert!(*got == alone[0], "longest {longest}, {batch} sequences: sequence {i} differs from alone");
            }
        }
    }
}
