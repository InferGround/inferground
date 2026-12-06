//! Opt-in, one-shot host snapshots of the first real decode attention call.

use std::cell::RefCell;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::path::Path;
use std::rc::Rc;

use ds41f_sys::abi::{dtype, Tensor};
use serde_json::{json, Value};

use super::MlaDecodeArgs;

#[path = "first_decode_attention_audit/l24.rs"]
pub(crate) mod l24;

const ENV: &str = "DS41F_FIRST_DECODE_ATTN_AUDIT";
const MAX_BYTES: usize = 2 * 1024 * 1024;

thread_local! {
    static ACTIVE: RefCell<Option<State>> = const { RefCell::new(None) };
}

struct State {
    phase: Phase,
}

enum Phase {
    Pending,
    Reading,
    Complete(Snapshot),
}

pub(crate) struct RunScope {
    active: bool,
    // The scope and its thread-local snapshot may not move to another thread.
    _thread: PhantomData<Rc<()>>,
}

struct Point {
    name: &'static str,
    shape: Vec<i64>,
    stride: Vec<i64>,
    dtype: &'static str,
    data: Vec<u8>,
}

pub(crate) struct Pending {
    points: Vec<Point>,
    parameters: Value,
}

struct Snapshot {
    points: Vec<Point>,
    parameters: Value,
}

fn parse(value: Option<&str>) -> Result<bool, String> {
    match value {
        None | Some("" | "0" | "off" | "false") => Ok(false),
        Some("1" | "on" | "true") => Ok(true),
        Some(_) => Err(format!("{ENV} must be 0 or 1")),
    }
}

pub(crate) fn begin(
    prompt: usize,
    generated: usize,
    layers: usize,
    replay: bool,
    graph: bool,
    cpu_export: bool,
) -> Result<RunScope, String> {
    let value = match std::env::var(ENV) {
        Ok(value) => Some(value),
        Err(std::env::VarError::NotPresent) => None,
        Err(_) => return Err(format!("{ENV} must be valid UTF-8")),
    };
    begin_with(
        parse(value.as_deref())?,
        prompt,
        generated,
        layers,
        replay,
        graph,
        cpu_export,
    )
}

fn begin_with(
    enabled: bool,
    prompt: usize,
    generated: usize,
    layers: usize,
    replay: bool,
    graph: bool,
    cpu_export: bool,
) -> Result<RunScope, String> {
    if !enabled {
        return Ok(RunScope {
            active: false,
            _thread: PhantomData,
        });
    }
    if (prompt, generated, layers) != (512, 16, 40) || !replay || graph || !cpu_export {
        return Err(
            "first decode attention audit requires N512/16/40 replay, graph off and CPU export"
                .into(),
        );
    }
    ACTIVE.with(|slot| {
        let mut slot = slot.borrow_mut();
        if slot.is_some() {
            return Err("first decode attention audit scope is not reentrant".into());
        }
        *slot = Some(State {
            phase: Phase::Pending,
        });
        Ok(RunScope {
            active: true,
            _thread: PhantomData,
        })
    })
}

impl Drop for RunScope {
    fn drop(&mut self) {
        if self.active {
            ACTIVE.with(|slot| *slot.borrow_mut() = None);
        }
    }
}

impl RunScope {
    pub(crate) fn write_to(mut self, out: &Path) -> Result<(), String> {
        if !self.active {
            return Ok(());
        }
        let state = ACTIVE.with(|slot| slot.borrow_mut().take());
        self.active = false;
        let snapshot = match state.map(|state| state.phase) {
            Some(Phase::Complete(snapshot)) => snapshot,
            _ => return Err("first decode attention audit has no completed native call".into()),
        };
        let parent = out
            .canonicalize()
            .map_err(|e| format!("audit parent: {e}"))?;
        if !parent.is_dir()
            || std::fs::symlink_metadata(out)
                .map_err(|e| e.to_string())?
                .file_type()
                .is_symlink()
        {
            return Err("first decode attention audit parent must be a real directory".into());
        }
        let root = parent.join("first-decode-attention-operands");
        std::fs::create_dir(&root).map_err(|e| format!("create audit directory: {e}"))?;
        let mut points = Vec::new();
        for point in snapshot.points {
            let path = root.join(format!("{}.bin", point.name));
            std::fs::write(&path, &point.data).map_err(|e| format!("write audit point: {e}"))?;
            points.push(json!({"name": point.name, "shape": point.shape, "stride": point.stride,
                "dtype": point.dtype, "bytes": point.data.len(), "sha256": crate::tapio::sha256_hex(&point.data), "path": path}));
        }
        let report = json!({"state": "ACTUAL_FIRST_DECODE_ATTENTION_OPERANDS_EXPORTED", "layer": 0,
            "prompt_n": 512, "absolute_position": 512, "decode_step": 0, "points": points,
            "parameters": snapshot.parameters, "first_native_call_only": true,
            "only_referenced_initialized_SWA_records": true, "logical_SF_only": true,
            "new_gpu_arithmetic": false, "new_gpu_reads": true, "measurement_only": true,
            "qualification": false, "performance_qualification": false});
        let mut raw = serde_json::to_vec_pretty(&report).map_err(|e| e.to_string())?;
        raw.push(b'\n');
        std::fs::write(root.join("manifest.json"), raw)
            .map_err(|e| format!("write audit manifest: {e}"))
    }
}

fn kind(value: i32) -> Result<(usize, &'static str), String> {
    match value {
        dtype::BF16 => Ok((2, "torch.bfloat16")),
        dtype::F32 => Ok((4, "torch.float32")),
        dtype::I32 => Ok((4, "torch.int32")),
        dtype::FP8_E4M3 => Ok((1, "torch.float8_e4m3fn")),
        dtype::U8 => Ok((1, "torch.uint8")),
        _ => Err("unsupported first decode audit dtype".into()),
    }
}

fn descriptor(pointer: *const Tensor) -> Result<Tensor, String> {
    if pointer.is_null() {
        return Err("null first decode audit descriptor".into());
    }
    // SAFETY: the caller's live MlaDecodePlan owns every descriptor through this call.
    let value = unsafe { *pointer };
    ranges(&value)?;
    Ok(value)
}

fn ranges(tensor: &Tensor) -> Result<Vec<(usize, usize)>, String> {
    if tensor.data.is_null() || !(1..=4).contains(&tensor.ndim) {
        return Err("invalid first decode audit tensor".into());
    }
    let (width, _) = kind(tensor.dtype)?;
    let rank = tensor.ndim as usize;
    let mut elements = 1usize;
    for index in 0..rank {
        let size = usize::try_from(tensor.shape[index]).map_err(|_| "negative audit extent")?;
        if size == 0 || tensor.stride[index] < 0 || (size > 1 && tensor.stride[index] == 0) {
            return Err("invalid first decode audit extent or stride".into());
        }
        elements = elements.checked_mul(size).ok_or("audit element overflow")?;
    }
    if elements.checked_mul(width).ok_or("audit byte overflow")? > MAX_BYTES {
        return Err("first decode audit tensor exceeds its bounded logical size".into());
    }
    let mut result: Vec<(usize, usize)> = Vec::new();
    for ordinal in 0..elements {
        let mut remaining = ordinal;
        let mut offset = 0usize;
        for dimension in (0..rank).rev() {
            let size = tensor.shape[dimension] as usize;
            let part = (remaining % size)
                .checked_mul(tensor.stride[dimension] as usize)
                .ok_or("audit stride overflow")?;
            offset = offset.checked_add(part).ok_or("audit offset overflow")?;
            remaining /= size;
        }
        offset = offset
            .checked_mul(width)
            .ok_or("audit byte offset overflow")?;
        (tensor.data as usize)
            .checked_add(offset)
            .and_then(|p| p.checked_add(width))
            .ok_or("audit address overflow")?;
        match result.last_mut() {
            Some((start, len)) if start.checked_add(*len) == Some(offset) => *len += width,
            _ => result.push((offset, width)),
        }
    }
    Ok(result)
}

fn dense(
    name: &'static str,
    tensor: &Tensor,
    read: &mut impl FnMut(*const c_void, usize) -> Result<Vec<u8>, String>,
) -> Result<Point, String> {
    let mut data = Vec::new();
    for (offset, len) in ranges(tensor)? {
        let address = (tensor.data as usize)
            .checked_add(offset)
            .ok_or("audit address overflow")?;
        let part = read(address as *const c_void, len)?;
        if part.len() != len {
            return Err("first decode audit read was truncated".into());
        }
        data.extend_from_slice(&part);
    }
    let rank = tensor.ndim as usize;
    Ok(Point {
        name,
        shape: tensor.shape[..rank].to_vec(),
        stride: tensor.stride[..rank].to_vec(),
        dtype: kind(tensor.dtype)?.1,
        data,
    })
}

fn require(tensor: &Tensor, shape: &[i64], dtype: i32) -> Result<(), String> {
    if tensor.ndim as usize != shape.len()
        || &tensor.shape[..shape.len()] != shape
        || tensor.dtype != dtype
    {
        return Err("first decode audit tensor geometry differs from the admitted workload".into());
    }
    Ok(())
}

fn collect_inputs(
    args: &MlaDecodeArgs,
    read: &mut impl FnMut(*const c_void, usize) -> Result<Vec<u8>, String>,
) -> Result<Pending, String> {
    if !args.sm_scale.is_finite()
        || args.sm_scale <= 0.0
        || !args.rms_norm_eps.is_finite()
        || args.rms_norm_eps < 0.0
        || (
            args.d_v,
            args.rope_dim,
            args.n_wv_group,
            args.num_per_channels,
        ) != (512, 64, 8, 32)
    {
        return Err("first decode audit scalar geometry differs from the admitted workload".into());
    }
    if !args.topk_length.is_null()
        || !args.extra_kv.is_null()
        || !args.extra_indices.is_null()
        || !args.extra_topk_length.is_null()
    {
        return Err("first decode audit admits only the L00 pure SWA call".into());
    }
    let q = descriptor(args.q)?;
    let cache = descriptor(args.kv)?;
    let indices = descriptor(args.indices)?;
    let sink = descriptor(args.attn_sink)?;
    let positions = descriptor(args.token_positions)?;
    let rope = descriptor(args.cos_sin_cache)?;
    require(&q, &[1, 64, 512], dtype::BF16)?;
    require(&indices, &[1, 128], dtype::I32)?;
    require(&sink, &[64], dtype::F32)?;
    require(&positions, &[1], dtype::I32)?;
    if cache.ndim != 4
        || cache.shape[1..] != [129, 1, 528]
        || cache.dtype != dtype::FP8_E4M3
        || cache.stride[3] != 1
        || cache.stride[1] != 528
    {
        return Err("first decode audit requires the 129-row FP8 SWA record geometry".into());
    }
    if rope.ndim != 2 || rope.shape[0] <= 512 || rope.shape[1] != 64 || rope.dtype != dtype::F32 {
        return Err("first decode audit RoPE table does not cover position512".into());
    }
    // Validate every output descriptor before reading any input pointer.
    for (pointer, elements, expected) in [
        (args.out_fp8 as *const Tensor, 32768, dtype::FP8_E4M3),
        (args.out_sf as *const Tensor, 256, dtype::I32),
        (args.lse as *const Tensor, 64, dtype::F32),
    ] {
        let tensor = descriptor(pointer)?;
        let count = tensor.shape[..tensor.ndim as usize].iter().product::<i64>();
        if tensor.dtype != expected || count != elements {
            return Err("first decode audit output geometry differs".into());
        }
    }
    let index_point = dense("op_indices", &indices, read)?;
    let values: Vec<i32> = index_point
        .data
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    if values.len() != 128
        || values
            .iter()
            .any(|&v| v < 0 || i64::from(v) >= cache.shape[0] * 129)
    {
        return Err("first decode audit index is outside its allocated SWA slot".into());
    }
    let state = values[0] / 129;
    let mut unique = values.clone();
    unique.sort_unstable();
    unique.dedup();
    if unique.len() != 128 || values.iter().any(|&v| v / 129 != state) {
        return Err("first decode audit indices do not name one complete live SWA window".into());
    }
    let position = dense("op_positions", &positions, read)?;
    if position.data.as_slice() != 512i32.to_le_bytes() {
        return Err("first decode audit position is not512".into());
    }
    let mut points = vec![
        dense("op_q", &q, read)?,
        index_point,
        dense("op_sink", &sink, read)?,
        position,
    ];
    let mut row = rope;
    let offset = (512usize)
        .checked_mul(rope.stride[0] as usize)
        .and_then(|v| v.checked_mul(4))
        .ok_or("audit RoPE offset overflow")?;
    row.data = (rope.data as usize)
        .checked_add(offset)
        .ok_or("audit RoPE address overflow")? as *mut c_void;
    row.shape[0] = 1;
    points.push(dense("op_rope_rows", &row, read)?);
    let mut records = Vec::with_capacity(128 * 528);
    for &index in &values {
        let block = (index / 129) as usize;
        let slot = (index % 129) as usize;
        let offset = block
            .checked_mul(cache.stride[0] as usize)
            .and_then(|v| slot.checked_mul(528).and_then(|s| v.checked_add(s)))
            .ok_or("audit cache offset overflow")?;
        let address = (cache.data as usize)
            .checked_add(offset)
            .ok_or("audit cache address overflow")?;
        let data = read(address as *const c_void, 528)?;
        if data.len() != 528 {
            return Err("first decode audit packed record was truncated".into());
        }
        records.extend_from_slice(&data);
    }
    points.push(Point {
        name: "op_kv_selected",
        shape: vec![1, 128, 528],
        stride: vec![128 * 528, 528, 1],
        dtype: "torch.uint8",
        data: records,
    });
    let metadata = |t: &Tensor| json!({"shape": &t.shape[..t.ndim as usize], "stride": &t.stride[..t.ndim as usize], "dtype": kind(t.dtype).unwrap().1});
    let parameters = json!({"cache": metadata(&cache), "query": metadata(&q), "rope_cache": metadata(&rope),
        "state_slot": state, "indices_values": values, "softmax_scale": args.sm_scale, "sm_scale_bits": format!("{:08x}",args.sm_scale.to_bits()),
        "rms_norm_eps": args.rms_norm_eps, "eps_bits": format!("{:08x}",args.rms_norm_eps.to_bits()), "head_dim_v": args.d_v,
        "enable_q_norm": args.enable_q_norm, "is_rope_neox_style": args.is_rope_neox_style, "rope_dim": args.rope_dim,
        "n_wv_group": args.n_wv_group, "num_per_channels": args.num_per_channels,
        "use_tma_aligned_col_major_sf": args.use_tma_aligned_col_major_sf, "round_sf": args.round_sf,
        "use_packed_ue8m0": args.use_packed_ue8m0, "topk_length_none": true, "extra_cache_none": true});
    Ok(Pending { points, parameters })
}

pub(crate) fn before(args: &MlaDecodeArgs) -> Result<Option<Pending>, String> {
    before_with(
        args,
        crate::cudamem::capture_active(),
        &mut crate::copystage::download,
    )
}

fn before_with(
    args: &MlaDecodeArgs,
    capturing: bool,
    read: &mut impl FnMut(*const c_void, usize) -> Result<Vec<u8>, String>,
) -> Result<Option<Pending>, String> {
    let needed = ACTIVE.with(|slot| {
        let mut slot = slot.borrow_mut();
        match slot.as_mut().map(|state| &mut state.phase) {
            None | Some(Phase::Complete(_)) => Ok(false),
            Some(Phase::Reading) => Err("first decode audit native call is reentrant".to_owned()),
            Some(phase @ Phase::Pending) => {
                if capturing {
                    return Err(
                        "first decode attention audit cannot read during capture".to_owned()
                    );
                }
                *phase = Phase::Reading;
                Ok(true)
            }
        }
    })?;
    if needed {
        collect_inputs(args, read).map(Some)
    } else {
        Ok(None)
    }
}

pub(crate) fn after(pending: Option<Pending>, args: &MlaDecodeArgs) -> Result<(), String> {
    after_with(pending, args, &mut crate::copystage::download)
}

fn after_with(
    pending: Option<Pending>,
    args: &MlaDecodeArgs,
    read: &mut impl FnMut(*const c_void, usize) -> Result<Vec<u8>, String>,
) -> Result<(), String> {
    let Some(mut pending) = pending else {
        return Ok(());
    };
    for (name, pointer) in [
        ("context", args.out_fp8),
        ("context_sf", args.out_sf),
        ("lse", args.lse),
    ] {
        pending
            .points
            .push(dense(name, &descriptor(pointer)?, read)?);
    }
    ACTIVE.with(|slot| {
        let mut slot = slot.borrow_mut();
        let state = slot
            .as_mut()
            .ok_or("first decode audit lost its run scope")?;
        if !matches!(state.phase, Phase::Reading) {
            return Err("first decode audit completion state differs".into());
        }
        state.phase = Phase::Complete(Snapshot {
            points: pending.points,
            parameters: pending.parameters,
        });
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) struct Fixture {
        pub(super) buffers: Vec<Vec<u8>>,
        pub(super) descriptors: Vec<Box<Tensor>>,
    }

    impl Fixture {
        pub(super) fn new() -> Self {
            let mut value = Self {
                buffers: Vec::new(),
                descriptors: Vec::new(),
            };
            let mut add =
                |data: Vec<u8>, shape: [i64; 4], stride: [i64; 4], ndim: i32, kind: i32| {
                    value.buffers.push(data);
                    let pointer = value.buffers.last_mut().unwrap().as_mut_ptr().cast();
                    value.descriptors.push(Box::new(Tensor {
                        data: pointer,
                        shape,
                        stride,
                        ndim,
                        dtype: kind,
                    }));
                };
            add(
                [0x80, 0x3f].repeat(32768),
                [1, 64, 512, 0],
                [32768, 512, 1, 0],
                3,
                dtype::BF16,
            );
            let mut cache = vec![0xa5; 3 * 68640];
            for row in 0..129 {
                for col in 0..528 {
                    cache[68640 + row * 528 + col] = ((row * 7 + col) % 251) as u8;
                }
            }
            add(
                cache,
                [3, 129, 1, 528],
                [68640, 528, 528, 1],
                4,
                dtype::FP8_E4M3,
            );
            let indices: Vec<u8> = [127, 128]
                .into_iter()
                .chain(0..126)
                .flat_map(|n| (n + 129i32).to_le_bytes())
                .collect();
            add(indices, [1, 128, 0, 0], [128, 1, 0, 0], 2, dtype::I32);
            add(
                1f32.to_le_bytes().repeat(64),
                [64, 0, 0, 0],
                [1, 0, 0, 0],
                1,
                dtype::F32,
            );
            add(
                512i32.to_le_bytes().to_vec(),
                [1, 0, 0, 0],
                [1, 0, 0, 0],
                1,
                dtype::I32,
            );
            add(
                vec![0; 513 * 64 * 4],
                [513, 64, 0, 0],
                [64, 1, 0, 0],
                2,
                dtype::F32,
            );
            add(
                vec![0x38; 32768],
                [1, 8, 4096, 0],
                [32768, 4096, 1, 0],
                3,
                dtype::FP8_E4M3,
            );
            let mut sf = vec![0xa5; 4096];
            for row in 0..64 {
                for col in 0..4 {
                    sf[(row + col * 128) * 4..(row + col * 128) * 4 + 4].fill(0x7f);
                }
            }
            add(sf, [1, 64, 4, 0], [4096, 1, 128, 0], 3, dtype::I32);
            add(vec![0; 256], [1, 64, 0, 0], [64, 1, 0, 0], 2, dtype::F32);
            value
        }

        pub(super) fn args(&self) -> MlaDecodeArgs {
            let pointer = |index: usize| self.descriptors[index].as_ref() as *const Tensor;
            MlaDecodeArgs {
                q: pointer(0),
                kv: pointer(1),
                indices: pointer(2),
                attn_sink: pointer(3),
                token_positions: pointer(4),
                cos_sin_cache: pointer(5),
                out_fp8: pointer(6) as *mut Tensor,
                out_sf: pointer(7) as *mut Tensor,
                lse: pointer(8) as *mut Tensor,
                topk_length: std::ptr::null(),
                extra_kv: std::ptr::null(),
                extra_indices: std::ptr::null(),
                extra_topk_length: std::ptr::null(),
                sm_scale: 1.0 / 512f32.sqrt(),
                rms_norm_eps: 1e-20,
                d_v: 512,
                enable_q_norm: 0,
                is_rope_neox_style: 0,
                rope_dim: 64,
                n_wv_group: 8,
                num_per_channels: 32,
                use_tma_aligned_col_major_sf: 1,
                round_sf: 1,
                use_packed_ue8m0: 1,
            }
        }

        pub(super) fn read(
            &self,
            pointer: *const c_void,
            len: usize,
            trace: &mut Vec<(usize, usize, usize)>,
        ) -> Result<Vec<u8>, String> {
            for (index, data) in self.buffers.iter().enumerate() {
                let base = data.as_ptr() as usize;
                let address = pointer as usize;
                if address >= base
                    && address
                        .checked_add(len)
                        .is_some_and(|end| end <= base + data.len())
                {
                    let offset = address - base;
                    if index == 1 {
                        assert_eq!(len, 528);
                        assert!((68640..68640 + 129 * 528).contains(&offset));
                        assert_eq!((offset - 68640) % 528, 0);
                        assert_ne!((offset - 68640) / 528, 126);
                    }
                    if index == 7 {
                        assert_eq!(len, 4);
                        assert!(
                            (0..4).any(|col| (col * 128..col * 128 + 64).contains(&(offset / 4)))
                        );
                    }
                    trace.push((index, offset, len));
                    return Ok(data[offset..offset + len].to_vec());
                }
            }
            Err("test audit read is outside its live buffers".into())
        }
    }

    #[test]
    fn complete_snapshot_preserves_absolute_slot_order_and_logical_sf() {
        let scope = begin_with(true, 512, 16, 40, true, false, true).unwrap();
        let fixture = Fixture::new();
        let args = fixture.args();
        let mut trace = Vec::new();
        let mut read = |p, n| fixture.read(p, n, &mut trace);
        let pending = before_with(&args, false, &mut read).unwrap();
        assert_eq!(pending.as_ref().unwrap().points.len(), 6);
        after_with(pending, &args, &mut read).unwrap();
        assert!(before_with(&args, false, &mut |_, _| panic!(
            "one-shot audit read twice"
        ))
        .unwrap()
        .is_none());
        let temp = std::env::temp_dir().canonicalize().unwrap();
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = temp.join(format!(
            "ds41f-first-decode-audit-{}-{stamp}",
            std::process::id()
        ));
        std::fs::create_dir(&root).unwrap();
        scope.write_to(&root).unwrap();
        let folder = root.join("first-decode-attention-operands");
        let report: Value =
            serde_json::from_slice(&std::fs::read(folder.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(report["points"].as_array().unwrap().len(), 9);
        assert_eq!(report["parameters"]["state_slot"], 1);
        assert_eq!(report["parameters"]["cache"]["stride"][0], 68640);
        let selected = std::fs::read(folder.join("op_kv_selected.bin")).unwrap();
        let expected: Vec<u8> = [127, 128]
            .into_iter()
            .chain(0..126)
            .flat_map(|row| fixture.buffers[1][68640 + row * 528..68640 + (row + 1) * 528].to_vec())
            .collect();
        assert_eq!(selected, expected);
        assert_eq!(selected.len(), 128 * 528);
        assert_eq!(
            std::fs::read(folder.join("context_sf.bin")).unwrap(),
            vec![0x7f; 1024]
        );
        assert_eq!(
            trace.iter().filter(|(index, _, _)| *index == 1).count(),
            128
        );
        assert_eq!(root.canonicalize().unwrap().parent(), Some(temp.as_path()));
        std::fs::remove_dir_all(root).unwrap();
        assert!(ACTIVE.with(|v| v.borrow().is_none()));
    }

    #[test]
    fn capture_null_overflow_and_extra_segments_refuse_before_device_reads() {
        let fixture = Fixture::new();
        let mut args = fixture.args();
        let off = begin_with(false, 0, 0, 0, false, true, false).unwrap();
        args.q = std::ptr::null();
        assert!(
            before_with(&args, true, &mut |_, _| panic!("disabled audit read data"))
                .unwrap()
                .is_none()
        );
        drop(off);
        let scope = begin_with(true, 512, 16, 40, true, false, true).unwrap();
        assert!(before_with(&args, true, &mut |_, _| panic!("capture audit read data")).is_err());
        drop(scope);
        for mode in [0, 1, 2] {
            let scope = begin_with(true, 512, 16, 40, true, false, true).unwrap();
            let mut args = fixture.args();
            let mut malformed = *fixture.descriptors[0];
            match mode {
                0 => args.q = std::ptr::null(),
                1 => {
                    malformed.shape[1] = i64::MAX;
                    args.q = &malformed;
                }
                _ => args.extra_kv = args.kv,
            }
            assert!(before_with(&args, false, &mut |_, _| panic!(
                "invalid descriptor read data"
            ))
            .is_err());
            drop(scope);
        }
        let mut fixture = Fixture::new();
        fixture.buffers[2][..4].copy_from_slice(&10000i32.to_le_bytes());
        let scope = begin_with(true, 512, 16, 40, true, false, true).unwrap();
        let mut trace = Vec::new();
        assert!(before_with(&fixture.args(), false, &mut |p, n| fixture
            .read(p, n, &mut trace))
        .is_err());
        assert_eq!(trace.len(), 1);
        assert_eq!(trace[0].0, 2);
        drop(scope);
        assert!(ACTIVE.with(|v| v.borrow().is_none()));
    }

    #[test]
    fn strict_flag_and_scoped_cleanup_do_not_create_a_default_side_effect() {
        for value in [None, Some(""), Some("0"), Some("off"), Some("false")] {
            assert!(!parse(value).unwrap());
        }
        for value in ["1", "on", "true"] {
            assert!(parse(Some(value)).unwrap());
        }
        for value in ["2", "TRUE", " yes"] {
            assert!(parse(Some(value)).is_err());
        }
        let off = begin_with(false, 0, 0, 0, false, true, false).unwrap();
        assert!(!off.active);
        assert!(ACTIVE.with(|v| v.borrow().is_none()));
        drop(off);
        assert!(begin_with(true, 16, 16, 40, true, false, true).is_err());
        assert!(begin_with(true, 512, 16, 40, true, true, true).is_err());
        let scope = begin_with(true, 512, 16, 40, true, false, true).unwrap();
        assert!(begin_with(true, 512, 16, 40, true, false, true).is_err());
        drop(scope);
        assert!(ACTIVE.with(|v| v.borrow().is_none()));
        let next = begin_with(true, 512, 16, 40, true, false, true).unwrap();
        drop(next);
    }

    #[test]
    fn logical_gather_ignores_scale_padding_and_refuses_malformed_descriptors() {
        let mut storage = vec![0xa5u8; 1024];
        let tensor = Tensor {
            data: storage.as_mut_ptr().cast(),
            shape: [1, 4, 3, 0],
            stride: [256, 1, 16, 0],
            ndim: 3,
            dtype: dtype::I32,
        };
        for row in 0..4 {
            for col in 0..3 {
                storage[(row + col * 16) * 4..(row + col * 16) * 4 + 4]
                    .copy_from_slice(&(row as u32 * 10 + col as u32).to_le_bytes());
            }
        }
        let mut reads = Vec::new();
        let mut read = |pointer: *const c_void, len: usize| {
            let offset = pointer as usize - storage.as_ptr() as usize;
            assert!(len == 4 || len == 16);
            reads.push((offset, len));
            Ok(storage[offset..offset + len].to_vec())
        };
        let point = dense("sf", &tensor, &mut read).unwrap();
        let expected: Vec<u8> = (0..4)
            .flat_map(|r| (0..3).flat_map(move |c| (r * 10 + c as u32).to_le_bytes()))
            .collect();
        assert_eq!(point.data, expected);
        assert_eq!(point.data.len(), 48);
        let mut broken = tensor;
        broken.shape[1] = i64::MAX;
        assert!(ranges(&broken).is_err());
        broken = tensor;
        broken.stride[1] = -1;
        assert!(ranges(&broken).is_err());
        broken = tensor;
        broken.data = std::ptr::null_mut();
        assert!(ranges(&broken).is_err());
    }
}
