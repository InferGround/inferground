//! Opt-in snapshots of the actual L24 sparse decode operands and visible records.

use std::cell::RefCell;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::path::Path;
use std::rc::Rc;

use ds41f_sys::abi::{dtype, Tensor};
use serde_json::json;

use super::{dense, descriptor, kind, require, MlaDecodeArgs, Pending, Phase, Point, Snapshot};

const ENV: &str = "DS41F_L24_FIRST_DECODE_ATTN_AUDIT";

thread_local! {
    static ACTIVE: RefCell<Option<State>> = const { RefCell::new(None) };
}

struct State {
    phase: Phase,
    source_rows: Option<usize>,
    indexer: Option<Vec<Point>>,
}

pub(crate) struct RunScope {
    active: bool,
    _thread: PhantomData<Rc<()>>,
}

pub(crate) struct CallScope {
    active: bool,
    _thread: PhantomData<Rc<()>>,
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
    let value = std::env::var(ENV).map(Some).or_else(|error| match error {
        std::env::VarError::NotPresent => Ok(None),
        _ => Err(format!("{ENV} must be valid UTF-8")),
    })?;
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
            "L24 attention audit requires N512/16/40 replay, graph off and CPU export".into(),
        );
    }
    ACTIVE.with(|slot| {
        let mut slot = slot.borrow_mut();
        if slot.is_some() {
            return Err("L24 attention audit run is not reentrant".into());
        }
        *slot = Some(State {
            phase: Phase::Pending,
            source_rows: None,
            indexer: None,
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

impl Drop for CallScope {
    fn drop(&mut self) {
        if self.active {
            ACTIVE.with(|slot| {
                if let Some(state) = slot.borrow_mut().as_mut() {
                    state.source_rows = None;
                }
            });
        }
    }
}

pub(crate) fn arm(
    layer: usize,
    position: usize,
    source: impl FnOnce() -> Result<(usize, usize, usize), String>,
) -> Result<CallScope, String> {
    ACTIVE.with(|slot| {
        let mut slot = slot.borrow_mut();
        let state = match slot.as_mut() {
            Some(state) if !matches!(state.phase, Phase::Complete(_)) => state,
            _ => {
                return Ok(CallScope {
                    active: false,
                    _thread: PhantomData,
                })
            }
        };
        if state.source_rows.is_some() {
            return Err("L24 attention audit call is not reentrant".into());
        }
        if layer != 24 || position != 512 {
            return Ok(CallScope {
                active: false,
                _thread: PhantomData,
            });
        }
        let (kv_source, index_source, rows) = source()?;
        if (kv_source, index_source, rows) != (20, 24, 513) {
            return Err("L24 attention audit source identity or published rows differ".into());
        }
        state.source_rows = Some(rows);
        Ok(CallScope {
            active: true,
            _thread: PhantomData,
        })
    })
}

/// Copy only the real first L24 indexer's initialized valid prefix.
pub(crate) fn capture_indexer(
    layer: usize,
    position: usize,
    rows: usize,
    q: &crate::layer0::Buffer,
    q_sf: &crate::layer0::Buffer,
    k: &crate::layer0::Buffer,
    k_sf: &crate::layer0::Buffer,
    weights: &crate::layer0::Buffer,
    scores: &crate::layer0::Buffer,
) -> Result<(), String> {
    let enabled = ACTIVE.with(|slot| {
        slot.borrow()
            .as_ref()
            .is_some_and(|state| matches!(state.phase, Phase::Pending) && state.indexer.is_none())
    });
    if !enabled || (layer, position) != (24, 512) {
        return Ok(());
    }
    if rows != 513
        || q.shape != [1, 32, 64]
        || q_sf.shape != [1, 32]
        || k.shape.len() != 2
        || k.shape[0] < rows
        || k.shape[1] != 64
        || k_sf.shape.len() != 1
        || k_sf.shape[0] < rows
        || weights.shape != [1, 32]
        || scores.shape.len() != 2
        || scores.shape[0] != 1
        || scores.shape[1] < rows
        || q.dtype != dtype::U8
        || q_sf.dtype != dtype::I32
        || k.dtype != dtype::U8
        || k_sf.dtype != dtype::I32
        || weights.dtype != dtype::BF16
        || scores.dtype != dtype::BF16
        || q.tensor.stride[..3] != [2048, 64, 1]
        || q_sf.tensor.stride[..2] != [32, 1]
        || k.tensor.stride[..2] != [64, 1]
        || k_sf.tensor.stride[0] != 1
        || weights.tensor.stride[..2] != [32, 1]
        || scores.tensor.stride[1] != 1
    {
        return Err("L24 indexer audit geometry or valid prefix differs".into());
    }
    // Native prefix views bound the download span before any data read. In
    // particular, no score or K allocation tail is copied to the host.
    let k_live = crate::layer0::Buffer::prefix(k, &[rows, 64]);
    let sf_live = crate::layer0::Buffer::prefix(k_sf, &[rows]);
    let score_live = crate::layer0::Buffer::prefix(scores, &[1, rows]);
    let q_live = crate::layer0::Buffer::prefix(q, &[1, 32, 64]);
    let q_sf_live = crate::layer0::Buffer::prefix(q_sf, &[1, 32]);
    let weights_live = crate::layer0::Buffer::prefix(weights, &[1, 32]);
    let mut points = Vec::new();
    for (name, buffer) in [
        ("indexer_q", &q_live),
        ("indexer_q_sf", &q_sf_live),
        ("indexer_k", &k_live),
        ("indexer_k_sf", &sf_live),
        ("indexer_weights", &weights_live),
        ("indexer_scores", &score_live),
    ] {
        let rank = buffer.tensor.ndim as usize;
        let data = buffer.read_dense()?;
        let (width, name_dtype) = kind(buffer.dtype)?;
        if data.len() != buffer.shape.iter().product::<usize>() * width {
            return Err("L24 indexer audit logical byte count differs".into());
        }
        points.push(Point {
            name,
            shape: buffer.tensor.shape[..rank].to_vec(),
            stride: buffer.tensor.stride[..rank].to_vec(),
            dtype: name_dtype,
            data,
        });
    }
    ACTIVE.with(|slot| {
        let mut slot = slot.borrow_mut();
        let state = slot.as_mut().ok_or("L24 indexer audit lost its run")?;
        if state.indexer.is_some() {
            return Err("L24 indexer audit repeated".into());
        }
        state.indexer = Some(points);
        Ok(())
    })
}

fn records(
    name: &'static str,
    cache: &Tensor,
    indices: &[i32],
    width: usize,
    valid: &[u8],
    read: &mut impl FnMut(*const c_void, usize) -> Result<Vec<u8>, String>,
) -> Result<Point, String> {
    let page = usize::try_from(cache.shape[1]).map_err(|_| "negative audit page size")?;
    let mut data = Vec::with_capacity(indices.len() * width);
    for (&index, &visible) in indices.iter().zip(valid) {
        if visible == 0 {
            data.resize(data.len() + width, 0);
            continue;
        }
        let index = usize::try_from(index).map_err(|_| "negative visible audit index")?;
        let offset = (index / page)
            .checked_mul(cache.stride[0] as usize)
            .and_then(|v| {
                (index % page)
                    .checked_mul(width)
                    .and_then(|w| v.checked_add(w))
            })
            .ok_or("audit selected record offset overflow")?;
        let address = (cache.data as usize)
            .checked_add(offset)
            .ok_or("audit selected record address overflow")?;
        let row = read(address as *const c_void, width)?;
        if row.len() != width {
            return Err("L24 attention audit record was truncated".into());
        }
        data.extend_from_slice(&row);
    }
    Ok(Point {
        name,
        shape: vec![1, indices.len() as i64, width as i64],
        stride: vec![(indices.len() * width) as i64, width as i64, 1],
        dtype: "torch.uint8",
        data,
    })
}

fn collect(
    args: &MlaDecodeArgs,
    source_rows: usize,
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
        || !args.topk_length.is_null()
        || args.extra_kv.is_null()
        || args.extra_indices.is_null()
        || args.extra_topk_length.is_null()
    {
        return Err("L24 attention audit requires the original sparse extra-cache call".into());
    }
    let q = descriptor(args.q)?;
    let cache = descriptor(args.kv)?;
    let indices = descriptor(args.indices)?;
    let sink = descriptor(args.attn_sink)?;
    let positions = descriptor(args.token_positions)?;
    let rope = descriptor(args.cos_sin_cache)?;
    let extra = descriptor(args.extra_kv)?;
    let extra_indices = descriptor(args.extra_indices)?;
    let extra_length = descriptor(args.extra_topk_length)?;
    require(&q, &[1, 64, 512], dtype::BF16)?;
    require(&indices, &[1, 128], dtype::I32)?;
    require(&sink, &[64], dtype::F32)?;
    require(&positions, &[1], dtype::I32)?;
    require(&extra_indices, &[1, 512], dtype::I32)?;
    require(&extra_length, &[1], dtype::I32)?;
    if cache.ndim != 4
        || cache.shape[1..] != [129, 1, 528]
        || cache.dtype != dtype::FP8_E4M3
        || cache.stride[3] != 1
        || cache.stride[1] != 528
        || rope.ndim != 2
        || rope.shape[0] <= 512
        || rope.shape[1] != 64
        || rope.dtype != dtype::F32
    {
        return Err("L24 attention audit SWA or RoPE geometry differs".into());
    }
    if extra.ndim != 4
        || extra.shape[1..] != [128, 1, 288]
        || extra.dtype != dtype::U8
        || extra.stride != [128 * 288, 288, 288, 1]
        || extra.shape[0] * 128 < source_rows as i64
    {
        return Err(
            "L24 attention audit requires the original identity-indexed PackedCache".into(),
        );
    }
    for (pointer, count, expected) in [
        (args.out_fp8 as *const Tensor, 32768, dtype::FP8_E4M3),
        (args.out_sf as *const Tensor, 256, dtype::I32),
        (args.lse as *const Tensor, 64, dtype::F32),
    ] {
        let output = descriptor(pointer)?;
        if output.dtype != expected
            || output.shape[..output.ndim as usize].iter().product::<i64>() != count
        {
            return Err("L24 attention audit output geometry differs".into());
        }
    }
    let index_point = dense("op_indices", &indices, read)?;
    let swa: Vec<i32> = index_point
        .data
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    if swa
        .iter()
        .any(|&v| v < 0 || i64::from(v) >= cache.shape[0] * 129)
    {
        return Err("L24 attention audit SWA index is outside the live allocation".into());
    }
    let state_slot = swa[0] / 129;
    let mut unique = swa.clone();
    unique.sort_unstable();
    unique.dedup();
    if unique.len() != 128 || swa.iter().any(|&v| v / 129 != state_slot) {
        return Err("L24 attention audit SWA indices do not name one live window".into());
    }
    let position = dense("op_positions", &positions, read)?;
    if position.data.as_slice() != 512i32.to_le_bytes() {
        return Err("L24 attention audit position is not512".into());
    }
    let length_point = dense("op_extra_length", &extra_length, read)?;
    let length = i32::from_le_bytes(
        length_point
            .data
            .as_slice()
            .try_into()
            .map_err(|_| "invalid L24 length bytes")?,
    );
    if !(1..=512).contains(&length) {
        return Err("L24 attention audit extra length is outside1..512".into());
    }
    let extra_index_point = dense("op_extra_indices", &extra_indices, read)?;
    let selected: Vec<i32> = extra_index_point
        .data
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let mut valid = Vec::with_capacity(512);
    for (column, &index) in selected.iter().enumerate() {
        if index < -1 || (column < length as usize && index >= source_rows as i32) {
            return Err("L24 attention audit extra index names an unpublished record".into());
        }
        valid.push(u8::from(column < length as usize && index >= 0));
    }
    let mut row = rope;
    let offset = 512usize
        .checked_mul(rope.stride[0] as usize)
        .and_then(|v| v.checked_mul(4))
        .ok_or("L24 RoPE offset overflow")?;
    row.data = (rope.data as usize)
        .checked_add(offset)
        .ok_or("L24 RoPE address overflow")? as *mut c_void;
    row.shape[0] = 1;
    let swa_records = records("op_kv_selected", &cache, &swa, 528, &[1; 128], read)?;
    let extra_records = records("op_extra_kv_selected", &extra, &selected, 288, &valid, read)?;
    let metadata = |t: &Tensor| json!({"shape":&t.shape[..t.ndim as usize],"stride":&t.stride[..t.ndim as usize],"dtype":kind(t.dtype).unwrap().1});
    let parameters = json!({"cache":metadata(&cache),"extra_cache":metadata(&extra),"query":metadata(&q),"rope_cache":metadata(&rope),
        "KV_source_layer":20,"index_source_layer":24,"published_source_rows":source_rows,"compression_ratio":1,
        "extra_indexing":"PackedCache::slot_of_row identity","state_slot":state_slot,
        "softmax_scale":args.sm_scale,"sm_scale_bits":format!("{:08x}",args.sm_scale.to_bits()),
        "rms_norm_eps":args.rms_norm_eps,"eps_bits":format!("{:08x}",args.rms_norm_eps.to_bits()),
        "head_dim_v":args.d_v,"enable_q_norm":args.enable_q_norm,"is_rope_neox_style":args.is_rope_neox_style,
        "rope_dim":args.rope_dim,"n_wv_group":args.n_wv_group,"num_per_channels":args.num_per_channels,
        "use_tma_aligned_col_major_sf":args.use_tma_aligned_col_major_sf,"round_sf":args.round_sf,"use_packed_ue8m0":args.use_packed_ue8m0,
        "topk_length_none":true,"extra_length_none":false,"actual_extra_length":length,
        "only_referenced_initialized_records":true,"logical_SF_only":true});
    Ok(Pending {
        points: vec![
            dense("op_q", &q, read)?,
            index_point,
            dense("op_sink", &sink, read)?,
            position,
            dense("op_rope_rows", &row, read)?,
            swa_records,
            extra_index_point,
            length_point,
            extra_records,
            Point {
                name: "op_extra_kv_valid",
                shape: vec![1, 512],
                stride: vec![512, 1],
                dtype: "torch.uint8",
                data: valid,
            },
        ],
        parameters,
    })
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
    let rows = ACTIVE.with(|slot| {
        let mut slot = slot.borrow_mut();
        match slot.as_mut() {
            Some(State {
                phase: Phase::Reading,
                ..
            }) => Err("L24 attention audit read is not reentrant".to_owned()),
            Some(State {
                phase: phase @ Phase::Pending,
                source_rows: Some(rows),
                ..
            }) => {
                if capturing {
                    return Err("L24 attention audit cannot read during capture".to_owned());
                }
                *phase = Phase::Reading;
                Ok(Some(*rows))
            }
            _ => Ok(None),
        }
    })?;
    rows.map(|rows| collect(args, rows, read)).transpose()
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
        let state = slot.as_mut().ok_or("L24 attention audit lost its scope")?;
        if !matches!(state.phase, Phase::Reading) || state.source_rows.is_none() {
            return Err("L24 attention audit completion state differs".into());
        }
        state.phase = Phase::Complete(Snapshot {
            points: pending.points,
            parameters: pending.parameters,
        });
        Ok(())
    })
}

impl RunScope {
    pub(crate) fn write_to(mut self, out: &Path) -> Result<(), String> {
        if !self.active {
            return Ok(());
        }
        let mut state = ACTIVE.with(|slot| slot.borrow_mut().take());
        self.active = false;
        let indexer = state.as_mut().and_then(|state| state.indexer.take());
        let snapshot = match state.map(|state| state.phase) {
            Some(Phase::Complete(snapshot)) => snapshot,
            _ => return Err("L24 attention audit has no completed call".into()),
        };
        let parent = out
            .canonicalize()
            .map_err(|e| format!("L24 audit parent: {e}"))?;
        if !parent.is_dir()
            || std::fs::symlink_metadata(out)
                .map_err(|e| e.to_string())?
                .file_type()
                .is_symlink()
        {
            return Err("L24 audit parent must be a real directory".into());
        }
        let root = parent.join("first-decode-L24-attention-operands");
        std::fs::create_dir(&root).map_err(|e| e.to_string())?;
        let mut points = Vec::new();
        for point in snapshot.points {
            let path = root.join(format!("{}.bin", point.name));
            std::fs::write(&path, &point.data).map_err(|e| e.to_string())?;
            points.push(json!({"name":point.name,"shape":point.shape,"stride":point.stride,"dtype":point.dtype,"bytes":point.data.len(),"sha256":crate::tapio::sha256_hex(&point.data),"path":path}));
        }
        let report = json!({"state":"ACTUAL_FIRST_DECODE_L24_ATTENTION_OPERANDS_EXPORTED","layer":24,"prompt_n":512,"absolute_position":512,"decode_step":0,
            "points":points,"parameters":snapshot.parameters,"actual_layer_scope":true,"first_native_call_only":true,
            "only_referenced_initialized_SWA_and_main_records":true,"logical_SF_only":true,"new_gpu_arithmetic":false,
            "new_gpu_reads":true,"measurement_only":true,"qualification":false,"performance_qualification":false});
        let mut raw = serde_json::to_vec_pretty(&report).map_err(|e| e.to_string())?;
        raw.push(b'\n');
        std::fs::write(root.join("manifest.json"), raw).map_err(|e| e.to_string())?;
        if let Some(indexer) = indexer {
            let folder = parent.join("first-decode-L24-indexer");
            std::fs::create_dir(&folder).map_err(|e| e.to_string())?;
            let mut points = Vec::new();
            for point in indexer {
                let path = folder.join(format!("{}.bin", point.name));
                std::fs::write(&path, &point.data).map_err(|e| e.to_string())?;
                points.push(json!({"name":point.name,"shape":point.shape,"stride":point.stride,"dtype":point.dtype,
                    "bytes":point.data.len(),"sha256":crate::tapio::sha256_hex(&point.data),"path":path}));
            }
            let report = json!({"state":"ACTUAL_FIRST_DECODE_L24_INDEXER_EXPORTED","layer":24,"absolute_position":512,
                "source_rows":513,"points":points,"only_initialized_valid_prefix":true,"measurement_only":true,
                "new_gpu_arithmetic":false,"qualification":false});
            let mut raw = serde_json::to_vec_pretty(&report).map_err(|e| e.to_string())?;
            raw.push(b'\n');
            std::fs::write(folder.join("manifest.json"), raw).map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    struct Fixture {
        base: super::super::tests::Fixture,
        selected: Vec<i32>,
    }

    impl Fixture {
        fn add(&mut self, data: Vec<u8>, shape: [i64; 4], stride: [i64; 4], ndim: i32, kind: i32) {
            self.base.buffers.push(data);
            let pointer = self.base.buffers.last_mut().unwrap().as_mut_ptr().cast();
            self.base.descriptors.push(Box::new(Tensor {
                data: pointer,
                shape,
                stride,
                ndim,
                dtype: kind,
            }));
        }
        fn new(valid: usize) -> Self {
            let selected = if valid == 512 {
                (0..513).filter(|&i| i != 193).collect()
            } else {
                (0..valid as i32)
                    .chain(std::iter::repeat_n(-1, 512 - valid))
                    .collect()
            };
            let mut fixture = Self {
                base: super::super::tests::Fixture::new(),
                selected,
            };
            let mut main = vec![0xa5; 5 * 128 * 288];
            for row in 0..513 {
                main[row * 288..(row + 1) * 288].fill((row % 251) as u8);
            }
            fixture.add(
                main,
                [5, 128, 1, 288],
                [128 * 288, 288, 288, 1],
                4,
                dtype::U8,
            );
            fixture.add(
                fixture
                    .selected
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
                [1, 512, 0, 0],
                [512, 1, 0, 0],
                2,
                dtype::I32,
            );
            fixture.add(
                (valid as i32).to_le_bytes().to_vec(),
                [1, 0, 0, 0],
                [1, 0, 0, 0],
                1,
                dtype::I32,
            );
            fixture
        }
        fn args(&self) -> MlaDecodeArgs {
            let mut args = self.base.args();
            args.extra_kv = self.base.descriptors[9].as_ref();
            args.extra_indices = self.base.descriptors[10].as_ref();
            args.extra_topk_length = self.base.descriptors[11].as_ref();
            args
        }
        fn read(
            &self,
            p: *const c_void,
            n: usize,
            trace: &mut Vec<(usize, usize, usize)>,
        ) -> Result<Vec<u8>, String> {
            let address = p as usize;
            let start = self.base.buffers[9].as_ptr() as usize;
            if (start..start + self.base.buffers[9].len()).contains(&address) {
                assert_eq!(n, 288);
                assert_eq!((address - start) % 288, 0);
                let row = ((address - start) / 288) as i32;
                assert!(self.selected.contains(&row));
                assert!(row < 513);
            }
            self.base.read(p, n, trace)
        }
    }

    #[test]
    fn indexer_prefix_snapshot_excludes_poisoned_capacity_and_is_one_shot() {
        use crate::layer0::Buffer;
        let q = Buffer::from_bytes(&[1, 32, 64], dtype::U8, &vec![3; 2048]);
        let sf = Buffer::from_bytes(&[1, 32], dtype::I32, &vec![127; 128]);
        let mut k_data = vec![0xa5; 528 * 64];
        k_data[..513 * 64].fill(7);
        let k = Buffer::from_bytes(&[528, 64], dtype::U8, &k_data);
        let ksf = Buffer::from_bytes(&[528], dtype::I32, &vec![0x7f; 528 * 4]);
        let weights = Buffer::from_bytes(&[1, 32], dtype::BF16, &vec![0; 64]);
        let mut score_data = vec![0xff; 528 * 2];
        score_data[..513 * 2].fill(0);
        let scores = Buffer::from_bytes(&[1, 528], dtype::BF16, &score_data);
        capture_indexer(24, 512, 0, &q, &sf, &k, &ksf, &weights, &scores).unwrap();
        let run = scope();
        capture_indexer(23, 512, 0, &q, &sf, &k, &ksf, &weights, &scores).unwrap();
        assert!(capture_indexer(24, 512, 512, &q, &sf, &k, &ksf, &weights, &scores).is_err());
        let mut malformed = Buffer::from_bytes(&[1, 528], dtype::BF16, &score_data);
        malformed.tensor.stride[1] = 2;
        assert!(capture_indexer(24, 512, 513, &q, &sf, &k, &ksf, &weights, &malformed).is_err());
        let bad_q = Buffer::from_bytes(&[1, 32, 63], dtype::U8, &vec![0; 2016]);
        assert!(capture_indexer(24, 512, 513, &bad_q, &sf, &k, &ksf, &weights, &scores).is_err());
        let bad_weights = Buffer::from_bytes(&[1, 32], dtype::F32, &vec![0; 128]);
        assert!(capture_indexer(24, 512, 513, &q, &sf, &k, &ksf, &bad_weights, &scores).is_err());
        capture_indexer(24, 512, 513, &q, &sf, &k, &ksf, &weights, &scores).unwrap();
        ACTIVE.with(|slot| {
            let slot = slot.borrow();
            let points = slot.as_ref().unwrap().indexer.as_ref().unwrap();
            assert_eq!(points.len(), 6);
            assert_eq!(points[2].data, vec![7; 513 * 64]);
            assert_eq!(points[3].data.len(), 513 * 4);
            assert_eq!(points[5].data, vec![0; 513 * 2]);
        });
        capture_indexer(24, 512, 0, &q, &sf, &k, &ksf, &weights, &scores).unwrap();
        drop(run);
        assert!(ACTIVE.with(|slot| slot.borrow().is_none()));
    }

    fn scope() -> RunScope {
        begin_with(true, 512, 16, 40, true, false, true).unwrap()
    }
    fn arm_actual() -> CallScope {
        arm(24, 512, || Ok((20, 24, 513))).unwrap()
    }

    #[test]
    fn visible_main_records_and_logical_sf_are_exact_without_padding_reads() {
        for valid in [512, 505] {
            let run = scope();
            let fixture = Fixture::new(valid);
            let args = fixture.args();
            let mut trace = Vec::new();
            {
                let _call = arm_actual();
                let mut read = |p, n| fixture.read(p, n, &mut trace);
                let pending = before_with(&args, false, &mut read).unwrap();
                assert_eq!(pending.as_ref().unwrap().points.len(), 10);
                after_with(pending, &args, &mut read).unwrap();
            }
            let _ignored = arm(24, 512, || panic!("one-shot audit re-armed")).unwrap();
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
            let root = temp.join(format!("ds41f-L24-audit-{}-{stamp}", std::process::id()));
            std::fs::create_dir(&root).unwrap();
            run.write_to(&root).unwrap();
            let folder = root.join("first-decode-L24-attention-operands");
            let report: Value =
                serde_json::from_slice(&std::fs::read(folder.join("manifest.json")).unwrap())
                    .unwrap();
            assert_eq!(report["points"].as_array().unwrap().len(), 13);
            assert_eq!(report["parameters"]["published_source_rows"], 513);
            assert_eq!(report["parameters"]["actual_extra_length"], valid);
            assert_eq!(
                std::fs::read(folder.join("context_sf.bin")).unwrap(),
                vec![0x7f; 1024]
            );
            let expected: Vec<u8> = fixture
                .selected
                .iter()
                .flat_map(|&row| {
                    if row < 0 {
                        vec![0; 288]
                    } else {
                        vec![(row % 251) as u8; 288]
                    }
                })
                .collect();
            assert_eq!(
                std::fs::read(folder.join("op_extra_kv_selected.bin")).unwrap(),
                expected
            );
            assert_eq!(
                std::fs::read(folder.join("op_extra_kv_valid.bin")).unwrap(),
                (0..512).map(|i| u8::from(i < valid)).collect::<Vec<_>>()
            );
            assert_eq!(
                trace.iter().filter(|(index, _, _)| *index == 9).count(),
                valid
            );
            assert_eq!(
                trace.iter().filter(|(index, _, _)| *index == 1).count(),
                128
            );
            std::fs::remove_dir_all(root).unwrap();
            assert!(ACTIVE.with(|slot| slot.borrow().is_none()));
        }
    }

    #[test]
    fn actual_layer_scope_default_off_and_capture_guards_precede_reads() {
        let fixture = Fixture::new(512);
        let mut args = fixture.args();
        args.q = std::ptr::null();
        let off = begin_with(false, 0, 0, 0, false, true, false).unwrap();
        let ignored = arm(24, 512, || panic!("disabled audit requested metadata")).unwrap();
        assert!(
            before_with(&args, true, &mut |_, _| panic!("disabled audit read data"))
                .unwrap()
                .is_none()
        );
        drop(ignored);
        off.write_to(Path::new("/nonexistent-L24-audit-disabled"))
            .unwrap();
        let run = scope();
        for (layer, position) in [(0, 512), (23, 512), (25, 512), (24, 513)] {
            let _ignored = arm(layer, position, || {
                panic!("unselected call requested metadata")
            })
            .unwrap();
            assert!(before_with(&args, false, &mut |_, _| panic!(
                "unselected layer read data"
            ))
            .unwrap()
            .is_none());
        }
        assert!(arm(24, 512, || Ok((14, 24, 513))).is_err());
        assert!(arm(24, 512, || Ok((20, 20, 513))).is_err());
        assert!(arm(24, 512, || Ok((20, 24, 512))).is_err());
        assert!(begin_with(true, 512, 16, 40, true, false, true).is_err());
        let call = arm_actual();
        assert!(arm(24, 512, || Ok((20, 24, 513))).is_err());
        assert!(before_with(&args, true, &mut |_, _| panic!("capture audit read data")).is_err());
        drop(call);
        drop(run);
        assert!(ACTIVE.with(|slot| slot.borrow().is_none()));
        for value in [None, Some(""), Some("0"), Some("off"), Some("false")] {
            assert!(!parse(value).unwrap());
        }
        for value in [Some("1"), Some("on"), Some("true")] {
            assert!(parse(value).unwrap());
        }
        assert!(parse(Some("24")).is_err());
        for config in [
            (16, 16, 40, true, false, true),
            (512, 1, 40, true, false, true),
            (512, 16, 24, true, false, true),
            (512, 16, 40, false, false, true),
            (512, 16, 40, true, true, true),
            (512, 16, 40, true, false, false),
        ] {
            assert!(
                begin_with(true, config.0, config.1, config.2, config.3, config.4, config.5)
                    .is_err()
            );
        }
    }

    #[test]
    fn unpublished_rows_malformed_operands_and_zero_lengths_never_read_cache() {
        for mode in 0..7 {
            let run = scope();
            let call = arm_actual();
            let mut fixture = Fixture::new(512);
            let mut args = fixture.args();
            let mut malformed = *fixture.base.descriptors[9];
            match mode {
                0 => args.extra_indices = std::ptr::null(),
                1 => {
                    malformed.stride[0] += 1;
                    args.extra_kv = &malformed;
                }
                2 => {
                    fixture.base.buffers[10][..4].copy_from_slice(&513i32.to_le_bytes());
                }
                3 => {
                    fixture.base.buffers[11].copy_from_slice(&0i32.to_le_bytes());
                }
                4 => {
                    fixture.base.buffers[11].copy_from_slice(&513i32.to_le_bytes());
                }
                5 => args.q = std::ptr::null(),
                _ => {
                    fixture.base.buffers[4].copy_from_slice(&511i32.to_le_bytes());
                }
            }
            let mut trace = Vec::new();
            assert!(before_with(&args, false, &mut |p, n| fixture.read(p, n, &mut trace)).is_err());
            assert!(trace.iter().all(|(index, _, _)| *index != 1 && *index != 9));
            drop(call);
            drop(run);
            assert!(ACTIVE.with(|slot| slot.borrow().is_none()));
        }
    }
}
