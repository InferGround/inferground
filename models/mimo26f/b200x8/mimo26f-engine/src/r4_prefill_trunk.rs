//! Layer-major three-row trunk over the qualified original operators and fixed role pool.
use super::*;
use crate::r4_prefill_state::{BatchInput, RowCarries};
use crate::r4_prefill_workspace::{Geometry, RoleTable};
use crate::r4_row_layout::{self, CopyPlan};
use mimo26f_kernels::mimo26f::r4_group_rows;
use mimo26f_kernels::sparse::SparsePlan;

#[path = "r4_prefill_head.rs"]
mod heads;

const H: usize = 6144;
const QL: usize = 2048;
const KL: usize = 512;
const KVA: usize = 576;
const HEADS: usize = 64;
const ROT: usize = 64;
const A: usize = HEADS * 256;
const EXPANDED: usize = HEADS * (192 + 256);

pub struct Output {
    pub logits: Vec<Vec<u8>>,
    pub hidden: Vec<(u32, u16, Vec<f32>)>,
    pub head_positions: Vec<u32>,
    pub last_head_requested: bool,
}

impl Output {
    pub fn validate_heads(&self, rows: usize, complete: bool) -> Result<()> {
        heads::validate(rows, &self.head_positions, self.logits.len(), complete)
    }
}

struct Layer {
    norms: [DeviceBuf; 4],
    indexer: Option<[DeviceBuf; 3]>,
    router: Option<DeviceBuf>,
    full: Option<u32>,
    intermediate: usize,
}

pub(super) enum Prepared {Three(RawPrepared<3>),ThirtyTwo(RawPrepared<32>),SixtyFour(RawPrepared<64>)}
impl Prepared {
    pub(super) fn stream_owner(&self)->std::rc::Rc<Stream> {match self {Self::Three(p)=>p.stream.clone(),Self::ThirtyTwo(p)=>p.stream.clone(),Self::SixtyFour(p)=>p.stream.clone()}}
    pub(super) fn new(f:&mut EagerForwardDevice)->Result<Self> {match crate::r4_prefill_state::mode_rows()? {
        3=>Ok(Self::Three(RawPrepared::<3>::new(f)?)),32=>Ok(Self::ThirtyTwo(RawPrepared::<32>::new(f)?)),64=>Ok(Self::SixtyFour(RawPrepared::<64>::new(f)?)),_=>Err(Error::new("prefill prepared prefix rows refused"))}}
    pub(super) fn new_native(f: &mut EagerForwardDevice, rows: usize) -> Result<Self> {
        match rows {
            3 => Ok(Self::Three(RawPrepared::<3>::build(f, true)?)),
            32 => Ok(Self::ThirtyTwo(RawPrepared::<32>::build(f, true)?)),
            64 => Ok(Self::SixtyFour(RawPrepared::<64>::build(f, true)?)),
            _ => Err(Error::new("ragged prefill requires 3, 32, or 64 rows")),
        }
    }
    pub(super) fn run_native(
        &self, f: &mut EagerForwardDevice, tokens: &[u32], observe_rows: bool,
    ) -> Result<Output> {
        match self {
            Self::Three(p) => p.run_impl(f, tokens.try_into().map_err(|_| Error::new("ragged prefill expected 3 rows"))?, false, observe_rows),
            Self::ThirtyTwo(p) => p.run_impl(f, tokens.try_into().map_err(|_| Error::new("ragged prefill expected 32 rows"))?, false, observe_rows),
            Self::SixtyFour(p) => p.run_impl(f, tokens.try_into().map_err(|_| Error::new("ragged prefill expected 64 rows"))?, false, observe_rows),
        }
    }
    pub(super) fn metrics(&self,f:&EagerForwardDevice)->serde_json::Value {match self {Self::Three(p)=>p.metrics(f),Self::ThirtyTwo(p)=>p.metrics(f),Self::SixtyFour(p)=>p.metrics(f)}}
    pub(super) fn run(&self,f:&mut EagerForwardDevice,tokens:[u32;3],complete_heads:bool)->Result<Output> {match self {Self::Three(p)=>p.run(f,tokens,complete_heads),_=>Err(Error::new("three-row caller cannot consume a wide owner"))}}
    pub(super) fn run_wide(&self,f:&mut EagerForwardDevice,tokens:&[u32],complete_heads:bool)->Result<Output> {match self {
        Self::ThirtyTwo(p)=>p.run(f,tokens.try_into().map_err(|_|Error::new("M32 prefix requires exactly thirty-two tokens"))?,complete_heads),
        Self::SixtyFour(p)=>p.run(f,tokens.try_into().map_err(|_|Error::new("M64 prefix requires exactly sixty-four tokens"))?,complete_heads),
        _=>Err(Error::new("wide caller cannot consume a three-row owner"))}}
}

pub(super) struct RawPrepared<const M: usize> {
    stream: std::rc::Rc<Stream>,
    complete: Event,
    device: i32,
    layers: Vec<Layer>,
    sparse: SparsePlan,
    embedding: DeviceBuf,
    head: DeviceBuf,
    final_norm: DeviceBuf,
    logits: DeviceBuf,
    vocabulary: u32,
    last_head_only: bool,
    owner: u8,
    request: u32,
    native: Option<NativeScratch>,
    _rows: std::marker::PhantomData<[(); M]>,
}

pub(super) fn roles() -> Result<Vec<(String, usize)>> {roles_for(3)}
fn roles_for(rows: u32) -> Result<Vec<(String, usize)>> {
    let mut roles=match rows {
        3=>RoleTable::initial_three_rows(Geometry::MIMO26F,3,128)?.roles,
        32|64=>RoleTable::matrix_bounded(Geometry::MIMO26F,rows,128)?.roles,
        _=>return Err(Error::new("prefill prefix role geometry refused")),
    };
    for (name,bytes) in &mut roles {if matches!(name.as_str(),"mla-rope-cos"|"mla-rope-sin") {*bytes=rows as usize*HEADS*ROT*4;}}
    crate::r3_workspace::admitted_bytes(&roles,if rows==3 {crate::r3_workspace::BUDGET}else{crate::r4_prefill_workspace::MATRIX_BUDGET})?;
    Ok(roles)
}

struct NativeScratch {
    scratch: Scratch,
    attention: RefCell<crate::r5_native_mla::Prefill>,
}

struct Scratch {
    views: BTreeMap<String, DeviceBuf>,
    native: bool,
}
impl Scratch {
    fn view(&self, role: &str, bytes: usize) -> Result<DeviceBuf> {
        let buffer = self
            .views
            .get(role)
            .ok_or_else(|| Error::new(format!("prefill missing prepared role: {role}")))?;
        slice(buffer, 0, bytes)
    }
    #[allow(clippy::too_many_arguments)]
    fn linear<const N: usize>(
        &self,
        f: &EagerForwardDevice,
        stream: &Stream,
        layer: u16,
        suffix: &str,
        input: &str,
        output: &str,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if N == 3 || self.native {
        f.fp8_linear_device(
            stream,
            layer,
            suffix,
            &self.view(input, N * k * 4)?,
            N as u32,
            n as u32,
            k as u32,
            &mut self.view(output, N * n * 4)?,
        )

        } else {
            let weight=f.resident_view(layer,suffix)?;
            let scale=f.resident_view(layer,&format!("{suffix}{}",crate::weights::SCALE_SUFFIX))?;
            let mut q=self.view("native-batch-fp8",N*k)?;
            let mut native=self.view("native-batch-scale",N*(k/128)*4)?;
            let mut packed=self.view("native-batch-packed-scale",N*(k/128)*4)?;
            let mut bf16=self.view("native-batch-bf16",N*n*2)?;
            let mut scratch=crate::r4_dense_batch::CallerScratch {q:&mut q,native_scale:&mut native,packed_scale:&mut packed,bf16:&mut bf16};
            crate::r4_dense_batch::project(stream,&weight,&scale,&self.view(input,N*k*4)?,N as u32,k as u32,n as u32,&mut self.view(output,N*n*4)?,&mut scratch)
        }
    }
    fn norm<const N: usize>(
        &self,
        stream: &Stream,
        input: &str,
        output: &str,
        w: &DeviceBuf,
        width: usize,
        eps: f32,
    ) -> Result<()> {
        norm::rms_norm_device(
            stream,
            &self.view(input, N * width * 4)?,
            w,
            &mut self.view(output, N * width * 4)?,
            N as u32,
            width as u32,
            eps,
        )
        .map_err(kernel)
    }
}

fn slice(buffer: &DeviceBuf, offset: usize, bytes: usize) -> Result<DeviceBuf> {
    if bytes == 0
        || offset
            .checked_add(bytes)
            .is_none_or(|end| end > buffer.bytes())
    {
        return Err(Error::new(
            "prefill retained buffer view exceeds its admitted extent",
        ));
    }
    Ok(DeviceBuf::from_dev_ptr(
        buffer.ptr_at(offset).cast_mut(),
        bytes,
    ))
}
#[allow(clippy::too_many_arguments)]
fn copy(
    stream: &Stream,
    done: &Event,
    source: &DeviceBuf,
    target: &mut DeviceBuf,
    source_offset: usize,
    target_offset: usize,
    source_pitch: usize,
    target_pitch: usize,
    width: usize,
    rows: usize,
) -> Result<()> {
    let construct=if matches!(rows,32|64) {CopyPlan::new_matrix}else{CopyPlan::new};
    let plan = construct(
        source.bytes(),
        target.bytes(),
        source_offset,
        target_offset,
        source_pitch,
        target_pitch,
        width,
        rows,
    )?;
    r4_row_layout::enqueue(stream, source, target, &plan, done)
}
fn upload(target: &mut DeviceBuf, bytes: &[u8]) -> Result<()> {
    if target.write(0, bytes).is_err() {
        eprintln!("prefill metadata upload completion unknown; aborting with all owners live");
        std::process::abort();
    }
    Ok(())
}

fn with_drained_owner<T, C, R>(
    owner: &mut T,
    context: &mut C,
    work: impl FnOnce(&mut T, &mut C) -> Result<R>,
    drain: impl FnOnce(&mut C),
) -> Result<R> {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(owner, context)))
        .unwrap_or_else(|_| Err(Error::new("prefill owned output consumer panicked")));
    drain(context);
    result
}

fn read_bytes(buffer: &DeviceBuf, bytes: usize) -> Result<Vec<u8>> {
    if bytes > buffer.bytes() {
        return Err(Error::new("prefill host read exceeds the retained device owner"));
    }
    let mut output = vec![0; bytes];
    if let Err(error) = buffer.read(0, &mut output) {
        eprintln!(
            "prefill host read completion unknown: {error}; aborting with all host/device owners live"
        );
        std::process::abort();
    }
    Ok(output)
}
fn read_values(buffer: &DeviceBuf, values: usize) -> Result<Vec<f32>> {
    Ok(read_bytes(buffer, values * 4)?
        .chunks_exact(4)
        .map(|row| f32::from_le_bytes(row.try_into().unwrap()))
        .collect())
}

impl<const M: usize> RawPrepared<M> {
    pub(super) fn new(f: &mut EagerForwardDevice) -> Result<Self> {
        Self::build(f, false)
    }

    fn build(f: &mut EagerForwardDevice, native: bool) -> Result<Self> {
        let last_head_only = native || heads::from_env()?;
        let dims = TrunkDims::resolve(&f.shapes)?;
        let kv =
            f.kv.as_ref()
                .ok_or_else(|| Error::new("prefill requires installed KV"))?;
        if native {
            if !matches!(&kv.dev, KvBacking::Plain(_)) || f.r5_native_mla.is_none() || f.r5_native_moe.is_none() {
                return Err(Error::new("ragged prefill requires its plain owned KV arena"));
            }
        } else {
            ranked_prefix_admission(kv, &f.ownership, f.my_rank)?;
            let owned = M != 3 || crate::dp8_moe::r4_owned_prefill_requested()?;
            crate::r4_prefill_state::prefix_owner_mode(owned, f.my_rank, kv.request)?;
        }
        let request = kv.request;
        if f.cfg.layers != 78
            || f.cfg.mtp_head
            || kv.max_tokens != 128
            || kv.dtype != KvDtype::Bf16
            || f.forward_id != 0
            || f.r2_poisoned.get()
            || (!native && (
                (if M == 3 { !f.r4_dense3_ready } else { !f.r4_dense_batch_ready })
                || !f.r4_dense_ready || f.r2_weight_views.borrow().is_none()
                || f.r2_history_budget == 0 || f.r3_workspace.borrow().is_none()
                || !f.dp8_moe.as_ref().is_some_and(|peer| peer.uses_device_payload())
                || f.all_selected_order != indexer::AllSelectedOrder::Ascending
            ))
            || f.cfg.index_topk < M as u32
            || (
                dims.hidden,
                dims.q_lora,
                dims.kv_lora,
                dims.kv_lora_rope,
                dims.num_heads,
                dims.qk_head,
                dims.v_head,
            ) != (6144, 2048, 512, 576, 64, 256, 256)
            || CaptureGuard::active()
        {
            return Err(Error::new("layer-major prefill requires the prepared c1 checkpoint and original bounded history and resident resources"));
        }
        let full_layers = kv.full_layers.clone();
        f.owned_attention_stage()?;
        if !native && std::env::var("IG_MIMO26F_R4_CUTLASS_MOE").as_deref() != Ok("1") {
            return Err(Error::new(
                "prefill full prefix requires the prepared grouped expert backend",
            ));
        }
        validate_shapes(f)?;
        let sparse = SparsePlan::from_full_layers(78, &full_layers).map_err(kernel)?;
        let vocabulary = head_vocab(&f.shapes)?;
        let embedding = f.resident_view(GLOBAL_LAYER, "embed_tokens.weight")?;
        let head = f.resident_view(GLOBAL_LAYER, "lm_head.weight")?;
        if embedding.bytes() != vocabulary as usize * H * 2
            || head.bytes() != vocabulary as usize * H * 2
        {
            return Err(Error::new("prefill embedding/head checkpoint extent mismatch"));
        }
        let mut layers = Vec::with_capacity(78);
        for layer in 0..78u16 {
            let norms = [
                f.norm_weight_f32(layer, "input_layernorm.weight", H as u32)?,
                f.norm_weight_f32(layer, "self_attn.q_a_layernorm.weight", QL as u32)?,
                f.norm_weight_f32(layer, "self_attn.kv_a_layernorm.weight", KL as u32)?,
                f.norm_weight_f32(layer, "post_attention_layernorm.weight", H as u32)?,
            ];
            let full = f.full_layer_index(layer)?;
            let indexer = if full.is_some() {
                Some([
                    f.resident_fp8_f32(layer, "self_attn.indexer.wk.weight", 128, H as u32)?,
                    f.resident_bf16_f32(layer, "self_attn.indexer.k_norm.weight", 128)?,
                    f.resident_bf16_f32(layer, "self_attn.indexer.k_norm.bias", 128)?,
                ])
            } else {
                None
            };
            let dense = f.plan_layer(layer)?.streamed.is_empty();
            if dense != (layer < 3) {
                return Err(Error::new(
                    "prefill checkpoint dense/sparse layer schedule changed",
                ));
            }
            let prefix = if dense { "mlp" } else { "mlp.shared_experts" };
            let name = format!("model.layers.{layer}.{prefix}.gate_proj.weight");
            let shape = f
                .shapes
                .get(&name)
                .ok_or_else(|| Error::new("prefill missing MLP shape"))?;
            let intermediate = shape.out_dim as usize;
            if shape.in_dim != H as u32 || intermediate != if dense { 12288 } else { 2048 } {
                return Err(Error::new("prefill dense/shared intermediate geometry changed"));
            }
            let router = if dense {
                None
            } else {
                Some(f.resident_bf16_f32(layer, "mlp.gate.weight", 256 * H)?)
            };
            // Cold admission creates stable bounded-history slabs; no row is published here.
            if !native { f.r2_history_begin(crate::r2_history::Slot::Mla(layer), 0, 1)?; }
            layers.push(Layer {
                norms,
                indexer,
                router,
                full,
                intermediate,
            });
        }
        let final_norm = f.norm_weight_f32(GLOBAL_LAYER, "model.norm.weight", H as u32)?;
        let (stream, native) = if native {
            let mla = f.r5_native_mla.as_ref().expect("admitted native MLA owner");
            let stream = mla.stream.lock().map_err(|_| Error::new("native prefill stream ownership poisoned"))?;
            let mut roles = roles_for(M as u32)?;
            roles.extend([
                ("r5-prefill-key".to_string(), M * A * 4),
                ("r5-prefill-value".to_string(), M * A * 4),
                ("r5-prefill-routed".to_string(), M * H * 4),
            ]);
            let views = roles.into_iter().map(|(name, bytes)| {
                Ok((name, DeviceBuf::alloc(bytes).map_err(host_error)?))
            }).collect::<Result<BTreeMap<_, _>>>()?;
            (Stream::from_raw(stream.as_raw()), Some(NativeScratch {
                scratch: Scratch { views, native: true },
                attention: RefCell::new(mla.new_prefill(M)?),
            }))
        } else {
            (Stream::new_nonblocking().map_err(host_error)?, None)
        };
        let prepared = Self {
            stream: std::rc::Rc::new(stream),
            complete: Event::new_disable_timing().map_err(host_error)?,
            device: f.r2_validate_device()?,
            layers,
            sparse,
            embedding,
            head,
            final_norm,
            logits: DeviceBuf::alloc(vocabulary as usize * 4).map_err(host_error)?,
            vocabulary,
            last_head_only,
            owner: f.my_rank,
            request,
            native,
            _rows: std::marker::PhantomData,
        };
        prepared.prepare_metadata(f)?;
        Ok(prepared)
    }

    fn prepare_metadata(&self, f: &EagerForwardDevice) -> Result<()> {
        let names = [
            ("batch-params", M*16),
            ("batch-carry", M*4),
            ("batch-valid", M*4),
            ("mla-rope-cos", M * HEADS * ROT * 4),
            ("mla-rope-sin", M * HEADS * ROT * 4),
        ];
        let mut leases = Vec::new();
        let mut views = Vec::new();
        for (name, bytes) in names {
            if let Some(native) = self.native.as_ref() {
                views.push(native.scratch.view(name, bytes)?);
            } else {
                let lease = f.r3_workspace.borrow().as_ref()
                    .ok_or_else(|| Error::new("prefill role pool disappeared"))?
                    .lease(name, bytes, &self.stream)?;
                views.push(slice(&lease, 0, bytes)?);
                leases.push(lease);
            }
        }
        upload(&mut views[0], &vec![0; M*16])?;
        upload(
            &mut views[1],
            &(0..M as u32)
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        )?;
        upload(
            &mut views[2],
            &(1..=M as u32)
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        )?;
        for (source, slot) in [(f.rope.cos(), 3), (f.rope.sin(), 4)] {
            for position in 0..M {
                for head in 0..HEADS {
                    copy(
                        &self.stream,
                        &self.complete,
                        source,
                        &mut views[slot],
                        position * ROT * 4,
                        (position * HEADS + head) * ROT * 4,
                        ROT * 4,
                        ROT * 4,
                        ROT * 4,
                        1,
                    )?;
                }
            }
        }
        self.drain(f);
        Ok(())
    }

    pub(super) fn metrics(&self, f: &EagerForwardDevice) -> serde_json::Value {
        let mut indexer = 0usize;
        let mut router = 0usize;
        let mut aliases = true;
        for layer in &self.layers {
            if let Some(weights) = &layer.indexer {
                for weight in weights {
                    indexer += weight.bytes();
                    aliases &= !weight.owns_device_storage();
                }
            }
            if let Some(weight) = &layer.router {
                router += weight.bytes();
                aliases &= !weight.owns_device_storage();
            }
        }
        serde_json::json!({"bound_layers":self.layers.len(),"prepared_logits_owned_bytes":self.logits.bytes(),
            "indexer_alias_bytes_in_original_r2_budget":indexer,"router_alias_bytes_in_original_r2_budget":router,
            "converted_bindings_nonowning":aliases,"norm_cache_owned_bytes":f.widen_bytes,
            "legacy_logits_owned_bytes":f.logits.as_ref().filter(|buf|buf.owns_device_storage()).map_or(0,|buf|buf.bytes()),
            "legacy_hidden_owned_bytes":f.hidden.as_ref().filter(|buf|buf.owns_device_storage()).map_or(0,|buf|buf.bytes()),
            "new_standalone_constant_allocation_bytes":0,"workspace_pools":1})
    }

    fn drain(&self, f: &EagerForwardDevice) {
        if mimo26f_kernels::set_device(self.device)
            .and_then(|_| self.complete.record(&self.stream))
            .and_then(|_| self.complete.sync())
            .is_err()
            || (self.native.is_none() && if M==3 {f.finish_r4_dense3().is_err()}else{f.finish_r4_dense_batch().is_err()})
        {
            eprintln!("prefill full-prefix drain failed; aborting with engine, prepared weights and role owners live");
            std::process::abort();
        }
    }

    pub(super) fn run(&self, f: &mut EagerForwardDevice, tokens: [u32; M], complete_heads: bool) -> Result<Output> {
        self.run_impl(f, tokens, complete_heads, false)
    }

    fn run_impl(
        &self, f: &mut EagerForwardDevice, tokens: [u32; M],
        complete_heads: bool, observe_rows: bool,
    ) -> Result<Output> {
        let head_rows = heads::select(self.last_head_only, M, complete_heads || f.per_layer_observation())?;
        r4_group_rows::validate_eager_stream(&self.stream).map_err(host_error)?;
        if self.device != f.r2_validate_device()? || f.r2_poisoned.get() || self.owner != f.my_rank || f.kv.as_ref().is_none_or(|kv|kv.request != self.request) {
            return Err(Error::new("prefill prefix owner is poisoned or foreign"));
        }
        let ledger = f
            .r3_request
            .as_ref()
            .ok_or_else(|| Error::new("prefill prefix requires a begun request"))?;
        let input = BatchInput::prepare_matrix(ledger, f.forward_id, self.owner, self.request, tokens, self.vocabulary, 128)?;
        if let Some(native) = self.native.as_ref() {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.run_inner(f, &input, &native.scratch, head_rows, observe_rows)
            }))
            .unwrap_or_else(|_| Err(Error::new("ragged prefill orchestration panicked")));
            self.drain(f);
            return result;
        }
        let mut names = vec![
            "batch-hidden",
            "batch-embedding-bf16",
            "h1",
            "qa",
            "q-resid",
            "kva",
            "batch-kva-prefix",
            "kpass",
            "payload",
            "rot-bf16",
            "batch-past-latent",
            "batch-rot-f32",
            "batch-past-rot",
            "expanded",
            "batch-expanded-past",
            "q",
            "idx-k",
            "idx-row",
            "idx-bf16",
            "attn",
            "oa",
            "h3",
            "mlp-gate",
            "mlp-up",
            "mlp-act",
            "mlp-y",
            "router-weights",
            "router-indices",
            "scale",
            "batch-params",
            "batch-carry",
            "batch-valid",
            "mla-rope-cos",
            "mla-rope-sin",
        ];
        if M!=3 {names.extend(["native-batch-fp8","native-batch-scale","native-batch-packed-scale","native-batch-bf16"]);}
        let capacities: BTreeMap<_, _> = roles_for(M as u32)?.into_iter().collect();
        let mut leases = Vec::with_capacity(names.len());
        let mut views = BTreeMap::new();
        for name in names {
            let lease = f
                .r3_workspace
                .borrow()
                .as_ref()
                .ok_or_else(|| Error::new("prefill prefix role pool disappeared"))?
                .lease(name, capacities[name], &self.stream)?;
            views.insert(name.to_string(), slice(&lease, 0, lease.bytes())?);
            leases.push(lease);
        }
        let scratch = Scratch { views, native: false };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.run_inner(f, &input, &scratch, head_rows.clone(), false)
        }))
        .unwrap_or_else(|_| Err(Error::new("prefill prefix orchestration panicked")));
        self.drain(f);
        if result.is_err() {
            f.r2_poisoned.set(true);
            if let Some(ledger) = &mut f.r3_request {
                ledger.poison();
            }
        }
        drop(leases);
        result
    }

    fn run_inner(
        &self,
        f: &mut EagerForwardDevice,
        input: &BatchInput<M>,
        s: &Scratch,
        head_rows: std::ops::Range<usize>,
        observe_rows: bool,
    ) -> Result<Output> {
        let stream = &self.stream;
        upload(&mut s.view("batch-params", M*16)?, &input.params_bytes())?;
        // No resource admission remains after this one atomic request/forward commit.
        input.commit(
            f.r3_request
                .as_mut()
                .ok_or_else(|| Error::new("prefill request disappeared"))?,
            &mut f.forward_id,
        )?;
        for (row, &token) in input.tokens().iter().enumerate() {
            copy(
                stream,
                &self.complete,
                &self.embedding,
                &mut s.view("batch-embedding-bf16", M * H * 2)?,
                token as usize * H * 2,
                row * H * 2,
                H * 2,
                H * 2,
                H * 2,
                1,
            )?;
        }
        r4_group_rows::widen(
            stream,
            &s.view("batch-embedding-bf16", M * H * 2)?,
            &mut s.view("batch-hidden", M * H * 4)?,
            M * H,
        )
        .map_err(host_error)?;
        let mut carries = RowCarries::new(input.clone(), self.sparse.clone());
        let mut observed = Vec::new();
        // Full-row diagnostics are opt-in and never run during graph capture.
        let r7_trace = if observe_rows && f.my_rank == 0 {
            std::env::var_os("IG_MIMO26F_R7_PREFILL_TRACE_DIR").map(std::path::PathBuf::from)
        } else {
            None
        };
        for (number, binding) in self.layers.iter().enumerate() {
            let layer = number as u16;
            for row in 0..M {
                carries.begin(layer, input.frame(row)?)?;
            }
            self.qkv(f, s, binding, layer)?;
            if let (Some(weights), Some(full)) = (&binding.indexer, binding.full) {
                self.indexer(f, s, weights, full)?;
                for row in 0..M {
                    carries.publish(
                        layer,
                        input.frame(row)?,
                        s.view("batch-carry", (row + 1) * 4)?,
                    )?;
                }
            }
            self.kv(f, s, layer)?;
            self.attention(f, s, input, &carries, layer)?;
            if let Some(norm) = f.r5_bf16_residual() {
                if f.r5_bf16_direct {
                    norm.after_attention_direct(stream, layer, M, &mut s.view("h3", M * H * 4)?)?;
                } else {
                    norm.after_attention(stream, layer, M, &s.view("oa", M * H * 4)?,
                        &mut s.view("h3", M * H * 4)?)?;
                }
            } else {
                s.norm::<M>(
                    stream,
                    "batch-hidden",
                    "h3",
                    &binding.norms[3],
                    H,
                    f.cfg.eps,
                )?;
            }
            self.mlp(f, s, binding, layer)?;
            let observe_selected = observe_rows && matches!(layer, 0..=4 | 7 | 15 | 31 | 63 | 77);
            let r7_trace_selected = r7_trace.is_some() && (M == 3 || layer <= 1);
            if f.capture_rows || observe_selected || r7_trace_selected {
                if let Some(norm) = f.r5_bf16_residual() {
                    norm.materialize(stream, M, &mut s.view("batch-hidden", M * H * 4)?,
                        &mut s.view("h1", M * H * 4)?)?;
                }
            }
            if f.capture_rows {
                self.drain(f);
                let values = read_values(&s.view("batch-hidden", M * H * 4)?, M * H)?;
                for row in 0..M {
                    observed.push((row as u32, layer, values[row * H..(row + 1) * H].to_vec()));
                }
            } else if r7_trace_selected {
                self.drain(f);
                let values = read_values(&s.view("batch-hidden", M * H * 4)?, M * H)?;
                let path = r7_trace.as_ref().expect("selected trace owner")
                    .join(format!("native-m{M}-l{layer}-all.bin"));
                let mut file = std::fs::OpenOptions::new().write(true).create_new(true)
                    .open(&path).map_err(|e| Error::new(format!("prefill trace {}: {e}", path.display())))?;
                use std::io::Write;
                for value in &values {
                    file.write_all(&value.to_le_bytes())
                        .map_err(|e| Error::new(format!("prefill trace write: {e}")))?;
                }
                if observe_selected {
                    observed.push(((M - 1) as u32, layer, values[(M - 1) * H..].to_vec()));
                }
            } else if observe_selected {
                self.drain(f);
                let last = slice(&s.view("batch-hidden", M * H * 4)?, (M - 1) * H * 4, H * 4)?;
                observed.push(((M - 1) as u32, layer, read_values(&last, H)?));
            }
        }
        if let Some(norm) = f.r5_bf16_residual() {
            norm.materialize(stream, M, &mut s.view("batch-hidden", M * H * 4)?,
                &mut s.view("h1", M * H * 4)?)?;
            norm.final_norm(stream, M)?;
        }
        let head_positions = head_rows.clone().map(|row| row as u32).collect();
        let mut logits = Vec::with_capacity(head_rows.len());
        for row in head_rows {
            let hidden = slice(&s.view("batch-hidden", M * H * 4)?, row * H * 4, H * 4)?;
            if let Some(norm) = f.r5_bf16_residual() {
                norm.final_row(stream, M, row, &mut s.view("h1", H * 4)?)?;
            } else {
                norm::rms_norm_device(
                    stream,
                    &hidden,
                    &self.final_norm,
                    &mut s.view("h1", H * 4)?,
                    1,
                    H as u32,
                    f.cfg.eps,
                )
                .map_err(kernel)?;
            }
            f.r5_head_matmul(stream, &self.head, &s.view("h1", H * 4)?,
                &mut slice(&self.logits, 0, self.logits.bytes())?, (H as u32, self.vocabulary))?;
            let device_greedy = self.native.is_some() && f.r5_greedy_enabled;
            if device_greedy {
                f.launch_r5_device_greedy(stream, &self.logits, self.vocabulary)?;
            }
            self.drain(f);
            if !device_greedy {
                logits.push(read_bytes(&self.logits, self.logits.bytes())?);
            }
        }
        f.hidden = Some(slice(
            &s.view("batch-hidden", M * H * 4)?,
            (M-1) * H * 4,
            H * 4,
        )?);
        f.logits = Some(slice(&self.logits, 0, self.logits.bytes())?);
        f.logits_rows = self.vocabulary;
        f.pending_token = Some(input.tokens()[M-1]);
        f.embedded_token = Some(input.tokens()[M-1]);
        f.index_carry = None;
        f.index_carry_stamp = None;
        let arena =
            f.kv.as_mut()
                .ok_or_else(|| Error::new("prefill prefix arena disappeared"))?;
        upload(&mut arena.params, &input.params_bytes()[(M-1)*16..M*16])?;
        arena.position = (M-1) as u32;
        Ok(Output {
            logits,
            hidden: observed,
            head_positions,
            last_head_requested: self.last_head_only,
        })
    }

    fn qkv(&self, f: &EagerForwardDevice, s: &Scratch, b: &Layer, layer: u16) -> Result<()> {
        let stream = &self.stream;
        let direct_input = if let Some(norm) = f.r5_bf16_residual() {
            let hidden = s.view("batch-hidden", M * H * 4)?;
            if f.r5_bf16_direct {
                Some(norm.before_layer_bf16(stream, layer, M, &hidden)?)
            } else {
                norm.before_layer(stream, layer, M, &hidden, &mut s.view("h1", M * H * 4)?)?;
                None
            }
        } else {
            s.norm::<M>(stream, "batch-hidden", "h1", &b.norms[0], H, f.cfg.eps)?;
            None
        };
        let packed_qkv = if let Some(dense) = f.r5_native_dense.as_ref() {
            let mut query = s.view("qa", M * QL * 4)?;
            let mut kv = s.view("kva", M * KVA * 4)?;
            Some(if let Some(input) = direct_input.as_ref() {
                dense.project_qkv_from_bf16(stream, layer, M as u32, input, &mut query, &mut kv)?
            } else {
                dense.project_qkv(stream, layer, M as u32, &s.view("h1", M * H * 4)?, &mut query, &mut kv)?
            })
        } else {
            s.linear::<M>(
                f,
                stream,
                layer,
                "self_attn.q_a_proj.weight",
                "h1",
                "qa",
                QL,
                H,
            )?;
            None
        };
        if f.r5_native_qkv_norm.is_none() {
            s.norm::<M>(
                stream,
                "qa",
                "q-resid",
                &b.norms[1],
                QL,
                f.r5_qkv_norm_eps(),
            )?;
        }
        if f.r5_native_dense.is_none() {
            s.linear::<M>(
                f,
                stream,
                layer,
                "self_attn.kv_a_proj_with_mqa.weight",
                "h1",
                "kva",
                KVA,
                H,
            )?;
        }
        if let Some(native_norm) = f.r5_native_qkv_norm.as_ref() {
            let packed = packed_qkv.as_ref().expect("cold native dense norm owner");
            native_norm.qkv(stream, layer, M, packed,
                &mut s.view("q-resid", M * QL * 4)?, &mut s.view("kpass", M * KL * 4)?, false)?;
        } else {
            copy(
                stream,
                &self.complete,
                &s.view("kva", M * KVA * 4)?,
                &mut s.view("batch-kva-prefix", M * KL * 4)?,
                0,
                0,
                KVA * 4,
                KL * 4,
                KL * 4,
                M,
            )?;
            s.norm::<M>(
                stream,
                "batch-kva-prefix",
                "kpass",
                &b.norms[2],
                KL,
                f.r5_qkv_norm_eps(),
            )?;
        }
        s.linear::<M>(
            f,
            stream,
            layer,
            "self_attn.q_b_proj.weight",
            "q-resid",
            "q",
            A,
            QL,
        )
    }
    fn indexer(
        &self,
        f: &mut EagerForwardDevice,
        s: &Scratch,
        w: &[DeviceBuf; 3],
        full: u32,
    ) -> Result<()> {
        let stream = &self.stream;
        if let Some(cache) = f.r5_sglang_indexer_k.as_ref() {
            if self.native.is_none() {
                return Err(Error::new("SGLang indexer K requires native prefill"));
            }
            if f.r5_bf16_direct {
                let input = f.r5_bf16_residual().expect("admitted BF16 residual")
                    .contribution_bf16(stream, M)?;
                return cache.store_prefill_bf16(stream, full, &input, M);
            }
            return cache.store_prefill(stream, full, &s.view("h1", M * H * 4)?, M);
        }
        let prepare=if M==3 {indexer::indexer_prepare_k_device}else{indexer::indexer_prepare_k_batch_device};
        prepare(
            stream,
            &s.view("h1", M * H * 4)?,
            &w[0],
            &w[1],
            &w[2],
            &mut s.view("idx-k", M * 128 * 4)?,
            M as u32,
            H as u32,
        )
        .map_err(kernel)?;
        rope::apply_rope_interleaved(
            stream,
            &mut s.view("idx-k", M * 128 * 4)?,
            f.rope.cos(),
            f.rope.sin(),
            M as u32,
            128,
            RopeLayout::IndexerRopeFirst,
        )
        .map_err(kernel)?;
        for row in 0..M {
            let key = slice(&s.view("idx-k", M * 128 * 4)?, row * 128 * 4, 128 * 4)?;
            let mut encoded = slice(&s.view("idx-row", M * 272)?, row * 260, 260)?;
            indexer_k::encode_row_device(
                stream,
                &key,
                &mut encoded,
                &mut s.view("idx-bf16", 256)?,
                indexer_k::IndexerKRow::Bf16UnitScale,
            )
            .map_err(kernel)?;
            let params = slice(&s.view("batch-params", M*16)?, row * 16, 16)?;
            let arena =
                f.kv.as_mut()
                    .ok_or_else(|| Error::new("prefill indexer arena disappeared"))?;
            match &mut arena.dev {
                KvBacking::Plain(device) if self.native.is_some() => {
                    device.write_indexer_k_params(stream, &params, full, &encoded).map_err(kernel)?;
                }
                KvBacking::Ranked(rank) if self.native.is_none() => {
                    rank.submit_trunk_write(arena.request, &f.ownership, row as u32, true, |device| {
                        device.write_indexer_k_params(stream, &params, full, &encoded)
                    }).map_err(|e| Error::new(e.to_string()))?;
                }
                _ => return Err(Error::new("prefill indexer rank bridge changed")),
            }
        }
        Ok(())
    }
    fn kv(&self, f: &mut EagerForwardDevice, s: &Scratch, layer: u16) -> Result<()> {
        let stream = &self.stream;
        rope::apply_rope_interleaved(
            stream,
            &mut s.view("kva", M * KVA * 4)?,
            f.rope.cos(),
            f.rope.sin(),
            M as u32,
            KVA as u32,
            RopeLayout::MlaRopeLast,
        )
        .map_err(kernel)?;
        copy(
            stream,
            &self.complete,
            &s.view("kva", M * KVA * 4)?,
            &mut s.view("batch-rot-f32", M * ROT * 4)?,
            KL * 4,
            0,
            KVA * 4,
            ROT * 4,
            ROT * 4,
            M,
        )?;
        elementwise::narrow_f32_bf16_device(
            stream,
            &s.view("kpass", M * KL * 4)?,
            &mut s.view("payload", M * KL * 2)?,
            M * KL,
        )
        .map_err(kernel)?;
        elementwise::narrow_f32_bf16_device(
            stream,
            &s.view("batch-rot-f32", M * ROT * 4)?,
            &mut s.view("rot-bf16", M * ROT * 2)?,
            M * ROT,
        )
        .map_err(kernel)?;
        if self.native.is_some() {
            let arena = f.kv.as_ref().ok_or_else(|| Error::new("native prefix KV arena disappeared"))?;
            let (_, table) = unsafe { arena.dev.layer_graph_backing() }.map_err(kernel)?;
            f.r5_native_mla.as_ref().expect("installed native MLA").store_prefill(
                stream, layer, table, arena.request,
                &s.view("payload", M * KL * 2)?, &s.view("rot-bf16", M * ROT * 2)?,
            )?;
            return s.linear::<M>(f, stream, layer, "self_attn.kv_b_proj.weight",
                                 "kpass", "expanded", EXPANDED, KL);
        }
        r4_group_rows::widen(
            stream,
            &s.view("payload", M * KL * 2)?,
            &mut s.view("batch-past-latent", M * KL * 4)?,
            M * KL,
        )
        .map_err(host_error)?;
        r4_group_rows::widen(
            stream,
            &s.view("rot-bf16", M * ROT * 2)?,
            &mut s.view("batch-past-rot", M * ROT * 4)?,
            M * ROT,
        )
        .map_err(host_error)?;
        s.linear::<M>(
            f,
            stream,
            layer,
            "self_attn.kv_b_proj.weight",
            "kpass",
            "expanded",
            EXPANDED,
            KL,
        )?;
        s.linear::<M>(
            f,
            stream,
            layer,
            "self_attn.kv_b_proj.weight",
            "batch-past-latent",
            "batch-expanded-past",
            EXPANDED,
            KL,
        )?;
        for row in 0..M {
            let params = slice(&s.view("batch-params", M*16)?, row * 16, 16)?;
            let payload = slice(&s.view("payload", M * KL * 2)?, row * KL * 2, KL * 2)?;
            let rot = slice(&s.view("rot-bf16", M * ROT * 2)?, row * ROT * 2, ROT * 2)?;
            let arena =
                f.kv.as_mut()
                    .ok_or_else(|| Error::new("prefill main KV arena disappeared"))?;
            let KvBacking::Ranked(rank) = &mut arena.dev else {
                return Err(Error::new("prefill main KV rank bridge changed"));
            };
            let scale = s.view("scale", 16)?;
            rank.submit_trunk_write(arena.request, &f.ownership, row as u32, false, |device| {
                device.write_mla_params(stream, &params, layer as u32, &payload, &scale, &rot)
            })
            .map_err(|e| Error::new(e.to_string()))?;
        }
        Ok(())
    }
    fn attention(
        &self,
        f: &mut EagerForwardDevice,
        s: &Scratch,
        input: &BatchInput<M>,
        carries: &RowCarries<DeviceBuf,M>,
        layer: u16,
    ) -> Result<()> {
        let stream = &self.stream;
        rope::apply_rope_interleaved(
            stream,
            &mut s.view("q", M * A * 4)?,
            &s.view("mla-rope-cos", M * HEADS * ROT * 4)?,
            &s.view("mla-rope-sin", M * HEADS * ROT * 4)?,
            (M * HEADS) as u32,
            256,
            RopeLayout::MlaRopeLast,
        )
        .map_err(kernel)?;
        if let Some(native) = self.native.as_ref() {
            let mut keys = s.view("r5-prefill-key", M * A * 4)?;
            let mut values = s.view("r5-prefill-value", M * A * 4)?;
            elementwise::concat_k_nope_rot_device(
                stream, &s.view("expanded", M * EXPANDED * 4)?,
                &s.view("batch-rot-f32", M * ROT * 4)?, &mut keys, &mut values,
                M as u32, HEADS as u32, 192, ROT as u32, 256,
            ).map_err(kernel)?;
            f.r5_native_mla.as_ref().expect("installed native MLA").prefill_attention(
                stream, &mut native.attention.borrow_mut(),
                [&s.view("q", M * A * 4)?, &keys, &values], &mut s.view("attn", M * A * 4)?,
            )?;
        } else {
            for query in 0..M {
                let visible = query + 1;
                let (mut history, missing) = f.r2_history_begin(
                    crate::r2_history::Slot::Mla(layer),
                    query as u32,
                    visible as u32,
                )?;
                let values = history
                    .pop()
                    .ok_or_else(|| Error::new("prefill MLA value history missing"))?;
                let keys = history
                    .pop()
                    .ok_or_else(|| Error::new("prefill MLA key history missing"))?;
                for key in 0..=query {
                    if key != query && !missing.contains(&(key as u32)) {
                        continue;
                    }
                    let expanded = s.view(
                        if key == query {
                            "expanded"
                        } else {
                            "batch-expanded-past"
                        },
                        M * EXPANDED * 4,
                    )?;
                    let roped = s.view(
                        if key == query {
                            "batch-rot-f32"
                        } else {
                            "batch-past-rot"
                        },
                        M * ROT * 4,
                    )?;
                    elementwise::concat_k_nope_rot_device(
                        stream,
                        &slice(&expanded, key * EXPANDED * 4, EXPANDED * 4)?,
                        &slice(&roped, key * ROT * 4, ROT * 4)?,
                        &mut slice(&keys, key * A * 4, A * 4)?,
                        &mut slice(&values, key * A * 4, A * 4)?,
                        1,
                        64,
                        192,
                        64,
                        256,
                    )
                    .map_err(kernel)?;
                }
                f.r2_history_commit(stream, crate::r2_history::Slot::Mla(layer), &missing)?;
                let (source, indices) = carries
                    .carry(input.frame(query)?)?
                    .ok_or_else(|| Error::new("prefill row carry is missing"))?;
                let expected = match trunk_index_carry_role(
                    &f.kv
                        .as_ref()
                        .ok_or_else(|| Error::new("prefill arena missing"))?
                        .full_layers,
                    layer,
                )? {
                    IndexCarryRole::Publish => layer,
                    IndexCarryRole::Reuse { from } => from,
                };
                if source != expected || indices.bytes() != visible * 4 {
                    return Err(Error::new("prefill row carry source/extent changed"));
                }
                sparse::sparse_mla_attention(
                    stream,
                    &slice(&s.view("q", M * A * 4)?, query * A * 4, A * 4)?,
                    &keys,
                    &values,
                    indices,
                    &slice(&s.view("batch-valid", M*4)?, query * 4, 4)?,
                    &mut slice(&s.view("attn", M * A * 4)?, query * A * 4, A * 4)?,
                    1,
                    visible as u32,
                    visible as u32,
                    64,
                    256,
                    256,
                )
                .map_err(kernel)?;
            }
        }
        if f.r5_bf16_direct {
            let norm = f.r5_bf16_residual().expect("admitted BF16 residual");
            let contribution = norm.contribution_bf16(stream, M)?;
            return f.r5_native_dense.as_ref().expect("admitted BF16 output projection")
                .project_attention_contribution(stream, layer, M as u32,
                    &s.view("attn", M * A * 4)?, &contribution, false);
        }
        s.linear::<M>(
            f,
            stream,
            layer,
            "self_attn.o_proj.weight",
            "attn",
            "oa",
            H,
            A,
        )?;
        if f.r5_bf16_residual().is_some() {
            return Ok(());
        }
        elementwise::add_in_place_device(
            stream,
            &mut s.view("batch-hidden", M * H * 4)?,
            &s.view("oa", M * H * 4)?,
            M * H,
        )
        .map_err(kernel)
    }
    fn swiglu(
        &self,
        f: &EagerForwardDevice,
        s: &Scratch,
        layer: u16,
        prefix: &str,
        inter: usize,
    ) -> Result<()> {
        let stream = &self.stream;
        if let Some(dense) = f.r5_native_dense.as_ref() {
            if dense.has_bf16_mlp() {
                return dense.project_bf16_mlp(
                    stream, layer, M as u32, &s.view("h3", M * H * 4)?,
                    &mut s.view("mlp-y", M * H * 4)?,
                    false,
                );
            }
            dense.project(stream, layer, crate::r5_native_dense::Role::GateUp,
                M as u32, &s.view("h3", M * H * 4)?,
                (&mut s.view("mlp-gate", M * inter * 4)?, Some(&mut s.view("mlp-up", M * inter * 4)?)))?;
        } else {
            s.linear::<M>(
                f,
                stream,
                layer,
                &format!("{prefix}.gate_proj.weight"),
                "h3",
                "mlp-gate",
                inter,
                H,
            )?;
            s.linear::<M>(
                f,
                stream,
                layer,
                &format!("{prefix}.up_proj.weight"),
                "h3",
                "mlp-up",
                inter,
                H,
            )?;
        }
        moe::swiglu_mul(
            stream,
            &s.view("mlp-gate", M * inter * 4)?,
            &s.view("mlp-up", M * inter * 4)?,
            &mut s.view("mlp-act", M * inter * 4)?,
            M * inter,
        )
        .map_err(kernel)?;
        s.linear::<M>(
            f,
            stream,
            layer,
            &format!("{prefix}.down_proj.weight"),
            "mlp-act",
            "mlp-y",
            H,
            inter,
        )
    }
    fn mlp(&self, f: &mut EagerForwardDevice, s: &Scratch, b: &Layer, layer: u16) -> Result<()> {
        let stream = &self.stream;
        if let Some(router) = &b.router {
            let input = s.view("h3", M * H * 4)?;
            let mut weights = s.view("router-weights", M * 8 * 4)?;
            let mut ids = s.view("router-indices", M * 8 * 4)?;
            if let Some(native) = f.r5_native_router.as_ref() {
                f.r5_route(native, stream, layer, &input, &mut weights, &mut ids, M, false)?;
            } else {
                let bias = f.resident_view(layer, "mlp.gate.e_score_correction_bias")?;
                f.r4_router_device(
                    stream, &input, router, &bias, &mut weights, &mut ids, M as u32, H as u32, 256, 8,
                    f.cfg.norm_topk_prob, f.cfg.routed_scaling,
                )?;
            }
            if self.native.is_some() {
                let mut routed = s.view("r5-prefill-routed", M * H * 4)?;
                let mut shared = s.view("mlp-y", M * H * 4)?;
                let dense = f.r5_native_dense.as_ref().filter(|dense| dense.overlaps_shared());
                if let Some(dense) = dense {
                    dense.launch_shared(stream, layer, M as u32, &input, &mut shared, false)?;
                }
                let collective = f.r5_native_moe.as_mut().expect("installed native MoE").run(
                    stream, layer, Some(crate::r5_native_moe::Active {
                        input: &input,
                        input_bf16: false,
                        ids: &ids,
                        weights: &weights,
                        output: crate::r5_native_moe::Output::F32(&mut routed),
                    }),
                );
                if let Some(dense) = dense {
                    let joined = dense.join_shared(stream);
                    collective?;
                    joined?;
                } else {
                    collective?;
                    self.swiglu(f, s, layer, "mlp.shared_experts", b.intermediate)?;
                }
                f.r5_merge_experts(stream, &mut routed, &shared, M * H)?;
                if let Some(norm) = f.r5_bf16_residual() {
                    return norm.save_contribution(stream, M, &routed);
                }
                return elementwise::add_in_place_device(
                    stream, &mut s.view("batch-hidden", M * H * 4)?, &routed, M * H,
                ).map_err(kernel);
            }
            self.drain(f);
            let ids = read_bytes(&s.view("router-indices", M * 8 * 4)?, M * 8 * 4)?;
            let picked: Vec<_> = ids
                .chunks_exact(4)
                .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
                .collect();
            let weights = read_values(&s.view("router-weights", M * 8 * 4)?, M * 8)?;
            for row in 0..M {
                check_router_selection(
                    layer,
                    &picked[row * 8..(row + 1) * 8],
                    &weights[row * 8..(row + 1) * 8],
                    256,
                    8,
                )?;
            }
            let mut input = DeviceBuf::alloc(M * H * 4).map_err(host_error)?;
            copy(
                stream,
                &self.complete,
                &s.view("h3", M * H * 4)?,
                &mut input,
                0,
                0,
                H * 4,
                H * 4,
                H * 4,
                M,
            )?;
            self.drain(f);
            let ordinal = f.ep8_layer_of(layer)?;
            let mut routed = f
                .dp8_moe
                .as_mut()
                .ok_or_else(|| Error::new("prefill matrix peer missing"))?
                .compute_device_rows(
                    f.forward_id,
                    ordinal,
                    layer as u32,
                    input,
                    M as u32,
                    picked,
                    weights,
                )?;
            with_drained_owner(
                &mut routed,
                f,
                |routed, f| {
                    self.swiglu(f, s, layer, "mlp.shared_experts", b.intermediate)?;
                    elementwise::add_in_place_device(
                        stream,
                        routed,
                        &s.view("mlp-y", M * H * 4)?,
                        M * H,
                    )
                    .map_err(kernel)?;
                    elementwise::add_in_place_device(
                        stream,
                        &mut s.view("batch-hidden", M * H * 4)?,
                        routed,
                        M * H,
                    )
                    .map_err(kernel)?;
                    Ok(())
                },
                |f| self.drain(f),
            )?;
        } else {
            self.swiglu(f, s, layer, "mlp", b.intermediate)?;
            if let Some(norm) = f.r5_bf16_residual() {
                return norm.save_contribution(stream, M, &s.view("mlp-y", M * H * 4)?);
            }
            elementwise::add_in_place_device(
                stream,
                &mut s.view("batch-hidden", M * H * 4)?,
                &s.view("mlp-y", M * H * 4)?,
                M * H,
            )
            .map_err(kernel)?;
        }
        Ok(())
    }
}

fn validate_shapes(f: &EagerForwardDevice) -> Result<()> {
    for layer in 0..78u16 {
        let inter = if layer < 3 { 12288 } else { 2048 };
        let prefix = if layer < 3 {
            "mlp"
        } else {
            "mlp.shared_experts"
        };
        let mut matrices = vec![
            ("self_attn.q_a_proj.weight".to_string(), 2048, 6144),
            ("self_attn.kv_a_proj_with_mqa.weight".to_string(), 576, 6144),
            ("self_attn.q_b_proj.weight".to_string(), 16384, 2048),
            ("self_attn.kv_b_proj.weight".to_string(), 28672, 512),
            ("self_attn.o_proj.weight".to_string(), 6144, 16384),
            (format!("{prefix}.gate_proj.weight"), inter, 6144),
            (format!("{prefix}.up_proj.weight"), inter, 6144),
            (format!("{prefix}.down_proj.weight"), 6144, inter),
        ];
        if f.full_layer_index(layer)?.is_some() {
            matrices.push(("self_attn.indexer.wk.weight".into(), 128, 6144));
        }
        if layer >= 3 {
            matrices.push(("mlp.gate.weight".into(), 256, 6144));
        }
        for (suffix, n, k) in matrices {
            let key = format!("model.layers.{layer}.{suffix}");
            let shape = f
                .shapes
                .get(&key)
                .ok_or_else(|| Error::new(format!("prefill missing projection: {key}")))?;
            if (shape.out_dim, shape.in_dim) != (n, k) {
                return Err(Error::new(format!("prefill projection geometry changed: {key}")));
            }
            let weight = f.resident_view(layer, &suffix)?;
            let minimum = n as usize * k as usize * if suffix == "mlp.gate.weight" { 2 } else { 1 };
            if weight.bytes() < minimum {
                return Err(Error::new(format!(
                    "prefill incomplete resident projection: {key}"
                )));
            }
            if suffix != "mlp.gate.weight" {
                let scale =
                    f.resident_view(layer, &format!("{suffix}{}", crate::weights::SCALE_SUFFIX))?;
                let (rows, columns) = mimo26f_kernels::fp8_layout::scale_shape(n, k);
                if scale.bytes() < (rows * columns) as usize * 4 {
                    return Err(Error::new(format!("prefill incomplete projection scale: {key}")));
                }
            }
        }
    }
    Ok(())
}

fn head_vocab(shapes: &ShapeIndex) -> Result<u32> {
    shapes
        .get("lm_head.weight")
        .map(|s| s.out_dim)
        .ok_or_else(|| Error::new("prefill lm_head shape missing"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn owned_result_is_drained_before_error_or_panic_can_release_it() {
        use std::cell::RefCell;
        use std::rc::Rc;
        struct Owner(Rc<RefCell<Vec<&'static str>>>);
        impl Drop for Owner {
            fn drop(&mut self) {
                self.0.borrow_mut().push("drop");
            }
        }
        for mode in [0, 1, 2] {
            let log = Rc::new(RefCell::new(Vec::new()));
            let mut owner = Owner(Rc::clone(&log));
            let mut context = Rc::clone(&log);
            let result = with_drained_owner(
                &mut owner,
                &mut context,
                |_, ctx| {
                    ctx.borrow_mut().push("work");
                    match mode {
                        0 => Ok(()),
                        1 => Err(Error::new("fixture failure")),
                        _ => panic!("fixture panic"),
                    }
                },
                |ctx| ctx.borrow_mut().push("drain"),
            );
            assert_eq!(result.is_ok(), mode == 0);
            assert_eq!(*log.borrow(), vec!["work", "drain"]);
            drop(owner);
            assert_eq!(*log.borrow(), vec!["work", "drain", "drop"]);
        }
    }

    #[test]
    fn one_pool_retains_legacy_decode_and_full_three_row_rotary_tables() {
        let roles = roles().unwrap();
        let total = crate::r3_workspace::admitted_bytes(&roles, 32 << 20).unwrap();
        let map: BTreeMap<_, _> = roles.into_iter().collect();
        assert_eq!(map["mla-rope-cos"], 3 * 64 * 64 * 4);
        assert_eq!(map["mla-rope-sin"], 3 * 64 * 64 * 4);
        assert!(total < 32 << 20);
        assert_eq!(map["batch-hidden"], 3 * 6144 * 4);
        assert!(map["mlp-gate"] >= 3 * 12288 * 4);
        assert!(map["idx-row"] >= 3 * 260);
    }
}

fn ranked_prefix_owner(
    rank: Option<u8>,
    request: u32,
    own: &ReqOwnership,
    owner: u8,
) -> Result<()> {
    let rank = rank
        .ok_or_else(|| Error::new("production prefill requires the retained rank KV bridge"))?;
    if rank != owner {
        return Err(Error::new(
            "prefill prefix rank differs from retained KV bridge owner",
        ));
    }
    own.gate_read(request, owner)
        .map_err(|e| Error::new(e.to_string()))?;
    Ok(())
}
fn ranked_prefix_admission(arena: &KvArena, own: &ReqOwnership, owner: u8) -> Result<()> {
    let rank = match &arena.dev {
        KvBacking::Ranked(rank) => Some(rank.rank()),
        KvBacking::Plain(_) => None,
    };
    ranked_prefix_owner(rank, arena.request, own, owner)
}
#[cfg(test)]
mod ranked_prefix_tests {
    use super::*;
    struct Device;
    impl crate::rank_arena::ArenaDevice for Device {
        fn attach_request_at(&mut self, _: u32, _: &[u32]) -> mimo26f_kernels::Fp8Result<()> {
            Ok(())
        }
    }
    #[test]
    fn rank_bridge_ownership_and_three_row_write_gates_are_preserved() {
        let cfg = crate::kv::KvConfig {
            layers: 78,
            full_layers: vec![0, 4],
            block_tokens: 128,
            max_tokens: 128,
            dtype: KvDtype::Bf16,
        };
        let mut own = ReqOwnership::new(8).unwrap();
        for rank in 0..8 {
            own.admit(rank, rank as u64).unwrap();
        }
        let geometry = crate::rank_arena::RankGeometry::derive(0, 8, 1, 1, 8).unwrap();
        let mut arena = RankArena::new(0, geometry.local_geometry(&cfg).unwrap(), Device).unwrap();
        arena.alloc(0, 1, &own).unwrap();
        ranked_prefix_owner(Some(arena.rank()), 0, &own, 0).unwrap();
        assert!(ranked_prefix_owner(None, 0, &own, 0).is_err());
        assert!(ranked_prefix_owner(Some(arena.rank()), 0, &own, 1).is_err());
        assert!(ranked_prefix_owner(Some(arena.rank()), 7, &own, 0).is_err());
        assert!(arena
            .submit_trunk_write(7, &own, 0, false, |_| panic!("foreign callback ran"))
            .is_err());
        assert!(arena
            .submit_trunk_write(0, &own, 128, false, |_| panic!(
                "over-capacity callback ran"
            ))
            .is_err());
        for position in 0..3 {
            for _ in 0..78 {
                arena
                    .submit_trunk_write(0, &own, position, false, |_| Ok(()))
                    .unwrap();
            }
            for _ in 0..21 {
                arena
                    .submit_trunk_write(0, &own, position, true, |_| Ok(()))
                    .unwrap();
            }
        }
        assert_eq!(arena.kv_rows_written(), 234);
        assert_eq!(arena.indexer_k_rows_written(), 63);
        assert!(arena.kv_wired());
    }
}

#[cfg(test)]
mod wide_consumer_role_tests {
    use super::*;
    #[test]
    fn actual_consumer_leases_fit_all_rows_and_native_scratch() {
        for rows in [32u32,64] {
            let roles=roles_for(rows).unwrap();let m=rows as usize;
            let map:BTreeMap<_,_>=roles.iter().cloned().collect();
            assert_eq!(map.len(),689);assert_eq!(map["batch-params"],m*16);assert!(map["batch-carry"]>=m*4);assert_eq!(map["batch-valid"],m*4);
            assert_eq!(map["mla-rope-cos"],m*HEADS*ROT*4);assert_eq!(map["mla-rope-sin"],m*HEADS*ROT*4);
            assert_eq!(map["native-batch-fp8"],m*16384);assert_eq!(map["native-batch-scale"],m*128*4);assert_eq!(map["native-batch-bf16"],m*28672*2);
            crate::r3_workspace::admitted_bytes(&roles,crate::r4_prefill_workspace::MATRIX_BUDGET).unwrap();
        }
        for rows in [0,1,2,8,31,33,63,65,128] {assert!(roles_for(rows).is_err());}
        assert_eq!(roles().unwrap().len(),685);
    }
}
