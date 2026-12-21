//! Fixed-owner local-attention / global-MoE / local-result rendezvous.
//! See DESIGN-OPT-R1-DP8-producer.md for the source mapping and contracts.
use crate::ep8_moe::{
    DevicePayloadWorkers, ExpertTensorSource, MoeShardDevice, MoeShardPlan, OwnedExpertWorkers,
};
use crate::{Error, Result};
use mimo26f_kernels::DeviceBuf;
use std::collections::BTreeSet;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc, Arc, Mutex,
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Ticket {
    epoch: u64,
    ordinal: u32,
    layer: u32,
}

enum Gathered {
    Batch,
    Closed,
}

enum Response {
    Host(Vec<f32>),
    Device(DeviceBuf),
}

impl Response {
    #[cfg(test)]
    fn valid_for(&self, owner: u8, hidden: u32, device: bool) -> bool {
        self.valid_for_rows(owner, hidden, device, 1)
    }

    fn valid_for_rows(&self, owner: u8, hidden: u32, device: bool, rows: u32) -> bool {
        match self {
            Self::Host(row) => {
                !device && row.len() == hidden as usize && row.iter().all(|v| v.is_finite())
            }
            Self::Device(row) => {
                device
                    && row.owns_device_storage()
                    && row.device() == owner as i32
                    && row.bytes() == rows as usize * hidden as usize * 4
            }
        }
    }
}

struct Contribution {
    record:Option<crate::r4_route_producer::RecordLease>,
    rows: u32,
    owner: u8,
    ticket: Ticket,
    row: Vec<f32>,
    device: Option<DeviceBuf>,
    picked: Vec<u32>,
    weights: Vec<f32>,
    reply: mpsc::SyncSender<Result<Response>>,
}

/// An endpoint has exactly one immutable owner and one outstanding contribution.
pub struct Dp8MoePeer {
    device_route:bool,
    local_capacity: u32,
    owner: u8,
    device_payload: bool,
    tx: mpsc::SyncSender<Contribution>,
    cancelled: Arc<AtomicBool>,
}

impl Dp8MoePeer {
    pub fn owner(&self) -> u8 {
        self.owner
    }

    pub fn compute(
        &mut self,
        epoch: u64,
        ordinal: u32,
        layer: u32,
        row: Vec<f32>,
        picked: Vec<u32>,
        weights: Vec<f32>,
    ) -> Result<Vec<f32>> {
        if self.device_payload {
            return Err(error("host payload refused by device endpoint"));
        }
        match self.submit(epoch, ordinal, layer, row, None, picked, weights)? {
            Response::Host(row) => Ok(row),
            Response::Device(_) => Err(error("unexpected device reply")),
        }
    }

    pub fn uses_device_payload(&self) -> bool {
        self.device_payload
    }

    /// The producing stream must have completed before storage changes hands.
    pub fn compute_device(
        &mut self,
        epoch: u64,
        ordinal: u32,
        layer: u32,
        row: DeviceBuf,
        picked: Vec<u32>,
        weights: Vec<f32>,
    ) -> Result<DeviceBuf> {
        self.compute_device_rows(epoch, ordinal, layer, row, 1, picked, weights)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compute_device_rows(
        &mut self, epoch: u64, ordinal: u32, layer: u32, row: DeviceBuf, rows: u32,
        picked: Vec<u32>, weights: Vec<f32>,
    ) -> Result<DeviceBuf> {
        if !self.device_payload || !matches!(rows, 1 | 3 | 32 | 64) || rows > self.local_capacity {
            return Err(error("device payload rows or endpoint mode refused"));
        }
        if !row.owns_device_storage()
            || row.device() != self.owner as i32
            || row.bytes() != rows as usize * crate::ep8::EP8_HIDDEN as usize * 4
        {
            return Err(error("device contribution has invalid ownership or extent"));
        }
        match self.submit_rows(
            rows,
            epoch,
            ordinal,
            layer,
            Vec::new(),
            Some(row),
            picked,
            weights,
        )? {
            Response::Device(row) => Ok(row),
            Response::Host(_) => Err(error("unexpected host reply")),
        }
    }

    fn submit(
        &mut self,
        epoch: u64,
        ordinal: u32,
        layer: u32,
        row: Vec<f32>,
        device: Option<DeviceBuf>,
        picked: Vec<u32>,
        weights: Vec<f32>,
    ) -> Result<Response> {
        self.submit_rows(1, epoch, ordinal, layer, row, device, picked, weights)
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_rows(
        &mut self, rows: u32, epoch: u64, ordinal: u32, layer: u32, row: Vec<f32>,
        device: Option<DeviceBuf>, picked: Vec<u32>, weights: Vec<f32>,
    ) -> Result<Response> {
        if self.cancelled.load(Ordering::Acquire) {
            return Err(error("group cancelled"));
        }
        let (tx, rx) = mpsc::sync_channel(1);
        self.tx
            .send(Contribution {
                record:None,
                rows,
                owner: self.owner,
                ticket: Ticket {
                    epoch,
                    ordinal,
                    layer,
                },
                row,
                device,
                picked,
                weights,
                reply: tx,
            })
            .map_err(|_| error("coordinator exited"))?;
        receive_response(&rx, &self.cancelled, self.device_payload)
    }
}

fn receive_response<T>(
    rx: &mpsc::Receiver<Result<T>>,
    cancelled: &AtomicBool,
    drain: bool,
) -> Result<T> {
    if drain {
        // An accepted device request completes only after the coordinator drains
        // every GPU actor. Cancellation is not a last-use completion signal.
        return rx
            .recv()
            .map_err(|_| error("reply channel closed before drain"))?;
    }
    loop {
        match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(result) => return result,
            Err(mpsc::RecvTimeoutError::Disconnected) => return Err(error("reply channel closed")),
            Err(mpsc::RecvTimeoutError::Timeout) if cancelled.load(Ordering::Acquire) => {
                return Err(error("group cancelled while waiting"))
            }
            Err(mpsc::RecvTimeoutError::Timeout) => (),
        }
    }
}

fn device_mode(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        _ => Err(error("IG_MIMO26F_R4_DEVICE_MOE must be 0 or 1")),
    }
}

fn owned_matrix_mode(value: Option<&str>, rows: u32) -> Result<bool> {
    let enabled = match value {
        None | Some("0") => false,
        Some("1") => true,
        _ => return Err(error("IG_MIMO26F_R4_PREFILL_DP8 must be 0 or 1")),
    };
    if enabled && rows != 3 { return Err(error("owned matrix prefill requires exactly three local rows")); }
    Ok(enabled)
}

/// Explicit experimental owner admission; the default c1 and M1 paths are retained.
pub fn r4_owned_prefill_requested() -> Result<bool> {
    let value = std::env::var("IG_MIMO26F_R4_PREFILL_DP8");
    match value {
        Ok(ref text) => owned_matrix_mode(Some(text), crate::r4_prefill_state::mode_rows()?),
        Err(std::env::VarError::NotPresent) => Ok(false),
        Err(_) => Err(error("IG_MIMO26F_R4_PREFILL_DP8 is not Unicode")),
    }
}

fn owned_factory_capacity(enabled: bool, active: usize, rows: u32) -> Result<Option<u32>> {
    if !enabled { return Ok(None); }
    if active != 8 || rows != 3 { return Err(error("owned matrix factory requires eight owners and three local rows")); }
    Ok(Some(24))
}

fn wide_matrix_mode(value: Option<&str>, rows: u32) -> Result<bool> {
    let enabled=match value {None|Some("0")=>false,Some("1")=>true,_=>return Err(error("IG_MIMO26F_R4_PREFILL_WIDE must be 0 or 1"))};
    if enabled && !matches!(rows,32|64) {return Err(error("wide matrix mode requires thirty-two or sixty-four rows"));}
    Ok(enabled)
}
pub fn r4_wide_prefill_requested() -> Result<bool> {
    match std::env::var("IG_MIMO26F_R4_PREFILL_WIDE") {
        Ok(ref text)=>wide_matrix_mode(Some(text),crate::r4_prefill_state::mode_rows()?),
        Err(std::env::VarError::NotPresent)=>Ok(false),
        Err(_)=>Err(error("IG_MIMO26F_R4_PREFILL_WIDE is not Unicode")),
    }
}
fn wide_factory_capacity(enabled: bool, active: usize, rows: u32) -> Result<Option<u32>> {
    if !enabled {return Ok(None);}
    if !matches!(active,1|8) || !matches!(rows,32|64) {return Err(error("wide factory owner count or rows refused"));}
    let capacity=(active as u32).checked_mul(rows).filter(|&n|n<=512).ok_or_else(||error("wide global token capacity overflow"))?;
    Ok(Some(capacity))
}

#[derive(Clone, Copy)]
struct PayloadOptions {
    device: bool,
    parallel: bool,
    local_capacity: u32,
}

fn parallel_mode(value: Option<&str>, device: bool) -> Result<bool> {
    let enabled = match value {
        None | Some("0") => false,
        Some("1") => true,
        _ => return Err(error("IG_MIMO26F_R4_VECTOR_COPY must be 0 or 1")),
    };
    if enabled && !device {
        return Err(error("IG_MIMO26F_R4_VECTOR_COPY requires device MoE"));
    }
    Ok(enabled)
}

#[derive(Default)]
struct Stats {
    rounds: u64,
    resources: String,
    failure: Option<String>,
}

/// Owns one expert bank per EP card, independently of attention concurrency.
pub struct Dp8MoeGroup {
    peers: Vec<Option<Dp8MoePeer>>,
    cancelled: Arc<AtomicBool>,
    stats: Arc<Mutex<Stats>>,
    thread: Option<JoinHandle<()>>,
}

type Handler = Box<dyn FnMut(&mut [Contribution]) -> Result<(Vec<Response>, String)>>;

impl Dp8MoeGroup {
    pub fn new(
        cards: u32,
        active: Vec<u8>,
        hidden: u32,
        inter: u32,
        source: Box<dyn ExpertTensorSource + Send + Sync>,
    ) -> Result<Self> {
        Self::new_with_mode(cards, active, hidden, inter, source, false)
    }

    /// Explicit diagnostic opt-in; the historical constructor remains host-only.
    pub fn new_from_env(
        cards: u32,
        active: Vec<u8>,
        hidden: u32,
        inter: u32,
        source: Box<dyn ExpertTensorSource + Send + Sync>,
    ) -> Result<Self> {
        let value = std::env::var("IG_MIMO26F_R4_DEVICE_MOE");
        let mode = match value {
            Ok(ref value) => device_mode(Some(value))?,
            Err(std::env::VarError::NotPresent) => device_mode(None)?,
            Err(_) => return Err(error("IG_MIMO26F_R4_DEVICE_MOE is not Unicode")),
        };
        let value = std::env::var("IG_MIMO26F_R4_VECTOR_COPY");
        let parallel = match value {
            Ok(ref value) => parallel_mode(Some(value), mode)?,
            Err(std::env::VarError::NotPresent) => parallel_mode(None, mode)?,
            Err(_) => return Err(error("IG_MIMO26F_R4_VECTOR_COPY is not Unicode")),
        };
        Self::new_with_options(cards, active, hidden, inter, source, PayloadOptions { device: mode, parallel, local_capacity: crate::r4_prefill_state::mode_rows()? })
    }

    fn new_with_mode(
        cards: u32,
        active: Vec<u8>,
        hidden: u32,
        inter: u32,
        source: Box<dyn ExpertTensorSource + Send + Sync>,
        device_payload: bool,
    ) -> Result<Self> {
        Self::new_with_options(cards, active, hidden, inter, source, PayloadOptions { device: device_payload, parallel: false, local_capacity: 1 })
    }

    fn new_with_options(
        cards: u32,
        active: Vec<u8>,
        hidden: u32,
        inter: u32,
        source: Box<dyn ExpertTensorSource + Send + Sync>,
        options: PayloadOptions,
    ) -> Result<Self> {
        let route_directory=crate::r4_device_ops::route_directory()?;
        let segment=crate::r4_device_scope::requested()?;
        let local=crate::r4_local_mode::requested()?;
        if segment&&(!options.device||!options.parallel||!matches!(options.local_capacity,3|32|64)
            ||route_directory.is_none()||!crate::r4_grouped_moe::return_frames::requested()?
            ||crate::r4_grouped_moe::expert_graphs::requested()?){
            return Err(error("MoE segment graph requires fixed device route, original return frames, native matrix prefill and no standalone expert graphs"));
        }
        if route_directory.is_some()&&(active!=[0]&&active!=(0..8).collect::<Vec<_>>()) {
            return Err(error("device route requires fixed active owner zero or all eight owners"));
        }
        let device_payload = options.device;
        let parallel = options.parallel;
        let local_capacity = options.local_capacity;
        let wide = r4_wide_prefill_requested()?;
        if matches!(local_capacity,32|64) && !wide {return Err(error("wide factory capacity requires its explicit mode"));}
        let owned_capacity = wide_factory_capacity(wide,active.len(),local_capacity)?.or(owned_factory_capacity(r4_owned_prefill_requested()?, active.len(), local_capacity)?);
        let round_capacity=if local_capacity>1 {
            Some((active.len() as u32).checked_mul(local_capacity).filter(|&n|(1..=512).contains(&n))
                .ok_or_else(||error("explicit global round capacity overflow"))?)
        } else {None};
        if !matches!(local_capacity, 1 | 3 | 32 | 64) || local_capacity > 1 && (!device_payload || !parallel) {
            return Err(error("matrix payload requires device mode and parallel transport"));
        }
        if parallel && !device_payload {
            return Err(error("block-strided transport requires device MoE"));
        }
        if hidden != crate::ep8::EP8_HIDDEN as u32 {
            return Err(error("fixed wire hidden width must be 6144"));
        }
        if device_payload && (cards != 8 || !matches!(active.len(), 1 | 8)) {
            return Err(error(
                "device mode requires one or eight fixed owners on eight cards",
            ));
        }
        if device_payload && std::env::var("IG_MIMO26F_EP8_SHARD_COMPARE").as_deref() != Ok("0") {
            return Err(error(
                "device mode requires explicit IG_MIMO26F_EP8_SHARD_COMPARE=0",
            ));
        }
        crate::r4_grouped_moe::return_frames::admit(crate::r4_grouped_moe::return_frames::requested()?,
            device_payload,parallel,local_capacity as usize,route_directory.is_some())?;
        let unified=crate::ep8_moe::r4_card_owners::requested()?;
        let (resident,legacy)=crate::r3_resident::flags(std::env::var("IG_MIMO26F_R3_EXPERT_RESIDENT").ok().as_deref(),std::env::var("IG_MIMO26F_R3_LEGACY_PRELOAD").ok().as_deref())?;
        crate::ep8_moe::r4_card_owners::admit(unified,device_payload,parallel,route_directory.is_some(),resident,legacy,
            crate::r4_grouped_moe::return_frames::requested()?,segment,cards,active.len(),local_capacity as usize)?;
        crate::r4_local_mode::admit(local,device_payload,parallel,route_directory.is_some(),unified,resident,legacy,
            crate::r4_grouped_moe::return_frames::requested()?,crate::r4_grouped_moe::expert_graphs::requested()?,segment,
            cards,active.len(),local_capacity as usize)?;
        Self::start_mode_capacity(cards, active, hidden, device_payload, local_capacity, move || {
            let (compute,mut payloads)=if unified {
                let (compute,payload)=OwnedExpertWorkers::new_unified(cards,hidden,inter,source,owned_capacity,local_capacity as usize)?;
                (compute,Some(payload))
            }else{
            let payloads = if device_payload {
                Some(DevicePayloadWorkers::new(local_capacity as usize)?)
            } else {
                None
            };
            let compute = match owned_capacity {
                Some(capacity) => OwnedExpertWorkers::new_bounded(cards, hidden, inter, source, capacity)?,
                None => OwnedExpertWorkers::new(cards, hidden, inter, source)?,
            };
            (compute,payloads)
            };
            let mut runtime=crate::ep8_moe::r4_moe_segment::Runtime::new(compute);
            let mut fixed_projections=0u64;
            let mut allocations = 0u64;
            let mut reuses = 0u64;
            Ok(Box::new(move |batch: &mut [Contribution]| {
                mimo26f_kernels::set_device(0)?;
                if local&&batch.iter().any(|c|c.record.is_some()) {
                    if batch.iter().any(|c|!valid_record(c)){return Err(error("mixed or malformed local MoE record batch"));}
                    let ticket=batch[0].ticket;
                    let inputs:Vec<_>=batch.iter().map(|c|(c.owner,Arc::clone(c.record.as_ref().expect("validated actual local record owner")))).collect();
                    let state=runtime.idle()?;
                    if state.transport.is_some(){return Err(error("local MoE root cannot reuse a coordinator transport"));}
                    let round=state.round.as_mut().ok_or_else(||error("local MoE root requires a completed original matrix prefill"))?;
                    let output=state.compute.run_local_records(round,&inputs,ticket.epoch,ticket.ordinal,ticket.layer)?;
                    reuses+=1;fixed_projections+=(inputs.len()*8*3)as u64;
                    let mut resources=format!("{} payload=device route=device fixed_record_bytes=24672 route_metadata_host_input_bytes=0 route_plan_cpu_builds=0 r4_logical_projections_scope=legacy_cpu_plan_only device_route_logical_projections={fixed_projections} payload_card_workers=8 payload_host_input_bytes=0 payload_host_output_bytes=0 payload_acc_bytes_per_card={} payload_flag_bytes_per_card=4 payload_copy=block-strided transport_device_bytes=9764 r4_local_scope_requested_bytes=288 round_allocations={allocations} round_reuses={reuses}",state.compute.witness_line(),local_capacity as usize*6144*8);
                    let payloads=payloads.as_ref().ok_or_else(||error("local MoE root lost its original payload registry"))?;
                    for line in [payloads.host_phase_line(),payloads.return_frame_line()].into_iter().flatten(){resources.push(' ');resources.push_str(&line);}
                    return Ok((output.into_iter().map(|(_,row)|Response::Device(row)).collect(),resources));
                }
                if segment&&batch.iter().any(|c|c.record.is_some()) {
                    if batch.iter().any(|c|!valid_record(c)){return Err(error("mixed or malformed segment record batch"));}
                    let directory=route_directory.as_ref().ok_or_else(||error("segment route was not cold-admitted"))?;
                    let ticket=batch[0].ticket;
                    let inputs:Vec<_>=batch.iter().map(|c|(c.owner,Arc::clone(c.record.as_ref().expect("validated fixed segment owner")))).collect();
                    let payloads=payloads.as_mut().ok_or_else(||error("segment has no original payload actors"))?;
                    let output=runtime.run(directory,payloads,&inputs,ticket.epoch,ticket.ordinal,ticket.layer)?;
                    if output.iter().map(|(owner,_)|*owner).ne(inputs.iter().map(|(owner,_)|*owner)){
                        return Err(error("segment output owners differ from the accepted batch"));
                    }
                    reuses+=1;fixed_projections+=(inputs.len()*8*3)as u64;
                    let mut resources=format!("{} payload=device route=device fixed_record_bytes=24672 route_metadata_host_input_bytes=0 route_plan_cpu_builds=0 r4_logical_projections_scope=legacy_cpu_plan_only device_route_logical_projections={fixed_projections} payload_card_workers=8 payload_host_input_bytes=0 payload_host_output_bytes=0 payload_acc_bytes_per_card={} payload_flag_bytes_per_card=4 payload_copy=block-strided transport_device_bytes=9796 round_allocations={allocations} round_reuses={reuses}",runtime.witness()?,local_capacity as usize*6144*8);
                    for line in [payloads.host_phase_line(),payloads.return_frame_line()].into_iter().flatten(){resources.push(' ');resources.push_str(&line);}
                    return Ok((output.into_iter().map(|(_,row)|Response::Device(row)).collect(),resources));
                }
                let state=runtime.idle()?;
                let compute=&mut state.compute;let device=&mut state.round;let fixed_transport=&mut state.transport;
                if batch.iter().any(|c|c.record.is_some()) {
                    if batch.iter().any(|c|!valid_record(c)){return Err(error("mixed or malformed fixed record batch"));}
                    let directory=route_directory.as_ref().ok_or_else(||error("fixed route was not enabled at cold admission"))?;
                    let round=device.as_mut().ok_or_else(||error("fixed decode requires a completed native matrix prefill"))?;
                    if fixed_transport.is_none() {
                        *fixed_transport=Some(crate::ep8_moe::DeviceRouteTransport::new(round,directory,batch.len()*8)?);
                    }
                    let ticket=batch[0].ticket;
                    let inputs:Vec<_>=batch.iter().map(|c|(c.owner,Arc::clone(c.record.as_ref().expect("validated fixed owner")))).collect();
                    let payloads=payloads.as_mut().ok_or_else(||error("fixed route has no prepared payload actors"))?;
                    let transport=fixed_transport.as_mut().expect("installed fixed transport");
                    let outputs=round.run_fixed_records(transport,compute,payloads,&inputs,ticket.epoch,ticket.ordinal,ticket.layer)?;
                    if outputs.iter().map(|(owner,_)|*owner).ne(inputs.iter().map(|(owner,_)|*owner)) {
                        return Err(error("fixed response owners differ from the accepted batch"));
                    }
                    reuses+=1;
                    // Count actual accepted global token-slot projections only
                    // after all actors and copies completed. Padded local GPU
                    // templates are not logical routed expert invocations.
                    fixed_projections+=(inputs.len()*8*3) as u64;
                    let mut resources=format!("{} payload=device route=device fixed_record_bytes=24672 route_metadata_host_input_bytes=0 route_plan_cpu_builds=0 r4_logical_projections_scope=legacy_cpu_plan_only device_route_logical_projections={fixed_projections} payload_card_workers=8 payload_host_input_bytes=0 payload_host_output_bytes=0 payload_acc_bytes_per_card={} payload_flag_bytes_per_card=4 payload_copy=block-strided transport_device_bytes={} round_allocations={allocations} round_reuses={reuses}",compute.witness_line(),local_capacity as usize*6144*8,transport.bytes());
                    for line in [transport.host_phase_line(),payloads.host_phase_line(),payloads.return_frame_line()].into_iter().flatten(){resources.push(' ');resources.push_str(&line);}
                    return Ok((outputs.into_iter().map(|(_,row)|Response::Device(row)).collect(),resources));
                }
                let picked: Vec<u32> = batch
                    .iter()
                    .flat_map(|c| c.picked.iter().copied())
                    .collect();
                let weights: Vec<f32> = batch
                    .iter()
                    .flat_map(|c| c.weights.iter().copied())
                    .collect();
                if batch.iter().any(|c| c.rows > local_capacity) {
                    return Err(error("contribution exceeds prepared payload capacity"));
                }
                let reply_owners: Vec<u8> = batch.iter().map(|c| c.owner).collect();
                let owner_rows: Vec<_> = batch.iter().map(|c| (c.owner, c.rows)).collect();
                let owners = plan_token_owners(&owner_rows, local_capacity, device_payload)?;
                let ticket = batch[0].ticket;
                let plan = MoeShardPlan::build(
                    cards,
                    ticket.ordinal,
                    owners.len() as u32,
                    &picked,
                    &weights,
                    &owners,
                )?
                .with_tensor_layer(ticket.layer);
                match &mut *device {
                    Some(round) => {
                        if round_capacity.is_some() {round.reset_plan_bounded(plan.clone())?;}
                        else {round.reset_plan(plan.clone())?;}
                        reuses += 1;
                    }
                    slot @ None => {
                        *slot = Some(match round_capacity {
                            Some(capacity)=>MoeShardDevice::alloc_reusable_bounded(plan.clone(),capacity)?,
                            None=>MoeShardDevice::alloc_reusable(plan.clone())?,
                        });
                        allocations += 1;
                    }
                }
                let round = device.as_mut().expect("installed round");
                // Attention ownership is derived by each retained rank arena,
                // not asserted by the shared expert transport.
                round.set_attention_gate_owned(false);
                if let Some(payloads) = &mut payloads {
                    let inputs: Vec<_> = batch
                        .iter_mut()
                        .map(|c| {
                            c.device
                                .take()
                                .map(|row| (c.owner, row))
                                .ok_or_else(|| error("missing owned device contribution"))
                        })
                        .collect::<Result<_>>()?;
                    let output = if parallel {
                        round.run_device_parallel(compute, payloads, &inputs)?
                    } else {
                        round.run_device(compute, payloads, &inputs)?
                    };
                    if output
                        .iter()
                        .map(|(owner, _)| *owner)
                        .ne(reply_owners.iter().copied())
                    {
                        return Err(error(
                            "device result owner order differs from the fixed batch",
                        ));
                    }
                    let mut resources = format!(
                        "{} payload=device payload_card_workers=8 payload_host_input_bytes=0 payload_host_output_bytes=0 payload_acc_bytes_per_card={} payload_flag_bytes_per_card=4 payload_copy={} round_allocations={allocations} round_reuses={reuses}",
                        compute.witness_line(), local_capacity as usize * 6144 * 8,
                        if parallel { "block-strided" } else { "legacy-byte" }
                    );
                    if let Some(line)=payloads.return_frame_line(){resources.push(' ');resources.push_str(&line);}
                    if let Some((tokens,cells))=round.bounded_capacity() {
                        resources.push_str(&format!(" r4_round_token_capacity={tokens} r4_round_slot_capacity_cells={cells}"));
                    }
                    return Ok((
                        output
                            .into_iter()
                            .map(|(_, row)| Response::Device(row))
                            .collect(),
                        resources,
                    ));
                }
                let rows: Vec<Vec<f32>> = batch.iter().map(|c| c.row.clone()).collect();
                round.upload_token_rows(&rows)?;
                let _report = round.run(compute)?;
                let mut per_cell: Vec<Vec<Vec<f32>>> = vec![Vec::new(); cards as usize];
                for &owner in &owners {
                    let combined = round.read_comb_rows(owner as u32)?;
                    for (row, value) in plan.combine_rows(owner as u32).iter().zip(combined) {
                        let cell = &mut per_cell[row.card as usize];
                        if cell.len() <= row.src_row as usize {
                            cell.resize(row.src_row as usize + 1, Vec::new());
                        }
                        cell[row.src_row as usize] = value;
                    }
                }
                let output = plan.replay_combine(&per_cell)?;
                let resources = format!(
                    "{} round_allocations={allocations} round_reuses={reuses}",
                    compute.witness_line()
                );
                Ok((output.into_iter().map(Response::Host).collect(), resources))
            }) as Handler)
        })
    }

    #[cfg(test)]
    fn start<F>(cards: u32, active: Vec<u8>, hidden: u32, factory: F) -> Result<Self>
    where
        F: FnOnce() -> Result<Handler> + Send + 'static,
    {
        Self::start_mode(cards, active, hidden, false, factory)
    }

    #[cfg(test)]
    fn start_mode<F>(
        cards: u32,
        active: Vec<u8>,
        hidden: u32,
        device_payload: bool,
        factory: F,
    ) -> Result<Self>
    where
        F: FnOnce() -> Result<Handler> + Send + 'static,
    {
        Self::start_mode_capacity(cards, active, hidden, device_payload, 1, factory)
    }

    fn start_mode_capacity<F>(
        cards: u32, mut active: Vec<u8>, hidden: u32, device_payload: bool, local_capacity: u32, factory: F,
    ) -> Result<Self>
    where F: FnOnce() -> Result<Handler> + Send + 'static,
    {
        active.sort_unstable();
        let device_route=crate::r4_device_ops::route_directory()?.is_some();
        if cards != 8
            || active.is_empty()
            || active.len() > 8
            || hidden == 0
            || active.iter().any(|&r| r >= 8)
            || active.windows(2).any(|w| w[0] == w[1])
        {
            return Err(error("invalid fixed owner set or geometry"));
        }
        let (tx, rx) = mpsc::sync_channel(8);
        let cancelled = Arc::new(AtomicBool::new(false));
        let stats = Arc::new(Mutex::new(Stats::default()));
        let peers = (0..8)
            .map(|owner| {
                active.contains(&owner).then(|| Dp8MoePeer {
                    device_route,
                    local_capacity,
                    owner,
                    device_payload,
                    tx: tx.clone(),
                    cancelled: Arc::clone(&cancelled),
                })
            })
            .collect();
        drop(tx);
        let stop = Arc::clone(&cancelled);
        let report = Arc::clone(&stats);
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let worker = thread::Builder::new()
            .name("mimo26f-dp8-moe".into())
            .spawn(move || {
                let mut handler = match factory() {
                    Ok(handler) => handler,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                if ready_tx.send(Ok(())).is_err() {
                    return;
                }
                let mut previous = None;
                while !stop.load(Ordering::Acquire) {
                    let mut batch = Vec::with_capacity(active.len());
                    let deadline = Instant::now() + Duration::from_secs(120);
                    let outcome = match gather_bounded(
                        &rx,
                        &stop,
                        &active,
                        hidden,
                        device_payload,
                        local_capacity,
                        previous,
                        deadline,
                        &mut batch,
                    ) {
                        Ok(Gathered::Batch) => handler(&mut batch),
                        Ok(Gathered::Closed) => break,
                        Err(error) => Err(error),
                    };
                    match outcome {
                        Ok((rows, resources))
                            if rows.len() == batch.len()
                                && rows.iter().zip(&batch).all(|(row, contribution)| {
                                    row.valid_for_rows(contribution.owner, hidden, device_payload, contribution.rows)
                                }) =>
                        {
                            previous = Some(batch[0].ticket);
                            {
                                let mut stats = report.lock().expect("group stats");
                                stats.rounds += 1;
                                stats.resources = resources;
                            }
                            let mut failed_reply = false;
                            for (contribution, row) in batch.into_iter().zip(rows) {
                                failed_reply |= contribution.reply.send(Ok(row)).is_err();
                            }
                            let mut stats = report.lock().expect("group stats");
                            if failed_reply {
                                stats.failure = Some("attention reply receiver exited".into());
                                stop.store(true, Ordering::Release);
                            }
                        }
                        result => {
                            let message = match result {
                                Err(e) => e.to_string(),
                                Ok(_) => "invalid expert result shape".into(),
                            };
                            stop.store(true, Ordering::Release);
                            report.lock().expect("group stats").failure = Some(message.clone());
                            for contribution in batch {
                                let _ = contribution.reply.send(Err(error(&message)));
                            }
                        }
                    }
                }
            })
            .map_err(|e| error(&format!("thread spawn failed: {e}")))?;
        let group = Self {
            peers,
            cancelled,
            stats,
            thread: Some(worker),
        };
        ready_rx
            .recv()
            .map_err(|_| error("coordinator exited during startup"))??;
        // The group owns the worker before any fallible readiness return.
        if group.cancelled.load(Ordering::Acquire) {
            return Err(error("startup cancelled"));
        }
        Ok(group)
    }

    pub fn take_peer(&mut self, owner: u8) -> Result<Dp8MoePeer> {
        self.peers
            .get_mut(owner as usize)
            .and_then(Option::take)
            .ok_or_else(|| error("owner endpoint unavailable or already taken"))
    }

    pub fn cancellation(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancelled)
    }

    pub fn witness_line(&self) -> Result<String> {
        let stats = self
            .stats
            .lock()
            .map_err(|_| error("stats lock poisoned"))?;
        if let Some(message) = &stats.failure {
            return Err(error(message));
        }
        Ok(format!(
            "mimo26f-dp8-moe rounds={} {}",
            stats.rounds, stats.resources
        ))
    }
}

impl Drop for Dp8MoeGroup {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
        self.peers.clear();
        if let Some(worker) = self.thread.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
fn gather(rx:&mpsc::Receiver<Contribution>,cancelled:&AtomicBool,active:&[u8],hidden:u32,device_payload:bool,previous:Option<Ticket>,deadline:Instant,batch:&mut Vec<Contribution>)->Result<Gathered> {
    gather_bounded(rx,cancelled,active,hidden,device_payload,3,previous,deadline,batch)
}

fn gather_bounded(
    rx: &mpsc::Receiver<Contribution>,
    cancelled: &AtomicBool,
    active: &[u8],
    hidden: u32,
    device_payload: bool,
    local_capacity: u32,
    previous: Option<Ticket>,
    deadline: Instant,
    batch: &mut Vec<Contribution>,
) -> Result<Gathered> {
    let mut seen = BTreeSet::new();
    while batch.len() < active.len() {
        if cancelled.load(Ordering::Acquire) {
            return Err(error("group cancelled during gather"));
        }
        if Instant::now() >= deadline {
            return Err(error("missing owner contribution deadline"));
        }
        let c = match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(c) => c,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) if batch.is_empty() => {
                return Ok(Gathered::Closed);
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(error("endpoints closed with an incomplete batch"));
            }
        };
        let valid = matches!(c.rows, 1 | 3 | 32 | 64) && c.rows <= local_capacity
            && (device_payload || c.rows == 1)
            && active.contains(&c.owner)
            && seen.insert(c.owner)
            && if c.record.is_some() {
                device_payload&&valid_record(&c)
            } else if device_payload {
                c.row.is_empty()
                    && c.device.as_ref().is_some_and(|row| {
                        row.owns_device_storage()
                            && row.device() == c.owner as i32
                            && row.bytes() == c.rows as usize * hidden as usize * 4
                    })
            } else {
                c.device.is_none()
                    && c.row.len() == hidden as usize
                    && c.row.iter().all(|v| v.is_finite())
            }
            && (c.record.is_some() || (c.picked.len() == c.rows as usize * crate::ROUTED_TOP_K as usize
            && c.weights.len() == c.rows as usize * crate::ROUTED_TOP_K as usize
            && c.picked
                .iter()
                .all(|&e| e < crate::ep8::EP8_EXPERTS_PER_LAYER)
            && c.weights.iter().all(|v| v.is_finite())))
            && batch.first().is_none_or(|first| first.ticket == c.ticket && first.rows == c.rows)
            && batch.first().is_none_or(|first|first.record.is_some()==c.record.is_some())
            && match previous {
                None => c.ticket.epoch == 1 && c.ticket.ordinal == 0,
                Some(p) => {
                    (c.ticket.epoch == p.epoch
                        && c.ticket.ordinal == p.ordinal + 1
                        && c.ticket.layer > p.layer)
                        || (c.ticket.epoch == p.epoch + 1 && c.ticket.ordinal == 0)
                }
            };
        batch.push(c);
        if !valid {
            return Err(error("owner, shape, layer or epoch contract violated"));
        }
    }
    batch.sort_by_key(|c| c.owner);
    Ok(Gathered::Batch)
}

fn plan_token_owners(rows: &[(u8, u32)], capacity: u32, device: bool) -> Result<Vec<u8>> {
    if device {matrix_owners(rows, capacity)} else {Ok(rows.iter().map(|&(owner,_)|owner).collect())}
}

fn matrix_owners(rows: &[(u8, u32)], capacity: u32) -> Result<Vec<u8>> {
    if !matches!(rows.len(), 1 | 8) || !matches!(capacity, 1 | 3 | 32 | 64) {
        return Err(error("matrix owner set or prepared capacity refused"));
    }
    let mut seen = BTreeSet::new();
    let mut owners = Vec::new();
    for &(owner, count) in rows {
        if owner >= 8 || !seen.insert(owner) || !matches!(count, 1 | 3 | 32 | 64) || count > capacity
            || count != rows[0].1 {
            return Err(error("duplicate owner or inconsistent matrix rows"));
        }
        owners.extend(std::iter::repeat_n(owner, count as usize));
    }
    Ok(owners)
}

fn error(message: &str) -> Error {
    Error::new(format!("dp8-moe: {message}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn actual_matrix_token_owners_repeat_but_replies_remain_unique() {
        assert_eq!(plan_token_owners(&[(0,1),(7,1)],1,false).unwrap(),vec![0,7]);
        assert!(plan_token_owners(&[(0,1),(7,1)],1,true).is_err());
        assert_eq!(matrix_owners(&[(0, 3)], 3).unwrap(), vec![0, 0, 0]);
        assert_eq!(matrix_owners(&[(0, 1)], 3).unwrap(), vec![0]);
        let rows: Vec<_> = (0..8).map(|owner| (owner, 3)).collect();
        let tokens = matrix_owners(&rows, 3).unwrap();
        assert_eq!(tokens.len(), 24);
        assert_eq!(tokens.iter().copied().collect::<BTreeSet<_>>().len(), 8);
        for invalid in [vec![], vec![(0, 0)], vec![(0, 2)], vec![(8, 3)], vec![(0, 4)],
            vec![(0, 1), (1, 1)], vec![(0, 1); 8]] {
            assert!(matrix_owners(&invalid, 3).is_err());
        }
        assert!(matrix_owners(&[(0, 3)], 1).is_err());
        let mut mixed = rows;
        mixed[7].1 = 1;
        assert!(matrix_owners(&mixed, 3).is_err());
    }

    #[test]
    fn accepted_device_response_waits_for_drain_even_after_cancellation() {
        let cancelled = Arc::new(AtomicBool::new(true));
        let stop = Arc::clone(&cancelled);
        let (reply, pending) = mpsc::sync_channel(1);
        let (done, completed) = mpsc::sync_channel(1);
        let worker = thread::spawn(move || {
            done.send(receive_response(&pending, &stop, true)).unwrap();
        });
        assert!(matches!(
            completed.recv_timeout(Duration::from_millis(150)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        reply.send(Ok(17u32)).unwrap();
        assert_eq!(
            completed
                .recv_timeout(Duration::from_secs(2))
                .unwrap()
                .unwrap(),
            17
        );
        worker.join().unwrap();
        let (reply, pending) = mpsc::sync_channel::<Result<u32>>(1);
        drop(reply);
        assert!(receive_response(&pending, &cancelled, true)
            .unwrap_err()
            .to_string()
            .contains("closed before drain"));
    }

    #[test]
    fn block_copy_opt_in_cannot_change_the_host_mode() {
        assert!(!parallel_mode(None, false).unwrap());
        assert!(!parallel_mode(Some("0"), false).unwrap());
        assert!(!parallel_mode(None, true).unwrap());
        assert!(parallel_mode(Some("1"), true).unwrap());
        assert!(parallel_mode(Some("1"), false).is_err());
        for value in ["", "true", "2", " 1"] {
            assert!(parallel_mode(Some(value), true).is_err());
        }
    }

    #[test]
    fn explicit_device_mode_and_result_storage_cannot_silently_degrade() {
        assert!(!device_mode(None).unwrap());
        assert!(!device_mode(Some("0")).unwrap());
        assert!(device_mode(Some("1")).unwrap());
        for value in ["", "true", "2", " 1"] {
            assert!(device_mode(Some(value)).is_err());
        }
        assert!(Response::Host(vec![1.; 4]).valid_for(0, 4, false));
        assert!(!Response::Host(vec![1.; 4]).valid_for(0, 4, true));
        assert!(!Response::Host(vec![f32::NAN; 4]).valid_for(0, 4, false));
        let view = DeviceBuf::from_dev_ptr(std::ptr::null_mut(), 16);
        assert!(!Response::Device(view).valid_for(0, 4, true));
        struct NeverRead;
        impl ExpertTensorSource for NeverRead {
            fn tensor(&self, _: u32, _: u32, _: &str) -> Result<Vec<u8>> {
                panic!("invalid device owner set reached expert staging");
            }
        }
        assert!(
            Dp8MoeGroup::new_with_mode(8, vec![0, 7], 6144, 2048, Box::new(NeverRead), true)
                .err()
                .unwrap()
                .to_string()
                .contains("one or eight fixed owners")
        );
    }

    fn group() -> Dp8MoeGroup {
        Dp8MoeGroup::start(8, vec![0, 7], 4, || {
            Ok(Box::new(|batch| {
                Ok((
                    batch
                        .iter()
                        .map(|c| Response::Host(c.row.clone()))
                        .collect(),
                    "echo".into(),
                ))
            }))
        })
        .unwrap()
    }
    fn call(peer: &mut Dp8MoePeer, epoch: u64, ordinal: u32) -> Result<Vec<f32>> {
        peer.compute(
            epoch,
            ordinal,
            ordinal + 3,
            vec![peer.owner as f32; 4],
            vec![0; 8],
            vec![0.125; 8],
        )
    }
    #[test]
    fn incompatible_wire_width_is_refused_before_any_device_setup() {
        struct NeverRead;
        impl ExpertTensorSource for NeverRead {
            fn tensor(&self, _: u32, _: u32, _: &str) -> Result<Vec<u8>> {
                panic!("invalid geometry reached expert staging");
            }
        }
        let result = Dp8MoeGroup::new(8, vec![0], 512, 512, Box::new(NeverRead));
        assert!(result
            .err()
            .unwrap()
            .to_string()
            .contains("fixed wire hidden width"));
    }

    #[test]
    fn close_with_an_incomplete_batch_remains_a_named_error() {
        let (tx, rx) = mpsc::sync_channel(8);
        let (reply, _) = mpsc::sync_channel(1);
        tx.send(Contribution {
                rows: 1,
            owner: 0,
            ticket: Ticket {
                epoch: 1,
                ordinal: 0,
                layer: 3,
            },
            row: vec![1.0; 4],
            device: None,
            record:None,
            picked: vec![0; 8],
            weights: vec![0.125; 8],
            reply,
        })
        .unwrap();
        drop(tx);
        let mut retained = Vec::new();
        let result = gather(
            &rx,
            &AtomicBool::new(false),
            &[0, 7],
            4,
            false,
            None,
            Instant::now() + Duration::from_secs(1),
            &mut retained,
        );
        assert!(result
            .err()
            .unwrap()
            .to_string()
            .contains("incomplete batch"));
        assert_eq!(retained.len(), 1);
    }

    #[test]
    fn normal_endpoint_close_preserves_completed_round_witness() {
        let mut group = group();
        let mut a = group.take_peer(0).unwrap();
        let mut b = group.take_peer(7).unwrap();
        let worker = thread::spawn(move || call(&mut b, 1, 0).unwrap());
        call(&mut a, 1, 0).unwrap();
        drop(a);
        worker.join().unwrap();
        // Joining makes the EOF state deterministic rather than relying on sleep.
        group.thread.take().unwrap().join().unwrap();
        assert!(group.witness_line().unwrap().contains("rounds=1"));
    }

    #[test]
    fn distinct_owners_scatter_to_their_own_reply_and_advance_epoch() {
        let mut group = group();
        let mut a = group.take_peer(0).unwrap();
        let mut b = group.take_peer(7).unwrap();
        let worker = thread::spawn(move || {
            for (epoch, ordinal) in [(1, 0), (1, 1), (2, 0)] {
                assert_eq!(call(&mut b, epoch, ordinal).unwrap(), vec![7.0; 4]);
            }
        });
        for (epoch, ordinal) in [(1, 0), (1, 1), (2, 0)] {
            assert_eq!(call(&mut a, epoch, ordinal).unwrap(), vec![0.0; 4]);
        }
        worker.join().unwrap();
        assert!(group.witness_line().unwrap().contains("rounds=3"));
    }
    #[test]
    fn mismatch_poison_replies_and_prevents_reuse() {
        let mut group = group();
        let mut a = group.take_peer(0).unwrap();
        let mut b = group.take_peer(7).unwrap();
        let worker = thread::spawn(move || call(&mut b, 2, 0));
        assert!(call(&mut a, 1, 0).is_err());
        assert!(worker.join().unwrap().is_err());
        assert!(call(&mut a, 1, 0).is_err());
        assert!(group.witness_line().is_err());
    }
    #[test]
    fn cancelled_missing_owner_and_startup_failure_are_reclaimed() {
        let mut group = group();
        let mut a = group.take_peer(0).unwrap();
        let stop = group.cancellation();
        let worker = thread::spawn(move || call(&mut a, 1, 0));
        stop.store(true, Ordering::Release);
        assert!(worker.join().unwrap().is_err());
        drop(group);
        assert!(Dp8MoeGroup::start(8, vec![0], 4, || Err(error("startup probe"))).is_err());
    }
    #[test]
    fn duplicate_owner_shape_and_stale_epoch_never_reach_compute() {
        for malformed in ["duplicate", "shape", "stale", "layer"] {
            let (tx, rx) = mpsc::sync_channel(8);
            let make = |owner, ticket, width| {
                let (reply, _) = mpsc::sync_channel(1);
                Contribution {
                rows: 1,
                    owner,
                    ticket,
                    row: vec![1.0; width],
                    device: None,
            record:None,
                    picked: vec![0; 8],
                    weights: vec![0.125; 8],
                    reply,
                }
            };
            let ticket = Ticket {
                epoch: 1,
                ordinal: 0,
                layer: 3,
            };
            tx.send(make(0, ticket, 4)).unwrap();
            let second = match malformed {
                "duplicate" => make(0, ticket, 4),
                "shape" => make(7, ticket, 3),
                "layer" => make(7, Ticket { layer: 4, ..ticket }, 4),
                _ => make(7, ticket, 4),
            };
            tx.send(second).unwrap();
            let previous = (malformed == "stale").then_some(ticket);
            assert!(gather(
                &rx,
                &AtomicBool::new(false),
                &[0, 7],
                4,
                false,
                previous,
                Instant::now() + Duration::from_secs(1),
                &mut Vec::new()
            )
            .is_err());
        }
    }
}

#[cfg(test)]
mod owned_prefill_mode_tests {
    use super::*;
    #[test]
    fn owned_prefill_is_explicit_and_capacity_follows_actual_global_rows() {
        for rows in [1,3] { assert!(!owned_matrix_mode(None,rows).unwrap()); assert!(!owned_matrix_mode(Some("0"),rows).unwrap()); }
        assert!(owned_matrix_mode(Some("1"),3).unwrap());
        for rows in [0,1,8,32,64] { assert!(owned_matrix_mode(Some("1"),rows).is_err()); }
        for value in ["", "true", "2"] { assert!(owned_matrix_mode(Some(value),3).is_err()); }
        assert_eq!(owned_factory_capacity(true,8,3).unwrap(),Some(24));
        for (active,rows) in [(1,3),(8,1),(8,32),(7,3),(0,3)] { assert!(owned_factory_capacity(true,active,rows).is_err()); }
        assert_eq!(owned_factory_capacity(false,1,3).unwrap(),None);
        assert_eq!(owned_factory_capacity(false,8,1).unwrap(),None);
        assert_eq!(crate::r4_grouped_moe::bounded_reservation(24).unwrap(),640<<20);
        assert_eq!(crate::r4_grouped_moe::reservation(3).unwrap(),16<<20);
        assert_eq!(crate::r4_grouped_moe::reservation(1).unwrap(),8<<20);
    }
}

#[cfg(test)]
mod wide_matrix_owner_tests {
    use super::*;
    #[test]
    fn wide_capacity_and_every_token_owner_are_bounded() {
        for rows in [32,64] {for active in [1,8] {
            assert_eq!(wide_factory_capacity(true,active,rows).unwrap(),Some(active as u32*rows));
            let input:Vec<_>=(0..active as u8).map(|rank|(rank,rows)).collect();
            let owners=matrix_owners(&input,rows).unwrap();assert_eq!(owners.len(),active*rows as usize);
            for (token,owner) in owners.iter().enumerate() {assert_eq!(*owner, (token/rows as usize) as u8);}
            let decode:Vec<_>=(0..active as u8).map(|rank|(rank,1)).collect();assert_eq!(matrix_owners(&decode,rows).unwrap().len(),active);
        }}
        assert!(!wide_matrix_mode(None,3).unwrap());assert!(wide_matrix_mode(Some("1"),32).unwrap());assert!(wide_matrix_mode(Some("1"),64).unwrap());
        for rows in [0,1,3,31,33,63,65] {assert!(wide_matrix_mode(Some("1"),rows).is_err());}
        for value in ["", "true", "2"] {assert!(wide_matrix_mode(Some(value),64).is_err());}
        assert!(matrix_owners(&[(0,64)],32).is_err());assert!(matrix_owners(&[(0,32);8],64).is_err());
        for active in [0,2,7,9] {assert!(wide_factory_capacity(true,active,64).is_err());}
    }
}

impl Dp8MoePeer {
    pub(crate) fn uses_device_route(&self)->bool {self.device_route}
    pub(crate) fn compute_device_record(&mut self,epoch:u64,ordinal:u32,layer:u32,
        record:crate::r4_route_producer::RecordLease)->Result<DeviceBuf> {
        if !self.device_payload||!self.device_route||self.cancelled.load(Ordering::Acquire) {
            return Err(error("fixed record endpoint unavailable"));
        }
        {
            let row=record.lock().map_err(|_|error("fixed source owner poisoned"))?;
            if !row.owns_device_storage()||row.device()!=i32::from(self.owner)||row.bytes()!=6144*4+96 {
                return Err(error("fixed source physical owner or extent mismatch"));
            }
        }
        let (reply,rx)=mpsc::sync_channel(1);
        self.tx.send(Contribution{rows:1,owner:self.owner,ticket:Ticket{epoch,ordinal,layer},record:Some(record),
            row:Vec::new(),device:None,picked:Vec::new(),weights:Vec::new(),reply}).map_err(|_|error("fixed record coordinator exited"))?;
        match receive_response(&rx,&self.cancelled,true)? {
            Response::Device(row)=>Ok(row),Response::Host(_)=>Err(error("fixed record received a host response")),
        }
    }
}

fn valid_record(c:&Contribution)->bool {
    fixed_record_ticket(c.rows,c.ticket)&&c.row.is_empty()&&c.device.is_none()&&c.picked.is_empty()&&c.weights.is_empty()
        &&c.record.as_ref().is_some_and(|lease|lease.lock().ok().is_some_and(|row|
            fixed_record_extent(c.owner,row.owns_device_storage(),row.device(),row.bytes())))
}

fn fixed_record_extent(owner:u8,owned:bool,device:i32,bytes:usize)->bool {
    owner<8&&owned&&device==i32::from(owner)&&bytes==6144*4+96
}
fn fixed_record_ticket(rows:u32,ticket:Ticket)->bool {
    rows==1&&ticket.ordinal.checked_add(3)==Some(ticket.layer)&&(3..78).contains(&ticket.layer)
}

#[cfg(test)]
mod fixed_record_admission_tests {
    use super::*;
    #[test]
    fn physical_extent_rejects_borrowed_foreign_truncated_and_oversized_records() {
        for owner in 0..8 {
            assert!(fixed_record_extent(owner,true,i32::from(owner),24672));
            assert!(!fixed_record_extent(owner,false,i32::from(owner),24672));
            assert!(!fixed_record_extent(owner,true,(i32::from(owner)+1)%8,24672));
            for bytes in [0,24576,24671,24673,usize::MAX] {
                assert!(!fixed_record_extent(owner,true,i32::from(owner),bytes));
            }
        }
        assert!(!fixed_record_extent(8,true,8,24672));
        // A real non-owning DeviceBuf view must fail before dereferencing any
        // pointer or submitting device work, in both CPU and CUDA builds.
        let (reply,_)=mpsc::sync_channel(1);
        let view=DeviceBuf::from_dev_ptr(0x10000usize as *mut _,24672);
        let c=Contribution{rows:1,owner:0,ticket:Ticket{epoch:2,ordinal:0,layer:3},row:Vec::new(),device:None,
            record:Some(Arc::new(Mutex::new(view))),picked:Vec::new(),weights:Vec::new(),reply};
        assert!(!valid_record(&c));
    }
    #[test]
    fn all_sparse_trunk_tickets_require_one_row_and_the_exact_plan_ordinal() {
        for layer in 3..78 {
            let ticket=Ticket{epoch:2,ordinal:layer-3,layer};
            assert!(fixed_record_ticket(1,ticket));
            for rows in [0,3,8,32,64,u32::MAX] {assert!(!fixed_record_ticket(rows,ticket));}
            assert!(!fixed_record_ticket(1,Ticket{ordinal:layer-2,..ticket}));
        }
        for ticket in [Ticket{epoch:1,ordinal:0,layer:2},Ticket{epoch:1,ordinal:75,layer:78},
            Ticket{epoch:1,ordinal:u32::MAX,layer:3}] {assert!(!fixed_record_ticket(1,ticket));}
    }
}
