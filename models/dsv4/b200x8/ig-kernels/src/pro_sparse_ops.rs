//! Guarded BF16 Pro sparse MLA through the existing TRT cubin runner.
#[cfg(not(ig_no_cuda))]
use crate::DsFmhaParams;
use crate::{DeviceBuf, FmhaRunner};
#[cfg(not(ig_no_cuda))]
use std::ffi::c_void;
use std::{marker::PhantomData, rc::Rc, thread::ThreadId};
#[cfg(not(ig_no_cuda))]
extern "C" {
    fn ig_pro_sparse_validate(
        q: *const c_void,
        swa: *const c_void,
        dense: *const c_void,
        sinks: *const f32,
        pages: *const i32,
        seq: *const i32,
        cumq: *const i32,
        lengths: *const i32,
        flag: *mut i32,
        maximum: *mut u32,
        m: i32,
        width: i32,
        ns: i32,
        nd: i32,
    ) -> i32;
    fn ig_pro_sparse_output(output: *const c_void, m: i32, flag: *mut i32) -> i32;
}
#[derive(Clone, Copy, Debug)]
pub struct ProSparseGeometry {
    pub m: u32,
    pub width: u32,
    pub swa_rows: u32,
    pub dense_rows: u32,
}
impl ProSparseGeometry {
    /// Both TMA descriptors reuse shapeK; page IDs retain per-pool bounds.
    pub fn descriptor_rows(self) -> u32 {
        self.swa_rows.max(self.dense_rows)
    }
    /// Q/O, padded SWA, padded dense, pages, seq, cumQ, lengths, F32 sinks.
    pub fn bytes(self) -> Result<[usize; 8], String> {
        if self.m == 0
            || self.m > 128
            || !matches!(self.width, 128 | 256 | 1152 | 8320)
            || self.swa_rows == 0
            || self.swa_rows > 16384
            || self.dense_rows > 262144
        {
            return Err("Pro sparse geometry exceeds its H128 D512 qualification domain".into());
        }
        Ok([
            self.m as usize * 128 * 512 * 2,
            (self.swa_rows as usize + 128) * 512 * 2,
            (self.dense_rows as usize + 128) * 512 * 2,
            self.m as usize * self.width as usize * 4,
            self.m as usize * 4,
            (self.m as usize + 1) * 4,
            self.m as usize * 4,
            128 * 4,
        ])
    }
    pub fn table_contract(
        self,
        pages: &[i32],
        seq: &[i32],
        cumq: &[i32],
        lengths: &[i32],
    ) -> Result<(), String> {
        self.bytes()?;
        let m = self.m as usize;
        let width = self.width as usize;
        if pages.len() != m * width
            || seq.len() != m
            || cumq.len() != m + 1
            || lengths.len() != m
            || cumq.iter().enumerate().any(|(i, &n)| n != i as i32)
            || seq.iter().any(|&n| !(1..=1048576).contains(&n))
        {
            return Err(
                "Pro sparse metadata extent, position length, or cumulative Q is invalid".into(),
            );
        }
        for ((row, &len), &context) in pages.chunks_exact(width).zip(lengths).zip(seq) {
            let visible = context.min(128) as usize;
            if len < 128
                || len > self.width as i32
                || !row[..128].iter().any(|&n| n >= 0)
                || row.iter().enumerate().any(|(j, &n)| {
                    if j < 128 {
                        if j < visible {
                            n < 0 || n >= self.swa_rows as i32
                        } else {
                            n != -1
                        }
                    } else if j < len as usize {
                        n < 0 || n >= self.dense_rows as i32
                    } else {
                        n != -1
                    }
                })
            {
                return Err(
                    "Pro sparse page ID, fixed SWA prefix, or compressed length is invalid".into(),
                );
            }
        }
        Ok(())
    }
}
pub fn selected_contract(info: &str) -> Result<(), String> {
    let fields: std::collections::BTreeMap<_, _> =
        info.split(", ").filter_map(|s| s.split_once('=')).collect();
    for (name, value) in [
        ("dtypeQ", "6"),
        ("dtypeK", "6"),
        ("dtypeV", "6"),
        ("dtypeOut", "6"),
        ("tileScheduler", "0"),
        ("multiCtasKvMode", "0"),
        ("headDimQk", "512"),
        ("headDimV", "512"),
        ("tileSizeKv", "128"),
        ("numTokensPerPage", "1"),
        ("sparseType", "2"),
        ("variant", "plain"),
    ] {
        if fields.get(name).copied() != Some(value) {
            return Err(format!(
                "Pro sparse selected kernel violates {name}={value}"
            ));
        }
    }
    Ok(())
}
/// Exact existing TRT scratch split plus the shared caller semaphore rule.
/// Words: scratch, counter, stats, partialO, CTAs, SMs, stepQ, VperCTA,
/// twoCTA, mode, scheduler, gridX/Y/Z, maxCtasQ/Kv.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProSparseWorkspace {
    words: [u64; 16],
}
impl ProSparseWorkspace {
    pub fn from_fields(words: [u64; 16], m: u32) -> Result<Self, String> {
        let bad =
            || "Pro sparse selected workspace fields violate the checked BF16 layout".to_owned();
        if m == 0
            || m > 128
            || words[5] != 148
            || words[6] != 64
            || !matches!(words[7], 128 | 256 | 512)
            || words[8] > 1
            || !matches!(words[9], 0 | 2)
            || words[10] > 1
            || words[11..16].contains(&0)
            || (words[9] == 2 && (words[4] > words[5] || words[10] != 0))
        {
            return Err(bad());
        }
        let product = |a: u64, b: u64| a.checked_mul(b).ok_or_else(bad);
        let total = product(product(words[11], words[12])?, words[13])?;
        let stats = product(product(words[5], words[6])?, 8)?;
        let partial = if words[9] == 2 {
            product(
                product(
                    product(product(total, words[6])?, words[7])?,
                    if words[8] == 1 { 2 } else { 1 },
                )?,
                2,
            )?
        } else {
            0
        };
        let scratch = stats.checked_add(partial).ok_or_else(bad)?;
        let slots = (u64::from(m) * 128)
            .max(words[5])
            .checked_add(7)
            .ok_or_else(bad)?
            / 8
            * 8;
        let counter = product(slots, 4)?;
        if words[..5] != [scratch, counter, stats, partial, total] {
            return Err(bad());
        }
        usize::try_from(
            scratch
                .checked_add(counter)
                .and_then(|n| n.checked_add(512))
                .ok_or_else(bad)?,
        )
        .map_err(|_| bad())?;
        Ok(Self { words })
    }
    pub fn fields(self) -> [u64; 16] {
        self.words
    }
    pub fn scratch_bytes(self) -> usize {
        self.words[0] as usize
    }
    pub fn counter_bytes(self) -> usize {
        self.words[1] as usize
    }
    pub fn allocation_bytes(self) -> u64 {
        self.words[0] + self.words[1] + 512
    }
}
pub fn selected_plan_contract(info: &str, plan: ProSparseWorkspace) -> Result<(), String> {
    let fields: std::collections::BTreeMap<_, _> =
        info.split(", ").filter_map(|s| s.split_once('=')).collect();
    for (name, value) in [
        ("dtypeQ", "6"),
        ("dtypeK", "6"),
        ("dtypeV", "6"),
        ("dtypeOut", "6"),
        ("headDimQk", "512"),
        ("headDimV", "512"),
        ("tileSizeQ", "64"),
        ("tileSizeKv", "128"),
        ("numTokensPerPage", "1"),
        ("sparseType", "2"),
        ("variant", "plain"),
        ("numInstsQ", "1"),
        ("numInstsKv", "1"),
    ] {
        if fields.get(name).copied() != Some(value) {
            return Err(format!("Pro sparse selected plan violates {name}={value}"));
        }
    }
    for (name, index) in [
        ("headDimPerCtaV", 7),
        ("uses2CtaMma", 8),
        ("multiCtasKvMode", 9),
        ("tileScheduler", 10),
    ] {
        if fields.get(name).and_then(|n| n.parse::<u64>().ok()) != Some(plan.words[index]) {
            return Err(format!(
                "Pro sparse workspace disagrees with selected {name}"
            ));
        }
    }
    Ok(())
}
pub struct ProSparseRun {
    pub selected_kernel: String,
    pub workspace: ProSparseWorkspace,
}
pub struct ProSparseInputs<'a> {
    pub q: &'a DeviceBuf,
    pub swa: &'a DeviceBuf,
    pub dense: &'a DeviceBuf,
    pub pages: &'a DeviceBuf,
    pub seq: &'a DeviceBuf,
    pub cumq: &'a DeviceBuf,
    pub lengths: &'a DeviceBuf,
    pub sinks: &'a DeviceBuf,
}
pub fn available() -> bool {
    cfg!(not(ig_no_cuda))
}

/// Pro-only ownership over the existing runner. The legacy runner is Send;
/// this consumer is bound to its creating thread and selected device.
pub struct ProSparseRunner {
    inner: FmhaRunner,
    device: i32,
    thread: ThreadId,
    reserve: u64,
    _not_send: PhantomData<Rc<()>>,
}
impl ProSparseRunner {
    pub fn new(reserve: u64) -> Result<Self, String> {
        if !available() {
            return Err("Pro sparse runner requires CUDA".into());
        }
        let device = crate::get_device();
        if device < 0 {
            return Err("Pro sparse runner has no selected device".into());
        }
        Ok(Self {
            inner: FmhaRunner::new(6, 6, 6, 6).map_err(|e| e.to_string())?,
            device,
            thread: std::thread::current().id(),
            reserve,
            _not_send: PhantomData,
        })
    }
    pub fn device(&self) -> i32 {
        self.device
    }
    fn check(&self) -> Result<(), String> {
        if self.device != crate::get_device() || self.thread != std::thread::current().id() {
            return Err("Pro sparse runner called outside its creating thread/device".into());
        }
        Ok(())
    }
}

pub fn run(
    runner: &ProSparseRunner,
    output: &mut DeviceBuf,
    input: ProSparseInputs<'_>,
    shape: ProSparseGeometry,
) -> Result<ProSparseRun, String> {
    runner.check()?;
    let b = shape.bytes()?;
    let owners = [
        (input.q, b[0]),
        (input.swa, b[1]),
        (input.dense, b[2]),
        (input.pages, b[3]),
        (input.seq, b[4]),
        (input.cumq, b[5]),
        (input.lengths, b[6]),
        (input.sinks, b[7]),
        (&*output, b[0]),
    ];
    if owners.iter().any(|(v, n)| v.bytes() < *n) {
        return Err("Pro sparse buffer is shorter than its geometry".into());
    }
    #[cfg(ig_no_cuda)]
    {
        let _ = (&runner.inner, runner.reserve);
        Err("Pro sparse attention requires the real CUDA runner".into())
    }
    #[cfg(not(ig_no_cuda))]
    {
        let device = crate::get_device();
        for (i, (a, _)) in owners.iter().enumerate() {
            if a.is_pinned() || a.device() != device || a.ptr().is_null() {
                return Err("Pro sparse requires resident selected-device owners".into());
            }
            let start = a.ptr() as usize;
            let end = start
                .checked_add(a.bytes())
                .ok_or("Pro sparse pointer overflow")?;
            for (other, _) in &owners[..i] {
                let second = other.ptr() as usize;
                let second_end = second
                    .checked_add(other.bytes())
                    .ok_or("Pro sparse pointer overflow")?;
                if start < second_end && second < end {
                    return Err("Pro sparse owners overlap".into());
                }
            }
        }
        let mut p = DsFmhaParams::new();
        p.q = input.q.ptr();
        p.kv_pool = input.dense.ptr();
        p.sliding_kv_pool = input.swa.ptr();
        p.page_idx = input.pages.ptr().cast();
        p.seq_lens_kv = input.seq.ptr().cast();
        p.cum_seq_lens_q = input.cumq.ptr().cast();
        p.sparse_topk_lens = input.lengths.ptr().cast();
        p.o = output.ptr_mut();
        p.attention_sinks = input.sinks.ptr();
        p.batch = shape.m as i32;
        p.heads_q = 128;
        p.heads_kv = 1;
        p.head_dim_qk = 512;
        p.head_dim_v = 512;
        p.max_seq_q = 1;
        p.max_seq_kv = shape.width as i32;
        p.sum_seq_q = shape.m as i32;
        p.sum_seq_kv = 0;
        // KernelParams.h reuses shapeK for the SWA TMA descriptor. The common
        // descriptor extent must cover both pools; device guards still bound
        // each page ID to that pool's own logical rows plus its zero tail.
        p.max_pages_per_seq = shape.width as i32;
        p.tokens_per_page = 1;
        p.num_pages_in_pool = shape.descriptor_rows() as i32;
        p.kernel_type = 1;
        p.mask_type = 0;
        p.tile_scheduler = 0;
        p.multi_ctas_kv = 0;
        p.sparse_type = 2;
        p.sparse_topk = shape.width as i32;
        p.uses_shared_paged_kv_idx = 1;
        p.attention_window = 128;
        p.scale_q = 1.0;
        let info = runner.inner.describe(&p).map_err(|e| e.to_string())?;
        let plan = ProSparseWorkspace::from_fields(
            runner.inner.pro_workspace(&p).map_err(|e| e.to_string())?,
            shape.m,
        )?;
        selected_plan_contract(&info, plan)?;
        let required = plan
            .allocation_bytes()
            .checked_add(12)
            .and_then(|n| n.checked_add(runner.reserve))
            .ok_or("Pro sparse reserve arithmetic overflow")?;
        if (crate::mem_info(device).map_err(|e| e.to_string())?.0 as u64) < required {
            return Err("Pro sparse workspace would violate the owner reserve".into());
        }
        let mut scratch =
            DeviceBuf::alloc(plan.scratch_bytes() + 256).map_err(|e| e.to_string())?;
        let mut counter =
            DeviceBuf::alloc(plan.counter_bytes() + 256).map_err(|e| e.to_string())?;
        for owner in [&scratch, &counter] {
            if owner.is_pinned()
                || owner.device() != device
                || owner.ptr().is_null()
                || !(owner.ptr() as usize).is_multiple_of(16)
            {
                return Err(
                    "Pro sparse workspace must be aligned resident memory on the selected device"
                        .into(),
                );
            }
        }
        scratch
            .write(plan.scratch_bytes(), &[0xa5; 256])
            .map_err(|e| e.to_string())?;
        counter
            .write(plan.counter_bytes(), &[0xa5; 256])
            .map_err(|e| e.to_string())?;
        // Shared caller rule: independent query-row semaphores, zeroed on SPT.
        // Scratch is initialized as qualification data; no capture claim here.
        let init = (|| {
            crate::zero(&mut scratch, plan.scratch_bytes()).map_err(|e| e.to_string())?;
            crate::zero(&mut counter, plan.counter_bytes()).map_err(|e| e.to_string())?;
            Ok::<_, String>(())
        })();
        let drain = crate::sync_per_thread().map_err(|e| e.to_string());
        init?;
        drain?;
        p.mc_scratch = scratch.ptr_mut();
        p.mc_counter = counter.ptr_mut();
        let mut flag = DeviceBuf::alloc(4).map_err(|e| e.to_string())?;
        let mut maximum = DeviceBuf::alloc(8).map_err(|e| e.to_string())?;
        let complete = |result: Result<(), String>, flag: &DeviceBuf| -> Result<(), String> {
            let sync = crate::sync_per_thread().map_err(|e| e.to_string());
            result?;
            sync?;
            let mut raw = [0; 4];
            flag.read(0, &mut raw).map_err(|e| e.to_string())?;
            let code = u32::from_le_bytes(raw);
            if code != 0 {
                return Err(format!("Pro sparse device validation flag {code}"));
            }
            Ok(())
        };
        let status = unsafe {
            ig_pro_sparse_validate(
                input.q.ptr(),
                input.swa.ptr(),
                input.dense.ptr(),
                input.sinks.ptr().cast(),
                input.pages.ptr().cast(),
                input.seq.ptr().cast(),
                input.cumq.ptr().cast(),
                input.lengths.ptr().cast(),
                flag.ptr_mut().cast(),
                maximum.ptr_mut().cast(),
                shape.m as i32,
                shape.width as i32,
                shape.swa_rows as i32,
                shape.dense_rows as i32,
            )
        };
        complete(
            if status == 0 {
                Ok(())
            } else {
                Err(format!("Pro sparse input CUDA status {status}"))
            },
            &flag,
        )?;
        let launch = runner
            .inner
            .run_spt(&p)
            .map_err(|e| e.to_string())
            .and_then(|()| {
                let code = unsafe {
                    ig_pro_sparse_output(output.ptr(), shape.m as i32, flag.ptr_mut().cast())
                };
                if code == 0 {
                    Ok(())
                } else {
                    Err(format!("Pro sparse output CUDA status {code}"))
                }
            });
        complete(launch, &flag)?;
        let mut edge = [0; 256];
        scratch
            .read(plan.scratch_bytes(), &mut edge)
            .map_err(|e| e.to_string())?;
        if edge != [0xa5; 256] {
            return Err("Pro sparse partial workspace canary changed".into());
        }
        counter
            .read(plan.counter_bytes(), &mut edge)
            .map_err(|e| e.to_string())?;
        if edge != [0xa5; 256] {
            return Err("Pro sparse semaphore canary changed".into());
        }
        Ok(ProSparseRun {
            selected_kernel: info,
            workspace: plan,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bf16_partial_layout_row_semaphores_and_corrupt_plans() {
        // 144 CTAs x 64 rows x 512 BF16 values, separate from 148 x 64 float2 stats.
        let fields = [
            9512960, 4096, 75776, 9437184, 144, 148, 64, 512, 0, 2, 0, 9, 2, 8, 1, 9,
        ];
        let plan = ProSparseWorkspace::from_fields(fields, 8).unwrap();
        assert_eq!(plan.scratch_bytes(), 9512960);
        assert_eq!(plan.counter_bytes(), 4096);
        assert_eq!(plan.allocation_bytes(), 9517568);
        for (slot, value) in [
            (0, 9512961),
            (1, 4095),
            (2, 75775),
            (3, 9437183),
            (4, 145),
            (5, 147),
            (6, 128),
            (7, 129),
            (8, 2),
            (9, 1),
            (10, 2),
            (11, 0),
            (12, u64::MAX),
            (13, 0),
        ] {
            let mut bad = fields;
            bad[slot] = value;
            assert!(ProSparseWorkspace::from_fields(bad, 8).is_err());
        }
        let mode0 = [
            75776, 65536, 75776, 0, 256, 148, 64, 256, 1, 0, 1, 1, 2, 128, 1, 1,
        ];
        assert!(ProSparseWorkspace::from_fields(mode0, 128).is_ok());
        let info="dtypeQ=6, dtypeK=6, dtypeV=6, dtypeOut=6, headDimQk=512, headDimV=512, tileSizeQ=64, tileSizeKv=128, numTokensPerPage=1, sparseType=2, variant=plain, numInstsQ=1, numInstsKv=1, headDimPerCtaV=512, uses2CtaMma=0, multiCtasKvMode=2, tileScheduler=0";
        assert!(selected_plan_contract(info, plan).is_ok());
        assert!(selected_contract(info).is_err());
        for (a, b) in [
            ("dtypeQ=6", "dtypeQ=8"),
            ("headDimPerCtaV=512", "headDimPerCtaV=256"),
            ("multiCtasKvMode=2", "multiCtasKvMode=0"),
            ("tileScheduler=0", "tileScheduler=1"),
            ("numInstsQ=1", "numInstsQ=2"),
            ("uses2CtaMma=0", "uses2CtaMma=1"),
        ] {
            assert!(selected_plan_contract(&info.replace(a, b), plan).is_err());
        }
    }
    #[test]
    fn total_width_padded_pool_and_early_mask_contracts() {
        let s = ProSparseGeometry {
            m: 128,
            width: 8320,
            swa_rows: 16384,
            dense_rows: 262144,
        };
        assert_eq!(
            s.bytes().unwrap(),
            [16777216, 16908288, 268566528, 4259840, 512, 516, 512, 512]
        );
        assert_eq!(s.descriptor_rows(), 262144);
        let s = ProSparseGeometry {
            m: 1,
            width: 256,
            swa_rows: 128,
            dense_rows: 2,
        };
        assert_eq!(s.descriptor_rows(), 128);
        let mut pages = vec![-1; 256];
        pages[0] = 0;
        pages[128] = 0;
        pages[129] = 1;
        assert!(s.table_contract(&pages, &[1], &[0, 1], &[130]).is_ok());
        assert!(s
            .table_contract(&pages, &[1048576], &[0, 1], &[130])
            .is_err());
        assert!(s.table_contract(&pages, &[2], &[0, 1], &[130]).is_err());
        for (index, value) in [(0, 128), (128, -1), (129, 2), (255, 0)] {
            let mut bad = pages.clone();
            bad[index] = value;
            assert!(s.table_contract(&bad, &[1], &[0, 1], &[130]).is_err());
        }
        assert!(s.table_contract(&pages, &[0], &[0, 1], &[130]).is_err());
        assert!(s.table_contract(&pages, &[1], &[0, 2], &[130]).is_err());
        assert!(s.table_contract(&pages, &[1], &[0, 1], &[129]).is_err());
        let mut full = pages.clone();
        for (i, n) in full[..128].iter_mut().enumerate() {
            *n = i as i32;
        }
        assert!(s.table_contract(&full, &[1048576], &[0, 1], &[130]).is_ok());
        assert!(s.table_contract(&full, &[1], &[0, 1], &[130]).is_err());
    }
    #[test]
    fn selected_actual_dtype_and_single_cta_mode_are_required() {
        let info="dtypeQ=6, dtypeK=6, dtypeV=6, dtypeOut=6, tileScheduler=0, multiCtasKvMode=0, headDimQk=512, headDimV=512, tileSizeKv=128, numTokensPerPage=1, sparseType=2, variant=plain";
        assert!(selected_contract(info).is_ok());
        for (a, b) in [
            ("dtypeQ=6", "dtypeQ=8"),
            ("multiCtasKvMode=0", "multiCtasKvMode=1"),
            ("tileScheduler=0", "tileScheduler=1"),
            ("sparseType=2", "sparseType=0"),
            ("variant=plain", "variant=dsv4-ue8m0"),
        ] {
            assert!(selected_contract(&info.replace(a, b)).is_err());
        }
    }
}
