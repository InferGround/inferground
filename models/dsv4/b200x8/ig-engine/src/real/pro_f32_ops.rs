//! Approved Pro F32 math: original HC weights and explicitly widened head.
//! Reuses K0 matmul_f32. No BF16/TF32 head compute substitute is selected.
use super::pro_ops::ProOperatorOwner;
use super::{
    DeviceBuf, ProCheckpoint, ProF32Activation, ProHostTensor, ProRank, ProTensorFormat, Result,
};
use std::sync::Arc;

fn role(name: &str) -> Option<(usize, usize, bool)> {
    if name == "head.weight" {
        Some((129280, 7168, true))
    } else if name == "hc_head_fn" || name == "mtp.0.hc_head_fn" {
        Some((4, 28672, false))
    } else if (name.starts_with("layers.") || name.starts_with("mtp.0."))
        && (name.ends_with(".hc_attn_fn") || name.ends_with(".hc_ffn_fn"))
    {
        Some((24, 28672, false))
    } else {
        None
    }
}

/// F32 storage/compute is declared for HC and official logits. The source
/// head remains BF16 on disk; its temporary native owner is released only
/// after the exact widening cast completes on the owner thread's stream.
pub struct ProF32Matrix {
    data: DeviceBuf,
    owner: ProOperatorOwner,
    source: Arc<ProCheckpoint>,
    source_name: String,
    n: usize,
    k: usize,
    source_bytes: usize,
    widened: bool,
}
const PRO_PACKED_FFN_MAX_ROWS: usize = 128;
pub(super) const PRO_WIDE_PACKED_ATTENTION_ROWS: usize = 1024;
pub(super) const PRO_WIDE_PACKED_C4_KEY_ROWS: usize = PRO_WIDE_PACKED_ATTENTION_ROWS / 4;
/// Long prefill blocks: the largest varlen block's rows (8192), its rotary rows (gathered and
/// uploaded once a step, then read whole by the fused query or per 1024-row piece by the output
/// RoPE) and their views included.
pub(super) const PRO_LONG_PACKED_ATTENTION_ROWS: usize = crate::pro_schedule::LONG_VARLEN_PREFILL_ROWS;

/// The varlen buckets above the 1024-row block that the row-tiled operators take whole: 2048
/// (varlen 2048) and the long prefill blocks' 4096 / 8192.
pub(super) const fn big_packed_rows(rows: usize) -> bool {
    super::pro_packed_attention::varlen::big_varlen_rows(rows)
}

#[derive(Clone, Copy)]
pub(super) enum ProHcPrePath {
    Regular,
    PackedFfn,
    PackedAttention,
    PackedHead,
}
pub(super) const PRO_WIDE_PACKED_FFN_ROWS: usize = 1024;

/// Rows the packed FFN operators take: the narrow path at most 128 (HC pre, norm and
/// router gate), the wide path 1024 and the 256 / 512 buckets.
pub(super) fn packed_ffn_rows_supported(rows: usize) -> bool {
    (1..=PRO_PACKED_FFN_MAX_ROWS).contains(&rows) || matches!(rows, 256 | 512 | PRO_WIDE_PACKED_FFN_ROWS)
}

/// The HC pre operators' own row admission per path (`attention`: the attention HC role,
/// which alone also takes the B32 decode's 32 rows on the regular path).
pub(super) fn hc_pre_rows_admitted(path: ProHcPrePath, rows: usize, attention: bool) -> bool {
    let regular = matches!(rows, 1 | 8 | 64 | 128) || (rows == 32 && attention);
    match path {
        ProHcPrePath::Regular => regular,
        ProHcPrePath::PackedFfn => packed_ffn_rows_supported(rows),
        ProHcPrePath::PackedAttention => regular || matches!(rows, 256 | 512 | PRO_WIDE_PACKED_ATTENTION_ROWS),
        ProHcPrePath::PackedHead => (1..=32).contains(&rows),
    }
}

/// With 1024 variable prefill rows an owner's aggregate of several chunks
/// (each of at most 128 rows) takes any count up to 1024; the planner produces counts
/// above 128 other than 1024 only in that mode. Such an aggregate runs through the
/// packed FFN as `packed_ffn_rows` rows.
pub(super) fn packed_ffn_aggregate_admitted(rows: usize) -> bool {
    (1..=PRO_WIDE_PACKED_FFN_ROWS).contains(&rows)
}

/// Varlen 2048 (`variable_prefill_rows = 2048`): a rank's varlen block of whole spans
/// takes up to 2048 rows a step, and its FFN runs an aggregate above 1024 rows as 2048
/// rows (the routing in 1024-row pieces, MegaMoE once). Only that mode plans such rows.
pub(super) const PRO_BIG_PACKED_FFN_ROWS: usize = crate::pro_schedule::BIG_VARLEN_PREFILL_ROWS;

/// The aggregates of a 2048-row capacity owner step: any count up to 2048.
pub(super) fn big_packed_ffn_aggregate_admitted(rows: usize) -> bool {
    (1..=PRO_BIG_PACKED_FFN_ROWS).contains(&rows)
}

/// Long prefill blocks: the aggregates of a long block (an owner's long-geometry prefill step):
/// any count up to 8192, run as its 2048 / 4096 / 8192 bucket (the routing in 1024-row pieces,
/// MegaMoE once). Only the long instance's steps plan more than 2048 rows.
pub(super) fn long_packed_ffn_aggregate_admitted(rows: usize) -> bool {
    (1..=crate::pro_schedule::LONG_VARLEN_PREFILL_ROWS).contains(&rows)
}

/// Rows the packed FFN block (prepare, MegaMoE, finish) takes: the operators' rows, and
/// the 2048 / 4096 / 8192-row aggregates of varlen 2048 and the long prefill blocks.
pub(super) fn packed_ffn_block_rows_supported(rows: usize) -> bool {
    packed_ffn_rows_supported(rows) || big_packed_rows(rows)
}

/// The packed FFN rows of an admitted aggregate (the caller pads the tail rows): at
/// most 128 as it is; above, 1024, or with `buckets` the smallest of
/// 256 / 512 / 1024 that covers it; above 1024 (varlen 2048 and the long blocks), the
/// smallest varlen bucket that covers it (2048, 4096 or 8192, the varlen block's own rows);
/// above 8192, as it is (no packed FFN takes it, so it is refused rather than cut).
pub(super) fn packed_ffn_rows(rows: usize, buckets: bool) -> usize {
    if rows <= PRO_PACKED_FFN_MAX_ROWS {
        rows
    } else if rows > PRO_WIDE_PACKED_FFN_ROWS {
        super::pro_packed_attention::varlen::varlen_bucket(rows).unwrap_or(rows)
    } else if buckets {
        [256, 512, PRO_WIDE_PACKED_FFN_ROWS].into_iter().find(|&bucket| bucket >= rows).unwrap_or(rows)
    } else {
        PRO_WIDE_PACKED_FFN_ROWS
    }
}

impl ProF32Matrix {
    pub fn load(
        source: Arc<ProCheckpoint>,
        rank: ProRank,
        name: &str,
        device: i32,
        reserve: u64,
    ) -> Result<Self> {
        let (n, k, widened) = role(name).ok_or("Pro F32 matrix role was not approved")?;
        let started = std::time::Instant::now();
        let trace = |phase: &str| {
            if widened && std::env::var("IG_PRO_LOAD_TRACE").as_deref() == Ok("1") {
                eprintln!(
                    "PRO_HEAD_LOAD rank={} phase={} elapsed_s={:.6}",
                    rank.rank(),
                    phase,
                    started.elapsed().as_secs_f64()
                );
            }
        };
        trace("read_begin");
        let host = source.read(rank, name)?;
        trace("read_done");
        let ProHostTensor::Raw { spec, bytes } = &host else {
            return Err("Pro F32 matrix cannot accept a quantized weight".into());
        };
        if spec.shape != [n as u64, k as u64]
            || spec.format
                != if widened {
                    ProTensorFormat::Bf16
                } else {
                    ProTensorFormat::F32
                }
        {
            return Err("Pro F32 matrix source dtype/shape mismatch".into());
        }
        let nonfinite = if widened {
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .any(|b| u16::from_le_bytes(*b) & 0x7f80 == 0x7f80)
        } else {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .any(|b| u32::from_le_bytes(*b) & 0x7f800000 == 0x7f800000)
        };
        if nonfinite {
            return Err("Pro F32 matrix source contains nonfinite values".into());
        }
        trace("finite_check_done");
        let owner = ProOperatorOwner::new(device, reserve)?;
        let source_bytes = bytes.len();
        owner.budget((source_bytes + if widened { n * k * 4 } else { 0 }) as u64)?;
        trace("upload_begin");
        let native = host.upload()?;
        trace("upload_done");
        let data = if widened {
            trace("f32_allocation_begin");
            let mut out = DeviceBuf::alloc(n * k * 4)?;
            trace("widen_begin");
            let cast = ig_kernels::unpack_bf16(&mut out, &native.weight, u32::try_from(n * k)?);
            let complete = ig_kernels::sync_per_thread();
            cast?;
            complete?;
            trace("widen_done");
            out
        } else {
            native.weight
        };
        trace("matrix_ready");
        Ok(Self {
            data,
            owner,
            source,
            source_name: name.to_string(),
            n,
            k,
            source_bytes,
            widened,
        })
    }
    pub fn source(&self) -> &Arc<ProCheckpoint> {
        &self.source
    }
    pub fn source_name(&self) -> &str {
        &self.source_name
    }
    pub fn n(&self) -> usize {
        self.n
    }
    pub fn k(&self) -> usize {
        self.k
    }
    pub fn resident_bytes(&self) -> usize {
        self.data.bytes()
    }
    pub fn source_bytes(&self) -> usize {
        self.source_bytes
    }
    pub fn explicitly_widened_bf16(&self) -> bool {
        self.widened
    }
    pub fn buffer(&self) -> &DeviceBuf {
        &self.data
    }
    pub fn apply(&self, input: &ProF32Activation) -> Result<ProF32Activation> {
        self.apply_with_rows(input, ProHcPrePath::Regular)
    }
    pub(super) fn apply_packed_ffn(&self, input: &ProF32Activation) -> Result<ProF32Activation> {
        self.apply_with_rows(input, ProHcPrePath::PackedFfn)
    }
    pub(super) fn apply_packed_attention(&self, input: &ProF32Activation) -> Result<ProF32Activation> {
        self.apply_with_rows(input, ProHcPrePath::PackedAttention)
    }
    fn check_input(&self, input: &ProF32Activation, path: ProHcPrePath) -> Result<()> {
        self.owner.check()?;
        input.owner.check()?;
        let attention_hc = (self.n, self.k) == (24, 28672)
            && self.source_name.ends_with(".hc_attn_fn");
        let role = match path {
            ProHcPrePath::Regular => true,
            ProHcPrePath::PackedFfn => (self.n, self.k) == (24, 28672)
                && self.source_name.ends_with(".hc_ffn_fn"),
            ProHcPrePath::PackedAttention => attention_hc,
            ProHcPrePath::PackedHead => matches!(self.source_name.as_str(), "hc_head_fn" | "mtp.0.hc_head_fn")
                && (self.n, self.k) == (4, 28672),
        };
        let rows_valid = role && hc_pre_rows_admitted(path, input.rows, attention_hc);
        if !rows_valid || input.cols != self.k {
            return Err("Pro F32 activation geometry mismatch".into());
        }
        Ok(())
    }
    fn apply_with_rows(
        &self,
        input: &ProF32Activation,
        path: ProHcPrePath,
    ) -> Result<ProF32Activation> {
        self.check_input(input, path)?;
        self.apply_checked(input)
    }
    pub(super) fn apply_batched_head_hc(&self, input: &ProF32Activation) -> Result<ProF32Activation> {
        self.apply_with_rows(input, ProHcPrePath::PackedHead)
    }
    fn apply_checked(&self, input: &ProF32Activation) -> Result<ProF32Activation> {
        self.owner.budget((input.rows * self.n * 4) as u64)?;
        let mut data = DeviceBuf::alloc(input.rows * self.n * 4)?;
        self.matmul_into(input, &mut data)?;
        Ok(ProF32Activation {
            data,
            rows: input.rows,
            cols: self.n,
            owner: self.owner.child(),
        })
    }
    pub fn apply_into(&self, input: &ProF32Activation, out: &mut DeviceBuf) -> Result<()> {
        self.check_input(input, ProHcPrePath::Regular)?;
        self.matmul_into(input, out)
    }
    fn matmul_into(&self, input: &ProF32Activation, out: &mut DeviceBuf) -> Result<()> {
        let buffers = [&self.data, input.buffer(), &*out];
        let lengths = [
            self.n * self.k * 4,
            input.rows * self.k * 4,
            input.rows * self.n * 4,
        ];
        for (buf, length) in buffers.iter().zip(lengths) {
            if buf.bytes() < length || buf.device() != self.owner.device || buf.is_pinned() {
                return Err("Pro F32 matrix requires complete resident device buffers".into());
            }
        }
        for i in 0..3 {
            for j in i + 1..3 {
                let a = buffers[i].ptr() as usize;
                let b = buffers[j].ptr() as usize;
                if !(a.checked_add(lengths[i]).is_some_and(|end| end <= b)
                    || b.checked_add(lengths[j]).is_some_and(|end| end <= a))
                {
                    return Err("Pro F32 matrix operands overlap".into());
                }
            }
        }
        let call = ig_kernels::matmul_f32(
            out,
            &self.data,
            input.buffer(),
            self.k as u32,
            self.n as u32,
            input.rows as u32,
        );
        let done = ig_kernels::sync_per_thread();
        call?;
        done?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn f32_roles_keep_official_head_compute_and_hc_geometry() {
        assert_eq!(role("head.weight"), Some((129280, 7168, true)));
        assert_eq!(role("hc_head_fn"), Some((4, 28672, false)));
        assert_eq!(role("layers.60.hc_attn_fn"), Some((24, 28672, false)));
        assert_eq!(role("layers.60.hc_ffn_fn"), Some((24, 28672, false)));
        for name in [
            "embed.weight",
            "layers.0.ffn.gate.weight",
            "layers.0.attn.wo_a.weight",
            "mtp.1.hc_head_fn",
        ] {
            assert!(role(name).is_none());
        }
        assert_eq!(role("mtp.0.hc_head_fn"), Some((4, 28672, false)));
        assert_eq!(role("mtp.0.hc_ffn_fn"), Some((24, 28672, false)));
        assert_eq!(129280usize * 7168 * 4 - 129280 * 7168 * 2, 1853358080);
    }
}
