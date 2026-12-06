//! Resident full-prompt attention assets, shared by all Pro layers on a rank.
use super::*;
use crate::real::pro_woa_fp8::{ProWoaFp8Artifacts, ProWoaFp8Runtime};
use crate::{ProAttentionRuntime, ProCompressorJoined8192};

pub struct ProFullAttentionArtifacts<'a> {
    pub flash: ProPackedArtifact<'a>,
    pub query: ProPackedArtifact<'a>,
    pub inverse_rope: ProPackedArtifact<'a>,
    pub q_lora: ProPackedQLora8192Artifacts<'a>,
    pub compressor: ProPackedArtifact<'a>,
    pub c4_writer: ProPackedArtifact<'a>,
    pub c4_selector: ProPackedC4FullPrefillArtifacts<'a>,
    pub c128_writer: ProPackedArtifact<'a>,
    pub woa: ProWoaFp8Artifacts<'a>,
}

pub(in crate::real) struct ProFullPrefillAttention {
    pub(in crate::real) q_lora: ProPackedQLora8192,
    pub(in crate::real) q_lora_weights: Vec<DeviceBuf>,
    pub(in crate::real) query: ProPackedFullQuery,
    pub(in crate::real) query_output: DeviceBuf,
    pub(in crate::real) compressor: ProCompressorJoined8192,
    pub(in crate::real) c4_writer: ProC4FullCache,
    pub(in crate::real) c4_selector: ProPackedC4FullPrefill,
    pub(in crate::real) c128_writer: ProC128FullPrefill,
    pub(in crate::real) workspace: ProPackedBf16Prefill,
    pub(in crate::real) woa: ProWoaFp8Runtime,
}

impl ProFullPrefillAttention {
    pub(in crate::real) fn allocate<'model>(
        runtime: &ProPackedAttentionRank,
        layers: impl ExactSizeIterator<Item = &'model mut ProAttentionRuntime>,
        artifacts: ProFullAttentionArtifacts<'_>,
        reserve: u64,
    ) -> Result<Self> {
        runtime.owner.check()?;
        if runtime.max_context != 9472 || layers.len() != 61 {
            return Err("Full attention requires all 61 Pro layers and a 9472-context rank".into());
        }
        let q_lora = ProPackedQLora8192::load(runtime, artifacts.q_lora)?;
        let query = runtime.allocate_full_query(artifacts.query, artifacts.inverse_rope)?;
        let query_output = allocate_staging(&runtime.owner, ProPackedFullQuery::BYTES)?;
        let compressor = ProCompressorJoined8192::load(runtime.owner.device, reserve, artifacts.compressor)?;
        let (c128_writer, workspace) = runtime.allocate_c128_full_prefill(
            artifacts.c128_writer, artifacts.flash, MAX_PLANNER_SLOTS_PER_OWNER,
        )?;
        let c4_writer = runtime.allocate_c4_full_cache(artifacts.c4_writer)?;
        let c4_selector = runtime.allocate_c4_full_prefill(artifacts.c4_selector, reserve)?;
        let woa = ProWoaFp8Runtime::open_full_prefill(artifacts.woa, runtime.owner.device, reserve)?;
        let q_lora_weights = layers.map(|layer| {
            layer.provision_joined_compressors_8192(&compressor)?;
            layer.load_full_q_lora_weight(&q_lora)
        }).collect::<Result<Vec<_>>>()?;
        Ok(Self {
            q_lora, q_lora_weights, query, query_output, compressor, c4_writer, c4_selector,
            c128_writer, workspace, woa,
        })
    }
}
