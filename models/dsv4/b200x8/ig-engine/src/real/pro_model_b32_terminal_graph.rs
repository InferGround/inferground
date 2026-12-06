//! Eight-rank isolated terminal graph witness using official model weights.
use super::*;
use ig_kernels::SideStream;
use ring::digest::{Context, SHA256};

const ROWS: usize = 32;
const HIDDEN: usize = 7168;
const HC: usize = HIDDEN * 4;
const SHARD: usize = 16160;
const OWNERS: usize = 8;
const LOGIT_ROW_BYTES: usize = SHARD * 2;
const LOCAL_LOGIT_BYTES: usize = ROWS * LOGIT_ROW_BYTES;

fn hash(bytes: &[u8]) -> String {
    let mut digest = Context::new(&SHA256);
    digest.update(bytes);
    hex(digest)
}

fn hex(digest: Context) -> String {
    digest.finish().as_ref().iter().map(|byte| format!("{byte:02x}")).collect()
}

impl ProModel {
    pub fn verify_b32_terminal_graph(
        &mut self, bridge: super::super::ProPackedArtifact<'_>,
        mhc: super::super::ProPackedArtifact<'_>, rms: super::super::ProPackedArtifact<'_>,
    ) -> Result<Value> {
        self.owner.check()?;
        if !self.healthy || self.slot_epoch.is_some() || self.position != 0 || self.megamoe_mode().is_none() {
            return Err("Pro terminal witness requires a fresh packed worker".into());
        }
        let head = self.tp_head.as_mut().ok_or("Pro terminal witness requires the TP8 BF16 head")?;
        let flash = self.packed_backend.as_ref().ok_or("Pro terminal witness requires packed assets")?
            .runtime.flash_graph_bridge();
        let stream = SideStream::new()?;
        let mut terminal = tp_head::terminal::B32Terminal::load(
            &self.owner, &self.head_hc, &self.head_norm, self.rank, &stream, ROWS, bridge, mhc, rms,
        )?;
        let mut sampler = tp_head::sampling::B32TailSampler::new(&self.owner, ROWS)?;
        let mut residual = ProBf16Activation {
            data: allocate(&self.owner, ROWS * HC * 2)?,
            rows: ROWS, cols: HC, owner: self.owner.child(),
        };
        let barrier_input = zero(&self.owner, 4)?;
        let mut barrier_output = allocate(&self.owner, OWNERS * 4)?;
        let transport = &mut self.transport;
        let barrier = |transport: &mut ProNccl, out: &mut DeviceBuf| {
            transport.all_gatherv(&barrier_input, out, [1; OWNERS], 1, ProCollectiveDtype::I32)
        };
        let stage = |residual: &mut ProBf16Activation, pass: usize| -> Result<()> {
            let mut seed = 0x4F1B_A54Eu32 ^ ((self.rank.rank() as u32) << 23) ^ (pass as u32 * 2063);
            let values: Vec<_> = (0..ROWS * HC).flat_map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                let bits = (0x3d80 + (seed & 0x1ff) as u16) | ((seed >> 16) as u16 & 0x8000);
                bits.to_le_bytes()
            }).collect();
            residual.data.write(0, &values)?;
            Ok(())
        };
        let settle = || {
            if let Err(error) = stream.synchronize() {
                eprintln!("Pro terminal witness could not drain: {error}");
                std::process::abort();
            }
        };
        let run = |terminal: &mut tp_head::terminal::B32Terminal<'_, '_>,
                   head: &mut TpHead, residual: &ProBf16Activation, transport: &ProNccl| {
            let normalized = unsafe { terminal.enqueue(residual)? };
            unsafe { head.enqueue_graph_projection(transport, normalized, stream.raw()) }
        };

        // All tensor snapshots are qualification-only, after the stream drains.
        let snapshot = |terminal: &tp_head::terminal::B32Terminal<'_, '_>,
                        head: &TpHead, sampler: &mut tp_head::sampling::B32TailSampler| -> Result<Value> {
            let sampled = unsafe { sampler.enqueue_after_replay(head, self.rank, &stream)? }.finish()?;
            let (mixed, normalized) = terminal.witness_boundaries()?;
            let global_rows = OWNERS * ROWS;
            let offset = self.rank.rank() * ROWS;
            let mut logits = Context::new(&SHA256);
            let mut shard_rows = vec![0; LOCAL_LOGIT_BYTES];
            for shard in 0..OWNERS {
                let start = (shard * global_rows + offset) * LOGIT_ROW_BYTES;
                head.witness_gathered_logits().read(start, &mut shard_rows)?;
                logits.update(&shard_rows);
            }
            Ok(json!({
                "mhc_bf16": hash(&mixed), "rms_bf16": hash(&normalized),
                "local_logits_bf16": hex(logits), "tokens": sampled,
            }))
        };

        let mut eager = Vec::with_capacity(2);
        for pass in 0..2 {
            stage(&mut residual, pass)?;
            barrier(transport, &mut barrier_output)?;
            let launch = run(&mut terminal, head, &residual, transport);
            settle();
            launch?;
            eager.push(snapshot(&terminal, head, &mut sampler)?);
        }
        stage(&mut residual, 0)?;
        barrier(transport, &mut barrier_output)?;
        let mut graph = unsafe {
            flash.capture_block(self.owner.device, stream.raw(), |capture_stream| {
                if capture_stream != stream.raw() {
                    return Err("Pro terminal witness capture stream changed".into());
                }
                run(&mut terminal, head, &residual, transport)
            })
        }?;
        let mut replay = Vec::with_capacity(2);
        for pass in 0..2 {
            stage(&mut residual, pass)?;
            barrier(transport, &mut barrier_output)?;
            unsafe { graph.replay()? };
            replay.push(snapshot(&terminal, head, &mut sampler)?);
        }
        graph.drain_and_destroy()?;
        barrier(transport, &mut barrier_output)?;
        if replay != eager || ["mhc_bf16", "rms_bf16", "local_logits_bf16"].iter()
            .any(|tap| replay[0][tap] == replay[1][tap])
        {
            return Err("Pro terminal graph differs from same-input pinned eager or missed changed inputs".into());
        }
        Ok(json!({
            "schema": 1, "rows": ROWS, "ranks": OWNERS, "replays": 2,
            "official_terminal_weights": true, "same_input_pinned_eager_exact": true,
            "replay_uses_changed_resident_input": true, "sampler_after_graph": true,
            "pinned_d2h_bytes_per_rank": 256, "taps": replay,
        }))
    }
}
