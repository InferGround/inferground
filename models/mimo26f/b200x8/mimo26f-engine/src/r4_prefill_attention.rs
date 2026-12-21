//! Isolated causal three-row attention and a real M3 output projection.
//! This component does not publish DSA carry or claim full layer readiness.
use super::*;

#[path = "r4_prefill_dense_layer.rs"]
pub(super) mod dense_layer;

#[cfg(all(test, target_os = "linux"))]
#[path = "r4_prefill_attention_qualification.rs"]
pub(in crate::forward_device) mod qualification;

const HEADS: usize = 64;
const HEAD_WIDTH: usize = 256;
const ROT_WIDTH: usize = 64;
const EXPANDED_WIDTH: usize = 28672;
const ATTN_ROW_BYTES: usize = HEADS * HEAD_WIDTH * 4;
const ROPE_TABLE_BYTES: usize = 3 * HEADS * ROT_WIDTH * 4;
pub(super) const ATTENTION_DATA_BYTES: usize =
    2 * ROPE_TABLE_BYTES + 9 * ATTN_ROW_BYTES + 3 * H as usize * 4 + 24;
pub(super) const TOTAL_ATTENTION_DATA_BYTES: usize = TOTAL_DATA_BYTES + ATTENTION_DATA_BYTES;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    CurrentF32,
    PastBf16,
}

fn causal_source(query: usize, key: usize) -> Result<Source> {
    if query >= 3 || key > query {
        return Err(Error::new(
            "prefill causal attention refused a future or out-of-range row",
        ));
    }
    Ok(if key == query {
        Source::CurrentF32
    } else {
        Source::PastBf16
    })
}

fn broadcast_offsets(position: usize, head: usize) -> Result<(usize, usize)> {
    if position >= 3 || head >= HEADS {
        return Err(Error::new(
            "prefill rotary broadcast identity refused before copy",
        ));
    }
    Ok((
        position * ROT_WIDTH * 4,
        (position * HEADS + head) * ROT_WIDTH * 4,
    ))
}

fn view(buffer: &DeviceBuf, offset: usize, bytes: usize) -> Result<DeviceBuf> {
    if bytes == 0
        || offset
            .checked_add(bytes)
            .is_none_or(|end| end > buffer.bytes())
    {
        return Err(Error::new(
            "prefill attention logical view exceeds its retained owner",
        ));
    }
    Ok(DeviceBuf::from_dev_ptr(
        buffer.ptr_at(offset).cast_mut(),
        bytes,
    ))
}

pub(super) struct FirstAttention<'a> {
    kv: FirstKv<'a>,
    #[cfg(all(test, target_os = "linux"))]
    snapshots: Option<qualification::Snapshots>,
    cos: DeviceBuf,
    sin: DeviceBuf,
    keys: DeviceBuf,
    values: DeviceBuf,
    attention: DeviceBuf,
    projection: DeviceBuf,
    indices: DeviceBuf,
    valid: DeviceBuf,
}

impl<'a> FirstAttention<'a> {
    pub(super) fn new(forward: &'a mut EagerForwardDevice, input: BatchInput) -> Result<Self> {
        if forward.cfg.index_topk < 3
            || forward.all_selected_order != indexer::AllSelectedOrder::Ascending
        {
            return Err(Error::new(
                "isolated prefill attention requires the original ascending all-selected regime",
            ));
        }
        let kv = FirstKv::new(forward, input)?;
        let mut owner = Self {
            kv,
            #[cfg(all(test, target_os = "linux"))]
            snapshots: None,
            cos: alloc(ROPE_TABLE_BYTES)?,
            sin: alloc(ROPE_TABLE_BYTES)?,
            keys: alloc(3 * ATTN_ROW_BYTES)?,
            values: alloc(3 * ATTN_ROW_BYTES)?,
            attention: alloc(3 * ATTN_ROW_BYTES)?,
            projection: alloc(3 * H as usize * 4)?,
            indices: alloc(12)?,
            valid: alloc(12)?,
        };
        if owner
            .buffers()
            .iter()
            .map(|(_, b)| b.bytes())
            .sum::<usize>()
            != ATTENTION_DATA_BYTES
        {
            return Err(Error::new(
                "isolated prefill attention storage accounting mismatch",
            ));
        }
        owner.prepare_cold()?;
        Ok(owner)
    }

    fn prepare_cold(&mut self) -> Result<()> {
        let indices: Vec<u8> = [0u32, 1, 2]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let valid: Vec<u8> = [1u32, 2, 3]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        if self.indices.write(0, &indices).is_err() || self.valid.write(0, &valid).is_err() {
            eprintln!("prefill attention cold metadata upload failed; aborting with sources live");
            std::process::abort();
        }
        // Cold D2D work must also be drained before any owned storage can drop.
        self.kv.qkv.pending = true;
        let result = (|| {
            let stream = &self.kv.qkv.stream;
            let source_cos = self.kv.qkv.forward.rope.cos();
            let source_sin = self.kv.qkv.forward.rope.sin();
            for position in 0..3 {
                for head in 0..HEADS {
                    let (source, destination) = broadcast_offsets(position, head)?;
                    let cos_plan = CopyPlan::new(
                        source_cos.bytes(),
                        self.cos.bytes(),
                        source,
                        destination,
                        ROT_WIDTH * 4,
                        ROT_WIDTH * 4,
                        ROT_WIDTH * 4,
                        1,
                    )?;
                    let sin_plan = CopyPlan::new(
                        source_sin.bytes(),
                        self.sin.bytes(),
                        source,
                        destination,
                        ROT_WIDTH * 4,
                        ROT_WIDTH * 4,
                        ROT_WIDTH * 4,
                        1,
                    )?;
                    r4_row_layout::enqueue(
                        stream,
                        source_cos,
                        &mut self.cos,
                        &cos_plan,
                        &self.kv.qkv.drain,
                    )?;
                    r4_row_layout::enqueue(
                        stream,
                        source_sin,
                        &mut self.sin,
                        &sin_plan,
                        &self.kv.qkv.drain,
                    )?;
                }
            }
            Ok(())
        })();
        self.kv.qkv.complete_or_abort();
        result
    }

    pub(super) fn stream(&self) -> &Stream {
        self.kv.stream()
    }

    pub(super) fn buffers(&self) -> [(&'static str, &DeviceBuf); 8] {
        [
            ("cos-heads", &self.cos),
            ("sin-heads", &self.sin),
            ("keys-causal-scratch", &self.keys),
            ("values-causal-scratch", &self.values),
            ("attention", &self.attention),
            ("output-projection", &self.projection),
            ("all-selected-indices", &self.indices),
            ("valid-lengths", &self.valid),
        ]
    }

    pub(super) fn enqueue(&mut self) -> Result<()> {
        self.kv.enqueue()?;
        self.kv.qkv.poisoned = true;
        let result = self.enqueue_attention();
        if result.is_ok() {
            self.kv.qkv.poisoned = false;
        } else {
            self.kv.qkv.complete_or_abort();
        }
        result
    }

    fn enqueue_attention(&mut self) -> Result<()> {
        self.enqueue_attention_with_carries(None)
    }

    fn enqueue_attention_with_carries(
        &mut self,
        row_carries: Option<(&crate::r4_prefill_state::RowCarries<DeviceBuf>, &BatchInput)>,
    ) -> Result<()> {
        let stream = &self.kv.qkv.stream;
        rope::apply_rope_interleaved(
            stream,
            &mut self.kv.qkv.q,
            &self.cos,
            &self.sin,
            (3 * HEADS) as u32,
            HEAD_WIDTH as u32,
            RopeLayout::MlaRopeLast,
        )
        .map_err(kernel)?;
        for query in 0..3 {
            for key in 0..=query {
                let (expanded, roped) = match causal_source(query, key)? {
                    Source::CurrentF32 => (&self.kv.current_expanded, &self.kv.rot),
                    Source::PastBf16 => (&self.kv.past_expanded, &self.kv.past_rot),
                };
                let expanded = view(expanded, key * EXPANDED_WIDTH * 4, EXPANDED_WIDTH * 4)?;
                let roped = view(roped, key * ROT_WIDTH * 4, ROT_WIDTH * 4)?;
                let mut key_row = view(&self.keys, key * ATTN_ROW_BYTES, ATTN_ROW_BYTES)?;
                let mut value_row = view(&self.values, key * ATTN_ROW_BYTES, ATTN_ROW_BYTES)?;
                elementwise::concat_k_nope_rot_device(
                    stream,
                    &expanded,
                    &roped,
                    &mut key_row,
                    &mut value_row,
                    1,
                    HEADS as u32,
                    192,
                    ROT_WIDTH as u32,
                    HEAD_WIDTH as u32,
                )
                .map_err(kernel)?;
            }
            #[cfg(all(test, target_os = "linux"))]
            if let Some(snapshots) = &mut self.snapshots {
                snapshots.capture(query, stream, &self.keys, &self.values, &self.kv.qkv.drain)?;
            }
            let visible = query + 1;
            let q = view(&self.kv.qkv.q, query * ATTN_ROW_BYTES, ATTN_ROW_BYTES)?;
            let keys = view(&self.keys, 0, visible * ATTN_ROW_BYTES)?;
            let values = view(&self.values, 0, visible * ATTN_ROW_BYTES)?;
            let indices = if let Some((carries, input)) = row_carries {
                let (source, buffer) = carries
                    .carry(input.frame(query)?)?
                    .ok_or_else(|| Error::new("prefill attention requires its published row carry"))?;
                if source != 0 || buffer.bytes() != visible * 4 {
                    return Err(Error::new(
                        "prefill attention carry source or causal extent changed",
                    ));
                }
                view(buffer, 0, visible * 4)?
            } else {
                view(&self.indices, 0, visible * 4)?
            };
            let valid = view(&self.valid, query * 4, 4)?;
            let mut out = view(&self.attention, query * ATTN_ROW_BYTES, ATTN_ROW_BYTES)?;
            sparse::sparse_mla_attention(
                stream,
                &q,
                &keys,
                &values,
                &indices,
                &valid,
                &mut out,
                1,
                visible as u32,
                visible as u32,
                HEADS as u32,
                HEAD_WIDTH as u32,
                HEAD_WIDTH as u32,
            )
            .map_err(kernel)?;
        }
        self.kv.qkv.forward.fp8_linear_device(
            stream,
            0,
            "self_attn.o_proj.weight",
            &self.attention,
            3,
            H,
            (HEADS * HEAD_WIDTH) as u32,
            &mut self.projection,
        )?;
        elementwise::add_in_place_device(
            stream,
            &mut self.kv.qkv.hidden,
            &self.projection,
            3 * H as usize,
        )
        .map_err(kernel)
    }

    pub(super) fn finish(&mut self) -> Result<()> {
        self.kv.finish()
    }
}

impl Drop for FirstAttention<'_> {
    fn drop(&mut self) {
        self.kv.qkv.complete_or_abort();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn causal_rows_use_past_only_before_the_query_and_refuse_future_rows() {
        for query in 0..3 {
            for key in 0..3 {
                let result = causal_source(query, key);
                if key > query {
                    assert!(result.is_err());
                } else if key == query {
                    assert_eq!(result.unwrap(), Source::CurrentF32);
                } else {
                    assert_eq!(result.unwrap(), Source::PastBf16);
                }
            }
            let width = query + 1;
            let mask = indexer::causal_mask(1, width as u32, query as u32);
            for scores in [
                vec![0.0; width],
                (0..width).map(|i| i as f32).collect(),
                (0..width).map(|i| -(i as f32)).collect(),
            ] {
                assert_eq!(
                    indexer::topk_indices_host(
                        &scores,
                        &mask,
                        1,
                        width as u32,
                        indexer::INDEX_TOPK
                    )
                    .unwrap(),
                    (0..width as u32).collect::<Vec<_>>()
                );
            }
        }
        assert!(causal_source(3, 0).is_err());
        assert!(causal_source(usize::MAX, 0).is_err());
    }
    #[test]
    fn rotary_head_broadcast_uses_exact_position_rows_and_distinct_destinations() {
        let mut destinations = std::collections::BTreeSet::new();
        for position in 0..3 {
            for head in 0..HEADS {
                let (source, destination) = broadcast_offsets(position, head).unwrap();
                assert_eq!(source, position * 256);
                assert!(destinations.insert(destination));
                CopyPlan::new(
                    3 * 256,
                    ROPE_TABLE_BYTES,
                    source,
                    destination,
                    256,
                    256,
                    256,
                    1,
                )
                .unwrap();
            }
        }
        assert_eq!(destinations.len(), 192);
        assert_eq!(destinations.last().unwrap() + 256, ROPE_TABLE_BYTES);
        assert!(broadcast_offsets(3, 0).is_err());
        assert!(broadcast_offsets(0, 64).is_err());
        let actual_rope_bytes = destinations.last().unwrap() + 256;
        let complete_roles =
            2 * actual_rope_bytes + 3 * (3 * 64 * 256 * 4) + 3 * 6144 * 4 + 2 * 3 * 4;
        assert_eq!(ATTENTION_DATA_BYTES, complete_roles);
        assert_eq!(ATTENTION_DATA_BYTES, 761880);
        assert_eq!(TOTAL_ATTENTION_DATA_BYTES, 1910488);
        assert_ne!(complete_roles, 860184);
    }
}
