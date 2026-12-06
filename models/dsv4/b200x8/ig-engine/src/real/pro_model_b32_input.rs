//! Fixed B32 input addresses shared by embedding, HC4 and Hash TopK.
use super::{DeviceBuf, ProBf16Activation, ProEmbedding, ProOperatorOwner, Result, allocate};
use ig_kernels::SideStream;

const ROWS: usize = 32;
const HIDDEN: usize = 7168;
const TOKEN_BYTES: usize = ROWS * 4;
const ROUTING_BOUND_BYTES: usize = 32;
const VOCAB: i32 = 129280;
const ARGMAX_PAIR_BYTES: usize = 8;

pub(super) struct B32FutureTokens {
    sampler: *const u8,
    input: *const u8,
}

fn encode_tokens(tokens: &[i32], rows: usize) -> Result<[u8; TOKEN_BYTES]> {
    if !crate::pro_schedule::DECODE_GRAPH_BUCKETS.contains(&rows) || tokens.len() > rows
        || tokens.iter().any(|token| !(0..VOCAB).contains(token))
    {
        return Err("Pro B32 graph requires valid token IDs within its physical lanes".into());
    }
    // Only real tokens reach routing and publication. The tail has valid,
    // stable input for shape-fixed embedding and dense layers.
    let mut bytes = [0; TOKEN_BYTES];
    for (word, token) in bytes.chunks_exact_mut(4).zip(tokens) {
        word.copy_from_slice(&token.to_le_bytes());
    }
    Ok(bytes)
}

#[allow(dead_code)]
pub(super) struct B32Input {
    owner: ProOperatorOwner,
    tokens: DeviceBuf,
    stage: DeviceBuf,
    routing_bound: DeviceBuf,
    routing_bound_stage: DeviceBuf,
    real_rows: usize,
    invalid: DeviceBuf,
    bf16: DeviceBuf,
    residual: ProBf16Activation,
}

#[allow(dead_code)]
impl B32Input {
    pub(super) fn new(owner: &ProOperatorOwner) -> Result<Self> {
        Self::new_rows(owner, ROWS)
    }

    pub(super) fn new_rows(owner: &ProOperatorOwner, rows: usize) -> Result<Self> {
        Self::new_rows_into(owner, rows, None)
    }

    /// R2 D-4a-3: `residual`, when given, is a caller-owned view of exactly
    /// `rows` HC4 residual rows (one lane of a 64-row verify input).
    pub(super) fn new_rows_into(owner: &ProOperatorOwner, rows: usize, residual: Option<DeviceBuf>) -> Result<Self> {
        if !crate::pro_schedule::DECODE_GRAPH_BUCKETS.contains(&rows)
            || residual.as_ref().is_some_and(|view| view.bytes() != rows * HIDDEN * 8 || view.is_pinned())
        {
            return Err("Pro graph input requires a physical decode bucket".into());
        }
        let token_bytes = rows * 4;
        owner.budget((rows * HIDDEN * 10 + token_bytes + ROUTING_BOUND_BYTES + 4) as u64)?;
        let mut routing_bound = allocate(owner, ROUTING_BOUND_BYTES)?;
        let mut bytes = [0; ROUTING_BOUND_BYTES];
        bytes[..4].copy_from_slice(&(rows as u32).to_le_bytes());
        routing_bound.write(0, &bytes)?;
        Ok(Self {
            owner: owner.child(),
            tokens: allocate(owner, token_bytes)?,
            stage: DeviceBuf::alloc_pinned(token_bytes)?,
            routing_bound,
            routing_bound_stage: DeviceBuf::alloc_pinned(ROUTING_BOUND_BYTES)?,
            real_rows: rows,
            invalid: allocate(owner, 4)?,
            bf16: allocate(owner, rows * HIDDEN * 2)?,
            residual: ProBf16Activation {
                data: match residual {
                    Some(view) => view,
                    None => allocate(owner, rows * HIDDEN * 8)?,
                },
                rows,
                cols: HIDDEN * 4,
                owner: owner.child(),
            },
        })
    }

    /// # Safety
    /// The previous stage copy has retired. Keep the buffers until this
    /// stream completes, and launch the graph on this stream next.
    pub(super) unsafe fn stage(&mut self, tokens: &[i32], stream: &SideStream) -> Result<()> {
        self.owner.check()?;
        stream.require_outside_capture()?;
        let bytes = encode_tokens(tokens, self.residual.rows)?;
        let count_bytes = self.tokens.bytes();
        unsafe { ig_kernels::h2d_async_on(&mut self.tokens, 0, &bytes[..count_bytes], &self.stage, 0, stream)? };
        if tokens.len() != self.real_rows {
            let count = u32::try_from(tokens.len())?.to_le_bytes();
            unsafe {
                ig_kernels::h2d_async_on(&mut self.routing_bound, 0, &count,
                                         &self.routing_bound_stage, 0, stream)?;
            }
            self.real_rows = tokens.len();
        }
        Ok(())
    }

    pub(super) fn bind_future_tokens(&mut self, pairs: &DeviceBuf) -> Result<B32FutureTokens> {
        self.owner.check()?;
        if pairs.device() != self.tokens.device() || pairs.is_pinned() || pairs.bytes() != self.residual.rows * ARGMAX_PAIR_BYTES {
            return Err("Pro B32 device future requires its bound local TP8 sampler".into());
        }
        Ok(B32FutureTokens { sampler: pairs.ptr().cast::<u8>(), input: self.tokens.ptr().cast::<u8>() })
    }

    /// # Safety
    /// The bound sampler ran on origin for the immediately preceding step,
    /// with precisely the same real lanes. Padding retains the zero token
    /// previously staged by this input owner. The two owners outlive origin.
    pub(super) unsafe fn stage_future_tokens(
        &mut self, future: &B32FutureTokens, pairs: &DeviceBuf, real_rows: usize, origin: &SideStream,
    ) -> Result<()> {
        self.owner.check()?;
        origin.require_outside_capture()?;
        if future.sampler != pairs.ptr().cast::<u8>() || future.input != self.tokens.ptr().cast::<u8>()
            || real_rows != self.real_rows
        {
            return Err("Pro B32 future token owner or lane identity differs".into());
        }
        unsafe { ig_kernels::pro_b32_future_tokens(&mut self.tokens, pairs, real_rows, origin)? };
        Ok(())
    }

    /// # Safety
    /// This stream orders token staging before the launch. The caller
    /// retains the embedding and input buffers until graph destruction.
    pub(super) unsafe fn enqueue(
        &mut self, embedding: &ProEmbedding, stream: &SideStream,
    ) -> Result<()> {
        self.owner.check()?;
        unsafe {
            embedding.enqueue_decode_residual(
                &mut self.residual.data, &mut self.bf16, &self.tokens, &mut self.invalid, self.residual.rows, stream,
            )
        }
    }

    pub(super) fn verify_status(
        &self, read: &mut impl FnMut(&DeviceBuf, usize, &mut [u8]) -> Result<()>,
    ) -> Result<()> {
        let mut status = [0; 4];
        read(&self.invalid, 0, &mut status)?;
        if status != [0; 4] {
            return Err("Pro B32 graph embedding rejected a token".into());
        }
        Ok(())
    }

    pub(super) fn residual(&self) -> &ProBf16Activation {
        &self.residual
    }

    pub(super) fn real_rows(&self) -> usize {
        self.real_rows
    }

    pub(super) fn operands(&self) -> (&DeviceBuf, &DeviceBuf) {
        (&self.tokens, &self.routing_bound)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn b32_graph_input_stages_exact_ids_and_rejects_invalid_range() {
        let mut input = [1; ROWS];
        input[0] = 0;
        input[31] = VOCAB - 1;
        let bytes = encode_tokens(&input, ROWS).unwrap();
        assert_eq!(&bytes[..4], &0_i32.to_le_bytes());
        assert_eq!(&bytes[124..], &(VOCAB - 1).to_le_bytes());
        assert_eq!(&encode_tokens(&input[..31], ROWS).unwrap()[124..], &[0; 4]);
        assert_eq!(encode_tokens(&[], ROWS).unwrap(), [0; TOKEN_BYTES]);
        assert!(encode_tokens(&[1; 33], ROWS).is_err());
        input[9] = -1;
        assert!(encode_tokens(&input, ROWS).is_err());
        input[9] = VOCAB;
        assert!(encode_tokens(&input, ROWS).is_err());
        for rows in crate::pro_schedule::DECODE_GRAPH_BUCKETS {
            assert!(encode_tokens(&[1; ROWS][..rows], rows).is_ok());
            assert!(encode_tokens(&[1; ROWS + 1][..rows + 1], rows).is_err());
        }
        assert!(encode_tokens(&[], 3).is_err());
    }
}
