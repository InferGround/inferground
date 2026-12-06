//! The sparse indexer, its host reference and its geometry gate.
//!
//! Contract and upstream citations: `csrc/d41f_abi_indexer.h`. The short form:
//! the indexer scores every compressed KV token for every query with an MQA
//! logit (`relu(q_h . k) * w_h`, summed over 32 heads), folds
//! `softmax_scale * head_scale` into the weights (1/64 for the model), and
//! selects `index_topk` = 512 compressed tokens per query. Selection is
//! per query, not per block of queries; the block-granular candidate path
//! (2048 blocks x 8 raw tokens at layer 20) is a separate follow-up.
//!
//! The vendored DeepGEMM gives the logit form and the MXFP4/UE8M0 layout, but
//! not the projections, the k RMSNorm, the RoPE window, the 1/64 scale or the
//! selection count. Those are taken from DeepInfer 774ce244
//! (`v4_modules/index_attn.py`, `mla_attn.py`) and the published V4.1 vLLM FP4
//! branch, and the header records the line numbers.
//!
//! Two bodies of the entry exist and a build links exactly one
//! (`csrc/d41f_abi_indexer.h:231-247`): the host reference in this crate's group
//! (`csrc/w6_indexer_ops.cpp`, always compiled) and the compiled launcher in
//! `csrc/cuda/w6_indexer_cuda.cu`, which is the same arithmetic on the device with
//! bit equality as its acceptance. [`dispatch_kind`] reports which one a build
//! linked, because the two read the same descriptors in different memories. The
//! tests below drive the reference with host memory, and the device body's
//! equivalence is measured on the device by
//! `ds41f-cli/tests/indexer_parity.rs`.

use ds41f_sys::abi::{dtype, Tensor};

/// `index_n_heads` from the checkpoint config, and `mla_attn.py:106`.
pub const NUM_HEADS: i64 = 32;
/// `index_head_dim`; also the DeepGEMM MQA head width.
pub const HEAD_DIM: i64 = 128;
/// Two E2M1 values per byte.
pub const PACKED_DIM: i64 = HEAD_DIM / 2;
/// `index_topk`: compressed KV tokens selected per query.
pub const TOP_K: i64 = 512;
/// `head_dim ** -0.5` as f32 (`mla_attn.py:116`).
pub const SOFTMAX_SCALE: f32 = 0.0883883461356163;
/// `n_heads ** -0.5` as f32 (`fused_indexer_q.py:337-341`).
pub const HEAD_SCALE: f32 = 0.1767766922712326;
/// Packed E2M1 byte with both nibbles at code 2 (magnitude 1.0).
pub const ONE_BYTE: u8 = 0x22;
/// Four UE8M0 bytes of 0x7F: 2^0 per 32-column block.
pub const ONE_SF: i32 = 0x7F7F_7F7F;
/// bf16 bit pattern of `-inf`, the masked-column fill.
pub const NEG_INF_BITS: u16 = 0xFF80;

/// POD mirror of `d41f_indexer_args`; `void *stream` is last at the ABI.
#[repr(C)]
pub struct IndexerArgs {
    pub q: *const Tensor,
    pub q_sf: *const Tensor,
    pub k: *const Tensor,
    pub k_sf: *const Tensor,
    pub weights: *const Tensor,
    pub cu_seq_len_k_start: *const Tensor,
    pub cu_seq_len_k_end: *const Tensor,
    pub scores: *mut Tensor,
    pub topk_indices: *mut Tensor,
    pub top_k: i64,
    pub softmax_scale: f32,
    pub head_scale: f32,
}

/// POD mirror of `d41f_indexer_geometry`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Geometry {
    pub s_q: i64,
    pub n_heads: i64,
    pub head_dim: i64,
    pub s_kv: i64,
    pub top_k: i64,
    pub scores_stride: i64,
    pub topk_stride: i64,
}

mod ffi {
    use super::{Geometry, IndexerArgs};
    use core::ffi::c_void;

    extern "C" {
        #[link_name = "d41f_indexer"]
        pub fn dispatch(args: *const IndexerArgs, stream: *mut c_void) -> i32;
        #[link_name = "d41f_indexer_ref"]
        pub fn reference(args: *const IndexerArgs, stream: *mut c_void) -> i32;
        #[link_name = "d41f_indexer_dispatch_kind"]
        pub fn dispatch_kind() -> i32;
        #[link_name = "d41f_int_indexer_validate"]
        pub fn validate(
            args: *const IndexerArgs,
            oracle_knobs: i32,
            geometry: *mut Geometry,
        ) -> i32;
    }
}

fn status(code: i32, what: &str) -> Result<(), String> {
    if code == 0 {
        return Ok(());
    }
    Err(format!("{what}: status {code}: {}", crate::last_error()))
}

/// The dispatching entry under the production gate (top_k = 512, the model's
/// scale pair). In this build it is the weak reference below.
pub fn indexer(args: &IndexerArgs) -> Result<(), String> {
    // SAFETY: the caller keeps every descriptor and its buffer alive for the
    // call; the shim retains no pointers.
    let code = unsafe { ffi::dispatch(args, crate::stream::entry_or_refuse("dispatch")) };
    status(code, "indexer")
}

/// Host oracle, relaxed gate (`oracle_knobs`), used by the negatives.
pub fn indexer_ref(args: &IndexerArgs) -> Result<(), String> {
    let code = unsafe { ffi::reference(args, crate::stream::entry_or_refuse("reference")) };
    status(code, "indexer ref")
}

/// Which body of [`indexer`] this build linked.
///
/// The entry has two legal bodies and the choice is a property of the build, not
/// of the call: the compiled `csrc/cuda/w6_indexer_cuda.cu` launcher, or the host
/// reference. They take the same descriptors and read them in different places, so
/// handing the reference a device buffer is a SIGSEGV rather than a status code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dispatch {
    /// The host reference (or the named refusal a device build without the
    /// translation unit returns). Its operands must be host memory.
    HostOracle,
    /// The compiled launcher. Its operands must be device memory.
    CompiledKernel,
}

/// Reads the linked dispatch body. See [`Dispatch`].
pub fn dispatch_kind() -> Dispatch {
    // SAFETY: the shim exports this symbol in every build; it returns a constant.
    match unsafe { ffi::dispatch_kind() } {
        1 => Dispatch::CompiledKernel,
        _ => Dispatch::HostOracle,
    }
}

/// Geometry gate: descriptors only, no device, no tensor data.
pub fn validate(args: &IndexerArgs, oracle_knobs: i32) -> Result<Geometry, String> {
    let mut geometry = Geometry::default();
    let code = unsafe { ffi::validate(args, oracle_knobs, &mut geometry) };
    status(code, "indexer validate")?;
    Ok(geometry)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One call's descriptors plus the buffers they point at. `args` holds raw
    /// pointers into `tensors`, so the struct and the vector live together.
    struct Call {
        tensors: Vec<Tensor>,
        args: IndexerArgs,
    }

    struct Fixture {
        s_q: i64,
        s_kv: i64,
        top_k: i64,
        q: Vec<u8>,
        q_sf: Vec<i32>,
        k: Vec<u8>,
        k_sf: Vec<i32>,
        weights: Vec<u16>,
        start: Vec<i32>,
        end: Vec<i32>,
        scores: Vec<u16>,
        topk: Vec<i32>,
    }

    impl Fixture {
        fn new(s_q: i64, s_kv: i64, top_k: i64) -> Fixture {
            Fixture {
                s_q,
                s_kv,
                top_k,
                q: vec![ONE_BYTE; (s_q * NUM_HEADS * PACKED_DIM) as usize],
                q_sf: vec![ONE_SF; (s_q * NUM_HEADS) as usize],
                k: vec![ONE_BYTE; (s_kv * PACKED_DIM) as usize],
                k_sf: vec![ONE_SF; s_kv as usize],
                weights: vec![0u16; (s_q * NUM_HEADS) as usize],
                start: vec![0; s_q as usize],
                end: vec![s_kv as i32; s_q as usize],
                scores: vec![0xFFFF; (s_q * s_kv) as usize],
                topk: vec![i32::MIN; (s_q * top_k) as usize],
            }
        }

        /// Row 0 head 0 weight; the other heads stay zero, so the expected
        /// score is `dot * (w * softmax_scale * head_scale)` rounded to bf16.
        fn weight_row0(&mut self, head: usize, value: f32) {
            self.weights[head] = (value.to_bits() >> 16) as u16;
        }

        fn call(&mut self, with_scores: bool) -> Call {
            let mut tensors = Vec::with_capacity(8);
            tensors.push(Tensor::contiguous(
                self.q.as_mut_ptr().cast(),
                &[self.s_q, NUM_HEADS, PACKED_DIM],
                dtype::U8,
            ));
            tensors.push(Tensor::contiguous(
                self.q_sf.as_mut_ptr().cast(),
                &[self.s_q, NUM_HEADS],
                dtype::I32,
            ));
            tensors.push(Tensor::contiguous(
                self.k.as_mut_ptr().cast(),
                &[self.s_kv, PACKED_DIM],
                dtype::U8,
            ));
            tensors.push(Tensor::contiguous_1d(
                self.k_sf.as_mut_ptr().cast(),
                self.s_kv,
                dtype::I32,
            ));
            tensors.push(Tensor::contiguous(
                self.weights.as_mut_ptr().cast(),
                &[self.s_q, NUM_HEADS],
                dtype::BF16,
            ));
            tensors.push(Tensor::contiguous_1d(
                self.start.as_mut_ptr().cast(),
                self.s_q,
                dtype::I32,
            ));
            tensors.push(Tensor::contiguous_1d(
                self.end.as_mut_ptr().cast(),
                self.s_q,
                dtype::I32,
            ));
            tensors.push(Tensor::contiguous(
                self.scores.as_mut_ptr().cast(),
                &[self.s_q, self.s_kv],
                dtype::BF16,
            ));
            tensors.push(Tensor::contiguous(
                self.topk.as_mut_ptr().cast(),
                &[self.s_q, self.top_k],
                dtype::I32,
            ));
            let base = tensors.as_ptr();
            let args = IndexerArgs {
                q: unsafe { base.add(0) },
                q_sf: unsafe { base.add(1) },
                k: unsafe { base.add(2) },
                k_sf: unsafe { base.add(3) },
                weights: unsafe { base.add(4) },
                cu_seq_len_k_start: unsafe { base.add(5) },
                cu_seq_len_k_end: unsafe { base.add(6) },
                scores: if with_scores {
                    unsafe { tensors.as_mut_ptr().add(7) }
                } else {
                    core::ptr::null_mut()
                },
                topk_indices: unsafe { tensors.as_mut_ptr().add(8) },
                top_k: self.top_k,
                softmax_scale: SOFTMAX_SCALE,
                head_scale: HEAD_SCALE,
            };
            Call { tensors, args }
        }
    }

    /// A token's four UE8M0 bytes, all at the same exponent (the checkpoint
    /// stores one byte per 32-column block; a bare `126` would mean one 0.5 byte
    /// and three 2^-127 bytes).
    fn sf(byte: u8) -> i32 {
        i32::from_le_bytes([byte; 4])
    }

    /// Exact bf16 bits of the values this fixture produces. The weight is
    /// scaled in f32 as `(w * softmax_scale) * head_scale`, and the score is
    /// rounded to bf16, so 1/64-ulp differences land on the same byte.
    fn bf16(value: f32) -> u16 {
        (value.to_bits() >> 16) as u16
    }

    /// The host build's body is the reference, and that is the only body its
    /// operands (host memory) can be read by. A build with
    /// `csrc/cuda/w6_indexer_cuda.cu` compiled must answer `CompiledKernel`; that
    /// direction is asserted by the device parity test, which needs a device.
    #[test]
    #[cfg(not(ds41f_cuda_ops))]
    fn a_host_build_links_the_reference() {
        assert_eq!(
            dispatch_kind(),
            Dispatch::HostOracle,
            "a build without the CUDA operators must link the host reference"
        );
    }

    #[test]
    fn hand_computed_scores_and_selection() {
        // q and k are all E2M1 1.0; k_sf gives per-token scale 0.5, 1, 2.
        // dot = 128 * k_scale; w = 0.5 and the folded scale is 1/64 (one ulp
        // below), so the scores round to 0.5, 1.0, 2.0.
        let mut fixture = Fixture::new(1, 3, 2);
        fixture.k_sf = vec![sf(126), sf(127), sf(128)];
        fixture.weight_row0(0, 0.5);
        let call = fixture.call(true);

        indexer_ref(&call.args).expect("hand fixture is accepted");
        assert_eq!(fixture.scores, vec![bf16(0.5), bf16(1.0), bf16(2.0)]);
        // top-2 of [0.5, 1.0, 2.0] is {1, 2}, ascending.
        assert_eq!(fixture.topk, vec![1, 2]);

        // The production entry asks for 512; this fixture has room for 512
        // indices, so the same arithmetic pads the tail with -1.
        let mut wide = Fixture::new(1, 3, TOP_K);
        wide.k_sf = vec![sf(126), sf(127), sf(128)];
        wide.weight_row0(0, 0.5);
        let wide_call = wide.call(true);
        indexer(&wide_call.args).expect("production entry accepts the model geometry");
        assert_eq!(&wide.topk[..4], &[0, 1, 2, -1]);
        assert!(wide.topk[4..].iter().all(|index| *index == -1));
    }

    #[test]
    fn the_kv_range_masks_columns_and_pads_short_rows() {
        let mut fixture = Fixture::new(1, 3, 3);
        fixture.k_sf = vec![sf(126), sf(127), sf(128)];
        fixture.start[0] = 1;
        fixture.end[0] = 3;
        fixture.weight_row0(0, 0.5);
        let call = fixture.call(true);

        indexer_ref(&call.args).expect("a sub-range is legal");
        assert_eq!(fixture.scores[0], NEG_INF_BITS);
        assert_eq!(fixture.scores[1], bf16(1.0));
        assert_eq!(fixture.scores[2], bf16(2.0));
        // Two valid tokens, three slots: ascending indices then -1.
        assert_eq!(fixture.topk, vec![1, 2, -1]);
    }

    #[test]
    fn selection_is_per_query_not_per_block_of_queries() {
        let mut fixture = Fixture::new(2, 4, 1);
        fixture.k_sf = vec![sf(126), sf(127), sf(128), sf(129)];
        fixture.weight_row0(0, 0.5);
        // Row 1 keeps every weight at zero: all four scores tie at 0, and the
        // pinned tie rule selects the lowest index. Row 0 selects token 3.
        let call = fixture.call(true);

        indexer_ref(&call.args).expect("two independent rows");
        assert_eq!(fixture.topk[0], 3);
        assert_eq!(fixture.topk[1], 0);
    }

    #[test]
    fn selected_attention_differs_from_dense_when_a_key_is_dropped() {
        // Scores [0.5, 1, 2, 4]: top-2 is {2, 3}, so key 0 (the dense
        // attention's dominant key, value 8) is not selected. This is the
        // negative that distinguishes the indexer's output from dense
        // attention: same scores, same values, different attendable set.
        let mut fixture = Fixture::new(1, 4, 2);
        fixture.k_sf = vec![sf(126), sf(127), sf(128), sf(129)];
        fixture.weight_row0(0, 0.5);
        let call = fixture.call(true);
        indexer_ref(&call.args).expect("dense-vs-selected fixture");
        assert_eq!(fixture.topk, vec![2, 3]);
        assert!(!fixture.topk.contains(&0), "key 0 must be excluded");

        let logits: Vec<f64> = fixture
            .scores
            .iter()
            .map(|bits| f32::from_bits((*bits as u32) << 16) as f64)
            .collect();
        let values = [8.0f64, 0.0, 0.0, 0.0];
        let softmax = |selected: &[usize]| {
            let maximum = selected
                .iter()
                .map(|index| logits[*index])
                .fold(f64::NEG_INFINITY, f64::max);
            let denominator: f64 = selected
                .iter()
                .map(|index| (logits[*index] - maximum).exp())
                .sum();
            selected
                .iter()
                .map(|index| (logits[*index] - maximum).exp() / denominator * values[*index])
                .sum::<f64>()
        };
        let dense = softmax(&[0, 1, 2, 3]);
        let selected = softmax(&[2, 3]);
        assert!(
            (dense - selected).abs() > 0.1,
            "dense {dense} and selected {selected} must differ: the excluded key carries value 8"
        );
        assert_eq!(selected, 0.0, "the selected keys both carry value 0");
    }

    #[test]
    fn the_production_entry_pins_the_model_scalars() {
        let mut fixture = Fixture::new(1, 4, TOP_K);
        fixture.k_sf = vec![sf(126), sf(127), sf(128), sf(129)];
        fixture.weight_row0(0, 0.5);
        let call = fixture.call(true);
        indexer(&call.args).expect("the model tuple is served");

        let mut wrong_k = Fixture::new(1, 4, 4);
        wrong_k.weight_row0(0, 0.5);
        let call = wrong_k.call(false);
        let error = indexer(&call.args).expect_err("top_k 4 is not the model's 512");
        assert!(error.contains("top_k"), "{error}");

        let mut wrong_scale = Fixture::new(1, 4, TOP_K);
        wrong_scale.weight_row0(0, 0.5);
        let mut call = wrong_scale.call(false);
        call.args.softmax_scale = 0.125;
        let error = indexer(&call.args).expect_err("0.125 is not head_dim**-0.5");
        assert!(error.contains("softmax_scale"), "{error}");

        let mut wrong_head_scale = Fixture::new(1, 4, TOP_K);
        wrong_head_scale.weight_row0(0, 0.5);
        let mut call = wrong_head_scale.call(false);
        call.args.head_scale = 0.5;
        let error = indexer(&call.args).expect_err("0.5 is not n_heads**-0.5");
        assert!(error.contains("head_scale"), "{error}");
    }

    #[test]
    fn the_geometry_gate_runs_without_a_device() {
        let mut fixture = Fixture::new(2, 5, TOP_K);
        let call = fixture.call(true);
        let geometry = validate(&call.args, 0).expect("descriptors only");
        assert_eq!(
            geometry,
            Geometry {
                s_q: 2,
                n_heads: NUM_HEADS,
                head_dim: HEAD_DIM,
                s_kv: 5,
                top_k: TOP_K,
                scores_stride: 5,
                topk_stride: TOP_K,
            }
        );

        let mut bad = Fixture::new(2, 5, TOP_K);
        let mut call = bad.call(true);
        call.tensors[8].shape[1] = TOP_K - 1;
        let error = validate(&call.args, 0).expect_err("topk width != top_k");
        assert!(error.contains("topk_indices.shape[1]"), "{error}");
    }

    #[test]
    fn the_rejection_matrix_is_named() {
        // A null args pointer is the one case with no fixture.
        let code = unsafe { ffi::dispatch(core::ptr::null(), core::ptr::null_mut()) };
        assert_eq!(code, ds41f_sys::abi::status::ERR_INVALID);
        assert!(crate::last_error().contains("args is null"));

        let cases: Vec<(&str, Box<dyn Fn(&mut Call)>)> = vec![
            (
                "q dtype",
                Box::new(|call| call.tensors[0].dtype = dtype::F32),
            ),
            ("q ndim", Box::new(|call| call.tensors[0].ndim = 2)),
            (
                "q heads",
                Box::new(|call| {
                    call.tensors[0].shape[1] = 16;
                }),
            ),
            (
                "q packed width",
                Box::new(|call| {
                    call.tensors[0].shape[2] = 128;
                }),
            ),
            (
                "q head stride",
                Box::new(|call| {
                    call.tensors[0].stride[1] = 128;
                }),
            ),
            (
                "q_sf dtype",
                Box::new(|call| call.tensors[1].dtype = dtype::U8),
            ),
            (
                "k dtype",
                Box::new(|call| call.tensors[2].dtype = dtype::F32),
            ),
            (
                "k_sf dtype",
                Box::new(|call| call.tensors[3].dtype = dtype::U8),
            ),
            (
                "weights dtype",
                Box::new(|call| call.tensors[4].dtype = dtype::F32),
            ),
            (
                "start dtype",
                Box::new(|call| call.tensors[5].dtype = dtype::F32),
            ),
            (
                "end dtype",
                Box::new(|call| call.tensors[6].dtype = dtype::F32),
            ),
            (
                "scores dtype",
                Box::new(|call| call.tensors[7].dtype = dtype::F32),
            ),
            (
                "topk dtype",
                Box::new(|call| call.tensors[8].dtype = dtype::F32),
            ),
            (
                "topk shape",
                Box::new(|call| {
                    call.tensors[8].shape[1] = call.args.top_k - 1;
                }),
            ),
        ];
        for (name, mutate) in cases {
            let mut fixture = Fixture::new(1, 4, 4);
            fixture.weight_row0(0, 0.5);
            let mut call = fixture.call(true);
            mutate(&mut call);
            let error = validate(&call.args, 0).expect_err(name);
            assert!(!error.is_empty(), "{name}: a rejection must be named");
        }

        let mut fixture = Fixture::new(1, 4, 4);
        fixture.weight_row0(0, 0.5);
        let mut call = fixture.call(true);
        call.args.top_k = 0;
        let error = validate(&call.args, 1).expect_err("top_k 0");
        assert!(error.contains("top_k"), "{error}");

        // Value checks belong to the reference, and each names the row/value.
        let mut fixture = Fixture::new(1, 4, 1);
        fixture.weight_row0(0, 0.5);
        fixture.start[0] = -1;
        let call = fixture.call(true);
        let error = indexer_ref(&call.args).expect_err("negative start");
        assert!(error.contains("range"), "{error}");

        let mut fixture = Fixture::new(1, 4, 1);
        fixture.weight_row0(0, 0.5);
        fixture.end[0] = 5;
        let call = fixture.call(true);
        let error = indexer_ref(&call.args).expect_err("end past s_kv");
        assert!(error.contains("s_kv"), "{error}");

        let mut fixture = Fixture::new(1, 4, 1);
        fixture.weight_row0(0, 0.5);
        fixture.start[0] = 3;
        fixture.end[0] = 2;
        let call = fixture.call(true);
        let error = indexer_ref(&call.args).expect_err("start > end");
        assert!(error.contains("start"), "{error}");

        let mut fixture = Fixture::new(1, 4, 1);
        fixture.weight_row0(0, f32::NAN);
        let call = fixture.call(true);
        let error = indexer_ref(&call.args).expect_err("NaN weight");
        assert!(error.contains("weights"), "{error}");

        let mut fixture = Fixture::new(1, 4, 1);
        fixture.weight_row0(0, 0.5);
        fixture.q_sf[0] = ((0x7F7F_7F7Fu32) | 0xFF) as i32;
        let call = fixture.call(true);
        let error = indexer_ref(&call.args).expect_err("UE8M0 0xFF");
        assert!(error.contains("0xFF"), "{error}");
    }

    #[test]
    fn the_geometry_gate_rejects_the_fixed_geometry_values() {
        let mut fixture = Fixture::new(1, 4, TOP_K);
        fixture.weight_row0(0, 0.5);
        let mut call = fixture.call(false);
        call.tensors[0].shape[1] = 64;
        let error = validate(&call.args, 0).expect_err("64 heads");
        assert!(error.contains("heads"), "{error}");

        let mut fixture = Fixture::new(1, 4, TOP_K);
        fixture.weight_row0(0, 0.5);
        let mut call = fixture.call(false);
        call.tensors[0].shape[2] = 32;
        let error = validate(&call.args, 0).expect_err("32 packed bytes");
        assert!(error.contains("packs"), "{error}");
    }
}
