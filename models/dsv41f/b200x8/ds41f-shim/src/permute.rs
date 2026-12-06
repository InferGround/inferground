//! The q_b weight/scale row permutation, on the device.
//!
//! Contract: `csrc/d41f_abi_permute.h`. The short form: DeepInfer's
//! `_permute_q_b_proj_for_fused` (`attn.py:111-120`) applies the vendor
//! `permute_q_b_proj` kernel once, at load. The port did the same move on the
//! host (`ds41f_weights::layout::q_b_proj_layout`) and paid 984.3 ms of
//! load for forty layers. This entry runs the vendor kernel over device memory:
//! the load uploads the checkpoint's weight and its expanded per-row scale words
//! once, the kernel moves both rows, and the destination buffers are the
//! resident pair the row-SF GEMM consumes.
//!
//! Two bodies exist and a build links exactly one (`csrc/d41f_abi_permute.h`):
//! the host oracle in `csrc/permute_qb_ops.cpp` (always compiled) and the vendor
//! launcher in `csrc/d41f_permute_qb_vendor.cu` (compiled by the FlashMLA
//! branch). They take the same descriptors and read them in different memories,
//! so [`dispatch_kind`] reports which one this build linked: handing the oracle
//! device pointers is a SIGSEGV rather than a status code.
//!
//! The host oracle is the byte-identity baseline. The layer's load path calls
//! the dispatching entry only when [`Dispatch::CompiledKernel`] is reported and
//! the buffers are device memory; every other configuration calls
//! [`permute_q_b_proj_ref`] (host buffers) or keeps the host layout.

use core::ffi::c_void;

use ds41f_sys::abi::Tensor;

/// Which body of [`permute_q_b_proj`] this build linked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dispatch {
    /// No device body: the dispatching entry validates and refuses by name. Its
    /// operands would have to be host memory, so the load path uses the host
    /// layout instead.
    HostRefusal,
    /// The compiled vendor launcher. Its operands must be device memory.
    CompiledKernel,
}

/// Reads the linked dispatch body. See [`Dispatch`].
pub fn dispatch_kind() -> Dispatch {
    // SAFETY: the shim exports this symbol in every build; it returns a constant.
    if unsafe { ffi::dispatch_kind() } == 1 {
        Dispatch::CompiledKernel
    } else {
        Dispatch::HostRefusal
    }
}

fn status(code: i32, what: &str) -> Result<(), String> {
    if code == 0 {
        return Ok(());
    }
    Err(format!("{what}: status {code}: {}", crate::last_error()))
}

/// The dispatching entry: the vendor kernel when this build has it, the named
/// refusal otherwise. Device descriptors in the first case, host in the second.
pub fn permute_q_b_proj(
    weight: &Tensor,
    scale: &Tensor,
    weight_out: &mut Tensor,
    scale_out: &mut Tensor,
    h_q: i32,
    d_q: i32,
) -> Result<(), String> {
    // SAFETY: the caller keeps all four descriptors and the buffers they point
    // at alive for the call; the shim retains no pointers.
    let code = unsafe {
        ffi::dispatch(
            weight,
            scale,
            weight_out,
            scale_out,
            h_q,
            d_q,
            crate::stream::entry_or_refuse("d41f_permute_q_b_proj"),
        )
    };
    status(code, "q_b permute")
}

/// The host oracle, always compiled. Host memory only.
pub fn permute_q_b_proj_ref(
    weight: &Tensor,
    scale: &Tensor,
    weight_out: &mut Tensor,
    scale_out: &mut Tensor,
    h_q: i32,
    d_q: i32,
) -> Result<(), String> {
    // SAFETY: as [`permute_q_b_proj`].
    let code = unsafe {
        ffi::reference(
            weight,
            scale,
            weight_out,
            scale_out,
            h_q,
            d_q,
            crate::stream::entry_or_refuse("d41f_permute_q_b_proj_ref"),
        )
    };
    status(code, "q_b permute ref")
}

mod ffi {
    use super::Tensor;
    use core::ffi::c_void;

    extern "C" {
        #[link_name = "d41f_permute_q_b_proj"]
        pub fn dispatch(
            weight: *const Tensor,
            scale: *const Tensor,
            weight_out: *mut Tensor,
            scale_out: *mut Tensor,
            h_q: i32,
            d_q: i32,
            stream: *mut c_void,
        ) -> i32;
        #[link_name = "d41f_permute_q_b_proj_ref"]
        pub fn reference(
            weight: *const Tensor,
            scale: *const Tensor,
            weight_out: *mut Tensor,
            scale_out: *mut Tensor,
            h_q: i32,
            d_q: i32,
            stream: *mut c_void,
        ) -> i32;
        #[link_name = "d41f_permute_q_b_proj_dispatch_kind"]
        pub fn dispatch_kind() -> i32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ds41f_sys::abi::dtype;

    /// The vendor kernel's index expression (`permute_q_b_proj/kernel.cu:25-27`),
    /// written out once so the fixture and the oracle cannot drift.
    fn dest_row(row: usize, h_q: usize, d_q: usize) -> usize {
        let head = row / d_q;
        let dim = row % d_q;
        (dim % 16) + head * 16 + (dim / 16) * (h_q * 16)
    }

    /// One fixture at a geometry whose destination rows cross 32-row blocks.
    struct Fixture {
        h_q: usize,
        d_q: usize,
        q_lora: usize,
        rows: usize,
        aligned: usize,
        words: usize,
        weight: Vec<u8>,
        scale: Vec<i32>,
    }

    impl Fixture {
        fn new(h_q: usize, d_q: usize, q_lora: usize) -> Fixture {
            let rows = h_q * d_q;
            let words = q_lora / 128;
            let aligned = (rows + 3) / 4 * 4;
            let weight: Vec<u8> =
                (0..rows * q_lora).map(|i| ((i * 29 + i / 16) % 251) as u8).collect();
            // Distinct words, so a word copied from the wrong source row cannot
            // coincide with the right one.
            let mut scale = vec![0i32; words * aligned];
            for word in 0..words {
                for row in 0..rows {
                    scale[word * aligned + row] =
                        (row as i32) * 8 + word as i32 + 1;
                }
            }
            Fixture { h_q, d_q, q_lora, rows, aligned, words, weight, scale }
        }

        fn descriptors(&self) -> (Tensor, Tensor) {
            let weight = Tensor::contiguous_2d(
                self.weight.as_ptr() as *mut c_void,
                self.rows as i64,
                self.q_lora as i64,
                dtype::FP8_E4M3,
            );
            let scale = Tensor {
                data: self.scale.as_ptr() as *mut c_void,
                shape: [self.rows as i64, self.words as i64, 0, 0],
                stride: [1, self.aligned as i64, 0, 0],
                ndim: 2,
                dtype: dtype::I32,
            };
            (weight, scale)
        }
    }

    /// One call through the host oracle with fresh destination storage.
    fn run_ref(fixture: &Fixture) -> (Vec<u8>, Vec<i32>) {
        let (weight, scale) = fixture.descriptors();
        let mut weight_out = vec![0u8; fixture.weight.len()];
        let mut scale_out = vec![0i32; fixture.scale.len()];
        let mut weight_out_t = Tensor::contiguous_2d(
            weight_out.as_mut_ptr() as *mut c_void,
            fixture.rows as i64,
            fixture.q_lora as i64,
            dtype::FP8_E4M3,
        );
        let mut scale_out_t = Tensor {
            data: scale_out.as_mut_ptr() as *mut c_void,
            shape: [fixture.rows as i64, fixture.words as i64, 0, 0],
            stride: [1, fixture.aligned as i64, 0, 0],
            ndim: 2,
            dtype: dtype::I32,
        };
        permute_q_b_proj_ref(
            &weight,
            &scale,
            &mut weight_out_t,
            &mut scale_out_t,
            fixture.h_q as i32,
            fixture.d_q as i32,
        )
        .expect("the fixture geometry is legal");
        (weight_out, scale_out)
    }

    /// The oracle moves whole rows and whole words: every byte and every word
    /// lands where the vendor index expression says, and nothing else changes.
    #[test]
    fn the_ref_moves_every_row_and_word_to_the_vendor_destination() {
        let fixture = Fixture::new(4, 64, 256);
        let (weight_out, scale_out) = run_ref(&fixture);
        for row in 0..fixture.rows {
            let dest = dest_row(row, fixture.h_q, fixture.d_q);
            assert_eq!(
                &weight_out[dest * fixture.q_lora..(dest + 1) * fixture.q_lora],
                &fixture.weight[row * fixture.q_lora..(row + 1) * fixture.q_lora],
                "weight row {row} -> {dest}"
            );
            for word in 0..fixture.words {
                assert_eq!(
                    scale_out[word * fixture.aligned + dest],
                    fixture.scale[word * fixture.aligned + row],
                    "word {word}, row {row} -> {dest}"
                );
            }
        }
        // The map is a bijection: nothing was written that has no source.
        let written: std::collections::BTreeSet<usize> = (0..fixture.rows)
            .map(|row| dest_row(row, fixture.h_q, fixture.d_q))
            .collect();
        assert_eq!(written.len(), fixture.rows);
    }

    /// The same bytes on a second run: the oracle is deterministic, so a digest
    /// taken from it is a property of the input, not of the schedule.
    #[test]
    fn the_ref_is_deterministic() {
        let fixture = Fixture::new(2, 32, 128);
        let first = run_ref(&fixture);
        let second = run_ref(&fixture);
        assert_eq!(first, second);
    }

    /// Every rejection is before the first output write and names the field.
    #[test]
    fn the_gate_refuses_a_shape_it_cannot_serve() {
        // Two words per row, so the row-major control really is stride[0] == 2.
        let fixture = Fixture::new(2, 32, 256);
        let (weight, scale) = fixture.descriptors();
        let mut weight_out = vec![0u8; fixture.weight.len()];
        let mut scale_out = vec![0i32; fixture.scale.len()];
        let mut weight_out_t = Tensor::contiguous_2d(
            weight_out.as_mut_ptr() as *mut c_void,
            fixture.rows as i64,
            fixture.q_lora as i64,
            dtype::FP8_E4M3,
        );
        let mut scale_out_t = Tensor {
            data: scale_out.as_mut_ptr() as *mut c_void,
            shape: [fixture.rows as i64, fixture.words as i64, 0, 0],
            stride: [1, fixture.aligned as i64, 0, 0],
            ndim: 2,
            dtype: dtype::I32,
        };
        let call = |weight: &Tensor, scale: &Tensor, weight_out: &mut Tensor,
                    scale_out: &mut Tensor, h_q: i32, d_q: i32| {
            permute_q_b_proj_ref(weight, scale, weight_out, scale_out, h_q, d_q)
        };

        // h_q*d_q must be the weight's row count.
        let err = call(&weight, &scale, &mut weight_out_t, &mut scale_out_t, 3, 32)
            .expect_err("a row count the geometry does not explain");
        assert!(err.contains("rows"), "{err}");
        // d_q is the 16-row segment's head dim.
        let err = call(&weight, &scale, &mut weight_out_t, &mut scale_out_t, 2, 30)
            .expect_err("30 is not a 16-row multiple");
        assert!(err.contains("16-row"), "{err}");
        // A row-major word table has stride[0] == words, not 1.
        let mut row_major_scale = scale;
        row_major_scale.stride = [fixture.words as i64, 1, 0, 0];
        let err = call(&weight, &row_major_scale, &mut weight_out_t, &mut scale_out_t, 2, 32)
            .expect_err("the word table is MN-major");
        assert!(err.contains("MN-major"), "{err}");
        // The weight dtype is fp8, not bf16.
        let mut bf16_weight = weight;
        bf16_weight.dtype = dtype::BF16;
        let err = call(&bf16_weight, &scale, &mut weight_out_t, &mut scale_out_t, 2, 32)
            .expect_err("bf16 is not the weight dtype");
        assert!(err.contains("fp8_e4m3"), "{err}");
        // Source and destination cannot share storage: the kernel reads a row and
        // writes another row of the same table.
        let mut aliased_weight = weight;
        aliased_weight.data = weight_out_t.data;
        let err = call(&aliased_weight, &scale, &mut weight_out_t, &mut scale_out_t, 2, 32)
            .expect_err("an aliased source");
        assert!(err.contains("share data"), "{err}");
    }

    /// A build without the vendor object refuses the dispatching entry by name
    /// instead of running the oracle on device memory.
    #[test]
    fn a_build_without_the_device_body_refuses_by_name() {
        if dispatch_kind() != Dispatch::HostRefusal {
            return; // a vendor+FlashMLA build links the launcher; no refusal to test
        }
        let fixture = Fixture::new(2, 32, 128);
        let (weight, scale) = fixture.descriptors();
        let mut weight_out = vec![0u8; fixture.weight.len()];
        let mut scale_out = vec![0i32; fixture.scale.len()];
        let mut weight_out_t = Tensor::contiguous_2d(
            weight_out.as_mut_ptr() as *mut c_void,
            fixture.rows as i64,
            fixture.q_lora as i64,
            dtype::FP8_E4M3,
        );
        let mut scale_out_t = Tensor {
            data: scale_out.as_mut_ptr() as *mut c_void,
            shape: [fixture.rows as i64, fixture.words as i64, 0, 0],
            stride: [1, fixture.aligned as i64, 0, 0],
            ndim: 2,
            dtype: dtype::I32,
        };
        let err = permute_q_b_proj(
            &weight,
            &scale,
            &mut weight_out_t,
            &mut scale_out_t,
            2,
            32,
        )
        .expect_err("no device body in this build");
        assert!(err.contains("DS41F_WITH_VENDOR"), "{err}");
        assert!(err.contains("DS41F_WITH_FLASHMLA"), "{err}");
        assert!(weight_out.iter().all(|byte| *byte == 0), "nothing may be written");
    }
}
