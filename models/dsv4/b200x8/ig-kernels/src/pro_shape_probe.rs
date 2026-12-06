//! Pure measurement of the existing K0 FMHA and index-top-k surfaces.
#[derive(Clone, Copy, Debug)]
pub struct ProFmhaShape {
    pub batch: i32,
    pub context: i32,
    pub top_k: i32,
    pub persistent: bool,
    pub multi_ctas: bool,
}
impl ProFmhaShape {
    pub fn validate(self) -> Result<(), String> {
        if !(1..=128).contains(&self.batch)
            || !(128..=1048576).contains(&self.context)
            || !matches!(self.top_k, 128 | 256 | 512 | 1024 | 1152 | 8320)
        {
            return Err("Pro FMHA probe shape is outside its measurement matrix".into());
        }
        Ok(())
    }
}
/// Dynamic sparse MLA counts the fixed SWA entries in all three widths.
/// The original control query keeps its independent max-KV bound; this
/// constructor represents the actual paged_kv::fmha_launch contract.
pub fn sparse_table_shape(
    batch: i32,
    table_width: i32,
    persistent: bool,
    multi_ctas: bool,
) -> Result<ProFmhaShape, String> {
    if !matches!(table_width, 128 | 256 | 1152 | 8320) {
        return Err("Pro sparse table measurement requires a declared total width".into());
    }
    let shape = ProFmhaShape {
        batch,
        context: table_width,
        top_k: table_width,
        persistent,
        multi_ctas,
    };
    shape.validate()?;
    Ok(shape)
}
pub fn fmha_support(shape: ProFmhaShape) -> Result<bool, String> {
    shape.validate()?;
    #[cfg(ig_no_cuda)]
    {
        Err("Pro FMHA shape probe requires a real CUDA build".into())
    }
    #[cfg(not(ig_no_cuda))]
    {
        use crate::{DeviceBuf, DsFmhaParams, FmhaRunner};
        let runner = FmhaRunner::new(6, 6, 6, 6).map_err(|e| e.to_string())?;
        let q = DeviceBuf::alloc(512).map_err(|e| e.to_string())?;
        let kv = DeviceBuf::alloc(512).map_err(|e| e.to_string())?;
        let mut out = DeviceBuf::alloc(512).map_err(|e| e.to_string())?;
        let meta = DeviceBuf::alloc(512).map_err(|e| e.to_string())?;
        let mut scratch = DeviceBuf::alloc(512).map_err(|e| e.to_string())?;
        // is_supported is pure option math, as documented by the existing
        // wrapper. These aligned placeholders must never be passed to run.
        let mut p = DsFmhaParams::new();
        p.q = q.ptr();
        p.kv_pool = kv.ptr();
        p.sliding_kv_pool = kv.ptr();
        p.o = out.ptr_mut();
        p.page_idx = meta.ptr() as *const i32;
        p.seq_lens_kv = p.page_idx;
        p.cum_seq_lens_q = p.page_idx;
        p.cum_seq_lens_kv = p.page_idx;
        p.sparse_topk_lens = p.page_idx;
        p.attention_sinks = meta.ptr();
        p.mc_scratch = scratch.ptr_mut();
        p.mc_counter = scratch.ptr_mut();
        p.batch = shape.batch;
        p.heads_q = 128;
        p.heads_kv = 1;
        p.head_dim_qk = 512;
        p.head_dim_v = 512;
        p.max_seq_q = 1;
        p.max_seq_kv = shape.context;
        p.sum_seq_q = shape.batch;
        p.sum_seq_kv = 0;
        p.max_pages_per_seq = shape.top_k;
        p.tokens_per_page = 1;
        p.num_pages_in_pool = 1048576;
        p.kernel_type = 1;
        p.mask_type = 0;
        p.tile_scheduler = i32::from(shape.persistent);
        p.multi_ctas_kv = i32::from(shape.multi_ctas);
        p.sparse_type = 2;
        p.sparse_topk = shape.top_k;
        p.uses_shared_paged_kv_idx = 1;
        p.attention_window = 128;
        p.scale_q = 1.0;
        Ok(runner.is_supported(&p))
    }
}
#[derive(Debug)]
pub struct ProTopKProbe {
    pub budget_fits: bool,
    pub blocks_per_row: i32,
    pub selected_set_equal: Option<bool>,
    pub correctness_fixtures: u32,
}
#[cfg(not(ig_no_cuda))]
extern "C" {
    fn ig_idx_topk_radix_launch_fits(n_rows: i32, top_k: i32) -> i32;
}
pub fn topk_shape_valid(rows: i32, k: i32) -> Result<(), String> {
    if !(1..=262144).contains(&rows) || k < 1 || k > rows || k > 1024 {
        return Err("Pro top-k probe shape is outside its measurement matrix".into());
    }
    Ok(())
}
pub fn topk_probe(rows: i32, k: i32) -> Result<ProTopKProbe, String> {
    topk_shape_valid(rows, k)?;
    #[cfg(ig_no_cuda)]
    {
        Err("Pro top-k probe requires a real CUDA build".into())
    }
    #[cfg(not(ig_no_cuda))]
    {
        use crate::DeviceBuf;
        let fits = unsafe { ig_idx_topk_radix_launch_fits(rows, k) != 0 };
        let blocks = crate::idx_topk_radix_blocks_per_row(rows);
        if !fits {
            return Ok(ProTopKProbe {
                budget_fits: false,
                blocks_per_row: blocks,
                selected_set_equal: None,
                correctness_fixtures: 0,
            });
        }
        let n = rows as usize;
        let k = k as usize;
        let multiplier = if n.is_multiple_of(193) { 1 } else { 193 };
        for fixture in 0..2 {
            let offset = if fixture == 0 {
                (n / 2) as f32
            } else {
                n as f32 + 1.0
            };
            let values: Vec<_> = (0..n)
                .map(|i| ((i * multiplier) % n) as f32 - offset)
                .collect();
            let mut scores = DeviceBuf::alloc(n * 4).map_err(|e| e.to_string())?;
            scores
                .write(
                    0,
                    &values
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .map_err(|e| e.to_string())?;
            let mut seq = DeviceBuf::alloc(4).map_err(|e| e.to_string())?;
            seq.write(0, &rows.to_le_bytes())
                .map_err(|e| e.to_string())?;
            let mut indices = DeviceBuf::alloc(k * 4).map_err(|e| e.to_string())?;
            indices
                .write(0, &vec![255; k * 4])
                .map_err(|e| e.to_string())?;
            let aux = (blocks.max(1) as usize) * k * 4;
            let mut af = DeviceBuf::alloc(aux).map_err(|e| e.to_string())?;
            let mut ai = DeviceBuf::alloc(aux).map_err(|e| e.to_string())?;
            let launch = crate::idx_topk_radix(
                &mut indices,
                &scores,
                &seq,
                &mut af,
                &mut ai,
                rows,
                k as i32,
            );
            let done = crate::sync_per_thread();
            done.map_err(|e| e.to_string())?;
            launch.map_err(|e| e.to_string())?;
            let mut raw = vec![0; k * 4];
            indices.read(0, &mut raw).map_err(|e| e.to_string())?;
            let mut actual: Vec<_> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|x| i32::from_le_bytes(*x))
                .collect();
            actual.sort_unstable();
            let mut expected: Vec<_> = (0..n).collect();
            expected.sort_unstable_by_key(|&i| std::cmp::Reverse((i * multiplier) % n));
            let mut expected: Vec<_> = expected[..k].iter().map(|&i| i as i32).collect();
            expected.sort_unstable();
            if actual != expected {
                return Err(
                    "Pro top-k budget admitted a failing or incorrect GPU selection".into(),
                );
            }
        }
        Ok(ProTopKProbe {
            budget_fits: true,
            blocks_per_row: blocks,
            selected_set_equal: Some(true),
            correctness_fixtures: 2,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sparse_table_bound_includes_the_fixed_swa_entries() {
        for width in [128, 256, 128 + 1024, 128 + 1048576 / 128] {
            for batch in [1, 8, 64, 128] {
                let s = sparse_table_shape(batch, width, false, true).unwrap();
                assert_eq!(s.top_k, width);
                assert_eq!(s.context, width);
            }
        }
        assert!(sparse_table_shape(0, 1152, false, true).is_err());
        for width in [0, 1024, 1151, 8321] {
            assert!(sparse_table_shape(1, width, false, true).is_err());
        }
    }
    #[test]
    fn measurement_bounds_refuse_invalid_shapes() {
        let s = ProFmhaShape {
            batch: 128,
            context: 1048576,
            top_k: 1024,
            persistent: true,
            multi_ctas: true,
        };
        assert!(s.validate().is_ok());
        for bad in [
            ProFmhaShape { batch: 0, ..s },
            ProFmhaShape {
                context: 1048577,
                ..s
            },
            ProFmhaShape { top_k: 2048, ..s },
        ] {
            assert!(bad.validate().is_err());
        }
        assert!(topk_shape_valid(262144, 1024).is_ok());
        for (n, k) in [(0, 1), (262145, 1024), (8, 9), (1024, 0), (4096, 2048)] {
            assert!(topk_shape_valid(n, k).is_err());
        }
    }
}
