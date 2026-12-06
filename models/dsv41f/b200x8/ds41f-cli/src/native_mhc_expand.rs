//! Host launches for the pinned DeepInfer standalone mHC kernels and final RMSNorm.

use crate::{
    cudamem,
    decode40::decode_native_kv::{args, Handle, Module},
    layer0::{Buffer, FusedNorm, Geo, MHC_MULT, MHC_MULT3, MHC_N_SPLITS},
};
use ds41f_sys::abi::{dtype, Tensor};
use serde_json::{json, Value};
use std::{ffi::CStr, ops::Range, ptr::from_mut};

const HIDDEN: i64 = 5120;
const MULT: i64 = MHC_MULT as i64;
const MIXES: i64 = MHC_MULT3 as i64;
const SPLITS: i64 = MHC_N_SPLITS as i64;
const SF_WORDS: usize = HIDDEN as usize / 128;
const QA_HIDDEN: i64 = 1280;
const QA_SF_WORDS: usize = QA_HIDDEN as usize / 128;
const QA_SF_PITCH: usize = 4;
pub(super) const QA_WIDTH8_ROWS: usize = 8;
pub(super) const QA_WIDTH32_ROWS: usize = 32;
pub(super) const QA_STRIDED_INPUT_STRIDE: usize = 1792;

#[derive(Clone, Copy)]
struct Kernel {
    env: &'static str,
    name: &'static str,
    symbol: &'static CStr,
    cubin_sha256: &'static str,
    source_sha256: &'static str,
    cache_key: &'static str,
    threads: u32,
    shared_bytes: u32,
}

const EXPAND: Kernel = Kernel {
    env: "DS41F_R10_NATIVE_MHC_EXPAND_DIR",
    name: "native DeepInfer mHC expand",
    symbol: c"expand_to_mhc_fwd_cuda_kernel",
    cubin_sha256: "c7be95728a1bbd979c06ee48912874640ce44fe56ecf9c896020887829ea3bc3",
    source_sha256: "a4ba282d3f94230bf7251691b36f0049ca27164babc8d1942250b57e14647872",
    cache_key: "e3f8be7f35a8cf0260af94bcc6e322d46f08c93a11e974f845a2d9747d9a99c6",
    threads: 128,
    shared_bytes: 0,
};

const APPLY: Kernel = Kernel {
    env: "DS41F_R10_NATIVE_MHC_APPLY_DIR",
    name: "native DeepInfer mHC apply mix",
    symbol: c"mhc_pre_apply_mix_fwd_cuda_kernel",
    cubin_sha256: "17b4204aa64d78f9f2f7e0816f20d4a2b1c281317317cd589505c3f7ae4dc2bd",
    source_sha256: "3756abb4018d475fe4307105c69444fd68b953b2ea85c6d4078c771662272e28",
    cache_key: "fdf2e900028c8c5ab3ae564b5d19ae89830b13fd7b7a64da17e75d351f1d13c7",
    threads: 64,
    shared_bytes: 8192,
};

const POST: Kernel = Kernel {
    env: "DS41F_R10_NATIVE_MHC_POST_DIR",
    name: "native DeepInfer mHC post",
    symbol: c"mhc_post_fwd_cuda_kernel",
    cubin_sha256: "e9f0e3081b6eda6f922b8dea7f9f122393f8336c973865e2b5da5bb1ba024137",
    source_sha256: "2ac71b953676b8ac0a2f7afa1dd15422aaed0579f36946fda0a309221bfa0408",
    cache_key: "4329d32b9def212c6a27c336ab16bedb649a0361ce2028c6bdfbc254f0227080",
    threads: 128,
    shared_bytes: 20480,
};

const REDUCE: Kernel = Kernel {
    env: "DS41F_R10_NATIVE_MHC_REDUCE_DIR",
    name: "native DeepInfer mHC reduce partials",
    symbol: c"mhc_reduce_partials_and_rmsnorm_fwd_cuda_kernel",
    cubin_sha256: "440d02a4c0f7cd468446756ac6871621168d9f85f9327ebb5b01e1618dba902f",
    source_sha256: "cef81ebb346d4c69089e82ac95581bc304e391d77ba8a2b3415a781e3af4411b",
    cache_key: "29a0adab7e4051d6cea47e08e74ed2ca7b7d2e240d8d386c057b352f442eebe7",
    threads: 32,
    shared_bytes: 0,
};

const SPLIT: Kernel = Kernel {
    env: "DS41F_R10_NATIVE_MHC_SPLIT_DIR",
    name: "native DeepInfer mHC split mixes",
    symbol: c"mhc_pre_split_mixes_fwd_cuda_kernel",
    cubin_sha256: "eb08fb96d644629a822315f2d95ff56b6d1bf66f003a96d1399ea32f48c93d98",
    source_sha256: "b3b0b50958bf55c4ad51c645b372cf421eae79ba1208b2033c7a84437fe6fe70",
    cache_key: "a9fd208fc38f0b85189670eea15a893888157d8627da3a6e7e78e10293a82a72",
    threads: 128,
    shared_bytes: 0,
};

const SINKHORN: Kernel = Kernel {
    env: "DS41F_R10_NATIVE_MHC_SINKHORN_DIR",
    name: "native DeepInfer mHC Sinkhorn",
    symbol: c"mhc_sinkhorn_fwd_cuda_kernel",
    cubin_sha256: "aab611aab4cfc2b38f15f544c0c59bb1827234d239b148e7af81478311cfc64e",
    source_sha256: "4e9a7a5f05ff1c756be60ffe2704b9d9173c0040383bbe7be4f34e67b7742823",
    cache_key: "bb68b5256c80527612774347f6e98add5c9673609b06bd1dff1fe96f1ac226af",
    threads: 128,
    shared_bytes: 0,
};

const TAIL_NORM: Kernel = Kernel {
    env: "DS41F_R10_NATIVE_TAIL_NORM_DIR",
    name: "native DeepInfer tail RMSNorm",
    symbol: c"_norm_kernel",
    cubin_sha256: "7e37b3e19e000f5a7e491c14c4455955ff957c972da2e4c79df1e5f286f4e44a",
    source_sha256: "067cae6cb2e4177fc2ebd4bdc6fce7f99b0212a407880f6fc49b70ada2ee7379",
    cache_key: "16f427a395e3998811c8d6d0cc96afd797e62678a15dc9c7c91e2b81ded69c9e",
    threads: 128,
    shared_bytes: 512,
};

const ATTN_NORM: Kernel = Kernel {
    env: "DS41F_R10_NATIVE_ATTN_NORM_DIR",
    name: "native DeepInfer attention RMSNorm",
    symbol: c"_norm_kernel",
    cubin_sha256: "12b7c613dc9528d340ee8db6345c274355a41f21306a14ba0db205d7357fa66a",
    source_sha256: "3cf85c00f9b0f64148ac008c29dff99544f3400645b1b13f423b86c40431e0ac",
    cache_key: "3800378d008ea351d4aaf5903172364fe6c80818e8ca149148b1fd7c595f0371",
    threads: 128,
    shared_bytes: 512,
};

const QA_NORM: Kernel = Kernel {
    env: "DS41F_R10_NATIVE_QA_NORM_DIR",
    name: "native DeepInfer Q-a RMSNorm",
    symbol: c"_norm_kernel",
    cubin_sha256: "e46f1500d8d8c00c874a8c8527f6fe57a47482cbd91f65a419eea9d94509d9f4",
    source_sha256: "53ea1463bab963c571ad1ae633dcf307833c0cec5e49fb40834801c5523f31b8",
    cache_key: "ff0471c52a068ece21faa8d94097ffda40efbd58a285092d747f8aea9b4ddb15",
    threads: 32,
    shared_bytes: 0,
};

const QA_NORM_WIDTH8: Kernel = Kernel {
    env: "DS41F_R10_NATIVE_QA_NORM_WIDTH8_DIR",
    name: "native DeepInfer strided width-8 Q-a RMSNorm",
    symbol: c"_norm_kernel",
    cubin_sha256: "67fb70a3ddc8ea5ca781dc6e7405c3f1608d0ed4934e320fff67f962e1228724",
    source_sha256: "41c044894b55fa639d565f973d3917ba2ae1fa0891d0732502b85baa79a61b8e",
    cache_key: "776812cd36074f98cb9213d5558b15643d3dc18599eb6352a45a4be50842402e",
    threads: 32,
    shared_bytes: 0,
};

const QA_NORM_WIDTH32: Kernel = Kernel {
    env: "DS41F_R10_NATIVE_QA_NORM_WIDTH32_DIR",
    name: "native DeepInfer strided width-32 Q-a RMSNorm",
    ..QA_NORM_WIDTH8
};

const QA_NORM_ORIGINAL_STRIDED: Kernel = Kernel {
    env: "DS41F_R10_NATIVE_QA_NORM_STRIDED_DIR",
    name: "original DeepInfer 1792-pitch Q-a RMSNorm",
    ..QA_NORM_WIDTH8
};

pub(super) fn qa_norm_strided_rows(rows: usize) -> bool {
    matches!(rows, QA_WIDTH8_ROWS | QA_WIDTH32_ROWS)
}

struct NativeKernel {
    spec: Kernel,
    module: Module,
    function: Handle,
    host_enqueues: u64,
    capture_enqueues: u64,
    rows_enqueued: u64,
}

impl NativeKernel {
    fn load(spec: Kernel, geo: &Geo) -> Result<Option<Self>, String> {
        if std::env::var_os(spec.env).is_none() {
            return Ok(None);
        }
        if (geo.hidden, geo.m) != (HIDDEN as usize, MHC_MULT)
            || !cudamem::device_mode()
            || ds41f_shim::stream::legacy_build()
        {
            return Err(format!(
                "{} requires DSV41F device geometry and a model stream",
                spec.name
            ));
        }
        let module = Module::load(spec.env, spec.cubin_sha256)?;
        let function = module.function(spec.symbol)?;
        Ok(Some(Self {
            spec,
            module,
            function,
            host_enqueues: 0,
            capture_enqueues: 0,
            rows_enqueued: 0,
        }))
    }

    fn launch(
        &mut self,
        rows: i32,
        grid: [u32; 3],
        arguments: &mut [Handle],
    ) -> Result<(), String> {
        let stream = ds41f_shim::stream::current();
        if stream.is_null() || stream != cudamem::copy_stream() {
            return Err(format!(
                "{} requires the residual staging and model stream",
                self.spec.name
            ));
        }
        self.module.launch_grid(
            self.function,
            grid,
            self.spec.threads,
            self.spec.shared_bytes,
            arguments,
            self.spec.name,
        )?;
        self.host_enqueues += 1;
        self.capture_enqueues += u64::from(cudamem::capture_active());
        self.rows_enqueued += rows as u64;
        Ok(())
    }

    fn report(&self) -> Value {
        json!({
            "cubin_sha256": self.spec.cubin_sha256,
            "source_sha256": self.spec.source_sha256,
            "cache_key": self.spec.cache_key,
            "symbol": self.spec.symbol.to_str().expect("ASCII mHC kernel symbol"),
            "pdl": true,
            "host_enqueues": self.host_enqueues,
            "capture_enqueues": self.capture_enqueues,
            "rows_enqueued": self.rows_enqueued,
        })
    }
}

#[derive(Default)]
pub(super) struct NativeMhc {
    prestaged: bool,
    expand: Option<NativeKernel>,
    apply: Option<NativeKernel>,
    post: Option<NativeKernel>,
    reduce: Option<NativeKernel>,
    split: Option<NativeKernel>,
    sinkhorn: Option<NativeKernel>,
    tail_norm: Option<NativeKernel>,
    attn_norm: Option<NativeKernel>,
    qa_norm: Option<NativeKernel>,
    qa_norm_width8: Option<NativeKernel>,
    qa_norm_width32: Option<NativeKernel>,
    qa_norm_original_strided: Option<NativeKernel>,
}

impl NativeMhc {
    pub(super) fn qa_norm_requested() -> bool {
        std::env::var_os(QA_NORM.env).is_some()
    }

    pub(super) fn qa_norm_width8_requested() -> bool {
        std::env::var_os(QA_NORM_WIDTH8.env).is_some()
    }

    pub(super) fn qa_norm_width32_requested() -> bool {
        std::env::var_os(QA_NORM_WIDTH32.env).is_some()
    }

    pub(super) fn prestage(&mut self, geo: &Geo) -> Result<(), String> {
        if self.prestaged {
            return Ok(());
        }
        if (std::env::var_os(SPLIT.env).is_some() || std::env::var_os(SINKHORN.env).is_some())
            && super::mhc_fused()
        {
            return Err("Pinned mHC split and Sinkhorn require DS41F_MHC_FUSED=0".into());
        }
        if std::env::var_os(TAIL_NORM.env).is_some() && geo.eps != 1e-20_f32 {
            return Err("Pinned DeepInfer tail RMSNorm requires epsilon 1e-20".into());
        }
        if std::env::var_os(ATTN_NORM.env).is_some() && geo.eps != 1e-20_f32 {
            return Err("Pinned DeepInfer attention RMSNorm requires epsilon 1e-20".into());
        }
        let qa_width8 = Self::qa_norm_width8_requested();
        let qa_width32 = Self::qa_norm_width32_requested();
        let original_strided = std::env::var_os(QA_NORM_ORIGINAL_STRIDED.env).is_some();
        if qa_width8 && qa_width32 {
            return Err("Select one strided Q-a RMSNorm graph width per model".into());
        }
        if (Self::qa_norm_requested() || qa_width8 || qa_width32 || original_strided)
            && (geo.eps != 1e-20_f32
                || geo.q_lora != QA_HIDDEN as usize
                || !super::qb_row_layout_enabled()
                || !super::qkv_merge_enabled())
        {
            return Err("Pinned DeepInfer Q-a RMSNorm requires merged Q-a/KV and row-scale Q-b".into());
        }
        if (qa_width8 || qa_width32 || original_strided) && geo.q_a_kv_width() != QA_STRIDED_INPUT_STRIDE {
            return Err("Pinned strided Q-a RMSNorm requires a 1792-column merged projection".into());
        }
        *self = Self {
            prestaged: true,
            expand: NativeKernel::load(EXPAND, geo)?,
            apply: NativeKernel::load(APPLY, geo)?,
            post: NativeKernel::load(POST, geo)?,
            reduce: NativeKernel::load(REDUCE, geo)?,
            split: NativeKernel::load(SPLIT, geo)?,
            sinkhorn: NativeKernel::load(SINKHORN, geo)?,
            tail_norm: NativeKernel::load(TAIL_NORM, geo)?,
            attn_norm: NativeKernel::load(ATTN_NORM, geo)?,
            qa_norm: NativeKernel::load(QA_NORM, geo)?,
            qa_norm_width8: NativeKernel::load(QA_NORM_WIDTH8, geo)?,
            qa_norm_width32: NativeKernel::load(QA_NORM_WIDTH32, geo)?,
            qa_norm_original_strided: NativeKernel::load(QA_NORM_ORIGINAL_STRIDED, geo)?,
        };
        Ok(())
    }

    pub(super) fn expand(
        &mut self,
        rows: usize,
        input: &Buffer,
        out: &Buffer,
    ) -> Result<bool, String> {
        let Some(kernel) = &mut self.expand else {
            return Ok(false);
        };
        let (mut n, grid) = launch_geometry(rows)?;
        let input_span = device_span(input, &[n as i64, HIDDEN], dtype::BF16, 32)?;
        let output_span = device_span(out, &[n as i64, MULT, HIDDEN], dtype::BF16, 32)?;
        let mut output = output_address(output_span, &[&input_span])?;
        let mut input = input_span.start as Handle;
        kernel.launch(n, grid, &mut args![output, input, n])?;
        Ok(true)
    }

    pub(super) fn apply(
        &mut self,
        rows: usize,
        trunk: &Buffer,
        mix: &Buffer,
        out: &Buffer,
    ) -> Result<bool, String> {
        let Some(kernel) = &mut self.apply else {
            return Ok(false);
        };
        let (mut n, grid) = linear_geometry(rows, 5)?;
        let input_span = device_span(trunk, &[n as i64, MULT, HIDDEN], dtype::BF16, 16)?;
        let mix_span = device_span(mix, &[n as i64, MULT], dtype::F32, 4)?;
        let output_span = device_span(out, &[n as i64, HIDDEN], dtype::BF16, 16)?;
        let mut output = output_address(output_span, &[&input_span, &mix_span])?;
        let mut input = input_span.start as Handle;
        let mut mix = mix_span.start as Handle;
        kernel.launch(n, grid, &mut args![mix, output, input, n])?;
        Ok(true)
    }

    pub(super) fn post(
        &mut self,
        rows: usize,
        comb: &Buffer,
        trunk: &Buffer,
        post: &Buffer,
        input: &Buffer,
        out: &Buffer,
    ) -> Result<bool, String> {
        let Some(kernel) = &mut self.post else {
            return Ok(false);
        };
        let (mut n, grid) = linear_geometry(rows, 1)?;
        let trunk_shape = [n as i64, MULT, HIDDEN];
        let comb_span = device_span(comb, &[n as i64, MULT, MULT], dtype::F32, 32)?;
        let trunk_span = device_span(trunk, &trunk_shape, dtype::BF16, 16)?;
        let post_span = device_span(post, &[n as i64, MULT], dtype::F32, 4)?;
        let input_span = device_span(input, &[n as i64, HIDDEN], dtype::BF16, 16)?;
        let output_span = device_span(out, &trunk_shape, dtype::BF16, 16)?;
        let mut output = output_address(
            output_span,
            &[&comb_span, &trunk_span, &post_span, &input_span],
        )?;
        let mut comb = comb_span.start as Handle;
        let mut trunk = trunk_span.start as Handle;
        let mut post = post_span.start as Handle;
        let mut input = input_span.start as Handle;
        kernel.launch(n, grid, &mut args![comb, trunk, post, input, output, n])?;
        Ok(true)
    }

    pub(super) fn reduce(
        &mut self,
        rows: usize,
        mul_partials: &Buffer,
        sqrsum_partials: &Buffer,
        mul_out: &Buffer,
        sqrsum_out: &Buffer,
        mixes: &Buffer,
    ) -> Result<bool, String> {
        let Some(kernel) = &mut self.reduce else {
            return Ok(false);
        };
        let (mut n, grid) = linear_geometry(rows, 1)?;
        let r = n as i64;
        let mul_partials = device_span(mul_partials, &[SPLITS, r, 1, MIXES], dtype::F32, 4)?;
        let sqrsum_partials = device_span(sqrsum_partials, &[SPLITS, r, 1], dtype::F32, 4)?;
        let mul_out = device_span(mul_out, &[r, 1, MIXES], dtype::F32, 4)?;
        let sqrsum_out = device_span(sqrsum_out, &[r, 1], dtype::F32, 4)?;
        let mixes = device_span(mixes, &[r, MIXES], dtype::F32, 4)?;
        let mut out = output_address(
            mixes,
            &[&mul_partials, &sqrsum_partials, &mul_out, &sqrsum_out],
        )?;
        let mut mul = output_address(mul_out, &[&mul_partials, &sqrsum_partials, &sqrsum_out])?;
        let mut sqrsum = output_address(sqrsum_out, &[&mul_partials, &sqrsum_partials])?;
        let mut partial_mul = mul_partials.start as Handle;
        let mut partial_sqrsum = sqrsum_partials.start as Handle;
        kernel.launch(
            n,
            grid,
            &mut args![out, mul, partial_mul, sqrsum, partial_sqrsum, n],
        )?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn split(
        &mut self,
        rows: usize,
        mixes: &Buffer,
        base: &Buffer,
        scale: &Buffer,
        pre: &Buffer,
        post: &Buffer,
        comb: &Buffer,
    ) -> Result<bool, String> {
        let Some(kernel) = &mut self.split else {
            return Ok(false);
        };
        let (mut n, grid) = tiled_geometry(rows, 32)?;
        let r = n as i64;
        let mixes = device_span(mixes, &[r, MIXES], dtype::F32, 32)?;
        let base = device_span(base, &[MIXES], dtype::F32, 32)?;
        let scale = device_span(scale, &[3], dtype::F32, 4)?;
        let pre = device_span(pre, &[r, MULT], dtype::F32, 16)?;
        let post = device_span(post, &[r, MULT], dtype::F32, 16)?;
        let comb = device_span(comb, &[r, MULT * MULT], dtype::F32, 32)?;
        let mut comb_out = output_address(comb, &[&mixes, &base, &scale, &pre, &post])?;
        let mut pre_out = output_address(pre, &[&mixes, &base, &scale, &post])?;
        let mut post_out = output_address(post, &[&mixes, &base, &scale])?;
        let mut mixes = mixes.start as Handle;
        let mut base = base.start as Handle;
        let mut scale = scale.start as Handle;
        kernel.launch(
            n,
            grid,
            &mut args![comb_out, mixes, base, scale, post_out, pre_out, n],
        )?;
        Ok(true)
    }

    pub(super) fn sinkhorn(
        &mut self,
        rows: usize,
        comb: &Buffer,
        out: &Buffer,
    ) -> Result<bool, String> {
        let Some(kernel) = &mut self.sinkhorn else {
            return Ok(false);
        };
        let (mut n, grid) = tiled_geometry(rows, 8)?;
        // The split writes sixteen contiguous floats per token. The original
        // Sinkhorn kernel views the same bytes as a four by four matrix.
        let input = device_span(comb, &[n as i64, MULT * MULT], dtype::F32, 4)?;
        let output = device_span(out, &[n as i64, MULT, MULT], dtype::F32, 4)?;
        let mut out = output_address(output, &[&input])?;
        let mut comb = input.start as Handle;
        kernel.launch(n, grid, &mut args![comb, out, n])?;
        Ok(true)
    }

    pub(super) fn tail_norm(
        &mut self,
        rows: usize,
        x: &Buffer,
        weight: &Buffer,
        out: &Buffer,
    ) -> Result<bool, String> {
        let Some(kernel) = &mut self.tail_norm else {
            return Ok(false);
        };
        let (mut n, grid) = linear_geometry(rows, 1)?;
        let x_span = device_span(x, &[n as i64, HIDDEN], dtype::BF16, 16)?;
        let weight_span = device_span(weight, &[HIDDEN], dtype::BF16, 16)?;
        let out_span = device_span(out, &[1, n as i64, HIDDEN], dtype::BF16, 16)?;
        let mut batch = 1i32;
        let mut x_batch_stride = n
            .checked_mul(HIDDEN as i32)
            .ok_or("Pinned tail norm stride overflow")?;
        let mut y_batch_stride = x_batch_stride;
        let mut y = output_address(out_span, &[&x_span, &weight_span])?;
        let mut x = x_span.start as Handle;
        let mut w = weight_span.start as Handle;
        kernel.launch(
            n,
            grid,
            &mut args![w, x, y, batch, n, x_batch_stride, y_batch_stride],
        )?;
        Ok(true)
    }

    pub(super) fn attn_norm(
        &mut self,
        rows: usize,
        x: &Buffer,
        weight: &Buffer,
        roles: (&'static str, &'static str),
    ) -> Result<Option<FusedNorm>, String> {
        let Some(kernel) = &mut self.attn_norm else {
            return Ok(None);
        };
        let (mut n, grid) = linear_geometry(rows, 1)?;
        let (batch_stride, pitch) = attn_norm_layout(n)?;
        let shape = [n as i64, HIDDEN];
        let x_span = device_span(x, &shape, dtype::BF16, 16)?;
        let weight_span = device_span(weight, &[HIDDEN], dtype::BF16, 16)?;

        use crate::decbuf::{buffer, Fate};
        let matrix = [rows, HIDDEN as usize];
        let bf16 = buffer(roles.0, &matrix, dtype::BF16, Fate::Overwritten);
        let fp8 = buffer(roles.1, &matrix, dtype::FP8_E4M3, Fate::Overwritten);
        // The kernel writes only the active token rows of each word column.
        let sf_fate = if rows == pitch {
            Fate::Overwritten
        } else {
            Fate::Zeroed
        };
        let mut sf = buffer("s3.norm_sf_tma", &[SF_WORDS, pitch], dtype::I32, sf_fate);
        let bf16_span = device_span(&bf16, &shape, dtype::BF16, 16)?;
        let fp8_span = device_span(&fp8, &shape, dtype::FP8_E4M3, 16)?;
        let sf_span = device_span(&sf, &[SF_WORDS as i64, pitch as i64], dtype::I32, 16)?;
        let mut sf_ptr = output_address(sf_span, &[&x_span, &weight_span, &bf16_span, &fp8_span])?;
        let mut fp8_ptr = output_address(fp8_span, &[&x_span, &weight_span, &bf16_span])?;
        let mut bf16_ptr = output_address(bf16_span, &[&x_span, &weight_span])?;
        let mut w = weight_span.start as Handle;
        let mut x = x_span.start as Handle;
        let mut batch = 1i32;
        let mut x_stride = batch_stride;
        let mut bf16_stride = batch_stride;
        let mut fp8_stride = batch_stride;
        kernel.launch(
            n,
            grid,
            &mut args![
                sf_ptr,
                w,
                x,
                fp8_ptr,
                bf16_ptr,
                batch,
                n,
                x_stride,
                bf16_stride,
                fp8_stride
            ],
        )?;
        sf.tensor = sf.view(&[rows, SF_WORDS], &[1, pitch as i64]);
        sf.shape = vec![rows, SF_WORDS];
        Ok(Some(FusedNorm { bf16, fp8, sf }))
    }

    pub(super) fn qa_norm(&mut self, x: &Buffer, weight: &Buffer) -> Result<(Buffer, Buffer), String> {
        let kernel = self.qa_norm.as_mut().ok_or("Pinned DeepInfer Q-a RMSNorm was not prestaged")?;
        let shape = [1, QA_HIDDEN];
        let x_span = device_span(x, &shape, dtype::BF16, 16)?;
        let weight_span = device_span(weight, &[QA_HIDDEN], dtype::BF16, 16)?;
        let fp8 = super::proven_graph_output_with(
            "s8.norm_fp8",
            &[1, QA_HIDDEN as usize],
            dtype::FP8_E4M3,
            true,
        );
        let sf_shape = [QA_SF_WORDS, QA_SF_PITCH];
        let mut sf = crate::decbuf::buffer(
            "s8.norm_sf_tma",
            &sf_shape,
            dtype::I32,
            crate::decbuf::Fate::Zeroed,
        );
        let fp8_span = device_span(&fp8, &shape, dtype::FP8_E4M3, 16)?;
        let sf_span = device_span(&sf, &sf_shape.map(|d| d as i64), dtype::I32, 16)?;
        let mut sf_ptr = output_address(sf_span, &[&x_span, &weight_span, &fp8_span])?;
        let mut fp8_ptr = output_address(fp8_span, &[&x_span, &weight_span])?;
        let mut w = weight_span.start as Handle;
        let mut x = x_span.start as Handle;
        // Python's [1, M, K] view normalizes the input pitch to K at M=1.
        let mut batch = 1i32;
        let mut n = 1i32;
        let mut x_batch_stride = QA_HIDDEN as i32;
        let mut fp8_batch_stride = QA_HIDDEN as i32;
        kernel.launch(
            n,
            [1, 1, 1],
            &mut args![sf_ptr, w, x, fp8_ptr, batch, n, x_batch_stride, fp8_batch_stride],
        )?;
        sf.tensor = sf.view(&[1, QA_SF_WORDS], &[1, QA_SF_PITCH as i64]);
        sf.shape = vec![1, QA_SF_WORDS];
        Ok((fp8, sf))
    }

    pub(super) fn qa_norm_strided(
        &mut self,
        merged: &Buffer,
        weight: &Buffer,
        rows: usize,
    ) -> Result<(Buffer, Buffer), String> {
        let (kernel, fp8_role, scale_role) = match rows {
            QA_WIDTH8_ROWS => (&mut self.qa_norm_width8, "s8.width8_fp8", "s8.width8_sf"),
            QA_WIDTH32_ROWS => (&mut self.qa_norm_width32, "s8.width32_fp8", "s8.width32_sf"),
            _ => return Err("Pinned strided Q-a RMSNorm requires width 8 or 32".into()),
        };
        let kernel = kernel.as_mut().ok_or("Pinned strided Q-a RMSNorm was not prestaged")?;
        Self::launch_qa_norm_strided(
            kernel, merged, weight, rows, fp8_role, scale_role, rows == QA_WIDTH32_ROWS,
        )
    }

    pub(super) fn original_i32_sf_kernels_ready(&self) -> bool {
        self.attn_norm.is_some() && self.qa_norm.is_some() && self.qa_norm_original_strided.is_some()
    }

    pub(super) fn qa_norm_strided_original(
        &mut self, merged: &Buffer, weight: &Buffer, rows: usize,
    ) -> Result<(Buffer, Buffer), String> {
        let kernel = self.qa_norm_original_strided.as_mut().ok_or("Original 1792-pitch Q-a RMSNorm was not prestaged")?;
        Self::launch_qa_norm_strided(kernel, merged, weight, rows, "s8.original_fp8", "s8.original_sf", true)
    }

    fn launch_qa_norm_strided(
        kernel: &mut NativeKernel, merged: &Buffer, weight: &Buffer, rows: usize,
        fp8_role: &'static str, scale_role: &'static str, validate_stream: bool,
    ) -> Result<(Buffer, Buffer), String> {
        // 41c04489 embeds K=1280 and the input row stride 1792 only.
        // seqlen and both batch strides are scalar CUDA arguments. Its scale
        // columns are indexed with ceil(seqlen / 4) I32 words per column.
        let (pitch, x_stride, y_stride) = qa_norm_strided_layout(rows)?;
        if validate_stream {
            let stream = ds41f_shim::stream::current();
            let capture = cudamem::capture_active();
            if stream.is_null() || stream != cudamem::copy_stream()
                || capture != cudamem::torch_model_capture_active()
                || capture != cudamem::stream_is_capturing(stream)?
            {
                return Err("Strided Q-a RMSNorm requires the installed primary Torch stream".into());
            }
        }
        let hidden = QA_HIDDEN as usize;
        let input_span = device_span(
            merged, &[rows as i64, QA_STRIDED_INPUT_STRIDE as i64], dtype::BF16, 16,
        )?;
        let weight_span = device_span(weight, &[QA_HIDDEN], dtype::BF16, 16)?;
        let fp8 = super::proven_graph_output_with(fp8_role, &[rows, hidden], dtype::FP8_E4M3, true);
        let sf_shape = [QA_SF_WORDS, pitch];
        let mut sf = super::proven_graph_output_with(scale_role, &sf_shape, dtype::I32, rows == pitch);
        let fp8_span = device_span(&fp8, &[rows as i64, QA_HIDDEN], dtype::FP8_E4M3, 16)?;
        let sf_span = device_span(&sf, &sf_shape.map(|d| d as i64), dtype::I32, 16)?;
        let mut sf_ptr = output_address(sf_span, &[&input_span, &weight_span, &fp8_span])?;
        let mut fp8_ptr = output_address(fp8_span, &[&input_span, &weight_span])?;
        let mut w = weight_span.start as Handle;
        let mut x = input_span.start as Handle;
        let mut batch = 1i32;
        let mut n = rows as i32;
        let mut x_batch_stride = x_stride;
        let mut fp8_batch_stride = y_stride;
        kernel.launch(n, [rows as u32, 1, 1], &mut args![
            sf_ptr, w, x, fp8_ptr, batch, n, x_batch_stride, fp8_batch_stride
        ])?;
        sf.tensor = sf.view(&[rows, QA_SF_WORDS], &[1, pitch as i64]);
        sf.shape = vec![rows, QA_SF_WORDS];
        Ok((fp8, sf))
    }

    pub(super) fn qa_norm_strided_report(&self, width: usize) -> Option<Value> {
        let kernel = match width {
            QA_WIDTH8_ROWS => self.qa_norm_width8.as_ref(),
            QA_WIDTH32_ROWS => self.qa_norm_width32.as_ref(),
            _ => None,
        }?;
        let mut proof = kernel.report();
        proof["width"] = json!(width);
        proof["input_row_stride"] = json!(QA_STRIDED_INPUT_STRIDE);
        proof["q_a_copies_skipped_at_enqueue"] = json!(kernel.host_enqueues);
        if width == QA_WIDTH32_ROWS {
            proof["driver_verified_capture_enqueues"] = json!(kernel.capture_enqueues);
        }
        Some(proof)
    }

    pub(super) fn reports(&self) -> [(&'static str, Option<Value>); 12] {
        [
            (
                "native_mhc_expand",
                self.expand.as_ref().map(NativeKernel::report),
            ),
            (
                "native_mhc_apply",
                self.apply.as_ref().map(NativeKernel::report),
            ),
            (
                "native_mhc_post",
                self.post.as_ref().map(NativeKernel::report),
            ),
            (
                "native_mhc_reduce",
                self.reduce.as_ref().map(NativeKernel::report),
            ),
            (
                "native_mhc_split",
                self.split.as_ref().map(NativeKernel::report),
            ),
            (
                "native_mhc_sinkhorn",
                self.sinkhorn.as_ref().map(NativeKernel::report),
            ),
            (
                "native_tail_norm",
                self.tail_norm.as_ref().map(NativeKernel::report),
            ),
            (
                "native_attn_norm",
                self.attn_norm.as_ref().map(NativeKernel::report),
            ),
            ("native_qa_norm", self.qa_norm.as_ref().map(NativeKernel::report)),
            ("native_qa_norm_width8", self.qa_norm_strided_report(QA_WIDTH8_ROWS)),
            ("native_qa_norm_width32", self.qa_norm_strided_report(QA_WIDTH32_ROWS)),
            ("native_qa_norm_original_strided", self.qa_norm_original_strided.as_ref().map(NativeKernel::report)),
        ]
    }
}

fn launch_geometry(rows: usize) -> Result<(i32, [u32; 3]), String> {
    if !(1..=(i32::MAX as usize - 31)).contains(&rows) {
        return Err(
            "Pinned mHC expand requires a positive row count representable by its launch".into(),
        );
    }
    Ok((rows as i32, [(rows as u32).div_ceil(32), 40, 1]))
}

fn linear_geometry(rows: usize, blocks_per_row: i32) -> Result<(i32, [u32; 3]), String> {
    let n = i32::try_from(rows).map_err(|_| "Pinned mHC row count overflow")?;
    let blocks = n
        .checked_mul(blocks_per_row)
        .filter(|&n| n > 0)
        .ok_or("Invalid pinned mHC grid")?;
    Ok((n, [blocks as u32, 1, 1]))
}

#[test]
fn original_strided_qa_uses_the_pinned_dynamic_row_abi() {
    for rows in [2, 3, 4, 8, 16, 32, 128, 512, 1009, 1024] {
        let (pitch, x, y) = qa_norm_strided_layout(rows).unwrap();
        assert_eq!(pitch, (rows + 3) & !3);
        assert_eq!(x, (rows * 1792) as i32);
        assert_eq!(y, (rows * 1280) as i32);
    }
    for rows in [0, 1, 1025, usize::MAX] {
        assert!(qa_norm_strided_layout(rows).is_err());
    }
}

fn qa_norm_strided_layout(rows: usize) -> Result<(usize, i32, i32), String> {
    if !(2..=super::r11_prefill_capacity()).contains(&rows) {
        return Err("Original strided Q-a RMSNorm requires 2..=prefill-capacity merged rows".into());
    }
    Ok((rows.div_ceil(4) * 4, (rows * QA_STRIDED_INPUT_STRIDE) as i32,
        (rows * QA_HIDDEN as usize) as i32))
}

fn attn_norm_layout(rows: i32) -> Result<(i32, usize), String> {
    let batch_stride = rows
        .checked_mul(HIDDEN as i32)
        .filter(|&stride| stride > 0)
        .ok_or("Pinned attention RMSNorm batch stride overflow")?;
    Ok((batch_stride, (rows as usize).div_ceil(4) * 4))
}

fn tiled_geometry(rows: usize, tile: u32) -> Result<(i32, [u32; 3]), String> {
    let n = i32::try_from(rows).map_err(|_| "Pinned mHC row count overflow")?;
    if n == 0 || n.checked_add(tile as i32 - 1).is_none() {
        return Err("Invalid pinned mHC grid".into());
    }
    Ok((n, [(n as u32).div_ceil(tile), 1, 1]))
}

fn output_address(output: Range<usize>, inputs: &[&Range<usize>]) -> Result<Handle, String> {
    if inputs
        .iter()
        .any(|input| input.start < output.end && output.start < input.end)
    {
        return Err("Pinned mHC inputs and output must not overlap".into());
    }
    Ok(output.start as Handle)
}

fn device_span(
    buffer: &Buffer,
    shape: &[i64],
    dtype: i32,
    alignment: usize,
) -> Result<Range<usize>, String> {
    if !buffer.is_device() {
        return Err("Pinned mHC requires device buffers".into());
    }
    // SAFETY: the caller owns the descriptor and backing buffer for the launch.
    let tensor = unsafe { &*buffer.ptr() };
    dense_span(tensor, shape, buffer.bytes_len(), dtype, alignment)
}

fn dense_span(
    tensor: &Tensor,
    shape: &[i64],
    bytes: usize,
    dtype: i32,
    alignment: usize,
) -> Result<Range<usize>, String> {
    let mut stride = 1;
    for (dim, actual) in shape.iter().zip(&tensor.stride).rev() {
        if *actual != stride {
            return Err("Pinned mHC requires contiguous operands".into());
        }
        stride *= dim;
    }
    let start = tensor.data.addr();
    let item_bytes = match dtype {
        dtype::BF16 => 2,
        dtype::FP8_E4M3 => 1,
        dtype::F32 | dtype::I32 => 4,
        _ => return Err("Unsupported pinned kernel descriptor dtype".into()),
    };
    let len = stride as usize * item_bytes;
    if tensor.ndim != shape.len() as i32
        || &tensor.shape[..shape.len()] != shape
        || tensor.dtype != dtype
        || start == 0
        || start % alignment != 0
        || bytes < len
    {
        return Err(format!(
            "Pinned mHC requires an aligned device tensor with shape {shape:?} and dtype {dtype}"
        ));
    }
    let end = start
        .checked_add(len)
        .ok_or("Pinned mHC tensor address overflow")?;
    Ok(start..end)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_original_grid_for_decode_and_prefill_rows() {
        assert_eq!(launch_geometry(1).unwrap(), (1, [1, 40, 1]));
        assert_eq!(launch_geometry(16).unwrap(), (16, [1, 40, 1]));
        assert_eq!(launch_geometry(32).unwrap(), (32, [1, 40, 1]));
        assert_eq!(launch_geometry(33).unwrap(), (33, [2, 40, 1]));
        assert_eq!(launch_geometry(1024).unwrap(), (1024, [32, 40, 1]));
        assert!(launch_geometry(0).is_err());
        assert!(launch_geometry(i32::MAX as usize).is_err());
    }

    #[test]
    fn matches_original_apply_and_post_launch() {
        assert_eq!(linear_geometry(1024, 5).unwrap(), (1024, [5120, 1, 1]));
        assert_eq!(linear_geometry(1, 1).unwrap(), (1, [1, 1, 1]));
        assert_eq!((APPLY.threads, APPLY.shared_bytes), (64, 8192));
        assert_eq!((POST.threads, POST.shared_bytes), (128, 20480));
        assert!(linear_geometry(0, 1).is_err());
        assert!(linear_geometry(i32::MAX as usize, 5).is_err());
        assert!(output_address(16..64, &[&(8..32)]).is_err());
        assert_eq!(output_address(32..64, &[&(8..32)]).unwrap(), 32 as Handle);
    }

    #[test]
    fn matches_original_reduce_mix_and_norm_launches() {
        assert_eq!(linear_geometry(32, 1).unwrap(), (32, [32, 1, 1]));
        assert_eq!(tiled_geometry(32, 32).unwrap(), (32, [1, 1, 1]));
        assert_eq!(tiled_geometry(33, 32).unwrap(), (33, [2, 1, 1]));
        assert_eq!(tiled_geometry(33, 8).unwrap(), (33, [5, 1, 1]));
        assert!(tiled_geometry(0, 8).is_err());
        assert!(tiled_geometry(i32::MAX as usize, 32).is_err());
        assert_eq!((REDUCE.threads, REDUCE.shared_bytes), (32, 0));
        assert_eq!((SPLIT.threads, SPLIT.shared_bytes), (128, 0));
        assert_eq!((SINKHORN.threads, SINKHORN.shared_bytes), (128, 0));
        assert_eq!((TAIL_NORM.threads, TAIL_NORM.shared_bytes), (128, 512));
    }

    #[test]
    fn matches_attention_norm_batch_strides_and_padded_scale_span() {
        for (rows, pitch, bytes) in [
            (1, 4, 640),
            (8, 8, 1280),
            (16, 16, 2560),
            (32, 32, 5120),
            (1024, 1024, 163840),
        ] {
            assert_eq!(attn_norm_layout(rows).unwrap(), (rows * 5120, pitch));
            let shape = [40, pitch as i64];
            let descriptor = Tensor::contiguous(32 as Handle, &shape, dtype::I32);
            assert_eq!(
                dense_span(&descriptor, &shape, bytes, dtype::I32, 16).unwrap(),
                32..32 + bytes
            );
        }
        assert!(attn_norm_layout(0).is_err());
        assert!(attn_norm_layout(i32::MAX).is_err());
        assert_eq!((ATTN_NORM.threads, ATTN_NORM.shared_bytes), (128, 512));
    }

    #[test]
    fn matches_width_one_q_a_norm_packed_scale_span() {
        assert_eq!((QA_NORM.threads, QA_NORM.shared_bytes), (32, 0));
        let shape = [QA_SF_WORDS as i64, QA_SF_PITCH as i64];
        let descriptor = Tensor::contiguous(32 as Handle, &shape, dtype::I32);
        let bytes = QA_SF_WORDS * QA_SF_PITCH * 4;
        assert_eq!(
            dense_span(&descriptor, &shape, bytes, dtype::I32, 16).unwrap(),
            32..32 + bytes
        );
        let dense = Tensor::contiguous(32 as Handle, &[1, QA_HIDDEN], dtype::BF16);
        let mut wrong = dense;
        wrong.stride[0] = 1792;
        let bytes = QA_HIDDEN as usize * 2;
        assert!(dense_span(&dense, &[1, QA_HIDDEN], bytes, dtype::BF16, 16).is_ok());
        assert!(dense_span(&wrong, &[1, QA_HIDDEN], bytes, dtype::BF16, 16).is_err());
    }

    #[test]
    fn checks_strided_q_a_norm_input_and_output_spans() {
        for (rows, expected_scale_bytes) in [(QA_WIDTH8_ROWS, 320), (QA_WIDTH32_ROWS, 1280)] {
            assert!(qa_norm_strided_rows(rows));
            let merged = [rows as i64, QA_STRIDED_INPUT_STRIDE as i64];
            let merged_bytes = merged.iter().product::<i64>() as usize * 2;
            let source = Tensor::contiguous(32 as Handle, &merged, dtype::BF16);
            assert_eq!(dense_span(&source, &merged, merged_bytes, dtype::BF16, 16).unwrap(),
                       32..32 + merged_bytes);
            let contiguous_q_a = Tensor::contiguous(32 as Handle, &[rows as i64, QA_HIDDEN], dtype::BF16);
            assert!(dense_span(&contiguous_q_a, &merged, merged_bytes, dtype::BF16, 16).is_err());
            assert!(dense_span(&source, &merged, merged_bytes - 1, dtype::BF16, 16).is_err());
            let scales = [QA_SF_WORDS as i64, rows as i64];
            let scale_bytes = scales.iter().product::<i64>() as usize * 4;
            assert_eq!(scale_bytes, expected_scale_bytes);
            let descriptor = Tensor::contiguous(64 as Handle, &scales, dtype::I32);
            assert_eq!(dense_span(&descriptor, &scales, scale_bytes, dtype::I32, 16).unwrap(),
                       64..64 + expected_scale_bytes);
        }
        assert!(!qa_norm_strided_rows(1));
        assert!(!qa_norm_strided_rows(31));
        assert_eq!((QA_NORM_WIDTH32.threads, QA_NORM_WIDTH32.shared_bytes), (32, 0));
        assert_eq!(QA_NORM_WIDTH32.cubin_sha256, QA_NORM_WIDTH8.cubin_sha256);
    }

    #[test]
    fn checks_device_descriptor_contract() {
        let shape = [2, MULT, HIDDEN];
        let bytes = shape.iter().product::<i64>() as usize * 2;
        let mut tensor = Tensor::contiguous(32 as Handle, &shape, dtype::BF16);
        assert_eq!(
            dense_span(&tensor, &shape, bytes, dtype::BF16, 32).unwrap(),
            32..32 + bytes
        );
        assert!(dense_span(&tensor, &shape, bytes - 1, dtype::BF16, 32).is_err());
        assert!(dense_span(&tensor, &[2, HIDDEN], bytes, dtype::BF16, 32).is_err());
        tensor.stride[0] += 1;
        assert!(dense_span(&tensor, &shape, bytes, dtype::BF16, 32).is_err());
        tensor.stride[0] -= 1;
        tensor.data = 16 as Handle;
        assert!(dense_span(&tensor, &shape, bytes, dtype::BF16, 32).is_err());
        tensor.data = 32 as Handle;
        tensor.dtype = dtype::F32;
        assert!(dense_span(&tensor, &shape, bytes, dtype::BF16, 32).is_err());
    }
}
