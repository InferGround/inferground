//! Image geometry planning: how one picture becomes a token grid
//! (any-resolution vision encoders with a patch grid, a downsampling merge and
//! a newline token per row; parameters come from the model profile).
//!
//! Moved from `models/dsv41f/b200x8/ds41f-model/src/vision_geom.rs` (2026-11-18)
//! without changing a formula; only the parameter source changed (a JSON
//! object instead of the checkpoint's vision config).
//!
//! Port of the pure host logic of DeepInfer `774ce244`:
//! `deepinfer/ve/processor/image_processor.py` (the resize target, the patch
//! grid and the per-image patch metadata) and the two batch prefix tables of
//! `deepinfer/ve/prepare_tensor_input_vl.py`. Every formula carries its
//! upstream `path:line`. The ways a port typically goes wrong (rounding where
//! upstream truncates or takes `ceil`, a dropped term of the solver, a token
//! count without the newline padding) are encoded as negative tests at the
//! bottom of this file, and a capture of the upstream processor itself pins
//! the token expansion.
//!
//! Scope: this module *decides geometry*. It never decodes, resamples or
//! normalises pixels - decode and resize happen before this module, and what
//! crosses to the vision tower is the raw image bytes (`images_raw`) plus the
//! geometry decided here. [`pad_canvas`] exists to
//! verify the producer's bytes and to give the patch stage a host oracle for
//! the centring of `rgb_pad_to_patches`; it is not on the runtime hot path.
//!
//! Arithmetic discipline: upstream mixes Python `int` and `float` (f64). The
//! integer steps are reproduced with integer ops where they are exactly
//! equivalent (`ceil(a / b) == (a + b - 1) / b` for positive `a`, `b`), and the
//! three genuinely floating steps (`min_pixels` upscale, `solve_resize_ratio`)
//! are reproduced in `f64`, including Python's truncation semantics of `int()`
//! and `math.floor()`.


// ---------------------------------------------------------------------------
// mm_token_type values (deepinfer/multimodal_tokens.py:35-41)
// ---------------------------------------------------------------------------

/// `TokenType.IMAGE` (`multimodal_tokens.py:37`).
pub const TOKEN_TYPE_IMAGE: i32 = 2;
/// `TokenType.IMAGE_START` (`multimodal_tokens.py:38`).
pub const TOKEN_TYPE_IMAGE_START: i32 = 3;
/// `TokenType.IMAGE_END` (`multimodal_tokens.py:39`).
pub const TOKEN_TYPE_IMAGE_END: i32 = 4;
/// `TokenType.IMAGE_NEW_LINE` (`multimodal_tokens.py:40`).
pub const TOKEN_TYPE_IMAGE_NEW_LINE: i32 = 5;

// ---------------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------------

/// The five processor constants `compute_image_layout` consumes.
///
/// Four of them come from the checkpoint's `vision_config`; `max_wh_ratio` is a
/// *processor* field that `config.json` does not carry, so it is `None` for the
/// shipped processor - which makes the clamp branch of `compute_image_layout`
/// dead code there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeometryParams {
    /// `vision_config.patch_size` = 14.
    pub patch_size: usize,
    /// `vision_config.downsample_ratio` = 3.
    pub downsample_ratio: usize,
    /// `vision_config.max_image_tokens` = 1024.
    pub max_n_token: usize,
    /// `vision_config.min_pixels` = 295936.
    pub min_pixels: usize,
    /// Processor-side aspect clamp; `None` for `rl_mm_processor_20260707`.
    pub max_wh_ratio: Option<usize>,
}

impl GeometryParams {
    /// Reads the planner constants from the model profile's vision parameters
    /// (`ModelProfile.vision.params`): `patch_size`, `downsample_ratio`,
    /// `max_image_tokens`, `min_pixels` and the optional `max_wh_ratio`.
    pub fn from_json(params: &serde_json::Value) -> Result<Self, String> {
        let field = |name: &str| {
            params
                .get(name)
                .and_then(serde_json::Value::as_u64)
                .and_then(|value| usize::try_from(value).ok())
                .ok_or_else(|| format!("vision params: `{name}` must be a non-negative integer"))
        };
        let max_wh_ratio = match params.get("max_wh_ratio") {
            None | Some(serde_json::Value::Null) => None,
            Some(_) => Some(field("max_wh_ratio")?),
        };
        let out = Self {
            patch_size: field("patch_size")?,
            downsample_ratio: field("downsample_ratio")?,
            max_n_token: field("max_image_tokens")?,
            min_pixels: field("min_pixels")?,
            max_wh_ratio,
        };
        if out.patch_size == 0 || out.downsample_ratio == 0 || out.max_n_token < 3 {
            return Err("vision params: patch_size and downsample_ratio must be positive, max_image_tokens >= 3".into());
        }
        Ok(out)
    }

    /// Upstream hard-codes the equivalent of these checks by construction
    /// (`vision_config` is 14 / 3 / 1024); a zero divisor would panic in Rust
    /// with a much worse message, so fail loudly and early instead.
    fn check(&self) {
        assert!(self.patch_size > 0, "patch_size must be positive");
        assert!(
            self.downsample_ratio > 0,
            "downsample_ratio must be positive"
        );
        assert!(
            self.max_n_token >= 3,
            "max_n_token must be >= 3 (the budget in solve_resize_ratio is max_n_token - 2)"
        );
    }
}

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------

/// Upstream `ImageLayout`, field for field (`image_processor.py:66-73`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageLayout {
    pub n_llm_h: usize,
    pub n_llm_w: usize,
    pub best_width: usize,
    pub best_height: usize,
    pub n_vit_w: usize,
    pub n_vit_h: usize,
    pub num_tokens: usize,
}

/// The patch-stage view of a layout: the resize target, the ViT patch grid and
/// the newline padding that closes every LLM row.
///
/// `width`/`height` are the *patch-aligned target* (`best_width`/`best_height`,
/// multiples of `patch_size`), not the size of the bytes the producer delivers:
/// `ImageOps.contain` resizes to the largest aspect-preserving size within the
/// target (up or down), which can be a few pixels short of it in one dimension
/// (see [`ImageLayout::contained_size`]); the device pads the rest.
///
/// `newline_padding` = `n_llm_h`: each LLM row is closed by one
/// `IMAGE_NEW_LINE` token, so the image span carries `n_llm_h` of them and
/// `num_tokens = n_llm_h * n_llm_w + newline_padding + 2` (start + end),
/// which is upstream `expanded_image_token_len` (`image_processor.py:78`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PatchGrid {
    pub width: usize,
    pub height: usize,
    pub patches_w: usize,
    pub patches_h: usize,
    pub newline_padding: usize,
}

impl ImageLayout {
    /// `n_vit_w * n_vit_h`: patches the ViT sees for this image
    /// (`images_spatial_crop = [n_vit_w, n_vit_h]`, `image_processor.py:224`).
    pub fn patches(&self) -> usize {
        self.n_vit_w * self.n_vit_h
    }

    /// `n_llm_w * n_llm_h`: rows the aligner emits after `r`-fold downsampling
    /// (`downsampled_seqlens`, `image_processor.py:84`).
    pub fn downsampled(&self) -> usize {
        self.n_llm_w * self.n_llm_h
    }

    /// The `(width, height)` a stretch resize would target (`_prepare_image`
    /// `image_processor.py:273`).
    pub fn resize_target(&self) -> (usize, usize) {
        (self.best_width, self.best_height)
    }

    /// The five numbers the patch stage needs.
    pub fn patch_grid(&self) -> PatchGrid {
        PatchGrid {
            width: self.best_width,
            height: self.best_height,
            patches_w: self.n_vit_w,
            patches_h: self.n_vit_h,
            newline_padding: self.n_llm_h,
        }
    }

    /// The size of the bytes the producer delivers for an image of
    /// `src_w x src_h`: `ImageOps.contain(image, (best_width, best_height))`
    /// (`image_processor.py:275`), or the plain stretch to the target when
    /// Pillow raises because a side rounds to zero (`:276-279`).
    ///
    /// Pillow 11.3.0 (the pin) implements `contain` as a resize to the largest
    /// aspect-preserving size within the target, in both directions; it does
    /// *not* go through `thumbnail` and does upscale. Measured on the pin
    /// (2026-11-18): 64x48 -> target 630x476 gives 630x472, 640x480 -> 644x490
    /// gives 644x483. An earlier note here inferred "contain only shrinks" from
    /// Pillow 7.0.0; that is wrong for the pin.
    pub fn contained_size(&self, src_w: usize, src_h: usize) -> (usize, usize) {
        let target = (self.best_width, self.best_height);
        let to_u32 = |v: usize| u32::try_from(v).unwrap_or(u32::MAX);
        crate::contain_size((to_u32(src_w), to_u32(src_h)), (to_u32(target.0), to_u32(target.1)))
            .map_or(target, |(w, h)| (w as usize, h as usize))
    }

    /// Whether the producer hands over the decoded pixels unchanged: Pillow
    /// returns a copy without resampling only when the contained size equals
    /// the source size.
    pub fn contain_is_noop(&self, src_w: usize, src_h: usize) -> bool {
        self.contained_size(src_w, src_h) == (src_w, src_h)
    }
}

// ---------------------------------------------------------------------------
// Pure formulas
// ---------------------------------------------------------------------------

/// `math.ceil(a / b)` for positive integers, exactly: `(a + b - 1) / b`.
///
/// Upstream writes `math.ceil(n_vit_h / downsample_ratio)` etc.; for positive
/// Python ints `/` is exact for values below 2^53, so the integer identity is
/// the same function.
fn ceil_div(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

/// Image span length: `IMAGE_START` + per row (`n_llm_w` IMAGE + 1 NEW_LINE) +
/// `IMAGE_END` (`image_processor.py:78`, asserted at `:236`).
pub fn expanded_image_token_len(n_llm_h: usize, n_llm_w: usize) -> usize {
    n_llm_h * (n_llm_w + 1) + 2
}

/// Downsampled patch count of one image, both dimensions rounded up
/// (`image_processor.py:84`, mirrored in `image_embed_ops.py:520-522`).
pub fn downsampled_seqlens(n_vit_w: usize, n_vit_h: usize, downsample_ratio: usize) -> usize {
    ceil_div(n_vit_w, downsample_ratio) * ceil_div(n_vit_h, downsample_ratio)
}

/// Patch-aligned pixel size -> complete geometry (`image_processor.py:87-92`).
pub fn layout_from_pixels(
    best_width: usize,
    best_height: usize,
    patch_size: usize,
    downsample_ratio: usize,
) -> ImageLayout {
    // :89  n_vit_h, n_vit_w = best_height // patch_size, best_width // patch_size
    let n_vit_h = best_height / patch_size;
    let n_vit_w = best_width / patch_size;
    // :90-91  n_llm_* = math.ceil(n_vit_* / downsample_ratio)
    let n_llm_h = ceil_div(n_vit_h, downsample_ratio);
    let n_llm_w = ceil_div(n_vit_w, downsample_ratio);
    ImageLayout {
        n_llm_h,
        n_llm_w,
        best_width,
        best_height,
        n_vit_w,
        n_vit_h,
        // :92
        num_tokens: expanded_image_token_len(n_llm_h, n_llm_w),
    }
}

/// Fit an image into the `max_n_token` budget by solving
/// `n_llm_h * (n_llm_w + 1) = max_n_token - 2` for the aspect ratio
/// (`image_processor.py:95-127`).
///
/// This is the only place where the result can be *smaller* than the image's
/// patch-aligned size, and the only place that can produce a non-positive
/// number of patches if the budget is tiny; the branches below pin every
/// degenerate case upstream handles.
pub fn solve_resize_ratio(height: usize, width: usize, params: &GeometryParams) -> ImageLayout {
    params.check();
    assert!(width > 0 && height > 0, "solve_resize_ratio needs a non-empty image");
    let patch_size = params.patch_size;
    let r = params.downsample_ratio;
    let budget = (params.max_n_token - 2) as f64;

    // :102  r = height / width
    let aspect = height as f64 / width as f64;
    // :104  max_w_float = sqrt((max_n_token - 2) / r + 0.25) - 0.5
    //       (the + 0.25 is the discriminant of h * (w + 1) = budget; dropping it
    //        leaves max_w one patch column short, see the negative test)
    let max_w_float = (budget / aspect + 0.25).sqrt() - 0.5;
    // :105
    let max_h_float = max_w_float * aspect;

    let (best_width, best_height) = if max_w_float < 1.0 {
        // :107-112  a single LLM column is already over budget on width
        let max_w = 1usize;
        let max_h = (params.max_n_token - 2) / (max_w + 1);
        (max_w * patch_size * r, max_h * patch_size * r)
    } else if max_h_float < 1.0 {
        // :113-118  a single LLM row is already over budget on height
        let max_h = 1usize;
        let max_w = ((params.max_n_token - 2) / max_h) - 1;
        (max_w * patch_size * r, max_h * patch_size * r)
    } else {
        // :119-125  max_w/max_h = floor of the real-valued solution, then scale
        // the source by the binding (smaller) ratio and floor to whole patches.
        let max_w = max_w_float.floor() as usize;
        let max_h = max_h_float.floor() as usize;
        // :123  beta = min(max_w * p * r / width, max_h * p * r / height)
        let beta = (max_w * patch_size * r) as f64 / width as f64;
        let beta_h = (max_h * patch_size * r) as f64 / height as f64;
        let beta = beta.min(beta_h);
        // :124-125  best_* = floor(src * beta / p) * p
        let best_width = (width as f64 * beta / patch_size as f64).floor() as usize * patch_size;
        let best_height = (height as f64 * beta / patch_size as f64).floor() as usize * patch_size;
        (best_width, best_height)
    };

    // :127
    layout_from_pixels(best_width, best_height, patch_size, r)
}

/// Return the patch-aligned layout, replacing it with [`solve_resize_ratio`]
/// only when it does not fit the token budget (`image_processor.py:131-152`).
pub fn safe_resize(
    height: usize,
    width: usize,
    best_height: usize,
    best_width: usize,
    params: &GeometryParams,
) -> ImageLayout {
    params.check();
    // :140
    let layout = layout_from_pixels(best_width, best_height, params.patch_size, params.downsample_ratio);
    // :142-149
    let layout = if layout.num_tokens > params.max_n_token {
        solve_resize_ratio(height, width, params)
    } else {
        layout
    };
    // :150  upstream asserts the invariant unconditionally; a violation means the
    // solver is wrong, so keep it loud instead of emitting a broken layout.
    assert!(
        layout.num_tokens <= params.max_n_token,
        "layout exceeds max_n_token: {} > {} (width={width}, height={height})",
        layout.num_tokens,
        params.max_n_token
    );
    layout
}

/// The planning entry point: source size -> patch-aligned layout
/// (`image_processor.py:155-188`).
///
/// Steps, in upstream order:
/// 1. clamp the width to `height * max_wh_ratio` if configured (`:166-167`);
/// 2. if the image is below `min_pixels`, scale both dimensions up by
///    `sqrt(min_pixels / pixels)` and *truncate* (`:169-173`);
/// 3. round both dimensions *up* to whole patches (`:178-179`);
/// 4. hand over to [`safe_resize`] for the `max_n_token` fallback (`:180-188`).
pub fn compute_image_layout(width: usize, height: usize, params: &GeometryParams) -> ImageLayout {
    params.check();
    assert!(width > 0 && height > 0, "image dimensions must be positive");
    let patch_size = params.patch_size;
    let mut width = width;
    let mut height = height;

    // :166-167
    if let Some(max_wh_ratio) = params.max_wh_ratio {
        if width > height * max_wh_ratio {
            width = height * max_wh_ratio;
        }
    }

    // :169-173  upscale to min_pixels, preserving aspect; int() truncates
    let current_pixels = width * height;
    if current_pixels < params.min_pixels && current_pixels > 0 {
        let ratio = (params.min_pixels as f64 / current_pixels as f64).sqrt();
        width = (width as f64 * ratio) as usize;
        height = (height as f64 * ratio) as usize;
    }

    // :178-179  best_* = math.ceil(dim / patch_size) * patch_size
    let best_width = ceil_div(width, patch_size) * patch_size;
    let best_height = ceil_div(height, patch_size) * patch_size;

    // :180-188
    safe_resize(height, width, best_height, best_width, params)
}

// ---------------------------------------------------------------------------
// Patch-stage metadata derived from a layout
// ---------------------------------------------------------------------------

/// `images_spatial_crop` row for one image: `[n_vit_w, n_vit_h]`
/// (`image_processor.py:224`).
pub fn spatial_crop(layout: &ImageLayout) -> [i64; 2] {
    [layout.n_vit_w as i64, layout.n_vit_h as i64]
}

/// `images_global_attn_pos_id` in scanline order
/// (`image_processor.py:227-229`): for each patch row `h`, for each column `w`,
/// the pair `(h, w)`.
pub fn attn_pos_id(layout: &ImageLayout) -> Vec<[i32; 2]> {
    let mut ids = Vec::with_capacity(layout.patches());
    for h in 0..layout.n_vit_h {
        for w in 0..layout.n_vit_w {
            ids.push([h as i32, w as i32]);
        }
    }
    ids
}

/// `mm_token_type` for one image (`image_processor.py:232-235`):
/// `[START] + ([IMAGE] * n_llm_w + [NEW_LINE]) * n_llm_h + [END]`.
pub fn mm_token_type(layout: &ImageLayout) -> Vec<i32> {
    let mut types = Vec::with_capacity(layout.num_tokens);
    types.push(TOKEN_TYPE_IMAGE_START);
    for _ in 0..layout.n_llm_h {
        types.resize(types.len() + layout.n_llm_w, TOKEN_TYPE_IMAGE);
        types.push(TOKEN_TYPE_IMAGE_NEW_LINE);
    }
    types.push(TOKEN_TYPE_IMAGE_END);
    types
}

// ---------------------------------------------------------------------------
// rgb_pad_to_patches geometry: centring and the pad colour
// ---------------------------------------------------------------------------

/// `round((gap) * 0.5)` with Python `round()`, i.e. round-half-to-even.
///
/// `gap = grid - real` is an integer, so the only tie is `gap` odd. Both the
/// PyTorch reference (`image_embed_ops.py:468-469`) and the CUDA kernel
/// (`cuda/image_embed_ops.py:125-132`: `gap // 2`, plus one iff `gap` is odd
/// *and* `gap // 2` is odd) implement banker's rounding, so this is pinned by
/// the source rather than inferred. Half-up would differ on every odd gap whose
/// half is odd (1 -> 1 instead of 0, 5 -> 3 instead of 2, 545 -> 273 instead of
/// 272).
pub fn centred_offset(gap: usize) -> usize {
    let half = gap / 2;
    if gap % 2 == 1 && half % 2 == 1 {
        half + 1
    } else {
        half
    }
}

/// `pad_color = clamp(int(mean * 255), 0, 255)` with `int()` **truncating**
/// (`deepseek_vl.py:260`; the comment there says so explicitly).
///
/// For the shipped processor `mean = 0.5`, so `0.5 * 255 = 127.5` truncates to
/// **127**. Rounding to 128 instead shifts every pad pixel by one byte, an
/// error that later looks like a ViT precision problem rather than a
/// preprocessing one.
pub fn pad_color(mean: f64) -> u8 {
    let scaled = (mean * 255.0) as i64; // Rust `as` truncates toward zero, like int()
    scaled.clamp(0, 255) as u8
}

/// `(byte / 255 - mean) / std` in fp32: the kernel's per-pixel expression
/// (`cuda/image_embed_ops.py:150` for pad, `:174-176` for real pixels) and the
/// host lookup table's expression (`image_embed_ops.py:452`).
///
/// With `mean = std = 0.5` the pad value is `127/255 - 0.5) / 0.5 =
/// -0.0039215684`, *not* zero.
pub fn normalized_pixel(byte: u8, mean: f64, std: f64) -> f32 {
    ((byte as f32 / 255.0) - mean as f32) / std as f32
}

/// One image's centred canvas: grid-sized HWC RGB uint8 with the real image
/// pasted at `(left, top)` and everything else filled with the pad colour
/// (`image_embed_ops.py:465-470`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatchCanvas {
    pub width: usize,
    pub height: usize,
    pub left: usize,
    pub top: usize,
    /// Tightly packed HWC RGB, `height * width * 3` bytes.
    pub pixels: Vec<u8>,
}

/// Host oracle for the geometry half of `rgb_pad_to_patches`: pastes `image`
/// (tightly packed HWC RGB, `real_w * real_h * 3` bytes) centred into the
/// `n_vit_w * patch_size` by `n_vit_h * patch_size` grid, pad-filling the border.
///
/// Used by the tests below to prove that the pad colour reaches the padded
/// pixels and that the centring uses banker's rounding; the real path fills the
/// canvas on the GPU with the same offsets.
pub fn pad_canvas(
    image: &[u8],
    real_w: usize,
    real_h: usize,
    n_vit_w: usize,
    n_vit_h: usize,
    patch_size: usize,
    pad_color: u8,
) -> PatchCanvas {
    assert_eq!(
        image.len(),
        real_w * real_h * 3,
        "image must be tightly packed HWC RGB"
    );
    let width = n_vit_w * patch_size;
    let height = n_vit_h * patch_size;
    assert!(
        real_w <= width && real_h <= height,
        "real size {real_w}x{real_h} must fit the grid {width}x{height}"
    );
    // image_embed_ops.py:468-469
    let left = centred_offset(width - real_w);
    let top = centred_offset(height - real_h);
    let mut pixels = vec![pad_color; width * height * 3];
    for row in 0..real_h {
        let src = row * real_w * 3;
        let dst = ((top + row) * width + left) * 3;
        pixels[dst..dst + real_w * 3].copy_from_slice(&image[src..src + real_w * 3]);
    }
    PatchCanvas {
        width,
        height,
        left,
        top,
        pixels,
    }
}

// ---------------------------------------------------------------------------
// Batch prefix tables
// ---------------------------------------------------------------------------

/// The two prefix tables plus their aggregates, exactly as
/// `prepare_input_metadata_vl` / `_prepare_raw_image_transform_inputs` build them
/// (`prepare_tensor_input_vl.py:78-163`).
///
/// Per-image rows with a zero crop (`n_vit_w * n_vit_h == 0`) are cache-hit or
/// empty placeholders: upstream drops them before the prefixes (`:103-108`) so
/// that every per-image table and `cu_seqlens_vit` share one index space.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageBatchGeometry {
    /// `images_valid_spatial_crop` [n, 2] i32, `[n_vit_w, n_vit_h]`, zero rows removed (`:108`).
    pub valid_spatial_crop: Vec<[i32; 2]>,
    /// `image_raw_sizes` [n, 2] i32, `(w, h)` of the delivered bytes, zero rows removed (`:154`).
    pub image_raw_sizes: Vec<[i32; 2]>,
    /// `seqlens_vit` [n] i32, patches per surviving image (`:103-106`).
    pub seqlens_vit: Vec<i32>,
    /// `cu_seqlens_vit` [n + 1] i32, prefix sum of `seqlens_vit` (`:128-130`).
    pub cu_seqlens_vit: Vec<i32>,
    /// `cu_raw_bytes` [n + 1] i64, prefix sum of `w * h * 3` (`:156-159`);
    /// i64 because 1M tokens at p=14, r=3 can exceed 2 GiB of RGB (`:155-157`).
    pub cu_raw_bytes: Vec<i64>,
    /// `max_seqlen_vit`; `-1` when nothing survives (`:83`, `:113`).
    pub max_seqlen_vit: i64,
    /// `total_image_patches`; `-1` when the batch carries no raw bytes (`:151`).
    pub total_image_patches: i64,
    /// `num_downsampled_patch`: over *all* crops, zero rows contributing 0 (`:115-117`).
    pub num_downsampled_patch: usize,
    /// `cu_raw_bytes[n]`.
    pub total_raw_bytes: i64,
}

impl ImageBatchGeometry {
    /// Builds the tables. `real_sizes[i] = (w, h)` must be the size of the bytes
    /// the producer actually delivered (`images_input_size`,
    /// `image_processor.py:62`), *not* the resize target; `crops[i] =
    /// (n_vit_w, n_vit_h)` comes from [`spatial_crop`].
    ///
    /// Returns `None` when no image yields patches: upstream then emits
    /// `images_raw = image_raw_sizes = cu_raw_bytes = images_valid_spatial_crop
    /// = None` and `total_image_patches = -1` (`prepare_tensor_input_vl.py:146-152`),
    /// and the model skips the whole vision path.
    pub fn new(
        real_sizes: &[[usize; 2]],
        crops: &[[usize; 2]],
        downsample_ratio: usize,
    ) -> Option<Self> {
        assert_eq!(
            real_sizes.len(),
            crops.len(),
            "one real size per spatial crop"
        );
        assert!(downsample_ratio > 0, "downsample_ratio must be positive");

        // :115-117  num_downsampled_patch covers every crop, including zero rows.
        let num_downsampled_patch: usize = crops
            .iter()
            .map(|crop| downsampled_seqlens(crop[0], crop[1], downsample_ratio))
            .sum();

        // :103-108  valid = n_vit_w * n_vit_h != 0
        let mut valid_spatial_crop = Vec::new();
        let mut image_raw_sizes = Vec::new();
        let mut seqlens_vit = Vec::new();
        for (index, crop) in crops.iter().enumerate() {
            let patches = crop[0] * crop[1];
            if patches == 0 {
                continue;
            }
            valid_spatial_crop.push([crop[0] as i32, crop[1] as i32]);
            seqlens_vit.push(patches as i32);
            let [w, h] = real_sizes[index];
            image_raw_sizes.push([w as i32, h as i32]);
        }
        if seqlens_vit.is_empty() {
            return None;
        }

        // :128-130
        let mut cu_seqlens_vit = Vec::with_capacity(seqlens_vit.len() + 1);
        cu_seqlens_vit.push(0i32);
        let mut running = 0i32;
        for len in &seqlens_vit {
            running += *len;
            cu_seqlens_vit.push(running);
        }

        // :156-159
        let mut cu_raw_bytes = Vec::with_capacity(image_raw_sizes.len() + 1);
        cu_raw_bytes.push(0i64);
        let mut bytes = 0i64;
        for [w, h] in &image_raw_sizes {
            bytes += *w as i64 * *h as i64 * 3;
            cu_raw_bytes.push(bytes);
        }

        Some(Self {
            valid_spatial_crop,
            image_raw_sizes,
            // :112-114
            max_seqlen_vit: seqlens_vit.iter().copied().max().expect("non-empty") as i64,
            seqlens_vit,
            cu_seqlens_vit,
            cu_raw_bytes,
            // :114  int(seqlens_vit.sum())
            total_image_patches: running as i64,
            num_downsampled_patch,
            total_raw_bytes: bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    /// The golden fixture is an oracle, so its identity is pinned here.
    ///
    /// It was generated once, outside the delivery tree, by running DeepInfer at its PIN commit; the JSON is data
    /// and nothing in the build, test or runtime path invokes Python. Because two acceptance gates now rest on it, an
    /// edit to it - accidental or otherwise - must be visible rather than silent. Its byte length, the canonical-JSON
    /// digest it records of itself, and the upstream commit it names are all fixed below.
    ///
    /// The digest was additionally verified at authoring time against the DeepInfer checkout itself: all five cited
    /// source files hash to the values the fixture records, and the checkout's HEAD is the commit it names. That check
    /// cannot live here, because the checkout is not part of this tree.
    #[test]
    fn the_golden_fixture_is_the_one_that_was_generated_from_the_pin() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/vision-upstream-golden.json"
        );
        let raw = std::fs::read(path).expect("the golden fixture must exist");
        assert_eq!(raw.len(), 95_916, "the golden fixture changed size");
        let text = std::str::from_utf8(&raw).expect("utf-8");
        assert!(
            text.contains("\"commit\": \"774ce244b87cc0eb8d4b94ab9f5de2ab22049f01\""),
            "the fixture must name the PIN commit"
        );
        assert!(
            text.contains("cec64d7d51457fd6d093444bc9df35cc"),
            "the fixture's recorded digest changed"
        );
    }

    use super::*;
    use std::path::Path;

    /// The shipped checkpoint's processor constants: p=14, r=3,
    /// max_n_token=1024, min_pixels=295936, max_wh_ratio=None.
    fn params() -> GeometryParams {
        // The constants the golden fixture was generated with (its provenance).
        GeometryParams::from_json(&golden()["provenance"]["params"]).expect("fixture params")
    }

    fn layout(width: usize, height: usize) -> ImageLayout {
        compute_image_layout(width, height, &params())
    }

    /// The constants come from the profile parameters, not from code; a
    /// malformed parameter object is refused instead of panicking later.
    #[test]
    fn planner_constants_come_from_the_profile_params() {
        assert!(GeometryParams::from_json(&serde_json::json!({"patch_size": 14})).is_err());
        assert!(GeometryParams::from_json(&serde_json::json!({
            "patch_size": 0, "downsample_ratio": 3, "max_image_tokens": 1024, "min_pixels": 1
        })).is_err());
        let with_clamp = GeometryParams::from_json(&serde_json::json!({
            "patch_size": 14, "downsample_ratio": 3, "max_image_tokens": 1024,
            "min_pixels": 295936, "max_wh_ratio": 4
        })).unwrap();
        assert_eq!(with_clamp.max_wh_ratio, Some(4));
        let p = params();
        assert_eq!(p.patch_size, 14);
        assert_eq!(p.downsample_ratio, 3);
        assert_eq!(p.max_n_token, 1024);
        assert_eq!(p.min_pixels, 295_936);
        assert_eq!(p.max_wh_ratio, None);
    }

    /// The edge-case table. Each row derives its expected numbers from the
    /// upstream formula; nothing here is a magic constant.
    #[test]
    fn geometry_table() {
        // -- 1. tiny image below min_pixels -----------------------------------
        // 64x48 -> pixels = 3072 < 295936.
        //   ratio = sqrt(295936 / 3072) = sqrt(96.33333) = 9.814954576223638
        //   width  = int(64 * 9.814954576) = 628   (int() truncates)
        //   height = int(48 * 9.814954576) = 471
        //   best   = ceil(628/14)*14 = 45*14 = 630, ceil(471/14)*14 = 34*14 = 476
        //   n_vit  = 45 x 34, n_llm = ceil(45/3)=15 x ceil(34/3)=12
        //   tokens = 12*(15+1)+2 = 194 <= 1024  -> no solve_resize_ratio
        let tiny = layout(64, 48);
        assert_eq!(tiny.best_width, 630);
        assert_eq!(tiny.best_height, 476);
        assert_eq!((tiny.n_vit_w, tiny.n_vit_h), (45, 34));
        assert_eq!((tiny.n_llm_w, tiny.n_llm_h), (15, 12));
        assert_eq!(tiny.num_tokens, 194);
        assert_eq!(tiny.patches(), 1530);
        assert_eq!(tiny.downsampled(), 180);

        // -- 2. one-pixel image ----------------------------------------------
        // 1x1 -> 295936 is exactly 544^2, so ratio = sqrt(295936) = 544.0
        //   width = height = int(1 * 544) = 544
        //   best  = ceil(544/14)*14 = 39*14 = 546 (both)
        //   n_vit = 39 x 39, n_llm = 13 x 13, tokens = 13*14 + 2 = 184
        let dot = layout(1, 1);
        assert_eq!((dot.best_width, dot.best_height), (546, 546));
        assert_eq!((dot.n_vit_w, dot.n_vit_h), (39, 39));
        assert_eq!((dot.n_llm_w, dot.n_llm_h), (13, 13));
        assert_eq!(dot.num_tokens, 184);

        // -- 3. ordinary 4:3, then an exact multiple of the patch size --------
        // 640x480: pixels = 307200 >= 295936, so only the ceil applies:
        //   best = ceil(640/14)*14 = 46*14 = 644, ceil(480/14)*14 = 35*14 = 490
        //   n_vit = 46 x 35, n_llm = ceil(46/3)=16 x ceil(35/3)=12
        //   tokens = 12*(16+1)+2 = 206
        let ordinary = layout(640, 480);
        assert_eq!((ordinary.best_width, ordinary.best_height), (644, 490));
        assert_eq!((ordinary.n_vit_w, ordinary.n_vit_h), (46, 35));
        assert_eq!((ordinary.n_llm_w, ordinary.n_llm_h), (16, 12));
        assert_eq!(ordinary.num_tokens, 206);

        // 616x532: 616 = 44*14 and 532 = 38*14, pixels = 327712 >= 295936 so the
        // min_pixels branch is skipped and ceil() is the identity.
        //   n_vit = 44 x 38, n_llm = ceil(44/3)=15 x ceil(38/3)=13
        //   tokens = 13*(15+1)+2 = 210
        let exact = layout(616, 532);
        assert_eq!((exact.best_width, exact.best_height), (616, 532));
        assert_eq!((exact.n_vit_w, exact.n_vit_h), (44, 38));
        assert_eq!(exact.num_tokens, 210);

        // -- 4. above max_n_token --------------------------------------------
        // 4096x3072: pixels = 12.6M >= min_pixels, so first
        //   best = ceil(4096/14)*14 = 293*14 = 4102, ceil(3072/14)*14 = 220*14 = 3080
        //   n_vit = 293 x 220, n_llm = ceil(293/3)=98 x ceil(220/3)=74
        //   tokens = 74*99 + 2 = 7328 > 1024  -> solve_resize_ratio(3072, 4096)
        //   aspect = 3072/4096 = 0.75
        //   max_w_float = sqrt(1022/0.75 + 0.25) - 0.5 = sqrt(1362.91666..) - 0.5
        //               = 36.91770.. - 0.5 = 36.41770..
        //   max_h_float = 36.41770.. * 0.75 = 27.31327..
        //   max_w = 36, max_h = 27
        //   beta  = min(36*42/4096, 27*42/3072) = min(0.369140625, 0.369140625)
        //   best  = floor(4096*0.369140625/14)*14 = floor(108.0)*14 = 1512
        //           floor(3072*0.369140625/14)*14 = floor(81.0)*14  = 1134
        //   n_vit = 108 x 81, n_llm = 36 x 27, tokens = 27*37 + 2 = 1001
        let big = layout(4096, 3072);
        assert_eq!((big.best_width, big.best_height), (1512, 1134));
        assert_eq!((big.n_vit_w, big.n_vit_h), (108, 81));
        assert_eq!((big.n_llm_w, big.n_llm_h), (36, 27));
        assert_eq!(big.num_tokens, 1001);

        // -- 5. extreme aspect ratio, wide -----------------------------------
        // 100000x1 -> pixels = 100000 < 295936, ratio = sqrt(2.95936) = 1.720279047
        //   width = int(100000*1.720279047) = 172027, height = int(1*1.720..) = 1
        //   best  = ceil(172027/14)*14 = 12288*14 = 172032, ceil(1/14)*14 = 14
        //   n_vit = 12288 x 1, n_llm = 4096 x 1, tokens = 1*4097 + 2 = 4099 > 1024
        //   solve: aspect = 1/172027 = 5.8130e-6
        //     max_w_float = sqrt(1022*172027 + 0.25) - 0.5 ~= 13259.4  (>= 1)
        //     max_h_float = 13259.4 * 5.8130e-6 ~= 0.0771 < 1  -> second branch
        //     max_h = 1, max_w = (1024-2)/1 - 1 = 1021
        //     best = 1021*14*3 = 42882 wide, 1*14*3 = 42 high
        //   n_vit = 3063 x 3, n_llm = 1021 x 1, tokens = 1*1022 + 2 = 1024
        let wide = layout(100_000, 1);
        assert_eq!((wide.best_width, wide.best_height), (42_882, 42));
        assert_eq!((wide.n_vit_w, wide.n_vit_h), (3063, 3));
        assert_eq!((wide.n_llm_w, wide.n_llm_h), (1021, 1));
        assert_eq!(wide.num_tokens, 1024);

        // -- 6. extreme aspect ratio, tall -----------------------------------
        // 1x100000 -> the mirror image: ratio = sqrt(295936/100000) = 1.720279047
        //   width = int(1*1.720279047) = 1, height = int(100000*1.720..) = 172027
        //   best  = 14 x 172032, n_vit = 1 x 12288, n_llm = 1 x 4096
        //   tokens = 4096*2 + 2 = 8194 > 1024
        //   solve: aspect = 172027
        //     max_w_float = sqrt(1022/172027 + 0.25) - 0.5 = sqrt(0.2559411) - 0.5
        //                 = 0.5059051 - 0.5 = 0.0059051 < 1 -> first branch
        //     max_w = 1, max_h = (1024-2)//(1+1) = 511
        //     best = 42 x 511*14*3 = 21462
        //   n_vit = 3 x 1533, n_llm = 1 x 511, tokens = 511*2 + 2 = 1024
        let tall = layout(1, 100_000);
        assert_eq!((tall.best_width, tall.best_height), (42, 21_462));
        assert_eq!((tall.n_vit_w, tall.n_vit_h), (3, 1533));
        assert_eq!((tall.n_llm_w, tall.n_llm_h), (1, 511));
        assert_eq!(tall.num_tokens, 1024);
    }

    /// Negative case: the patch rounding is `ceil`, not `round`.
    ///
    /// 141x99 with `min_pixels = 0` isolates the rounding: `round()` would give
    /// `round(141/14)=round(10.0714)=10 -> 140` wide and
    /// `round(99/14)=round(7.0714)=7 -> 98` high, i.e. a grid *smaller* than the
    /// source. `ceil` gives 154x112.
    #[test]
    fn patch_rounding_is_ceil_not_round() {
        let p = GeometryParams {
            min_pixels: 0,
            ..params()
        };
        let l = compute_image_layout(141, 99, &p);
        assert_eq!((l.best_width, l.best_height), (154, 112));
        assert_ne!(l.best_width, 140, "round() would under-cover the width");
        assert_ne!(l.best_height, 98, "round() would under-cover the height");
        // The grid must always cover the source.
        assert!(l.best_width >= 141 && l.best_height >= 99);
    }

    /// Negative case: the `min_pixels` upscale truncates with `int()`,
    /// it does not round.
    ///
    /// 13x2: pixels = 26 < 295936, so `ratio = sqrt(295936/26) = 106.687177515`.
    ///   `13 * 106.687177515 = 1386.9333` -> `int()` = 1386, `round()` = 1387.
    ///   truncating: best_w = ceil(1386/14)*14 = 99*14 = 1386, n_llm_w = 33
    ///   rounding:   best_w = ceil(1387/14)*14 = 100*14 = 1400, n_llm_w = 34
    ///   height is 2*106.687177515 = 213.3743 -> 213 under both, best_h = 224
    ///   n_vit = 99 x 16 (truncating) or 100 x 16 (rounding)
    ///   tokens = 6*(33+1)+2 = 206    or 6*(34+1)+2 = 212
    /// Both stay under max_n_token, so the solver cannot mask the difference.
    #[test]
    fn min_pixels_upscale_truncates_not_rounds() {
        let l = layout(13, 2);
        assert_eq!((l.best_width, l.best_height), (1386, 224));
        assert_eq!((l.n_vit_w, l.n_vit_h), (99, 16));
        assert_eq!((l.n_llm_w, l.n_llm_h), (33, 6));
        assert_eq!(l.num_tokens, 206);
        // What a round()ing implementation would produce instead:
        assert_ne!(
            (l.best_width, l.n_vit_w, l.n_llm_w, l.num_tokens),
            (1400, 100, 34, 212)
        );
        // The two intermediate values the truncation decides:
        let ratio = (params().min_pixels as f64 / 26.0).sqrt();
        assert_eq!((13.0 * ratio) as usize, 1386);
        assert_ne!((13.0 * ratio) as usize, (13.0 * ratio).round() as usize);
    }

    /// Negative case: `solve_resize_ratio` needs the `+ 0.25`
    /// discriminant of `w * (w + 1) * aspect = budget`
    /// (`image_processor.py:104`).
    ///
    /// The closed form is `w = sqrt(budget/aspect + 0.25) - 0.5`; dropping the
    /// `+ 0.25` gives a `max_w` one patch *column* short whenever
    /// `budget/aspect` lands just above `n^2 + n`. Chosen input: 10000x42561,
    /// aspect = 4.2561, `budget/aspect = 240.1259368905806`
    ///   sqrt(240.1259 + 0.25) - 0.5 = 15.004061948 -> floor 15  (upstream)
    ///   sqrt(240.1259)      - 0.5 = 14.995997447 -> floor 14  (missing + 0.25)
    ///   max_h = floor(15 * 4.2561) = 63
    ///   beta  = min(15*42/10000, 63*42/42561) = min(0.063, 0.0621595..)
    ///   best  = floor(10000*0.0621595../14)*14 = floor(44.39..)*14 = 616
    ///           floor(42561*0.0621595../14)*14 = floor(189.0)*14  = 2646
    ///   n_vit = 44 x 189, n_llm = 15 x 63, tokens = 63*16 + 2 = 1010
    #[test]
    fn solver_needs_the_quarter_discriminant() {
        let budget = (params().max_n_token - 2) as f64;
        let aspect = 42_561.0 / 10_000.0;
        let q = budget / aspect;
        let upstream = (q + 0.25).sqrt() - 0.5;
        let naive = q.sqrt() - 0.5;
        assert_eq!(upstream.floor(), 15.0);
        assert_eq!(naive.floor(), 14.0);

        let l = layout(10_000, 42_561);
        assert_eq!((l.best_width, l.best_height), (616, 2646));
        assert_eq!((l.n_vit_w, l.n_vit_h), (44, 189));
        assert_eq!((l.n_llm_w, l.n_llm_h), (15, 63));
        assert_eq!(l.num_tokens, 1010);
        // The solved budget is tight against the constraint it came from.
        assert!((l.n_llm_w + 1) * l.n_llm_h <= params().max_n_token - 2);
    }

    /// Trap: a small image is upscaled, not passed through (Pillow 11.3.0):
    /// `min_pixels` pushes the resize target past the source, and
    /// `ImageOps.contain` *upscales* to the largest aspect-preserving size inside
    /// it. 64x48 -> target 630x476 delivers 630x472 (measured on the pin), not
    /// the 64x48 source bytes an earlier inference from Pillow 7.0.0 assumed.
    #[test]
    fn trap_contain_upscales_below_min_pixels() {
        let l = layout(64, 48);
        assert!(
            l.best_width > 64 && l.best_height > 48,
            "the upscaled target must exceed the source in both dimensions"
        );
        assert_eq!(l.contained_size(64, 48), (630, 472));
        assert!(!l.contain_is_noop(64, 48), "contain resamples a smaller image up");

        // The prefix table sees the delivered (contained) byte count.
        let batch = ImageBatchGeometry::new(&[[630, 472]], &[[l.n_vit_w, l.n_vit_h]], 3).unwrap();
        assert_eq!(batch.cu_raw_bytes, vec![0, 630 * 472 * 3]);
        assert_ne!(batch.cu_raw_bytes[1], 64 * 48 * 3);
        assert_eq!(batch.total_image_patches, 1530);
        assert_eq!(batch.num_downsampled_patch, 180);

        // Only the 4 missing rows are pad colour, split around the image.
        let canvas = pad_canvas(&[7u8; 630 * 472 * 3], 630, 472, l.n_vit_w, l.n_vit_h, 14, 127);
        assert_eq!(canvas.pixels.len(), 630 * 476 * 3);
        assert_eq!((canvas.left, canvas.top), (centred_offset(0), centred_offset(4)));
        let top = canvas.top;
        assert_eq!(canvas.pixels[(top * 630) * 3], 7, "first delivered row");
        if top > 0 {
            assert_eq!(canvas.pixels[((top - 1) * 630) * 3], 127, "the row above is pad colour");
        }
    }

    /// The contained size against Pillow 11.3.0 itself: the cases the pin was
    /// measured on (`ImageOps.contain`, 2026-11-18).
    #[test]
    fn contained_size_matches_the_pinned_pillow() {
        for (src, want) in [((64, 48), (630, 472)), ((1, 1), (546, 546)), ((640, 480), (644, 483)), ((1000, 700), (1000, 700))] {
            assert_eq!(layout(src.0, src.1).contained_size(src.0, src.1), want, "{src:?}");
        }
        assert!(layout(1000, 700).contain_is_noop(1000, 700));
    }

    /// Trap: the pad byte is 127, and after
    /// normalisation it is `-0.0039215684`, not 0.
    #[test]
    fn trap_pad_colour_is_127_and_reaches_the_padded_pixels() {
        assert_eq!(pad_color(0.5), 127);
        // round(127.5) = 128 (half-to-even) and ceil(127.5) = 128: both wrong.
        assert_ne!(pad_color(0.5), 128);

        let pad_value = normalized_pixel(127, 0.5, 0.5);
        assert_eq!(pad_value, -0.003_921_568_4_f32);
        assert_ne!(pad_value, 0.0, "pad pixels are not neutral grey");
        // 128 would be positive instead: in fp32 `128/255` rounds up to
        // 0.501960814, so the value is 0.003921628, not the decimal 0.0039215686.
        let pad_value_128 = normalized_pixel(128, 0.5, 0.5);
        assert!(pad_value_128 > 0.0);
        assert_eq!(pad_value_128, 0.003_921_628_f32);

        // The value lands on the border pixels of a 1x1 image in a 546x546 grid.
        // gap = 545 (odd), 545/2 = 272 (even) -> left = 272 by round-half-to-even.
        let canvas = pad_canvas(&[0u8, 1, 2], 1, 1, 39, 39, 14, pad_color(0.5));
        assert_eq!((canvas.left, canvas.top), (272, 272));
        assert_eq!(canvas.pixels[(272 * 546 + 272) * 3], 0, "the only real pixel");
        assert_eq!(canvas.pixels[0], 127, "top-left corner is pad");
        assert_eq!(canvas.pixels[(545 * 546 + 545) * 3], 127, "bottom-right corner is pad");
        let pad_pixels = canvas
            .pixels
            .as_chunks::<3>()
            .0
            .iter()
            .filter(|px| px.iter().all(|byte| *byte == 127))
            .count();
        assert_eq!(pad_pixels, 546 * 546 - 1, "every pixel but the source is pad");
    }

    /// The centring is Python `round()` (round-half-to-even), not half-up and
    /// not truncation. Both the PyTorch reference (`image_embed_ops.py:468`) and
    /// the CUDA kernel (`cuda/image_embed_ops.py:125-132`) spell this out.
    #[test]
    fn centring_rounds_half_to_even() {
        // gap -> round(gap * 0.5) under half-to-even:
        let expected = [(0, 0), (1, 0), (2, 1), (3, 2), (4, 2), (5, 2), (6, 3), (7, 4), (545, 272)];
        for (gap, want) in expected {
            assert_eq!(centred_offset(gap), want, "gap {gap}");
        }
        // half-up would differ exactly on odd gaps whose half is odd.
        assert_ne!(centred_offset(1), 1);
        assert_ne!(centred_offset(5), 3);
        assert_ne!(centred_offset(545), 273);
        // The pad stays balanced within one pixel and never clips the image.
        // Half-to-even may put the odd pixel on the left (gap 3 -> left 2), so the
        // residual is signed.
        for gap in 0..600usize {
            let left = centred_offset(gap);
            let real = 100;
            assert!(left + real <= real + gap, "gap {gap} fits");
            assert!(
                (gap as i64 - 2 * left as i64).abs() <= 1,
                "gap {gap} is balanced within one pixel"
            );
        }
    }

    /// Negative case: `num_tokens` must include the newline padding.
    /// For 64x48 that is 12*16+2 = 194, not 12*15+2 = 182.
    #[test]
    fn token_count_includes_the_newline_padding() {
        let l = layout(64, 48);
        assert_eq!(l.num_tokens, 194);
        assert_ne!(l.num_tokens, 182, "n_llm_h * n_llm_w + 2 misses the newlines");
        let grid = l.patch_grid();
        assert_eq!(grid.newline_padding, 12);
        assert_eq!(
            l.downsampled() + grid.newline_padding + 2,
            l.num_tokens,
            "downsampled patches + newlines + start/end"
        );
    }

    /// The five-number patch-stage tuple for the tiny case.
    #[test]
    fn patch_grid_tuple() {
        let grid = layout(64, 48).patch_grid();
        assert_eq!(
            grid,
            PatchGrid {
                width: 630,
                height: 476,
                patches_w: 45,
                patches_h: 34,
                newline_padding: 12,
            }
        );
    }

    /// `mm_token_type` and the scanline positions (per-image patch metadata).
    #[test]
    fn metadata_matches_the_upstream_layout() {
        let l = layout(64, 48);
        let types = mm_token_type(&l);
        assert_eq!(types.len(), l.num_tokens);
        assert_eq!(types[0], TOKEN_TYPE_IMAGE_START);
        assert_eq!(*types.last().unwrap(), TOKEN_TYPE_IMAGE_END);
        assert_eq!(
            types
                .iter()
                .filter(|t| **t == TOKEN_TYPE_IMAGE_NEW_LINE)
                .count(),
            l.n_llm_h
        );
        assert_eq!(
            types.iter().filter(|t| **t == TOKEN_TYPE_IMAGE).count(),
            l.n_llm_h * l.n_llm_w
        );
        // Row 0: START, 15 IMAGE, NEW_LINE; row 1 starts at index 17.
        assert_eq!(&types[1..16], &[TOKEN_TYPE_IMAGE; 15]);
        assert_eq!(types[16], TOKEN_TYPE_IMAGE_NEW_LINE);
        assert_eq!(types[17], TOKEN_TYPE_IMAGE);

        let pos = attn_pos_id(&l);
        assert_eq!(pos.len(), l.patches());
        assert_eq!(pos[0], [0, 0]);
        assert_eq!(pos[1], [0, 1]);
        assert_eq!(pos[45], [1, 0], "scanline order wraps at n_vit_w");
        assert_eq!(*pos.last().unwrap(), [33, 44]);
    }

    /// Batch prefix tables, including the filter that drops zero-size crops.
    #[test]
    fn batch_prefix_tables() {
        let single = ImageBatchGeometry::new(&[[64, 48]], &[[45, 34]], 3).unwrap();
        assert_eq!(single.valid_spatial_crop, vec![[45, 34]]);
        assert_eq!(single.image_raw_sizes, vec![[64, 48]]);
        assert_eq!(single.seqlens_vit, vec![1530]);
        assert_eq!(single.cu_seqlens_vit, vec![0, 1530]);
        assert_eq!(single.cu_raw_bytes, vec![0, 9216]);
        assert_eq!(single.max_seqlen_vit, 1530);
        assert_eq!(single.total_image_patches, 1530);
        assert_eq!(single.num_downsampled_patch, 180);
        assert_eq!(single.total_raw_bytes, 9216);

        // A cache-hit placeholder row (zero crop) is dropped from every table but
        // still contributes 0 to num_downsampled_patch.
        let mixed = ImageBatchGeometry::new(
            &[[64, 48], [0, 0], [128, 96]],
            &[[45, 34], [0, 0], [10, 7]],
            3,
        )
        .unwrap();
        assert_eq!(mixed.valid_spatial_crop, vec![[45, 34], [10, 7]]);
        assert_eq!(mixed.image_raw_sizes, vec![[64, 48], [128, 96]]);
        assert_eq!(mixed.seqlens_vit, vec![1530, 70]);
        assert_eq!(mixed.cu_seqlens_vit, vec![0, 1530, 1600]);
        assert_eq!(mixed.cu_raw_bytes, vec![0, 9216, 9216 + 36_864]);
        assert_eq!(mixed.max_seqlen_vit, 1530);
        // 180 (45x34 at r=3) + 0 (the zero crop) + 12 (ceil(10/3)*ceil(7/3)=4*3).
        assert_eq!(mixed.num_downsampled_patch, 192);

        // No surviving image: upstream emits no tables at all.
        assert!(ImageBatchGeometry::new(&[[0, 0]], &[[0, 0]], 3).is_none());
        assert!(ImageBatchGeometry::new(&[], &[], 3).is_none());
    }

    /// The four `max_n_token` branches together cover every solver path; this
    /// sweeps a grid of sizes to prove the invariant holds and to catch a
    /// drift that only shows on odd shapes.
    #[test]
    fn every_layout_fits_the_budget() {
        let p = params();
        for width in [1usize, 2, 13, 64, 141, 640, 1920, 4096, 100_000] {
            for height in [1usize, 2, 13, 48, 99, 480, 1080, 3072, 100_000] {
                let l = compute_image_layout(width, height, &p);
                assert!(
                    l.num_tokens <= p.max_n_token,
                    "{width}x{height} -> {} tokens",
                    l.num_tokens
                );
                assert!(l.n_vit_w > 0 && l.n_vit_h > 0);
                assert_eq!(l.best_width % p.patch_size, 0);
                assert_eq!(l.best_height % p.patch_size, 0);
                assert_eq!(l.num_tokens, l.n_llm_h * (l.n_llm_w + 1) + 2);
                assert_eq!(
                    l.num_tokens,
                    l.downsampled() + l.n_llm_h + 2,
                    "downsample + newline padding + start/end"
                );
            }
        }
    }

    /// In-budget images keep the ceil layout and their target is >= the source
    /// (`image_processor.py:178-179`); only the `solve_resize_ratio` branch
    /// (`:142-149`) shrinks the target, and it only runs over budget. With the
    /// Pillow 11.3.0 pin `contain` still resamples most in-budget images (up to
    /// the largest aspect-preserving size within the target), so the BICUBIC
    /// resampler is on the path for both arms; the contained size never exceeds
    /// the target.
    #[test]
    fn in_budget_layouts_keep_the_ceil_target() {
        let p = params();
        let mut in_budget = 0;
        let mut resized = 0;
        for width in [1usize, 2, 13, 64, 141, 640, 1920, 4096, 100_000] {
            for height in [1usize, 2, 13, 48, 99, 480, 1080, 3072, 100_000] {
                let l = compute_image_layout(width, height, &p);
                // The target the planner has before the budget check: F5 (min_pixels
                // upscale, truncating) then F4 (ceil to whole patches).
                let mut pre_w = width;
                let mut pre_h = height;
                if pre_w * pre_h < p.min_pixels {
                    let ratio = (p.min_pixels as f64 / (pre_w * pre_h) as f64).sqrt();
                    pre_w = (pre_w as f64 * ratio) as usize;
                    pre_h = (pre_h as f64 * ratio) as usize;
                }
                let ceil_layout = layout_from_pixels(
                    ceil_div(pre_w, p.patch_size) * p.patch_size,
                    ceil_div(pre_h, p.patch_size) * p.patch_size,
                    p.patch_size,
                    p.downsample_ratio,
                );
                if ceil_layout.num_tokens <= p.max_n_token {
                    assert_eq!(l, ceil_layout, "{width}x{height} must not be solved");
                    assert!(l.best_width >= width && l.best_height >= height);
                    let (cw, ch) = l.contained_size(width, height);
                    assert!(cw <= l.best_width && ch <= l.best_height, "{width}x{height}");
                    in_budget += 1;
                } else {
                    assert_eq!(l, solve_resize_ratio(height, width, &p));
                    resized += 1;
                }
            }
        }
        // Both arms are exercised by the sweep: 57 sizes keep the ceil target
        // (contain may still resample them), 24 are over budget (the solver runs
        // and the target shrinks).
        assert_eq!(in_budget, 57, "in-budget arm coverage");
        assert_eq!(resized, 24, "over-budget arm coverage");
    }

    /// `max_wh_ratio` is dead code for this checkpoint (its config sets it to
    /// null, so the clamp never fires) but the
    /// branch is upstream, so it is pinned with a synthetic ratio.
    #[test]
    fn max_wh_ratio_clamps_the_width() {
        let p = GeometryParams {
            max_wh_ratio: Some(2),
            ..params()
        };
        // 4000x1000 -> clamp to 2000x1000 (pixels 2.0M, no upscale)
        //   best = ceil(2000/14)*14 = 143*14 = 2002, ceil(1000/14)*14 = 72*14 = 1008
        //   n_vit = 143 x 72, n_llm = 48 x 24, tokens = 24*49 + 2 = 1178 > 1024
        //   solve: aspect = 0.5
        //     max_w_float = sqrt(1022/0.5 + 0.25) - 0.5 = sqrt(2044.25) - 0.5
        //                 = 45.21327.. - 0.5 = 44.71327..
        //     max_h_float = 22.35663..; max_w = 44, max_h = 22
        //     beta = min(44*42/2000, 22*42/1000) = min(0.924, 0.924)
        //     best = floor(2000*0.924/14)*14 = floor(132.0)*14 = 1848
        //            floor(1000*0.924/14)*14 = floor(66.0)*14  = 924
        //   n_vit = 132 x 66, n_llm = 44 x 22, tokens = 22*45 + 2 = 992
        let l = compute_image_layout(4000, 1000, &p);
        assert_eq!((l.best_width, l.best_height), (1848, 924));
        assert_eq!((l.n_vit_w, l.n_vit_h), (132, 66));
        assert_eq!((l.n_llm_w, l.n_llm_h), (44, 22));
        assert_eq!(l.num_tokens, 992);
        // Without the clamp the same image is planned 4:1 and hits the solver.
        let unclamped = compute_image_layout(4000, 1000, &params());
        assert_eq!((unclamped.best_width, unclamped.best_height), (2520, 630));
        assert_eq!(unclamped.num_tokens, 917);
    }

    // -----------------------------------------------------------------------
    // Token expansion against the pinned upstream processor
    // -----------------------------------------------------------------------
    //
    // The baseline is a capture of DeepInfer `774ce244` itself, not a second
    // transcription: `compute_image_layout` and `load_image_anyres` from
    // `deepinfer/ve/processor/image_processor.py` were executed on a grid of
    // image sizes and their outputs frozen in
    // `tests/fixtures/vision-upstream-golden.json` (provenance block in the
    // file). This is what makes the comparison third-party: the expected
    // numbers were produced by the upstream code, not by this port and not by
    // another reading of the same formulas.
    //
    // Scope: this measures the *image span* the tower owns - layout, token
    // count and the mm_token_type sequence - which is also the count the
    // upstream prompt expansion (`estimate_num_tokens`) turns an image
    // placeholder into. That prompt-side step itself
    // (`MultimodalProcessor.overwrite_prompt`, engine-side) is not in this tree
    // and is not measured here.

    fn golden() -> serde_json::Value {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/vision-upstream-golden.json");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("{}: {err}", path.display()));
        serde_json::from_str(&text).unwrap_or_else(|err| panic!("{}: {err}", path.display()))
    }

    fn number(case: &serde_json::Value, key: &str) -> usize {
        case[key]
            .as_u64()
            .unwrap_or_else(|| panic!("fixture field {key:?} missing in {case}")) as usize
    }

    /// FNV-1a 64 over the position pairs as little-endian i32s. The capture
    /// stores a hash rather than every pair because the positions are not the
    /// gate; the hash still makes a scanline-order change visible.
    fn pos_hash(pairs: &[[i32; 2]]) -> u64 {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for pair in pairs {
            for value in pair {
                for byte in value.to_le_bytes() {
                    hash = (hash ^ byte as u64).wrapping_mul(0x100_0000_01b3);
                }
            }
        }
        hash
    }

    /// Field-by-field and token-by-token comparison against one captured case.
    fn against_upstream(
        case: &serde_json::Value,
        layout: &ImageLayout,
        types: &[i32],
        pos: &[[i32; 2]],
    ) -> Result<(), String> {
        let width = number(case, "width");
        let height = number(case, "height");
        let check = |what: &str, got: usize, want_key: &str| -> Result<(), String> {
            let want = number(case, want_key);
            if got == want {
                Ok(())
            } else {
                Err(format!("{width}x{height}: {what} {got} != upstream {want}"))
            }
        };
        check("n_llm_h", layout.n_llm_h, "n_llm_h")?;
        check("n_llm_w", layout.n_llm_w, "n_llm_w")?;
        check("best_width", layout.best_width, "best_width")?;
        check("best_height", layout.best_height, "best_height")?;
        check("n_vit_w", layout.n_vit_w, "n_vit_w")?;
        check("n_vit_h", layout.n_vit_h, "n_vit_h")?;
        check("num_tokens", layout.num_tokens, "num_tokens")?;

        let crop = spatial_crop(layout);
        let want_crop = case["spatial_crop"].as_array().expect("spatial_crop");
        for (index, want) in want_crop.iter().enumerate() {
            let want = want.as_i64().expect("i64");
            if crop[index] != want {
                return Err(format!(
                    "{width}x{height}: spatial_crop[{index}] {} != upstream {want}",
                    crop[index]
                ));
            }
        }

        let want_types = case["token_types"].as_str().expect("token_types");
        if types.len() != want_types.len() {
            return Err(format!(
                "{width}x{height}: {} tokens != upstream {}",
                types.len(),
                want_types.len()
            ));
        }
        for (index, (got, want)) in types.iter().zip(want_types.bytes()).enumerate() {
            let want = (want - b'0') as i32;
            if *got != want {
                return Err(format!(
                    "{width}x{height}: token {index} is type {got}, upstream says {want}"
                ));
            }
        }

        let want_hash = case["pos_id_fnv1a64"].as_str().expect("pos_id_fnv1a64");
        let got_hash = format!("{:016x}", pos_hash(pos));
        if got_hash != want_hash {
            return Err(format!(
                "{width}x{height}: position table hash {got_hash} != upstream {want_hash}"
            ));
        }
        Ok(())
    }

    /// Positive direction: every captured image size must reproduce
    /// DeepInfer's layout, token count and mm_token_type array exactly.
    #[test]
    fn expansion_matches_the_pinned_upstream_processor() {
        let golden = golden();
        assert_eq!(
            golden["provenance"]["commit"].as_str(),
            Some("774ce244b87cc0eb8d4b94ab9f5de2ab22049f01"),
            "the capture is not the PIN's DeepInfer commit"
        );
        let params = params();
        assert_eq!(
            golden["provenance"]["params"]["patch_size"].as_u64(),
            Some(params.patch_size as u64),
            "the capture and the config disagree on patch_size"
        );
        assert_eq!(
            golden["provenance"]["params"]["downsample_ratio"].as_u64(),
            Some(params.downsample_ratio as u64)
        );
        assert_eq!(
            golden["provenance"]["params"]["max_image_tokens"].as_u64(),
            Some(params.max_n_token as u64)
        );
        assert_eq!(
            golden["provenance"]["params"]["min_pixels"].as_u64(),
            Some(params.min_pixels as u64)
        );
        assert_eq!(params.max_wh_ratio, None, "the shipped processor has no aspect clamp");

        let cases = golden["geometry"].as_array().expect("geometry cases");
        assert!(cases.len() >= 64, "the capture grid is too small to measure the formula");
        let mut at_budget = 0usize;
        let mut width_limited = 0usize;
        let mut height_limited = 0usize;
        for case in cases {
            let width = number(case, "width");
            let height = number(case, "height");
            let layout = compute_image_layout(width, height, &params);
            let types = mm_token_type(&layout);
            let pos = attn_pos_id(&layout);
            against_upstream(case, &layout, &types, &pos)
                .unwrap_or_else(|err| panic!("upstream token expansion: {err}"));
            if layout.num_tokens == params.max_n_token {
                at_budget += 1;
            }
            // The two degenerate solver branches: one LLM column already over
            // budget on width, or one LLM row already over budget on height.
            if layout.n_llm_w == 1 && layout.n_llm_h > 10 {
                width_limited += 1;
            }
            if layout.n_llm_h == 1 && layout.n_llm_w > 10 {
                height_limited += 1;
            }
        }
        // Coverage, so a capture that silently degenerated to easy cases cannot
        // pass: an image lands exactly on the 1024-token budget, and both
        // degenerate branches of solve_resize_ratio are exercised.
        assert!(at_budget >= 1, "no captured case lands exactly on max_n_token");
        assert!(width_limited >= 1, "the max_w_float < 1 solver branch is not covered");
        assert!(height_limited >= 1, "the max_h_float < 1 solver branch is not covered");
    }

    /// Red direction: a wrong best-shape must fail the comparison.
    ///
    /// A planner that chose one patch less of width - the class of error the
    /// gate names - must make the comparison fail, and name the field. The
    /// control assertion first proves the unmodified layout passes, so this
    /// test cannot be vacuous.
    #[test]
    fn a_changed_best_shape_is_red() {
        let golden = golden();
        let case = golden["geometry"]
            .as_array()
            .expect("geometry")
            .iter()
            .find(|case| number(case, "width") == 64 && number(case, "height") == 48)
            .expect("the 64x48 capture case");
        let params = params();
        let right = compute_image_layout(64, 48, &params);
        against_upstream(case, &right, &mm_token_type(&right), &attn_pos_id(&right))
            .expect("the unmodified layout must pass before the mutation is judged");

        let wrong = layout_from_pixels(
            right.best_width - params.patch_size,
            right.best_height,
            params.patch_size,
            params.downsample_ratio,
        );
        assert_ne!(wrong.best_width, right.best_width, "mutation did nothing");
        let err = against_upstream(case, &wrong, &mm_token_type(&wrong), &attn_pos_id(&wrong))
            .expect_err("a best-shape one patch narrower must fail the gate");
        assert!(err.contains("best_width"), "unexpected: {err}");
    }

    /// Token-level sensitivity: the comparison must be token by token,
    /// not just a length check. Moving the last IMAGE of row 0 onto its
    /// NEW_LINE keeps the length and every layout field, and still has to fail.
    #[test]
    fn a_moved_newline_is_visible_token_by_token() {
        let golden = golden();
        let case = golden["geometry"]
            .as_array()
            .expect("geometry")
            .iter()
            .find(|case| number(case, "width") == 64 && number(case, "height") == 48)
            .expect("the 64x48 capture case");
        let right = compute_image_layout(64, 48, &params());
        let mut types = mm_token_type(&right);
        types.swap(15, 16);
        assert_eq!(types.len(), right.num_tokens, "the mutation kept the length");
        let err = against_upstream(case, &right, &types, &attn_pos_id(&right))
            .expect_err("a moved newline must fail token by token");
        assert!(err.contains("token 15"), "unexpected: {err}");
    }

    /// A small image that `min_pixels` enlarges is planned on its source size, never on the size
    /// it is delivered at: 286x187 plans 672x448 (189 tokens) and Pillow 11.3.0 `contain`
    /// delivers 672x439; planning 672x439 again would give 686x448 and 200 tokens, a span the
    /// prompt was not expanded with (dsv41f hand-off, 6 of 512 MMMU images). The frontend sends
    /// the source size as `MmInput.orig_size`.
    #[test]
    fn an_enlarged_small_image_is_planned_on_its_source_size() {
        let source = layout(286, 187);
        assert_eq!((source.resize_target(), source.num_tokens), ((672, 448), 189));
        assert_eq!(source.contained_size(286, 187), (672, 439));
        let replanned = layout(672, 439);
        assert_eq!((replanned.resize_target(), replanned.num_tokens), ((686, 448), 200));
    }
}
