"""CPU oracle of Hy4's vision tower (P6 S1): a float64 truth and two BF16 emulations.

Test only (a measuring tool: not in the engine, not in a release asset). It reads only the 649
`vit.*` tensors of the checkpoint (safetensors safe_open by name; the language model is never
touched), runs on the CPU, and never imports vLLM. vllm_check.py compares it with vLLM's own module.

Reference: vLLM 5790aa81. Every path below is relative to the vLLM repository root.

Preprocessing (mirrored in float64, `preprocess`):
  smart_resize        vllm/transformers_utils/processors/hy_v4.py:35-54 (factor 32, pixel bounds
                      min_pixels / max_pixels of the checkpoint's processor_config.json, which
                      _standardize_kwargs copies into size, hy_v4.py:109-121)
  resize              hy_v4.py:146-156 -> transformers TorchvisionBackend.resize -> torchvision
                      resize_image: unchanged when the size is unchanged, else antialiased
                      bicubic (torch's filter, a = -0.5) with align_corners False; resample 1
                      (LANCZOS) in the checkpoint is replaced by BICUBIC (hy_v4.py:117-118)
  rescale+normalize   hy_v4.py:163-165 -> TorchvisionBackend.rescale_and_normalize: mean and std
                      fused with the rescale factor in float32, (x - 127.5) / 127.5 in float32
  patchify            hy_v4.py:57-72: row-major patches over (h, w), each patch channel first,
                      element index c * 256 + y * 16 + x; grid (1, H/16, W/16) (hy_v4.py:169)

Vision tower (vllm/models/hy_v4/nvidia/vision.py):
  input to BF16       IdentityInputNorm (vllm/model_executor/layers/fusion/mm_input_norm.py:
                      202-217, called at vision.py:356-358)
  patch embedding     Conv2d(3, 1536, 16, stride 16, bias) on [P, 3, 16, 16] (vision.py:136-152)
                      == one GEMM with weight.reshape(1536, 768) over the patch index above
  position embedding  weight[1:] of the F32 table [16385, 1536] (vision.py:143-145, 158-163),
                      F.interpolate bilinear, align_corners False, scale_factor ((h + 0.1) / 128,
                      (w + 0.1) / 128) (vision.py:165-174), then to the model dtype and added
                      (vision.py:176, 183)
  40 blocks           x + o_proj(attn(LN1 x)); x + fc2(gelu(fc1(LN2 x))) (vision.py:126-128);
                      LayerNorm eps rms_norm_eps with weight and bias (vision.py:117-120); q, k, v
                      with bias, 16 heads x 96, non-causal per image, scale 96^-0.5 (vision.py:
                      35-84); exact erf GELU (vision.py:107, vllm/model_executor/layers/
                      activation.py:350-375, 795)
  merger              RMSNorm(1536) -> Conv2d(1536, 6144, 2, stride 2) -> GELU -> Conv2d(6144,
                      6144, 1) -> newline column appended to every row -> [rows * cols, 6144]
                      (vision.py:192-279)

Token grid: rows = H / 32, cols = W / 32 + 1 (hy_v4.py:386-406); the prompt holds start + rows *
cols pads + end (hy_v4.py:517-520, vllm/models/hy_v4/nvidia/mm_preprocess.py:259-265).
mRoPE positions for the record: vllm/models/hy_v4/nvidia/vl_model.py:247-338 (image branch).

Modes of `vit_forward` (Variant.mode):
  f64       every step in float64 on the BF16 weights and the BF16-rounded pixels: the truth.
  emu_vllm  float32 arithmetic, rounded to BF16 wherever vLLM's BF16 path lands a tensor in
            BF16 (each module output; the conv bias added after the conv; the residual adds; the
            native RMSNorm's two roundings, vllm/ir/ops/layernorm.py:14-21; attention with the
            probabilities rounded to BF16 before P.V as flash attention does).
  emu_ours  the same, rounded where the planned hy4 implementation rounds:
            bias, residual and position embedding fused into the GEMM epilogues (one
            rounding each), single-rounding norms.

Controls (Variant fields, each a deliberate error): see CONTROLS.

English-only code (gate: scripts/check-code-english.sh).
"""
import hashlib
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

VIT_TENSOR_COUNT = 649
IMAGE_START_TOKEN_ID = 120118
IMAGE_END_TOKEN_ID = 120119
IMAGE_TOKEN_ID = 120120
INTERMEDIATE_BLOCKS = (0, 1, 20, 39)


# ----------------------------------------------------------------------------- configuration

@dataclass(frozen=True)
class VisionConfig:
    hidden: int = 1536
    heads: int = 16
    layers: int = 40
    intermediate: int = 6144
    patch: int = 16
    channels: int = 3
    max_image_size: int = 2048
    merge: int = 2
    eps: float = 1e-5
    out_hidden: int = 6144

    @property
    def head_dim(self):
        return self.hidden // self.heads

    @property
    def position_edge(self):
        # vision.py:135
        return self.max_image_size // self.patch

    @property
    def merger_hidden(self):
        # perceive_intermediate_size unset -> hidden * merge^2 (vision.py:201)
        return self.hidden * self.merge ** 2


@dataclass(frozen=True)
class ProcessorParams:
    min_pixels: int = 4096
    max_pixels: int = 4194304
    patch: int = 16
    merge: int = 2
    mean: tuple = (0.5, 0.5, 0.5)
    std: tuple = (0.5, 0.5, 0.5)
    rescale: float = 1.0 / 255.0


@dataclass(frozen=True)
class TokenIds:
    start: int = IMAGE_START_TOKEN_ID
    end: int = IMAGE_END_TOKEN_ID
    pad: int = IMAGE_TOKEN_ID


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_config(ckpt):
    """Vision config, processor parameters and token ids from the checkpoint's two json files.

    Refuses any setting this oracle does not implement (the first release's premises)."""
    with open(os.path.join(ckpt, "config.json")) as fh:
        top = json.load(fh)
    vc = top["vision_config"]
    expect = {
        "projector_type": "rmsnorm_mlp_adapter", "cat_extra_token": 0, "hidden_act": "gelu",
        "interpolate_mode": "bilinear", "temporal_patch_size": 1, "spatial_patch_size": 1,
        "spatial_merge_size": 2, "num_channels": 3,
    }
    for key, want in expect.items():
        if vc.get(key) != want:
            raise ValueError(f"config.json vision_config.{key} = {vc.get(key)!r}, oracle needs {want!r}")
    # Defaults of vllm/transformers_utils/configs/hy_v4.py:200-202 when the key is absent.
    if vc.get("use_image_newline_token", True) is not True:
        raise ValueError("vision_config.use_image_newline_token must be true")
    if vc.get("use_2d_rope", False):
        raise ValueError("vision_config.use_2d_rope must be false or absent")
    if vc.get("perceive_intermediate_size") is not None:
        raise ValueError("vision_config.perceive_intermediate_size must be unset")
    if vc["num_key_value_heads"] != vc["num_attention_heads"]:
        raise ValueError("vision attention must have as many KV heads as heads")
    cfg = VisionConfig(
        hidden=vc["hidden_size"], heads=vc["num_attention_heads"], layers=vc["num_hidden_layers"],
        intermediate=vc["intermediate_size"], patch=vc["patch_size"], channels=vc["num_channels"],
        max_image_size=vc["max_image_size"], merge=vc["spatial_merge_size"],
        eps=float(vc["rms_norm_eps"]), out_hidden=vc["out_hidden_size"])
    tokens = TokenIds(start=top["image_start_token_id"], end=top["image_end_token_id"],
                      pad=top["image_token_id"])
    with open(os.path.join(ckpt, "processor_config.json")) as fh:
        ip = json.load(fh)["image_processor"]
    size = ip.get("size") or {}
    proc = ProcessorParams(
        # hy_v4.py:109-121: min_pixels / max_pixels override size when given.
        min_pixels=int(ip.get("min_pixels", size.get("shortest_edge", 512 * 512))),
        max_pixels=int(ip.get("max_pixels", size.get("longest_edge", 2048 * 2048))),
        patch=int(ip["patch_size"]), merge=int(ip["merge_size"]),
        mean=tuple(float(v) for v in ip["image_mean"]), std=tuple(float(v) for v in ip["image_std"]),
        rescale=float(ip["rescale_factor"]))
    if proc.patch != cfg.patch or proc.merge != cfg.merge:
        raise ValueError("processor_config.json patch/merge sizes disagree with config.json vision_config")
    if ip.get("resample", 3) not in (1, 3):
        raise ValueError("processor resample must be BICUBIC (3) or LANCZOS (1, replaced by BICUBIC)")
    files = {name: _sha256_file(os.path.join(ckpt, name)) for name in ("config.json", "processor_config.json")}
    return cfg, proc, tokens, files


# ----------------------------------------------------------------------------- weights

def vit_tensor_names(ckpt):
    """Names of the vision tensors and the shard of each (from the index only)."""
    with open(os.path.join(ckpt, "model.safetensors.index.json")) as fh:
        weight_map = json.load(fh)["weight_map"]
    return {k: v for k, v in weight_map.items() if k.startswith("vit.")}


def expected_shapes(cfg):
    """Names and shapes of the 649 vit.* tensors."""
    d, f, p, c = cfg.hidden, cfg.intermediate, cfg.patch, cfg.channels
    m, o = cfg.merger_hidden, cfg.out_hidden
    shapes = {
        "vit.embeddings.patch_embedding.weight": [d, c, p, p],
        "vit.embeddings.patch_embedding.bias": [d],
        "vit.embeddings.position_embedding.weight": [cfg.position_edge ** 2 + 1, d],
        "vit.perceive.norm.weight": [d],
        "vit.perceive.proj.0.weight": [m, d, cfg.merge, cfg.merge],
        "vit.perceive.proj.0.bias": [m],
        "vit.perceive.proj.2.weight": [o, m, 1, 1],
        "vit.perceive.proj.2.bias": [o],
        "vit.perceive.image_newline": [o],
    }
    for i in range(cfg.layers):
        pre = f"vit.layers.{i}."
        for ln in ("input_layernorm", "post_attention_layernorm"):
            shapes[pre + ln + ".weight"] = [d]
            shapes[pre + ln + ".bias"] = [d]
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            shapes[pre + f"self_attn.{proj}.weight"] = [d, d]
            shapes[pre + f"self_attn.{proj}.bias"] = [d]
        shapes[pre + "mlp.dense_h_to_4h.weight"] = [f, d]
        shapes[pre + "mlp.dense_h_to_4h.bias"] = [f]
        shapes[pre + "mlp.dense_4h_to_h.weight"] = [d, f]
        shapes[pre + "mlp.dense_4h_to_h.bias"] = [d]
    return shapes


def read_safetensors_header(path):
    with open(path, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        return json.loads(fh.read(n))


def check_vit_headers(ckpt, cfg):
    """Names, dtypes and shapes from the index and the shard headers only (no tensor data)."""
    names = vit_tensor_names(ckpt)
    want = expected_shapes(cfg)
    problems = []
    if len(names) != VIT_TENSOR_COUNT:
        problems.append(f"index has {len(names)} vit.* tensors, expected {VIT_TENSOR_COUNT}")
    if set(names) != set(want):
        problems.append(f"names differ: missing {sorted(set(want) - set(names))[:5]}, "
                        f"extra {sorted(set(names) - set(want))[:5]}")
    by_file = defaultdict(list)
    for k, f in names.items():
        by_file[f].append(k)
    for f, keys in sorted(by_file.items()):
        hdr = read_safetensors_header(os.path.join(ckpt, f))
        for k in keys:
            if hdr[k]["dtype"] != "BF16":
                problems.append(f"{k}: dtype {hdr[k]['dtype']}")
            if k in want and hdr[k]["shape"] != want[k]:
                problems.append(f"{k}: shape {hdr[k]['shape']} expected {want[k]}")
    return {"tensors": len(names), "shards": sorted(by_file), "problems": problems}


def load_vit_weights(ckpt, cfg):
    """The 649 vit.* tensors as BF16 torch tensors, read by name with safe_open (mmap; nothing
    else of the checkpoint is read), plus a digest over (name, shape, bytes) in sorted order."""
    from safetensors import safe_open

    names = vit_tensor_names(ckpt)
    head = check_vit_headers(ckpt, cfg)
    if head["problems"]:
        raise ValueError("vit.* tensors do not match the expected set: " + "; ".join(head["problems"][:5]))
    by_file = defaultdict(list)
    for k, f in names.items():
        by_file[f].append(k)
    out = {}
    for f, keys in sorted(by_file.items()):
        with safe_open(os.path.join(ckpt, f), framework="pt") as fh:
            for k in keys:
                out[k] = fh.get_tensor(k)
    h = hashlib.sha256()
    for k in sorted(out):
        t = out[k].contiguous()
        h.update(k.encode())
        h.update(json.dumps(list(t.shape)).encode())
        h.update(t.view(torch.int16).numpy().tobytes())
    return out, {"weights_sha256": h.hexdigest(), "shards": head["shards"], "tensors": len(out)}


@dataclass
class Params:
    cfg: VisionConfig
    dtype: torch.dtype
    patch_w: torch.Tensor   # [D, C*p*p], index c*p*p + y*p + x (Conv2d weight reshaped)
    patch_b: torch.Tensor
    pos_table: torch.Tensor  # [edge^2 + 1, D]
    layers: list
    norm_w: torch.Tensor
    c1_w: torch.Tensor      # [M, D*4], index c*4 + ky*2 + kx (Conv2d weight reshaped)
    c1_b: torch.Tensor
    c2_w: torch.Tensor      # [O, M]
    c2_b: torch.Tensor
    newline: torch.Tensor


def make_params(raw, cfg, dtype):
    """Weights in the compute dtype: float64 for the truth, float32 (holding the BF16 values
    exactly) for the emulations. Every value equals the checkpoint's BF16 value."""
    def g(name):
        return raw[name].to(dtype)

    layers = []
    for i in range(cfg.layers):
        pre = f"vit.layers.{i}."
        layers.append({
            "ln1_w": g(pre + "input_layernorm.weight"), "ln1_b": g(pre + "input_layernorm.bias"),
            "wq": g(pre + "self_attn.q_proj.weight"), "bq": g(pre + "self_attn.q_proj.bias"),
            "wk": g(pre + "self_attn.k_proj.weight"), "bk": g(pre + "self_attn.k_proj.bias"),
            "wv": g(pre + "self_attn.v_proj.weight"), "bv": g(pre + "self_attn.v_proj.bias"),
            "wo": g(pre + "self_attn.o_proj.weight"), "bo": g(pre + "self_attn.o_proj.bias"),
            "ln2_w": g(pre + "post_attention_layernorm.weight"),
            "ln2_b": g(pre + "post_attention_layernorm.bias"),
            "w1": g(pre + "mlp.dense_h_to_4h.weight"), "b1": g(pre + "mlp.dense_h_to_4h.bias"),
            "w2": g(pre + "mlp.dense_4h_to_h.weight"), "b2": g(pre + "mlp.dense_4h_to_h.bias"),
        })
    return Params(
        cfg=cfg, dtype=dtype,
        patch_w=g("vit.embeddings.patch_embedding.weight").reshape(cfg.hidden, -1).contiguous(),
        patch_b=g("vit.embeddings.patch_embedding.bias"),
        # vLLM keeps this table in float32 (vision.py:143-145); BF16 -> F32 is exact.
        pos_table=g("vit.embeddings.position_embedding.weight"),
        layers=layers,
        norm_w=g("vit.perceive.norm.weight"),
        c1_w=g("vit.perceive.proj.0.weight").reshape(cfg.merger_hidden, -1).contiguous(),
        c1_b=g("vit.perceive.proj.0.bias"),
        c2_w=g("vit.perceive.proj.2.weight").reshape(cfg.out_hidden, -1).contiguous(),
        c2_b=g("vit.perceive.proj.2.bias"),
        newline=g("vit.perceive.image_newline"),
    )


# ----------------------------------------------------------------------------- preprocessing

def smart_resize(height, width, factor=32, min_pixels=4096, max_pixels=4194304):
    """Same arithmetic as vllm/transformers_utils/processors/hy_v4.py:35-54."""
    if min(height, width, factor, min_pixels) <= 0 or max_pixels < min_pixels:
        raise ValueError("Image dimensions and pixel limits must be positive and ordered")
    if max(height, width) / min(height, width) > 200:
        raise ValueError("Image aspect ratio must not exceed 200")
    h, w = round(height / factor) * factor, round(width / factor) * factor
    if h * w > max_pixels:
        scale = math.sqrt(height * width / max_pixels)
        h = max(factor, math.floor(height / scale / factor) * factor)
        w = max(factor, math.floor(width / scale / factor) * factor)
    elif h * w < min_pixels:
        scale = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * scale / factor) * factor
        w = math.ceil(width * scale / factor) * factor
    h, w = max(h, factor), max(w, factor)
    if h * w > max_pixels:
        raise ValueError("Image aspect ratio and patch rounding exceed max_pixels")
    return h, w


def token_grid(gh, gw, merge=2):
    """(rows, cols) of the image's pad tokens (hy_v4.py:386-401): newline column included."""
    if gh % merge or gw % merge:
        raise ValueError("Vision grid must be divisible by its spatial merge factor")
    return gh // merge, gw // merge + 1


def token_expansion(gh, gw, tokens=TokenIds(), merge=2):
    """The image's prompt span: start + rows * cols pads + end (hy_v4.py:517-520,
    mm_preprocess.py:259-265)."""
    rows, cols = token_grid(gh, gw, merge)
    return [tokens.start] + [tokens.pad] * (rows * cols) + [tokens.end]


def _cubic_aa_filter(x):
    """torch's antialiased bicubic filter (Keys, a = -0.5, the filter Pillow uses)."""
    a = -0.5
    x = np.abs(x)
    near = ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    far = ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a
    return np.where(x < 1.0, near, np.where(x < 2.0, far, 0.0))


def aa_bicubic_matrix(in_size, out_size):
    """[out, in] float64 weights of torch's antialiased bicubic resize along one axis
    (align_corners False, no scale_factor: scale = in / out), each row normalised to sum 1."""
    scale = in_size / out_size
    support = 2.0 * scale if scale >= 1.0 else 2.0
    invscale = 1.0 / scale if scale >= 1.0 else 1.0
    max_interp = int(math.ceil(support)) * 2 + 1
    mat = np.zeros((out_size, in_size), dtype=np.float64)
    for i in range(out_size):
        center = scale * (i + 0.5)
        xmin = max(int(center - support + 0.5), 0)
        xsize = min(int(center + support + 0.5), in_size) - xmin
        xsize = min(max(xsize, 0), max_interp)
        j = np.arange(xsize, dtype=np.float64)
        w = _cubic_aa_filter((j + xmin - center + 0.5) * invscale)
        total = w.sum()
        if total != 0.0:
            w = w / total
        mat[i, xmin:xmin + xsize] = w
    return mat


def resize_bicubic_aa_f64(img_hwc_u8, out_h, out_w):
    """Antialiased bicubic resize in float64 (values before clamping and rounding), [H, W, C]."""
    src = img_hwc_u8.astype(np.float64)
    h, w = src.shape[:2]
    out = src
    if out_w != w:
        out = np.einsum("ow,hwc->hoc", aa_bicubic_matrix(w, out_w), out)
    if out_h != h:
        out = np.einsum("oh,hwc->owc", aa_bicubic_matrix(h, out_h), out)
    return out


def preprocess(img_hwc_u8, proc=ProcessorParams()):
    """vLLM's Python image processor mirrored in float64 (hy_v4.py:123-176).

    Returns the resized uint8 image [H, W, 3], pixel_values in float64 and in float32 (the
    processor's dtype), their BF16 rounding (the tower's input), grid (1, H/16, W/16) and the
    resize flag. A resize, when one is needed, is computed in float64 and then clamped to
    [0, 255] and rounded half to even, as torchvision's float path does."""
    if img_hwc_u8.dtype != np.uint8 or img_hwc_u8.ndim != 3 or img_hwc_u8.shape[2] != 3:
        raise ValueError("expected an RGB uint8 image [H, W, 3]")
    h0, w0 = img_hwc_u8.shape[:2]
    factor = proc.patch * proc.merge
    h, w = smart_resize(h0, w0, factor, proc.min_pixels, proc.max_pixels)
    if (h, w) == (h0, w0):
        resized = img_hwc_u8.copy()  # torchvision returns the input unchanged
    else:
        resized = np.clip(np.rint(resize_bicubic_aa_f64(img_hwc_u8, h, w)), 0, 255).astype(np.uint8)
    # Fused rescale and normalise: mean / rescale and std / rescale as float32 tensors
    # (transformers TorchvisionBackend._fuse_mean_std_and_rescale_factor), then (x - mean) / std.
    inv = np.float32(1.0 / proc.rescale)
    mean = np.array(proc.mean, dtype=np.float32) * inv
    std = np.array(proc.std, dtype=np.float32) * inv
    chw = resized.transpose(2, 0, 1).astype(np.float64)
    norm64 = (chw - mean.astype(np.float64)[:, None, None]) / std.astype(np.float64)[:, None, None]
    pv64 = patchify(norm64, proc.patch)
    # float32 division of exact float32 operands is correctly rounded, and rounding the float64
    # quotient to float32 gives the same value (53 >= 2 * 24 + 2), so this equals vLLM's float32.
    pv32 = pv64.astype(np.float32)
    pv_bf16 = torch.from_numpy(pv32).to(torch.bfloat16)
    return {
        "orig_hw": (h0, w0), "hw": (h, w), "resized": (h, w) != (h0, w0), "resized_u8": resized,
        "pixel_values_f64": pv64, "pixel_values_f32": pv32, "pixel_values_bf16": pv_bf16,
        "grid": (1, h // proc.patch, w // proc.patch),
    }


def patchify(chw, patch):
    """[C, H, W] -> [P, C*patch*patch], patches row-major over (h, w), each channel first
    (hy_v4.py:57-72 with t = 1)."""
    c, h, w = chw.shape
    if h % patch or w % patch:
        raise ValueError("Image dimensions must be divisible by patch_size")
    return (chw.reshape(c, h // patch, patch, w // patch, patch)
            .transpose(1, 3, 0, 2, 4).reshape(-1, c * patch * patch))


def normalisation_double_rounding_check(proc=ProcessorParams()):
    """For all 256 levels: BF16 of vLLM's float32 value equals BF16 of the float64 value."""
    inv = np.float32(1.0 / proc.rescale)
    out = {}
    for ch in range(3):
        mean = np.float32(proc.mean[ch]) * inv
        std = np.float32(proc.std[ch]) * inv
        x = np.arange(256, dtype=np.float64)
        q64 = (x - float(mean)) / float(std)
        q32 = ((x.astype(np.float32) - mean) / std).astype(np.float32)
        b64 = torch.from_numpy(q64).to(torch.bfloat16)
        b32 = torch.from_numpy(q32).to(torch.bfloat16)
        out[ch] = {"f32_equals_rounded_f64": bool(np.array_equal(q64.astype(np.float32), q32)),
                   "bf16_mismatches": int((b64 != b32).sum())}
    return out


# ----------------------------------------------------------------------------- variants

@dataclass(frozen=True)
class Variant:
    name: str = "truth"
    mode: str = "f64"               # f64 | emu_vllm | emu_ours
    pos_scale: str = "h+0.1"        # h+0.1 (vision.py:168-171) | h (control 1)
    align_corners: bool = False     # control 2: True
    pos_rows: str = "skip_first"    # weight[1:] (vision.py:159) | drop_last: weight[:-1] (control 3)
    gelu: str = "erf"               # erf | tanh (control 4)
    ln_eps: float = 0.0             # 0 -> config eps; control 5: 1e-6
    merger_k_order: str = "c_ky_kx"  # c_ky_kx (Conv2d) | ky_kx_c_unreordered (control 6)
    newline: str = "row_end"        # row_end | row_start (control 7a) | missing (control 7b)
    patch_inner: str = "yx"         # yx: c*256 + y*16 + x | xy (control 8a)
    patch_order: str = "row_major"  # row_major | col_major (control 8b)
    heads: int = 0                  # 0 -> config heads; control 9: 12 (12 x 128)


TRUTH = Variant()
EMU_VLLM = Variant(name="emu_vllm", mode="emu_vllm")
EMU_OURS = Variant(name="emu_ours", mode="emu_ours")

# The nine controls; 7 and 8 have two readings each.
CONTROLS = {
    "c1_interp_scale_h_over_edge": Variant(name="c1_interp_scale_h_over_edge", pos_scale="h"),
    "c2_align_corners_true": Variant(name="c2_align_corners_true", align_corners=True),
    "c3_pos_rows_drop_last": Variant(name="c3_pos_rows_drop_last", pos_rows="drop_last"),
    "c4_gelu_tanh": Variant(name="c4_gelu_tanh", gelu="tanh"),
    "c5_ln_eps_1e-6": Variant(name="c5_ln_eps_1e-6", ln_eps=1e-6),
    "c6_merger_k_order_unreordered": Variant(name="c6_merger_k_order_unreordered",
                                             merger_k_order="ky_kx_c_unreordered"),
    "c7a_newline_row_start": Variant(name="c7a_newline_row_start", newline="row_start"),
    "c7b_newline_missing": Variant(name="c7b_newline_missing", newline="missing"),
    "c8a_patch_inner_xy": Variant(name="c8a_patch_inner_xy", patch_inner="xy"),
    "c8b_patch_order_col_major": Variant(name="c8b_patch_order_col_major", patch_order="col_major"),
    "c9_heads_12x128": Variant(name="c9_heads_12x128", heads=12),
}
MERGER_ONLY_CONTROLS = ("c6_merger_k_order_unreordered", "c7a_newline_row_start", "c7b_newline_missing")


def with_mode(variant, mode):
    return replace(variant, mode=mode)


# ----------------------------------------------------------------------------- forward

def bf16_round(x):
    """Round to the nearest BF16 value (ties to even), keep the dtype."""
    return x.to(torch.bfloat16).to(x.dtype)


def _rounder(mode):
    if mode == "f64":
        return lambda x: x
    return bf16_round


def position_embedding(table, gh, gw, edge, variant):
    """Interpolated position embedding [gh*gw, D] in the table's dtype (vision.py:154-178).

    torch.nn.functional.interpolate with a scale_factor and recompute_scale_factor unset maps
    output index i to source max((i + 0.5) / s - 0.5, 0) with s the given factor, not edge / h;
    the output size floor(edge * s) is h.

    Grids with exactly one side equal to the table's edge (an image side of 2048 pixels): torch's
    CPU kernel copies along a dimension whose size is unchanged (compute_source_index_and_lambda),
    while its CUDA kernel only copies when the whole size is unchanged
    (upsample_bilinear2d_out_cuda_template) and otherwise interpolates with 1 / s on both axes.
    The reference engine runs on CUDA, so this oracle follows the CUDA rule there and uses the
    written-out formula instead of torch's CPU kernel (bilinear_reference)."""
    rows = table[1:] if variant.pos_rows == "skip_first" else table[:-1]
    d = table.shape[1]
    if not variant.align_corners and (gh == edge) != (gw == edge):
        np_dtype = np.float64 if table.dtype == torch.float64 else np.float32
        scale_mode = "h+0.1" if variant.pos_scale == "h+0.1" else "h"
        out = bilinear_reference(rows.numpy(), gh, gw, edge, scale_mode=scale_mode, dtype=np_dtype)
        return torch.from_numpy(out).to(table.dtype)
    grid = rows.reshape(1, edge, edge, d).permute(0, 3, 1, 2)
    if variant.pos_scale == "h+0.1":
        sf = ((gh + 0.1) / edge, (gw + 0.1) / edge)
    else:
        sf = (gh / edge, gw / edge)
    out = F.interpolate(grid, scale_factor=sf, mode="bilinear", align_corners=variant.align_corners)
    if tuple(out.shape[-2:]) != (gh, gw):
        raise ValueError(f"interpolated grid {tuple(out.shape[-2:])} != {(gh, gw)}")
    return out.flatten(2).transpose(1, 2)[0].contiguous()


def bilinear_reference(table_rows, gh, gw, edge, scale_mode="h+0.1", dtype=np.float64):
    """The same interpolation written out (align_corners False), for the selftest and for the
    Rust port: src = max(r * (i + 0.5) - 0.5, 0) with r = 1 / s, i0 = min(floor(src), edge - 1),
    i1 = i0 + 1 unless i0 is the last row, lambda = src - i0;
    out = (1 - ly) * ((1 - lx) * t00 + lx * t01) + ly * ((1 - lx) * t10 + lx * t11).
    A grid equal to the table (h = w = edge) is a plain copy on CPU and CUDA alike; that case is
    handled by torch in position_embedding, not here."""
    d = table_rows.shape[1]
    t = table_rows.reshape(edge, edge, d).astype(dtype)

    def axis(n):
        s = (n + 0.1) / edge if scale_mode == "h+0.1" else n / edge
        r = dtype(1.0 / s)
        i = np.arange(n, dtype=dtype)
        src = np.maximum(r * (i + dtype(0.5)) - dtype(0.5), dtype(0.0))
        i0 = np.minimum(np.floor(src).astype(np.int64), edge - 1)
        lam = np.clip(src - i0.astype(dtype), 0, 1).astype(dtype)
        i1 = np.where(i0 < edge - 1, i0 + 1, i0)
        return i0, i1, lam

    y0, y1, ly = axis(gh)
    x0, x1, lx = axis(gw)
    ly = ly[:, None, None]
    lx = lx[None, :, None]
    one = dtype(1.0)
    top = (one - lx) * t[y0][:, x0] + lx * t[y0][:, x1]
    bot = (one - lx) * t[y1][:, x0] + lx * t[y1][:, x1]
    return ((one - ly) * top + ly * bot).reshape(gh * gw, d)


def layer_norm(x, w, b, eps):
    mu = x.mean(-1, keepdim=True)
    xc = x - mu
    var = (xc * xc).mean(-1, keepdim=True)
    return xc * torch.rsqrt(var + eps) * w + b


def gelu(x, kind):
    return F.gelu(x, approximate="none" if kind == "erf" else "tanh")


def attention(q, k, v, heads, mode):
    """Non-causal softmax(q k^T / sqrt(hd)) v over one image, heads concatenated [P, heads*hd].
    In the emulations the probabilities exp(s - max) are rounded to BF16 before P.V and the row
    sum stays float32, as flash attention kernels do."""
    p_rows, d = q.shape
    hd = d // heads
    scale = hd ** -0.5
    out = torch.empty_like(q)
    for h in range(heads):
        sl = slice(h * hd, (h + 1) * hd)
        s = (q[:, sl] @ k[:, sl].T) * scale
        s = s - s.amax(-1, keepdim=True)
        p = torch.exp(s)
        denom = p.sum(-1, keepdim=True)
        if mode != "f64":
            p = bf16_round(p)
        out[:, sl] = (p @ v[:, sl]) / denom
        del s, p
    return out


def apply_patch_controls(pv, gh, gw, variant, cfg):
    if variant.patch_inner == "xy":
        p = cfg.patch
        pv = pv.reshape(-1, cfg.channels, p, p).transpose(2, 3).reshape(-1, cfg.channels * p * p)
    if variant.patch_order == "col_major":
        pv = pv.reshape(gh, gw, -1).transpose(0, 1).reshape(gh * gw, -1)
    return pv.contiguous()


def embeddings(params, pv, gh, gw, variant, rec):
    """Patch embedding plus interpolated position embedding (vision.py:147-183)."""
    cfg, mode = params.cfg, variant.mode
    rnd = _rounder(mode)
    x = apply_patch_controls(pv, gh, gw, variant, cfg)
    acc = x @ params.patch_w.T
    pos = position_embedding(params.pos_table, gh, gw, cfg.position_edge, variant)
    if mode == "f64":
        patch = acc + params.patch_b
        hidden = patch + pos
        rec("embed.pos", pos)
    else:
        pos_bf = rnd(pos)  # F32 interpolation, then .to(BF16) (vision.py:176)
        rec("embed.pos_f32", pos)
        rec("embed.pos_bf16", pos_bf)
        if mode == "emu_vllm":
            # Conv2d on CUDA: the convolution lands in BF16, then the bias is added in BF16
            # (PyTorch's _convolution adds it after cudnn_convolution, aten/src/ATen/native/
            # Convolution.cpp), then patches + pos (vision.py:183).
            patch = rnd(rnd(acc) + params.patch_b)
            hidden = rnd(patch + pos_bf)
        else:
            # Planned hy4 GEMM: bias and position (beta = 1) in one epilogue, one rounding.
            patch = rnd(acc + params.patch_b)
            hidden = rnd(acc + params.patch_b + pos_bf)
    rec("embed.patch", patch)
    rec("embed.out", hidden)
    return hidden


def block(params, layer, x, variant, rec, idx):
    """One pre-LN block (vision.py:114-128)."""
    cfg, mode = params.cfg, variant.mode
    rnd = _rounder(mode)
    eps = variant.ln_eps or cfg.eps
    heads = variant.heads or cfg.heads
    keep = idx in INTERMEDIATE_BLOCKS
    tag = f"block.{idx:02d}."

    def r(name, t):
        if keep:
            rec(tag + name, t)

    h1 = rnd(layer_norm(x, layer["ln1_w"], layer["ln1_b"], eps))
    r("ln1", h1)
    q = rnd(h1 @ layer["wq"].T + layer["bq"])
    k = rnd(h1 @ layer["wk"].T + layer["bk"])
    v = rnd(h1 @ layer["wv"].T + layer["bv"])
    r("q", q)
    r("k", k)
    r("v", v)
    att = rnd(attention(q, k, v, heads, mode))
    del q, k, v
    r("attn", att)
    o = att @ layer["wo"].T + layer["bo"]
    if mode == "emu_ours":
        x1 = rnd(o + x)  # o_proj with bias and residual in one epilogue
        r("o_proj", rnd(o))
    else:
        o = rnd(o)
        r("o_proj", o)
        x1 = rnd(x + o)
    r("resid1", x1)
    h2 = rnd(layer_norm(x1, layer["ln2_w"], layer["ln2_b"], eps))
    r("ln2", h2)
    f = rnd(h2 @ layer["w1"].T + layer["b1"])
    r("fc1", f)
    g = rnd(gelu(f, variant.gelu))
    del f
    r("gelu", g)
    m = g @ layer["w2"].T + layer["b2"]
    del g
    if mode == "emu_ours":
        x2 = rnd(m + x1)
        r("fc2", rnd(m))
    else:
        m = rnd(m)
        r("fc2", m)
        x2 = rnd(x1 + m)
    rec(tag + "out", x2)
    return x2


def merger(params, tower, gh, gw, variant, rec):
    """RMSNorm -> 2x2 conv -> GELU -> 1x1 conv -> newline column (vision.py:240-279), with the
    convolutions written as GEMMs over (c, ky, kx), the Conv2d weight's own order."""
    cfg, mode = params.cfg, variant.mode
    rnd = _rounder(mode)
    d = cfg.hidden
    x = tower
    y = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + cfg.eps)
    if mode == "emu_vllm":
        # vLLM's native RMSNorm: normalised value to BF16, then times the BF16 weight in BF16
        # (vllm/ir/ops/layernorm.py:14-21).
        y = rnd(rnd(y) * params.norm_w)
    else:
        y = rnd(y * params.norm_w)
    rec("merger.rmsnorm", y)
    rows, cols0 = gh // cfg.merge, gw // cfg.merge
    blocks = y.reshape(rows, cfg.merge, cols0, cfg.merge, d)  # [i, ky, j, kx, c]
    if variant.merger_k_order == "c_ky_kx":
        a = blocks.permute(0, 2, 4, 1, 3).reshape(rows * cols0, d * cfg.merge ** 2)
    else:
        # Control 6: the activations gathered as (ky, kx, c), two contiguous row segments per
        # output token, multiplied by the weight in its stored (c, ky, kx) order.
        a = blocks.permute(0, 2, 1, 3, 4).reshape(rows * cols0, d * cfg.merge ** 2)
    acc = a @ params.c1_w.T
    del a
    c1 = rnd(rnd(acc) + params.c1_b) if mode == "emu_vllm" else rnd(acc + params.c1_b)
    rec("merger.conv1", c1)
    gl = rnd(gelu(c1, variant.gelu))
    rec("merger.gelu", gl)
    acc = gl @ params.c2_w.T
    c2 = rnd(rnd(acc) + params.c2_b) if mode == "emu_vllm" else rnd(acc + params.c2_b)
    rec("merger.conv2", c2)
    grid = c2.reshape(rows, cols0, cfg.out_hidden)
    nl = params.newline.reshape(1, 1, -1).expand(rows, 1, cfg.out_hidden).to(grid.dtype)
    if variant.newline == "row_end":
        out = torch.cat((grid, nl), dim=1)
    elif variant.newline == "row_start":
        out = torch.cat((nl, grid), dim=1)
    else:
        out = grid
    out = out.reshape(-1, cfg.out_hidden).contiguous()
    rec("merger.out", out)
    return out


def vit_forward(params, pixel_values, gh, gw, variant, rec=None, tower=None):
    """Patch embedding, the blocks and the merger for one image; returns (tower, merger output).

    pixel_values: [gh*gw, C*p*p] in params.dtype holding the BF16-rounded processor output.
    rec(name, tensor) receives every stage (see README for the names). tower: start from a
    given tower output (controls that only change the merger)."""
    rec = rec or (lambda name, t: None)
    if pixel_values.dtype != params.dtype:
        raise ValueError("pixel_values dtype must match the parameters")
    if variant.mode == "f64" and params.dtype != torch.float64:
        raise ValueError("f64 mode needs float64 parameters")
    if variant.mode != "f64" and params.dtype != torch.float32:
        raise ValueError("emulation modes need float32 parameters")
    if tower is None:
        hidden = embeddings(params, pixel_values, gh, gw, variant, rec)
        for i, layer in enumerate(params.layers):
            hidden = block(params, layer, hidden, variant, rec, i)
        tower = hidden
    out = merger(params, tower, gh, gw, variant, rec)
    return tower, out


# ----------------------------------------------------------------------------- mRoPE (record)

def mrope_positions(input_ids, gh, gw, tokens=TokenIds(), merge=2):
    """Positions [3, L] and delta for a prompt with one image, the image branch of
    vllm/models/hy_v4/nvidia/vl_model.py:247-338 (cat_extra_token 0)."""
    n = len(input_ids)
    pos = np.tile(np.arange(n, dtype=np.int64), (3, 1))
    starts = [i for i, t in enumerate(input_ids) if t == tokens.start]
    ends = [i for i, t in enumerate(input_ids) if t == tokens.end]
    if len(starts) != 1 or len(ends) != 1:
        raise ValueError("this record handles exactly one image")
    rows, cols = token_grid(gh, gw, merge)
    marker = starts[0]
    begin = marker + 1
    count = rows * cols
    if ends[0] != begin + count or any(t != tokens.pad for t in input_ids[begin:begin + count]):
        raise ValueError("image placeholders do not match the grid")
    s = begin  # positions of the text up to and including the start marker are 0..marker
    pos[:, :begin] = np.arange(begin)
    pos[0, begin:begin + count] = s
    pos[1, begin:begin + count] = np.repeat(np.arange(rows), cols) + s
    pos[2, begin:begin + count] = np.tile(np.arange(cols), rows) + s
    s += max(rows, cols)
    tail = begin + count
    pos[:, tail:] = np.arange(n - tail) + s
    return pos, int(pos.max()) + 1 - n


# ----------------------------------------------------------------------------- metrics

def compare(y, t):
    """Distance of y from the truth t ([N, D] or [D]); per-row arrays for offline judging.

    rel_l2 per row = |y_i - t_i| / |t_i|; cos is over all elements; p50 / p99 by numpy's
    linear-interpolation percentile over the rows."""
    if tuple(y.shape) != tuple(t.shape):
        return {"shape_mismatch": [list(y.shape), list(t.shape)]}, None
    y = y.double().reshape(-1, y.shape[-1])
    t = t.double().reshape(-1, t.shape[-1])
    d = y - t
    tn = t.norm(dim=-1)
    rel = (d.norm(dim=-1) / tn.clamp_min(1e-300)).numpy()
    yn = y.norm(dim=-1)
    row_cos = ((y * t).sum(-1) / (yn * tn).clamp_min(1e-300)).numpy()
    cos = float((y * t).sum() / (y.norm() * t.norm()))
    s = {
        "cos": cos,
        "one_minus_cos": 1.0 - cos,
        "rel_fro": float(d.norm() / t.norm()),
        "rel_p50": float(np.percentile(rel, 50)),
        "rel_p99": float(np.percentile(rel, 99)),
        "rel_max": float(rel.max()),
        "row_cos_min": float(row_cos.min()),
        "max_abs": float(d.abs().max()),
        "rows": int(rel.shape[0]),
    }
    return s, rel.astype(np.float32)


def projection(y, t, c):
    """Component of y's error along a control's own error direction: alpha = <y - t, c - t> /
    |c - t|^2 (1 for the control itself, about 0 for an implementation whose error is unrelated
    to that control), and rho, the cosine between the two error vectors. A systematic error far
    below the BF16 noise of a single row still shows here, because random noise has almost no
    component along one fixed direction of millions of elements."""
    if tuple(y.shape) != tuple(t.shape) or tuple(c.shape) != tuple(t.shape):
        return None
    e = (y.double() - t.double()).reshape(-1)
    dc = (c.double() - t.double()).reshape(-1)
    n2 = float(dc @ dc)
    if n2 == 0.0:
        return None
    dot = float(e @ dc)
    en = float(e.norm())
    return {"alpha": dot / n2, "rho": dot / (en * math.sqrt(n2)) if en > 0 else 0.0,
            "control_rel_fro": math.sqrt(n2) / float(t.double().norm())}


def array_sha256(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.tobytes()).hexdigest()


def to_storage(t, kind):
    """numpy array for a stored tensor: float64, float32, bf16 (BF16 bit patterns as uint16),
    uint8 or int64."""
    if kind == "float64":
        return t.detach().to(torch.float64).contiguous().numpy()
    if kind == "float32":
        return t.detach().to(torch.float32).contiguous().numpy()
    if kind == "bf16":
        return t.detach().to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint16)
    raise ValueError(kind)


def matmul_precision_guard():
    """Refuse to run if float32 matmul does not behave as IEEE float32 (oneDNN BF16/TF32
    down-conversion would silently change the emulations)."""
    torch.set_float32_matmul_precision("highest")
    g = torch.Generator().manual_seed(7)
    a = torch.randn(256, 512, generator=g, dtype=torch.float64)
    b = torch.randn(512, 256, generator=g, dtype=torch.float64)
    ref = a @ b
    got = (a.float() @ b.float()).double()
    rel = float((got - ref).norm() / ref.norm())
    if rel > 1e-5:
        raise RuntimeError(f"float32 matmul relative error {rel:.2e}: not IEEE float32")
    return rel
