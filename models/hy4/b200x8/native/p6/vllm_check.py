"""Cross-check of the Hy4 ViT CPU oracle against vLLM's own Python code, on the CPU (P6 S1).

Test only. Run it with the interpreter of a vLLM environment at the pinned commit (5790aa81); it
reads that vLLM, never installs or changes anything in it, and never touches a GPU.

Checks:
  processor  HYV4VLProcessor.from_pretrained(checkpoint) (vllm/transformers_utils/processors/
             hy_v4.py:471-506) on the synthetic images: pixel_values, image_grid_thw and the
             prompt expansion of one image placeholder, against the oracle's float64 mirror.
  module     HYV4VisionTransformer (vllm/models/hy_v4/nvidia/vision.py:282-404) built on the CPU
             in float64 and in BF16, the vit.* tensors loaded through its own load_weights
             (vision.py:475-493, q/k/v packed into qkv), forward hooks on every stage; against
             the oracle's float64 truth and BF16 emulation of the same image (the float64 module
             gets the BF16-rounded pixels, as the truth does; its position interpolation and its
             native RMSNorm still run in float32, vision.py:160 and vllm/ir/ops/layernorm.py:15);
             also the projections of its error on the oracle's float64 control directions.
  pos        compute_pos_embeds (vision.py:154-178) in float32 and BF16 against the oracle,
             bitwise, also on the edge grids.
  mrope      get_mrope_input_positions (vllm/models/hy_v4/nvidia/vl_model.py:247-338), called
             unbound, against the oracle's record.

What it changes at run time, in memory only, to run vLLM's CUDA-platform code on the CPU:
  1. vllm.model_executor.models.vision.get_multimodal_config returns a MultiModalConfig with
     mm_encoder_attn_backend TORCH_SDPA and mm_encoder_tp_mode "data" (vision.py:100-156); the
     reference on B200 selects FA4 instead.
  2. vllm.utils.torch_utils.PIN_MEMORY = False (pinned host memory needs a GPU).
  3. MMEncoderAttention's vit_torch_sdpa_wrapper is pointed at the Python body of the custom op
     (vllm/v1/attention/ops/vit_attn_wrappers.py:272-301), which is registered for CUDA only.
  4. A one-process gloo group (world size 1) so the parallel linear layers can be built.

Usage: python -I vllm_check.py --ckpt DIR --out DIR [--image A] [--threads 16]
English-only code (gate: scripts/check-code-english.sh).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import synth_images  # noqa: E402
import vit_oracle as vo  # noqa: E402


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def vllm_source_commit():
    import vllm
    root = os.path.dirname(os.path.dirname(os.path.abspath(vllm.__file__)))
    try:
        out = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=30)
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def check_processor(ckpt, names, proc_params, tokens):
    from vllm.transformers_utils.processors.hy_v4 import HYV4VLProcessor
    proc = HYV4VLProcessor.from_pretrained(ckpt)
    images = synth_images.standard_images()
    res = {}
    for name in names:
        img = images[name]
        mine = vo.preprocess(img, proc_params)
        out = proc.image_processor(images=[img], return_tensors="pt")
        pv = out["pixel_values"].reshape(-1, 768).float().numpy()
        grid = out["image_grid_thw"][0].tolist()
        # Bytes behind the processor's values: x = 127.5 * v + 127.5.
        theirs_u8 = np.rint(pv.astype(np.float64) * 127.5 + 127.5).astype(np.int64)
        mine_u8 = np.rint(mine["pixel_values_f64"] * 127.5 + 127.5).astype(np.int64)
        du8 = np.abs(theirs_u8 - mine_u8)
        same_shape = pv.shape == mine["pixel_values_f32"].shape
        bf_theirs = torch.from_numpy(pv).to(torch.bfloat16)
        enc = proc(images=[img], text=[proc.get_placeholder("image")])
        ids = enc["input_ids"][0]
        ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        _, gh, gw = mine["grid"]
        want = vo.token_expansion(gh, gw, tokens)
        res[name] = {
            "grid_vllm": grid, "grid_oracle": list(mine["grid"]),
            "pixel_values_shape_equal": same_shape,
            "pixel_values_f32_bitwise_equal": bool(same_shape and np.array_equal(pv, mine["pixel_values_f32"])),
            "pixel_values_bf16_bitwise_equal": bool(same_shape and torch.equal(bf_theirs, mine["pixel_values_bf16"])),
            "resized_bytes_differ": int((du8 != 0).sum()) if same_shape else None,
            "resized_bytes_max_diff": int(du8.max()) if same_shape else None,
            "resized_bytes_total": int(du8.size),
            "prompt_ids_equal": ids == want, "prompt_len_vllm": len(ids), "prompt_len_oracle": len(want),
        }
        _log(f"processor {name}: {res[name]}")
    return res


def build_module(cfg_hf, dtype):
    """vLLM's HYV4VisionTransformer on the CPU (see the module docstring for the patches)."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.multimodal import MultiModalConfig
    import vllm.model_executor.models.vision as vvision
    import vllm.utils.torch_utils as vtu
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.distributed.parallel_state import model_parallel_is_initialized

    mm = MultiModalConfig(mm_encoder_attn_backend="TORCH_SDPA", mm_encoder_tp_mode="data")
    vvision.get_multimodal_config = lambda: mm
    vtu.PIN_MEMORY = False
    import vllm.model_executor.layers.attention.mm_encoder_attention as mea
    import vllm.v1.attention.ops.vit_attn_wrappers as vaw
    mea.vit_torch_sdpa_wrapper = vaw.torch_sdpa_wrapper
    vcfg = VllmConfig()
    ctx = set_current_vllm_config(vcfg)
    ctx.__enter__()
    if not model_parallel_is_initialized():
        init_path = os.path.join(os.environ.get("TMPDIR", "."), f"p6-vllm-check-dist-{os.getpid()}")
        init_distributed_environment(world_size=1, rank=0, distributed_init_method=f"file://{init_path}",
                                     local_rank=0, backend="gloo")
        initialize_model_parallel(1, 1)
    from vllm.models.hy_v4.nvidia.vision import HYV4VisionTransformer
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        m = HYV4VisionTransformer(cfg_hf.vision_config, quant_config=None, prefix="visual")
    finally:
        torch.set_default_dtype(old)
    return m.eval(), vcfg


def load_into(m, raw):
    loaded = m.load_weights((k[len("vit."):], v) for k, v in raw.items())
    params = {n for n, _ in m.named_parameters()}
    return {"loaded": len(loaded), "params": len(params), "missing": sorted(params - loaded)[:5]}


def attach_hooks(m, store):
    def first(o):
        return o[0] if isinstance(o, tuple) else o

    def put(name, fn):
        def hook(_mod, _inp, out):
            store[name] = fn(first(out)).detach().clone()
        return hook

    flat = lambda t: t.reshape(-1, t.shape[-1])  # noqa: E731
    nchw = lambda t: t.permute(0, 2, 3, 1).reshape(-1, t.shape[1])  # noqa: E731
    hs = [m.embeddings.patch_embedding.register_forward_hook(put("embed.patch", lambda t: t.reshape(t.shape[0], -1))),
          m.embeddings.register_forward_hook(put("embed.out", flat))]
    for i, layer in enumerate(m.layers):
        hs.append(layer.register_forward_hook(put(f"block.{i:02d}.out", flat)))
        if i in vo.INTERMEDIATE_BLOCKS:
            tag = f"block.{i:02d}."
            hs.append(layer.input_layernorm.register_forward_hook(put(tag + "ln1", flat)))
            hs.append(layer.self_attn.attn.register_forward_hook(put(tag + "attn", flat)))
            hs.append(layer.self_attn.o_proj.register_forward_hook(put(tag + "o_proj", flat)))
            hs.append(layer.post_attention_layernorm.register_forward_hook(put(tag + "ln2", flat)))
            hs.append(layer.mlp.dense_h_to_4h.register_forward_hook(put(tag + "fc1", flat)))
            # mlp.act_fn is one GELU instance shared by every layer (get_act_fn returns the cached
            # registry entry, vllm/model_executor/layers/activation.py:829-842): a hook on it would
            # fire 40 times. The GELU output is taken as fc2's input instead.
            def gelu_hook(_mod, inp, tag=tag):
                store[tag + "gelu"] = inp[0].detach().clone().reshape(-1, inp[0].shape[-1])
            hs.append(layer.mlp.dense_4h_to_h.register_forward_pre_hook(gelu_hook))
            hs.append(layer.mlp.dense_4h_to_h.register_forward_hook(put(tag + "fc2", flat)))

            def qkv_hook(_mod, _inp, out, tag=tag):
                q, k, v = first(out).detach().clone().reshape(-1, first(out).shape[-1]).chunk(3, dim=-1)
                store[tag + "q"], store[tag + "k"], store[tag + "v"] = q, k, v
            hs.append(layer.self_attn.qkv.register_forward_hook(qkv_hook))
    p = m.perceive
    hs += [p.norm.register_forward_hook(put("merger.rmsnorm", flat)),
           p.proj[0].register_forward_hook(put("merger.conv1", nchw)),
           p.proj[1].register_forward_hook(put("merger.gelu", nchw)),
           p.proj[2].register_forward_hook(put("merger.conv2", nchw)),
           p.register_forward_hook(put("merger.out", flat))]
    return hs


def compare_all(got, ref):
    out = {}
    for k, t in got.items():
        if k in ref:
            s, _ = vo.compare(t, ref[k])
            out[k] = s
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", default=os.environ.get("HY4_P6_CKPT"), required=os.environ.get("HY4_P6_CKPT") is None)
    ap.add_argument("--out", default=os.environ.get("HY4_P6_OUT"), required=os.environ.get("HY4_P6_OUT") is None)
    ap.add_argument("--image", default="A", help="image for the module check")
    ap.add_argument("--processor-images", default="A,B,C")
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    vo.matmul_precision_guard()
    os.makedirs(args.out, exist_ok=True)
    cfg, proc_params, tokens, cfg_files = vo.load_config(args.ckpt)
    report = {"vllm_source_commit": vllm_source_commit(), "checkpoint_files_sha256": cfg_files,
              "runtime_patches": ["models.vision.get_multimodal_config -> TORCH_SDPA, tp mode data",
                                  "utils.torch_utils.PIN_MEMORY = False",
                                  "mm_encoder_attention.vit_torch_sdpa_wrapper -> vit_attn_wrappers.torch_sdpa_wrapper",
                                  "gloo process group of world size 1"]}
    _log(f"vLLM source commit {report['vllm_source_commit']}")
    report["processor"] = check_processor(args.ckpt, [n for n in args.processor_images.split(",") if n],
                                          proc_params, tokens)

    from vllm.transformers_utils.configs.hy_v4 import HYV4VLConfig
    cfg_hf = HYV4VLConfig.from_pretrained(args.ckpt)
    raw, wdigest = vo.load_vit_weights(args.ckpt, cfg)
    report["weights"] = wdigest
    img = synth_images.standard_images()[args.image]
    pre = vo.preprocess(img, proc_params)
    _, gh, gw = pre["grid"]
    grid = [[1, gh, gw]]
    pv32 = torch.from_numpy(pre["pixel_values_f32"])

    # Oracle truth and emulation, in this process.
    p64 = vo.make_params(raw, cfg, torch.float64)
    truth, emu = {}, {}
    pv64 = pre["pixel_values_bf16"].double()
    tower64, _ = vo.vit_forward(p64, pv64, gh, gw, vo.TRUTH, lambda k, t: truth.__setitem__(k, t))
    # Float64 control directions at the projection stages, to project vLLM's BF16 error on them.
    proj_stages = ("embed.out", "block.00.out", "block.01.out", "block.20.out", "block.39.out", "merger.out")
    directions = {}
    for cname, cvar in vo.CONTROLS.items():
        got_c = {}
        vo.vit_forward(p64, pv64, gh, gw, cvar, lambda k, t, g=got_c: g.__setitem__(k, t) if k in proj_stages else None,
                       tower=tower64 if cname in vo.MERGER_ONLY_CONTROLS else None)
        directions[cname] = got_c
    del p64
    p32 = vo.make_params(raw, cfg, torch.float32)
    vo.vit_forward(p32, pre["pixel_values_bf16"].float(), gh, gw, vo.EMU_VLLM, lambda k, t: emu.__setitem__(k, t))
    _log("oracle truth and emu_vllm computed")

    modules = {}
    for label, dtype in (("float64", torch.float64), ("bf16", torch.bfloat16)):
        t0 = time.time()
        m, _ = build_module(cfg_hf, dtype)
        info = load_into(m, raw)
        got = {}
        hooks = attach_hooks(m, got)
        # The BF16 module rounds the float32 pixels itself (IdentityInputNorm); the float64 module
        # would not, so it gets the BF16-rounded values the truth uses.
        pix = pv32 if dtype == torch.bfloat16 else pre["pixel_values_bf16"].float()
        with torch.no_grad():
            outs = m(pix, grid)
        for h in hooks:
            h.remove()
        entry = {"load": info, "attn_backend": str(m.attn_backend), "seconds": round(time.time() - t0, 1),
                 "outputs": [list(o.shape) for o in outs],
                 "vs_truth": compare_all(got, truth), "vs_oracle_emu_vllm": compare_all(got, emu)}
        if dtype == torch.bfloat16:
            entry["merger_out_sha256_bf16"] = vo.array_sha256(vo.to_storage(got["merger.out"], "bf16"))
        entry["projections"] = {c: {st: pr for st in proj_stages
                                    if st in got and st in d
                                    for pr in [vo.projection(got[st], truth[st], d[st])] if pr is not None}
                                for c, d in directions.items()}
        # Position embedding alone, bitwise against the oracle's float32 path and BF16 rounding.
        pos = {}
        for g in [(gh, gw), (64, 64), (50, 68), (128, 128), (128, 64), (1638, 10)]:
            with torch.no_grad():
                f32 = m.embeddings.compute_pos_embeds([[1, g[0], g[1]]], torch.float32)
                b16 = m.embeddings.compute_pos_embeds([[1, g[0], g[1]]], torch.bfloat16)
            o32 = vo.position_embedding(p32.pos_table, g[0], g[1], cfg.position_edge, vo.EMU_VLLM)
            pos[f"{g[0]}x{g[1]}"] = {"f32_bitwise_equal": bool(torch.equal(f32, o32)),
                                     "f32_values_differ": int((f32 != o32).sum()),
                                     "bf16_bitwise_equal": bool(torch.equal(b16, o32.to(torch.bfloat16))),
                                     "bf16_values_differ": int((b16 != o32.to(torch.bfloat16)).sum()),
                                     "elements": int(o32.numel())}
        entry["pos_embeds"] = pos
        modules[label] = entry
        fin = entry["vs_truth"]["merger.out"]
        _log(f"module {label}: {entry['seconds']} s, load {info}, merger.out vs truth rel_p99 "
             f"{fin['rel_p99']:.3e} 1-cos {fin['one_minus_cos']:.2e}; pos {pos}")
        del m, got
    report["module"] = modules

    # mRoPE positions, vLLM's method called unbound with a stand-in self.
    try:
        from vllm.models.hy_v4.nvidia.vl_model import HYV4VLForConditionalGeneration
        ids = [1000, 1001, 1002] + vo.token_expansion(gh, gw, tokens) + [1003, 1004]
        feat = SimpleNamespace(data={"image_grid_thw": SimpleNamespace(data=torch.tensor([1, gh, gw]))})
        theirs, delta = HYV4VLForConditionalGeneration.get_mrope_input_positions(
            SimpleNamespace(config=cfg_hf), ids, [feat])
        mine, mdelta = vo.mrope_positions(ids, gh, gw, tokens)
        report["mrope"] = {"equal": bool(np.array_equal(theirs.numpy(), mine)) and delta == mdelta,
                           "delta_vllm": delta, "delta_oracle": mdelta}
    except Exception as exc:  # report, do not fail the other checks
        report["mrope"] = {"error": f"{type(exc).__name__}: {exc}"}
    _log(f"mrope {report['mrope']}")
    with open(os.path.join(args.out, "vllm_check.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    _log(f"wrote {os.path.join(args.out, 'vllm_check.json')}")


if __name__ == "__main__":
    main()
