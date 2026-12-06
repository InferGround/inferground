"""Self-test of the Hy4 ViT CPU oracle (P6 S1). CPU only, no checkpoint needed, about a minute.

What it proves:
  1. smart_resize and the token grid reproduce the planned table of sizes and the
     largest pad count 4914 (the enumeration of mm_preprocess.py:69-87);
  2. the float64 antialiased bicubic matrix equals torch's interpolate(antialias=True) in
     float64, for downscales and upscales;
  3. patchify equals the processor's reshape/permute (hy_v4.py:57-72) and the documented
     element index c*256 + y*16 + x;
  4. the position interpolation through torch equals the written-out bilinear formula in
     float64, keeps the grid size for every h up to 2048 patches, and reports how often the
     written-out float32 formula differs from torch's float32 path (information for the port);
  5. on a tiny random model the oracle's float64 forward equals an independent module-style
     reference written as vision.py is (Conv2d, LayerNorm, SDPA, Conv2d merger, torch.cat
     newline) to 1e-10, the emulations stay close to it, every control changes the output,
     and repeated runs are bitwise identical;
  6. BF16 rounding is round-to-nearest-even; the mRoPE record matches a hand-built example;
  7. float32 matmul is IEEE float32 on this host (no BF16/TF32 down-conversion);
  8. the judge's verdicts on hand-made metrics (limits, projections, shape mismatch).
With --ckpt DIR it also checks the 649 vit.* names, dtypes and shapes from the headers only.

Usage: python3 -I vit_oracle_selftest.py [--ckpt DIR] [--threads N]
English-only code (gate: scripts/check-code-english.sh).
"""
import argparse
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth_images  # noqa: E402
import vit_oracle as vo  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("ok    " if cond else "FAIL  ") + msg, flush=True)
    if not cond:
        FAILS.append(msg)


def test_smart_resize_and_tokens():
    # (H, W) -> (resized, patches, pads, mRoPE positions spanned)
    table = [((10, 10), (64, 64), 16, 6, 3), ((384, 512), (384, 512), 768, 204, 17),
             ((480, 640), (480, 640), 1200, 315, 21), ((1024, 1024), (1024, 1024), 4096, 1056, 33),
             ((1080, 1920), (1088, 1920), 8160, 2074, 61), ((2048, 2048), (2048, 2048), 16384, 4160, 65),
             ((3000, 4000), (1760, 2336), 16060, 4070, 74), ((100, 20000), (96, 20000), 7500, 1878, 626)]
    for src, dst, patches, pads, span in table:
        h, w = vo.smart_resize(*src)
        gh, gw = h // 16, w // 16
        rows, cols = vo.token_grid(gh, gw)
        check((h, w) == dst and gh * gw == patches and rows * cols == pads and max(rows, cols) == span,
              f"smart_resize {src} -> {(h, w)} patches {gh * gw} pads {rows * cols} span {max(rows, cols)}")
    try:
        vo.smart_resize(10, 2100)
        check(False, "aspect ratio 210 rejected")
    except ValueError:
        check(True, "aspect ratio 210 rejected")
    # Largest pad count over grids (vllm/models/hy_v4/nvidia/mm_preprocess.py:69-87).
    cells = 4194304 // 32 ** 2
    cands = []
    for rows in range(1, math.isqrt(cells * 200) + 1):
        cols = min(cells // rows, rows * 200)
        if cols and rows <= cols * 200:
            cands.append((rows * (cols + 1), rows, cols))
    _, rows, cols = max(cands)
    h, w = vo.smart_resize(rows * 32, cols * 32)
    r, c = vo.token_grid(h // 16, w // 16)
    check(r * c == 4914 and (h, w) == (26208, 160), f"largest image span: {h}x{w} -> {r}x{c} = {r * c} pads")
    ids = vo.token_expansion(24, 32)
    check(ids[0] == 120118 and ids[-1] == 120119 and ids[1:-1] == [120120] * 204 and len(ids) == 206,
          "token expansion of a 24x32 grid: start + 204 pads + end")


def test_aa_bicubic():
    g = torch.Generator().manual_seed(1)
    for (hin, win), (hout, wout) in [((40, 1100), (40, 1088)), ((100, 90), (37, 41)),
                                     ((10, 12), (64, 70)), ((37, 53), (100, 32))]:
        x = torch.rand(1, 3, hin, win, generator=g, dtype=torch.float64) * 255
        ref = F.interpolate(x, size=(hout, wout), mode="bicubic", align_corners=False, antialias=True)
        mine = np.einsum("oh,chw->cow", vo.aa_bicubic_matrix(hin, hout), x[0].numpy())
        mine = np.einsum("ow,chw->cho", vo.aa_bicubic_matrix(win, wout), mine)
        err = float(np.abs(mine - ref[0].numpy()).max())
        check(err < 1e-9, f"AA bicubic {hin}x{win} -> {hout}x{wout}: max |diff| vs torch float64 {err:.1e}")
    img = synth_images.make_image(64, 80, 5)
    pre = vo.preprocess(img)
    check(pre["hw"] == (64, 64) and pre["resized"], "preprocess resizes 64x80 to 64x64")


def test_patchify():
    g = torch.Generator().manual_seed(2)
    x = torch.rand(1, 3, 48, 64, generator=g, dtype=torch.float64)
    # hy_v4.py:57-72 verbatim on a torch tensor.
    t, c, hh, ww = x.shape
    ref = (x.reshape(t, c, hh // 16, 16, ww // 16, 16).permute(0, 2, 4, 1, 3, 5).reshape(-1, c * 256))
    mine = vo.patchify(x[0].numpy(), 16)
    check(np.array_equal(mine, ref.numpy()), "patchify equals the processor's reshape/permute")
    i, j, ch, yy, xx = 1, 2, 2, 5, 11
    check(mine[i * (ww // 16) + j, ch * 256 + yy * 16 + xx] == x[0, ch, i * 16 + yy, j * 16 + xx].item(),
          "patch element index is c*256 + y*16 + x, patches row-major")
    img = synth_images.make_image(64, 96, 3)
    pre = vo.preprocess(img)
    back = np.rint(pre["pixel_values_f64"] * 127.5 + 127.5)
    check(np.array_equal(back, vo.patchify(img.transpose(2, 0, 1).astype(np.float64), 16)),
          "normalisation (x - 127.5) / 127.5 inverts back to the bytes")
    dr = vo.normalisation_double_rounding_check()
    check(all(v["f32_equals_rounded_f64"] for v in dr.values()),
          f"float32 normalisation equals float64 rounded to float32 for all 256 levels: {dr}")


def test_position_interpolation():
    g = torch.Generator().manual_seed(3)
    edge, d = 16, 8
    table = torch.randn(edge * edge + 1, d, generator=g, dtype=torch.float64).to(torch.bfloat16).double()
    worst = 0.0
    for gh, gw in [(1, 1), (2, 3), (4, 6), (24, 32), (50, 68), (7, 129), (300, 5), (16, 5), (5, 16)]:
        a = vo.position_embedding(table, gh, gw, edge, vo.TRUTH).numpy()
        b = vo.bilinear_reference(table[1:].numpy(), gh, gw, edge)
        worst = max(worst, float(np.abs(a - b).max()))
    check(worst < 1e-12, f"position embedding (scale (h+0.1)/edge) equals the written-out formula, max {worst:.1e}")
    same = vo.position_embedding(table, edge, edge, edge, vo.TRUTH)
    check(torch.equal(same, table[1:]), "a grid equal to the table is a plain copy (CPU and CUDA rule)")
    # torch's CPU kernel copies along one unchanged dimension; the oracle follows CUDA instead.
    rows = table[1:].reshape(1, edge, edge, d).permute(0, 3, 1, 2)
    cpu = F.interpolate(rows, scale_factor=((edge + 0.1) / edge, (5 + 0.1) / edge), mode="bilinear",
                        align_corners=False).flatten(2).transpose(1, 2)[0]
    ours = vo.position_embedding(table, edge, 5, edge, vo.TRUTH)
    print(f"info  grid ({edge}, 5): torch CPU per-axis copy differs from the CUDA rule by "
          f"{float((cpu - ours).abs().max()):.2e} (max abs); the oracle uses the CUDA rule")
    c1 = vo.position_embedding(table, 24, 32, edge, vo.CONTROLS["c1_interp_scale_h_over_edge"]).numpy()
    b1 = vo.bilinear_reference(table[1:].numpy(), 24, 32, edge, scale_mode="h")
    check(float(np.abs(c1 - b1).max()) < 1e-12, "control 1 (scale h/edge) equals the formula with r = edge/h")
    one = torch.zeros(128 * 128 + 1, 1, dtype=torch.float32)
    bad = [h for h in list(range(1, 257)) + [511, 512, 1024, 1638, 2047, 2048]
           if vo.position_embedding(one, h, 2, 128, vo.TRUTH).shape[0] != h * 2]
    check(not bad, f"output grid keeps h for h in 1..256 and up to 2048 patches (bad: {bad[:5]})")
    # Float32: torch's path (the emulation's) against the written-out formula in float32.
    t32 = torch.randn(128 * 128 + 1, 64, generator=g).to(torch.bfloat16).float()
    for gh, gw in [(24, 32), (64, 64), (50, 68)]:
        a = vo.position_embedding(t32, gh, gw, 128, vo.TRUTH)
        b = torch.from_numpy(vo.bilinear_reference(t32[1:].numpy(), gh, gw, 128, dtype=np.float32))
        f32_diff = int((a != b).sum())
        bf_diff = int((a.to(torch.bfloat16) != b.to(torch.bfloat16)).sum())
        print(f"info  float32 formula vs torch float32, grid {gh}x{gw}: {f32_diff} of {a.numel()} "
              f"float32 values differ, {bf_diff} after BF16 rounding")


def tiny_raw(seed=4):
    cfg = vo.VisionConfig(hidden=64, heads=4, layers=2, intermediate=128, patch=16, channels=3,
                          max_image_size=128, merge=2, eps=1e-5, out_hidden=96)
    g = torch.Generator().manual_seed(seed)
    raw = {}
    for name, shape in vo.expected_shapes(cfg).items():
        scale = 1.0 if ("norm" in name and name.endswith("weight")) else 0.1
        t = torch.randn(*shape, generator=g, dtype=torch.float64) * scale
        if "layernorm.weight" in name or "perceive.norm.weight" in name:
            t = 1.0 + 0.1 * t
        raw[name] = t.to(torch.bfloat16)
    return cfg, raw


@torch.no_grad()
def module_reference(raw, cfg, pv, gh, gw):
    """Independent float64 reference written as vision.py is (torch.nn modules and ops)."""
    d, p = cfg.hidden, cfg.patch
    w = {k: v.double() for k, v in raw.items()}
    conv = nn.Conv2d(cfg.channels, d, p, stride=p, bias=True).double()
    conv.weight.data = w["vit.embeddings.patch_embedding.weight"]
    conv.bias.data = w["vit.embeddings.patch_embedding.bias"]
    x = conv(pv.reshape(-1, cfg.channels, p, p)).flatten(2).squeeze(-1)
    edge = cfg.position_edge
    pos = w["vit.embeddings.position_embedding.weight"][1:].reshape(1, edge, edge, d).permute(0, 3, 1, 2)
    pos = F.interpolate(pos, scale_factor=((gh + 0.1) / edge, (gw + 0.1) / edge), mode="bilinear",
                        align_corners=False).flatten(2).transpose(1, 2)[0]
    x = x + pos
    hd = d // cfg.heads
    for i in range(cfg.layers):
        pre = f"vit.layers.{i}."
        ln1 = nn.LayerNorm(d, eps=cfg.eps).double()
        ln1.weight.data, ln1.bias.data = w[pre + "input_layernorm.weight"], w[pre + "input_layernorm.bias"]
        ln2 = nn.LayerNorm(d, eps=cfg.eps).double()
        ln2.weight.data = w[pre + "post_attention_layernorm.weight"]
        ln2.bias.data = w[pre + "post_attention_layernorm.bias"]
        h = ln1(x)
        q, k, v = (F.linear(h, w[pre + f"self_attn.{n}_proj.weight"], w[pre + f"self_attn.{n}_proj.bias"])
                   for n in "qkv")
        q, k, v = (t.reshape(1, -1, cfg.heads, hd).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, scale=hd ** -0.5).transpose(1, 2).reshape(-1, d)
        x = x + F.linear(a, w[pre + "self_attn.o_proj.weight"], w[pre + "self_attn.o_proj.bias"])
        h = F.gelu(F.linear(ln2(x), w[pre + "mlp.dense_h_to_4h.weight"], w[pre + "mlp.dense_h_to_4h.bias"]))
        x = x + F.linear(h, w[pre + "mlp.dense_4h_to_h.weight"], w[pre + "mlp.dense_4h_to_h.bias"])
    tower = x
    s = x.reshape(1, gh, gw, d)
    s = s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + cfg.eps) * w["vit.perceive.norm.weight"]
    c1 = nn.Conv2d(d, cfg.merger_hidden, cfg.merge, stride=cfg.merge).double()
    c1.weight.data, c1.bias.data = w["vit.perceive.proj.0.weight"], w["vit.perceive.proj.0.bias"]
    c2 = nn.Conv2d(cfg.merger_hidden, cfg.out_hidden, 1).double()
    c2.weight.data, c2.bias.data = w["vit.perceive.proj.2.weight"], w["vit.perceive.proj.2.bias"]
    y = c2(nn.GELU()(c1(s.permute(0, 3, 1, 2).contiguous())))
    b, c, hh, _ = y.shape
    y = torch.cat((y, w["vit.perceive.image_newline"].reshape(1, c, 1, 1).expand(b, c, hh, 1)), dim=-1)
    return tower, y.flatten(2).transpose(1, 2).reshape(-1, c)


def test_tiny_model():
    cfg, raw = tiny_raw()
    img = synth_images.make_image(64, 96, 7)
    pre = vo.preprocess(img)
    _, gh, gw = pre["grid"]
    p64 = vo.make_params(raw, cfg, torch.float64)
    p32 = vo.make_params(raw, cfg, torch.float32)
    pv64 = pre["pixel_values_bf16"].double()
    pv32 = pre["pixel_values_bf16"].float()
    tower, out = vo.vit_forward(p64, pv64, gh, gw, vo.TRUTH)
    rtower, rout = module_reference(raw, cfg, pv64, gh, gw)
    e1 = float(((tower - rtower).norm() / rtower.norm()))
    e2 = float(((out - rout).norm() / rout.norm()))
    check(e1 < 1e-10 and e2 < 1e-10 and out.shape == rout.shape,
          f"tiny model: oracle float64 equals the module-style reference (tower {e1:.1e}, merger {e2:.1e})")
    rows, cols = vo.token_grid(gh, gw)
    check(out.shape == (rows * cols, cfg.out_hidden), f"merger output {tuple(out.shape)} = rows*cols x out")
    check(torch.equal(out.reshape(rows, cols, -1)[:, -1], p64.newline.expand(rows, -1)),
          "the last column of every row is the newline vector")
    _, out2 = vo.vit_forward(p64, pv64, gh, gw, vo.TRUTH)
    check(torch.equal(out, out2), "float64 forward is bitwise repeatable")
    for var in (vo.EMU_VLLM, vo.EMU_OURS):
        _, e = vo.vit_forward(p32, pv32, gh, gw, var)
        _, e2 = vo.vit_forward(p32, pv32, gh, gw, var)
        s, _ = vo.compare(e, out)
        check(torch.equal(e, e2) and 0 < s["rel_p99"] < 5e-2 and torch.equal(e, vo.bf16_round(e)),
              f"{var.name}: repeatable, BF16 values, rel p99 vs truth {s['rel_p99']:.2e}")
    for name, var in vo.CONTROLS.items():
        tw = tower if name in vo.MERGER_ONLY_CONTROLS else None
        _, c = vo.vit_forward(p64, pv64, gh, gw, var, tower=tw)
        if c.shape != out.shape:
            check(name == "c7b_newline_missing", f"control {name}: shape {tuple(c.shape)} differs")
            continue
        s, _ = vo.compare(c, out)
        check(s["rel_p99"] > 1e-6, f"control {name}: rel p99 vs truth {s['rel_p99']:.2e}")
    stages = []
    vo.vit_forward(p64, pv64, gh, gw, vo.TRUTH, lambda k, t: stages.append(k))
    want = {"embed.pos", "embed.patch", "embed.out", "block.00.ln1", "block.00.attn", "block.01.out",
            "merger.rmsnorm", "merger.conv1", "merger.gelu", "merger.conv2", "merger.out"}
    check(want <= set(stages), f"recorded stages include {sorted(want)}")


def test_bf16_and_mrope():
    x = torch.tensor([1 + 2 ** -8, 1 + 3 * 2 ** -8, -(1 + 2 ** -8), 1 + 2 ** -8 + 2 ** -20], dtype=torch.float64)
    want = torch.tensor([1.0, 1 + 2 ** -6, -1.0, 1 + 2 ** -7], dtype=torch.float64)
    check(torch.equal(vo.bf16_round(x), want), "BF16 rounding is nearest, ties to even")
    ids = [7, 8, 120118] + [120120] * 8 + [120119, 9]  # grid 4x6 -> 2 rows x 4 cols
    pos, delta = vo.mrope_positions(ids, 4, 6)
    want = np.array([[0, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 7, 8],
                     [0, 1, 2, 3, 3, 3, 3, 4, 4, 4, 4, 7, 8],
                     [0, 1, 2, 3, 4, 5, 6, 3, 4, 5, 6, 7, 8]])
    check(np.array_equal(pos, want) and delta == 9 - 13, f"mRoPE record on a 2x4 span, delta {delta}")


def test_judge():
    import vit_oracle_cli as cli
    crit = {"stages": {"merger.out": {"rel_p99_max": 0.4, "rel_p50_max": 0.08, "one_minus_cos_max": 0.002},
                       "embed.pos_bf16": {"rel_p99_max": 0.004}},
            "projections": {"c4_gelu_tanh": {"stage": "block.00.out", "alpha_abs_max": 0.5}}}
    ok = {"stages": {"merger.out": {"rel_p99": 0.2, "rel_p50": 0.03, "one_minus_cos": 0.001},
                     "embed.pos": {"rel_p99": 0.002, "rel_p50": 0.001, "one_minus_cos": 1e-6}},
          "projections": {"c4_gelu_tanh": {"block.00.out": {"alpha": -0.1}}}}
    bad_p50 = {"stages": {"merger.out": {"rel_p99": 0.2, "rel_p50": 0.09, "one_minus_cos": 0.001}}}
    bad_alpha = {"stages": ok["stages"], "projections": {"c4_gelu_tanh": {"block.00.out": {"alpha": 0.9}}}}
    shape = {"stages": {"merger.out": {"shape_mismatch": [[1, 2], [2, 2]]}}}
    got = [cli.judge_variant(v, crit)[0] for v in (ok, bad_p50, bad_alpha, shape)]
    check(got == ["PASS", "FAIL", "FAIL", "FAIL"],
          f"judge: within limits PASS, p50 over FAIL, projection over FAIL, shape FAIL ({got}); "
          "embed.pos stands in for embed.pos_bf16")


def test_images():
    imgs = synth_images.standard_images()
    shapes = {k: v.shape for k, v in imgs.items()}
    check(shapes == {"A": (384, 512, 3), "B": (1024, 1024, 3), "C": (800, 1100, 3)}, f"standard images {shapes}")
    again = synth_images.make_image(384, 512, 1)
    check(np.array_equal(again, imgs["A"]), "image generation is a pure function")
    pre = vo.preprocess(imgs["C"])
    check(pre["hw"] == (800, 1088) and pre["grid"] == (1, 50, 68), "image C resizes to 800x1088")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", default=os.environ.get("HY4_P6_CKPT"))
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    rel = vo.matmul_precision_guard()
    check(rel < 1e-5, f"float32 matmul is IEEE float32 (rel err {rel:.1e})")
    test_smart_resize_and_tokens()
    test_aa_bicubic()
    test_patchify()
    test_position_interpolation()
    test_bf16_and_mrope()
    test_images()
    test_judge()
    test_tiny_model()
    if args.ckpt:
        cfg, proc, tokens, _ = vo.load_config(args.ckpt)
        res = vo.check_vit_headers(args.ckpt, cfg)
        check(not res["problems"] and res["tensors"] == 649,
              f"checkpoint headers: {res['tensors']} vit.* tensors in {len(res['shards'])} shards, "
              f"problems {res['problems'][:3]}")
        check(proc.min_pixels == 4096 and proc.max_pixels == 4194304 and tokens.pad == 120120,
              f"processor {proc}, tokens {tokens}")
    print("SELFTEST " + ("PASS" if not FAILS else f"FAIL ({len(FAILS)})"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
