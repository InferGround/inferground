"""Command line of the Hy4 ViT CPU oracle (P6 S1). See README.md in this directory.

Subcommands:
  headers        check the 649 vit.* tensors from the index and the shard headers only
  run            preprocess the synthetic images, run the float64 truth and the two BF16
                 emulations, dump every stage with sha256 into index.json, then run the
                 controls and measure every variant's distance from the truth (metrics.json,
                 per-row arrays in metrics/*.npz)
  compare-index  bitwise comparison of two runs' index.json (determinism)
  summarize      print the measured distances of a run
  propose        draft criteria from a run's measured emulation noise (limits = factor x noise)
  judge          apply a criteria json to a run's metrics (every PASS / FAIL with its margin)

Paths come from arguments or the environment (HY4_P6_CKPT for --ckpt, HY4_P6_OUT for --out).
Run it CPU-only (the oracle never touches a GPU, but the host rule wraps every CPU job).
English-only code (gate: scripts/check-code-english.sh).
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import synth_images  # noqa: E402
import vit_oracle as vo  # noqa: E402

PROJECTION_STAGES = ("embed.out", "block.00.out", "block.01.out", "block.20.out", "block.39.out",
                     "merger.out")
POS_GRIDS = ((24, 32), (64, 64), (50, 68), (1, 1), (2, 4), (128, 128), (128, 64), (64, 128),
             (1638, 10), (10, 1638))
SMALL_IMAGE_PATCHES = 1024  # images up to this many patches keep every stage in full precision


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _script_hashes():
    return {name: _file_sha256(os.path.join(HERE, name))
            for name in ("vit_oracle.py", "vit_oracle_cli.py", "synth_images.py")}


class Store:
    """Writes arrays as .npy under the run directory and indexes them with sha256."""

    def __init__(self, root):
        self.root = root
        self.index = {}

    def save(self, key, array, kind):
        path = os.path.join(self.root, key + ".npy")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.save(path, array)
        self.index[key] = {"file": os.path.relpath(path, self.root), "dtype": kind,
                           "shape": list(array.shape), "sha256": vo.array_sha256(array)}

    def save_tensor(self, key, t, kind):
        self.save(key, vo.to_storage(t, kind), kind)


def _truth_kind(stage, patches):
    if patches <= SMALL_IMAGE_PATCHES:
        return "float64"
    if stage in ("embed.out", "block.00.out", "block.39.out", "merger.out"):
        return "float64"
    return "float32"


def _short(s):
    if "shape_mismatch" in s:
        return f"shape mismatch {s['shape_mismatch']}"
    return f"rel_p99 {s['rel_p99']:.3e} rel_p50 {s['rel_p50']:.3e} 1-cos {s['one_minus_cos']:.2e}"


def _is_intermediate(stage):
    return stage.startswith("block.") and not stage.endswith(".out")


def _compare_stage(stage):
    """Stages compared for the controls: embeddings, block outputs, merger."""
    return not _is_intermediate(stage)


def run_image(name, img, params64, params32, cfg, proc, tokens, store, args, metrics, perrow_dir):
    pre = vo.preprocess(img, proc)
    _, gh, gw = pre["grid"]
    patches = gh * gw
    rows, cols = vo.token_grid(gh, gw, cfg.merge)
    ids = vo.token_expansion(gh, gw, tokens, cfg.merge)
    # A prompt for the mRoPE record: three text tokens, the image, two text tokens.
    prompt = [1000, 1001, 1002] + ids + [1003, 1004]
    mpos, delta = vo.mrope_positions(prompt, gh, gw, tokens, cfg.merge)
    info = {
        "rgb_sha256": synth_images.image_sha256(img), "orig_hw": list(pre["orig_hw"]),
        "resized_hw": list(pre["hw"]), "resized": pre["resized"], "grid_thw": [1, gh, gw],
        "patches": patches, "rows": rows, "cols": cols, "pads": rows * cols,
        "prompt_span_tokens": len(ids), "mrope_delta": delta,
        "mrope_prompt": "[1000, 1001, 1002] + span + [1003, 1004]",
    }
    p = f"{name}/"
    store.save(p + "input/rgb_u8", np.ascontiguousarray(img), "uint8")
    store.save(p + "input/resized_u8", pre["resized_u8"], "uint8")
    store.save(p + "input/pixel_values_f32", pre["pixel_values_f32"], "float32")
    store.save_tensor(p + "input/pixel_values_bf16", pre["pixel_values_bf16"], "bf16")
    store.save(p + "tokens/span_ids", np.array(ids, dtype=np.int64), "int64")
    store.save(p + "tokens/mrope_prompt_ids", np.array(prompt, dtype=np.int64), "int64")
    store.save(p + "tokens/mrope_positions", mpos, "int64")
    _log(f"{name}: {pre['orig_hw']} -> {pre['hw']} grid {gh}x{gw} patches {patches} pads {rows}x{cols}")

    pv64 = pre["pixel_values_bf16"].to(torch.float64)
    pv32 = pre["pixel_values_bf16"].to(torch.float32)
    img_metrics = {"info": info, "variants": {}}
    perrow = {}

    # Truth.
    truth = {}
    t0 = time.time()
    tower64, _ = vo.vit_forward(params64, pv64, gh, gw, vo.TRUTH, lambda k, t: truth.__setitem__(k, t))
    info["seconds_truth"] = round(time.time() - t0, 1)
    _log(f"{name}: truth {info['seconds_truth']} s")
    if not args.skip_dumps:
        for k, t in truth.items():
            store.save_tensor(p + "truth/" + k, t, _truth_kind(k, patches))
    info["truth_merger_out_sha256"] = vo.array_sha256(vo.to_storage(truth["merger.out"], "float64"))

    def measure(got, key, entry, rows_key=None):
        """Distances of one variant's stages from the truth, plus its projections on every
        float64 control direction."""
        stats, rows_arr, proj = {}, {}, {}
        for k, t in got.items():
            ref = truth.get(k)
            if ref is None and k.startswith("embed.pos_"):
                ref = truth["embed.pos"]
            s, r = vo.compare(t, ref)
            stats[k] = s
            if r is not None:
                rows_arr[k] = r
            for cname, cstages in directions.items():
                if k in cstages:
                    pr = vo.projection(t, ref, cstages[k])
                    if pr is not None:
                        proj.setdefault(cname, {})[k] = pr
        entry["stages"] = stats
        entry["projections"] = proj
        img_metrics["variants"][key] = entry
        perrow[rows_key or key] = rows_arr
        return stats

    # Controls in float64 first: their error directions at the projection stages are kept.
    directions = {}
    for cname, cvar in vo.CONTROLS.items() if "f64" in args.control_modes else []:
        got = {}

        def rec(k, t, got=got):
            if _compare_stage(k):
                got[k] = t

        t0 = time.time()
        tower = tower64 if cname in vo.MERGER_ONLY_CONTROLS else None
        vo.vit_forward(params64, pv64, gh, gw, cvar, rec, tower=tower)
        secs = round(time.time() - t0, 1)
        directions[cname] = {k: got[k] for k in PROJECTION_STAGES if k in got and k in truth}
        stats = measure(got, f"{cname}@f64", {"mode": "f64", "vs": "truth", "control": cname, "seconds": secs})
        if not args.skip_dumps:
            store.save_tensor(p + f"controls/f64/{cname}/merger.out", got["merger.out"], "float32")
        _log(f"{name}: control {cname}@f64 {secs} s, merger.out {_short(stats['merger.out'])}")

    # Emulations.
    emu_keep = {}
    towers32 = {}
    for variant in (vo.EMU_VLLM, vo.EMU_OURS):
        got = {}

        def rec(k, t, got=got):
            got[k] = t

        t0 = time.time()
        towers32[variant.name], _ = vo.vit_forward(params32, pv32, gh, gw, variant, rec)
        info[f"seconds_{variant.name}"] = round(time.time() - t0, 1)
        stats = measure(got, variant.name, {"mode": variant.mode, "vs": "truth"})
        if not args.skip_dumps:
            for k, t in got.items():
                if patches <= SMALL_IMAGE_PATCHES or not _is_intermediate(k):
                    kind = "float32" if k == "embed.pos_f32" else "bf16"
                    store.save_tensor(p + variant.name + "/" + k, t, kind)
        info[f"{variant.name}_merger_out_sha256"] = vo.array_sha256(vo.to_storage(got["merger.out"], "bf16"))
        if variant.name == "emu_vllm":
            emu_keep = got
        else:
            stats2, rows2 = {}, {}
            for k, t in got.items():
                if k in emu_keep:
                    s, r = vo.compare(t, emu_keep[k])
                    stats2[k] = s
                    rows2[k] = r
            img_metrics["variants"]["emu_ours_vs_emu_vllm"] = {"mode": "emu_ours", "vs": "emu_vllm",
                                                              "stages": stats2}
            perrow["emu_ours_vs_emu_vllm"] = rows2
        _log(f"{name}: {variant.name} {info['seconds_' + variant.name]} s, merger.out {_short(stats['merger.out'])}")
    del emu_keep

    # Controls inside an emulation: the deliberate error plus BF16 noise, as a buggy
    # implementation would show it.
    for mode in [m for m in args.control_modes if m != "f64"]:
        for cname, cvar in vo.CONTROLS.items():
            var = vo.with_mode(cvar, mode)
            got = {}

            def rec(k, t, got=got):
                if _compare_stage(k):
                    got[k] = t

            t0 = time.time()
            tower = towers32[mode] if cname in vo.MERGER_ONLY_CONTROLS else None
            vo.vit_forward(params32, pv32, gh, gw, var, rec, tower=tower)
            secs = round(time.time() - t0, 1)
            stats = measure(got, f"{cname}@{mode}", {"mode": mode, "vs": "truth", "control": cname,
                                                     "seconds": secs})
            if not args.skip_dumps:
                store.save_tensor(p + f"controls/{mode}/{cname}/merger.out", got["merger.out"], "bf16")
            _log(f"{name}: control {cname}@{mode} {secs} s, merger.out {_short(stats['merger.out'])}")
    for key, arrays in perrow.items():
        safe = key.replace("@", "__")
        np.savez(os.path.join(perrow_dir, f"{name}__{safe}.npz"), **arrays)
    metrics[name] = img_metrics
    return info


def pos_grids(params64, params32, cfg, store, skip_dumps):
    """Position embeddings alone on edge-case grids (for the host-side port and L1's unit arm):
    truth in float64 (stored float64 up to 4096 rows, else float32), vLLM's float32 path and its
    BF16 rounding; and, for grids with one side equal to the table's edge, how far torch's CPU
    per-axis copy is from the CUDA rule the oracle follows."""
    import torch.nn.functional as F
    out = {}
    edge = cfg.position_edge
    for gh, gw in POS_GRIDS:
        key = f"posgrid/{gh}x{gw}/"
        t = vo.position_embedding(params64.pos_table, gh, gw, edge, vo.TRUTH)
        e32 = vo.position_embedding(params32.pos_table, gh, gw, edge, vo.EMU_VLLM)
        ebf = vo.bf16_round(e32)
        s, _ = vo.compare(ebf, t)
        entry = {"rows": gh * gw, "bf16_vs_truth": s,
                 "f32_vs_truth": vo.compare(e32, t)[0]}
        if (gh == edge) != (gw == edge):
            grid = params32.pos_table[1:].reshape(1, edge, edge, -1).permute(0, 3, 1, 2)
            cpu = F.interpolate(grid, scale_factor=((gh + 0.1) / edge, (gw + 0.1) / edge), mode="bilinear",
                                align_corners=False).flatten(2).transpose(1, 2)[0]
            cs, _ = vo.compare(vo.bf16_round(cpu), t)
            entry["torch_cpu_per_axis_copy_bf16_vs_truth"] = cs
            entry["torch_cpu_vs_cuda_rule_bf16_elements_differ"] = int((vo.bf16_round(cpu) != ebf).sum())
        if not skip_dumps:
            store.save_tensor(key + "truth", t, "float64" if gh * gw <= 4096 else "float32")
            store.save_tensor(key + "emu_f32", e32, "float32")
            store.save_tensor(key + "emu_bf16", ebf, "bf16")
        out[f"{gh}x{gw}"] = entry
        _log(f"pos grid {gh}x{gw}: bf16 vs truth rel_p99 {s['rel_p99']:.2e}"
             + (f", torch CPU per-axis copy differs in {entry['torch_cpu_vs_cuda_rule_bf16_elements_differ']}"
                " BF16 values" if "torch_cpu_vs_cuda_rule_bf16_elements_differ" in entry else ""))
    return out


def cmd_run(args):
    scripts = _script_hashes()  # at start: the code that runs, not what is on disk at the end
    torch.set_num_threads(args.threads)
    guard = vo.matmul_precision_guard()
    os.makedirs(args.out, exist_ok=True)
    perrow_dir = os.path.join(args.out, "metrics")
    os.makedirs(perrow_dir, exist_ok=True)
    cfg, proc, tokens, cfg_files = vo.load_config(args.ckpt)
    _log(f"config ok: {cfg}")
    t0 = time.time()
    raw, wdigest = vo.load_vit_weights(args.ckpt, cfg)
    _log(f"loaded {wdigest['tensors']} vit.* tensors in {time.time() - t0:.1f} s, digest {wdigest['weights_sha256'][:16]}")
    params64 = vo.make_params(raw, cfg, torch.float64)
    params32 = vo.make_params(raw, cfg, torch.float32)
    del raw
    images = synth_images.standard_images()
    names = [n for n in args.images.split(",") if n]
    store = Store(args.out)
    metrics = {}
    infos = {}
    posgrid = pos_grids(params64, params32, cfg, store, args.skip_dumps) if args.pos_grids else {}
    for name in names:
        infos[name] = run_image(name, images[name], params64, params32, cfg, proc, tokens, store,
                                args, metrics, perrow_dir)
        with open(os.path.join(args.out, "metrics.json"), "w") as fh:
            json.dump(metrics, fh, indent=1)
    manifest = {
        "tool": "hy4 P6 ViT CPU oracle",
        "vllm_commit": args.vllm_commit, "checkpoint_revision": args.ckpt_rev,
        "checkpoint_files_sha256": cfg_files, "weights": wdigest,
        "scripts_sha256": scripts,
        "torch": torch.__version__, "numpy": np.__version__, "threads": args.threads,
        "f32_matmul_guard_rel_err": guard,
        "normalisation_double_rounding": vo.normalisation_double_rounding_check(proc),
        "vision_config": cfg.__dict__, "processor": proc.__dict__, "tokens": tokens.__dict__,
        "control_modes": args.control_modes, "dumps": not args.skip_dumps,
        "storage": {"truth": f"float64 for images of <= {SMALL_IMAGE_PATCHES} patches; otherwise "
                             "float32 except embed.out, block.00.out, block.39.out, merger.out (float64)",
                    "emulations": "bf16 = BF16 bit patterns stored as uint16 (view as bfloat16); "
                                  "embed.pos_f32 float32; block intermediates only for small images",
                    "sha256": "of the array's C-order element bytes, not of the .npy file"},
        "images": infos,
        "pos_grids": posgrid,
        "arrays": store.index,
    }
    with open(os.path.join(args.out, "index.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    _log(f"wrote {len(store.index)} arrays, index.json and metrics.json under {args.out}")


def cmd_headers(args):
    cfg, _, _, _ = vo.load_config(args.ckpt)
    res = vo.check_vit_headers(args.ckpt, cfg)
    print(json.dumps(res, indent=1))
    return 1 if res["problems"] else 0


def cmd_compare_index(args):
    with open(args.a) as fh:
        a = json.load(fh)["arrays"]
    with open(args.b) as fh:
        b = json.load(fh)["arrays"]
    common = sorted(set(a) & set(b))
    diff = [k for k in common if a[k]["sha256"] != b[k]["sha256"]]
    print(json.dumps({"common": len(common), "only_a": len(set(a) - set(b)),
                      "only_b": len(set(b) - set(a)), "differ": diff[:50], "n_differ": len(diff)}, indent=1))
    return 1 if diff or not common else 0


def _fmt(s, key):
    if "shape_mismatch" in s:
        return "shape!"
    return f"{s[key]:.2e}"


def cmd_summarize(args):
    with open(os.path.join(args.out, "metrics.json")) as fh:
        metrics = json.load(fh)
    for name, m in metrics.items():
        print(f"== image {name}: {m['info']}")
        v = m["variants"]
        print("stage                 emu_vllm p99 / p50 / 1-cos          emu_ours p99 / p50 / 1-cos          "
              "ours-vs-vllm p99")
        for st in v["emu_vllm"]["stages"]:
            if _is_intermediate(st) and not args.all:
                continue
            a = v["emu_vllm"]["stages"][st]
            b = v["emu_ours"]["stages"][st]
            c = v.get("emu_ours_vs_emu_vllm", {}).get("stages", {}).get(st)
            print(f"{st:20s}  {_fmt(a, 'rel_p99')} / {_fmt(a, 'rel_p50')} / {_fmt(a, 'one_minus_cos')}     "
                  f"{_fmt(b, 'rel_p99')} / {_fmt(b, 'rel_p50')} / {_fmt(b, 'one_minus_cos')}     "
                  f"{_fmt(c, 'rel_p99') if c else '-'}")
        print("controls: first stage away from the truth and the merger output")
        for key, cv in v.items():
            if "control" not in cv:
                continue
            first = None
            for st, s in cv["stages"].items():
                if "shape_mismatch" in s or s["rel_p99"] > 1e-6:
                    first = (st, s)
                    break
            fin = cv["stages"]["merger.out"]
            fs = "shape mismatch" if "shape_mismatch" in fin else \
                f"p99 {fin['rel_p99']:.3e} p50 {fin['rel_p50']:.3e} 1-cos {fin['one_minus_cos']:.2e}"
            ff = "-" if first is None else (first[0] + (" shape" if "shape_mismatch" in first[1]
                                                        else f" p99 {first[1]['rel_p99']:.2e}"))
            print(f"  {key:40s} first {ff:32s} merger.out {fs}")
        for st in args.proj_stages.split(","):
            print(f"projections alpha at {st} (rows: variant; columns: control direction)")
            dirs = [k.split("@")[0] for k, cv in v.items() if cv.get("control") and k.endswith("@f64")]
            print(" " * 42 + " ".join(f"{d[:9]:>9s}" for d in dirs))
            for key, cv in v.items():
                pr = cv.get("projections")
                if not pr:
                    continue
                cells = []
                for d in dirs:
                    x = pr.get(d, {}).get(st)
                    cells.append(f"{x['alpha']:9.3f}" if x else " " * 9)
                print(f"  {key:40s}" + " ".join(cells))


JUDGED_STAGES = (["embed.pos_bf16", "embed.patch", "embed.out"] + [f"block.{b:02d}.out" for b in range(40)]
                 + ["merger.rmsnorm", "merger.conv1", "merger.gelu", "merger.conv2", "merger.out"])


def _stage_stats(stages, st):
    """A variant's stats for a judged stage; float64 runs record the truth-precision position
    embedding as embed.pos, the emulations and the GPU arms as embed.pos_bf16."""
    if st in stages:
        return stages[st]
    if st == "embed.pos_bf16":
        return stages.get("embed.pos")
    return None


def _ratios(stats, crit):
    """metric / threshold for every limit of one criterion (> 1 fails); cos as (1 - cos)."""
    if "shape_mismatch" in stats:
        return {"shape": float("inf")}
    out = {}
    if "rel_p99_max" in crit:
        out["rel_p99"] = stats["rel_p99"] / crit["rel_p99_max"]
    if "rel_p50_max" in crit:
        out["rel_p50"] = stats["rel_p50"] / crit["rel_p50_max"]
    if "one_minus_cos_max" in crit:
        out["one_minus_cos"] = stats["one_minus_cos"] / crit["one_minus_cos_max"]
    return out


def judge_variant(v, criteria):
    """(verdict, worst ratio, where): every stage limit and every projection limit; FAIL if any
    ratio exceeds 1 or a shape differs."""
    worst, where = 0.0, "-"
    for st, crit in criteria.get("stages", {}).items():
        stats = _stage_stats(v["stages"], st)
        if stats is None:
            continue
        for metric, r in _ratios(stats, crit).items():
            if r > worst:
                worst, where = r, f"{st}:{metric}"
    for cname, pc in criteria.get("projections", {}).items():
        pr = v.get("projections", {}).get(cname, {}).get(pc["stage"])
        if pr is None:
            continue
        r = abs(pr["alpha"]) / pc["alpha_abs_max"]
        if r > worst:
            worst, where = r, f"{pc['stage']}:alpha[{cname}]"
    return ("FAIL" if worst > 1.0 else "PASS"), worst, where


def cmd_judge(args):
    with open(os.path.join(args.out, "metrics.json")) as fh:
        metrics = json.load(fh)
    with open(args.criteria) as fh:
        criteria = json.load(fh)
    bad = 0
    for name, m in metrics.items():
        for key, v in m["variants"].items():
            if v.get("vs") != "truth":
                continue
            verdict, worst, where = judge_variant(v, criteria)
            expect = "FAIL" if "control" in v else "PASS"
            if verdict != expect and not (v.get("control") in criteria.get("not_judged_end_to_end", [])):
                bad = 1
            flag = "ok" if verdict == expect else (
                "not judged here" if v.get("control") in criteria.get("not_judged_end_to_end", []) else "UNEXPECTED")
            print(f"{name} {key:42s} {verdict:4s} expected {expect:4s} {flag:16s} worst ratio {worst:9.3g} at {where}")
    return bad


def cmd_propose(args):
    """Draft criteria from a run: every limit is k times the largest value either emulation
    reaches on any image (k = --factor), so a correct BF16 implementation whose rounding order
    differs from the emulations keeps a margin of k; projections only for controls the stage
    limits do not catch, on the stage where the emulated control's smallest alpha is the largest
    multiple of the emulations' largest |alpha|, with the limit half way between the two (kept
    only if that multiple exceeds 2)."""
    with open(os.path.join(args.out, "metrics.json")) as fh:
        metrics = json.load(fh)
    k = args.factor
    stages = {}
    for st in JUDGED_STAGES:
        p99 = p50 = omc = 0.0
        for m in metrics.values():
            for emu in ("emu_vllm", "emu_ours"):
                s = m["variants"][emu]["stages"].get(st)
                if s is None or "shape_mismatch" in s:
                    continue
                p99, p50, omc = max(p99, s["rel_p99"]), max(p50, s["rel_p50"]), max(omc, s["one_minus_cos"])
        if p99 == 0.0:
            continue
        stages[st] = {"rel_p99_max": float(f"{k * p99:.3g}"), "rel_p50_max": float(f"{k * p50:.3g}"),
                      "one_minus_cos_max": float(f"{k * omc:.3g}")}
    criteria = {"rule": f"limits = {k} x the largest value of emu_vllm / emu_ours over images "
                        f"{sorted(metrics)}", "stages": stages, "projections": {},
                "not_judged_end_to_end": []}
    # Controls not caught by the stage limits in every image and mode.
    controls = sorted({v["control"] for m in metrics.values() for v in m["variants"].values() if "control" in v})
    for c in controls:
        caught = all(judge_variant(v, criteria)[0] == "FAIL" for m in metrics.values()
                     for key, v in m["variants"].items() if v.get("control") == c)
        if caught:
            continue
        best = None
        for st in PROJECTION_STAGES:
            noise, bug = 0.0, float("inf")
            ok = True
            for m in metrics.values():
                for emu in ("emu_vllm", "emu_ours"):
                    pr = m["variants"][emu].get("projections", {}).get(c, {}).get(st)
                    if pr is None:
                        ok = False
                    else:
                        noise = max(noise, abs(pr["alpha"]))
                for key, v in m["variants"].items():
                    if v.get("control") == c and v["mode"] != "f64":
                        pr = v.get("projections", {}).get(c, {}).get(st)
                        if pr is None:
                            ok = False
                        else:
                            bug = min(bug, pr["alpha"])
            if ok and bug < float("inf") and (best is None or bug / max(noise, 1e-12) > best[1] / max(best[2], 1e-12)):
                best = (st, bug, noise)
        if best and best[1] > 2.0 * best[2]:
            st, bug, noise = best
            criteria["projections"][c] = {"stage": st, "alpha_abs_max": float(f"{(bug + noise) / 2:.3g}"),
                                          "measured_noise_abs_max": noise, "measured_bug_min": bug}
        else:
            criteria["not_judged_end_to_end"].append(c)
    with open(args.write, "w") as fh:
        json.dump(criteria, fh, indent=1)
    print(json.dumps({"projections": criteria["projections"],
                      "not_judged_end_to_end": criteria["not_judged_end_to_end"]}, indent=1))
    for st in ("embed.pos_bf16", "embed.out", "block.00.out", "block.20.out", "block.39.out", "merger.out"):
        if st in stages:
            print(st, stages[st])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ck = os.environ.get("HY4_P6_CKPT")
    out = os.environ.get("HY4_P6_OUT")

    p = sub.add_parser("headers")
    p.add_argument("--ckpt", default=ck, required=ck is None)

    p = sub.add_parser("run")
    p.add_argument("--ckpt", default=ck, required=ck is None)
    p.add_argument("--out", default=out, required=out is None)
    p.add_argument("--images", default="A,B,C")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--control-modes", default="f64,emu_ours",
                   help="comma list of f64, emu_ours, emu_vllm; empty for none")
    p.add_argument("--skip-dumps", action="store_true", help="metrics only, no arrays")
    p.add_argument("--no-pos-grids", dest="pos_grids", action="store_false",
                   help="skip the position-embedding edge grids")
    p.add_argument("--vllm-commit", default="5790aa815a18388ddc57dac2d579f956eb86976e")
    p.add_argument("--ckpt-rev", default=os.environ.get("HY4_P6_CKPT_REV", "unrecorded"))

    p = sub.add_parser("compare-index")
    p.add_argument("a")
    p.add_argument("b")

    p = sub.add_parser("summarize")
    p.add_argument("--out", default=out, required=out is None)
    p.add_argument("--all", action="store_true", help="also the block intermediates")
    p.add_argument("--proj-stages", default="merger.out")

    p = sub.add_parser("judge")
    p.add_argument("--out", default=out, required=out is None)
    p.add_argument("--criteria", required=True)

    p = sub.add_parser("propose")
    p.add_argument("--out", default=out, required=out is None)
    p.add_argument("--factor", type=float, default=2.0)
    p.add_argument("--write", required=True, help="criteria json to write")

    args = ap.parse_args()
    if args.cmd == "run":
        args.control_modes = [m for m in args.control_modes.split(",") if m]
        for m in args.control_modes:
            if m not in ("f64", "emu_ours", "emu_vllm"):
                ap.error(f"unknown control mode {m}")
        return cmd_run(args) or 0
    if args.cmd == "headers":
        return cmd_headers(args)
    if args.cmd == "compare-index":
        return cmd_compare_index(args)
    if args.cmd == "summarize":
        return cmd_summarize(args) or 0
    if args.cmd == "judge":
        return cmd_judge(args)
    if args.cmd == "propose":
        return cmd_propose(args) or 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
