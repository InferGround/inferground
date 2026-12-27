#!/usr/bin/env python3
"""Goldens of hy4f-image from vLLM's HYV4VLProcessor on the CPU (see README.md here).

Reads the synthetic images that `cargo run --release -p hy4f-image --example synth -- SYNTH`
wrote (their encodings, raw RGB sources and manifest), runs each through vLLM's Python
`HYV4VLProcessor` (vllm/transformers_utils/processors/hy_v4.py) loaded from the checkpoint
directory, and writes:

  goldens.json      per case: the encoding's sha256, the PIL-decoded source's sha256, the
                    resized size and sha256 (with the bytes themselves when small), the grid,
                    the pad count, the unexpanded and expanded prompt ids, and the sha256 of
                    the patched pixel values in f32 and in BF16;
  fixtures/         lossy encodings made with PIL (JPEG 4:2:0 and lossy WebP) of the small
                    sources, which the Rust encoders do not make; they get goldens too;
  FULL (optional)   the full decoded and resized arrays of every case, for the tolerance
                    report of tests/golden.rs (HY4F_IMAGE_GOLDEN_DIR).

The resized bytes are read back from `pixel_values` (mean and std 0.5: the value is
(b - 127.5) / 127.5, inverted exactly) and checked against torchvision's own antialiased
bicubic `resize` on the uint8 tensor, so the golden is the processor's and torchvision's.

Usage: gen_goldens.py --synth SYNTH --checkpoint DIR --out DIR [--full FULL]
Run it on the CPU (CUDA hidden). English-only code.
"""
import argparse
import base64
import hashlib
import io
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as tvf

from vllm.multimodal.image import convert_image_mode
from vllm.transformers_utils.processors.hy_v4 import HYV4VLProcessor

# Resized images up to this many bytes are stored in goldens.json.
INLINE_BYTES = 64 * 64 * 3
# The lossy PIL fixtures: (case file of the source, PIL format, options, fixture name).
FIXTURES = [
    ("10x10-png.png", "JPEG", {"quality": 75}, "10x10-pil.jpg"),
    ("77x33-png.png", "JPEG", {"quality": 75}, "77x33-pil.jpg"),
    ("10x10-png.png", "WEBP", {"quality": 80, "method": 4}, "10x10-pil.webp"),
    ("77x33-png.png", "WEBP", {"quality": 80, "method": 4}, "77x33-pil.webp"),
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unpatch(pixel_values, height, width):
    """pixel_values [P, 768] (row-major 16x16 patches, channel-first) back to HWC bytes."""
    gh, gw = height // 16, width // 16
    v = pixel_values.reshape(gh, gw, 3, 16, 16).permute(0, 3, 1, 4, 2).reshape(height, width, 3)
    b = v.double() * 127.5 + 127.5
    r = b.round()
    if (b - r).abs().max().item() > 1e-3:
        raise SystemExit("pixel_values are not (b - 127.5) / 127.5 of whole bytes")
    return r.to(torch.uint8).numpy()


def golden(proc, prompt, image, name):
    """The processor's outputs for one RGB PIL image."""
    ids0 = proc.tokenizer(prompt, add_special_tokens=False)["input_ids"]
    out = proc(images=[image], text=prompt, return_tensors="pt")
    grid = [int(x) for x in out["image_grid_thw"][0]]
    height, width = grid[1] * 16, grid[2] * 16
    resized = unpatch(out["pixel_values"], height, width)
    # torchvision itself on the uint8 tensor, the resize the processor is meant to run.
    t = torch.from_numpy(np.asarray(image, dtype=np.uint8)).permute(2, 0, 1).contiguous()
    direct = tvf.resize(t, [height, width], interpolation=InterpolationMode.BICUBIC, antialias=True)
    direct = direct.permute(1, 2, 0).contiguous().numpy()
    lanczos = tvf.resize(t, [height, width], interpolation=InterpolationMode.LANCZOS, antialias=True)
    lanczos = lanczos.permute(1, 2, 0).contiguous().numpy()
    ids = [int(x) for x in out["input_ids"][0]]
    pv = out["pixel_values"].contiguous()
    pads = sum(1 for x in ids if x == proc.image_token_id)
    g = {
        "resized": {"height": height, "width": width, "sha256": sha(resized.tobytes())},
        "torchvision_bicubic_aa_equal": bool(np.array_equal(direct, resized)),
        "torchvision_lanczos_aa_equal": bool(np.array_equal(lanczos, resized)),
        "grid_thw": grid,
        "pad_count": pads,
        "ids": {
            "unexpanded": [int(x) for x in ids0],
            "expanded_len": len(ids),
            "expanded_sha256": sha(np.asarray(ids, dtype="<u4").tobytes()),
        },
        "patches": {
            "f32_sha256": sha(pv.numpy().astype("<f4").tobytes()),
            "bf16_sha256": sha(pv.to(torch.bfloat16).view(torch.int16).numpy().astype("<i2").tobytes()),
        },
    }
    if resized.nbytes <= INLINE_BYTES:
        g["resized"]["b64"] = base64.b64encode(resized.tobytes()).decode()
    if not g["torchvision_bicubic_aa_equal"]:
        print(f"WARN {name}: the processor's resize is not torchvision's bicubic", file=sys.stderr)
    return g, resized


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--synth", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--full")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("GEN_THREADS", "16")))
    proc = HYV4VLProcessor.from_pretrained(a.checkpoint)
    prompt = "Describe " + proc.image_start_token + proc.image_token + proc.image_end_token + " in one line."
    with open(os.path.join(a.synth, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    fixtures_dir = os.path.join(a.out, "fixtures")
    os.makedirs(fixtures_dir, exist_ok=True)
    if a.full:
        os.makedirs(a.full, exist_ok=True)
    cases = []
    for src_file, fmt, options, fixture in FIXTURES:
        entry = next(e for e in manifest if e["file"] == src_file)
        with open(os.path.join(a.synth, src_file + ".rgb"), "rb") as f:
            raw = f.read()
        img = Image.frombytes("RGB", (entry["width"], entry["height"]), raw)
        buf = io.BytesIO()
        img.save(buf, format=fmt, **options)
        data = buf.getvalue()
        with open(os.path.join(fixtures_dir, fixture), "wb") as f:
            f.write(data)
        cases.append({"file": fixture, "fixture": True, "name": entry["name"], "format": f"pil-{fmt.lower()}",
                      "width": entry["width"], "height": entry["height"], "encoded_sha256": sha(data)})
    cases = [dict(e, fixture=False) for e in manifest] + cases
    out = []
    for e in cases:
        path = os.path.join(fixtures_dir if e["fixture"] else a.synth, e["file"])
        with open(path, "rb") as f:
            data = f.read()
        if sha(data) != e["encoded_sha256"]:
            raise SystemExit(f"{e['file']}: encoding changed")
        opened = Image.open(io.BytesIO(data))
        opened.load()
        rgb = opened.convert("RGB")
        source = np.asarray(rgb, dtype=np.uint8)
        g, resized = golden(proc, prompt, rgb, e["file"])
        rec = dict(e, pil_mode=opened.mode, decoded_sha256=sha(source.tobytes()), **g)
        # What vLLM's image loader hands the processor (alpha composited over white).
        loaded = convert_image_mode(opened, "RGB")
        loaded_np = np.asarray(loaded, dtype=np.uint8)
        if not np.array_equal(loaded_np, source):
            g2, _ = golden(proc, prompt, loaded, e["file"] + " (vLLM loader)")
            rec["vllm_loader"] = {"decoded_sha256": sha(loaded_np.tobytes()), "resized_sha256": g2["resized"]["sha256"]}
        out.append(rec)
        if a.full:
            with open(os.path.join(a.full, e["file"] + ".pil.rgb"), "wb") as f:
                f.write(source.tobytes())
            with open(os.path.join(a.full, e["file"] + ".resized.rgb"), "wb") as f:
                f.write(resized.tobytes())
        print(f"{e['file']}: {e['height']}x{e['width']} -> {g['resized']['height']}x{g['resized']['width']} "
              f"pads={g['pad_count']} tv_bicubic_equal={g['torchvision_bicubic_aa_equal']}", file=sys.stderr)
    import transformers, torchvision, PIL
    doc = {
        "generator": "tests/data/gen_goldens.py",
        "reference": "vLLM 5790aa815a18388ddc57dac2d579f956eb86976e, vllm/transformers_utils/processors/hy_v4.py HYV4VLProcessor",
        "versions": {"torch": torch.__version__, "torchvision": torchvision.__version__,
                     "transformers": transformers.__version__, "pillow": PIL.__version__},
        "prompt": prompt.replace(proc.image_start_token, "<image_start>").replace(proc.image_token, "<image_pad>")
                        .replace(proc.image_end_token, "<image_end>"),
        "cases": out,
    }
    with open(os.path.join(a.out, "goldens.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=True)
        f.write("\n")


if __name__ == "__main__":
    main()
