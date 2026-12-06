"""Generate test images, resize them with Pillow exactly as DeepInfer does
(ImageOps.contain, default BICUBIC), and dump raw RGB bytes for the Rust side."""
import json, sys, random
import numpy as np
from PIL import Image, ImageOps, ImageFilter

out = sys.argv[1]
rng = random.Random(20261118)
cases = []
for i in range(200):
    w = rng.randint(16, 3000); h = rng.randint(16, 3000)
    if i % 10 == 0:  # extreme aspect ratios
        w, h = (rng.randint(2000, 4000), rng.randint(16, 120)) if i % 20 == 0 else (rng.randint(16, 120), rng.randint(2000, 4000))
    nrng = np.random.default_rng(i)
    kind = i % 4
    if kind == 0:   # white noise (worst case)
        arr = nrng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    else:           # photo-like: multi-scale smooth noise, gradients, hard edges
        base = Image.fromarray(nrng.integers(0, 256, (max(2, h // 16), max(2, w // 16), 3), dtype=np.uint8)).resize((w, h), Image.Resampling.BILINEAR)
        arr = np.asarray(base).astype(np.int32)
        yy, xx = np.mgrid[0:h, 0:w]
        arr += ((xx * 255 // max(1, w - 1))[..., None] // 3)
        if kind == 2:
            arr[(xx // 37 + yy // 23) % 2 == 0] = 255 - arr[(xx // 37 + yy // 23) % 2 == 0]
        arr += nrng.integers(-12, 13, arr.shape)
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    if kind == 3:
        img = img.filter(ImageFilter.GaussianBlur(1.5))
    # Targets around the image size: downscale (over-budget images), mild and
    # strong upscale (min_pixels), slight aspect changes (multiple-of-14 rounding).
    scale = rng.choice([0.1, 0.25, 0.37, 0.5, 0.71, 0.93, 1.07, 1.5, 2.2, 3.0])
    tw = max(14, int(round(w * scale / 14)) * 14); th = max(14, int(round(h * scale * rng.uniform(0.97, 1.03) / 14)) * 14)
    try:
        res = ImageOps.contain(img, (tw, th))
    except ValueError:
        res = img.resize((tw, th))
    if res.size == img.size:
        res = img.resize((tw, th))  # force a resample so every case measures one
    name = f"{i:03d}"
    np.asarray(img).tofile(f"{out}/{name}.src")
    np.asarray(res).tofile(f"{out}/{name}.pil")
    cases.append(dict(name=name, src=[w, h], dst=list(res.size), kind=kind, scale=scale))
json.dump(cases, open(f"{out}/cases.json", "w"))
print(len(cases))
