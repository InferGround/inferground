"""Regenerate the Pillow 11.3.0 fixtures of tests/pillow_parity.rs.

Run with a Python that has Pillow 11.3.0 and numpy (slow: contain() really
resamples):
    python -I gen_fixtures.py .
"""
import io, json, random, sys
import numpy as np
from PIL import Image, ImageOps

out = sys.argv[1]
rng = random.Random(7)

# 1. ImageOps.contain sizing (the size of the returned image).
cases = []
for _ in range(3000):
    src = (rng.randint(1, 5000), rng.randint(1, 5000))
    if rng.random() < 0.1:
        src = (rng.randint(1, 20), rng.randint(2000, 9000))
    tgt = (rng.randint(1, 3000), rng.randint(1, 3000))
    img = Image.new("RGB", src)
    try:
        size = list(ImageOps.contain(img, tgt).size)
    except ValueError:
        size = None
    cases.append({"src": src, "target": tgt, "size": size})
json.dump(cases, open(f"{out}/contain_sizes.json", "w"))

# 2. PNG color types decoded with convert("RGB").
nrng = np.random.default_rng(3)
pngs = []
def add(name, img, **kw):
    buf = io.BytesIO(); img.save(buf, "PNG", **kw)
    open(f"{out}/{name}.png", "wb").write(buf.getvalue())
    rgb = Image.open(io.BytesIO(buf.getvalue())); rgb.load(); rgb = rgb.convert("RGB")
    np.asarray(rgb).tofile(f"{out}/{name}.rgb")
    pngs.append({"name": name, "size": list(rgb.size)})
base = nrng.integers(0, 256, (37, 53, 3), dtype=np.uint8)
add("rgb8", Image.fromarray(base))
add("rgba8", Image.fromarray(np.dstack([base, nrng.integers(0, 256, (37, 53), dtype=np.uint8)])))
add("gray8", Image.fromarray(base[..., 0]))
add("graya8", Image.fromarray(np.dstack([base[..., 0], base[..., 1]])).convert("LA"))
add("palette", Image.fromarray(base).quantize(colors=17))
add("gray1", Image.fromarray(base[..., 0] > 127))
p = Image.fromarray(base).quantize(colors=9); p.info["transparency"] = 3
add("palette_trns", p, transparency=3)
json.dump(pngs, open(f"{out}/pngs.json", "w"))

# 3. Small BICUBIC resizes (down, up, aspect change).
resizes = []
for i, (sw, sh, dw, dh) in enumerate([(64, 48, 31, 23), (40, 30, 97, 71), (96, 17, 50, 9), (13, 77, 26, 154), (80, 80, 80, 37)]):
    src = nrng.integers(0, 256, (sh, sw, 3), dtype=np.uint8)
    if i % 2:
        yy, xx = np.mgrid[0:sh, 0:sw]
        src = np.clip(src // 4 + (xx * 3)[..., None] + (yy * 2)[..., None], 0, 255).astype(np.uint8)
    res = Image.fromarray(src).resize((dw, dh), Image.Resampling.BICUBIC)
    src.tofile(f"{out}/resize{i}.src"); np.asarray(res).tofile(f"{out}/resize{i}.pil")
    resizes.append({"name": f"resize{i}", "src": [sw, sh], "dst": [dw, dh]})
json.dump(resizes, open(f"{out}/resizes.json", "w"))
print(len(cases), len(pngs), len(resizes))
