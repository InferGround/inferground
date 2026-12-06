"""Regenerate the WebP fixtures of tests/pillow_parity.rs: WebP files written by Pillow
11.3.0 and their `Image.open(..).convert("RGB")` pixels, which the libwebp decoder must
reproduce exactly.

Run with a Python that has Pillow 11.3.0 and numpy:
    python -I gen_webp_fixtures.py .
"""
import io, json, sys
import numpy as np
from PIL import Image

out = sys.argv[1]
rng = np.random.default_rng(13)

def content(w, h):
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.dstack([(xx * 255 // max(w - 1, 1)), (yy * 255 // max(h - 1, 1)), ((xx + yy) * 4) % 256]).astype(np.int32)
    img[h // 3:h // 2, :] = [250, 10, 40]
    img += rng.integers(-24, 25, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)

def with_alpha(rgb):
    h, w, _ = rgb.shape
    yy, xx = np.mgrid[0:h, 0:w]
    alpha = ((xx * 255) // max(w - 1, 1)).astype(np.uint8)
    alpha[:, : w // 4] = 0  # fully transparent columns: their RGB is what convert("RGB") keeps
    return Image.fromarray(np.dstack([rgb, alpha]))

webps = []
def add(name, img, **kw):
    buf = io.BytesIO(); img.save(buf, "WEBP", **kw)
    open(f"{out}/{name}.webp", "wb").write(buf.getvalue())
    rgb = Image.open(io.BytesIO(buf.getvalue())); rgb.load(); rgb = rgb.convert("RGB")
    np.asarray(rgb).tofile(f"{out}/{name}.webprgb")
    webps.append({"name": name, "size": list(rgb.size)})

odd = content(61, 45)
add("webp_lossy_q80", Image.fromarray(odd), quality=80)
add("webp_lossy_q30_method6", Image.fromarray(odd), quality=30, method=6)
add("webp_lossless", Image.fromarray(odd), lossless=True)
add("webp_lossy_alpha", with_alpha(odd), quality=85)
add("webp_lossy_alpha_exact", with_alpha(odd), quality=85, exact=True)
add("webp_lossless_alpha_exact", with_alpha(odd), lossless=True, exact=True)
add("webp_lossy_129x97", Image.fromarray(content(129, 97)), quality=90)
add("webp_lossy_1x1", Image.fromarray(content(1, 1)), quality=90)
frames = [Image.fromarray(content(40, 30)), Image.fromarray(content(40, 30))]
add("webp_animated", frames[0], save_all=True, append_images=frames[1:], duration=100, quality=80)
json.dump(webps, open(f"{out}/webps.json", "w"))
print(len(webps))
