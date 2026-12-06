"""Regenerate the JPEG fixtures of tests/pillow_parity.rs: JPEG files written by Pillow
11.3.0 and their `Image.open(..).convert("RGB")` pixels, which the libjpeg-turbo decoder
must reproduce exactly.

Run with a Python that has Pillow 11.3.0 and numpy:
    python -I gen_jpeg_fixtures.py .
"""
import io, json, sys
import numpy as np
from PIL import Image

out = sys.argv[1]
rng = np.random.default_rng(11)

def content(w, h):
    """Smooth gradients, a hard edge and noise: every IDCT and upsampling path sees detail."""
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.dstack([(xx * 255 // max(w - 1, 1)), (yy * 255 // max(h - 1, 1)), ((xx + yy) * 4) % 256]).astype(np.int32)
    img[h // 3:h // 2, :] = [250, 10, 40]
    img += rng.integers(-24, 25, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)

def exif_orientation(value):
    exif = Image.Exif()
    exif[0x0112] = value
    return exif.tobytes()

jpegs = []
def add(name, img, **kw):
    buf = io.BytesIO(); img.save(buf, "JPEG", **kw)
    open(f"{out}/{name}.jpg", "wb").write(buf.getvalue())
    rgb = Image.open(io.BytesIO(buf.getvalue())); rgb.load(); rgb = rgb.convert("RGB")
    np.asarray(rgb).tofile(f"{out}/{name}.jpgrgb")
    jpegs.append({"name": name, "size": list(rgb.size)})

odd = Image.fromarray(content(61, 45))
add("jpeg_420", odd, quality=90, subsampling=2)
add("jpeg_422", odd, quality=90, subsampling=1)
add("jpeg_444", odd, quality=90, subsampling=0)
add("jpeg_420_q50_optimized", odd, quality=50, subsampling=2, optimize=True)
add("jpeg_420_progressive", odd, quality=85, subsampling=2, progressive=True)
add("jpeg_444_progressive", odd, quality=85, subsampling=0, progressive=True)
add("jpeg_gray", odd.convert("L"), quality=90)
add("jpeg_gray_progressive", odd.convert("L"), quality=80, progressive=True)
add("jpeg_cmyk", odd.convert("CMYK"), quality=90)
# EXIF orientation 6 (rotate 90): Image.open keeps the stored orientation.
add("jpeg_exif_orientation6", odd, quality=90, subsampling=2, exif=exif_orientation(6))
add("jpeg_420_129x97", Image.fromarray(content(129, 97)), quality=92, subsampling=2)
add("jpeg_420_1x1", Image.fromarray(content(1, 1)), quality=90, subsampling=2)
json.dump(jpegs, open(f"{out}/jpegs.json", "w"))
print(len(jpegs))
