# Image preprocessing parity against Pillow (CPU only)

DeepInfer preprocesses V4.1-Flash images with Pillow (`ImageOps.contain`,
BICUBIC, libjpeg-turbo decode); these tools measure how far Rust candidates are
from it. The gate was at least 99.9% of channel values within 1 LSB of Pillow.
Results on 200 generated images (2.87 billion channel values) and 60 of them
re-encoded as JPEG in four configurations:

- Resize: `fast_image_resize` 6.0.0 `CatmullRom` (Pillow's BICUBIC kernel,
  a = -0.5) done in Pillow's order, horizontal pass clamped to u8 and then
  vertical, is within 1 LSB on 99.999% of values (99.36% identical, at most
  2 LSB), passing for every image class. One pass (the library's default) is
  99.43% with up to 28 LSB off (22 on hard edges) and fails: Pillow clamps the
  intermediate to u8 where the library keeps more precision.
- JPEG decode: the pure-Rust decoder (`image` 0.25, zune-jpeg) fails, 89.5%
  within 1 LSB at 4:2:0 (at most 15), 95.0% at 4:2:2, 99.8% at 4:4:4, so JPEG
  decoding is to use libjpeg-turbo 3.1.1, the version Pillow 11.3.0 bundles.
  `crates/inferground-image` now does (built from the release source, C only):
  its `jpeg_compare` example over these 60 JPEGs, and over 60 more that are
  progressive, grayscale, CMYK or carry an EXIF orientation, gives every
  channel value identical to Pillow (0 LSB).

```bash
PY=python3   # any Python with Pillow 11.3.0 and numpy
D=$(mktemp -d)
mkdir -p $D/resize $D/jpeg
$PY -I gen_resize_cases.py $D/resize
$PY -I gen_jpeg_cases.py $D/resize $D/jpeg
(cd resize-compare && cargo run --release --offline -- $D/resize catmullrom)
(cd resize-compare && TWO_PASS=1 cargo run --release --offline -- $D/resize catmullrom)
(cd jpeg-compare && cargo run --release --offline -- $D/jpeg)
# inferground-image's decoder (from the repository root, with the libjpeg-turbo source):
INFERGROUND_LIBJPEG_TURBO_SRC=/path/to/libjpeg-turbo-3.1.1 cargo run --release --offline -p inferground-image --example jpeg_compare -- $D/jpeg
```
