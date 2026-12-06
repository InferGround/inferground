"""Deterministic synthetic RGB test images for Hy4's vision path (P6).

Test only. No third-party photos: every pixel comes from integer arithmetic on its coordinates
(no floating point, no random generator), so the bytes are the same on every machine and every
numpy version. Each image tiles four regions and overlays thin lines:
  top left      smooth gradients (R along x, G along y, B along the diagonal)
  top right     a two-colour checkerboard whose cell size shrinks from left to right
  bottom left   flat colour blocks of different sizes
  bottom right  high-frequency texture from an integer hash of (x, y, seed)
  overlay       1-pixel horizontal, vertical and diagonal lines and integer circles

The standard set (H x W):
  A  384 x 512    no resize; 768 patches, 12 x 17 = 204 pads
  B  1024 x 1024  no resize; 4096 patches, 32 x 33 = 1056 pads
  C  800 x 1100   resized to 800 x 1088 (rows != cols, newline column; exercises the resize)

Usage: python3 -I synth_images.py --out DIR [--png]   (writes <name>.npy, RGB uint8 [H, W, 3])
English-only code (gate: scripts/check-code-english.sh).
"""
import argparse
import hashlib
import json
import os

import numpy as np

STANDARD = {"A": (384, 512, 1), "B": (1024, 1024, 2), "C": (800, 1100, 3)}


def _hash(x, y, seed):
    """32-bit integer hash of (x, y, seed), as uint32."""
    v = (x.astype(np.uint64) * np.uint64(73856093)) ^ (y.astype(np.uint64) * np.uint64(19349663)) \
        ^ np.uint64(seed * 83492791)
    v &= np.uint64(0xFFFFFFFF)
    v ^= v >> np.uint64(16)
    v = (v * np.uint64(0x7FEB352D)) & np.uint64(0xFFFFFFFF)
    v ^= v >> np.uint64(15)
    v = (v * np.uint64(0x846CA68B)) & np.uint64(0xFFFFFFFF)
    v ^= v >> np.uint64(16)
    return v


def make_image(height, width, seed):
    """RGB uint8 [height, width, 3], a pure function of (height, width, seed)."""
    y, x = np.mgrid[0:height, 0:width].astype(np.int64)
    img = np.zeros((height, width, 3), dtype=np.int64)
    hy, hx = height // 2, width // 2
    # Top left: gradients.
    tl = (y < hy) & (x < hx)
    img[..., 0] = np.where(tl, (x * 255) // max(hx - 1, 1), img[..., 0])
    img[..., 1] = np.where(tl, (y * 255) // max(hy - 1, 1), img[..., 1])
    img[..., 2] = np.where(tl, ((x + y) * 255) // max(hx + hy - 2, 1), img[..., 2])
    # Top right: checkerboard, cell size 32 >> band (bands of a quarter of the region's width).
    tr = (y < hy) & (x >= hx)
    band = np.clip((x - hx) * 4 // max(width - hx, 1), 0, 3)
    cell = 32 >> band
    on = ((x // cell + y // cell + seed) % 2) == 1
    colours = np.array([[230, 40, 40], [30, 30, 200], [250, 250, 250], [10, 120, 20]])
    c_on = colours[seed % 4]
    c_off = colours[(seed + 2) % 4]
    for ch in range(3):
        img[..., ch] = np.where(tr, np.where(on, c_on[ch], c_off[ch]), img[..., ch])
    # Bottom left: colour blocks on a grey background.
    bl = (y >= hy) & (x < hx)
    blk = ((x * 5) // max(hx, 1)) + 5 * (((y - hy) * 3) // max(height - hy, 1))
    for ch in range(3):
        val = (blk * (37 + 23 * ch) + seed * 51 + 64 * ch) % 256
        img[..., ch] = np.where(bl, val, img[..., ch])
    # Bottom right: hashed texture, 8 grey levels mixed with a coarse colour field.
    br = (y >= hy) & (x >= hx)
    hsh = _hash(x, y, seed).astype(np.int64)
    for ch in range(3):
        val = ((hsh >> (8 * ch)) & 0xFF) // 2 + ((x // 64 + y // 48 + ch * seed) % 4) * 32
        img[..., ch] = np.where(br, val, img[..., ch])
    # Overlay: thin lines and circles.
    lines = (y % 97 == 13) | (x % 89 == 7) | ((x - y) % 151 == 0) | ((x + 2 * y) % 211 == 5)
    cy, cx = height * 3 // 5, width * 2 // 5
    r2 = (y - cy) ** 2 + (x - cx) ** 2
    ring = ((r2 // 400) % 9 == 0) & (r2 < (min(height, width) // 3) ** 2)
    img[lines] = [255, 255, 0] if seed % 2 else [0, 0, 0]
    img[ring] = [255, 0, 255]
    return np.clip(img, 0, 255).astype(np.uint8)


def standard_images():
    return {name: make_image(h, w, seed) for name, (h, w, seed) in STANDARD.items()}


def image_sha256(img):
    return hashlib.sha256(np.ascontiguousarray(img).tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--png", action="store_true", help="also write PNG files (needs Pillow)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    listing = {}
    for name, img in standard_images().items():
        np.save(os.path.join(args.out, f"{name}.npy"), img)
        if args.png:
            from PIL import Image
            Image.fromarray(img, "RGB").save(os.path.join(args.out, f"{name}.png"))
        listing[name] = {"shape": list(img.shape), "sha256_rgb": image_sha256(img)}
    with open(os.path.join(args.out, "images.json"), "w") as fh:
        json.dump(listing, fh, indent=1)
    print(json.dumps(listing, indent=1))


if __name__ == "__main__":
    main()
