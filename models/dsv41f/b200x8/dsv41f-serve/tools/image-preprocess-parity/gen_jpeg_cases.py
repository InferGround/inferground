import json, sys, io
import numpy as np
from PIL import Image
src, out = sys.argv[1], sys.argv[2]
cases = [c for c in json.load(open(f"{src}/cases.json")) if c["kind"] != 0][:60]
meta = []
for i, c in enumerate(cases):
    w, h = c["src"]
    arr = np.fromfile(f"{src}/{c['name']}.src", dtype=np.uint8).reshape(h, w, 3)
    img = Image.fromarray(arr)
    q, sub = [(95, 0), (85, 2), (75, 2), (90, 1)][i % 4]   # 4:4:4, 4:2:0, 4:2:0, 4:2:2
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=q, subsampling=sub)
    open(f"{out}/{c['name']}.jpg", "wb").write(buf.getvalue())
    dec = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    np.asarray(dec).tofile(f"{out}/{c['name']}.pil")
    meta.append(dict(name=c["name"], size=[w, h], quality=q, subsampling=sub))
json.dump(meta, open(f"{out}/cases.json", "w")); print(len(meta))
