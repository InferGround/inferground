#!/usr/bin/env python3
"""Extract CUDA ELF images (e_machine=190) embedded in a TileLang executable.so (CPU only).
Usage: extract_embedded_cubin.py <executable.so> <out_dir>  -> prints sha256, size, out path."""
import hashlib, os, struct, sys

def images(blob):
    pos = 0
    while True:
        i = blob.find(b"\x7fELF", pos)
        if i < 0:
            return
        pos = i + 4
        if len(blob) < i + 64 or blob[i + 4] != 2:
            continue
        e_machine = struct.unpack_from("<H", blob, i + 18)[0]
        if e_machine != 190:
            continue
        e_shoff = struct.unpack_from("<Q", blob, i + 40)[0]
        e_shentsize, e_shnum = struct.unpack_from("<HH", blob, i + 58)
        e_phoff = struct.unpack_from("<Q", blob, i + 32)[0]
        e_phentsize, e_phnum = struct.unpack_from("<HH", blob, i + 54)
        end = max(e_shoff + e_shentsize * e_shnum, e_phoff + e_phentsize * e_phnum)
        # also cover section contents
        for s in range(e_shnum):
            off = i + e_shoff + s * e_shentsize
            sh_type = struct.unpack_from("<I", blob, off + 4)[0]
            sh_offset, sh_size = struct.unpack_from("<QQ", blob, off + 24)
            if sh_type != 8:  # SHT_NOBITS
                end = max(end, sh_offset + sh_size)
        yield blob[i:i + end]

if __name__ == "__main__":
    blob = open(sys.argv[1], "rb").read()
    os.makedirs(sys.argv[2], exist_ok=True)
    for n, img in enumerate(images(blob)):
        h = hashlib.sha256(img).hexdigest()
        p = os.path.join(sys.argv[2], f"{h}.cubin")
        open(p, "wb").write(img)
        print(h, len(img), p)
