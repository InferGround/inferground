#!/usr/bin/env python3
"""CPU check, at build time, of the trtllm-gen context-attention cubin that vit_fmha_fi.cu hands
to FlashInfer's runner, against the runner's parameter block.

Reads only files (the cubin, FlashInfer's metainfo header, the wheel's checksums.txt, the LAYOUT
line vit_fmha_test.cu printed) and runs the toolkit's cuobjdump on the cubin file (an ELF reader;
it opens no GPU). The parameter block is FlashInfer's own KernelParams
(include/flashinfer/trtllm/fmha/kernelParams.h), compiled from the wheel; this file holds no copy of
it. Checks:
  identity   sha256 of the cubin == --expect-sha256 == its checksums.txt line == the sha256 of the
             kernel's row in flashInferMetaInfo.h; the row is PackedQkv / Dense / Context / Static
  symbol     the kernel is a defined, global STT_FUNC symbol of its own .text.<kernel> section
  params     the kernel has exactly one parameter (EIATTR_KPARAM_INFO index 0, offset 0) whose size
             equals EIATTR_CBANK_PARAM_SIZE and EIATTR_PARAM_CBANK's, and .nv.constant0.<kernel> ==
             0x380 + that size; the size is at most sizeof(KernelParams) as the runner is compiled
             (--layout: struct_bytes) and less than 128 bytes below it (the driver copies the
             kernel's size from the runner's block; FlashInfer's struct is 64-byte aligned for its
             tensor maps, the measured kernel takes 1344 of its 1408 bytes)
  threads    EIATTR_MAX_THREADS == (the row's threads, 1, 1); no required-threads attribute
             disagrees
  cluster    no cluster-shape attribute in the cubin contradicts the launch's cluster (--cluster);
             a cubin without such an attribute (this one) fixes no cluster shape, so the launch's
             cluster (1, 1, 1) is checked against FlashInfer's own choice by vit_fmha_test.cu only
  smem       static shared memory (.nv.shared.<kernel>) plus the row's dynamic shared memory fits
             the device's opt-in limit (--device-smem-optin, B200 by default)
  reads      every parameter-bank load of the kernel's SASS (c[0x0][0x380 + offset]) lies inside
             the parameter block
  tma        the descriptors the kernel prefetches at entry (UTMACCTL.PF on the parameter base
             plus an immediate) sit where the runner stored its four tensor maps (--layout:
             tma_offsets, found by vit_fmha_test.cu in the block it recorded)

Usage: vit_fmha_cubin_check.py --cubin FILE --metainfo HEADER --checksums FILE --layout JSON
         [--kernel NAME] [--expect-sha256 HEX] [--cluster X,Y,Z] [--device-smem-optin N]
         [--cuobjdump PATH] [--json OUT]
Prints a JSON report and VIT_FMHA_CUBIN_CHECK PASS|FAIL. Exit 0 on PASS, 1 on FAIL, 2 on usage.
English-only code (gate: scripts/check-code-english.sh).
"""
import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import sys

KERNEL = "fmhaSm100aKernel_QkvBfloat16OBfloat16H128PackedQkvDenseVarSeqQ256Kv128StaticContext"
SHA = "0db0dd9b17b542984aa0c2ba86dcf544aa58d51cdfa13d7677a6af408722cf8a"
PARAM_BASE = 0x380
LOAD_BYTES = {"": 4, ".64": 8, ".128": 16, ".U8": 1, ".S8": 1, ".U16": 2, ".S16": 2}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def elf_sections_and_symbols(data):
    """Section (name, offset, size) and symbol (name, value, size, info, shndx) tables of an
    ELF64 little-endian file."""
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError("not an ELF64 little-endian file")
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    raw = []
    for i in range(shnum):
        name, stype, _flags, _addr, off, size, link, _info, _align, entsize = struct.unpack_from(
            "<IIQQQQIIQQ", data, shoff + i * shentsize)
        raw.append((name, stype, off, size, link, entsize))
    strtab_off = raw[shstrndx][2]

    def cstr(base, at):
        end = data.index(b"\0", base + at)
        return data[base + at:end].decode()

    sections = [{"name": cstr(strtab_off, s[0]), "type": s[1], "offset": s[2], "size": s[3], "link": s[4],
                 "entsize": s[5]} for s in raw]
    symbols = []
    for s in sections:
        if s["type"] != 2:  # SHT_SYMTAB
            continue
        names = sections[s["link"]]["offset"]
        for i in range(s["size"] // 24):
            st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from(
                "<IBBHQQ", data, s["offset"] + i * 24)
            symbols.append({"name": cstr(names, st_name), "info": st_info, "other": st_other, "shndx": st_shndx,
                            "value": st_value, "size": st_size})
    return sections, symbols


def nv_info_records(data, section):
    """Raw EIATTR records of an .nv.info section: (format, attribute, payload or value)."""
    out = []
    pos, end = section["offset"], section["offset"] + section["size"]
    while pos + 4 <= end:
        fmt, attr, value = struct.unpack_from("<BBH", data, pos)
        pos += 4
        if fmt == 4:  # EIFMT_SVAL: value is the payload size
            out.append((fmt, attr, data[pos:pos + value]))
            pos += value
        else:
            out.append((fmt, attr, value))
    return out


def cuobjdump(tool, args, path):
    done = subprocess.run([tool, *args, path], capture_output=True, text=True, timeout=600,
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    if done.returncode:
        raise RuntimeError(f"{tool} {' '.join(args)} failed: {done.stderr[-400:]}")
    return done.stdout


def named_attributes(elf_text, kernel):
    """{attribute name: [value lines]} of the .nv.info.<kernel> block of `cuobjdump -elf`."""
    lines = elf_text.splitlines()
    try:
        start = lines.index(f".nv.info.{kernel}")
    except ValueError:
        return {}
    out, name = {}, None
    for line in lines[start + 1:]:
        if line.startswith(".") and not line.startswith(".nv.info." + kernel):
            break
        m = re.match(r"\s*Attribute:\s*(\S+)", line)
        if m:
            name = m.group(1)
            out.setdefault(name, [])
            continue
        m = re.match(r"\s*Value:\s*(.*)", line)
        if m and name:
            out[name].append(m.group(1).strip())
    return out


def kernel_sass(sass_text, kernel):
    lines, keep = [], False
    for line in sass_text.splitlines():
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            keep = m.group(1) == kernel
            continue
        if keep:
            lines.append(re.sub(r"/\* 0x[0-9a-f]{16} \*/", "", line).strip())
    return [l for l in lines if l]


def metainfo_row(header, kernel):
    with open(header, encoding="utf-8") as f:
        for line in f:
            if f'"{kernel}"' in line:
                fields = [x.strip() for x in line.strip().lstrip("{").rstrip("},").split(",")]
                name_at = fields.index(f'"{kernel}"')
                sha = [x.strip('"') for x in fields if re.fullmatch(r'"[0-9a-f]{64}"', x)]
                return {"shared_bytes": int(fields[name_at + 1]), "threads": int(fields[name_at + 2]),
                        "qkv_layout": int(fields[name_at + 3]), "mask_type": int(fields[name_at + 5]),
                        "kernel_type": int(fields[name_at + 6]), "tile_scheduler": int(fields[name_at + 7]),
                        "sha256": sha[0] if sha else None}
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cubin", required=True)
    ap.add_argument("--metainfo", required=True)
    ap.add_argument("--checksums", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--kernel", default=KERNEL)
    ap.add_argument("--expect-sha256", default=SHA)
    ap.add_argument("--cluster", default="1,1,1")
    ap.add_argument("--device-smem-optin", type=int, default=232448)
    ap.add_argument("--cuobjdump", default=os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin/cuobjdump"))
    ap.add_argument("--json")
    a = ap.parse_args()
    kernel = a.kernel
    failures, warnings, report = [], [], {"kernel": kernel, "cubin": os.path.basename(a.cubin)}

    def check(ok, what):
        if not ok:
            failures.append(what)
        return ok

    # identity
    digest = sha256(a.cubin)
    listed = None
    with open(a.checksums, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2 and parts[1] == f"{kernel}.cubin":
                listed = parts[0]
    row = metainfo_row(a.metainfo, kernel)
    report["identity"] = {"sha256": digest, "checksums_txt": listed, "metainfo": row}
    check(digest == a.expect_sha256, "cubin sha256 differs from --expect-sha256")
    check(listed == digest, "checksums.txt does not list this sha256 for the kernel")
    check(row is not None and row["sha256"] == digest, "the metainfo row's sha256 differs")
    if check(row is not None, "flashInferMetaInfo.h has no row for the kernel"):
        check((row["qkv_layout"], row["mask_type"], row["kernel_type"], row["tile_scheduler"]) == (1, 0, 0, 0),
              "the metainfo row is not PackedQkv / Dense / Context / Static")

    smem, threads = (row["shared_bytes"], row["threads"]) if row else (0, 0)
    with open(a.layout, encoding="utf-8") as f:
        layout = json.load(f)
    host_bytes = layout["struct_bytes"]
    tma_offsets = sorted(layout["tma_offsets"])

    with open(a.cubin, "rb") as f:
        data = f.read()
    sections, symbols = elf_sections_and_symbols(data)
    by_name = {s["name"]: s for s in sections}

    # symbol
    sym = [s for s in symbols if s["name"] == kernel]
    text = by_name.get(f".text.{kernel}")
    sym_ok = (len(sym) == 1 and (sym[0]["info"] & 0xF) == 2 and (sym[0]["info"] >> 4) == 1 and text is not None
              and sections[sym[0]["shndx"]]["name"] == f".text.{kernel}")
    report["symbol"] = {"found": len(sym), "global_func_in_own_text": sym_ok,
                        "text_bytes": text["size"] if text else None}
    check(sym_ok, "the kernel is not a global function symbol of its own .text section")

    # params (raw .nv.info records, decoded with the toolkit's names as a cross-check)
    info = by_name.get(f".nv.info.{kernel}")
    check(info is not None, "no .nv.info section for the kernel")
    elf_text = cuobjdump(a.cuobjdump, ["-elf"], a.cubin)
    named = named_attributes(elf_text, kernel)
    kparams = named.get("EIATTR_KPARAM_INFO", [])
    sizes = [int(m.group(1), 16) for v in kparams for m in [re.search(r"Size\s*:\s*0x([0-9a-f]+)", v)] if m]
    ords = [(int(m.group(1), 16), int(m.group(2), 16)) for v in kparams
            for m in [re.search(r"Ordinal\s*:\s*0x([0-9a-f]+)\s*Offset\s*:\s*0x([0-9a-f]+)", v)] if m]
    cbank_size = [int(v, 16) for v in named.get("EIATTR_CBANK_PARAM_SIZE", [])]
    param_cbank = named.get("EIATTR_PARAM_CBANK", [])
    pc = re.findall(r"0x([0-9a-f]+)", param_cbank[0]) if param_cbank else []
    pc_word = int(pc[1], 16) if len(pc) == 2 else None
    const0 = by_name.get(f".nv.constant0.{kernel}")
    param_bytes = sizes[0] if len(sizes) == 1 else None
    report["params"] = {"kparam_sizes": sizes, "ordinals_offsets": ords, "cbank_param_size": cbank_size,
                        "param_cbank_word": hex(pc_word) if pc_word is not None else None,
                        "constant0_bytes": const0["size"] if const0 else None,
                        "host_struct_bytes": host_bytes, "host_tma_offsets": tma_offsets,
                        "raw_records": len(nv_info_records(data, info)) if info else 0}
    if check(param_bytes is not None and ords == [(0, 0)], "the kernel does not take exactly one parameter at offset 0"):
        check(cbank_size == [param_bytes], "EIATTR_CBANK_PARAM_SIZE differs from the parameter size")
        check(pc_word == ((param_bytes << 16) | PARAM_BASE), "EIATTR_PARAM_CBANK is not (size, 0x380)")
        check(const0 is not None and const0["size"] == PARAM_BASE + param_bytes,
              ".nv.constant0 is not 0x380 + the parameter size")
        check(param_bytes <= host_bytes and host_bytes - param_bytes < 128,
              "the parameter size is not within 128 bytes below sizeof(KernelParams) of the runner")

    # threads and cluster
    mt = named.get("EIATTR_MAX_THREADS", [])
    mt_vals = [int(x, 16) for x in re.findall(r"0x([0-9a-f]+)", mt[0])] if mt else []
    report["threads"] = {"max_threads": mt_vals}
    check(mt_vals == [threads, 1, 1], "EIATTR_MAX_THREADS differs from the metainfo row's threads")
    for name in ("EIATTR_REQNTID",):
        if name in named:
            vals = [int(x, 16) for x in re.findall(r"0x([0-9a-f]+)", named[name][0])]
            check(vals == [threads, 1, 1], f"{name} differs from the metainfo row's threads")
    cluster = [int(x) for x in a.cluster.split(",")]
    cluster_attrs = {k: v for k, v in named.items() if "CLUSTER" in k}
    report["cluster"] = {"launch": cluster, "attributes": cluster_attrs}
    for k, v in cluster_attrs.items():
        vals = [int(x, 16) for x in re.findall(r"0x([0-9a-f]+)", " ".join(v))]
        if k in ("EIATTR_CTA_PER_CLUSTER", "EIATTR_EXPLICIT_CLUSTER") and vals and vals[:3] != cluster:
            failures.append(f"{k} {vals} contradicts the launch cluster {cluster}")

    # shared memory
    shared = by_name.get(f".nv.shared.{kernel}")
    static_smem = shared["size"] if shared else 0
    report["smem"] = {"static": static_smem, "dynamic": smem, "device_optin": a.device_smem_optin}
    check(static_smem + smem <= a.device_smem_optin, "static plus dynamic shared memory exceeds the opt-in limit")

    # parameter loads in the SASS
    sass = kernel_sass(cuobjdump(a.cuobjdump, ["-sass"], a.cubin), kernel)
    reads = {}
    for line in sass:
        for m in re.finditer(r"\b(U?LDCU?|ULDC|LDC)(\.[0-9A-Z]+)?\s+[^,]+,\s*c\[0x0\]\[0x([0-9a-f]+)\]", line):
            off = int(m.group(3), 16)
            if off < PARAM_BASE:
                continue
            width = LOAD_BYTES.get(m.group(2) or "", None)
            reads.setdefault(off - PARAM_BASE, set()).add(width)
        if re.search(r"c\[0x0\]\[(?!0x[0-9a-f]+\])", line):
            warnings.append(f"indexed parameter-bank access: {line[:120]}")
    mapped = []
    for off in sorted(reads):
        for width in sorted(w for w in reads[off] if w):
            mapped.append({"offset": off, "bytes": width})
            if param_bytes is None or off + width > param_bytes:
                failures.append(f"a load at +{off} x {width} reads past the parameter block")
        if None in reads[off]:
            warnings.append(f"a load of unknown width at +{off}")
    report["reads"] = mapped

    # descriptor prefetches at entry: UTMACCTL.PF [URx] with URx = param base (+ immediate)
    base_regs, tma = set(), []
    for line in sass[:64]:
        m = re.search(r"LDCU\.64 (UR\d+), c\[0x0\]\[0x348\]", line)
        if m:
            base_regs.add(m.group(1))
    offsets = {r: 0 for r in base_regs}
    for line in sass[:64]:
        m = re.search(r"UIADD3 (UR\d+), UP\d, UPT, (UR\d+), 0x([0-9a-f]+), URZ", line)
        if m and m.group(2) in base_regs:
            offsets[m.group(1)] = int(m.group(3), 16)
        m = re.search(r"UTMACCTL\.PF \[(UR\d+)\]", line)
        if m and m.group(1) in offsets:
            off = offsets[m.group(1)]
            tma.append({"offset": off, "runner_map": off in tma_offsets})
            check(off in tma_offsets, f"a descriptor prefetch at +{off} is not where the runner stored a tensor map")
    report["tma_prefetch"] = tma
    check(len(tma) >= 1, "no descriptor prefetch found at the kernel entry")

    report["warnings"] = warnings
    report["failures"] = failures
    verdict = "PASS" if not failures else "FAIL"
    report["verdict"] = verdict
    text = json.dumps(report, indent=1, default=list)
    print(text)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(f"VIT_FMHA_CUBIN_CHECK {verdict} params={param_bytes} reads={len(mapped)} warnings={len(warnings)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
