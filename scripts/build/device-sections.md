# device_digest: what it hashes

`scripts/build/device-sections.py` names the device code of a library built
on the user's machine with one value, the **device_digest** (64 lowercase hex
digits). A model's build record, its sdk manifest and its engine identity pin
this value. `device-sections.py` is the reference implementation: if this
note and the code disagree, the code is right and this note is the bug. An
engine that checks the value again at run time follows these steps exactly.

The value must not depend on the host compiler, the build directory or the
library's file name. It must change whenever the device code or data
changes.

## 1. Extract

Run `cuobjdump --extract-elf all <lib>` in an empty directory. Use the
cuobjdump that sits next to the pinned nvcc. Every file it writes is one
device ELF. The ELF's **name** is the file name with the library's file-name
stem and one dot removed. The stem is everything before the first `.` of the
library's name. For example, `libfoo.so` gives `libfoo.1.sm_100a.cubin`,
whose name is `1.sm_100a.cubin`. A library with no device ELF is an error.

PTX is optional (`--ptx`). `cuobjdump --extract-ptx all` names its files the
same way.

## 2. Normalise

nvcc names a translation unit's anonymous namespace and its internal-linkage
entities in one of two forms:

    _GLOBAL__N__<8 hex>_<len>_<file>_cu_<8 hex>
    _INTERNAL_<8 hex>_<len>_<file>_cu_<8 hex>

Both hex fields change with the build environment while the code does not.
Scan the bytes of each extracted file for the regular expression
`(_GLOBAL__N__|_INTERNAL_)([0-9a-f]{8})_([0-9]+)_`. For each match, let
*n* be the decimal `<len>` field and *t* the offset just past the match plus
*n*. The match is rewritten only if all of these hold:

- *n* ≥ 3;
- the 3 bytes before *t* are `_cu`;
- the byte at *t* is `_`;
- the 8 bytes after that are lowercase hex.

Then both 8-hex fields (the one after the prefix and the one after `_cu_`)
are overwritten with ASCII `0`. The length does not change, so every offset
in the file stays valid. Matches are found on the original bytes, left to
right, and never overlap.

This applies wherever the name occurs: section contents, section names and
symbol names.

## 3. ELF digest

Each normalised device ELF must be a 64-bit, little-endian ELF file. Feed
SHA-256, in this order:

1. The ELF header:
   `"ELF\0"` + bytes 4..8 of `e_ident` (class, data, version, OS ABI, ABI
   version) + `e_type` (u16) + `e_machine` (u16) + `e_version` (u32) +
   `e_flags` (u32), little-endian.
2. Every section header, in index order from 0, **except sections of type
   SHT_STRTAB (3)**. String tables (`.strtab`, `.shstrtab`) are not hashed,
   and neither are section names. For each section, add:
   - `index` (u32), `sh_type` (u32), `sh_flags` (u64), `sh_size` (u64),
     `sh_link` (u32), `sh_info` (u32), `sh_addralign` (u64) and
     `sh_entsize` (u64), packed little-endian;
   - the 32-byte binary SHA-256 of the section body. The body is the
     `sh_size` bytes at `sh_offset`, except:
     - SHT_NOBITS (8): the body is empty;
     - SHT_SYMTAB (2): the first 4 bytes (`st_name`, an offset into a string
       table) of every 24-byte entry are written as zero before hashing.

`sh_name`, `sh_addr` and `sh_offset` are not hashed. Neither are the program
headers or the rest of the file.

The ELF digest is the hex SHA-256 of all of that.

A PTX file's digest is the hex SHA-256 of its normalised bytes.

## 4. device_digest

Build the text:

- one line `elf <name> <ELF digest>\n` per device ELF, sorted by the UTF-8
  bytes of the name;
- then, only with PTX, one line `ptx <name> <PTX digest>\n` per PTX file,
  sorted the same way. When the library has no PTX, there are no `ptx`
  lines.

Fields are separated by one space, and every line ends with LF, the last one
included. The device_digest is the hex SHA-256 of this text in UTF-8.

`device-sections.py digest --lines <lib>` prints the digest, then this text
with each line indented by four spaces.

## 5. Interface

    python3 -I scripts/build/device-sections.py digest [--cuobjdump BIN] [--ptx] LIB

The output is exactly one line on stdout: the device_digest. The exit status
is 0 on success, and 1 with a message on stderr on failure. cuobjdump is
`--cuobjdump` if given, else the first of these that exists:
`$INFERGROUND_NATIVE_CUDA_HOME/bin`, `$CUDA_HOME/bin`, `PATH`,
`/usr/local/cuda/bin`.

## 6. Test vectors

`scripts/build/native-build-selftest.py` pins the algorithm on fixed ELF
files, so a change to the algorithm fails the self-test. To check real
libraries, set `DEVICE_SECTIONS_VECTORS` to a JSON file of the form
`{"cuobjdump": ..., "vectors": {path: digest}}`.

Values below are with cuobjdump from CUDA 13.0 (V13.0.88) and no `--ptx`:

| library | device_digest |
|---|---|
| FlashInfer 0.7.4 fmha, rebuilt (GCC 13.3.0) | `2cb590c97d3a4fe18bdefabb1e9aaf8882b4d47ff818fcff86fa3ffea3620845` |
| the same sources, prebuilt upstream (another GCC) | `2cb590c97d3a4fe18bdefabb1e9aaf8882b4d47ff818fcff86fa3ffea3620845` |
| FlashInfer 0.7.1 fmha, built with relative paths and stripped | `12c7c8b32178be217c61b63a799e914c5a93c959b012abba2c0fc4d59aab63ea` |
| the same sources, built under an absolute path, not stripped | `12c7c8b32178be217c61b63a799e914c5a93c959b012abba2c0fc4d59aab63ea` |

In each pair, the device code is the same, but the string tables and the
anonymous-namespace hex of three of the four device ELFs differ.
