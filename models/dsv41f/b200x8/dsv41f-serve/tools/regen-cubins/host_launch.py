#!/usr/bin/env python3
"""Recover TileLang's generated host launches from host_kernel.cu (tvm_ffi backend), CPU only.

For each TVMFFIFunctionCall(<kernel>_packed, stack, N) the preceding stack slot
assignments are the kernel arguments followed by the launch extents
(grid dims, block dims as bound in TIR) and the dynamic shared-memory bytes.
Prints [{kernel, slots:[expr...]}] in call order.
Usage: host_launch.py <host_kernel.cu>
"""
import json
import re
import sys


def launches(text):
    slots = {}
    out = []
    assign = re.compile(r"\(\(\(TVMFFIAny\*\)stack_ffi_any\)\[(\d+)\]\.(v_int64|v_ptr|v_float64)\) = (.*);")
    call = re.compile(r"TVMFFIFunctionCall\((\w+)_packed, \(TVMFFIAny\*\) stack_ffi_any, (\d+),")
    for line in text.splitlines():
        m = assign.search(line)
        if m:
            idx, _, expr = m.groups()
            if not expr.startswith("(int64_t)0") or int(idx) not in slots:
                slots[int(idx)] = expr.strip()
            continue
        m = call.search(line)
        if m:
            name, n = m.group(1), int(m.group(2))
            out.append(dict(kernel=name, slots=[slots.get(i) for i in range(n)]))
            slots = {}
    return out


if __name__ == "__main__":
    print(json.dumps(launches(open(sys.argv[1]).read()), indent=1))
