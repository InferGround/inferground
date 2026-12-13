#!/usr/bin/env python3
"""Check src/official.rs RECIPE_SWITCHES against an official launcher recipe.

Every switch the recipe sets (paths, hashes and long values excluded) must
have exactly one entry in the table, every table entry except the Diagnostic ones must be in the
recipe (observation switches are off in a frozen configuration), and fixed values must match. Run it on the recipe adopted at the
freeze before regenerating the defaults.

Switches turned on by default after the freeze (ON_AFTER_FREEZE, the table's
"On by default (added after the official configuration was frozen)" block) are
not in the frozen recipe by construction: they must be Sched entries and are
listed, not reported as stale. One that the recipe does set is an error (the
list is out of date).

Usage:
  check-switch-table.py RECIPE.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

TABLE = Path(__file__).resolve().parent.parent / "src" / "official.rs"
# Sched switches on by default since after the freeze (see the module docstring).
ON_AFTER_FREEZE = {"IG_PRO_SAMPLED_DRAFTS", "IG_PRO_PENALTY_DRAFTS", "IG_PRO_PAGED_COMPRESSOR_STATE",
                   "IG_PRO_SAMPLING_FANOUT", "IG_PRO_VARLEN_LAYER_NO_SYNC", "IG_PRO_PREBUILD_SLOTS",
                   "IG_PRO_BONUS_FROM_GRAPH"}
ENTRY = re.compile(r'\("([A-Z0-9_]+)", "([^"]*)", ([A-Za-z]+)(?:\("([a-z_]+)"\))?\)')


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    env = json.loads(Path(sys.argv[1]).read_text()).get("env", {})
    switches = {k: str(v) for k, v in env.items()
                if not (str(v).startswith("/") or k.endswith("SHA256") or len(str(v)) > 60)}
    table = {}
    for name, value, disposition, key in ENTRY.findall(TABLE.read_text()):
        if name in table:
            print(f"DUPLICATE {name}")
            return 1
        table[name] = (value, disposition, key)
    bad = []
    for name, value in sorted(switches.items()):
        if name not in table:
            bad.append(f"MISSING {name}={value} (classify it in RECIPE_SWITCHES)")
        elif table[name][0] not in ("{}", value) and table[name][1] != "Pinning":
            bad.append(f"VALUE {name}: recipe {value!r}, table {table[name][0]!r}")
    off, after = [], []
    for name in sorted(ON_AFTER_FREEZE):
        if name in switches:
            bad.append(f"LISTED {name} is in the recipe, not on after the freeze (update ON_AFTER_FREEZE)")
        elif name not in table or table[name][1] != "Sched":
            bad.append(f"AFTER_FREEZE {name} is not a Sched entry of the table")
    for name in sorted(set(table) - set(switches)):
        if name in ON_AFTER_FREEZE:
            after.append(name)
        elif table[name][1] in ("Diagnostic", "Feature"):
            # observation switches and later serving features are off in a frozen configuration
            off.append(name)
        else:
            bad.append(f"STALE {name} (not in the recipe)")
    if off:
        print(f"diagnostics off in this recipe: {', '.join(off)}")
    if after:
        print(f"on by default after the freeze: {', '.join(after)}")
    for line in bad:
        print(line)
    print("SWITCH_TABLE_OK" if not bad else "SWITCH_TABLE_FAIL", f"switches={len(switches)} table={len(table)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
