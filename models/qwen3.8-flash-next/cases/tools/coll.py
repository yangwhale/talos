# coll.py <after_optimizations.txt>: list collectives in an XLA HLO dump by result size (loop bodies counted once).
import collections
import re
import sys

f = sys.argv[1]
DT = {"bf16": 2, "f32": 4, "s32": 4, "u32": 4, "f16": 2, "s8": 1, "u8": 1, "pred": 1, "bf16[": 2}
comp = None
out = []
for l in open(f):
    m = (
        re.match(r"^(?:ENTRY )?%?([\w.\-]+) .*\{$", l.strip())
        if (l.startswith("%") or l.startswith("ENTRY")) and l.rstrip().endswith("{")
        else None
    )
    if m:
        comp = m.group(1)
        continue
    m = re.search(
        r"= \(?([a-z0-9]+)\[([0-9,]*)\][^ ]* (all-gather|reduce-scatter|all-reduce|all-to-all|collective-permute)(-start)?\(",
        l,
    )
    if m:
        dt, shape, op = m.group(1), m.group(2), m.group(3)
        n = 1
        for d in shape.split(","):
            if d:
                n *= int(d)
        on = re.search(r'op_name="([^"]*)"', l)
        on = on.group(1) if on else ""
        out.append((n * DT.get(dt, 4) / 2**20, op, dt + "[" + shape + "]", comp, on[-110:]))
out.sort(reverse=True)
agg = collections.Counter()
for mb, op, _s, _c, _on in out:
    agg[op] += mb
print("total MiB by op (static, loop bodies counted once):", {k: round(v) for k, v in agg.items()})
for r in out[:25]:
    print(f"{r[0]:9.1f} MiB {r[1]:15s} {r[2]:28s} {r[3][:30]:30s} {r[4]}")
