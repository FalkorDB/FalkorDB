"""SPIKE D4: for each node first lost at a merge publish, what became of its in-links from outside
its group at that merge's delete step (D4 PREV lines; runs built with the PREV dump only)."""
import collections, re, sys

for f in sys.argv[1:]:
    lines = [l for l in open(f) if l.startswith("D4 ")]
    prev = {}
    for l in lines:
        if l.startswith("D4 PREV"):
            m = re.match(r"D4 PREV merge=(\d+) node=(\d+) class=(\w) lost_in_read_main=(\w+) in_links_in_read_main: (.*)", l.strip())
            prev[(int(m.group(1)), int(m.group(2)))] = m.group(5)
    fate = collections.Counter()
    groups = {}
    for l in lines:
        m = re.match(r"D4 LOST node=(\d+) .*ev=publish\(m(\d+)\) .*class=(\w) .*copies_live=\[([^\]]*)\].*?(group=\{.*\})?$", l.strip())
        if not m:
            continue
        x, mg, cls = int(m.group(1)), int(m.group(2)), m.group(3)
        copies = {int(c) for c in m.group(4).split(",") if c}
        grp = {int(g) for g in re.findall(r"(\d+)(?:\(dead\))?:\[", m.group(5) or "")}
        p = prev.get((mg, x), "")
        outs = []
        for part in re.findall(r"(\d+)\((re-pruned_away;old=\[[^\]]*\];new=\[([^\]]*)\]|kept|deleted;its_in=\[[^\]]*\])\)", p):
            src = int(part[0])
            if src in grp:
                continue
            if part[1] == "kept":
                outs.append("kept")
            elif part[1].startswith("deleted"):
                outs.append("linker deleted, its in-neighbours did not take x")
            else:
                new = {int(c) for c in part[2].split(",") if c}
                outs.append("re-pruned away, a copy kept instead" if new & copies else "re-pruned away, no copy kept")
        key = (mg, frozenset(grp) or frozenset([x]), cls)
        groups.setdefault(key, set()).update(outs)
    for (mg, grp, cls), outs in groups.items():
        fate[(cls, tuple(sorted(outs)) or ("no outside in-link in the read main",))] += 1
    print(f, "(per lost group)")
    for k, v in fate.items():
        print("  ", v, k)
