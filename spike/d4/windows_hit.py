"""SPIKE D4: for each D4 lost window (LOST to FOUND/GONE/end), whether any read missed the node in it."""
import json, re, sys, collections
for err, js in zip(sys.argv[1::2], sys.argv[2::2]):
    mr = {int(k): v for k, v in json.load(open(js)).get("missing_ranges", {}).items()}
    open_, wins = {}, []
    for l in open(err):
        m = re.match(r"D4 (LOST|FOUND|GONE) node=(\d+) ver=(\d+) .*?class=(\w)", l) or re.match(r"D4 (LOST|FOUND|GONE) node=(\d+) ver=(\d+) .*last_class=(\w)", l)
        if not m:
            continue
        k, x, v = m.group(1), int(m.group(2)), int(m.group(3))
        if k == "LOST":
            open_[x] = (v, m.group(4))
        elif x in open_:
            v0, c = open_.pop(x)
            wins.append((x, v0, v, c))
    for x, (v0, c) in open_.items():
        wins.append((x, v0, 10**12, c))
    hit = collections.Counter()
    for x, a, b, c in wins:
        h = any(lo < b and hi >= a for lo, hi, _ in mr.get(x, []))
        hit[(c, "missed by a read" if h else "no read missed it")] += 1
    print(err, dict(hit))
