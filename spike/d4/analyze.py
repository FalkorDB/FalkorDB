"""SPIKE D4: summarise the D4 lines of one history run (.err) against its driver result (.json).

usage: analyze.py <run.err> <run.json>
"""
import collections, json, re, sys

KV = re.compile(r"(\w+)=(\[[^\]]*\]|\{[^}]*\}|\S+)")


def parse(line):
    head, _, rest = line.partition(" ev=")
    d = dict(KV.findall(head))
    ev, _, tail = rest.partition(" graph=") if " graph=" in rest else (rest.split(" lost_ver=")[0], "", "")
    if " graph=" in rest:
        d.update(dict(KV.findall("graph=" + tail)))
    else:
        d.update(dict(KV.findall(rest)))
    d["ev"] = ev.strip()
    return d


def ev_kind(ev):
    if ev.startswith("apply"):
        m = re.match(r"apply\(rm=\[(.*?)\],add=\[(.*?)\],froze=(\w+)\)", ev)
        rm, add, froze = m.group(1), m.group(2), m.group(3)
        rm = {int(x) for x in rm.split(", ") if x}
        add = {int(x) for x in add.split(", ") if x}
        if rm & add:
            k = "write:update"
        elif rm:
            k = "write:remove"
        else:
            k = "write:add"
        return k + (" (W froze)" if froze == "true" else "")
    if ev.startswith("publish"):
        return "merge publish"
    return ev


def gkind(g):
    return "frozen" if g.startswith("f") else g


def main():
    err, js = sys.argv[1], sys.argv[2]
    lines = [l.rstrip("\n") for l in open(err) if l.startswith("D4 ")]
    out = json.loads(open(js).read())
    lost = collections.Counter()
    lost_nodes = {}
    found = collections.Counter()
    gone = collections.Counter()
    change = collections.Counter()
    mstep = collections.Counter()
    mstep_nodes = collections.defaultdict(set)
    open_nodes = {}
    msteps = {}
    first_step = collections.Counter()
    self_found = collections.Counter()
    windows = collections.defaultdict(list)  # node -> [(lost_ver, end_ver or None, how)]
    for l in lines:
        kind = l.split()[1]
        if kind == "MSTEP":
            d = dict(KV.findall(l))
            mstep[(d["step"], d["class"])] += 1
            mstep_nodes[(d["step"], d["class"])].add(int(d["node"]))
            msteps.setdefault((int(d["merge"]), int(d["node"])), []).append(d["step"])
            continue
        if kind == "PREV":
            continue
        d = parse(l)
        x = int(d["node"])
        if kind == "LOST":
            lost[(ev_kind(d["ev"]), gkind(d["graph"]), d["class"])] += 1
            m = re.match(r"publish\(m(\d+)\)", d["ev"])
            if m:
                steps = msteps.get((int(m.group(1)), x), [])
                first_step[steps[0] if steps else "none (only with newer graphs)"] += 1
            open_nodes[x] = (int(d["ver"]), d)
        elif kind == "CHANGE":
            change[(ev_kind(d["ev"]), d["graph"].split("->")[0][:1] + "->" + gkind(d["graph"].split("->")[1]), d["class"])] += 1
        elif kind in ("FOUND", "GONE"):
            k = (ev_kind(d["ev"]), d.get("last_class"))
            (found if kind == "FOUND" else gone)[k] += 1
            if kind == "FOUND" and d["ev"].startswith("apply"):
                self_found["the found node itself written" if re.search(rf"[\[ ]{x}[,\]]", d["ev"]) else "another node written"] += 1
            v0 = int(d["lost_ver"])
            windows[x].append((v0, int(d["ver"]), kind, ev_kind(d["ev"])))
            open_nodes.pop(x, None)
    for x, (v0, d) in open_nodes.items():
        windows[x].append((v0, None, "END", ""))
    print(f"== {err}")
    print(f"bad_reads {out.get('bad_reads')} of {out.get('reads_checked')}; final_knn_missing {out.get('final_knn_missing')}; "
          f"merges published {out['counters'].get('m_published')}; rebases {out['counters'].get('rebases')}; "
          f"stranded {out['counters'].get('m_stranded')} rescued {out['counters'].get('m_rescued')} lost {out['counters'].get('m_lost')}")
    print("D4 lines:", len(lines))
    print("LOST by (event, graph, class):")
    for k, v in sorted(lost.items(), key=lambda kv: -kv[1]):
        print("  ", k, v)
    print("CHANGE (event, graph from->to, class):", dict(change))
    print("FOUND by (event, last class):", dict(found))
    print("GONE by (event, last class):", dict(gone))
    print("MSTEP by (step, class):", dict(mstep))
    print("LOST at a merge publish, first step of that merge that left it unfindable:", dict(first_step))
    print("FOUND by a write:", dict(self_found))
    print("still lost at end:", sorted(open_nodes))
    # reads vs check windows
    mr = out.get("missing_ranges", {})
    covered, uncovered = 0, []
    for x, rs in mr.items():
        x = int(x)
        for a, b, n in rs:
            ok = any(v0 <= a and (v1 is None or b < v1 or b <= v1) for v0, v1, _, _ in windows.get(x, []))
            if ok:
                covered += n
            else:
                uncovered.append((x, a, b, n))
    tot = sum(n for rs in mr.values() for _, _, n in rs)
    print(f"missed (node, version) pairs in reads: {tot}; inside a D4 lost window: {covered}; outside: {sum(u[3] for u in uncovered)}")
    if uncovered:
        print("  outside windows (node, from, to, versions):", uncovered[:15])
    print("windows (node: lost_ver..end_ver how):")
    for x in sorted(windows):
        print("  ", x, [(a, b, h, e) for a, b, h, e in windows[x]][:6])


if __name__ == "__main__":
    main()
