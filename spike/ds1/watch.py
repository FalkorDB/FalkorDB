"""DS1: RSS watchdog. Every second, the RSS of every redis-server on DS1's ports (26921-26925); when
their sum passes CAP_GB (default 12), kill the largest. Samples to out/watch.jsonl."""
import json, os, sys, time
import psutil

PORTS = {str(p) for p in range(26921, 26926)}
CAP = float(os.environ.get("CAP_GB", "12")) * 2 ** 30
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "watch.jsonl")
idle = 0
while idle < 30:
    procs = []
    for p in psutil.process_iter(["name", "cmdline"]):
        try:
            cl = p.info["cmdline"] or []
            if p.info["name"] == "redis-server" and any(x.rsplit(":", 1)[-1].strip() in PORTS for x in cl if x):
                procs.append((p.memory_info().rss, p, cl))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    idle = 0 if procs else idle + 1
    tot = sum(r for r, _, _ in procs)
    with open(OUT, "a") as f:
        f.write(json.dumps({"t": time.time(), "rss_sum": tot, "n": len(procs), "load": os.getloadavg()}) + "\n")
    if tot > CAP:
        r, p, cl = max(procs, key=lambda x: x[0])
        print(f"RSS sum {tot / 2**30:.2f} GiB over cap: killing {cl}", flush=True)
        p.kill()
    time.sleep(1)
