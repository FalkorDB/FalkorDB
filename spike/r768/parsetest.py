"""R768: what a 1,000-vector write costs as query text vs as a CYPHER parameter (no index)."""
import json, os, subprocess, sys, time
import redis
so, port = sys.argv[1], int(sys.argv[2])
p = subprocess.Popen(["redis-server", "--port", str(port), "--save", "", "--appendonly", "no",
                      "--loadmodule", so, "THREAD_COUNT", "16"], stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)
c = redis.Redis(port=port, decode_responses=True)
for _ in range(400):
    try:
        c.ping(); break
    except redis.ConnectionError:
        time.sleep(0.05)
f = open(os.path.expanduser("~/r768/data/texts.txt"))
lines = [next(f) for _ in range(6)]
res = {}
for j in range(3):
    t = time.perf_counter(); c.execute_command("GRAPH.QUERY", "g", lines[j]); res[f"text{j}"] = time.perf_counter() - t
for j in range(3, 6):
    rows = lines[j].split("UNWIND ", 1)[1].split(" AS r CREATE", 1)[0]
    q = f"CYPHER rows={rows} UNWIND $rows AS r CREATE (:V {{i: r[0], e: vecf32(r[1])}})"
    t = time.perf_counter(); c.execute_command("GRAPH.QUERY", "g", q); res[f"param{j}"] = time.perf_counter() - t
t = time.perf_counter(); c.execute_command("GRAPH.QUERY", "g", "UNWIND range(1, 1000) AS i CREATE (:W {e: vecf32([x IN range(1, 768) | toFloat(x) / 1000.0])})"); res["generated"] = time.perf_counter() - t
res["count"] = c.execute_command("GRAPH.QUERY", "g", "MATCH (n:V) RETURN count(n)")[1][0][0]
print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in res.items()}))
c.shutdown(nosave=True)
