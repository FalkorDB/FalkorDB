"""P1 (#4030) write path: W5's driver (spike/w5/w5.py, copied to ~/w5) with W's build list = R (64)
and P1's switches set by env on a fresh server per run.
  w5p1.py run CFG N TAG     CFG: off | s (stamps) | e (early, depth P1_DEPTH, default 6) | es (both)
Rows go to ~/p1/out/rows.jsonl (W5's row format, plus the P1 env and VSTATS p1_*)."""
import os, subprocess, sys, time

HOME = os.path.expanduser("~")
sys.path.insert(0, os.path.join(HOME, "w5"))
import redis  # noqa: E402
import w5  # noqa: E402

w5.SO = os.path.join(HOME, "ours", "target", "release", "libfalkordb.so")
w5.OUT = os.path.join(HOME, "p1", "out")
D = os.environ.get("P1_DEPTH", "6")
EXTRA = {"off": {}, "s": {"FALKORDB_VECTOR_P1_STAMPS": "1"}, "e": {"FALKORDB_VECTOR_P1_EARLY": D},
         "es": {"FALKORDB_VECTOR_P1_EARLY": D, "FALKORDB_VECTOR_P1_STAMPS": "1"}}
w5.CFG = {k: (26721 + i, "64") for i, k in enumerate(EXTRA)}


def start(cfg):
    port, lb = w5.CFG[cfg]
    env = {k: v for k, v in os.environ.items() if not k.startswith("FALKORDB_")}
    env.update(w5.OURS_ENV)
    env["FALKORDB_VECTOR_W_LBUILD"] = lb
    env.update(EXTRA[cfg])
    args = ["redis-server", "--port", str(port), "--save", "", "--appendonly", "no",
            "--logfile", os.path.join(w5.OUT, f"{cfg}.log"), "--loadmodule", w5.SO, "THREAD_COUNT", "16"]
    err = open(os.path.join(w5.OUT, f"{cfg}.err"), "a")
    p = subprocess.Popen(args, env=env, stdout=err, stderr=err, stdin=subprocess.DEVNULL, start_new_session=True)
    c = redis.Redis(port=port, decode_responses=True, socket_timeout=None)
    for _ in range(400):
        try:
            c.ping()
            break
        except redis.ConnectionError:
            time.sleep(0.05)
    return p, c, args, env


w5.start = start

if __name__ == "__main__":
    os.makedirs(w5.OUT, exist_ok=True)
    a = sys.argv[1:]
    assert a[0] == "run"
    w5.cmd_run(a[1], int(a[2]), a[3])
