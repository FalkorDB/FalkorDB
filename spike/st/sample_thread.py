"""ST (#4030): one thread's call tree from a macOS `sample` file, pruned to the frames that hold at
least a share of its samples (default 10%), and the leaf frames of those paths.

  sample_thread.py <sample file> <tid> [min share]

`tid` is the thread id `pthread_threadid_np` gives (the wq row's `tid`), which `sample` prints as
`Thread_<tid>`. Sampling gives a ranking of where the thread's time went, not exact shares.
"""
import re, sys


def thread_block(lines, tid):
    head = re.compile(r"^(\s+)(\d+) Thread_%s\b" % tid)
    for i, ln in enumerate(lines):
        m = head.match(ln)
        if m:
            ind = len(m.group(1))
            out = [ln]
            for x in lines[i + 1:]:
                lead = len(x) - len(x.lstrip(" "))
                if not x.strip() or (lead <= ind and re.match(r"^\s+\d+ Thread_", x)):
                    break
                out.append(x)
            return int(m.group(2)), out
    return None, []


def main():
    path, tid = sys.argv[1], sys.argv[2]
    share = float(sys.argv[3]) if len(sys.argv) > 3 else 0.10
    lines = open(path, errors="replace").read().splitlines()
    total, block = thread_block(lines, tid)
    if total is None:
        print(f"thread {tid} not in {path}")
        return
    print(f"Thread_{tid}: {total} samples")
    pat = re.compile(r"^([\s+!:|]*)(\d+) (.*)$")
    for x in block[1:]:
        m = pat.match(x)
        if not m:
            continue
        n = int(m.group(2))
        if n >= share * total:
            name = re.sub(r"\s+\[0x[0-9a-f]+\].*$", "", m.group(3))
            name = re.sub(r"\(in ([^)]+)\) \+ \d+", r"(\1)", name)
            print(f"{len(m.group(1)):4d} {n:5d} {name[:160]}")


if __name__ == "__main__":
    main()
