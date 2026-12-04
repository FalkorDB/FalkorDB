import sys, time
sys.path.insert(0, __import__('os').path.dirname(__file__))
import repro
from repro import q
p, r, d = repro.start(sys.argv[1], 6499)
try:
    docs = repro.ladder_docs()
    repro.build(r, 'g', docs, "data, index")
    q(r,'g',"MATCH (n:D) WHERE n.id < 50 SET n.t = n.t + ' zz'")   # 50 replaced docs: all holders of the df<=50 terms
    for wait in (0, 80, 150):
        time.sleep(wait and 75)
        print(f"50 docs updated, +{wait}s", repro.top_scores(r,'g'), flush=True)
finally:
    p.terminate(); p.wait()
