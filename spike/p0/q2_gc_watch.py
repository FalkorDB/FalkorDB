import sys, time
sys.path.insert(0, __import__('os').path.dirname(__file__))
import repro
from repro import q
p, r, d = repro.start(sys.argv[1], int(sys.argv[2]))
try:
    docs = repro.ladder_docs()
    repro.build(r, 'g', docs, "data, index, SET n.t = n.t + ' zz'")
    t0=time.time()
    for wait in (0, 35, 70, 130, 200):
        time.sleep(max(0, wait-(time.time()-t0)))
        print(wait, repro.top_scores(r,'g'), flush=True)
    # more deletes: push well past any clean threshold
    for i in range(3): q(r,'g',"MATCH (n:D) SET n.t = n.t + ' zy'")
    print('after 3 more updates', repro.top_scores(r,'g'), flush=True)
    time.sleep(70)
    print('+70s', repro.top_scores(r,'g'), flush=True)
    print(open(d+'/redis.log').read()[-3000:])
finally:
    p.terminate(); p.wait()
