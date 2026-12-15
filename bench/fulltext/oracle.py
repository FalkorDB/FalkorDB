"""Compare hits and scores of two modules, query by query. usage: oracle.py native.dylib oracle.dylib corpus.jsonl queries.json n_docs"""
import json, os, random, shutil, subprocess, sys, tempfile, time, redis
REDIS=os.environ.get('REDIS_SERVER','redis-server')
nat, ora, corpus, qfile, n = sys.argv[1:6]; n=int(n)
docs=[json.loads(l) for _,l in zip(range(n), open(corpus))]
random.seed(5)
def lit(s): return "'" + s.replace('\\','\\\\').replace("'","\\'") + "'"
def start(mod, port):
    d=tempfile.mkdtemp(prefix='ftoracle'); m=shutil.copy(mod, d+'/m.so')
    p=subprocess.Popen([REDIS,'--port',str(port),'--dir',d,'--save','','--loadmodule',m,'TIMEOUT','0'],stdout=open(d+'/log','w'),stderr=subprocess.STDOUT)
    r=redis.Redis(port=port)
    for _ in range(100):
        try: r.ping(); break
        except Exception: time.sleep(.1)
    return p,r
A,ra=start(nat,6452); B,rb=start(ora,6453)
try:
    for r in (ra,rb):
        for i in range(0,n,2000):
            rows='['+','.join('{i:%d,t:%s,x:%s}'%(d['id'],lit(d.get('title','')),lit(d['text'])) for d in docs[i:i+2000])+']'
            r.execute_command('GRAPH.QUERY','g','UNWIND %s AS r CREATE (:One {id:r.i,x:r.x}), (:Two {id:r.i,t:r.t,x:r.x}), (:Pho {id:r.i,x:r.x})'%rows)
        r.execute_command('GRAPH.QUERY','g',"CREATE FULLTEXT INDEX FOR (d:One) ON (d.x)")
        r.execute_command('GRAPH.QUERY','g',"CREATE FULLTEXT INDEX FOR (d:Two) ON (d.t) OPTIONS {weight:3.0}")
        r.execute_command('GRAPH.QUERY','g',"CREATE FULLTEXT INDEX FOR (d:Two) ON (d.x)")
        r.execute_command('GRAPH.QUERY','g',"CREATE FULLTEXT INDEX FOR (d:Pho) ON (d.x) OPTIONS {phonetic:'dm:en', weight:6.0}")
        while True:
            rows=r.execute_command('GRAPH.QUERY','g','CALL db.indexes() YIELD label, status RETURN label, status')[1]
            if len(rows)>=3 and all(x[1]==b'OPERATIONAL' for x in rows): break
            time.sleep(.2)
    qs=[q if isinstance(q,str) else q['q'] for c in (lambda o: o.values() if isinstance(o,dict) else [o])(json.load(open(qfile))) if isinstance(c,list) for q in c]
    words=[w for d in random.sample(docs,400) for w in d['text'].split() if w.isalnum()]
    w=lambda: random.choice(words)
    for _ in range(150):
        a,b,c=w(),w(),w()
        qs+=[a,f'{a} {b}',f'{a}|{b}',f'({a}|{b}) {c}',f'{a} ~{b}',f'{a} -{b}',f'{a[:3]}*' if len(a)>3 else a, f'%{a}%',f'({a} {b})|{c}']
        t=random.choice(docs)['text'].split(); k=random.randrange(max(1,len(t)-3)); ph=' '.join(x for x in t[k:k+2] if x.isalnum())
        if ph: qs.append(f'"{ph}"')
    bad=0; tot=0; worst={}
    def run(r,label,q):
        try:
            res=r.execute_command('GRAPH.QUERY','g',"CALL db.idx.fulltext.queryNodes('%s', %s) YIELD node, score RETURN node.id, score"%(label,lit(q)))[1]
            return {x[0]:float(x[1]) for x in res}
        except Exception as e: return {'err':str(e)[:60]}
    for label in ('One','Two','Pho'):
        for q in qs+([f'@t:{w()}' for _ in range(60)]+[f'@x:{w()}' for _ in range(60)]+[f'@t:{w()} @x:{w()}' for _ in range(60)] if label=='Two' else []):
            x,y=run(ra,label,q),run(rb,label,q); tot+=1
            if 'err' in x or 'err' in y:
                if ('err' in x)!=('err' in y): bad+=1; print(label,repr(q),'ERR',x if 'err' in x else len(x),y if 'err' in y else len(y))
                continue
            if set(x)!=set(y): bad+=1; print(label,repr(q),'HITS',len(x),len(y)); continue
            d=[(abs(x[k]-y[k])/max(abs(y[k]),1e-9),k) for k in x if abs(x[k]-y[k])>1e-5*max(1e-3,abs(y[k]))]
            if d: bad+=1; m=max(d); print(label,repr(q),'SCORE',f'{len(d)}/{len(x)} differ, e.g. id {m[1]}: {x[m[1]]:.6f} vs {y[m[1]]:.6f}')
    print('checked',tot,'queries;',bad,'differ')
finally:
    A.terminate(); B.terminate()
