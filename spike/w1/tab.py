import json,sys
for cfg in ("native","rs0","rs4"):
    for f in ("cells","d784"):
        for l in open(f"out/{cfg}.{f}.jsonl"):
            r=json.loads(l)
            print(cfg,r["d"],r["start"],r["per"],"R%d"%r["readers"],"w p50/p99/max %s/%s/%s"%(r["w_p50_ms"],r["w_p99_ms"],r["w_max_ms"]),"r p50/p99 %s/%s n=%s"%(r.get("r_p50_ms"),r.get("r_p99_ms"),r["r_n"]),"ddl",r["ddl_s"])
