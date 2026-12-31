"""Post hoc unicode normalization, re-execute every short-route tool call."""
from phase913_design import ROOT,KEYS,read,require,sha,plan,terminal,paths
from phase96_report import verified


def normalize(raw,ended):
    if not raw.strip():
        return None
    line=raw.strip().splitlines()[-1].strip()
    return terminal(line.removeprefix("✅").strip(),ended)


def replay_plan():
    p=plan()
    require(p==read(ROOT/"protocol.json"),"Source changed")
    return dict(protocol=sha(ROOT/"protocol.json"),source=sha(ROOT.parents[1]/"phase913_replay.py"),
                reference={k:sha(ROOT/(k+"_long.json")) for k in KEYS},
                rule="post hoc: remove one leading check mark from last nonempty line, keep all other rules")


def source(k):
    rows=verified(ROOT,k+"_long",plan()["weights"][k])
    queries=list(paths())
    require([r["id"] for r in rows[:32]]==[name for name,_ in queries],"Order")
    return {r["id"]:normalize(r["raw"],r["ended"]=="1") for r in rows[:32]}


def run():
    import torch
    import time
    from phase912_run import setup,select,prepare,folder,lock,done,record,vision,crop,image_sha,OCR,VIEWS
    lock(ROOT/"replay.json",replay_plan())
    w=plan()["weights"]
    pending=[k for k in KEYS if not done(ROOT,k+"_replay",w[k])]
    if not pending:
        return
    images={(i,v):img for i,c,v,img,_ in prepare() if c=="route" and v in VIEWS}
    with torch.inference_mode():
        m,p,a=setup()
        for k in pending:
            f=folder(k)
            if k!="base":
                require(sha(f/"adapter.safetensors")==read(f/"train.json")["adapter"],k)
            require(select(a,k,f)==w[k],k)
            torch.cuda.reset_peak_memory_stats()
            start=time.monotonic()
            pos=source(k)
            batch={}
            for (i,v),im in images.items():
                j=pos[f"short-{i//10}"]
                if j is not None:
                    batch[i,v]=(crop(im,j),OCR)
            out=vision(m,p,batch)
            rows=[dict(id=f"read-{i}-{v}",raw=out.get((i,v),""),
                       image=image_sha(batch[i,v][0]) if (i,v) in batch else "",
                       replay=sha(ROOT/"replay.json")) for i,v in images]
            record(ROOT,k+"_replay",w[k],rows,start)


if __name__=="__main__":
    run()
