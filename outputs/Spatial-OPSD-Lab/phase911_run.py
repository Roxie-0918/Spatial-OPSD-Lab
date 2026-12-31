"""No new optimization. Original, target, outer and unrelated edits use the same prompt."""
from phase911_design import ROOT,KEYS,CONDITIONS,VIEWS,SPEC,excluded,layouts,prompt,plan,require,read,sha
from phase96_eval import setup,select,pool,render,image_sha,lock,evaluate,done
from phase910_design import folder


def prepare():
    ROOT.mkdir(exist_ok=True)
    prior=excluded()
    draw,glyphs=pool(True,SPEC["seed"],prior)
    rows,jobs=[],[]
    for i,r in enumerate(layouts()):
        tiles=[draw(int(d)) for d in r["digits"]]
        new=draw(int(r["new"]))
        imgs={}
        for v in VIEWS:
            cells=tiles.copy()
            if v!="original":
                cells[r[v]]=new
            imgs[v]=render(5,cells)
        rows.append(dict(**r,images={v:image_sha(im) for v,im in imgs.items()}))
        for c in CONDITIONS:
            jobs.extend((i,c,v,im,prompt(r,c)) for v,im in imgs.items())
    require(len(set(glyphs))==len(glyphs)==26*SPEC["n"] and not prior.intersection(glyphs),"Glyphs")
    lock(ROOT/"manifest.json",dict(rows=rows,glyphs=glyphs))
    lock(ROOT/"protocol.json",plan())
    return jobs


if __name__=="__main__":
    jobs=prepare()
    weights=plan()["weights"]
    pending=[k for k in KEYS if not done(ROOT,k,weights[k])]
    if pending:
        model,proc,adapters=setup()
        for k in pending:
            f=folder(k)
            if k!="base":
                require(sha(f/"adapter.safetensors")==read(f/"train.json")["adapter"],k)
            w=select(adapters,k,f)
            require(w==weights[k],k)
            evaluate(ROOT,k,w,model,proc,jobs)
