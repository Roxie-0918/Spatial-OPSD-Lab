"""Fresh balanced test. The panels are locked before training, scored only after fitting."""
from phase99_design import (MODELS,ROOT,VIEWS,SPEC,read,sha,require,prior_glyphs,layouts,folder,protocol)
from phase96_eval import pool,render,image_sha,question,lock,setup,select,evaluate


def panel(make_jobs):
    old=prior_glyphs()
    draw,keys=pool(False,SPEC["seed"],old)
    records=[]
    jobs=[]
    for row in layouts():
        pos=row["places"][0]
        tiles=[draw(int(d)) for d in row["grid"]+row["new"]]
        images=[render(3,tiles[:9])]+[render(3,[tiles[9] if j==idx else tiles[j] for j in range(9)])
                                      for idx in row["places"][:2]]
        records.append(dict(**row,images=list(map(image_sha,images))))
        if make_jobs:
            h="right" if pos%3 else "left"
            v="down" if pos//3 else "up"
            for order,moves in (("H",[h,v]),("V",[v,h])):
                jobs.extend((row["id"],order,view,img,question(3,moves,False))
                            for view,img in zip(VIEWS,images,strict=True))
    require(len(set(keys))==len(keys)==SPEC["n"]*10 and not old.intersection(keys),"Glyph overlap")
    lock(ROOT/"test.json",dict(records=records,glyphs=keys))
    lock(ROOT/"protocol.json",protocol())
    return jobs


def run():
    jobs=panel(True)
    for k in MODELS[1:]:
        f=folder(k)
        meta=read(f/"train.json")
        require(sha(f/"adapter.safetensors")==meta["adapter"] and meta["steps"]==sha(f/"steps.json")
                and meta["protocol"]==sha(f.parent/"protocol.json"),k)
    m,p,a=setup()
    for k in MODELS:
        evaluate(ROOT,k,select(a,k,folder(k)),m,p,jobs)


if __name__=="__main__":
    run()
