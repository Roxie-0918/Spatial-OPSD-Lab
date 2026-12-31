"""Fresh matched layouts plus frozen real-image checks, no answer options."""
from PIL import Image
from phase910_design import (ROOT,R,N,SEED,SIZES,old,designs,endpoint,read,sha,require,plan)
from phase96_eval import pool,render,question,image_sha,lock
from phase94_infer import count_data,csv_rows
from phase9_data import horizontal


def grid_tasks():
    prior=old()
    require(len(prior)==10400,"Unexpected previous split")
    draw,glyphs=pool(False,SEED,prior)
    boards=[]
    jobs={"small":[],"large":[]}
    for b in designs():
        i=b["pair"]
        tiles=[draw(int(d)) for d in b["digits"]]
        boards.append(b)
        for n,group in [(3,"small"),(5,"large")]:
            for var in ("A","B","C") if n==5 else ("A","B"):
                cells=list(range(25))
                if var!="A":
                    x,y=(b["target"],b["side"]) if var=="B" else (b["far"],24-b["far"])
                    cells[x],cells[y]=cells[y],cells[x]
                if n==3:
                    cells=[k for j,k in enumerate(cells) if j%5 in (1,2,3) and j//5 in (1,2,3)]
                img=render(n,[tiles[j] for j in cells])
                digest=image_sha(img)
                for task in ("short","side","detour","outer","coordinate"):
                    if task=="outer" and (n==3 or var=="B") or task=="coordinate" and (n==3 or var=="C"):
                        continue
                    if var=="C" and task not in ("short","outer"):
                        continue
                    moves=b["routes"]["short" if task=="coordinate" else task]
                    pos=cells[endpoint(n,moves)]
                    q=question(n,moves,task=="coordinate")
                    r=dict(id=f"g{i:02d}-{n}-{task}-{var}",task=f"g{n}_{task}",group=str(i),view=var,
                           prompt=q,gold=b["digits"][pos],image=digest)
                    jobs[group].append((r,img))
    require(len(set(glyphs))==len(glyphs)==25*N and not prior.intersection(glyphs),"Glyph overlap")
    return jobs,dict(boards=boards,glyphs=glyphs)


def nyu():
    root=R/"nyu-88"
    result=[]
    for x in read(root/"manifest.json")["examples"]:
        if x["split"]!="eval":
            continue
        file=root/x["image"]
        require(sha(file)==x["image_sha256"],x["id"])
        with Image.open(file) as im:
            img=im.convert("RGB")
        a,b=x["options"]
        gold=min((a,b),key=lambda o:o["depth_m"])["name"]
        require(gold==(a,b)["AB".index(x["answer"])]["name"] and a["name"]!=b["name"],"Depth")
        for order,(first,second) in (("orig",(a,b)),("swap",(b,a))):
            q=(f"Compare the {first['name']} and the {second['name']} in this photo. "
               "Which object is closer to the camera along the viewing direction? Compare the typical depth "
               "of each visible object. Reply with the closer object's English name only.")
            result.append((dict(id=x["id"]+"-"+order,task="nyu",group=x["scene"],view=order,prompt=q,
                                gold=gold,image=image_sha(img),first=first["name"],second=second["name"],
                                first_depth=first["depth_m"],second_depth=second["depth_m"]),img))
    return result


def real(task):
    count=task=="count"
    original=R/("phase9-count-01" if count else "phase9-horizontal-01")
    require(sha(original/"scores.csv")==read(original/"verified.json")["scores"],"Original set")
    reference=[x for x in csv_rows(original/"scores.csv") if x["arm"]=="base"]
    result=[]
    for (r,im),ref in zip(count_data() if count else horizontal(),reference,strict=True):
        require(all(str(v)==ref[k] for k,v in r.items()),r["id"])
        result.append((dict(id=r["id"],task=task,group=r["image_sha256"] if count else r["pair"],
                    view="single" if count else ("mirror" if r["id"].endswith("-1-x") else "orig"),
                    prompt=r["prompt"],gold=r["gold"],image=image_sha(im)),im))
    return result


def prepare():
    jobs,manifest=grid_tasks()
    jobs.update(nyu=nyu(),coco=real("coco"),count=real("count"))
    for name,items in jobs.items():
        require(len(items)==SIZES[name][0]==len({r["id"] for r,_ in items}),name)
    manifest["rows"]={name:[r for r,_ in items] for name,items in jobs.items()}
    ROOT.mkdir(exist_ok=True)
    lock(ROOT/"manifest.json",manifest)
    lock(ROOT/"protocol.json",plan())
    return jobs
