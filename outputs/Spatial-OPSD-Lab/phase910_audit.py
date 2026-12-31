"""Offline pairing and reference checks. No inference, external data or third-party imports."""
from collections import defaultdict
from phase910_design import (ROOT,R,MODELS,old,read,require,sha,plan,designs,SIZES,N)
from phase9_report import csv_rows,verify_data_source
from phase96_report import verified
from phase99_audit import training,check_panel


def check_grid(rows,boards):
    images={}
    seen=set()
    for x in rows:
        i=int(x["group"])
        b=boards[i]
        size,name=x["task"].split("_")
        v=x["view"]
        key=f'g{i:02d}-{size[1:]}-{name}-{v}'
        require(x["id"]==key and key not in seen,key)
        seen.add(key)
        require(images.setdefault((i,size,v),x["image"])==x["image"],key)
        pos=b[{"outer":"far","side":"side"}.get(name,"target")]
        if v=="B":
            pos=b["side"] if pos==b["target"] else b["target"]
        if v=="C" and name=="outer":
            pos=24-pos
        require(x["gold"]==b["digits"][pos],key)
        if name=="coordinate":
            y,z=divmod(b["target"],5)
            q=(f"What handwritten digit is in row {y+1}, column {z+1} of the grid? Count rows from the top and columns "
               "from the left, starting at 1. Reply with the digit only.")
        else:
            q=("Start at the center cell of the grid. Move one cell "+", then one cell ".join(b["routes"][name])+
               ". What digit is in the final cell? Reply with the digit only.")
        require(x["prompt"]==q,key)
    expected={f"g{i:02d}-{n}-{t}-{v}" for i in range(N) for n in (3,5)
              for t in (["short","side","detour"]+["outer","coordinate"]*(n==5))
              for v in ("AC" if t=="outer" else "ABC" if n==5 and t=="short" else "AB")}
    require(seen==expected and len(set(images.values()))==len(images)==5*N,"View coverage")


def check_real(rows):
    root=R/"phase88-01"
    require(sha(root/"scores.csv")==read(root/"verified.json")["scores_sha256"],"NYU reference")
    nyu={r["id"]+"-"+r["order"]:r for r in csv_rows(root/"scores.csv") if r["arm"]=="base" and r["group"]=="new"}
    groups=defaultdict(dict)
    for x in rows["nyu"]:
        ref=nyu[x["id"]]
        first,second=x["first"],x["second"]
        require((first,second)==(ref["A"],ref["B"]) and x["gold"]==ref[ref["gold"]]
                and x["view"]==ref["order"] and first!=second,x["id"])
        a,b=x["first_depth"],x["second_depth"]
        require(min(a,b)>0 and a!=b and x["gold"]==(first if a<b else second),x["id"])
        require(x["prompt"]==(f"Compare the {first} and the {second} in this photo. "
               "Which object is closer to the camera along the viewing direction? Compare the typical depth "
               "of each visible object. Reply with the closer object's English name only."),x["id"])
        groups[x["group"]][x["view"]]=x
    require(len(groups)==len({x["image"] for x in rows["nyu"]})==64,"Scene count")
    for d in groups.values():
        a,b=d["orig"],d["swap"]
        require(a["id"][:-5]==b["id"][:-5] and a["image"]==b["image"] and
                (a["first_depth"],a["second_depth"])==(b["second_depth"],b["first_depth"]),"NYU pair")
    for name,source in [("coco","horizontal"),("count","count")]:
        root=R/f"phase9-{source}-01"
        require(sha(root/"scores.csv")==read(root/"verified.json")["scores"],source)
        ref=[r for r in csv_rows(root/"scores.csv") if r["arm"]=="base"]
        for x,y in zip(rows[name],ref,strict=True):
            require(all(x[k]==y[k] for k in ("id","prompt","gold")),x["id"])
            if name=="coco":
                require(x["image"]==y["image_sha256"] and x["group"]==y["pair"] and
                        x["view"]==("mirror" if y["id"].endswith("-1-x") else "orig"),x["id"])
            else:
                require(x["group"]==y["image_sha256"] and x["view"]=="single",x["id"])
    for a,b in zip(rows["coco"][::2],rows["coco"][1::2],strict=True):
        require(a["group"]==b["group"] and int(a["gold"])+int(b["gold"])==1000,"Mirror")
    require(len({r["group"] for r in rows["coco"]})==53 and
            len({r["group"] for r in rows["count"]})==485,"Group count")


def records():
    check_panel()
    training()
    verify_data_source(read(R/"phase98-01/protocol.json")["scripts"]["phase9_data.py"])
    protocol=plan()
    require(read(ROOT/"protocol.json")==protocol,"9.10 protocol")
    m=read(ROOT/"manifest.json")
    glyphs=m["glyphs"]
    require(len(old())==10400 and not old().intersection(glyphs) and
            len(set(glyphs))==len(glyphs)==25*N,"Glyph overlap")
    rows=m["rows"]
    require(m["boards"]==list(designs()) and set(rows)==set(SIZES),"Design")
    check_grid(rows["small"]+rows["large"],m["boards"])
    check_real(rows)
    table=[]
    for name,(n,_,_) in SIZES.items():
        batch=rows[name]
        require(len(batch)==len({r["id"] for r in batch})==n and
                (name in ("small","large") or all(r["task"]==name for r in batch)),name)
        for key in MODELS:
            output=verified(ROOT,key+"_"+name,protocol["weights"][key])
            for x,y in zip(batch,output,strict=True):
                require(x["id"]==y["id"] and isinstance(y["raw"],str),key)
                x[key]=y["raw"]
        table.extend(batch)
    return table
