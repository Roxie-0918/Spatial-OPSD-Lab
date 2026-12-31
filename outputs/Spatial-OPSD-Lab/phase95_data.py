"""Shared 3x3 cores and 5x5 context for the shortcut experiment."""
import gzip
import hashlib
import random
import re
from pathlib import Path
from PIL import Image, ImageOps
from phase94_grids import WORK, MNIST, render, question, endpoint, image_sha, seen
from phase9_report import R, TRAIN, SEEDS, LAB, read, sha, require
from phase9_data import grid_items

ROOT=R/"phase95-01"
ARMS=("A","B","C","D")


def excluded():
    old=seen()
    for f in ("manifest.json","confirm-plan.json"):
        old.update(read(R/"phase94-01"/f)["glyphs"])
    require(len(old)==5240,"Prior overlap")
    return old


def pool(train,seed,exclude):
    paths=[WORK/k for k in (("train-images-idx3-ubyte.gz","train-labels-idx1-ubyte.gz") if train else MNIST)]
    hashes=read(TRAIN/"plan.json")["train_inputs"] if train else MNIST
    for f in paths:
        require(sha(f)==hashes[f.name],f)
    raw,ys=[gzip.decompress(f.read_bytes()) for f in paths]
    bins=[[] for _ in range(10)]
    used=set(exclude)
    for j,d in enumerate(ys[8:]):
        pix=raw[16+784*j:16+784*(j+1)]
        key=hashlib.sha256(pix).hexdigest()
        if key not in used:
            used.add(key)
            bins[d].append((key,pix))
    rng=random.Random(seed)
    for items in bins:
        rng.shuffle(items)
    glyphs=[]
    def draw(d):
        k,pix=bins[d].pop()
        glyphs.append(k)
        return ImageOps.invert(Image.frombytes("L",(28,28),pix)).resize((84,84),Image.Resampling.BICUBIC).convert("RGB")
    return draw,glyphs


def tile(image,j,n):
    x,y=14+j%n*112,14+j//n*112
    return image.crop((x,y,x+84,y+84))


def swap(image,x,y,n):
    out=image.copy()
    for a,b in ((x,y),(y,x)):
        out.paste(tile(image,a,n),(14+b%n*112,14+b//n*112))
    return out


def training():
    orig=read(TRAIN/"split.json")
    held=set(orig["glyphs"]["pilot"]+orig["glyphs"]["eval"])
    selected=set()
    data=[(r,im) for r,im in grid_items(914,120,True,held,selected) if r["task"]=="route"]
    require(selected==set(orig["glyphs"]["train"]),"Original cores")
    draw,glyphs=pool(True,9510,excluded())
    rng=random.Random(9511)
    center=[6,7,8,11,12,13,16,17,18]
    groups={a:[] for a in ("B","C")}
    manifest=[]
    # Each eight-pair block has one core per corner and size.
    for i in range(120):
        n=5 if (i//8+i//4+i%4)%2==0 else 3
        outer=n==5 and (i//8+i%4)%4 in (0,1)
        a,b=data[2*i:2*i+2]
        refs=orig["train"][2*i:2*i+2]
        moves=re.findall(r"cell (up|down|left|right)\b",refs[0]["route"])
        require(all(r["image_sha256"]==image_sha(im) and r["route"]==rr["prompt"] and "gold" not in r
                    for r,(rr,im) in zip(refs,(a,b),strict=True)),"Core drift")
        if n==3:
            pair=[a[1],b[1]]
        else:
            values=[rng.randrange(10) for _ in range(25)]
            far=endpoint(5,moves*2)
            values[far],values[24-far]=rng.sample([d for d in range(10)
                                        if str(d) not in (a[0]["gold"],b[0]["gold"])],2)
            border={j:draw(d) for j,d in enumerate(values) if j not in center}
            pair=[render(5,[border[j] if j in border else tile(im,center.index(j),3) for j in range(25)]) for _,im in (a,b)]
        rec=dict(pair=i,size=n,moves=moves,outer=outer)
        for arm in groups:
            is_outer=arm=="C" and outer
            route=moves*2 if is_outer else moves
            images=[pair[0],swap(pair[0],far,24-far,5)] if is_outer else pair
            entries=[dict(id=r["id"],pair=i,n=n,route=question(n,route,False),
                          locate=question(n,route,True),image_sha256=image_sha(img))
                     for r,img in zip(refs,images,strict=True)]
            rec[arm]=entries
            groups[arm].extend(zip(entries,images,strict=True))
        manifest.append(rec)
    require(sum(r["outer"] for r in manifest)==30 and len(glyphs)==960,"Unbalanced")
    return groups,dict(rows=manifest,new_glyphs=glyphs)
