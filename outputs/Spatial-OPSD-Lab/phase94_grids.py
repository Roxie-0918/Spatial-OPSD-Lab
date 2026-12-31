"""Matched 3x3 and 5x5 boards for testing frozen spatial adapters."""
import gzip
import hashlib
import json
import random
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
from phase9_data import WORK, MNIST, image_sha
from phase9_report import LAB, R, TRAIN, sha, read, require

PAIRS=40
SEED=9401
D={"up":(-1,0),"down":(1,0),"left":(0,-1),"right":(0,1)}
OPP=dict(up="down",down="up",left="right",right="left")


def endpoint(n,moves):
    y=x=n//2
    for w in moves:
        dy,dx=D[w]
        y,x=y+dy,x+dx
        require(0<=y<n and 0<=x<n,"Path leaves grid")
    return y*n+x


def question(n,moves,direct):
    if direct:
        y,x=divmod(endpoint(n,moves),n)
        return (f"What handwritten digit is in row {y+1}, column {x+1} of the grid? Count rows from the top and columns "
                "from the left, starting at 1. Reply with the digit only.")
    return ("Start at the center cell of the grid. Move one cell "+", then one cell ".join(moves)+
            ". What digit is in the final cell? Reply with the digit only.")


def render(n,tiles):
    img=Image.new("RGB",(112*n,112*n),"white")
    draw=ImageDraw.Draw(img)
    for k in range(1,n):
        draw.line((112*k,0,112*k,112*n-1),fill="#9ca8ad",width=2)
        draw.line((0,112*k,112*n-1,112*k),fill="#9ca8ad",width=2)
    for j,t in enumerate(tiles):
        img.paste(t,(112*(j%n)+14,112*(j//n)+14))
    return img


def seen():
    prior=read(TRAIN/"split.json")["glyphs"]
    old=set().union(*prior.values(),read(R/"phase92-01/split.json")["new_glyphs"],
                    read(R/"phase93-01/split.json")["glyphs"])
    require(len(old)==3240,"Unexpected prior split")
    return old


def prepare(root):
    old=seen()
    for name,digest in MNIST.items():
        require(sha(WORK/name)==digest,name)
    raw,source=[gzip.decompress((WORK/name).read_bytes()) for name in MNIST]
    rng=random.Random(SEED)
    pools=[[] for _ in range(10)]
    for j,d in enumerate(source[8:]):
        pix=raw[16+784*j:16+784*(j+1)]
        key=hashlib.sha256(pix).hexdigest()
        if key not in old:
            pools[d].append((key,pix))
            old.add(key)
    for pool in pools:
        rng.shuffle(pool)
    def balanced():
        pairs=[]
        for _ in range(PAIRS//10):
            p=rng.sample(range(10),10)
            pairs.extend(zip(p,p[1:]+p[:1]))
        rng.shuffle(pairs)
        return pairs
    outer=balanced()
    glyphs=[]
    boards={}
    rows=[]
    jobs=[]
    for i,(a,b) in enumerate(balanced()):
        h="left" if i%2==0 else "right"
        v="up" if i%4<2 else "down"
        u,w=(v,h) if i%8<4 else (h,v)
        paths={"short":[u,w],"side":[u,w,OPP[u]],"detour":[OPP[u],w,u,u],"outer":[u,u,w,w]}
        require(endpoint(3,paths["short"])==endpoint(3,paths["detour"]),"Not matched")
        center=[5*y+x for y in range(1,4) for x in range(1,4)]
        positions=[endpoint(5,paths[k]) for k in ("short","side","outer")]
        p,q,t=positions
        s=24-t
        digits=[rng.randrange(10) for _ in range(25)]
        digits[p],digits[q]=a,b
        others=rng.sample([d for d in range(10) if d not in (a,b)],7)
        for j in center:
            if j not in (p,q):
                digits[j]=others.pop()
        digits[t],digits[s]=outer[i]
        tiles=[]
        for d in digits:
            key,pix=pools[d].pop()
            glyphs.append(key)
            tiles.append(ImageOps.invert(Image.frombytes("L",(28,28),pix)).resize((84,84),Image.Resampling.BICUBIC).convert("RGB"))
        for n in (3,5):
            for variant in ("A","B","C") if n==5 else ("A","B"):
                cells=list(range(25))
                if variant!="A":
                    x,y=(p,q) if variant=="B" else (t,s)
                    cells[x],cells[y]=cells[y],cells[x]
                if n==3:
                    cells=[cells[k] for k in center]
                img=render(n,[tiles[k] for k in cells])
                values="".join(str(digits[k]) for k in cells)
                board=f"{i:02d}-{n}-{variant}"
                boards[board]=dict(grid=values,sha=image_sha(img))
                for task,moves in paths.items():
                    if task=="outer" and (n==3 or variant=="B") or task!="outer" and variant=="C":
                        continue
                    pos=endpoint(n,moves)
                    for direct in [False,True]:
                        if task=="detour" and direct:
                            continue  # the direct short question is identical
                        kind=task+("-coord" if direct else "")
                        uid=board+"-"+kind
                        prompt=question(n,moves,direct)
                        rows.append(dict(id=uid,board=board,pair=i,n=n,task=kind,moves=moves,pos=pos,
                                         prompt=prompt,gold=values[pos]))
                        jobs.append((uid,img,prompt))
    require(len(jobs)==24*PAIRS and len(set(glyphs))==25*PAIRS,"Job counts")
    manifest=dict(seed=SEED,pairs=PAIRS,glyphs=glyphs,boards=boards,rows=rows,script=sha(Path(__file__)),
                  primary="both swapped images correct; compare detour vs short on the same endpoint",
                  controls="direct coordinates; matched central glyphs and same moves across sizes")
    path=root/"manifest.json"
    if not path.exists():
        path.write_text(json.dumps(manifest,ensure_ascii=False,indent=1),encoding="utf-8")
    require(read(path)==manifest,"Protocol drift")
    return sorted(jobs,key=lambda x:x[1].width),6,8,sha(path)
