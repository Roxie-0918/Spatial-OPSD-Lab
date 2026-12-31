"""Post-training diagnostic only. No labels or crop scores enter training."""
from pathlib import Path
import time
import torch
from PIL import Image
from transformers import GenerationConfig
from phase95_data import (ROOT,training,read,require,sha,question,tile,endpoint,image_sha,grid_items,TRAIN)
from phase95_eval import prepare
from phase9_route import SOURCE,load_base,predict,save_json
from phase9_report import csv_text


def triplet(uid,img,moves,expected,gold):
    pos=endpoint(5,moves)
    middle=img.crop((112,112,448,448))
    require(all(image_sha(tile(middle,j,3))==image_sha(tile(img,k,5))
                for j,k in enumerate((6,7,8,11,12,13,16,17,18))),"Core pixels")
    focus=tile(img,pos,5).resize((168,168),Image.Resampling.BICUBIC)
    require(image_sha(img)==expected,"Different board")
    return [(dict(id=uid,view=view,gold=gold,source=expected,image=image_sha(im)),im,prompt)
            for view,im,prompt in [
                ("coordinate",img,question(5,moves,True)),
                ("center",middle,question(3,moves,True)),
                ("cell",focus,"What handwritten digit is shown? Reply with the digit only.")]]


def dataset():
    groups,m=training()
    require(m==read(ROOT/"train-split.json"),"Training split")
    old=read(TRAIN/"split.json")["glyphs"]
    labels=[r["gold"] for r,_ in grid_items(914,120,True,set(old["eval"]+old["pilot"]),set()) if r["task"]=="route"]
    jobs=[]
    for i,row in enumerate(m["rows"]):
        if row["size"]!=5 or row["outer"]:
            continue
        for j in (2*i,2*i+1):
            record,img=groups["C"][j]
            jobs.extend(triplet(record["id"],img,row["moves"],record["image_sha256"],labels[j]))
    images={uid:im for uid,im,_ in prepare()}
    for r in read(ROOT/"test.json")["records"]:
        if r["task"]=="short" and r["var"] in ("initial","inner"):
            jobs.extend(triplet(r["id"],images[r["id"]],r["moves"],r["image"],r["gold"]))
    require(len(jobs)==420,"Incomplete diagnostic")
    return jobs


@torch.inference_mode()
def run():
    t=time.monotonic()
    dest=ROOT/"diagnostic.csv"
    require(not dest.exists(),"Already evaluated")
    jobs=dataset()
    model,proc=load_base(Path(read(SOURCE/"step512/config.json")["model"]))
    proc.tokenizer.padding_side="left"
    cfg=GenerationConfig(do_sample=False,max_new_tokens=6,eos_token_id=model.generation_config.eos_token_id,
                         pad_token_id=model.generation_config.pad_token_id)
    rows=[]
    for view in ("coordinate","center","cell"):
        block=[q for q in jobs if q[0]["view"]==view]
        for j in range(0,len(block),8):
            part=block[j:j+8]
            answers=predict(model,proc,cfg,[(im,q) for _,im,q in part])
            rows.extend(dict(r,raw=a) for (r,_,_),a in zip(part,answers,strict=True))
        print(view,len(block),round(time.monotonic()-t,1),flush=True)
    dest.write_bytes(csv_text(rows).encode("utf-8"))
    save_json(ROOT/"diagnostic.json",dict(script=sha(Path(__file__)),csv=sha(dest),test=sha(ROOT/"test.json"),
              train=sha(ROOT/"train-split.json"),seconds=time.monotonic()-t,
              peak=torch.cuda.max_memory_allocated()/2**30,exploratory=True))


if __name__=="__main__":
    run()
