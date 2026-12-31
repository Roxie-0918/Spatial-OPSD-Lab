"""After fitting, recover labels solely to audit the gate on training examples."""
from collections import Counter
import gzip
from phase9_data import grid_items,WORK
from phase99_design import ROOT,MODELS,TRAIN,read,sha,require,folder
from pathlib import Path


def recover():
    fits={}
    for key in MODELS[1:]:
        f=folder(key)
        meta=read(f/"train.json")
        require(meta["steps"]==sha(f/"steps.json") and meta["adapter"]==sha(f/"adapter.safetensors")
                and meta["protocol"]==sha(f.parent/"protocol.json"),key)
        fits[key]=sha(f/"train.json")
    src=read(TRAIN/"split.json")
    held=set(src["glyphs"]["pilot"]+src["glyphs"]["eval"])
    keys=set()
    stream=(row for row,_ in grid_items(914,120,True,held,keys) if row["task"]=="route")
    rows=[]
    for r,s in zip(stream,src["train"],strict=True):
        require("gold" not in s and r["image_sha256"]==s["image_sha256"] and r["prompt"]==s["route"],s["id"])
        rows.append(dict(id=s["id"],gold=r["gold"]))
    require(keys==set(src["glyphs"]["train"]),"Glyph mismatch")
    name="train-labels-idx1-ubyte.gz"
    require(sha(WORK/name)==read(TRAIN/"plan.json")["train_inputs"][name],"MNIST labels")
    counts=Counter(gzip.decompress((WORK/name).read_bytes())[8:])
    import json
    def lock(file,obj):
        if not file.exists():
            file.write_text(json.dumps(obj,indent=2),encoding="utf8")
        require(read(file)==obj,"Post hoc source changed")
    lock(ROOT/"posthoc.json",dict(script=sha(Path(__file__)),fits=fits,teacher=sha(ROOT/"teacher.json"),
        counts=[counts[i] for i in range(10)],labels=rows))
    print("Verified post-training labels against",len(rows),"image hashes.")


if __name__=="__main__":
    recover()
