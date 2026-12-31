"""Run deterministic instruction-to-coordinate rewriting with the untouched base.
The 160 images for this reference are pinned by the Phase 9.3 manifest."""
import csv
import torch
from pathlib import Path
from PIL import Image
from transformers import GenerationConfig
from phase93_train import ROOT, dataset, SOURCE, read, sha, load_base, predict, transform, reverse, save_json
from phase9_data import WORK, image_sha
from phase87_lock import require
import gzip


def catalog():
    raw = gzip.decompress((WORK/"t10k-images-idx3-ubyte.gz").read_bytes())[16:]
    labels = gzip.decompress((WORK/"t10k-labels-idx1-ubyte.gz").read_bytes())[8:]
    out = {}
    from PIL import ImageOps
    for i,c in enumerate(labels):
        tile = Image.frombytes("L",(28,28),raw[i*784:(i+1)*784])
        key = image_sha(ImageOps.invert(tile).resize((84,84),Image.Resampling.BICUBIC).convert("RGB"))
        require(out.setdefault(key,str(c))==str(c),"Duplicate labels")
    return out


@torch.inference_mode()
def run():
    _,examples = dataset()
    lookup = catalog()
    model,proc = load_base(Path(read(SOURCE/"step512/config.json")["model"]))
    proc.tokenizer.padding_side = "left"
    cfg = GenerationConfig(do_sample=False,max_new_tokens=6,eos_token_id=model.generation_config.eos_token_id,
                           pad_token_id=model.generation_config.pad_token_id)
    path = ROOT/"reference.csv"
    (ROOT/"grids").mkdir(exist_ok=True)
    with path.open("x",encoding="utf-8-sig",newline="") as f:
        w = csv.writer(f)
        w.writerow(["id","image_sha256","grid","answer"])
        for i in range(0,len(examples),4):
            part = examples[i:i+4]
            prompts = [(img,transform(r["original"])[0]) for r,img in part]
            for (r,img),(_,q) in zip(part,prompts,strict=True):
                require(q==transform(reverse(r["original"]))[0]==r["locate"],"Interpreter mismatch")
                require(image_sha(img)==r["image_sha256"],"Changed pixels")
            answers = predict(model,proc,cfg,prompts)
            for (r,img),answer in zip(part,answers,strict=True):
                grid = "".join(lookup[image_sha(img.crop((x,y,x+84,y+84)))] for y in (14,126,238) for x in (14,126,238))
                require(len(set(grid))==9,r["id"])
                img.save(ROOT/"grids"/(r["id"]+".png"))
                w.writerow([r["id"],r["image_sha256"],grid,answer])
    save_json(ROOT/"reference.json",dict(sha256=sha(path),script=sha(Path(__file__)),n=len(examples)))


if __name__=="__main__":
    run()
