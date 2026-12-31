"""Free generation only. No answer candidates, scoring labels or caption in model inputs."""
import argparse
import csv
import hashlib
import io
import json
import time
from pathlib import Path
from PIL import Image, ImageOps
import torch
from transformers import GenerationConfig
from phase86_eval import (SOURCE,LOCK,read,sha,load_base,attach_adapters,adapter_parameters,
                          fingerprint,reload_adapter,set_adapter_mode)
from phase87_lock import LAB, require

WORK = LAB.parents[1]/"work"
COUNT = WORK/"countbench.parquet"
COUNT_SHA = "a3345e936f1c78742038c906314fb440a5b8e206d66468a64d3cdb05d81190bd"
COUNT_URL = "https://huggingface.co/datasets/vikhyatk/CountBenchQA/resolve/76d600309e9d6147bd3713b4cd431518ac1206c8/data/test-00000-of-00001.parquet"
ARMS = ("base","step512")


def count_data():
    import pyarrow.parquet as pq
    require(sha(COUNT)==COUNT_SHA,"CountBenchQA snapshot mismatch")
    rows = pq.read_table(COUNT,columns=["image","question","number"]).to_pylist()
    require(len(rows)==491,"Unexpected size")
    for i,r in enumerate(rows):
        q = r["question"].strip()
        require(q.lower().startswith("how many") and 2<=r["number"]<=10,q)
        raw = r["image"]["bytes"]
        with Image.open(io.BytesIO(raw)) as img:
            img.draft("RGB",(512,512))
            rgb = ImageOps.exif_transpose(img).convert("RGB")
        rgb.thumbnail((512,512),Image.Resampling.LANCZOS)
        item = dict(id=f"count-{i:03d}",task="count",pair="",image_sha256=hashlib.sha256(raw).hexdigest(),
                    prompt=q+"\nReply with just the number in digits.",gold=str(r["number"]))
        yield item,rgb


def predict(model,proc,config,batch):
    texts,images = [],[]
    for rgb,q in batch:
        chat = [{"role":"user","content":[{"type":"image"},{"type":"text","text":q}]}]
        texts.append(proc.apply_chat_template(chat,tokenize=False,add_generation_prompt=True))
        images.append(rgb)
    x = proc(text=texts,images=images,padding=True,return_tensors="pt").to(model.device)
    y = model.generate(**x,generation_config=config)[:,x.input_ids.shape[1]:]
    return [s.strip() for s in proc.batch_decode(y,skip_special_tokens=True)]


def tasks(dataset):
    if dataset=="count":
        return count_data(),dict(source=COUNT_URL,sha256=COUNT_SHA)
    from phase9_data import dataset_items
    return dataset_items(dataset)


@torch.inference_mode()
def run(dataset,out,batch_size):
    require(not out.exists(),"Use a new output path")
    start = time.monotonic()
    stream,meta = tasks(dataset)
    data = list(stream)
    require(len(data)==len({r["id"] for r,_ in data})>0,"Duplicate IDs")
    step = SOURCE/"step512"
    cfg = read(step/"config.json")
    torch.manual_seed(cfg["seed"])
    model,proc = load_base(Path(cfg["model"]))
    proc.tokenizer.padding_side = "left"
    adapters = attach_adapters(model,**cfg["lora"])
    reload_adapter(adapters,step/"adapter.safetensors")
    model.requires_grad_(False)
    model.eval()
    require(fingerprint(adapter_parameters(adapters))==LOCK,"Adapter mismatch")
    limit = 20 if dataset=="coco" else 8
    config = GenerationConfig(do_sample=False,max_new_tokens=limit,eos_token_id=model.generation_config.eos_token_id,
                              pad_token_id=model.generation_config.pad_token_id)
    out.mkdir()
    settings = dict(dataset=dataset,source=meta,n=len(data),arms=ARMS,adapter=LOCK,model=Path(cfg["model"]).name,
                    batch=batch_size,gray=128,limit=limit,script_sha256=sha(Path(__file__)),
                    torch=torch.__version__,cuda=torch.cuda.get_device_name())
    (out/"protocol.json").write_text(json.dumps(settings,indent=2),encoding="utf-8")
    with (out/"scores.csv").open("x",newline="",encoding="utf-8-sig") as f:
        writer = None
        checks = []
        for arm in ARMS:
            set_adapter_mode(adapters,arm!="base")
            cache = {}
            for j in range(0,len(data),batch_size):
                part = data[j:j+batch_size]
                queries = [(img,r["prompt"]) for r,img in part]
                keys = [(img.size,q) for img,q in queries]
                missing = list(dict.fromkeys(k for k in keys if k not in cache))
                if missing:
                    gray = [(Image.new("RGB",size,(128,)*3),q) for size,q in missing]
                    cache.update(zip(missing,predict(model,proc,config,gray),strict=True))
                results = predict(model,proc,config,queries)
                if j==0:
                    solo = [predict(model,proc,config,[x])[0] for x in queries]
                    checks.append(dict(arm=arm,n=len(solo),same=sum(x==y for x,y in zip(results,solo)),
                                       batched=results,single=solo))
                    print("batch check",checks[-1])
                for (info,img),raw,key in zip(part,results,keys,strict=True):
                    row = dict(arm=arm,**info,width=img.width,height=img.height,rgb=raw,gray=cache[key])
                    if writer is None:
                        writer = csv.DictWriter(f,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                f.flush()
                if j%64==0 or j+batch_size>=len(data):
                    print(arm,min(j+batch_size,len(data)),len(data),round(time.monotonic()-start,1))
    require(fingerprint(adapter_parameters(adapters))==LOCK,"Unexpected weight change")
    report = dict(scores=sha(out/"scores.csv"),protocol=sha(out/"protocol.json"),batch_checks=checks,
                  seconds=time.monotonic()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30)
    (out/"verified.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("complete",report["peak_gib"])


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset",choices=["count","grid","coco"])
    ap.add_argument("out",type=Path)
    ap.add_argument("--batch",type=int,default=4,choices=(1,2,4,8))
    args = ap.parse_args()
    run(args.dataset,args.out,args.batch)
