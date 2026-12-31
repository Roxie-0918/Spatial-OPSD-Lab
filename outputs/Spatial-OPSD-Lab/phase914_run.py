"""One fixed-budget comparison on new paths. No optimizer, fallback or model selection."""
import time
import torch
from phase914_design import (ROOT,KEYS,SPEC,question,direct,OCR,normalize,plan,layouts,read,sha,require,prior_glyphs)
from phase912_run import setup,select,folder,lock,done,record,gen,crop,image_sha
from phase96_eval import pool,render


def prepare():
    ROOT.mkdir(exist_ok=True)
    prior=prior_glyphs()
    draw,glyphs=pool(True,SPEC["seed"],prior)
    images={}
    boards=[]
    for i,r in enumerate(layouts()):
        tiles=[draw(int(d)) for d in r["digits"]]
        images[i,0]=render(5,tiles)
        tiles[r["target"]]=draw(int(r["new"]))
        images[i,1]=render(5,tiles)
        boards.append(dict(**r,images=[image_sha(images[i,j]) for j in range(2)],
                       crops=[[image_sha(crop(images[i,j],z)) for z in range(25)] for j in range(2)]))
    require(len(glyphs)==len(set(glyphs))==SPEC["n"]*26 and not prior.intersection(glyphs),"Overlap")
    lock(ROOT/"manifest.json",dict(boards=boards,glyphs=glyphs))
    lock(ROOT/"protocol.json",plan())
    return boards,images


def generate(m,p,jobs,limit):
    out=[]
    cfg=gen(m,limit)
    eos=m.generation_config.eos_token_id
    ends=set(eos if isinstance(eos,list) else [eos])
    for start in range(0,len(jobs),SPEC["batch"]):
        batch=jobs[start:start+SPEC["batch"]]
        texts=[]
        images=[]
        for name,im,q in batch:
            content=[]
            if im is not None:
                images.append(im)
                content.append({"type":"image"})
            content.append({"type":"text","text":q})
            texts.append(p.apply_chat_template([{"role":"user","content":content}],tokenize=False,add_generation_prompt=True))
        if images:
            xs=p(text=texts,images=images,padding=True,return_tensors="pt").to(m.device)
        else:
            enc=p.tokenizer(texts,padding=True,return_tensors="pt").to(m.device)
            xs=dict(input_ids=enc.input_ids,attention_mask=enc.attention_mask)
        y=m.generate(**xs,generation_config=cfg)[:,xs["input_ids"].shape[1]:].tolist()
        for tokens,(name,im,_) in zip(y,batch,strict=True):
            n=next((j for j,t in enumerate(tokens) if t in ends),len(tokens))
            out.append(dict(id=name,raw=p.tokenizer.decode(tokens[:n],skip_special_tokens=True).strip(),
                            ended=int(n<len(tokens)),tokens=n,image=image_sha(im) if im is not None else ""))
    return out


@torch.inference_mode()
def run():
    boards,images=prepare()
    w=plan()["weights"]
    pending=[k for k in KEYS if not done(ROOT,k,w[k])]
    if not pending:
        return
    m,p,a=setup()
    for k in pending:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        f=folder(k)
        if k!="base":
            require(sha(f/"adapter.safetensors")==read(f/"train.json")["adapter"],k)
        require(select(a,k,f)==w[k],k)
        start=time.monotonic()
        tasks=[(f"plan-{i}",None,question(r["moves"])) for i,r in enumerate(boards)]
        answers=generate(m,p,tasks,SPEC["planner_tokens"])
        pos=[normalize(x["raw"],x["ended"]) for x in answers]
        print(k,"valid coordinates",sum(j is not None for j in pos),flush=True)
        torch.cuda.empty_cache()
        tasks=[(f"direct-{i}-{j}",im,direct(boards[i]["moves"])) for (i,j),im in images.items()]
        answers.extend(generate(m,p,tasks,SPEC["direct_tokens"]))
        for mode in ("planned","opposite"):
            tasks=[(f"{mode}-{i}-{j}",crop(im,pos[i] if mode=="planned" else 24-pos[i]),OCR)
                   for (i,j),im in images.items() if pos[i] is not None]
            answers.extend(generate(m,p,tasks,SPEC["ocr_tokens"]))
        record(ROOT,k,w[k],answers,start)


if __name__=="__main__":
    run()
