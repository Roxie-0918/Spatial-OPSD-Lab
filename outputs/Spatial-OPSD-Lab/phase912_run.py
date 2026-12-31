"""Run a simple two-stage planner and crop reader. No updates or answer choices."""
import time
import torch
from PIL import Image
from transformers import GenerationConfig
from phase912_design import ROOT,PREV,SPEC,KEYS,VIEWS,OCR,plan,parse,read,require,sha
from phase911_run import prepare
from phase911_design import prompt
from phase910_design import folder
from phase96_eval import setup,select,predict,done,record,lock,image_sha
from phase95_data import tile


def gen(m,tokens):
    return GenerationConfig(do_sample=False,max_new_tokens=tokens,
             eos_token_id=m.generation_config.eos_token_id,pad_token_id=m.generation_config.pad_token_id)


def text_plan(m,p,queries):
    chats=[[{"role":"user","content":[{"type":"text","text":q}]}] for q in queries.values()]
    texts=[p.apply_chat_template(chat,tokenize=False,add_generation_prompt=True) for chat in chats]
    xs=p.tokenizer(texts,padding=True,return_tensors="pt").to(m.device)
    y=m.generate(input_ids=xs.input_ids,attention_mask=xs.attention_mask,
                 generation_config=gen(m,SPEC["plan_tokens"]))[:,xs.input_ids.shape[1]:]
    return {k:s.strip() for k,s in zip(queries,p.batch_decode(y,skip_special_tokens=True),strict=True)}


def vision(m,p,items):
    if not items:
        return {}
    ds=list(items.items())
    size=SPEC["visual_batch"]
    out={}
    for start in range(0,len(ds),size):
        batch=ds[start:start+size]
        res=predict(m,p,gen(m,SPEC["visual_tokens"]),[pair for _,pair in batch])
        out.update({k:s for (k,_),s in zip(batch,res,strict=True)})
    return out


def crop(im,pos):
    require(0<=pos<25 and im.size==(560,560),"Invalid crop")
    return tile(im,pos,5).resize((168,168),Image.Resampling.BICUBIC)


@torch.inference_mode()
def run():
    images={(i,v):img for i,c,v,img,_ in prepare() if c=="route" and v in VIEWS}
    boards=read(PREV/"manifest.json")["rows"]
    ROOT.mkdir(exist_ok=True)
    protocol=plan()
    lock(ROOT/"protocol.json",protocol)
    pending=[k for k in KEYS if not done(ROOT,k,protocol["weights"][k])]
    if not pending:
        return
    m,p,a=setup()
    for k in pending:
        f=folder(k)
        if k!="base":
            require(sha(f/"adapter.safetensors")==read(f/"train.json")["adapter"],k)
        w=select(a,k,f)
        require(w==protocol["weights"][k],k)
        start=time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        answers=text_plan(m,p,protocol["prompts"])
        rows=[dict(id=key,raw=s,image="") for key,s in answers.items()]
        print(k,"text",list(answers.values())[:4],flush=True)
        centers={}
        predicted={}
        oracle={}
        for (i,v),im in images.items():
            r=boards[i]
            require(image_sha(im)==r["images"][v],"Image drift")
            centers[i,v]=(im.crop((112,112,448,448)),prompt(r,"route"))
            pos=parse(answers[f"short-{i//10}"])
            if pos is not None:
                predicted[i,v]=(crop(im,pos),OCR)
            oracle[i,v]=(crop(im,r["target"]),OCR)
        # Keep the planner path independent of oracle crops. Repeated crops are
        # decoded separately so batch-dependent output changes can be audited.
        for name,batch in (("center",centers),("planned",predicted),("oracle",oracle)):
            out=vision(m,p,batch)
            for i,v in images:
                digest=image_sha(batch[i,v][0]) if (i,v) in batch else ""
                rows.append(dict(id=f"{name}-{i}-{v}",raw=out.get((i,v),""),image=digest))
        record(ROOT,k,w,rows,start)


if __name__=="__main__":
    run()
