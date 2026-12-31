"""Repeat the 32 routes without truncating the original 12-token responses in place."""
import time
import torch
from phase913_design import ROOT,PREV,KEYS,MODES,SPEC,terminal,plan,read,require,sha
from phase912_run import setup,select,prepare,folder,lock,done,record,vision,crop,gen,image_sha,OCR,VIEWS


def generate(m,p,queries,mode):
    chats=[[{"role":"user","content":[{"type":"text","text":q}]}] for q in queries.values()]
    extra=SPEC["prefix"] if mode=="prefill" else ""
    texts=[p.apply_chat_template(chat,tokenize=False,add_generation_prompt=True)+extra for chat in chats]
    xs=p.tokenizer(texts,padding=True,return_tensors="pt").to(m.device)
    out=m.generate(input_ids=xs.input_ids,attention_mask=xs.attention_mask,
                   generation_config=gen(m,SPEC[mode]))[:,xs.input_ids.shape[1]:].tolist()
    eos=m.generation_config.eos_token_id
    ends=set(eos if isinstance(eos,list) else [eos])
    results={}
    for name,ids in zip(queries,out,strict=True):
        n=next((j for j,t in enumerate(ids) if t in ends),len(ids))
        def decode(tokens):
            return p.tokenizer.decode(tokens,skip_special_tokens=True).strip()
        results[name]=dict(id=name,raw=decode(ids[:n]),ended=int(n<len(ids)),tokens=n,
                           first=decode(ids[:min(SPEC["short"],n)]),image="")
    return results


@torch.inference_mode()
def run():
    ROOT.mkdir(exist_ok=True)
    lock(ROOT/"protocol.json",plan())
    w=plan()["weights"]
    prompts=read(PREV/"protocol.json")["prompts"]
    pending=[(k,mode) for k in KEYS for mode in MODES if not done(ROOT,k+"_"+mode,w[k])]
    if not pending:
        return
    images={(i,v):img for i,c,v,img,_ in prepare() if c=="route" and v in VIEWS}
    m,p,a=setup()
    for k,mode in pending:
        f=folder(k)
        if k!="base":
            require(sha(f/"adapter.safetensors")==read(f/"train.json")["adapter"],k)
        require(select(a,k,f)==w[k],k)
        torch.cuda.reset_peak_memory_stats()
        start=time.monotonic()
        plans=generate(m,p,prompts,mode)
        rows=list(plans.values())
        crops={}
        for (i,v),im in images.items():
            answer=plans[f"short-{i//10}"]
            pos=terminal(answer["raw"],answer["ended"])
            if pos is not None:
                crops[i,v]=(crop(im,pos),OCR)
        print(k,mode,"crop requests",len(crops),flush=True)
        pred=vision(m,p,crops)
        for i,v in images:
            rows.append(dict(id=f"read-{i}-{v}",raw=pred.get((i,v),""),ended="",tokens="",first="",
                        image=image_sha(crops[i,v][0]) if (i,v) in crops else ""))
        record(ROOT,k+"_"+mode,w[k],rows,start)


if __name__=="__main__":
    run()
