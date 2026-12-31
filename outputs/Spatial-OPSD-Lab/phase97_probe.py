"""Development only. Predict digit-replacement following from independent occlusion probes."""
from pathlib import Path
import time
import torch
from PIL import Image
from phase96_eval import ROOT as PANELS,MODELS,panels,setup,select,record,done,lock,R,sha,read,require
from phase9_route import transform

ROOT=R/"phase97-01"


def occlude(img,pos):
    result=img.copy()
    x,y=pos%3*112+14,pos//3*112+14
    result.paste((255,255,255),(x,y,x+84,y+84))
    return result


def inputs(m,p,items):
    texts=[]
    for _,q in items:
        msg=[{"role":"user","content":[{"type":"image"},{"type":"text","text":q}]}]
        texts.append(p.apply_chat_template(msg,tokenize=False,add_generation_prompt=True))
    return p(text=texts,images=[im for im,_ in items],padding=True,return_tensors="pt").to(m.device)


def lp(m,p,items):
    return m(**inputs(m,p,items),use_cache=False,logits_to_keep=1).logits[:,-1].float().log_softmax(-1)


def signals(logs):
    # One row per example, then view, then entire vocabulary.
    x=logs[:,0]
    p=x.exp()
    tv=(logs[:,2:6].exp()-p[:,None]).abs().sum(-1)/2
    h=-(p*x).sum(-1)
    vis=(p*(x-logs[:,1])).sum(-1).clamp_min(0)
    return dict(entropy=h,vis=vis,spatial=tv[:,0]-tv[:,1:].mean(-1),
                tv_target=tv[:,0],tv_row=tv[:,1],tv_column=tv[:,2],tv_opposite=tv[:,3])


def views(img,q,places):
    return [(img,q),(Image.new("RGB",img.size,(128,)*3),q)]+[(occlude(img,j),q) for j in places]


@torch.inference_mode()
def run():
    jobs=panels()["dev"]
    records=read(PANELS/"dev.json")["records"]
    ROOT.mkdir(exist_ok=True)
    lock(ROOT/"protocol.json",dict(models=MODELS,source=sha(PANELS/"protocol.json"),script=sha(Path(__file__)),
         endpoint="AUC for target following vs following any wrong corner, first free token, other outcomes excluded",
         diagnostics="AUC for target vs all others; gray max full-vocabulary confidence >=0.8 per template",
         scores=["entropy","vis","teacher","spatial"],spatial="TV(blank target)-mean TV(blank wrong corners)"))
    m,p,a=setup()
    digit=[p.tokenizer.encode(str(j),add_special_tokens=False) for j in range(10)]
    require(all(len(v)==1 for v in digit),"Single digit tokens")
    ids=[v[0] for v in digit]
    teacher={}
    for key in MODELS:
        w=select(a,key)
        if done(ROOT,key,w):
            continue
        t=time.monotonic()
        if not teacher:
            select(a,"base")
            for j in range(0,40,8):
                batch=[(img,transform(q)[0]) for _,_,_,img,q in jobs[10*j:10*(j+8):10]]
                z=lp(m,p,batch)
                for k,row in enumerate(z):
                    teacher[j+k]=(row.max().exp().item(),p.tokenizer.decode([row.argmax().item()]))
            select(a,key)
        prompts=list(dict.fromkeys(q for _,_,_,_,q in jobs))
        require(len(prompts)==8,"Templates")
        gray=lp(m,p,[(Image.new("RGB",(336,336),(128,)*3),q) for q in prompts])
        rows=[]
        for j in range(0,len(jobs),5):
            i,o,_,img,q=jobs[j]
            info=records[i]
            part=views(img,q,info["places"])
            # Gray is computed exactly once per prompt/model. Replacement predictions
            # are held out of the signal; student sees neither gold nor coordinates.
            z=lp(m,p,[part[0],*part[2:]]+[(im,q) for _,_,_,im,_ in jobs[j+1:j+5]])
            g=gray[prompts.index(q)]
            sig=signals(torch.cat([z[:1],g[None],z[1:5]])[None])
            ans=[p.tokenizer.decode([x]) for x in z[[0,5,6,7,8]].argmax(-1).tolist()]
            mass=g[ids].exp().sum().item()
            rows.append(dict(id=i,order=o,**dict(zip(("original","target","row","column","opposite"),ans,strict=True)),
                **{k:v.item() for k,v in sig.items()},teacher=teacher[i][0],teacher_raw=teacher[i][1],
                gray_top=p.tokenizer.decode([g.argmax().item()]),gray_p=g.max().exp().item(),gray_mass=mass,
                gray_conditional=g[ids].softmax(0).max().item(),rgb_p=z[0].max().exp().item()))
        record(ROOT,key,w,rows,t)


if __name__=="__main__":
    run()
