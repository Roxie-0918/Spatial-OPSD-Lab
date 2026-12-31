"""No-optimizer location delivery test; all probes have the identical oracle position."""
import torch
from phase924_design import ROOT,WARM,PILOT,SOURCE,MODELS,MODES,strings,spec,sha,read,require
from phase921_run import prepare
from phase920_run import query
from phase923_run import extend
from phase97_probe import inputs
from phase916_run import setup,tail,set_adapter_mode,reload_adapter,lock,adapter_parameters,fingerprint


@torch.no_grad()
def run():
    ROOT.mkdir(exist_ok=True)
    boards,images=prepare()
    lock(ROOT/"protocol.json",spec())
    m,p,a=setup()
    weights={}
    for k in MODELS[1:]:
        path=WARM/"coordinate.safetensors" if k=="warm" else PILOT/(k+".safetensors")
        digest=read(WARM/"checks.json")[path.name] if k=="warm" else read(PILOT/(k+"-steps.json"))["adapter"]
        require(sha(path)==digest,k)
        reload_adapter(a,path)
        weights[k]={n:v.detach().clone() for n,v in adapter_parameters(a).items()}
    params=adapter_parameters(a)
    for mode in MODES:
        out={k:[] for k in MODELS}
        for start in range(0,len(images[5]),4):
            jobs=[]
            prefixes=[]
            for i in range(start,start+4):
                b=boards[i//3]
                q,s=strings(b,mode)
                if mode=="original":
                    require(q==query(b["path"]),"Original changed")
                jobs.append((images[5][i],q))
                prefixes.append(p.tokenizer.encode(s,add_special_tokens=False))
            xs=inputs(m,p,jobs)
            require(len(set(map(len,prefixes)))==1,"Prefix width")
            if prefixes[0]:
                xs=extend(xs,torch.tensor(prefixes,device=m.device))
            saved=[]
            def capture(_,args,kw):
                saved.append((args[0].detach(),dict(kw)))
            set_adapter_mode(a,False)
            handle=m.model.language_model.layers[-8].register_forward_pre_hook(capture,with_kwargs=True)
            try:
                base=m(**xs,use_cache=False,logits_to_keep=1).logits[:,-1].float().log_softmax(-1)
            finally:
                handle.remove()
            require(torch.equal(base,tail(m,saved[0])),"Replay")
            out["base"]+=base.argmax(-1).tolist()
            set_adapter_mode(a,True)
            for k in MODELS[1:]:
                for n,v in params.items():
                    v.copy_(weights[k][n])
                logits=tail(m,saved[0])
                if start==0:
                    live=m(**xs,use_cache=False,logits_to_keep=1).logits[:,-1].float().log_softmax(-1)
                    require(torch.equal(live,logits),"Adapter replay")
                out[k]+=logits.argmax(-1).tolist()
        lock(ROOT/(mode+".json"),out)
        print(mode,"complete",flush=True)
    lock(ROOT/"checks.json",{k:sha(ROOT/(k+".json")) for k in MODES})


if __name__=="__main__":
    run()
