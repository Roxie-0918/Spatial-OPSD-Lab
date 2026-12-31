"""Matched late-layer ablation, fixed seed and prediction-crop targets."""
from pathlib import Path
import random
import tempfile
import torch
from safetensors.torch import save_file
from phase916_run import (prepare,prefix,tail,lp,items,adapter_parameters,set_adapter_mode,fingerprint,
                          lock,reverse_kl,init_dir,PLAN,reload_adapter)
from phase916_design import ROOT as OLD,read,sha,require,direct
from phase915_run import prepare as dev_panel,DEV
from phase917_probe import cached
from phase9_route import load_base,SOURCE,attach_adapters
ROOT=OLD.parent/"phase922-depth"


def run():
    ROOT.mkdir(exist_ok=True)
    groups,ims=prepare()
    dev,views=dev_panel(DEV)
    sel=read(OLD/"selection.json")
    ids,pos=sel["selected"],sel["positions"]
    lock(ROOT/"protocol.json",dict(code=sha(Path(__file__)),parent=sha(OLD/"protocol.json"),
        selection=sha(OLD/"selection.json"),teacher=sha(OLD/"teacher.json"),dev=sha(DEV/"manifest.json"),
        layers=[8,16],seed=913,epochs=4,checkpoints=[1,4],lr=1e-4,clip=1,rank=8,alpha=16,
        teacher_type="T2 frozen predicted crop",student="route only first token",scope="reused dev pilot"))
    for depth in (8,16):
        if (ROOT/f"depth{depth}.json").exists():
            continue
        m,p=load_base(Path(read(SOURCE/"step512/config.json")["model"]))
        p.tokenizer.padding_side="left"
        PLAN["lora"]["last_layers"]=depth
        a=attach_adapters(m,**PLAN["lora"])
        m.requires_grad_(False)
        m.eval()
        params=adapter_parameters(a)
        for v in params.values():
            v.requires_grad_(True)
        require({id(v) for v in params.values()}=={id(t) for t in m.parameters() if t.requires_grad},"Only adapters")
        torch.manual_seed(913)
        with torch.no_grad():
            for layer in list(a.values())[-16:]+list(a.values())[:-16]:
                torch.nn.init.kaiming_uniform_(layer.lora_A,a=5**.5)
                layer.lora_B.zero_()
        require(fingerprint(dict(list(params.items())[-32:]))==read(init_dir("913")/"plan.json")["initial"],"Shared init")
        with tempfile.TemporaryDirectory(dir=ROOT,prefix="prefix-") as d:
            tmp=Path(d)
            set_adapter_mode(a,False)
            source=read(OLD/"teacher.json")
            for j in range(60):
                b=items(groups["train"],ims["train"],ids[2*j:2*j+2],pos)
                with torch.no_grad():
                    t=lp(m,p,b["T2"])
                    require(t.argmax(-1).tolist()==[r["teachers"]["T2"]["token"] for r in source[j*4:j*4+4]],"Teacher")
                    torch.save((prefix(m,p,b["student"]),t),tmp/f"{j}.pt")
            jobs=[(im,direct(dev[i]["moves"])) for (i,v),im in views.items()]
            for j in range(0,len(jobs),4):
                torch.save(prefix(m,p,jobs[j:j+4]),tmp/f"dev{j}.pt")
            set_adapter_mode(a,True)
            torch.cuda.reset_peak_memory_stats()
            opt=torch.optim.AdamW(params.values(),lr=1e-4,weight_decay=0.)
            rng=random.Random(913)
            logs=[]
            checks={}
            for epoch in range(1,5):
                order=list(range(60))
                rng.shuffle(order)
                for j in order:
                    x,t=cached(tmp/f"{j}.pt",m.device)
                    opt.zero_grad(set_to_none=True)
                    kl=reverse_kl(tail(m,x),t)
                    require(torch.isfinite(kl).all() and kl.min()>=-1e-5 and not t.requires_grad,"KL")
                    kl.mean().backward()
                    norm=torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True).item()
                    require(norm>0 and all(v.grad is not None for v in params.values()),"Gradient")
                    opt.step()
                    logs.append(dict(batch=j,kl=kl.tolist(),norm=norm))
                print(depth,epoch,flush=True)
                if epoch in (1,4):
                    with torch.no_grad():
                        x,t=cached(tmp/"59.pt",m.device)
                        require(torch.equal(lp(m,p,b["student"]),tail(m,x)),"Live")
                        set_adapter_mode(a,False)
                        drift=(t-lp(m,p,b["T2"])).abs().max().item()
                        require(drift<=1e-6,"Teacher drift")
                        set_adapter_mode(a,True)
                        f=ROOT/f"d{depth}-e{epoch}.safetensors"
                        state={k:v.detach().cpu().contiguous() for k,v in params.items()}
                        if not f.exists():
                            save_file(state,f)
                        for v in params.values():
                            v.zero_()
                        reload_adapter(a,f)
                        require(all(torch.equal(state[k],v.cpu()) for k,v in params.items()),"Weights")
                        tokens=[v for j in range(0,144,4) for v in tail(m,cached(tmp/f"dev{j}.pt",m.device)).argmax(-1).tolist()]
                        checks[str(epoch)]=dict(weights=fingerprint(params),adapter=sha(f),tokens=tokens,drift=drift)
            lock(ROOT/f"depth{depth}.json",dict(protocol=sha(ROOT/"protocol.json"),steps=logs,checks=checks,
                peak=torch.cuda.max_memory_allocated()/2**30,count=sum(v.numel() for v in params.values())))
        del m,p,a,params,opt,x,t,kl,layer
        import gc
        gc.collect()
        torch.cuda.empty_cache()


if __name__=="__main__":
    run()
