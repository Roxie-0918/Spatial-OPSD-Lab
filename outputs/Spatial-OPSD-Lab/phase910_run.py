"""Evaluate every frozen checkpoint on identical free-generation batches."""
import time
import torch
from transformers import GenerationConfig
from phase96_eval import setup,select,predict,done,record
from phase910_design import ROOT,MODELS,SIZES,read,require,sha,folder
from phase910_data import prepare


@torch.inference_mode()
def run():
    jobs=prepare()
    weights=read(ROOT/"protocol.json")["weights"]
    for key in MODELS[1:]:
        f=folder(key)
        require(read(f/"train.json")["adapter"]==sha(f/"adapter.safetensors"),key)
    m,p,a=setup()
    for key in MODELS:
        w=select(a,key,folder(key))
        require(w==weights[key],key)
        for group,(n,size,limit) in SIZES.items():
            name=key+"_"+group
            if done(ROOT,name,w):
                continue
            cfg=GenerationConfig(do_sample=False,max_new_tokens=limit,
                    eos_token_id=m.generation_config.eos_token_id,pad_token_id=m.generation_config.pad_token_id)
            rows=[]
            start=time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            for i in range(0,n,size):
                part=jobs[group][i:i+size]
                pred=predict(m,p,cfg,[(img,r["prompt"]) for r,img in part])
                rows.extend(dict(id=r["id"],raw=x) for (r,_),x in zip(part,pred,strict=True))
            record(ROOT,name,w,rows,start)


if __name__=="__main__":
    run()
