"""After training, run the same RGB CountBenchQA test for all three final adapters."""
import csv
from pathlib import Path
from transformers import GenerationConfig
import torch
from phase9_report import OUT,TRAIN,read,sha,require,LAB,SEEDS,csv_rows
from phase9_infer import predict,SOURCE,count_data
from phase9_route import load_base,attach_adapters,adapter_parameters,fingerprint,reload_adapter,set_adapter_mode


@torch.inference_mode()
def main():
    task = list(count_data())
    old = [r for r in csv_rows(LAB/"runs/phase9-count-01/scores.csv") if r["arm"]=="base"]
    require(all(all(x[k]==str(r[k]) for k in r) for x,(r,_) in zip(old,task,strict=True)),"Count input mismatch")
    model,proc = load_base(Path(read(SOURCE/"step512/config.json")["model"]))
    proc.tokenizer.padding_side = "left"
    adapters = attach_adapters(model,**read(TRAIN/"plan.json")["lora"])
    model.requires_grad_(False)
    model.eval()
    cfg = GenerationConfig(do_sample=False,max_new_tokens=8,eos_token_id=model.generation_config.eos_token_id,
                           pad_token_id=model.generation_config.pad_token_id)
    dest = OUT/"retention.csv"
    with dest.open("x",encoding="utf-8-sig",newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed","id","raw","weights"])
        for seed in SEEDS:
            d = TRAIN if seed=="913" else LAB/"runs"/("phase9-route-"+seed)
            reload_adapter(adapters,d/"adapter.safetensors")
            weight = fingerprint(adapter_parameters(adapters))
            require(weight==read(d/"train.json")["weights"],seed)
            set_adapter_mode(adapters,True)
            for i in range(0,len(task),4):
                part = task[i:i+4]
                raw = predict(model,proc,cfg,[(img,r["prompt"]) for r,img in part])
                for (r,_),response in zip(part,raw,strict=True):
                    w.writerow([seed,r["id"],response,weight])
                if i%128==0:
                    f.flush()
                    print(seed,i)
    (OUT/"retention.sha256").write_text(sha(dest)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
