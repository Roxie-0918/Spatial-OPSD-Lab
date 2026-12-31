"""Single-scene on-policy overfit check. Only student prompts are used for predictions."""
import argparse
import csv
import hashlib
import math
import time
from pathlib import Path

import torch
import transformers
from PIL import Image

from phase61_probe import DATA, prompts
from train_nyu_opsd import (LORA, ROOT, adapter_parameters, attach_adapters, build_inputs,
                            checkpoint, generate_response, load_base, optimize_batch,
                            read_split, save_json, set_adapter_mode)


@torch.no_grad()
def distribution(model, inputs):
    return model(**inputs, use_cache=False, logits_to_keep=1).logits[0,-1].double().log_softmax(-1)


def kl(student,teacher):
    value=(student.exp()*(student-teacher)).sum().item()
    if not math.isfinite(value) or value < -1e-9:
        raise ValueError("Invalid reverse KL")
    return max(0.,value)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("D:/models/Qwen3-VL-2B-Instruct"))
    parser.add_argument("--out",type=Path,default=ROOT/"runs"/time.strftime("phase63-%Y%m%d-%H%M%S"))
    parser.add_argument("--steps",type=int,default=64)
    parser.add_argument("--lr",type=float,default=3e-5)
    parser.add_argument("--scene",default="nyu-0355",help="NYU training ID, e.g. nyu-0036")
    mode_group=parser.add_mutually_exclusive_group()
    mode_group.add_argument("--paired",action="store_true",help="Also train on the aligned option swap")
    mode_group.add_argument("--swap-only",action="store_true",help="Train on just the aligned option swap")
    args=parser.parse_args()
    if args.steps<1 or not 0<args.lr<1:
        parser.error("Use positive steps and learning rate below 1")
    image=f"images/{args.scene}.png"
    sample,=[r for r in read_split("train",DATA) if r["images"]==[image]]
    texts=prompts(sample)
    rgb=Image.open(DATA/image).convert("RGB")
    gray=Image.new("RGB",rgb.size,(128,128,128))
    torch.manual_seed(42)
    model,proc=load_base(args.model)
    adapters=attach_adapters(model,**LORA)
    params=adapter_parameters(adapters)
    if {id(p) for p in params.values()}!={id(p) for p in model.parameters() if p.requires_grad}:
        raise RuntimeError("Unexpected trainable parameters")
    optimizer=torch.optim.AdamW(params.values(),lr=args.lr,weight_decay=0)
    ids=[]
    for letter in "AB":
        idx,=proc.tokenizer.encode(letter,add_special_tokens=False)
        ids.append(idx)
    branches={"original":("student","teacher"),"swapped":("student_swap","both")}
    inputs={key:build_inputs(proc,model.device,rgb,texts[key]) for pair in branches.values() for key in pair}
    inputs["gray"]=build_inputs(proc,model.device,gray,texts["student"])
    inputs["gray_swap"]=build_inputs(proc,model.device,gray,texts["student_swap"])
    train_keys=list(branches) if args.paired else ["swapped" if args.swap_only else "original"]
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    set_adapter_mode(adapters,False)
    teachers={k:distribution(model,inputs[t]) for k,(_,t) in branches.items()}
    teacher_answers={}
    with torch.no_grad():
        for mode,(_,key) in branches.items():
            response,eos=generate_response(model,dict(inputs[key]),12)
            teacher_answers[mode]=dict(text=proc.tokenizer.decode(response[0],skip_special_tokens=True),
                                       eos=eos,ids=response[0].tolist())
    print("Frozen teacher",teacher_answers,flush=True)
    save_json(out/"teacher.json",teacher_answers)
    fingerprint=hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in params.values())).hexdigest()
    save_json(out/"config.json",dict(image=image,model=str(args.model),lora=LORA,initial_sha256=fingerprint,
              torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),
              seed=42,lr=args.lr,steps=args.steps,train_keys=train_keys,ids=ids,optimizer="AdamW",
              max_grad_norm=1,weight_decay=0,prompts={k:texts[k] for k in ("student","teacher","student_swap","both")},
              rollout="greedy, 12 tokens maximum, EOS excluded",loss="mean token reverse KL, full vocabulary"))
    start=time.perf_counter()
    records=[]
    with (out/"curve.csv").open("x",encoding="utf-8-sig",newline="") as f:
        for step in range(args.steps+1):
            set_adapter_mode(adapters,True)
            batch=[]
            row={"step":step}
            for mode,(key,t) in branches.items():
                current=distribution(model,inputs[key])
                target=teachers[mode]
                row[mode+"_kl"]=kl(current,target)
                for j,letter in enumerate("AB"):
                    row[mode+"_p_"+letter]=current[ids[j]].exp().item()
                    row[mode+"_teacher_"+letter]=target[ids[j]].exp().item()
                row[mode+"_tie"]=int(current[ids[0]]==current[ids[1]])
                with torch.no_grad():
                    response,eos=generate_response(model,dict(inputs[key]),12)
                tokens=response[0].tolist()
                if tokens[0]!=current.argmax().item() or tokens[0] not in ids:
                    raise RuntimeError("First token mismatch or unexpected answer format")
                row[mode+"_raw"]=proc.tokenizer.decode(tokens,skip_special_tokens=True)
                row[mode+"_eos"]=int(eos)
                row[mode+"_choice"]="AB"[ids.index(tokens[0])]
                if mode in train_keys and step<args.steps:
                    rec=dict(response_ids=tokens,mode=mode,eos=eos)
                    batch.append((inputs[key],inputs[t],response,rec))
            for key in ("gray","gray_swap"):
                probs=distribution(model,inputs[key])
                row[key+"_p_A"],row[key+"_p_B"]=probs[ids].exp().tolist()
                row[key+"_choice"]="AB"[probs[ids].argmax().item()]
            row.update(loss_next="",grad_next="",tokens_next="")
            if step<args.steps:
                loss,grad,n,current_anchor=optimize_batch(batch,model,adapters,params,optimizer,())
                if step==0:
                    anchor=current_anchor
                row.update(loss_next=loss,grad_next=grad,tokens_next=n)
                records.append(dict(update=step+1,rollouts=[b[3] for b in batch]))
            if step==0:
                writer=csv.DictWriter(f,fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            if step%8==0 or step==args.steps:
                print(step,round(row["original_p_B"],5),round(row["swapped_p_A"],5),
                      round(row["original_kl"],6),row["original_raw"],flush=True)
    save_json(out/"rollouts.json",records)
    drift=checkpoint(out/"adapter.safetensors",model,adapters,params,anchor)
    set_adapter_mode(adapters,False)
    for k,(_,t) in branches.items():
        drift=max(drift,(distribution(model,inputs[t])-teachers[k]).abs().max().item())
    set_adapter_mode(adapters,True)
    for k,(key,_) in branches.items():
        if abs(kl(distribution(model,inputs[key]),teachers[k])-row[k+"_kl"])>1e-7:
            raise RuntimeError("Reloaded adapter score mismatch")
    if drift>1e-6:
        raise RuntimeError("Frozen teacher changed")
    save_json(out/"verified.json",dict(teacher_max_delta=drift,reload=True,
              peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,seconds=time.perf_counter()-start))
    print(out)


if __name__=="__main__":
    main()
