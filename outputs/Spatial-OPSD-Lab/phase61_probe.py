"""NYU 6.1: collect first-answer scores independently of the answer manifest."""
import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

from PIL import Image
from nyu_token_probe import next_logp, swap_options

ROOT = Path(__file__).resolve().parent
DATA = ROOT/"runs/nyu-128"
THRESHOLD = 0.10
ORDERS = ("teacher", "swap", "lines", "both")


def prompts(sample):
    # 只根据原始问题和特权文本构造干预，不读答案，不根据数值排序。
    if sample["label"]:
        raise ValueError("Expected blank label")
    plain = sample["student_messages"][0]["content"].removeprefix("<image>\n")
    teacher = sample["teacher_messages"][0]["content"].removeprefix("<image>\n")
    head, a, b = teacher.rsplit("\n", 2)
    if not head.startswith(plain+"\n\nKinect") or "Kinect" in plain:
        raise ValueError("Mismatched prompts")
    obj_a, val_a = a.rsplit(": ", 1)
    obj_b, val_b = b.rsplit(": ", 1)
    if obj_a == obj_b or val_a == val_b:
        raise ValueError("Expected distinct objects and depths")
    record = {"options":[{"name":obj_a},{"name":obj_b}],"id":sample["images"][0]}
    lines = "\n".join([head,b,a])
    wrong = "\n".join([head,obj_a+": "+val_b,obj_b+": "+val_a])
    return {"student":plain, "gray":plain, "teacher":teacher, "teacher_gray":teacher,
            "wrong":wrong, "swap":swap_options(teacher,record), "lines":lines,
            "both":swap_options(lines,record), "student_swap":swap_options(plain,record)}


def measure(row):
    # 每个 p 均已映射回原物体 A，且只在两种选项内部归一化。
    p = lambda mode: row[mode+"_pa"]
    t = p("teacher")
    stable = all((p(m)-0.5)*(t-0.5)>0 for m in ORDERS)
    depth = (t-p("wrong")) * (1 if t>0.5 else -1 if t<0.5 else 0)
    return dict(stable=int(stable), depth_support=depth,
                student_visual=abs(p("student")-p("gray")),
                teacher_visual=abs(t-p("teacher_gray")),
                option_shift=abs(t-p("swap")), line_shift=abs(t-p("lines")),
                keep=int(stable and depth>=THRESHOLD))


def score(sample, model, proc, ids):
    path, = sample["images"]
    rgb = Image.open(DATA/path).convert("RGB")
    gray = Image.new("RGB",rgb.size,(128,128,128))
    row = dict(id=Path(path).stem)
    scores = {}
    for mode,q in prompts(sample).items():
        img = gray if mode in ("gray","teacher_gray") else rgb
        lp = next_logp(proc,model,img,q)
        if mode in ("student","teacher","gray","wrong"):
            scores[mode]=lp
        a,b=lp[ids].tolist()
        # 物体换位后 B 才是原来的 A。记录选择时先在当前字母顺序做 argmax。
        flip=mode in ("swap","both","student_swap")
        row[mode+"_choice"]="AB"[int(b>a)^int(flip)]
        row[mode+"_tie"]=int(a==b)
        row[mode+"_first"]=int(lp.argmax())
        if flip:
            a,b=b,a
        row[mode+"_logp_A"],row[mode+"_logp_B"]=a,b
        row[mode+"_pa"]=1/(1+math.exp(b-a))
    s,t,g,w = (scores[m] for m in ("student","teacher","gray","wrong"))
    token=s.argmax()
    row.update(delta_vis=(s[token]-g[token]).item(),delta_priv=(t[token]-s[token]).item(),
               delta_true_wrong=(t[token]-w[token]).item(),reverse_kl=(s.exp()*(s-t)).sum().item())
    row.update(measure(row))
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=Path("D:/models/Qwen3-VL-2B-Instruct"))
    parser.add_argument("--out",type=Path,default=ROOT/"runs"/time.strftime("phase61-%Y%m%d-%H%M%S"))
    args=parser.parse_args()
    import torch
    import transformers
    from train_nyu_opsd import load_base
    model,proc=load_base(args.model)
    ids=[]
    for letter in "AB":
        idx,=proc.tokenizer.encode(letter,add_special_tokens=False)
        ids.append(idx)
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    info=dict(model=str(args.model),torch=torch.__version__,transformers=transformers.__version__,
              ids=ids,threshold=THRESHOLD,temperature=1,precision="bf16",device=torch.cuda.get_device_name(),
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    seen=set()
    with torch.inference_mode():
        for split,n in (("train",128),("dev",32)):
            src=DATA/(split+".jsonl")
            info[split+"_sha256"]=hashlib.sha256(src.read_bytes()).hexdigest()
            samples=[json.loads(s) for s in src.read_text(encoding="utf-8").splitlines()]
            if len(samples)!=n:
                raise ValueError(split)
            with (out/(split+".csv")).open("x",encoding="utf-8-sig",newline="") as f:
                for i,sample in enumerate(samples,1):
                    row=score(sample,model,proc,ids)
                    if row["id"] in seen or any(isinstance(x,float) and not math.isfinite(x) for x in row.values()):
                        raise ValueError(row["id"])
                    seen.add(row["id"])
                    if i==1:
                        writer=csv.DictWriter(f,fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
                    if i%8==0:
                        f.flush()
                        print(split,i,n,flush=True)
    info["peak_gib"]=torch.cuda.max_memory_allocated()/2**30
    (out/"run.json").write_text(json.dumps(info,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
