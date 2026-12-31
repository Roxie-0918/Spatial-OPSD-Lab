"""Development depth/epochs probe."""
import json
import random
from pathlib import Path
from phase916_design import ROOT as OLD,require,read,sha
from phase915_report import boards_for,DEV
from phase99_audit import TRAIN,ROOT as GATE,train_labels
from phase96_report import publish,csv_text
ROOT=OLD.parent/"phase922-depth"


def analyze():
    p=read(ROOT/"protocol.json")
    require(p["code"]==sha(Path(__file__).with_name("phase922_run.py")) and p["parent"]==sha(OLD/"protocol.json")
            and p["teacher"]==sha(OLD/"teacher.json") and p["selection"]==sha(OLD/"selection.json")
            and p["dev"]==sha(DEV/"manifest.json"),"Protocol")
    post=read(GATE/"posthoc.json")
    ids=train_labels(read(TRAIN/"split.json")["train"],post)
    code={r["gold"]:ids[r["id"]] for r in post["labels"]}
    dev=boards_for(DEV)
    order=[]
    rng=random.Random(913)
    for _ in range(4):
        z=list(range(60))
        rng.shuffle(z)
        order.extend(z)
    stats=[]
    rows=[]
    for depth in (8,16):
        data=read(ROOT/f"depth{depth}.json")
        require([s["batch"] for s in data["steps"]]==order and data["protocol"]==sha(ROOT/"protocol.json"),"Order")
        for epoch in (1,4):
            c=data["checks"][str(epoch)]
            require(c["drift"]<=1e-6 and len(c["tokens"])==144,"Drift")
            f=ROOT/f"d{depth}-e{epoch}.safetensors"
            if f.exists():
                require(sha(f)==c["adapter"],"Adapter")
            if depth==8 and epoch==1:
                old=read(OLD/"T2-913"/"steps.json")
                require([s["batch"] for s in old]==order[:60] and old[0]["kl"]==data["steps"][0]["kl"],"Input drift")
                repeat=dict(same_weights=c["weights"]==read(OLD/"T2-913"/"train.json")["weights"],
                            first_norm=[old[0]["norm"],data["steps"][0]["norm"]])
            for i,b in enumerate(dev):
                x,y,u=c["tokens"][3*i:3*i+3]
                gold=code[b["digits"][b["target"]]]
                both=int((x,y)==(gold,code[b["new"]]))
                rows.append(dict(depth=depth,epoch=epoch,id=i,both=both,robust=int(both and u==gold),
                                 single=(int(x==gold)+int(y==code[b["new"]]))/2))
            stats.append(dict(depth=depth,epoch=epoch,params=data["count"],peak=data["peak"],
                       **{k:sum(t[k] for t in rows[-48:]) for k in ("both","robust","single")}))
    return stats,rows,repeat


if __name__=="__main__":
    s,rows,repeat=analyze()
    lines=["# Phase 9.22　训练深度与轮数诊断","","使用 T2 教师与移动指令，保持末 8 层初始化、训练顺序及学习率。种子 913，开发集首 token。","","表 1　对应 48 个图组、96 张任务图。显存为更新及抽检时的 PyTorch 分配峰值。","","|末层数|轮数|参数量|显存 GiB|两图 /48|三图 /48|单图 /96|","|---:|---:|---:|---:|---:|---:|---:|"]
    for r in s:
        lines.append(f"|{r['depth']}|{r['epoch']}|{r['params']}|{r['peak']:.2f}|{r['both']}|{r['robust']}|{int(2*r['single'])}|")
    lines+=["",f"与 9.16 T2-913 的 60 批顺序和初始 KL 相同，首次梯度范数依次为 {repeat['first_norm']}。末步权重指纹相同为 {repeat['same_weights']}。数值分叉来源未定位。16 层同时增加参数量，不能分离层位与容量。开发集重复使用，不作独立检验。",""]
    publish(ROOT,{"report.md":"\n".join(lines),"summary.json":json.dumps(dict(depth=s,repeat=repeat),indent=2),"per_group.csv":csv_text(rows)})
