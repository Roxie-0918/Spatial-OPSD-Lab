"""Check single-question training logs and plot probability of the same object."""
import argparse
import csv
import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load(root,mode):
    d=root/mode
    config=read(d/"config.json")
    verify=read(d/"verified.json")
    with (d/"curve.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    steps=config["steps"]
    if not verify["reload"] or verify["teacher_max_delta"]>1e-6:
        raise ValueError("Checkpoint or teacher verification failed")
    if [int(r["step"]) for r in rows]!=list(range(steps+1)):
        raise ValueError("Incomplete curve")
    records=read(d/"rollouts.json")
    branches={"single":["original"], "swapped":["swapped"], "paired":["original","swapped"],
              "long":["original","swapped"]}[mode]
    if len(records)!=steps or config["train_keys"]!=branches:
        raise ValueError("Training views mismatch")
    for r,rec in zip(rows[:-1],records,strict=True):
        if [x["mode"] for x in rec["rollouts"]]!=branches or int(r["step"])+1!=rec["update"]:
            raise ValueError("Update index mismatch")
        if not 0<float(r["grad_next"])<math.inf:
            raise ValueError("Invalid gradient")
        for x in rec["rollouts"]:
            if x["response_ids"][0]!=config["ids"]["AB".index(r[x["mode"]+"_choice"])]:
                raise ValueError("Rollout and pre-update prediction differ")
    for r in rows:
        for branch in ("original","swapped"):
            for letter in "AB":
                key=branch+"_teacher_"+letter
                if rows[0][key]!=r[key] or not 0<=float(r[branch+"_p_"+letter])<=1:
                    raise ValueError("Teacher drift or invalid probability")
    return config,rows


def plot(root,curves):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="475" viewBox="0 0 1100 475">',
         '<rect width="1100" height="475" fill="#f6f8fa" rx="16"/>',
         '<g font-family="Microsoft YaHei, PingFang SC, sans-serif" fill="#193443" font-size="15">']
    def label(x,y,s,size=15,anchor="start",color="#193443"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}">{s}</text>')
    def line(x,y,x2,y2,c,w=1,dash=""):
        svg.append(f'<path d="M{x},{y} L{x2},{y2}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash or "none"}"/>')
    label(28,38,"NYU-0355  ·  学生给沙发的概率",23)
    colors=["#007970","#b24e1b","#595f8d"]
    for i,name in enumerate(["仅原顺序训练","双顺序训练","冻结教师"]):
        x=550+175*i
        line(x,32,x+34,32,colors[i],3,"6 3" if i==2 else "")
        label(x+43,37,name)
    for i,(key,title) in enumerate([("original_p_B","原顺序 · 沙发是 B"),("swapped_p_A","交换选项 · 沙发是 A")]):
        x0=63+i*539
        width=458
        label(x0,85,title,18)
        y=lambda v:390-280*v
        for percent in (0,25,50,75,100):
            h=y(percent/100)
            line(x0,h,x0+width,h,"#aebdc3" if percent==50 else "#d9e2e7")
            label(x0-8,h+5,f"{percent}%",13,"end")
        n=len(curves[0])-1
        for j in range(5):
            step=round(n*j/4)
            label(x0+width*step/n,414,str(step),13,"middle")
        teacher=float(curves[0][0][key.replace("_p_","_teacher_")])
        line(x0,y(teacher),x0+width,y(teacher),colors[2],2,"7 4")
        for c,rows in zip(colors,curves):
            pts=" ".join(f"{x0+width*j/n:.2f},{y(float(r[key])):.2f}" for j,r in enumerate(rows))
            svg.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="2.8" stroke-linejoin="round"/>')
            svg.append(f'<circle cx="{x0+width}" cy="{y(float(rows[-1][key]))}" fill="{c}" r="4"/>')
    label(550,453,"优化器更新次数   ·   同一张图片，概率取自首个回答位置的完整词表",15,"middle")
    (root/"curve.svg").write_text("\n".join(svg+["</g></svg>"]),encoding="utf-8")


def report(root):
    config,a=load(root,"single")
    other,b=load(root,"paired")
    if any(config[k]!=other[k] for k in config if k!="train_keys"):
        raise ValueError("Different settings")
    for k in a[0]:
        if k not in ("loss_next","grad_next","tokens_next") and a[0][k]!=b[0][k]:
            raise ValueError("Initial predictions differ")
    plot(root,[a,b])
    lines=["# Phase 6.3 · 一道题能否学会？","",
           "只使用 NYU 训练题 nyu-0355。原题 A 椅子（4.329 m），B 沙发（1.443 m）。换序时 A 是沙发，B 是椅子，教师深度说明也同步换序。学生始终看不到深度。","",
           "![同一物体的两种选项排列](curve.svg)","",
           "两组均从同一基座和相同初始 LoRA 权重出发。单顺序组每次只在原题上更新，双顺序组每次同时用两种排列的学生回答，按回答 token 总数平均完整词表反向 KL，排除 EOS。每轮重新生成回答，训练不使用答案标签。","",
           "| 模型 | 原题 P(B 沙发) | 换序 P(A 沙发) | 原题 KL | 换序 KL | 原题灰图 P(B) | 换序灰图 P(A) |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for name,r in (("训练前",a[0]),("只练原题",a[-1]),("双顺序",b[-1])):
        keys=["original_p_B","swapped_p_A","original_kl","swapped_kl","gray_p_B","gray_swap_p_A"]
        lines.append("| "+name+" | "+" | ".join(format(float(r[k]),".6f" if k.endswith("kl") else ".2%") for k in keys)+" |")
    lines+=["",f"冻结教师原题 P(B) 为 {float(a[0]['original_teacher_B']):.2%}，换序 P(A) 为 {float(a[0]['swapped_teacher_A']):.2%}。两列都指沙发。灰图没有正确答案，列出同一字母的概率仅用于观察偏移。","",
            "## 关键步骤","",
            "| 训练方式 | 已更新步数 | 原题输出 | 换序输出 | 原题 P(B) | 换序 P(A) |",
            "|---|---:|---|---|---:|---:|"]
    for name,rows in (("只练原题",a),("双顺序",b)):
        for r in rows:
            if int(r["step"])%8 and r!=rows[-1]:
                continue
            lines.append(f"| {name} | {r['step']} | {r['original_raw']} | {r['swapped_raw']} | {float(r['original_p_B']):.2%} | {float(r['swapped_p_A']):.2%} |")
    lines+=["","## 如何解释","",
            f"- 每组 {config['steps']} 次更新。双顺序组每步看两个输入，因此输入次数是单顺序组的两倍。表中也可比较双顺序组中点和单顺序组终点，输入次数相等，但更新次数不同。",
            "- 原题起点 A、B 平局，贪心输出 A。横轴 0 为初始模型，CSV 的 loss_next 和 grad_next 指从当前行到下一行的更新。最后一行不再训练。",
            "- 同一场景反复训练只检查优化路径。不能据此推断模型在新图片上学会了空间推理。两组均通过冻结教师与适配器重载检查。",
            "", "[单顺序逐步数据](single/curve.csv) · [双顺序逐步数据](paired/curve.csv) · [单顺序权重](single/adapter.safetensors) · [双顺序权重](paired/adapter.safetensors) · [场景图](../nyu-128/images/nyu-0355.png)"]
    if (root/"gradients.json").exists():
        grads=read(root/"gradients.json")
        lines+=["","## 两种排列的梯度是否一致？","",
                "在每个检查点固定模型权重，分别计算原题和换序题首个回答位置的反向 KL 对所有 LoRA 参数的梯度。余弦越接近 −1，两个方向越相反。","",
                "| 检查点 | 原题梯度范数 | 换序梯度范数 | 梯度余弦相似度 |",
                "|---|---:|---:|---:|"]
        for key,name in (("base","训练前"),("single","只练原题"),("paired","双顺序")):
            g=grads[key]
            lines.append(f"| {name} | {g['original_norm']:.4f} | {g['swapped_norm']:.4f} | {g['cosine']:.4f} |")
        if all(grads[k]["cosine"]<0 for k in ("base","single","paired")):
            lines+=["","三个检查点都存在梯度冲突。沿原题的负梯度走一个很小的步长，局部近似下换序题的 KL 会增大。AdamW 还会考虑历史梯度和各参数的缩放，实际每步变化见曲线。",""]
        lines.append("[梯度数据](gradients.json)")
    (root/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines[:34]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    report(p.parse_args().root.resolve())
