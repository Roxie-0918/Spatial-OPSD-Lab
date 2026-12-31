"""Offline check of nyu-0036 training traces, with full answers and order-aware probabilities."""
import argparse
import csv
import io
import json
import math
import re
from pathlib import Path

from phase63_report import load, read

MODES={"single":"只练原题","swapped":"只练换序","paired":"两种一起练"}
GOLD={"original":"B","swapped":"A"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def object_for(mode, letter):
    return "table" if GOLD[mode]==letter else "door"


def decode(mode, text, ended):
    if not ended:
        return "invalid"
    text=text.strip().lower()
    if text in ("table","door"):
        return text
    match=re.fullmatch(r"([ab])(?:[.:)]\s*(.*))?",text)
    if not match:
        return "invalid"
    obj=object_for(mode,match[1].upper())
    return obj if not match[2] or match[2]==obj else "invalid"


def normalized(row, prefix, correct):
    a,b=[float(row[prefix+letter]) for letter in "AB"]
    require(min(a,b)>=0 and 0<a+b<=1.000001,"Invalid A/B probabilities")
    return (a if correct=="A" else b)/(a+b)


def timeline(root, mode):
    cfg, raw=load(root,mode)
    require(cfg["image"]=="images/nyu-0036.png" and cfg["steps"]==(192 if mode=="long" else 64) and cfg["seed"]==42 and
            cfg["lr"]==3e-5,"Unexpected protocol")
    p=cfg["prompts"]
    for cond, (s,t) in zip(GOLD, (("student","teacher"),("student_swap","both")),strict=True):
        opts="\nA. door\nB. table\n" if cond=="original" else "\nA. table\nB. door\n"
        require(opts in p[s] and "Kinect" not in p[s] and p[t].startswith(p[s]+"\n\nKinect")
                and "table: 2.139 m" in p[t] and "door: 4.783 m" in p[t], "Unexpected prompt")
    teacher=read(root/mode/"teacher.json")
    for k,v in teacher.items():
        require(decode(k,v["text"],v["eos"])=="table" and
                normalized(raw[0],k+"_teacher_",GOLD[k])>.5, "Teacher did not select table")
    require(set(teacher)==set(GOLD),"Missing teacher answer")
    check=read(root/mode/"verified.json")
    require(0<=check["teacher_max_delta"]<=1e-6,"Teacher drift")
    training=read(root/mode/"rollouts.json")
    for row,record in zip(raw[:-1],training,strict=True):
        batch=record["rollouts"]
        count=sum(len(x["response_ids"]) for x in batch)
        loss=sum(x["mean_token_kl"]*len(x["response_ids"]) for x in batch)/count
        require(count==int(row["tokens_next"]) and math.isclose(loss,float(row["loss_next"]),abs_tol=1e-6),
                "Token normalization error")
    rows=[]
    for row in raw:
        r=dict(step=int(row["step"]))
        for k,letter in GOLD.items():
            gray="gray" if k=="original" else "gray_swap"
            r[k+"_raw"]=row[k+"_raw"]
            obj=decode(k,row[k+"_raw"],int(row[k+"_eos"]))
            prob=normalized(row,k+"_p_",letter)
            require((prob==.5)==bool(int(row[k+"_tie"])), "Inconsistent tie")
            r[k+"_object"]=obj
            r[k+"_p_table"]=prob
            r[k+"_teacher_p_table"]=normalized(row,k+"_teacher_",letter)
            r[k+"_gray_p_table"]=normalized(row,gray+"_p_",letter)
            r[k+"_kl"]=float(row[k+"_kl"])
            r[k+"_correct"]=int(obj=="table")
            r[k+"_strict"]=int(obj=="table" and prob>.5)
        r["both"]=int(all(r[k+"_correct"] for k in GOLD))
        r["both_strict"]=int(all(r[k+"_strict"] for k in GOLD))
        rows.append(r)
    require(all(rows[0][k+"_object"]=="door" and rows[0][k+"_p_table"]<.5 for k in GOLD),
            "Expected two strict initial errors")
    return cfg, rows


def summarize(rows):
    results={}
    for key in ("original_correct","swapped_correct","both","original_strict","swapped_strict","both_strict"):
        hits=[x["step"] for x in rows if x[key]]
        last_miss=max((x["step"] for x in rows if not x[key]),default=-1)
        results[key]=dict(first=min(hits,default=None),last8=sum(x[key] for x in rows[-8:]),
                          through_end_from=last_miss+1 if rows[-1][key] else None,
                          final=rows[-1][key],count=sum(x[key] for x in rows[1:]))
    return results


def plot(curves):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 440" width="1140" height="440" role="img">',
         '<title>NYU-0036 原题与换序中学生选择桌子的概率</title>',
         '<rect width="1140" height="440" rx="18" fill="#f6f8f6"/>',
         '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#173337" font-size="15">']
    def text(x,y,msg,size=15,anchor="start",color="#173337"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" text-anchor="{anchor}">{msg}</text>')
    def line(x,y,x2,y2,c,w=1,dash="none"):
        svg.append(f'<path d="M{x},{y} L{x2},{y2}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash}"/>')
    text(32,40,"学生选择桌子的概率",23)
    colors=["#00796f","#b54a19"]
    for i,name in enumerate(["原题 · 桌子是 B","换序 · 桌子是 A"]):
        x=620+i*242
        line(x,34,x+35,34,colors[i],3)
        text(x+44,39,name)
    for j,(mode,title) in enumerate(MODES.items()):
        x=60+j*375
        w=296
        text(x+w/2,91,title,18,"middle")
        y=lambda p:354-p*230
        for n in (0,25,50,75,100):
            h=y(n/100)
            line(x,h,x+w,h,"#728984" if n==50 else "#dce5e1",1,"5 3" if n==50 else "none")
            text(x-7,h+5,str(n)+"%",13,"end")
        for i in range(0,65,16):
            text(x+w*i/64,378,str(i),13,"middle")
        for k,c in zip(GOLD,colors):
            pts=" ".join(f'{x+w*r["step"]/64:.2f},{y(r[k+"_p_table"]):.2f}' for r in curves[mode])
            svg.append(f'<polyline points="{pts}" stroke="{c}" stroke-width="2.8" fill="none" stroke-linejoin="round"/>')
            svg.append(f'<circle cx="{x+w}" cy="{y(curves[mode][-1][k+"_p_table"])}" r="4" fill="{c}"/>')
    text(570,415,"横轴为已完成的更新次数　·　虚线为 A/B 平局　·　两条线均高于虚线才表示两种排列都严格偏向桌子",15,"middle")
    return "\n".join(svg+["</g></svg>"])


def report(curves,stats,gradients,teacher):
    base=curves["single"][0]
    since=stats["long"]["both_strict"]["through_end_from"]
    lines=["# Phase 8.4　学生能否学会一道原先两次都答错的题？","",
           (f"**这张训练图可以学会。** 双序训练到第 64 步时还未同时答对，延长后从第 {since} 步到第 192 步连续 {193-since} 次检查均严格答对。详见第 4、5 节。"
            if since and not stats["paired"]["both_strict"]["final"] else "完整的延长实验和换问法检查见第 4、5 节。"),"",
           "NYU 训练场景 nyu-0036。门的深度中位数为 4.783 米，桌子为 2.139 米。原题 A 门、B 桌子，换序 A 桌子、B 门。教师额外获得深度测量，学生只看到 RGB 图和问题。两种顺序下教师都选桌子，学生起初都选门。","",
           "![三种训练方式的逐步对照](curve.svg)","",
           "## 1　训练前后选择了什么？","",
           "概率是首位置两个候选字母中分配给桌子的比例。正确性按完整生成的文本解析，若答案字母与物体矛盾则计为无效。平局时即使贪心生成碰巧答对，也单独标注。","",
           "| 模型 | 原题选桌子的概率 | 换序选桌子的概率 | 原题输出 | 换序输出 | 双序严格答对 |",
           "|---|---:|---:|---|---|---|",
           f'| 冻结教师 | {base["original_teacher_p_table"]:.2%} | {base["swapped_teacher_p_table"]:.2%} | {teacher["original"]["text"]} | {teacher["swapped"]["text"]} | 是 |']
    for title,r in [("训练前",base)]+[(MODES[m]+" · 64 步",curves[m][-1]) for m in MODES]:
        def show(k):
            return r[k+"_raw"]+("（平局）" if r[k+"_p_table"]==.5 else "")
        lines.append(f'| {title} | {r["original_p_table"]:.2%} | {r["swapped_p_table"]:.2%} | '
                     f'{show("original")} | {show("swapped")} | {"是" if r["both_strict"] else "否"} |')
    lines+=["","## 2　首次答对与持续性","",
            "严格答对要求实际回答正确，且首位置分给桌子的概率超过 50%。最后 8 步指第 57 至 64 步，都是对同一张图的重复检查。","",
            "| 训练方式 | 原题首次答对 | 换序首次答对 | 双序首次答对 | 双序首次严格答对 | 最后 8 步原题 / 换序严格答对 | 最后 8 步双序严格答对 |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for m,name in MODES.items():
        s=stats[m]
        first=[str(s[k]["first"] or "未达到") for k in ("original_correct","swapped_correct","both","both_strict")]
        lines.append(f'| {name} | '+" | ".join(first)+f' | {s["original_strict"]["last8"]} / {s["swapped_strict"]["last8"]} | {s["both_strict"]["last8"]}/8 |')
    lines+=["","## 3　同一张图的两个更新方向","",
            "首位置 KL 是学生到冻结教师的全词表反向 KL。两种排列分别对所有 LoRA 参数求梯度，负余弦表示局部方向冲突。它不能单独说明冲突导致了最终结果。灰图保留文本，以灰色替换原图，只比较首位置对桌子所对应字母的偏好，灰图无真实答案。","",
            "| 检查点 | 原题 KL | 换序 KL | 梯度余弦 | 灰图原题 P(B) | 灰图换序 P(A) |",
            "|---|---:|---:|---:|---:|---:|"]
    for m,name in {"base":"训练前",**MODES}.items():
        r=base if m=="base" else curves[m][-1]
        lines.append(f'| {name} | {r["original_kl"]:.5f} | {r["swapped_kl"]:.5f} | {gradients[m]["cosine"]:.4f} | '
                     f'{r["original_gray_p_table"]:.2%} | {r["swapped_gray_p_table"]:.2%} |')
    half=curves["paired"][32]
    lines+=["","## 实验范围与复核","",
        "- 选择已知教师答对且学生答错的训练例作诊断。答案用于挑题和评分，未作为训练目标。未测试未见场景，不能把这道题的表现当作泛化收益。",
        "- 三组从相同的 Qwen3-VL-2B-Instruct 和 LoRA 初始化独立出发。种子 42，末四层 q/v，rank 8、alpha 16，AdamW 学习率 3e-5，梯度裁剪 1。学生每步贪心生成，按有效回答 token 平均反向 KL，不计 EOS。",
        "- 三组均更新 64 次。单序每步一条回答，双序每步两条。按相同的 64 条回答比较，双序组第 32 步的原题和换序桌子概率分别为 "
        f'{half["original_p_table"]:.2%} 和 {half["swapped_p_table"]:.2%}。更新次数与生成 token 总数仍可能不同。',
        "- 逐步记录、教师漂移、三组初始状态、权重重载和损失复算均已核对。原日志 loss_next 对应下一次更新。",
        "","[逐步对照](choices.csv) · [汇总](summary.json) · [梯度](gradients.json) · [只练原题](single/curve.csv) · [只练换序](swapped/curve.csv) · [双序](paired/curve.csv)"]
    return "\n".join(lines)+"\n"


def extension(curves,stats,transfer):
    rr=curves["long"]
    s=stats["long"]
    first=s["both_strict"]["first"]
    sustained=s["both_strict"]["through_end_from"]
    lines=["","## 4　把双序训练从 64 步延长到 192 步","",
           "从同一初始状态独立重跑，逐步核对第 0 至 64 步的回答和分数，并核对前 64 次训练轨迹。延长实验沿用学习率和 AdamW 更新方式。","",
           "![延长训练曲线](long.svg)","",
           f'首次双序严格答对的步数为 **{first if first is not None else "未达到"}**。'
           f'连续严格答对至结束的起始步为 **{sustained if sustained is not None else "未达到"}**。'
           f'最后 8 步中，按实际生成两种排列都答对 {s["both"]["last8"]}/8 次，排除平局后为 {s["both_strict"]["last8"]}/8 次。'
           f'最后 32 步严格答对 {sum(x["both_strict"] for x in rr[-32:])}/32 次。',"",
           "| 更新步数 | 原题桌子概率 | 换序桌子概率 | 原题回答 | 换序回答 | 双序严格答对 |",
           "|---:|---:|---:|---|---|---|"]
    for r in rr:
        if r["step"]%32 and r["step"] not in (first,sustained,None if first is None else first+1):
            continue
        lines.append(f'| {r["step"]} | {r["original_p_table"]:.2%} | {r["swapped_p_table"]:.2%} | {r["original_raw"]} | {r["swapped_raw"]} | {"是" if r["both_strict"] else "否"} |')
    lines+=["","## 5　模型是否依赖原来的问法？","",
            "重载最终权重，使用相同图片和选项，更换提问句，另外在原问法下把图片替换成灰图。表内顺序均为原题 / 换序，桌子对应 B / A。灰图只用于观察字母偏好，不对其计算准确率。","",
            "> "+transfer["question"],"",
            "| 检查点 | 原图原问法 | 原图换问法 | 灰图原问法 |",
            "|---|---|---|---|"]
    for m,title in {"base":"训练前",**MODES,"long":"双序 192 步"}.items():
        r=curves["single"][0] if m=="base" else curves[m][-1]
        cells=[]
        for c in ("rgb","reworded","gray"):
            views=[]
            for k in GOLD:
                v=transfer["answers"][m][k][c]
                pt=v["p_A"] if k=="swapped" else 1-v["p_A"]
                require(0<=pt<=1,"Invalid control")
                if c=="rgb":
                    require(v["raw"]==r[k+"_raw"] and decode(k,v["raw"],v["ended"])==r[k+"_object"],"Reloaded response mismatch")
                if c!="reworded":
                    key=k+("_gray" if c=="gray" else "")+"_p_table"
                    require(abs(pt-r[key])<1e-8,"Reloaded probability mismatch")
                views.append(v["raw"]+("（平局）" if pt==.5 else ""))
            cells.append(" / ".join(views))
        lines.append("| "+title+" | "+" | ".join(cells)+" |")
    lines+=["","换问法只测同图上一种新的措辞。灰图和原图表现不同说明图片对输出有影响，不能单独证明学到了可迁移的距离判断。",
            "","[延长组逐步记录](long/curve.csv) · [换问法与灰图的逐题输出](transfer.json)"]
    return "\n".join(lines)+"\n"


def long_plot(rows):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="400" viewBox="0 0 1140 400" role="img">',
         '<title>双序训练 192 步的桌子概率</title><rect width="1140" height="400" rx="18" fill="#f6f8f6"/>',
         '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#173337" font-size="15">',
         '<text x="36" y="43" font-size="22">双序训练 · 同一题继续更新到 192 步</text>']
    x=lambda t:78+990*t/192
    y=lambda p:335-250*p
    for m in (0,25,50,75,100):
        h=y(m/100)
        svg.append(f'<path d="M78 {h}H1068" stroke="{"#728984" if m==50 else "#dce5e1"}" stroke-dasharray="5 3"/><text x="67" y="{h+5}" text-anchor="end">{m}%</text>')
    for step in range(0,193,32):
        svg.append(f'<text x="{x(step)}" y="365" text-anchor="middle">{step} 步</text>')
    svg.append(f'<path d="M{x(64)} 85 V335" stroke="#728984" stroke-dasharray="3 4"/>')
    first=next((r["step"] for r in rows if r["both_strict"]),None)
    if first:
        svg.append(f'<path d="M{x(first)} 110 V335" stroke="#7a5c94" stroke-dasharray="4 4"/><text x="{x(first)}" y="104" fill="#674487" text-anchor="middle">第 {first} 步首次双序严格答对</text>')
    for j,(k,c,title) in enumerate([("original","#00796f","原题 · 桌子是 B"),("swapped","#b54a19","换序 · 桌子是 A")]):
        pts=" ".join(f'{x(r["step"]):.2f},{y(r[k+"_p_table"]):.2f}' for r in rows)
        svg.append(f'<polyline points="{pts}" stroke="{c}" fill="none" stroke-width="2.6" stroke-linejoin="round"/>')
        svg.append(f'<path d="M{650+230*j} 37 h32" stroke="{c}" stroke-width="3"/><text x="{692+230*j}" y="42">{title}</text>')
    return "\n".join(svg+["</g></svg>"])


def generate(root):
    curves={}
    stats={}
    ref=None
    grads=read(root/"gradients.json")
    for m in ("base",*MODES):
        require(-1.000001<=grads[m]["cosine"]<=1.000001,"Invalid gradient cosine")
    for mode in (*MODES,"long"):
        cfg,rows=timeline(root,mode)
        cfg.pop("train_keys")
        cfg.pop("steps")
        baseline=(cfg,rows[0],read(root/mode/"teacher.json"))
        if ref is None:
            ref=baseline
        require(baseline==ref,"Changed baseline or prompts")
        curves[mode]=rows
        stats[mode]=summarize(rows)
    require(curves["paired"]==curves["long"][:65],"Different first 64 steps")
    require(read(root/"paired/rollouts.json")==read(root/"long/rollouts.json")[:64],"Different trajectories")
    stream=io.StringIO()
    w=csv.DictWriter(stream,fieldnames=["mode",*curves["single"][0]],lineterminator="\n")
    w.writeheader()
    for i in range(193):
        for m in curves:
            if i<len(curves[m]):
                w.writerow(dict(mode=m,**curves[m][i]))
    text=report(curves,stats,grads,ref[2])+extension(curves,stats,read(root/"transfer.json"))
    return {"report.md":text,"choices.csv":"\ufeff"+stream.getvalue(),"long.svg":long_plot(curves["long"]),
            "summary.json":json.dumps(stats,indent=2,allow_nan=False)+"\n","curve.svg":plot(curves)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    for name,content in generate(args.root).items():
        path=args.root/name
        if args.check:
            require(path.read_text(encoding="utf-8")==content,"Changed report file "+name)
        else:
            path.write_bytes(content.encode("utf-8"))
    print("Phase 8.4 verified")
