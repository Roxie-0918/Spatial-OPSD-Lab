"""Replay two diagnostic changes to the 12-token planner, including all failed calls."""
import json
from statistics import mean
from phase913_design import ROOT,PREV,KEYS,MODES,SPEC,paths,parse,terminal,endpoint,require,read,plan
from phase911_report import panel,ARMS
from phase912_report import decode,KINDS
from phase96_report import verified,publish,csv_text
from phase913_replay import replay_plan,normalize,sha

LABEL={"long":"原提示，最多 512 token","prefill":"附加回答开头，最多 12 token","replay":"长输出，事后去掉 ✅"}
CHECKS=(*MODES,"replay")


def analyze():
    protocol=plan()
    require(read(ROOT/"protocol.json")==protocol,"9.13 protocol")
    require(read(ROOT/"replay.json")==replay_plan(),"Replay protocol")
    boards=panel()
    summaries={}
    plans=[]
    views=[]
    for k in KEYS:
        w=protocol["weights"][k]
        prior=verified(PREV,k,w)
        prefix,_,_,_=decode(boards,prior)
        oracle={r["id"]:r for r in prior if r["id"].startswith("oracle-")}
        for mode in CHECKS:
            key=k+"_"+mode
            data=verified(ROOT,key,w)
            source_mode=mode
            if mode=="replay":
                require(all(r["replay"]==sha(ROOT/"replay.json") for r in data),"Wrong replay")
                source_mode="long"
                data=verified(ROOT,k+"_long",w)[:32]+data
            expected=[a for a,_ in paths()]+[f"read-{i}-{v}" for i in range(len(boards)) for v in ("original","target")]
            require([x["id"] for x in data]==expected,key)
            byid={x["id"]:x for x in data}
            positions={}
            for name,moves in paths():
                row=byid[name]
                n=int(row["tokens"])
                ended=row["ended"]=="1"
                require(0<=n<=SPEC[source_mode] and row["ended"] in ("0","1") and
                        ended==(n<SPEC[source_mode]) and not row["image"],key)
                pos=(normalize if mode=="replay" else terminal)(row["raw"],ended)
                positions[name]=pos
                final=endpoint(5,moves)
                strict=parse(row["raw"]) if ended else None
                plans.append(dict(model=k,mode=mode,id=name,task=name.split("-")[0],path=" ".join(moves),
                                tokens=n,ended=int(ended),prefix_match=int(prefix[name]==row["first"]),
                                strict=int(strict is not None),strict_ok=int(strict==final),
                                valid=int(pos is not None),ok=int(pos==final),gold=f"{final//5+1},{final%5+1}",
                                parsed="" if pos is None else f"{pos//5+1},{pos%5+1}"))
            for i,r in enumerate(boards):
                idx=positions[f"short-{i//10}"]
                answers=[]
                correct_plan=idx==r["target"]
                disagree=0
                for v in ("original","target"):
                    out=byid[f"read-{i}-{v}"]
                    reference=oracle[f"oracle-{i}-{v}"]
                    if idx is None:
                        require(not out["image"] and not out["raw"],"Invalid tool call")
                    else:
                        require(len(out["image"])==64 and (out["image"]==reference["image"])==correct_plan,"Crop audit")
                        disagree+=int(correct_plan and reference["raw"]!=out["raw"])
                    answers.append(out["raw"])
                gold=[r["digits"][r["target"]],r["new"]]
                pair=int(answers==gold)
                require(not pair or correct_plan,"Incorrect crop answered both")
                views.append(dict(model=k,mode=mode,id=i,plan_ok=int(correct_plan),called=int(idx is not None),
                                  gold=gold[0],new=gold[1],original=answers[0],edited=answers[1],
                                  pair=pair,disagree=disagree))
            current=plans[-32:]
            subset=views[-len(boards):]
            summaries[key]={m:sum(r[m] for r in current) for m in ("ended","prefix_match","strict","strict_ok","valid","ok")}
            summaries[key].update({kind:sum(r["ok"] for r in current if r["task"]==kind) for kind in KINDS})
            summaries[key].update({m:sum(r[m] for r in subset) for m in ("called","pair","plan_ok","disagree")})
    arm={a:{mode:100*mean(summaries[k+"_"+mode]["pair"]/len(boards) for k in keys) for mode in CHECKS}
         for a,keys in ARMS.items()}
    return dict(by_model=summaries,rates=arm,calls=sum(r["mode"]!="replay" for r in plans)+
                2*sum(r["called"] for r in views)),plans,views


def markdown(x):
    rates=x["rates"]
    stats=x["by_model"]
    total=lambda mode,m:sum(stats[k+"_"+mode][m] for k in KEYS)
    lines=["# Phase 9.13　文字规划究竟是算错了，还是回答被截断？","",
           f"**输出格式复查**　保留 9.12 的全部失败记录。沿用提示并延长到 512 个 token 后，128 条回答中，整段严格符合坐标格式的有 {total('long','strict')} 条，放宽到完整末行后能解析 {total('long','valid')} 条，其中正确 {total('long','ok')} 条。","",
           f"与原 12 个 token 对照，长输出的开头有 {total('long','prefix_match')}/128 条一致。另做一组 12 个 token 的对照，在助理回答开头预填 \`Final row,column: \`，不提供坐标数字。这是看到短输出失败后的探索性检查。","",
           "表 1　每个模型有 32 条指令。前四个计数列满分 32，四种路径各 8 条。路径得分用末行解析，全体题目作分母。","",
           "|模型|条件|正常结束|整段可解析|末行可解析|末行答对|两步|三步|绕行|外角|",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for mode in CHECKS:
        for k in KEYS:
            s=stats[k+"_"+mode]
            lines.append("|"+k+"|"+LABEL[mode]+"|"+"|".join(str(s[f]) for f in ("ended","strict","valid","ok",*KINDS))+"|")
    lines+=["","只有模型生成结束符后才解析。严格口径要求整个生成文本为一对 1–5 整数。宽松口径仅检查最后一行，允许有限的英文答案前缀、括号、加粗和公式外框。不会从解释中搜索正确数字。未解析和解析后错误分列统计，不能把前者直接视为推理错误。","",
           "表 2　模型生成两步题的坐标，程序按模型坐标裁一格，再让同一模型读数字。全部 80 组均计入，两图都对才得分。","",
           "|条件|基座|纠错组三种子均值|","|---|---:|---:|"]
    for mode in CHECKS:
        lines.append(f"|{LABEL[mode]}|{rates['base'][mode]:.2f}%|{rates['correction'][mode]:.2f}%|")
    lines+=["",f"本轮新增 {x['calls']:,} 次生成。通过检查裁图像素摘要核对模型选择的位置。在两种方法选中同一格时，与 9.12 程序裁图读数不一致的次数为 {sum(s['disagree'] for s in stats.values())}。","",
           "执行器知道规则网格的尺寸、边界与格宽。每条两步指令的规划结果用于十组图，八种指令不能当成 80 次独立规划。训练种子也复用指令。这些结果衡量工具辅助推理，不能计作学生独立看完整图的提升。","",
           "[9.12 原始对照](../phase912-01/report.md) · [协议](protocol.json) · [逐条规划计分](plans.csv) · [裁图读数](per_group.csv) · [统计](summary.json)"]
    lines[4:4]=[f"**事后格式复查**　原解析规则漏掉了行首带 ✅ 的最终答案。保留全部原输出，只从末行开头去掉一个 ✅，随后按同一规则解析。可解析 {total('replay','valid')}/128 条，正确 {total('replay','ok')}/128 条。没有重新生成文字。按所得位置重新调用裁图读数，纠错组三种子两图正确率为 {rates['correction']['replay']:.2f}%。","",
        f"预填回答开头后，12 个 token 内整段格式合规 {total('prefill','strict')}/128，坐标正确 {total('prefill','ok')}/128。预填也改变了提示，无法把差异单独归因于输出长度。四个模型重复相同的 32 条指令。",""]
    return "\n".join(lines)+"\n"


def build():
    x,p,v=analyze()
    return {"summary.json":json.dumps(x,indent=2),"report.md":markdown(x),"plans.csv":csv_text(p),"per_group.csv":csv_text(v)}


if __name__=="__main__":
    publish(ROOT,build())
