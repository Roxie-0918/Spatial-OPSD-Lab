"""Rebuild local metrics and an offline pair browser from logged predictions."""
import argparse, csv, json, html, random, statistics
from collections import defaultdict
from pathlib import Path
from scenes import MODES

LABELS=dict(normal="正常图",gray="灰图强选",gray_plus="灰图正确拒答", normal_plus="正常图可拒答",
            priv="正确坐标",wrong="错配坐标",clean="去除干扰物")
GROUPS={"all":"全部","x":"左右","y":"上下","distance":"距离","easy":"简单","hard":"困难"}
def pct(v):
    return f"{v*100:.1f}%"

def summarize(rows):
    modes=list(MODES)+(["clean"] if any(r["mode"]=="clean" for r in rows) else [])
    by_id=defaultdict(dict)
    pairs=defaultdict(set)
    for r in rows:
        if r["mode"] in by_id[r["id"]] or r["mode"] not in modes:
            raise ValueError("duplicate/unknown condition")
        if r["expected"]!=("C" if r["mode"]=="gray_plus" else r["gold"]):
            raise ValueError("unexpected reference label")
        by_id[r["id"]][r["mode"]]=r
        pairs[r["pair"]].add(r["id"])
    if not pairs or any(set(d)!=set(modes) for d in by_id.values()):
        raise ValueError("incomplete condition set")
    if any(len(ids)!=2 or {by_id[i]["normal"]["gold"] for i in ids}!={"A","B"} for ids in pairs.values()):
        raise ValueError("incomplete pair")
    def ok(i,m):
        r=by_id[i][m]
        return int(r["pred"]==r["expected"])
    n=len(by_id)
    stats={"n":n,"pairs":len(pairs)}
    for m in modes:
        stats[m]=sum(ok(i,m) for i in by_id)/n
        stats["both_"+m]=sum(all(ok(i,m) for i in ids) for ids in pairs.values())/len(pairs)
    stats.update(pair_accuracy=stats["both_normal"],delta_vis=stats["normal"]-stats["gray"],
                 delta_priv=stats["priv"]-stats["normal"],wrong_cost=stats["normal"]-stats["wrong"],
                 abstain_failure=1-stats["gray_plus"],
                 overrefusal=sum(d["normal_plus"]["pred"]=="C" for d in by_id.values())/n,
                 min_option_mass=min(float(r["option_mass"]) for r in rows))
    for m in ["priv","wrong"]+(["clean"] if "clean" in modes else []):
        stats[m+"_rescues"]=sum(ok(i,m)>ok(i,"normal") for i in by_id)
        stats[m+"_harms"]=sum(ok(i,m)<ok(i,"normal") for i in by_id)
        diffs=[sum(ok(i,m)-ok(i,"normal") for i in ids)/2 for ids in pairs.values()]
        rng=random.Random(721)
        boot=sorted(sum(rng.choices(diffs,k=len(diffs)))/len(diffs) for _ in range(4000))
        stats[m+"_minus_normal_ci95"]=[boot[100],boot[3899]]
    return stats

def build(out):
    with (out/"predictions.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    meta=json.loads((out/"run.json").read_text(encoding="utf-8"))
    if meta.get("rows")!=len(rows):
        raise ValueError("incomplete run")
    groups={}
    for k in GROUPS:
        sub=[r for r in rows if k in ("all",r["task"],r["level"])]
        if sub:
            groups[k]=summarize(sub)
    (out/"metrics.json").write_text(json.dumps(groups,indent=2),encoding="utf-8")
    a=groups["all"]
    modes=[m for m in LABELS if m in a]
    cols=modes+["pair_accuracy","overrefusal"]
    labels=dict(LABELS,pair_accuracy="正常图成对全对",overrefusal="正常图误拒")
    th="<th>分组</th><th>题量</th>"+"".join(f"<th>{labels[m]}</th>" for m in cols)
    table="".join(f'<tr><th>{GROUPS[k]}</th><td>{d["n"]}</td>'+''.join(f'<td>{pct(d[m])}</td>' for m in cols)+'</tr>' for k,d in groups.items())
    def card(m):
        lo,hi=a[m+"_minus_normal_ci95"]
        return f'<div><b>{LABELS[m]}相对正常图</b><strong>{100*(a[m]-a["normal"]):+.1f} pp</strong>纠正 {a[m+"_rescues"]} 题 · 新增 {a[m+"_harms"]} 错<br>95% 区间 [{100*lo:+.1f}, {100*hi:+.1f}] pp</div>'
    cards="".join(card(m) for m in ["priv","wrong","clean"] if m in a)
    records=defaultdict(dict)
    for r in rows:
        records[r["id"]][r["mode"]]=r
    samples=json.loads((out/"samples.json").read_text(encoding="utf-8"))
    items=[]
    esc=html.escape
    for l,r in zip(samples[::2],samples[1::2]):
        assert l["pair"]==r["pair"]
        sides=""
        wins=0
        for s in [l,r]:
            d=records[s["id"]]
            wins+=int(d["normal"]["correct"])
            answers=""
            for m in modes:
                pred=d[m]["pred"]
                mark="ok" if d[m]["correct"]=="1" else "bad"
                answers+=f'<tr><td>{LABELS[m]}</td><td class="{mark}">{pred}</td><td>{pct(float(d[m]["p_"+pred]))}</td></tr>'
            images=f'<img alt="原图" src="images/{s["id"]}.png" loading="lazy">'
            if "clean" in a:
                images+=f'<img alt="去干扰图" src="images/{s["id"]}-clean.png" loading="lazy">'
            sides+=f'<div><div class="pictures">{images}</div><b>正确选项 {s["gold"]}</b><table><tr><th>条件</th><th>预测</th><th>选项内概率</th></tr>{answers}</table></div>'
        note=esc(records[l["id"]]["normal"]["prompt"])
        items.append(f'<article data-task="{l["task"]}" data-wins="{wins}"><h3>{l["pair"]} · {GROUPS[l["level"]]} · 正常图答对 {wins}/2</h3><pre>{note}</pre><div class="sides">{sides}</div></article>')
    title="困难集 · 去干扰实验" if "clean" in a else "基础集 · 视觉依赖评测"
    page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>
body{{font:16px/1.65 system-ui,'Microsoft YaHei',sans-serif;color:#17303b;background:#f2f5f5;max-width:1150px;margin:auto;padding:24px}}
header{{background:#103142;color:white;padding:24px;border-radius:14px}}h1{{margin:6px 0}}small{{color:#90ded2}}
h2{{margin-top:32px}}.cards,.sides,.pictures{{display:flex;gap:14px;flex-wrap:wrap}}.cards>div,article,.scroll{{padding:16px;background:white;border-radius:12px;margin:9px 0}}
.cards>div,.sides>div{{flex:1;min-width:245px}}strong{{display:block;font-size:28px;color:#0e7168}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}}
td,th{{padding:7px;text-align:left;border-bottom:1px solid #dae3e6}}th{{background:#eaf2f3}}.ok{{color:#067668}}.bad{{color:#bb3425;font-weight:bold}}
select{{padding:9px;font:inherit;margin:0 6px 8px 0}}pre{{white-space:pre-wrap;background:#f1f4f4;padding:10px}}img{{width:45%;max-width:245px;object-fit:contain;border:1px solid #cad8dc}}a{{color:#086d61}}
</style><header><small>SPATIAL OPSD　 /　{esc(meta['model'])}　 /　SEED {meta['seed']}</small><h1>{title}</h1>
{a['pairs']} 对图 · {a['n']} 题 · {len(rows)} 条预测记录 · {meta['forward_passes']} 次实际前向<br>
{esc(meta['gpu'])} · 峰值分配 {meta['peak_allocated_mib']/1024:.2f} GiB · 推理 {meta['seconds']:.1f} 秒</header>
<h2>正常图 {pct(a['normal'])}　成对全对 {pct(a['pair_accuracy'])}</h2>
<div class="cards">{cards}</div>
<p>pp 表示百分点。按整对图重采样 4000 次给出探索性区间。所有条件使用同一份未微调模型，正确坐标仅为提示实验。</p>
<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{table}</tbody></table></div>
<p>Δvis 为 {100*a['delta_vis']:.1f} 个百分点。灰图下每对题面相同、标签相反，强选准确率恒为 50%。灰图加拒答选项后，未拒答比例为 {pct(a['abstain_failure'])}。正常图误拒率越低越好。灰图任务的重复输入不构成独立证据。</p>
<p>仅比较首个回答位置 A/B 或 A/B/C 的 logits。表中概率在候选项内归一化。灰图正确拒答的目标为 C，其余条件依据原图判分。<a href="predictions.csv">逐题预测</a> · <a href="metrics.json">指标</a> · <a href="images/gray.png">灰图</a></p>
<h2>逐对检查</h2><p>每对只交换两个目标的坐标。{'每侧左图为原场景，右图为去除干扰物的场景。' if 'clean' in a else ''}红色字母表示该条件下答错。</p>
<select id="task"><option value="">全部任务</option><option value="x">左右</option><option value="y">上下</option><option value="distance">距离</option></select>
<select id="wins"><option value="">全部图对</option><option value="2">两题都对</option><option value="1">只对一题</option><option value="0">两题都错</option></select>
<span id="count"></span>{''.join(items)}
<script>const task=document.querySelector('#task'),wins=document.querySelector('#wins');
function filterPairs(){{let n=0;document.querySelectorAll('article').forEach(e=>{{e.hidden=Boolean((task.value&&task.value!==e.dataset.task)||(wins.value&&wins.value!==e.dataset.wins));if(!e.hidden)n++}});document.querySelector('#count').textContent=n+' 对'}}
task.onchange=wins.onchange=filterPairs;filterPairs()</script></html>"""
    (out/"report.html").write_text(page,encoding="utf-8")
    print(out/"report.html",json.dumps(a,indent=2))

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    build(ap.parse_args().out)
