"""Offline viewer for signed and absolute changes in answer-token confidence."""
import csv,json,html,os
from pathlib import Path
from run import ROOT
from probe import MODES
NAMES=dict(normal="原图",gray="灰图",neutral="等长无关文字",priv="全部真实坐标",
           wrong="全部坐标 · 目标错配",focus="精简真实坐标",focus_wrong="精简坐标 · 目标错配")
def publish(out):
    data=json.loads((out/"metrics.json").read_text(encoding="utf-8"))
    with (out/"probe.csv").open(encoding="utf-8-sig",newline="") as f:
        raw={(r["split"],r["id"],r["mode"]):r for r in csv.DictReader(f)}
    with (out/"paired.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    body=[]
    opts=[]
    esc=html.escape
    for split,entry in data.items():
        s=entry["all"]
        t=esc({"baseline":"基础集","holdout":"困难集"}.get(split,split))
        opts.append(f'<option value="{esc(split)}">{t}</option>')
        body.append(f'<section><h2>{t} · {s["questions"]} 题</h2><table><tr><th>输入</th><th>答对</th><th>整对全对</th><th>纠正</th><th>带错</th></tr>')
        for m in MODES:
            k=s[m]
            body.append(f'<tr><td>{NAMES[m]}</td><td>{k["right"]}</td><td>{k["both"]}/{s["pairs"]}</td><td>{k["rescue"]}</td><td>{k["harm"]}</td></tr>')
        body.append('</table><h3>准确率差与 95% 区间（百分点）</h3>')
        for key,title in [("priv_vs_normal","真实坐标 − 原图"),("priv_vs_neutral","真实坐标 − 等长文字"),("priv_vs_wrong","真实坐标 − 错配"),("focus_vs_focus_wrong","精简真实 − 精简错配")]:
            c=s[key]
            lo,hi=c["ci95"]
            body.append(f'<p>{title}　<b>{c["delta"]*100:+.1f}</b>　[{lo*100:+.1f}, {hi*100:+.1f}]<br>仅前者对 {c["first_only"]} 题， 仅后者对 {c["second_only"]} 题</p>')
        body.append('</section>')
    for r in rows:
        for m in MODES:
            z=raw[r["split"],r["id"],m]
            r[m+"_text"]=z["text"]
            r[m+"_n"]=z["n_tokens"]
        r["img"]=Path(os.path.relpath(ROOT/"runs"/r["split"]/"images"/(r["id"]+".png"),out)).as_posix()
    doc="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>空间提示能否改善回答？</title>
<style>
body{max-width:1100px;margin:auto;padding:22px;background:#f4f6f3;font:16px/1.65 system-ui,'Microsoft YaHei',sans-serif;color:#19373e}
header,section{padding:20px;background:#fff;border-radius:14px;overflow:auto}header{background:#123743;color:#fff}
h1,h2{margin:4px 0 12px}h1{font-size:clamp(24px,4vw,35px)}small{color:#85dfce}.cols{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px;margin-top:15px}
table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px}th,td{text-align:left;padding:7px;border-bottom:1px solid #dde5e3}th{background:#ecf4f2}
b,a{color:#007265}.bad{color:#b14722}button,select{padding:8px;background:white;border:1px solid #94a9aa;border-radius:6px;margin:4px;font:inherit;color:#173940}
pre{white-space:pre-wrap;padding:14px;background:#f4f7f7;overflow-wrap:anywhere}img{width:100%;max-width:320px;display:block;border:1px solid #bbc8cb}
@media(max-width:840px){.cols{grid-template-columns:1fr}body{padding:12px}}
</style><header><small>SPATIAL OPSD LAB · 03A</small><h1>真实坐标能否改善空间判断？</h1>
使用原有配对样本，仅改变输入。Qwen3-VL-2B-Instruct 权重冻结，比较首个回答位置的 A 和 B。</header>
<div class="cols">"""+"".join(body)+"""</div>
<p>纠正和带错均相对原图。区间按整对图重采样 4000 次。两批题的难度构成不同。等长文字是办公用品清单，只控制输入 token 数，无法排除所有语义和排版影响。精简提示仅保留问题相关物体，左右题只给 x，上下题只给 y，距离题保留三者的二维坐标。</p>
<h2>逐题看模型怎么改了答案</h2>
<select id="split">"""+"".join(opts)+"""</select>
<select id="effect"><option value="harmed">加真实坐标后答错</option><option value="rescued">加真实坐标后答对</option><option value="sensitive">真实和错配答案不同</option><option value="all">所有题</option></select>
<button id="prev">上一题</button><button id="next">下一题</button><span id="position"></span>
<div class="cols" id="sample"><section><h3 id="sid"></h3><img id="img" alt="待比较的原图"><pre id="question"></pre></section>
<section><h3 id="token"></h3><table id="preds"></table><p>log p 使用全词表自然对数，越接近 0 表示该字母概率越高。固定原图选出的字母，所有行追踪同一个 token，即使它本来就答错了。绝对差只表示敏感程度。</p>
<select id="which"></select><pre id="prompt"></pre></section></div>
<p><a href="paired.csv">逐题对照</a>　<a href="probe.csv">原始逐条件分数</a>　<a href="metrics.json">分组统计</a></p>
<script>const records="""+json.dumps(rows,ensure_ascii=False).replace("</","<\\/")+""", names="""+json.dumps(NAMES,ensure_ascii=False)+""";
const $=id=>document.getElementById(id);let i=0,shown=[];
for(let k of Object.keys(names))$('which').add(new Option(names[k],k));$('which').value='priv';
function show(){
let r=shown[i];$('sample').style.display=r?'':'none';$('position').textContent=r?(i+1)+' / '+shown.length:'无对应样本';if(!r)return;
$('sid').textContent=r.id+' · 正确选项 '+r.gold;$('img').src=r.img;$('question').textContent=r.normal_text;
$('token').textContent='固定回答 '+r.fixed_token+' · 各输入下的概率';
$('preds').innerHTML='<tr><th>输入</th><th>选择</th><th>log p</th><th>概率</th><th>长度</th></tr>'+Object.keys(names).map(k=>{let v=Number(r[k+'_logp']);return '<tr><td>'+names[k]+'</td><td><b class="'+(r[k]===r.gold?'':'bad')+'">'+r[k]+'</b></td><td>'+v.toFixed(3)+'</td><td>'+(100*Math.exp(v)).toFixed(2)+'%</td><td>'+r[k+'_n']+'</td></tr>'}).join('');
$('prompt').textContent=r[$('which').value+'_text'];}
function change(){i=0;let m=$('effect').value;shown=records.filter(r=>r.split===$('split').value&&(m==='all'||(m==='sensitive'?r.priv!==r.wrong:r.priv_effect===m)));show()}
$('prev').onclick=()=>{if(shown.length){i=(i+shown.length-1)%shown.length;show()}};
$('next').onclick=()=>{if(shown.length){i=(i+1)%shown.length;show()}};
$('effect').onchange=$('split').onchange=change;$('which').onchange=show;change()</script></html>"""
    (out/"report.html").write_text(doc,encoding="utf-8")
