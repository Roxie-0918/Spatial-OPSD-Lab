"""在五种输入条件下，对同一段模型生成的空间解释逐 token 评分。"""
import argparse
import csv
import hashlib
import json
import os
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image

from probe import make_prompts
from run import ROOT, dump
from scenes import TASKS

# normal：原图；gray：灰图；neutral：等长无关文本；
# priv：真实坐标；wrong：交换目标后的坐标。
CONDITIONS = ("normal", "gray", "neutral", "priv", "wrong")
# 模型生成一段简短空间描述，随后必须另起一行给出 A/B 答案。
SHORT_RESPONSE = (
    "Write one short sentence describing the relevant spatial relation. "
    "On a new line write ANSWER: A or ANSWER: B. End after the answer."
)
OPTION_ONLY = "Reply with the option letter only."
# 只识别独占一行的 ANSWER: A 或 ANSWER: B，忽略大小写及冒号后的空格。
ANSWER_LINE = re.compile(r"(?m)^[ \t]*ANSWER:[ \t]*([AB])\b", re.IGNORECASE)


def load_examples(split, pairs_per_task):
    """读取指定数据集，并按任务选取指定数量的成对样本。"""
    # split 对应 runs 下的数据目录，例如 baseline 或 holdout。
    source = ROOT / "runs" / split
    records = json.loads((source / "samples.json").read_text(encoding="utf-8"))
    # 先按任务和 pair ID 分组，后续可检查每对是否由两道答案相反的题组成。
    paired = {task: defaultdict(list) for task in TASKS}
    for item in records:
        paired[item["task"]][item["pair"]].append(item)

    selected = []
    for task, pairs in paired.items():
        # 数据不足时明确报错，不静默减少该任务的样本数。
        if len(pairs) < pairs_per_task:
            raise ValueError(f"{task} has only {len(pairs)} pairs")
        # 按文件中的原有顺序取每个任务的前 N 对。
        for pair in list(pairs.values())[:pairs_per_task]:
            # 每对必须恰有两题，且 gold 标签分别为 A 和 B。
            if len(pair) != 2 or {s["gold"] for s in pair} != {"A", "B"}:
                raise ValueError("Expected two contrasting examples in each pair")
            selected.extend(pair)
    return source, selected


def build_inputs(processor, device, image, text):
    """构造多模态聊天输入，并将张量移动到模型所在设备。"""
    # Qwen-VL 消息由图像内容和文本内容组成。
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    # 使用模型的聊天模板添加角色标记及 assistant 回答前缀。
    formatted = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return processor(text=[formatted], images=[image], return_tensors="pt").to(device)


def generate_response(model, inputs, limit):
    """根据原图和正常提示确定性生成回答，并剥离输入提示部分。"""
    from transformers import GenerationConfig

    # 关闭采样以保证生成可复现；limit 限制回答的最大 token 数。
    config = GenerationConfig(
        do_sample=False, max_new_tokens=limit, use_cache=True,
        temperature=1.0, top_p=1.0, top_k=50,
        pad_token_id=model.generation_config.pad_token_id,
        eos_token_id=model.generation_config.eos_token_id,
    )
    # generate 返回值包含“输入提示 + 新生成回答”，先记录提示 token 数。
    prompt_length = inputs["input_ids"].shape[1]
    generated = model.generate(**inputs, generation_config=config)
    # 只保留提示之后新生成的回答 token；其长度就是后续评分的 token 数。
    response_ids = generated[:, prompt_length:]
    # EOS 可能是单个 token ID，也可能以多个可接受 ID 的列表形式配置。
    end_tokens = config.eos_token_id
    end_tokens = end_tokens if isinstance(end_tokens, list) else [end_tokens]
    # 记录模型是否以 EOS 结束；若是，评分序列中去掉 EOS 本身。
    ended = response_ids[0, -1].item() in end_tokens
    if ended:
        response_ids = response_ids[:, :-1]
    # 空回答无法进行逐 token 分析，因此明确报错。
    if response_ids.shape[1] == 0:
        raise ValueError("The model emitted EOS before generating a response")
    return response_ids, ended


def extend_inputs(inputs, continuation):
    """将已生成的回答前缀拼接到模型输入，供教师式打分前向使用。"""
    import torch

    # 浅复制输入字典，避免修改调用方持有的原始多模态输入。
    batch = dict(inputs)
    batch["input_ids"] = torch.cat((inputs["input_ids"], continuation), dim=1)
    if "mm_token_type_ids" in inputs:
        # Qwen 将新增的文本 token 标记为类型 0。
        text_types = inputs["mm_token_type_ids"].new_zeros(continuation.shape)
        batch["mm_token_type_ids"] = torch.cat((inputs["mm_token_type_ids"], text_types), dim=1)
    if "attention_mask" in inputs:
        # 新拼接的回答前缀都是有效 token，因此对应 mask 为 1。
        unmasked = inputs["attention_mask"].new_ones(continuation.shape)
        batch["attention_mask"] = torch.cat((inputs["attention_mask"], unmasked), dim=1)
    return batch


def score_response(model, inputs, response_ids):
    """在给定输入条件下，计算固定回答序列每个 token 的对数概率。"""
    import torch

    prompt_length = inputs["input_ids"].shape[1]
    count = response_ids.shape[1]
    # 自回归模型由前一个位置预测下一个 token：
    # 提示最后一个 token 预测回答首 token，之后每个回答 token 预测下一个回答 token。
    prediction_positions = torch.arange(
        prompt_length - 1, prompt_length - 1 + count, device=model.device
    )
    # 为预测回答中的最后一个 token，只需把前 count-1 个回答 token 拼入输入。
    batch = extend_inputs(inputs, response_ids[:, :-1])
    # 仅保留上述位置的 logits，减少不需要的输出；转为 float32 后计算概率。
    logits = model(**batch, logits_to_keep=prediction_positions, use_cache=False).logits[0].float()
    # 在完整词表上做 log-softmax，再取每个位置实际生成 token 的 log 概率。
    token_logp = logits.log_softmax(dim=-1).gather(1, response_ids[0, :, None]).squeeze(1)
    return token_logp.tolist()


def check_alignment(model, inputs, response_ids, sequence_scores):
    """抽查批量序列评分与逐前缀单步评分是否一致。"""
    # 选取回答首部、中间和末尾位置，避免只校验单个位置。
    positions = sorted({0, response_ids.shape[1] // 2, response_ids.shape[1] - 1})
    errors = []
    for index in positions:
        # 给模型喂入截至当前 token 之前的前缀，读取下一个 token 的 logits。
        prefix = extend_inputs(inputs, response_ids[:, :index])
        next_logits = model(**prefix, logits_to_keep=1, use_cache=False).logits[0, -1].float()
        token_id = response_ids[0, index].item()
        # 比较两种算法对此实际 token 给出的 log 概率，保存绝对误差。
        error = abs(next_logits.log_softmax(dim=-1)[token_id].item() - sequence_scores[index])
        errors.append(error)
    return max(errors)


def response_spans(tokenizer, response_ids):
    """解码回答并把每个 token 归类为解释、答案、格式或未分类文本。"""
    # 逐步解码 token 前缀，以便将答案所在的字符区间映射回 token。
    prefixes = [""]
    for index in range(len(response_ids)):
        prefixes.append(tokenizer.decode(response_ids[:index + 1], clean_up_tokenization_spaces=False))
    response = prefixes[-1]
    # 在完整文本中查找答案行；无法匹配时 answer 返回 None。
    answer_match = ANSWER_LINE.search(response)
    # 某些 tokenizer 的前缀解码可能改写已有文本；只有前缀稳定时才做字符区间映射。
    stable = all(response.startswith(prefix) for prefix in prefixes)
    roles = []
    for left, right in zip(prefixes, prefixes[1:]):
        start, end = len(left), len(right)
        role = "unclassified"
        if answer_match and stable:
            # 与 A/B 答案字符区间相交的 token 标记为 answer。
            if start < answer_match.end(1) and end > answer_match.start(1):
                role = "answer"
            # 答案行开始前的内容属于解释文本；纯空白 token 属于格式。
            elif end <= answer_match.start():
                role = "observation" if response[start:end].strip() else "format"
            else:
                role = "format"
        roles.append(role)
    return response, answer_match[1].upper() if answer_match else None, roles


def write_csv(path, rows):
    """将字典列表写成带 UTF-8 BOM 的 CSV，便于常见表格软件识别中文。"""
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        # 第一条记录的键决定 CSV 列顺序。
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_walkthrough(path, examples, tokens, source, alignment_error):
    """生成可浏览的 Markdown 报告，展示一个样本及其逐 token 概率。"""
    # 优先挑选固定示例 x-000-1；若本次数据没有它则使用首个样本。
    example = next((row for row in examples if row["id"] == "x-000-1"), examples[0])
    trace = [row for row in tokens if row["id"] == example["id"]]
    # 报告中图片使用相对于 Markdown 文件的路径。
    image = Path(os.path.relpath(source / "images" / (example["id"] + ".png"), path.parent)).as_posix()
    # 逐行构造 Markdown 内容，包含样本元信息、回答和概率表。
    lines = [
        "# 同一段回答的逐 token 分析", "",
        f"共检查 {len(examples)} 道题，保存 {len(tokens)} 行逐 token 数据。"
        f"独立前缀检查的最大绝对误差为 {alignment_error:.4f} nat。", "",
        f"## 样例 {example['id']}", "",
        f"![原图]({image})", "",
        f"正确选项 **{example['gold']}**，原图生成选项 **{example['answer'] or '未解析'}**。"
        "以下是模型生成的可观察解释文字。", "",
        "```text", example["response"], "```", "",
        "| 位置 | token | 段落 | 原图 log p | 灰图 log p | 等长文字 log p | 真坐标 log p | 错坐标 log p |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in trace:
        # 转义表格分隔符，避免 token 内容破坏 Markdown 表格结构。
        token = row["token"].replace("|", r"\|").replace("`", "ˋ")
        scores = " | ".join(f"{row[f'logp_{name}']:.3f}" for name in CONDITIONS)
        lines.append(f"| {row['position']} | `{token}` | {row['part']} | {scores} |")
    # 说明 log 概率和条件差值的阅读方式，并附上原始数据链接。
    lines += [
        "", "位置从 0 开始。token 用 JSON 转义显示，空格和换行也会保留。"
        "log p 为全词表上的自然对数概率，越接近 0 表示模型越倾向生成该 token。", "",
        "先算原图减灰图，再算真坐标减原图。正差表示左侧条件给同一个 token 更高的概率。"
        "再比较真坐标和错坐标，观察变化是否与坐标内容有关。生成答案可能答错，分析时对照正确选项。", "",
        "[逐 token 数据](tokens.csv) · [逐题生成结果](examples.csv) · [输入提示和生成序列](responses.json) · [汇总](summary.json)",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_token_report(path, examples, tokens, source, summary):
    """生成可交互的离线 HTML 报告，让逐 token 概率更容易浏览。"""
    # 将逐 token 记录按样本分组，并转换为便于浏览器展示的数值类型。
    token_groups = defaultdict(list)
    for row in tokens:
        token_groups[row["id"]].append({
            "position": int(row["position"]),
            "token": json.loads(row["token"]),
            "part": row["part"],
            **{
                key: float(row[key])
                for key in (
                    "logp_normal", "logp_gray", "logp_neutral", "logp_priv", "logp_wrong",
                    "delta_vis", "delta_priv", "delta_neutral", "delta_true_vs_wrong",
                )
            },
        })

    # 报告使用相对图片路径，可以直接离线打开而不依赖服务器。
    data = []
    for example in examples:
        image = Path(os.path.relpath(
            source / "images" / (example["id"] + ".png"), path.parent
        )).as_posix()
        data.append({
            "id": example["id"],
            "task": example["task"],
            "gold": example["gold"],
            "answer": example["answer"],
            "response": example["response"],
            "image": image,
            "tokens": token_groups[example["id"]],
        })

    # JSON 中转义 HTML 特殊字符，避免回答文本意外结束 script 标签。
    embedded_data = json.dumps(data, ensure_ascii=False)
    embedded_data = embedded_data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    embedded_summary = json.dumps(summary, ensure_ascii=False)
    page = """<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>逐 token 概率分析</title>
<style>
:root {
  color-scheme: light;
  --ink: #192c35;
  --muted: #637780;
  --line: #dce6e8;
  --paper: #f2f6f5;
  --teal: #087f72;
  --blue: #4263a5;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--paper);
  color: var(--ink);
  font: 15px/1.55 "Segoe UI", "Microsoft YaHei", sans-serif;
}
main { max-width: 1440px; margin: 0 auto; padding: 28px; }
header {
  padding: 28px 32px;
  border-radius: 20px;
  color: white;
  background: linear-gradient(120deg, #153b49, #087f72);
  box-shadow: 0 12px 32px #153b4922;
}
.eyebrow { color: #a6e4d9; font-size: 12px; letter-spacing: .16em; text-transform: uppercase; }
h1 { margin: 5px 0; font-size: clamp(26px, 4vw, 38px); }
header p { margin: 0; color: #d2e5e5; }
.stats { display: grid; grid-template-columns: repeat(4, minmax(130px, 1fr)); gap: 12px; margin: 16px 0 24px; }
.stat, .panel { background: white; border: 1px solid var(--line); border-radius: 16px; }
.stat { padding: 15px 18px; }
.stat span { display: block; color: var(--muted); font-size: 13px; }
.stat strong { font-size: 24px; }
.controls { display: flex; flex-wrap: wrap; align-items: end; gap: 12px; margin: 18px 0; }
label { display: grid; gap: 5px; color: var(--muted); font-size: 13px; }
select { min-width: 220px; padding: 10px 12px; border: 1px solid #c8d7da; border-radius: 9px; background: white; color: var(--ink); font: inherit; }
.check { display: flex; align-items: center; gap: 8px; min-height: 42px; }
.overview { display: grid; grid-template-columns: minmax(220px, 340px) 1fr; gap: 18px; margin-bottom: 18px; }
.panel { padding: 18px; min-width: 0; }
.scene img { display: block; width: 100%; max-height: 300px; object-fit: contain; border-radius: 10px; background: #f7f8f8; }
.scene h2, .response h2 { margin: 0 0 12px; font-size: 18px; }
.answer { display: inline-flex; align-items: center; gap: 7px; margin: 0 0 12px; padding: 5px 10px; border-radius: 999px; background: #e5f4ef; color: #086b5c; font-weight: 700; }
.answer.bad { background: #fff0ed; color: #a33c31; }
.response pre { margin: 0; padding: 16px; min-height: 92px; overflow-wrap: anywhere; white-space: pre-wrap; border-radius: 10px; background: #f3f7f7; color: #25434d; font: 15px/1.7 "Cascadia Code", Consolas, monospace; }
.legend { display: flex; flex-wrap: wrap; gap: 8px 16px; margin-top: 14px; color: var(--muted); font-size: 13px; }
.swatch { display: inline-block; width: 10px; height: 10px; margin-right: 5px; border-radius: 3px; }
.table-panel { padding: 0; overflow: hidden; }
.table-title { padding: 18px 20px 10px; }
.table-title h2 { margin: 0; font-size: 19px; }
.table-title p { margin: 4px 0 0; color: var(--muted); font-size: 13px; }
.scroll { overflow: auto; max-height: 66vh; border-top: 1px solid var(--line); }
table { width: 100%; min-width: 1120px; border-collapse: separate; border-spacing: 0; font-variant-numeric: tabular-nums; font-size: 13px; }
th, td { padding: 9px 11px; border-bottom: 1px solid #e8eeee; text-align: right; white-space: nowrap; }
th { position: sticky; top: 0; z-index: 1; background: #edf4f3; color: #52666d; font-weight: 650; }
th:nth-child(-n+3), td:nth-child(-n+3) { text-align: left; }
td.token { max-width: 230px; overflow: hidden; text-overflow: ellipsis; }
td.token code { color: #173f54; font: 13px "Cascadia Code", Consolas, monospace; }
tr:hover td { background-color: #f5f9f8; }
.chip { display: inline-block; padding: 2px 7px; border-radius: 999px; background: #edf1f2; color: #54656b; font-size: 11px; }
.chip.answer { margin: 0; background: #e4f3ee; color: #087262; }
.chip.observation { background: #e8effb; color: #4263a5; }
.chip.format { background: #f2edf9; color: #7952a0; }
.count { margin-left: auto; color: var(--muted); font-size: 13px; }
.note { margin: 16px 2px 0; color: var(--muted); font-size: 13px; }
@media (max-width: 760px) {
  main { padding: 14px; }
  header { padding: 22px; }
  .stats { grid-template-columns: repeat(2, minmax(120px, 1fr)); }
  .overview { grid-template-columns: 1fr; }
  .scene img { max-height: 240px; }
}
</style>
<main>
  <header>
    <div class="eyebrow">Spatial OPSD · Sequence probe</div>
    <h1>逐 token 概率分析</h1>
    <p>固定同一段模型回答，对比不同图像和提示条件如何改变每个 token 的概率。</p>
  </header>
  <section class="stats">
    <div class="stat"><span>样本数</span><strong id="statExamples">—</strong></div>
    <div class="stat"><span>原图答对</span><strong id="statCorrect">—</strong></div>
    <div class="stat"><span>逐 token 记录</span><strong id="statTokens">—</strong></div>
    <div class="stat"><span>前缀校验最大误差</span><strong id="statError">—</strong></div>
  </section>
  <section class="controls">
    <label>选择样本<select id="sampleSelect"></select></label>
    <label>显示 token 类型<select id="partSelect">
      <option value="">全部</option><option value="observation">解释内容</option>
      <option value="answer">答案</option><option value="format">格式</option>
      <option value="unclassified">未分类</option>
    </select></label>
    <label class="check"><input id="changedOnly" type="checkbox">只看明显变化（差值绝对值 ≥ 0.1 nat）</label>
    <span class="count" id="visibleCount"></span>
  </section>
  <section class="overview">
    <div class="panel scene">
      <h2 id="sceneTitle">样本</h2>
      <img id="sceneImage" alt="当前样本原图">
    </div>
    <div class="panel response">
      <h2>模型生成的回答</h2>
      <div id="answerBadge" class="answer"></div>
      <pre id="responseText"></pre>
      <div class="legend">
        <span><i class="swatch" style="background:#d9f0e7"></i>绿色：差值为正，前项条件更支持该 token</span>
        <span><i class="swatch" style="background:#f8dfda"></i>红色：差值为负，前项条件更不支持该 token</span>
      </div>
    </div>
  </section>
  <section class="panel table-panel">
    <div class="table-title">
      <h2>逐 token 对照</h2>
      <p>log p 是全词表对数概率，越接近 0 越倾向该 token。差值均按列名所示的前项减后项计算，单位为 nat。</p>
    </div>
    <div class="scroll"><table>
      <thead><tr>
        <th>位置</th><th>Token</th><th>片段</th>
        <th>原图<br>log p</th><th>灰图<br>log p</th><th>无关文本<br>log p</th>
        <th>真坐标<br>log p</th><th>错坐标<br>log p</th>
        <th>视觉差<br>原图−灰图</th><th>坐标差<br>真坐标−原图</th>
        <th>文本差<br>无关−原图</th><th>真/错差<br>真坐标−错坐标</th>
      </tr></thead><tbody id="tokenRows"></tbody>
    </table></div>
  </section>
  <p class="note">这些数值是在固定回答前缀下得到的条件概率，不代表模型在各条件下重新生成的答案。灰色或接近零的差异表示该 token 的相对概率变化很小。</p>
</main>
<script>
const samples = __DATA__;
const summary = __SUMMARY__;
const conditions = [
  ["logp_normal", "原图"], ["logp_gray", "灰图"],
  ["logp_neutral", "无关文本"], ["logp_priv", "真坐标"], ["logp_wrong", "错坐标"]
];
const deltas = [
  ["delta_vis", "视觉差"], ["delta_priv", "坐标差"],
  ["delta_neutral", "文本差"], ["delta_true_vs_wrong", "真/错差"]
];
const sampleSelect = document.getElementById("sampleSelect");
const partSelect = document.getElementById("partSelect");
const changedOnly = document.getElementById("changedOnly");
const tokenRows = document.getElementById("tokenRows");

document.getElementById("statExamples").textContent = summary.examples;
document.getElementById("statCorrect").textContent =
  `${summary.correct}/${summary.examples} · ${(100 * summary.correct / summary.examples).toFixed(1)}%`;
document.getElementById("statTokens").textContent = summary.tokens;
document.getElementById("statError").textContent =
  `${Number(summary.max_alignment_error_nat).toFixed(4)} nat`;

samples.forEach((sample, index) => {
  const option = document.createElement("option");
  option.value = index;
  option.textContent = `${sample.id} · ${sample.task.toUpperCase()} · 正确 ${sample.gold} / 预测 ${sample.answer || "未解析"}`;
  sampleSelect.appendChild(option);
});

function formatNumber(value) {
  return Number(value).toFixed(3);
}

function addCell(row, text, className) {
  const cell = document.createElement("td");
  if (className) cell.className = className;
  cell.textContent = text;
  row.appendChild(cell);
  return cell;
}

function renderSample() {
  const sample = samples[Number(sampleSelect.value) || 0];
  document.getElementById("sceneTitle").textContent = `${sample.id} · ${sample.task.toUpperCase()}`;
  document.getElementById("sceneImage").src = sample.image;
  document.getElementById("responseText").textContent = sample.response;
  const badge = document.getElementById("answerBadge");
  const correct = sample.answer === sample.gold;
  badge.className = `answer${correct ? "" : " bad"}`;
  badge.textContent = `正确答案 ${sample.gold}　·　模型回答 ${sample.answer || "未解析"}　·　${correct ? "答对" : "答错"}`;
  tokenRows.replaceChildren();
  let visible = 0;

  sample.tokens.forEach(token => {
    const change = Math.max(
      Math.abs(token.delta_vis), Math.abs(token.delta_priv),
      Math.abs(token.delta_neutral), Math.abs(token.delta_true_vs_wrong)
    );
    if (partSelect.value && token.part !== partSelect.value) return;
    if (changedOnly.checked && change < 0.1) return;

    const row = document.createElement("tr");
    addCell(row, token.position, "");
    const tokenCell = addCell(row, "", "token");
    const tokenCode = document.createElement("code");
    tokenCode.textContent = JSON.stringify(token.token);
    tokenCell.appendChild(tokenCode);
    const partCell = document.createElement("td");
    const chip = document.createElement("span");
    chip.className = `chip ${token.part}`;
    chip.textContent = ({observation: "解释", answer: "答案", format: "格式", unclassified: "未分类"})[token.part] || token.part;
    partCell.appendChild(chip);
    row.appendChild(partCell);

    conditions.forEach(([key]) => addCell(row, formatNumber(token[key]), ""));
    deltas.forEach(([key, label]) => {
      const cell = addCell(row, formatNumber(token[key]), "");
      const magnitude = Math.min(Math.abs(token[key]) / 3, 1);
      const alpha = 0.06 + magnitude * 0.28;
      const color = token[key] >= 0 ? `25, 145, 105, ${alpha}` : `211, 83, 73, ${alpha}`;
      cell.style.backgroundColor = `rgba(${color})`;
      cell.title = `${label}: ${token[key] >= 0 ? "+" : ""}${token[key].toFixed(5)} nat`;
    });
    tokenRows.appendChild(row);
    visible += 1;
  });
  document.getElementById("visibleCount").textContent =
    `显示 ${visible} / ${sample.tokens.length} 个 token`;
}

sampleSelect.addEventListener("change", renderSample);
partSelect.addEventListener("change", renderSample);
changedOnly.addEventListener("change", renderSample);
renderSample();
</script>
</html>
"""
    page = page.replace("__DATA__", embedded_data).replace("__SUMMARY__", embedded_summary)
    path.write_text(page, encoding="utf-8")


def main():
    """解析参数、加载模型、运行各条件评分并保存结果文件。"""
    parser = argparse.ArgumentParser()
    # split 指定数据集；每个任务选多少对；生成回答的最大长度。
    parser.add_argument("--split", choices=("baseline", "holdout"), default="baseline")
    parser.add_argument("--pairs-per-task", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    # 可覆盖本地模型路径和输出目录。
    parser.add_argument("--model", type=Path, default=Path("D:/models/Qwen3-VL-2B-Instruct"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    # 非正的样本数或生成长度没有有效含义，交由 argparse 输出用法错误。
    if args.pairs_per_task < 1 or args.max_new_tokens < 1:
        parser.error("Pair count and generation limit must be positive")
    source, examples = load_examples(args.split, args.pairs_per_task)
    # 默认输出目录带时间戳；若目录已存在，稍后会拒绝覆盖。
    out = (args.out or ROOT / "runs" / time.strftime("sequence-%Y%m%d-%H%M%S")).resolve()
    if out.exists():
        parser.error(f"Output directory already exists: {out}")

    # 延迟导入大型依赖，参数校验和数据读取不需要先加载 PyTorch/Transformers。
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    # 仅使用本地模型文件；strict=True 会在路径错误时明确失败。
    path = args.model.resolve(strict=True)
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    tokenizer = processor.tokenizer
    # 优先使用 GPU 支持的 bfloat16，否则采用 float16 降低显存占用。
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"Loading {path.name} for {len(examples)} examples", flush=True)
    # 将模型放到第 0 号 GPU，使用 SDPA 注意力实现并切换到评估模式。
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=dtype, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()

    # tokens 保存逐 token 统计；sequences 保存逐题结果；raw 保存完整提示和 token ID。
    tokens, sequences, raw = [], [], []
    alignment_max = 0.0
    start = time.perf_counter()
    # 所有样本复用同一张灰图。
    with Image.open(source / "images" / "gray.png") as image:
        gray = image.convert("RGB")
    # 推理阶段关闭梯度，节省显存和计算。
    with torch.inference_mode():
        for number, item in enumerate(examples, start=1):
            # 按当前 tokenizer 生成不同提示，并把答案格式改为短解释 + ANSWER 行。
            prompts = make_prompts(item, lambda text: len(tokenizer.encode(text, add_special_tokens=False)))
            texts = {name: prompts[name].removesuffix(OPTION_ONLY) + SHORT_RESPONSE for name in CONDITIONS}
            # 只在原图和 normal 提示上生成一次回答，其他条件重评分同一序列。
            with Image.open(source / "images" / f"{item['id']}.png") as image:
                original = image.convert("RGB")
            original_inputs = build_inputs(processor, model.device, original, texts["normal"])
            response_ids, ended = generate_response(model, original_inputs, args.max_new_tokens)
            response_tokens = response_ids[0].tolist()
            # 解码回答，提取答案字母，并标注解释/答案 token。
            response, answer, roles = response_spans(tokenizer, response_tokens)
            scores, lengths = {}, {}
            for name in CONDITIONS:
                # normal 直接复用原输入；其他条件使用同一原图或灰图和对应文本。
                inputs = original_inputs if name == "normal" else build_inputs(
                    processor, model.device, gray if name == "gray" else original, texts[name]
                )
                lengths[name] = inputs["input_ids"].shape[1]
                # 对所有条件评分同一组 response_ids，确保比较的是 token 概率而非不同回答。
                scores[name] = score_response(model, inputs, response_ids)
                # 首个样本额外用逐前缀方法校验 normal 和 priv 条件的批量评分。
                if number == 1 and name in ("normal", "priv"):
                    alignment_max = max(alignment_max, check_alignment(model, inputs, response_ids, scores[name]))
            # 确认图像替换不改变文本长度，且坐标/中性文本变体长度匹配。
            if lengths["normal"] != lengths["gray"] or len({lengths[k] for k in ("neutral", "priv", "wrong")}) != 1:
                raise ValueError(f"Prompt lengths not controlled for {item['id']}: {lengths}")
            for index, token_id in enumerate(response_tokens):
                # 收集当前位置在不同输入条件下的对数概率及条件间差值。
                logp = {name: scores[name][index] for name in CONDITIONS}
                tokens.append(dict(
                    id=item["id"], task=item["task"], position=index, token_id=token_id,
                    token=json.dumps(tokenizer.decode([token_id], clean_up_tokenization_spaces=False), ensure_ascii=False),
                    part=roles[index], **{f"logp_{name}": value for name, value in logp.items()},
                    delta_vis=logp["normal"]-logp["gray"], delta_priv=logp["priv"]-logp["normal"],
                    delta_neutral=logp["neutral"]-logp["normal"], delta_true_vs_wrong=logp["priv"]-logp["wrong"],
                ))
            # 逐题结果用于准确率等汇总；raw 额外保留生成 token 和完整提示。
            result = dict(id=item["id"], pair=item["pair"], task=item["task"], gold=item["gold"],
                          answer=answer, ended_with_eos=ended, token_count=len(response_tokens), response=response)
            sequences.append(result)
            raw.append(dict(result, response_ids=response_tokens, prompts=texts, prompt_lengths=lengths))
            print(f"{number}/{len(examples)} {item['id']} gold={item['gold']} answer={answer} tokens={len(response_tokens)}",
                  flush=True)

    # 若独立前缀评分与批量评分误差过大，停止并报告实现/模型对齐问题。
    if alignment_max > 0.15:
        raise ValueError(f"Sequence scores disagreed with standalone prefixes by {alignment_max:.3f} nat")
    # 输出目录需不存在，避免覆盖已有结果。
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "tokens.csv", tokens)
    write_csv(out / "examples.csv", sequences)
    dump(out / "responses.json", raw)
    # 记录运行配置、准确率、资源占用、代码哈希和评分对齐误差。
    summary = dict(
        split=args.split, pairs_per_task=args.pairs_per_task, model=path.name, dtype=str(dtype),
        gpu=torch.cuda.get_device_name(), examples=len(sequences), tokens=len(tokens),
        correct=sum(row["answer"] == row["gold"] for row in sequences),
        unparsed=sum(row["answer"] is None for row in sequences),
        reached_token_limit=sum(not row["ended_with_eos"] for row in sequences),
        max_alignment_error_nat=alignment_max, max_new_tokens=args.max_new_tokens,
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        seconds=time.perf_counter()-start,
        source_hashes={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                       for name in ("sequence_probe.py", "probe.py", "scenes.py")},
    )
    # 分别统计解释文本 token 与最终答案 token 的条件概率变化。
    for role in ("observation", "answer"):
        group = [row for row in tokens if row["part"] == role]
        summary[role] = dict(
            tokens=len(group),
            mean_abs_delta_vis=statistics.mean(abs(row["delta_vis"]) for row in group) if group else None,
            mean_abs_delta_priv=statistics.mean(abs(row["delta_priv"]) for row in group) if group else None,
            mean_delta_true_vs_wrong=statistics.mean(row["delta_true_vs_wrong"] for row in group) if group else None,
        )
    dump(out / "summary.json", summary)
    # 输出逐 token 可视化讲解及汇总指标。
    write_walkthrough(out / "walkthrough.md", sequences, tokens, source, alignment_max)
    write_token_report(out / "tokens.html", sequences, tokens, source, summary)
    print(f"{len(sequences)} responses, {len(tokens)} token scores per condition")
    print(f"Alignment max error: {alignment_max:.4f} nat")
    print(out / "walkthrough.md")
    print(out / "tokens.html")


if __name__ == "__main__":
    # 仅作为脚本直接运行时启动主流程；作为模块导入时不自动执行。
    main()
