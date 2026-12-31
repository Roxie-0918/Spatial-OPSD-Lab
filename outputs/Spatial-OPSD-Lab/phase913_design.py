"""Exploratory repair of truncation. Preserve the original prompts and final-answer scoring."""
import re
from phase912_design import ROOT as PREV,KEYS,paths,parse,read,require,sha,plan as previous,endpoint
from phase911_design import LAB,R
ROOT=R/"phase913-01"
MODES=("long","prefill")
SPEC=dict(long=512,prefill=12,prefix="Final row,column: ",short=12,vision_batch=10,
          rule="require EOS, score strict whole response and separate terminal-line coordinate; never scan reasoning",
          objective="measure output contract failures separately from text planning and predicted crop reading")


def terminal(raw,ended):
    if not ended or not raw.strip():
        return None
    last=raw.strip().splitlines()[-1].strip()
    last=re.sub(r"[\x60*$]","",last).strip()
    last=re.sub(r"^(?:the\s+)?(?:final\s+)?(?:answer|position|coordinates?|row,column)(?:\s+is)?\s*[:=]?\s*","",last,flags=re.I)
    last=last.rstrip(". ").strip()
    if last.startswith("\\boxed{") and last.endswith("}"):
        last=last[7:-1].strip()
    if last.startswith("(") and last.endswith(")"):
        last=last[1:-1]
    return parse(last)


def plan():
    p=previous()
    require(p==read(PREV/"protocol.json"),"9.12 drift")
    return dict(spec=SPEC,weights=p["weights"],prior=sha(PREV/"protocol.json"),
                code={f:sha(LAB/f) for f in ("phase913_design.py","phase913_run.py")})
