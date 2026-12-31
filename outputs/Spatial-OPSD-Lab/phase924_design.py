"""Location delivery controls on the centered 5x5 split of Phase 9.21."""
from phase916_design import ROOT as TRAIN,SEEDS,read,sha,require,locate,question,endpoint
from phase915_design import LAB
ROOT=TRAIN.parent/"phase924-channel"
SOURCE=TRAIN.parent/"phase921-size"
PILOT=TRAIN.parent/"phase923-prefix"
WARM=TRAIN.parent/"phase920-dev"
MODES=["user","route_user","compact","sentence","original"]
MODELS=["base","warm","coordinate","fixed","aligned"]


def strings(b,mode):
    j=endpoint(5,b["path"])
    row,col=j//5+1,j%5+1
    route=question(b["path"]).split(" What is the final")[0]
    ask=" What digit is in the final cell?"
    if mode=="user":
        return locate(j),""
    if mode=="route_user":
        return route+" "+locate(j),""
    if mode=="compact":
        return route+ask,f"{row},{col},"
    if mode=="sentence":
        return route+ask,f"The final cell is at row {row}, column {col}. The handwritten digit in that cell is "
    require(mode=="original",mode)
    return route+" Read the handwritten digit in the final cell. Reply only with row,column,digit, three single digits separated by commas, no spaces.",f"{row},{col},"


def spec():
    return dict(models=MODELS,modes=MODES,source=sha(SOURCE/"manifest.json"),pilot=sha(PILOT/"checks.json"),
        warm=sha(WARM/"checks.json"),code={k:sha(LAB/k) for k in ["phase924_design.py","phase924_run.py","phase921_run.py"]},
        primary="base route_user versus original; all conditions have the exact target location",
        metric="greedy next token; paired original and target digit replacement; also require control success",
        scope="exploratory 64 reused Phase 9.21 groups; whole image only; oracle positions supplied; no student updates")
