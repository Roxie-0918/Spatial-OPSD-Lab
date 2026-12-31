"""COCO128 exploratory object query, two different classes per original image."""
from phase915_design import R,LAB,SEEDS,read,sha,require
ROOT=R/"phase919-coco"
MODELS=["base"]+[arm+"-"+s for arm in ("matched","swapped") for s in SEEDS]


def protocol():
    return dict(models=MODELS,split=sha(ROOT/"manifest.json"),teacher="frozen base on annotated crop, matched vs swapped",
                student="full image with normalized box query",epochs=2,batch=4,lr=1e-4,clip=1.,decay=0,
                metric="both answers correct per held-out image, normalized exact with Phase 9 aliases, greedy EOS <= 10",
                scope="exploratory COCO128 previously used, no claim of unseen dataset",
                code={k:sha(LAB/k) for k in ["phase919_run.py","phase919_report.py","phase919_design.py",
                      "phase916_run.py","phase914_run.py","phase98_cache.py","phase97_probe.py","phase9_data.py"]})
