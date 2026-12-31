"""Only after all final checkpoints are present: test on the untouched 80 boards."""
from phase96_eval import panels,setup,select,evaluate,sha,read,require
from phase98_design import ROOT,SPEC,SEEDS,ARMS


def run():
    spec=read(ROOT/"protocol.json")
    require(spec["spec"]==SPEC and all(sha(ROOT.parents[1]/f)==h for f,h in spec["scripts"].items()),"Protocol")
    models=[a+"-"+s for s in SEEDS for a in ARMS]
    for key in models:
        meta=read(ROOT/key/"train.json")
        require(meta["protocol"]==sha(ROOT/"protocol.json") and meta["adapter"]==sha(ROOT/key/"adapter.safetensors")
                and meta["steps"]==sha(ROOT/key/"steps.json"),key)
    jobs=[q for q in panels()["test"] if q[2] in SPEC["test_views"]]
    m,p,a=setup()
    for key in ["base"]+models:
        w=select(a,key,ROOT/key)
        evaluate(ROOT,key,w,m,p,jobs)


if __name__=="__main__":
    run()
