"""Repeat the fixed training and evaluation. Change only LoRA initialization and example order seeds."""
import argparse
from phase9_route import PLAN, run, LAB, sha, require


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("seed",type=int,choices=[916,917])
    args = ap.parse_args()
    PLAN["seed"] = args.seed
    dest = LAB/"runs"/f"phase9-route-{args.seed}"
    run(dest,False)
    require(sha(dest/"split.json")==sha(LAB/"runs/phase9-route-01/split.json"),"Unexpected split change")
