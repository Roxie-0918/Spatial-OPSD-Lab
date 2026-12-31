"""Predefined training rule, shared with the offline verifier."""
from math import isfinite
from phase9_report import require,SEEDS,R

ARMS=("uniform","entropy","vis","spatial")
ROOT=R/"phase98-01"
SPEC=dict(seeds=list(SEEDS),arms=list(ARMS),steps=60,batch=4,pairs=120,
          order="two adjacent source pairs per batch, shuffle 60 batches by seed",
          response="current student unrestricted greedy first token only; full vocabulary reverse KL at that position",
          teacher="frozen base, full original board with derived row and column",
          weights="within-update ascending midrank, 0.5 to 1.5, detached, uniform if tied",
          primary="spatial minus uniform, both orders correct on original test image",
          secondary="target following and incorrect same-row following; entropy and vis controls",
          test_views=["original","target","row"],selection="last only",bootstrap=5000,bootstrap_seed=9819)


def weights(scores):
    n=len(scores)
    require(n>=2 and all(isfinite(v) for v in scores),"Invalid scores")
    return [1+sum((v>u)-(v<u) for u in scores)/(2*(n-1)) for v in scores]
