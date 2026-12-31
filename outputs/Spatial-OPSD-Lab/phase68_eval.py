"""Run the same RGB, swap and gray evaluation as Phase 6.7."""
import argparse
from pathlib import Path
from phase67_eval import evaluate
from phase68_train import METHODS


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    evaluate(parser.parse_args().out.resolve(),METHODS)
