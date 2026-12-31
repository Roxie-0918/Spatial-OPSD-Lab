"""Add 96 NYU training scenes and 32 disjoint development scenes to the pilot."""
import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/"Spatial-OPSD-Native"))
from nyu_rgbd_pilot import prepare


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def make(source, out):
    original = ROOT/"runs/nyu-pilot"
    old = read(original/"manifest.json")["examples"]
    excluded = {r["scene"] for r in old}
    if len(excluded)!=48 or out.exists():
        raise ValueError("Expected 48 pilot scenes and a new destination")
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        d = Path(tmp)/"data"
        prepare(argparse.Namespace(source=source,output=d,train=96,eval=32,seed=43), excluded)
        manifest = read(d/"manifest.json")
        new = manifest["examples"]
        if excluded & {r["scene"] for r in new}:
            raise ValueError("New scenes overlap pilot")
        for r in new:
            if r["split"]=="eval":
                r["split"]="dev"
        (d/"eval.jsonl").rename(d/"dev.jsonl")
        train = [r for r in old if r["split"]=="train"]
        for r in train:
            shutil.copyfile(original/r["image"],d/r["image"])
        (d/"train.jsonl").write_bytes((original/"train.jsonl").read_bytes()+(d/"train.jsonl").read_bytes())
        records=train+new
        if len({r["scene"] for r in records})!=160:
            raise ValueError("Duplicate scenes")
        hashes = {hashlib.sha256((d/r["image"]).read_bytes()).hexdigest() for r in records}
        if len(hashes)!=160:
            raise ValueError("Duplicate images")
        for split,n in (("train",128),("dev",32)):
            group = [r for r in records if r["split"]==split]
            rows = [json.loads(s) for s in (d/(split+".jsonl")).read_text(encoding="utf-8").splitlines()]
            counts = Counter(r["answer"] for r in group)
            if counts!={"A":n//2,"B":n//2}:
                raise ValueError("Unbalanced split")
            for r,x in zip(group,rows,strict=True):
                a,b = r["options"]
                gold = "A" if a["depth_m"] < b["depth_m"] else "B"
                if x["images"]!=[r["image"]] or x["label"] or gold!=r["answer"]:
                    raise ValueError("Inconsistent metadata")
            print(split,counts)
        manifest.update(examples=records, original_train=32, original_seed=42,
                        excluded_for_new_examples=sorted(excluded), new_train=96, dev=32)
        (d/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
        d.rename(out)
    print(out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path.home()/"Downloads/nyu_depth_v2_labeled.mat")
    parser.add_argument("--out",type=Path,default=ROOT/"runs/nyu-128")
    args=parser.parse_args()
    make(args.source,args.out.resolve())
