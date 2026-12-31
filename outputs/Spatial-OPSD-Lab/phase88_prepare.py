"""Build a new evaluation only after freezing calibration. No model predictions used."""
import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import h5py
from expand_nyu import prepare
from nyu_rgbd_pilot import measure_objects, read_matlab_strings, write_example
from phase87_lock import LAB, OUT, read, require, sha, verify

ROOT = LAB/"runs/nyu-88"


def challenge(source, used, root):
    # In each pair, the exact same question must require different answers.
    groups = defaultdict(dict)
    with h5py.File(source, "r") as f:
        names = [s.lower() for s in read_matlab_strings(f,"names")]
        scenes = read_matlab_strings(f,"scenes")
        for i,scene in enumerate(scenes):
            if not scene or scene in used:
                continue
            objs = measure_objects(f["labels"][i].T,f["instances"][i].T,f["rawDepths"][i].T,names)
            for near,far in combinations(sorted(objs,key=lambda x:x["depth_m"]),2):
                if far["q25_m"]-near["q75_m"]<.20 or far["depth_m"]-near["depth_m"]<.35:
                    continue
                a,b = near["name"],far["name"]
                groups[a,b].setdefault(scene,(i,scene,(near,far)))
        candidates = []
        for (a,b),first in groups.items():
            if a<b and (b,a) in groups:
                second = groups[b,a]
                for x in first.values():
                    for y in second.values():
                        if x[1]!=y[1]:
                            candidates.append((len(first)*len(second),a,b,x[0],y[0],x,y))
        matches = []
        for *_,x,y in sorted(candidates,key=lambda z:z[:5]):
            if {x[1],y[1]} & used:
                continue
            used.update([x[1],y[1]])
            matches.append((x,y))
        records = []
        with (root/"contrast.jsonl").open("x",encoding="utf-8") as out:
            for j,pair in enumerate(matches):
                for gold,(frame,scene,objects) in zip("AB",pair):
                    row,r = write_example(f,frame,scene,"contrast",objects,gold,root)
                    out.write(json.dumps(row)+"\n")
                    r["pair"] = f"pair-{j+1:02d}"
                    records.append(r)
    return records


def main(source):
    cfg = verify()["fresh"]
    used = {r["scene"] for sub in cfg["exclude"] for r in read(LAB/"runs"/sub/"manifest.json")["examples"]}
    require(len(used)==176 and not ROOT.exists(),"Need 176 prior scenes and a fresh directory")
    args = argparse.Namespace(seed=cfg["seed"],train=0,eval=cfg["n"],source=source,output=ROOT)
    try:
        prepare(args,used)
    except ValueError as e:
        if not str(e).startswith("Only found "):
            raise
        args.eval = int(str(e).split()[2])//2*2
        require(args.eval>0,"No new scenes")
        prepare(args,used)
    meta = read(ROOT/"manifest.json")
    used.update(r["scene"] for r in meta["examples"])
    require(len(used)==176+args.eval,"Overlapping scenes")
    extras = challenge(source,used,ROOT)
    meta["examples"].extend(extras)
    for r in meta["examples"]:
        r["image_sha256"] = sha(ROOT/r["image"])
    old_hashes = {sha(p) for name in cfg["exclude"] for p in (LAB/"runs"/name/"images").glob("*.png")}
    fresh_hashes = {r["image_sha256"] for r in meta["examples"]}
    require(not old_hashes & fresh_hashes and len(fresh_hashes)==len(meta["examples"]), "Repeated images")
    meta.update(excluded=176, lock_sha256=sha(OUT/"lock.json"), fresh=args.eval,
                contrast=len(extras), prepare_sha256=sha(Path(__file__)))
    (ROOT/"manifest.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print("New NYU scenes:",args.eval,"additional contrast pairs:",len(extras)//2)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,default=Path.home()/"Downloads/nyu_depth_v2_labeled.mat")
    main(ap.parse_args().source)
