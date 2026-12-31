"""Audit the two shipped runs without a GPU."""
import csv, json, hashlib
from pathlib import Path
from PIL import Image
from run import ROOT, clean_scene
from scenes import samples, render, MODES, prompt
from report import summarize

def check():
    seen=set()
    for run in ["baseline","holdout"]:
        folder=ROOT/"runs"/run
        meta=json.loads((folder/"run.json").read_text())
        for src,digest in meta["sources"].items():
            f=folder/"run_snapshot.py" if run=="baseline" and src=="run.py" else ROOT/src
            assert hashlib.sha256(f.read_bytes()).hexdigest()==digest
        focus=meta.get("focus",False)
        data=list(samples(meta["pairs_per_task"]*(2 if focus else 1),meta["seed"]))
        if focus:
            data=[s for s in data if s["level"]=="hard"]
        assert json.loads(json.dumps(data))==json.loads((folder/"samples.json").read_text())
        index={s["id"]:s for s in data}
        for s in data:
            b=render(s).tobytes()
            assert b not in seen
            seen.add(b)
            with Image.open(folder/"images"/(s["id"]+".png")) as im:
                assert im.tobytes()==b
            if focus:
                with Image.open(folder/"images"/(s["id"]+"-clean.png")) as im:
                    assert im.tobytes()==render(clean_scene(s)).tobytes()
        with (folder/"predictions.csv").open(encoding="utf-8-sig",newline="") as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==meta["rows"]==len(data)*(len(MODES)+int(focus))
        for r in rows:
            s=index[r["id"]]
            t,choices=prompt(s,"normal" if r["mode"]=="clean" else r["mode"])
            assert r["prompt"]==t and s["gold"]==r["gold"]
            assert r["pred"]==max(choices,key=lambda c:float(r["p_"+c]))
            assert abs(sum(float(r["p_"+c]) for c in choices)-1)<1e-5
            assert int(r["correct"])==(r["expected"]==r["pred"])
        assert summarize(rows)==json.loads((folder/"metrics.json").read_text())["all"]
        print(run,len(data),"images,",len(rows),"records verified")
if __name__=="__main__":
    check()
