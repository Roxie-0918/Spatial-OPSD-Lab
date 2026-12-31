"""Read historical assets without executing the external experiment copy."""
import os
import time
from itertools import groupby
from pathlib import Path
import torch
import phase95_data
from phase915_design import (REPLAY, DEV, OLD, KEYS, LAB, folder, read, sha, require, layouts,
                             used, prior_glyphs, protocol, tasks, positions, source, question)
from phase914_design import SPEC
from phase914_run import generate, crop, setup, select, lock, done, record, image_sha, render

ASSETS = Path(os.environ.get("SPATIAL_ASSETS", LAB.parents[2]))
WORK = Path(os.environ.get("SPATIAL_WORK", ASSETS/"work"))
WEIGHTS = Path(os.environ.get("SPATIAL_WEIGHTS", ASSETS/"outputs"/LAB.name))


def pool(seed, exclude):
    previous = phase95_data.WORK
    try:
        phase95_data.WORK = WORK
        return phase95_data.pool(True, seed, exclude)
    finally:
        phase95_data.WORK = previous


def prepare(root):
    replay = root==REPLAY
    root.mkdir(exist_ok=True)
    old = read(OLD/"manifest.json")
    draw, keys = pool(SPEC["seed"], prior_glyphs()) if replay else pool(91504, used())
    images, boards = {}, []
    for i, b in enumerate(old["boards"] if replay else layouts()):
        tiles = [draw(int(d)) for d in b["digits"]]
        views = [render(5, tiles)]
        for j, field in [(b["target"],"new")] + ([] if replay else [(24-b["target"],"control")]):
            changed = tiles.copy()
            changed[j] = draw(int(b[field]))
            views.append(render(5, changed))
        boards.append(dict(b, images=list(map(image_sha, views)),
                           crops=[[image_sha(crop(im,j)) for j in range(25)] for im in views]))
        for v, im in enumerate(views):
            images[i,v] = im
    manifest = dict(boards=boards, glyphs=keys)
    if replay:
        require(manifest==old, "Historical image or crop drift")
    else:
        require(len(set(keys))==48*27 and not used().intersection(keys), "Glyph leakage")
        lock(root/"manifest.json",manifest)
    lock(root/"protocol.json",protocol(root))
    return boards, images


def adapter(a, key):
    if key=="base":
        return select(a,key)
    f = folder(key)
    external = WEIGHTS/"runs"/f.parent.name/key
    require(sha(external/"adapter.safetensors")==read(f/"train.json")["adapter"],key)
    return select(a,key,external)


@torch.inference_mode()
def run():
    panels = {r:prepare(r) for r in (REPLAY, DEV)}
    jobs = [(REPLAY,"base"),(DEV,"base")]+[(REPLAY,k) for k in protocol(REPLAY)["models"][1:]]
    m = None
    for root,k in jobs:
        spec = protocol(root)
        w = spec["weights"][k]
        if done(root,k,w):
            continue
        if m is None:
            m,p,a = setup()
        require(adapter(a,k)==w,k)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        boards, images = panels[root]
        replay = root==REPLAY
        reuse = replay and k in KEYS
        print(root.name,k,"starting",flush=True)
        answers = [] if reuse else generate(m,p,[(f"plan-{i}",None,question(b["moves"]))
                        for i,b in enumerate(boards)],spec["planner"])
        pos = positions(source(k) if reuse else answers,len(boards))
        for mode, group in groupby(tasks(boards,pos,replay,reuse),key=lambda t:t[0]):
            batch = []
            for _,i,v,j,q in group:
                im = images[i,v]
                if mode in ("tile","planned","wrong"):
                    im = crop(im,j)
                batch.append((f"{mode}-{i}-{v}",im,q))
            print(mode,len(batch),round(time.monotonic()-start,1),flush=True)
            answers.extend(generate(m,p,batch,spec.get(mode,spec["read"])))
        record(root,k,w,answers,start)


if __name__=="__main__":
    run()
