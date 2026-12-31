"""Render the exact test grids from local input files. No photos are included in the portfolio."""
from phase9_data import grid_items
from phase9_report import TRAIN,OUT,read,require


def render_eval():
    plan = read(TRAIN/"plan.json")
    source = read(TRAIN/"split.json")
    dest = OUT/"grids"
    dest.mkdir(parents=True,exist_ok=True)
    expected = {x["id"]:x["image_sha256"] for x in source["eval"]}
    for row,img in grid_items(plan["eval_seed"],plan["eval_pairs"],exclude=set(source["glyphs"]["pilot"]),selected=set()):
        if row["task"]=="route":
            key = "eval-"+row["id"]
            require(expected.pop(key)==row["image_sha256"],key)
            img.save(dest/(key+".png"))
    require(not expected,"Missing evaluation grids")
    print("Verified and saved",len(source["eval"]),"test grids")


if __name__=="__main__":
    render_eval()
