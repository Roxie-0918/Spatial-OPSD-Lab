"""Same image, new wording and gray controls. Never used for optimization."""
import argparse
from pathlib import Path

import torch
from PIL import Image

from phase61_probe import DATA
from phase63_one import distribution
from phase63_report import read
from phase65_train import fingerprint
from train_nyu_opsd import (adapter_parameters, attach_adapters, build_inputs, load_base,
                            generate_response, reload_adapter, set_adapter_mode, save_json)

QUESTION = "Which of these two objects is nearer to the camera? Compare their typical visible surface depths."


@torch.no_grad()
def measure(root):
    cfg = read(root/"single/config.json")
    torch.manual_seed(cfg["seed"])
    model,proc = load_base(Path(cfg["model"]))
    adapters = attach_adapters(model, **cfg["lora"])
    if fingerprint(adapter_parameters(adapters)) != cfg["initial_sha256"]:
        raise ValueError("Initialization mismatch")
    rgb = Image.open(DATA/cfg["image"]).convert("RGB")
    gray = Image.new("RGB",rgb.size,(128,128,128))
    inputs = {}
    for mode,key in (("original","student"),("swapped","student_swap")):
        text = cfg["prompts"][key]
        if "Kinect" in text:
            raise ValueError("Student input contains depth data")
        new = QUESTION+"\n"+text.split("\n",1)[1]
        inputs[mode] = {cond:build_inputs(proc,model.device,image,prompt)
                        for cond,image,prompt in (("rgb",rgb,text),("reworded",rgb,new),("gray",gray,text))}
    results = {}
    for arm in ("base","single","swapped","paired","long"):
        if arm!="base":
            reload_adapter(adapters,root/arm/"adapter.safetensors")
        set_adapter_mode(adapters,arm!="base")
        results[arm] = {}
        for mode,views in inputs.items():
            answers = {}
            for cond,inp in views.items():
                logits = distribution(model,inp)
                response,eos = generate_response(model,dict(inp),12)
                if response[0,0].item()!=logits.argmax().item():
                    raise ValueError("Inconsistent answer")
                answers[cond] = dict(raw=proc.tokenizer.decode(response[0],skip_special_tokens=True),
                                     ended=eos,p_A=logits[cfg["ids"]].softmax(-1)[0].item())
            results[arm][mode] = answers
        print(arm,[[views[c]["raw"] for views in results[arm].values()] for c in ("rgb","reworded","gray")])
    save_json(root/"transfer.json",dict(question=QUESTION,answers=results))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    measure(parser.parse_args().root.resolve())
