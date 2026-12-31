"""Train matched reliability-gated and high-KL subsets, without manifest answers."""
import argparse
from pathlib import Path

import torch
import transformers
from phase65_train import (BATCH, LIMIT, LORA, LR, SEED, adapter_parameters, attach_adapters,
                           digest, fingerprint, load_base, read_split, save_json, train)
from phase67_gate import ARMS, BASE, DATA, freeze, read


def main(out):
    plan=freeze()
    samples=read_split("train",DATA)
    by_id={Path(r["images"][0]).stem:r for r in samples}
    if len(samples)!=128 or any(r["label"] for r in samples):
        raise ValueError("Expected blank labels")
    cfg=read(BASE/"config.json")
    for key,val in dict(lora=LORA,lr=LR,seed=SEED,max_new_tokens=LIMIT,scenes_per_step=BATCH,
                        torch=torch.__version__,transformers=transformers.__version__).items():
        if cfg[key]!=val:
            raise ValueError(f"Reference mismatch: {key}")
    out.mkdir(parents=True,exist_ok=False)
    save_json(out/"selection.json",plan)
    print("Pool sizes",*[len(plan["groups"][a]) for a in ARMS],flush=True)
    torch.manual_seed(SEED)
    model,proc=load_base(Path(cfg["model"]))
    adapters=attach_adapters(model,**LORA)
    params=adapter_parameters(adapters)
    if {id(p) for p in params.values()}!={id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError("Unexpected training tensors")
    initial={k:p.detach().clone() for k,p in params.items()}
    for arm in ARMS:
        torch.manual_seed(SEED)
        with torch.no_grad():
            for k,p in params.items():
                p.copy_(initial[k])
        if fingerprint(params)!=cfg["initial_sha256"]:
            raise ValueError("Mismatched initialization")
        batch=[by_id[k] for k in plan["schedule"][arm]]
        config={k:v for k,v in cfg.items() if k not in ("epochs","prior_final","shuffle")}
        config.update(policy=arm,updates=32,unique_scenes=len(plan["groups"][arm]),
                      gpu=torch.cuda.get_device_name(),selection_sha256=digest(out/"selection.json"),
                      script_sha256=digest(Path(__file__)),trainer_sha256=digest(Path(__file__).with_name("phase65_train.py")))
        print("Training",arm,flush=True)
        train(out/arm,"letter",model,proc,adapters,params,batch,config)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    main(parser.parse_args().out.resolve())
