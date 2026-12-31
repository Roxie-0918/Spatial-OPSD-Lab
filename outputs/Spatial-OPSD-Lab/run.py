"""Offline Qwen3-VL probe. No fine-tuning, no uploads."""
import argparse, csv, hashlib, json, os, sys, time 
from pathlib import Path
from scenes import SEED, MODES, samples, render, prompt
ROOT=Path(__file__).resolve().parent #__file__：run.py的路径，.resolve()：返回绝对路径，.parent：返回父目录，root是run.py所在的目录
os.environ["HF_HUB_OFFLINE"]="1" #强制Hugging Face 相关库只使用本地缓存，不联网下载
os.environ["HF_HUB_DISABLE_TELEMETRY"]="1" #禁用 Hugging Face 的遥测功能，防止收集使用数据
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"]="1" #禁用 Hugging Face 的进度条显示，避免在终端输出过多信息
os.environ.setdefault("HF_HOME",str(ROOT/".cache")) #设置 Hugging Face 的缓存目录为 run.py 所在目录下的 .cache 文件夹，setdefault：如果环境变量 HF_HOME 已经存在，则不修改，否则设置为指定路径

#dump函数将Python对象obj序列化为JSON格式，并写入指定路径path的文件中，使用UTF-8编码，缩进为2个空格，并确保非ASCII字符不被转义。
def dump(path, obj): #path:文件路径，obj:要写入的Python对象
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf-8") #indent=2：让内容缩进两格；ensure_ascii=False：让中文直接保存为中文

#clean_scene函数用于清理场景数据，只留下任务相关的方块。对于距离任务，保留3个中心对象；对于其他任务，保留2个中心对象。返回一个新的字典，其中包含原始场景数据和更新后的中心对象。
def clean_scene(s):
    # The generator appends exactly three distractors after the relevant objects.
    n=3 if s["task"]=="distance" else 2 #距离任务保留前三个方块：目标、参照物、锚点，左右或上下任务保留前两个方块
    return dict(s,centers=dict(list(s["centers"].items())[:n])) #创建并返回一个新的字典场景

#main函数是程序的入口点，负责解析命令行参数、生成数据集、渲染图像、加载模型、进行推理并保存结果。它包括以下主要步骤：
#定义main函数，并创建一个命令行参数解析器ap，运行程序时，可以在命令后面输入参数
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path("D:/models/Qwen3-VL-2B-Instruct")) #添加mode参数
    ap.add_argument("--pairs", type=int, default=16,help="per task, multiple of 4")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out",type=Path,default=ROOT/"runs"/time.strftime("%Y%m%d-%H%M%S")) #设置输出目录为当前时间戳的文件夹，time.strftime(...)负责把时间格式化为指定的字符串形式
    ap.add_argument("--data-only",action="store_true") #开关式参数，store_true 是 argparse 提供的规则：命令行里出现这个参数就记为 True，没出现就记为 False，data-only：只生成数据集，不进行模型推理
    ap.add_argument("--focus",action="store_true",help="retain hard scenes only and include a distractor-free view") #开关式参数，开启后只保留困难场景，并额外生成一个干扰物清除的视图
    args=ap.parse_args()
    ds=list(samples(args.pairs,args.seed))
    modes=MODES
    if args.focus:
        ds=[s for s in ds if s["level"]=="hard"]
        modes=MODES+("clean",) #clean只在开启focus时才会生成，表示干扰物清除的视图
    out=args.out.resolve()
    out.mkdir(exist_ok=False,parents=True)
    (out/"images").mkdir()
    render(ds[0],True).save(out/"images"/"gray.png")
    for s in ds:
        render(s).save(out/"images"/(s["id"]+".png"))
        if args.focus:
            render(clean_scene(s)).save(out/"images"/(s["id"]+"-clean.png"))
    dump(out/"samples.json",ds)
    print(len(ds),"images in",out,flush=True)
    if args.data_only:
        return
    #到这里才导入模型相关库。这样只生成数据时，不必加载这些依赖
    import torch,transformers,PIL
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU needed. Use --data-only for dataset generation.")
    path=args.model.resolve(strict=True) #strict=True 表示路径不存在时立即报错
    torch.manual_seed(args.seed)
    proc=AutoProcessor.from_pretrained(path,local_files_only=True) #从本地路径加载模型对应的处理器，local_files_only=True 表示只使用本地文件，不联网下载
    tok=proc.tokenizer #从处理器中取出 tokenizer
    tokens={k:tok.encode(k,add_special_tokens=False) for k in "ABC"} #并用字典推导式生成 A、B、C 对应的 token ID，add_special_tokens=False 表示编码字母时不额外添加特殊 token
    assert all(len(ids)==1 for ids in tokens.values()),tokens
    print("Loading",path, torch.cuda.get_device_name())
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model=Qwen3VLForConditionalGeneration.from_pretrained(path,local_files_only=True,
                   dtype=dtype,device_map={"":0},attn_implementation="sdpa").eval()
    meta=dict(model=path.name,seed=args.seed,pairs_per_task=len(ds)//6,focus=args.focus,model_type=model.config.model_type,
              python=sys.version.split()[0],torch=torch.__version__,transformers=transformers.__version__,
              pillow=PIL.__version__,gpu=torch.cuda.get_device_name(),dtype=str(dtype),tokens=tokens,
              method="argmax over first-token logits of the allowed single-letter options",
              sources={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in ["scenes.py","run.py"]})
    dump(out/"run.json",meta)
    @torch.inference_mode()
    def score(image,text,letters):
        chat=[{"role":"user","content":[{"type":"image"},{"type":"text","text":text}]}]
        formatted=proc.apply_chat_template(chat,tokenize=False,add_generation_prompt=True)
        batch=proc(text=[formatted],images=[image],return_tensors="pt").to(model.device)
        result=model(**batch,use_cache=False,logits_to_keep=1)
        logits=result.logits[0,-1].float()
        ids=[tokens[x][0] for x in letters]
        sel=logits[ids]
        probs=sel.softmax(0).tolist()
        pred=letters[sel.argmax().item()]
        return dict(pred=pred,**{"p_"+k:p for k,p in zip(letters,probs)},
                    option_mass=logits.softmax(0)[ids].sum().item(),
                    top_token=tok.decode([logits.argmax().item()]))
    rows=[]
    start=time.perf_counter()
    cache={}
    with (out/"predictions.csv").open("w",encoding="utf-8-sig",newline="") as file:
        w=csv.DictWriter(file,fieldnames="id pair task level mode gold expected pred correct p_A p_B p_C option_mass top_token prompt".split())
        w.writeheader()
        for i,s in enumerate(ds):
            for mode in modes:
                t,letters=prompt(s,"normal" if mode=="clean" else mode)
                gray=mode.startswith("gray")
                key=("gray" if gray else s["id"],t,mode=="clean")
                if key not in cache:
                    cache[key]=score(render(clean_scene(s) if mode=="clean" else s,gray),t,letters)
                sc=cache[key]
                expected="C" if mode=="gray_plus" else s["gold"]
                row={k:s[k] for k in ("id","pair","task","level","gold")}
                row.update(mode=mode,expected=expected,correct=int(sc["pred"]==expected),prompt=t,**sc)
                rows.append(row)
                w.writerow(row)
            file.flush()
            if i==0 or (i+1)%8==0:
                print(f"{i+1}/{len(ds)} | {time.perf_counter()-start:.1f}s | {len(cache)} forward passes",flush=True)
    meta.update(seconds=time.perf_counter()-start,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                forward_passes=len(cache),rows=len(rows))
    dump(out/"run.json",meta)
    print({m:sum(r["correct"] for r in rows if r["mode"]==m) for m in modes})
    if (ROOT/"report.py").is_file():
        from report import build
        build(out)

if __name__=="__main__":
    main()
