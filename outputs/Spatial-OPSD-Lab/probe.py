"""第 3 阶段探针：在受控文本变体中比较同一个回答 token 的模型概率。"""
import argparse,csv,hashlib,json,os,time
from pathlib import Path
from PIL import Image
from scenes import prompt
from run import ROOT,dump
MODES=("normal","gray","neutral","priv","wrong","focus","focus_wrong")

def make_prompts(s, length):
    """为一个场景生成互相受控的文本提示变体。

    base 是普通提示，orig/wrong 分别带真实坐标和交换坐标，
    neutral 用等长度无关文字替代坐标，focus/focus_wrong 则只保留相关坐标。
    """
    base=prompt(s,"normal")[0]
    orig=prompt(s,"priv")[0]
    wrong=prompt(s,"wrong")[0]
    # 第一行是问题，tail 包含选项和要求只回复字母的说明。
    q,tail=base.split("\n",1)
    def insert(line):
        """把指定文本插入问题和选项之间，保持选项格式不变。"""
        return q+"\n"+line+"\n"+tail
    # 不相关办公物品词表与场景物体、颜色和标准答案均无语义关系。
    items=("paper pen ink tape book card clip stamp folder bag box cup desk chair lamp "*12).split()
    prefix="Unrelated office inventory: "
    # neutral 和 priv/wrong 尽量匹配同一 token 长度，降低提示长度对比较的干扰。
    target=length(orig)
    n=target-length(insert(prefix.strip()))
    # 逐步增加词表中的物品数量，直到无关文字提示的 token 长度与坐标提示一致。
    for count in range(max(1,n-5),min(len(items),n+6)):
        neutral=insert(prefix+" ".join(items[:count]))
        if length(neutral)==target:
            break
    else:
        raise ValueError("Could not match neutral length")
    # priv 和 wrong 的坐标提示应只有坐标值不同，因此必须具有相同长度。
    if length(wrong)!=target:
        raise ValueError("Mismatch between original and swapped prompt lengths")
    def focused(swap):
        """只提供目标、参照物及距离锚点的坐标，并可选择交换目标坐标。"""
        names=[s["target"],s["ref"]]
        if s["task"]=="distance":
            # 从问题中找出锚点颜色，以免把无关干扰物也加入聚焦提示。
            names.append(next(k for k in s["centers"] if k not in names and f"the {k} square" in q))
        coords={k:s["centers"][k] for k in names}
        if swap:
            a,b=names[:2]
            coords[a],coords[b]=coords[b],coords[a]
        if s["task"]=="distance":
            line="Center pixels (x, y): "+", ".join(f"{k}=({x},{y})" for k,(x,y) in sorted(coords.items()))
        else:
            axis=s["task"]
            direction="right" if axis=="x" else "down"
            line=f"Center pixels ({axis} increases {direction}): "+", ".join(
                f"{k}={v[int(axis=='y')]}" for k,v in sorted(coords.items()))
        return insert(line+".")
    return dict(normal=base,gray=base,neutral=neutral,priv=orig,wrong=wrong,
                focus=focused(False),focus_wrong=focused(True))

def main():
    # 命令行参数用于选择模型、输出目录、数据 split 和可选的小规模 smoke test。
    ap=argparse.ArgumentParser()
    ap.add_argument("--model",type=Path,default=Path("D:/models/Qwen3-VL-2B-Instruct"))
    ap.add_argument("--out",type=Path,default=ROOT/"runs"/time.strftime("probe-%Y%m%d-%H%M%S"))
    ap.add_argument("--splits",nargs="+",default=["baseline","holdout"])
    ap.add_argument("--pairs",type=int,help="limit to first N pairs per split for smoke tests")
    a=ap.parse_args()
    # 只在需要执行 GPU 推理时导入深度学习依赖，数据准备本身无需加载模型。
    import torch,transformers
    from transformers import Qwen3VLForConditionalGeneration,AutoProcessor
    # strict=True 确保模型目录不存在时立即报错，而不是静默回退。
    model_path=a.model.resolve(strict=True)
    proc=AutoProcessor.from_pretrained(model_path,local_files_only=True)
    tok=proc.tokenizer
    def length(t):
        """把文本提示转换为当前分词器下不含特殊 token 的 token 数量。"""
        return len(tok.encode(t,add_special_tokens=False))
    # 只允许将 A 和 B 的第一个回答 token 作为受控二选一结果。
    # 若任意字母被编码成多个 token，断言会阻止实验继续。
    tokens=[tok.encode(k,add_special_tokens=False) for k in "AB"]
    assert all(len(x)==1 for x in tokens)
    ids=[x[0] for x in tokens]
    # jobs 保存 split 名、场景数据和为该场景生成的所有提示变体。
    jobs=[]
    for name in a.splits:
        src=ROOT/"runs"/name
        data=json.loads((src/"samples.json").read_text(encoding="utf-8"))
        # --pairs 限制每个 split 的前 N 个图对；由于每对包含两张图，所以取前 2N 条。
        if a.pairs:
            data=data[:a.pairs*2]
        for s in data:
            jobs.append((name,s,make_prompts(s,length)))
    print("Prepared",len(jobs),"items",flush=True)
    # 新输出目录必须不存在，避免覆盖已有探针结果。
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    # 能支持 bfloat16 时使用它，否则回退 float16，以减小显存占用。
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model=Qwen3VLForConditionalGeneration.from_pretrained(model_path,local_files_only=True,
             dtype=dtype,device_map={"":0},attn_implementation="sdpa").eval()
    @torch.inference_mode()
    def score(img,t):
        """对一张图和一个提示只执行一次前向，并返回首答位置的受控统计。"""
        # VL 消息同时包含原图和文本提示。
        msg=[{"role":"user","content":[{"type":"image"},{"type":"text","text":t}]}]
        fmt=proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
        b=proc(text=[fmt],images=[img],return_tensors="pt").to(model.device)
        # logits_to_keep=1 只保留最后答案位置所需的下一 token logits；
        # .float() 后再计算 softmax/log_softmax，避免低精度概率精度不足。
        logits=model(**b,use_cache=False,logits_to_keep=1).logits[0,-1].float()
        # 只比较 A/B 两个允许答案；la/lb 为相对于完整词表的对数概率。
        la,lb=logits.log_softmax(0)[ids].tolist()
        return dict(n_tokens=b.input_ids.shape[1],logp_A=la,logp_B=lb,pred="AB"[int(lb>la)],
                    top_id=logits.argmax().item())
    # 相同图片和相同文本只计算一次前向；gray 模式的同一灰图可跨场景复用。
    cache={}
    begin=time.perf_counter()
    with (out/"probe.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames="split id pair level task gold mode pred n_tokens logp_A logp_B top_id text".split())
        w.writeheader()
        for j,(name,s,variants) in enumerate(jobs,1):
            lens={}
            for mode,t in variants.items():
                # gray 使用公共 gray.png；其余模式使用当前场景对应的原始 PNG。
                path=ROOT/"runs"/name/"images"/(("gray" if mode=="gray" else s["id"])+".png")
                key=(path,t)
                if key not in cache:
                    with Image.open(path) as img:
                        cache[key]=score(img.convert("RGB"),t)
                stats=cache[key]
                # lens 用于后续断言各提示变体确实保持受控长度。
                lens[mode]=stats["n_tokens"]
                w.writerow(dict(split=name,**{k:s[k] for k in ("id","pair","task","level","gold")},
                                mode=mode,text=t,**stats))
            # 真实坐标、错配坐标和无关文字提示应有相同的分词长度；
            # 聚焦真实坐标和聚焦错配坐标也应有相同的分词长度。
            assert lens["priv"]==lens["wrong"]==lens["neutral"]
            assert lens["focus"]==lens["focus_wrong"]
            f.flush()
            if j%16==0 or j==1:
                print(f"{j}/{len(jobs)} items, {time.perf_counter()-begin:.1f} s",flush=True)
    # 保存模型、环境、耗时和前向缓存结果等可审计元数据。
    dump(out/"meta.json",dict(items=len(jobs),splits=a.splits,model=model_path.name,torch=torch.__version__,
        transformers=transformers.__version__,dtype=str(dtype),gpu=torch.cuda.get_device_name(),
        seconds=time.perf_counter()-begin,forwards=len(cache),ids=ids,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    # 若分析脚本存在，则在当前输出目录生成汇总统计。
    if (ROOT/"analyze_probe.py").is_file():
        from analyze_probe import analyze
        analyze(out)

if __name__=="__main__":
    main()
