"""用一对样本验证共享冻结 Qwen3-VL 的单步 on-policy 自蒸馏流程。"""
import argparse #读取命令行参数，
import hashlib #记算源代码哈希，记录本次运行使用了哪版代码
import math
import time
from pathlib import Path #以跨平台方式处理文件路径
# pytorch与模型权重文件
import torch #核心深度学习库，用于张量、GPU、梯度和优化器等操作
import torch.nn.functional as F #
from torch import nn
from safetensors.torch import load_file, save_file

from evaluate_teacher_generation import new_examples, parse_response
from evaluate_teacher_views import build_views
from run import ROOT, dump
from scenes import prompt
from sequence_probe import OPTION_ONLY, SHORT_RESPONSE, build_inputs, extend_inputs, generate_response


class LoRALinear(nn.Module):
    """在冻结线性层旁添加可训练的低秩残差分支。"""

    def __init__(self, base, rank, alpha):
        super().__init__()
        # 原始投影层保留前向计算，但不参与梯度更新。
        self.base = base
        self.base.requires_grad_(False)
        device = base.weight.device
        # A 使用 Kaiming 初始化；B 初始化为零，因此初始适配器输出为零。
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=device, dtype=torch.float32))
        # LoRA 缩放系数 alpha/rank；enabled 用来在教师/学生前向间切换适配器。
        self.scale = alpha / rank
        self.enabled = True

    def forward(self, inputs):
        # 主分支使用冻结权重；启用时再加上 B(A(x)) 的低秩增量。
        output = self.base(inputs)
        if self.enabled:
            # 在线性代数上，A 把输入投影到 rank 维，B 再投影回输出维度。
            residual = F.linear(F.linear(inputs.float(), self.lora_A), self.lora_B)
            # 在 float32 中相加后转换回基座输出的数据类型。
            output = (output.float() + self.scale * residual).to(output.dtype)
        return output


def attach_adapters(model, rank, alpha, last_layers):
    """仅给语言模型末尾若干层的注意力 q_proj 和 v_proj 挂接 LoRA。"""
    layers = model.model.language_model.layers
    # 拒绝 0 层或超出模型深度的配置，避免静默跳过或索引错误。
    if not 1 <= last_layers <= len(layers):
        raise ValueError(f"--last-layers must be between 1 and {len(layers)}")
    adapters = {}
    # 只更新语言解码器的末尾层，不改视觉编码器及其余线性层。
    for index in range(len(layers)-last_layers, len(layers)):
        attention = layers[index].self_attn
        for projection in ("q_proj", "v_proj"):
            # 用包含原始线性层的 LoRALinear 包装指定投影。
            wrapped = LoRALinear(getattr(attention, projection), rank, alpha)
            setattr(attention, projection, wrapped)
            # 记录稳定的参数名前缀，后续用于优化器、保存和重载。
            adapters[f"model.language_model.layers.{index}.self_attn.{projection}"] = wrapped
    return adapters


def set_adapter_mode(adapters, enabled):
    """统一启用或关闭全部 LoRA 分支；关闭时模型只表现为冻结基座。"""
    for adapter in adapters.values():
        adapter.enabled = enabled


def adapter_parameters(adapters):
    """返回适配器全部可训练张量，并构造可保存的稳定参数名。"""
    return {
        f"{name}.{part}": getattr(layer, part)
        for name, layer in adapters.items()
        for part in ("lora_A", "lora_B")
    }


@torch.no_grad()
def reload_adapter(adapters, path):
    """从 safetensors 重载适配器，并严格检查键、形状和数据类型。"""
    raw = load_file(path)
    parameters = adapter_parameters(adapters)
    # 配置层数或模块不一致时拒绝部分加载。
    if set(raw) != set(parameters):
        raise ValueError("Adapter file does not match the configured layers")
    for name, parameter in parameters.items():
        value = raw[name]
        # 形状和 dtype 必须与当前模型中的 LoRA 参数一致。
        if value.shape != parameter.shape or value.dtype != parameter.dtype:
            raise ValueError(f"Incompatible adapter tensor: {name}")
        parameter.copy_(value)


def token_log_distributions(model, inputs, rollout):
    """在固定 rollout 前缀下，计算回答各 token 的全词表 log 概率分布。"""
    prompt_length = inputs["input_ids"].shape[1]
    count = rollout.shape[1]
    # 构造“提示 + 回答前 count-1 个 token”，以预测回答的每一个 token。
    batch = extend_inputs(inputs, rollout[:, :-1])
    # 对齐自回归预测位置：提示最后一位预测回答第一个 token。
    positions = torch.arange(prompt_length-1, prompt_length-1+count, device=model.device)
    logits = model(**batch, use_cache=False, logits_to_keep=positions).logits[0].float()
    # 在完整词表维度取 log-softmax；返回形状为 [回答 token 数, 词表大小]。
    return logits.log_softmax(dim=-1)


def reverse_kl(student_logp, teacher_logp):
    """逐回答位置计算 KL(student || teacher)，即本实验的反向 KL 目标。"""
    # exp(student_logp) 是学生分布；最后一维对词表求和，保留 token 位置维。
    return (student_logp.exp()*(student_logp-teacher_logp)).sum(dim=-1)


def write_report(path, stats, examples):
    """生成单步训练结果的 Markdown 报告。"""
    lines = [
        "# 单批次 OPSD 训练验证", "",
        "学生看原图生成回答。教师看圈出相关物体的图，关闭 LoRA，在学生生成的同一串回答 token 上评分。"
        "计算全词表反向 KL，只对回答 token 计损失。两个样本各自前向和反传，梯度累加后执行一次优化器更新。", "",
        "| 检查项 | 实测 |", "|---|---:|",
        f"| 优化器更新 | {stats['optimizer_steps']} 次 |",
        f"| 训练样本与回答 token | {len(examples)} 张图，{stats['rollout_tokens']} token |",
        f"| 可训练参数 | {stats['trainable_parameters']:,} |",
        f"| 更新前反向 KL | {stats['loss_before']:.6f} nat |",
        f"| 同批回放反向 KL | {stats['replay_loss_after']:.6f} nat |",
        f"| LoRA 梯度范数 | {stats['grad_norm_before_clip']:.6f} |",
        f"| 教师分布更新前后最大差 | {stats['max_teacher_difference']} |",
        f"| 重载适配器后，同批回放损失 | {stats['reloaded_loss']:.6f} nat |",
        f"| 峰值 GPU 张量分配量 | {stats['peak_allocated_mib']/1024:.2f} GiB |",
        "", "## 学生的训练轨迹", "",
    ]
    for row in examples:
        # 记录两道训练样本各自的标准答案、学生答案和 rollout 长度。
        lines += [f"- {row['id']} 的正确选项是 {row['gold']}，学生生成 {row['student_answer'] or '无明确选项'}。"
                  f"该回答包含 {len(row['response_ids'])} 个 token。"]
    lines += [
        "", "同批回放用于检查一次更新能否影响学生分布。实验范围为新生成的一对左右题、冻结基座和本项目的 PyTorch LoRA。"
        "正式效果需要在另一批未参与训练的原图上评估。", "",
        "[训练数据与回答](rollouts.json) · [运行配置与结果](summary.json) · [LoRA 权重](adapter.safetensors)", "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    """生成 on-policy rollout，计算教师分布，更新一次 LoRA 并验证保存结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    # 支持覆盖模型、随机种子、LoRA 秩、参与训练的末尾层数、学习率和输出目录。
    parser.add_argument("--model", type=Path, default=Path("D:/models/Qwen3-VL-2B-Instruct"))
    parser.add_argument("--seed", type=int, default=20270102)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--last-layers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    # rank、层数和学习率必须为正数，且学习率必须是有限值。
    if args.rank < 1 or args.last_layers < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Use positive adapter settings and learning rate")
    # 默认输出目录包含时间戳；不允许覆盖已有结果。
    out = (args.out or ROOT/"runs"/time.strftime("opsd-smoke-%Y%m%d-%H%M%S")).resolve()
    if out.exists():
        parser.error(f"Output directory already exists: {out}")
    if not torch.cuda.is_available():
        raise RuntimeError("The training smoke run requires a CUDA device")
    # 先生成两对以满足样本平衡规则，但仅取第一对相反标签样本用于本次 smoke 更新。
    # 这只是验证训练链路，不是有统计效力的正式训练集。
    examples = new_examples([args.seed], pairs_per_seed=2)[:2]
    if (examples[0]["pair"] != examples[1]["pair"]
            or {sample["gold"] for sample in examples} != {"A", "B"}):
        raise ValueError("Expected one pair with opposite answers")

    # 延迟导入 Transformers；上面的参数和数据检查无需加载模型类。
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    # 固定随机数种子，加载本地处理器和模型；选择 GPU 支持的半精度类型。
    torch.manual_seed(args.seed)
    path = args.model.resolve(strict=True)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    print(f"Loading {path.name} on {torch.cuda.get_device_name()}", flush=True)
    # 加载后进入评估模式并冻结基座参数，后续只训练新挂接的 LoRA 张量。
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=dtype, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()
    model.requires_grad_(False)
    # 默认 rank=8、alpha=16，在末尾 4 个语言层的 q/v 投影上添加适配器。
    adapters = attach_adapters(model, args.rank, 2*args.rank, args.last_layers)
    parameters = adapter_parameters(adapters)
    # 以对象身份核实：模型中所有可训练参数恰好就是登记的 LoRA 参数。
    active = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    if active != {id(parameter) for parameter in parameters.values()}:
        raise RuntimeError("Expected only the LoRA tensors to be trainable")
    # 不使用权重衰减；此优化器最终只执行一次 step。
    optimizer = torch.optim.AdamW(parameters.values(), lr=args.lr, weight_decay=0)

    start = time.perf_counter()
    # batches 保存模型输入和 rollout；rollout_records 保存便于审计的原始轨迹信息。
    batches, rollout_records = [], []
    # 初次 rollout 使用学生路径；零初始化的 LoRA-B 使起始增量为零。
    set_adapter_mode(adapters, True)
    for sample in examples:
        # 教师视图会圈出相关物体；学生视图是未标记原图。
        views, marks = build_views(sample)
        # 使用短解释 + ANSWER 行的生成协议，而非只输出一个选项字母。
        text = prompt(sample, "normal")[0].removesuffix(OPTION_ONLY) + SHORT_RESPONSE
        student = build_inputs(processor, model.device, views["original"], text)
        teacher = build_inputs(processor, model.device, views["relevant"], text)
        with torch.no_grad():
            # 学生在原图上生成自己的回答，后续教师和学生都对这条轨迹评分。
            rollout, eos = generate_response(model, student, 48)
        response_ids = rollout[0].tolist()
        response = processor.tokenizer.decode(response_ids, skip_special_tokens=True)
        batches.append((student, teacher, rollout))
        # gold 只用于记录/报告，不参与反向 KL 的计算。
        rollout_records.append(dict(
            id=sample["id"], centers=sample["centers"], options=sample["options"],
            gold=sample["gold"], teacher_marks=marks["relevant"], prompt=text,
            student_answer=parse_response(response), student_response=response, response_ids=response_ids, eos=eos,
        ))
        print(f"Student {sample['id']}: {len(response_ids)} tokens, {response!r}", flush=True)

    # 对多个样本的 loss 使用同一个总 token 数归一化，累积后只更新一次。
    total_tokens = sum(rollout.shape[1] for _, _, rollout in batches)
    # 留存冻结教师分布，稍后用于回放和验证教师未随学生更新。
    teacher_reference = []
    loss_before = 0.0
    optimizer.zero_grad(set_to_none=True)
    for student, teacher, rollout in batches:
        # 教师与学生共享基座权重；关闭 LoRA 即得到冻结基座教师。
        set_adapter_mode(adapters, False)
        with torch.no_grad():
            teacher_logp = token_log_distributions(model, teacher, rollout)
        teacher_reference.append(teacher_logp)
        # 教师分布无梯度；重新打开 LoRA 计算学生在原图上的分布。
        set_adapter_mode(adapters, True)
        student_logp = token_log_distributions(model, student, rollout)
        # 对序列所有生成 token 的 KL 求和，再按整批 token 总数归一化。
        loss = reverse_kl(student_logp, teacher_logp).sum()/total_tokens
        # 防止教师意外接入梯度、数值发散或 KL 明显为负。
        if teacher_logp.requires_grad or not torch.isfinite(loss) or loss.item() < -1e-5:
            raise RuntimeError("Expected a finite nonnegative KL and detached teacher")
        loss_before += loss.item()
        # 每个样本单独反传；因分母使用 total_tokens，梯度累积等价于整批 token 平均。
        loss.backward()
        del student_logp, loss
        print("Backpropagated one microbatch", flush=True)

    # 确认被冻结的基座参数没有梯度，且每个 LoRA 参数都获得有限梯度。
    if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
        raise RuntimeError("Frozen weights received a gradient")
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters.values()):
        raise RuntimeError("A LoRA gradient is missing or nonfinite")
    grad_norm = torch.nn.utils.clip_grad_norm_(list(parameters.values()), max_norm=1.0).item()
    # 梯度裁剪后范数仍须有限且非零，否则没有有效更新。
    if not math.isfinite(grad_norm) or grad_norm <= 0:
        raise RuntimeError("LoRA gradient norm must be finite and positive")
    # 保存更新前快照，用于确认 optimizer.step 确实改变了适配器。
    before_update = {name: p.detach().cpu().clone() for name, p in parameters.items()}
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    # 转为 CPU 连续张量，作为 safetensors 文件内容。
    saved = {name: p.detach().cpu().contiguous() for name, p in parameters.items()}
    changed = sum(not torch.equal(p, before_update[name]) for name, p in saved.items())
    if changed == 0:
        raise RuntimeError("Optimizer step did not update any LoRA tensor")
    print(f"Optimizer step completed with gradient norm {grad_norm:.6f}", flush=True)

    # 回放评估不计算梯度，用于比较更新前后相同 rollout 上的学生分布。
    @torch.no_grad()
    def replay():
        set_adapter_mode(adapters, True)
        total = 0.0
        for (student, _, rollout), teacher_logp in zip(batches, teacher_reference):
            scores = token_log_distributions(model, student, rollout)
            total += reverse_kl(scores, teacher_logp).sum().item()
        return total/total_tokens

    replay_loss = replay()
    # 关闭适配器后重算教师分布；若教师被冻结，分布应与更新前完全一致。
    set_adapter_mode(adapters, False)
    teacher_difference = 0.0
    with torch.no_grad():
        for (_, teacher, rollout), original in zip(batches, teacher_reference):
            current = token_log_distributions(model, teacher, rollout)
            teacher_difference = max(teacher_difference, (current-original).abs().max().item())
    if teacher_difference > 1e-6:
        raise RuntimeError("Disabling the adapter did not preserve the frozen teacher")

    # 到此验证通过后才创建输出目录并写出适配器，避免失败时留下伪完整结果。
    out.mkdir(parents=True, exist_ok=False)
    adapter_path = out/"adapter.safetensors"
    save_file(saved, adapter_path)
    with torch.no_grad():
        # 临时将 LoRA-B 清零，使适配器增量回到初始化时的零状态。
        for layer in adapters.values():
            layer.lora_B.zero_()
    loss_with_zero_adapter = replay()
    # 从实际保存文件重载，再次计算回放损失以验证权重可复现。
    reload_adapter(adapters, adapter_path)
    reloaded_loss = replay()
    if abs(reloaded_loss-replay_loss) > 1e-6 or abs(loss_with_zero_adapter-loss_before) > 1e-6:
        raise RuntimeError("Saved adapters did not reproduce the post-update replay")
    if any(not math.isfinite(v) for v in (replay_loss, reloaded_loss)):
        raise RuntimeError("A replay loss is nonfinite")

    # 汇总模型、超参数、训练量、损失、梯度、教师稳定性和硬件信息。
    stats = dict(
        model=path.name, gpu=torch.cuda.get_device_name(), dtype=str(dtype),
        torch=torch.__version__, transformers=transformers.__version__, seed=args.seed,
        rank=args.rank, alpha=2*args.rank, last_layers=args.last_layers, target_modules=["q_proj", "v_proj"],
        lr=args.lr, optimizer="AdamW", optimizer_steps=1, rollout_tokens=total_tokens,
        trainable_parameters=sum(p.numel() for p in parameters.values()),
        changed_adapter_tensors=changed, loss_before=loss_before, replay_loss_after=replay_loss,
        grad_norm_before_clip=grad_norm, max_teacher_difference=teacher_difference,
        reloaded_loss=reloaded_loss, replay_loss_with_zero_adapter=loss_with_zero_adapter,
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        elapsed_seconds=time.perf_counter()-start, adapter_format="standalone-pytorch-lora",
        source_hashes={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in (
            "train_opsd_smoke.py", "evaluate_teacher_generation.py", "evaluate_teacher_views.py", "sequence_probe.py",
        )},
    )
    # 持久化统计、学生生成轨迹和简要 Markdown 报告。
    dump(out/"summary.json", stats)
    dump(out/"rollouts.json", rollout_records)
    write_report(out/"report.md", stats, rollout_records)
    print(out/"report.md")


if __name__ == "__main__":
    main()
