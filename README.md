# Spatial-OPSD-Lab

**基于 Qwen3-VL-2B 的轻量级多模态 On-Policy 自蒸馏、反事实视觉定位与工具辅助推理实验平台**

> **核心问题**：在**去掉选择题候选项、仅用纯视觉与方向指令自由生成**的条件下，小参数视觉语言模型（2B VLM）能否通过**无答案标签的特权自蒸馏（On-Policy Self-Distillation, OPSD）**真正学会空间定位，而不是依赖字母偏置或角落捷径？当纯权重微调触及瓶颈时，**规划与视觉裁图工具解耦**以及**强裁图教师回蒸**的收益与失效边界在哪里？

- **基座与算力**：`Qwen3-VL-2B-Instruct`（BF16 冻结基座 + 手写 FP32 LoRA），单卡 `RTX 4060 Laptop 8 GiB` 全程跑通（峰值分配显存 `4.1–6.35 GiB`）。
- **底层实现**：不依赖高层训练封装，手写 PyTorch 可切换 LoRA（单份权重兼任在线学生与冻结特权教师）、全词表逐 token 反向 KL、逐样本 `autograd.grad` + PCGrad 梯度投影、以及基于 `forward_pre_hook` 的冻结前缀特征缓存。
- **科研规范**：累计超过 14,000 个手写字形按像素级 SHA-256 哈希严格隔离；主要对照实验均采用**三随机种子（3 seeds）+ 分层配对 Bootstrap 95% 置信区间（5,000 次重采样）**，部分探索性实验为单种子，全流程配备离线只读审计脚本。

---

## 一、研究脉络与四阶段演进

```mermaid
flowchart LR
    S1["阶段 1 · Phase 6.8–8.7<br/>NYU / BLINK 选择题 OPSD<br/>+ PCGrad 梯度投影"]
    S2["阶段 2 · Phase 9.0–9.9<br/>去选项 3×3 自由路径 OPSD<br/>+ 遮挡 TV 反向难度加权"]
    S3["阶段 3 · Phase 9.10–9.14<br/>5×5 跨尺寸反事实排雷<br/>+ 文本规划/裁图工具解耦"]
    S4["阶段 4 · Phase 9.15–9.24<br/>强裁图教师回蒸整图学生<br/>& 真实照片 / 前缀失效机制"]

    S1 -->|"发现 BLINK 字母偏置<br/>与 PCGrad 有效信号瓶颈"| S2
    S2 -->|"3×3 显著涨点且计数不遗忘<br/>但需检验跨尺寸泛化"| S3
    S3 -->|"工具流 +73.96pp<br/>追问能否回蒸给无工具学生"| S4
```

1. **阶段 1（特权自蒸馏与选项偏置排雷，Phase 6.8–8.7）**：在 NYU Depth V2 上实现“RGB 学生 + RGB/深度特权教师”在线反向 KL 蒸馏，并用同图换序配对 + PCGrad 消除梯度冲突；通过双序配对与灰图对照，揭露选择题单序涨点背后的字母偏置（A→B）。
2. **阶段 2（无选项自由生成与视觉依赖度门控，Phase 9.0–9.9）**：彻底移除候选项，在手写数字网格上构建“方向学生 + 行列坐标教师”自蒸馏；通过单格遮挡总变差（TV）定位正向门控失效根因，反转为**反向难度加权**并取得统计显著增益，同时保持真实图像计数能力无遗忘。
3. **阶段 3（跨尺寸捷径诊断与规划/感知解耦，Phase 9.10–9.14）**：通过 3×3→5×5 跨尺寸迁移与单格反事实替换，证实纯权重微调存在外角捷径；将 5/6 步长路径解耦为“纯文本坐标规划 + 动态裁图读数”，并用 180° 旋转裁图对照严格隔离工具定位收益。
4. **阶段 4（裁图教师回蒸与端到端失效机制分析，Phase 9.15–9.24）**：系统检验强裁图教师能否回蒸给无工具整图学生，在 5×5 / 7×7 网格与真实照片 COCO128 上定量定位了**高置信度错位监督**、**真实图像裁图教师表现下降（推测与全局上下文缺失等有关）**以及**学生自生成前缀与教师选格冲突**三类核心限制。

---

## 二、核心定量结果总表

> 所有差值均为同底图配对均值及分层 Bootstrap 95% 置信区间（单位：百分点 `pp`）；明确区分**训练增益**、**工具流程增益**与**探索性诊断**。

| 阶段 | 任务与评测口径 | 关键对比结果 | 统计显著性与核心结论 | 详细报告 |
|---|---|---|---|---|
| **Phase 6.8 / 8.1** | NYU Depth V2 + BLINK 换序配对（PCGrad vs 普通累加） | 同图梯度冲突 `118/128 → 0/128`；一阶双序有利更新 `38/128 → 89/128`；NYU 开发集 `27/32`、BLINK 双序 `83/124` 不变 | 梯度冲突消除未转化为准确率收益；97.7% 开发集 KL 降幅来自原本已答对的排列 | [Phase 6.8](outputs/Spatial-OPSD-Lab/runs/phase68-01/report.md) · [Phase 8.1](outputs/Spatial-OPSD-Lab/runs/phase81-01/report.md) |
| **Phase 8.6** | 选项偏置诊断（BLINK 124 题，单序 vs 双序 + 灰图） | BLINK 原序 `93 → 106/124`，但**双序全对仅 `83 → 84/124`**；原序 45 次改选全部为 `A→B`，灰图同步偏移 | **反例证实**：单一排列准确率上涨极易被选项字母偏置伪装 | [Phase 8.6](outputs/Spatial-OPSD-Lab/runs/phase86-01/report.md) |
| **Phase 9.0** | 3×3 两步方向自由生成（80 对独立新图，3 种子）+ CountBenchQA 回测 | 两图全对由基座 **`21/80` → `46 / 47 / 47 / 80`**；真实图计数 CountBenchQA **`407 → 417–421 / 491`** | 无答案标签反向 KL 有效内化路径定位，且未损伤真实图像计数能力 | [Phase 9.0](outputs/Spatial-OPSD-Lab/runs/phase9-results/report.md) |
| **Phase 9.8–9.9** | 3×3 遮挡 TV 难度加权消融（120 张独立新底图，4 组 × 3 种子） | 双序正确率：基座 `29.17%` → 均匀 `45.56%` → 正向空间 `45.83%` → **反向/教师纠错 `48.06%`** | 纠错/反向加权较均匀蒸馏 **`+2.50pp [+0.83, +4.44]`**；未确认教师可靠度 $R$ 相对纯反向加权的额外增益 | [Phase 9.8](outputs/Spatial-OPSD-Lab/runs/phase98-01/report.md) · [Phase 9.9](outputs/Spatial-OPSD-Lab/runs/phase99-01/report.md) |
| **Phase 9.10–9.14** | 5×5 长路径（32 条 5/6 步新路径，直接看整图 vs 预测裁图 vs 180° 对面裁图） | 整图直答：基座 `0.00%` / 纠错 `3.12%`；**预测裁图：基座 `68.75%` / 纠错 `77.08%`**；对面裁图：`0.00% / 1.04%` | 工具流相对整图直答 **`+73.96pp [+59.38, +87.50]`**；同工具下训练差 `+8.33pp [-3.12, +21.88]` 未确认额外训练收益 | [Phase 9.10](outputs/Spatial-OPSD-Lab/runs/phase910-01/report.md) · [Phase 9.14](outputs/Spatial-OPSD-Lab/runs/phase914-01/report.md) |
| **Phase 9.15–9.16** | 5×5 强裁图教师（T2）回蒸无工具整图学生（160 组新路径，3 种子） | 教师训练集命中：`96/120`（裁图）vs `49/120`（整图坐标）；无工具学生：`3.12%`（T2）vs `2.71%`（T1）vs `3.12%`（基座） | T2−T1 差 `+0.42pp [-1.04, +1.88]` 未确认迁移；7 对错位教师均读对错误格，其中 6 对的两张图置信度均超过 99% | [Phase 9.16](outputs/Spatial-OPSD-Lab/runs/phase916-01/report.md) |
| **Phase 9.19** | 真实图像 COCO128 已知标注框区域命名（44 训 / 30 测，3 种子） | 双框全对：基座 `43.33%`、裁图教师 `26.67%`、匹配蒸馏 `41.11%`、错配对照 `30.00%` | 匹配显著优于错配 **`+11.11pp [+1.11, +23.33]`**；裁图教师表现弱于整图基座（`-16.67pp`），推测与全局上下文缺失等有关 | [Phase 9.19](outputs/Spatial-OPSD-Lab/runs/phase919-coco/report.md) |
| **Phase 9.21–9.24** | 跨尺寸（5×5→7×7）、自生成坐标前缀（9.23）与提示通道诊断（9.24） | 给真坐标读数从 5×5 `59.90%` 降至 7×7 `11.98%`（`-47.92pp`）；自然语言前缀 `10/64` vs 紧凑坐标前缀 `0/64`（`+15.62pp`） | 定位出外围干扰、前缀-教师错位（`220/240`）与坐标表达格式对整图读数的显著制约 | [Phase 9.21](outputs/Spatial-OPSD-Lab/runs/phase921-size/report.md) · [Phase 9.23](outputs/Spatial-OPSD-Lab/runs/phase923-prefix/report.md) · [Phase 9.24](outputs/Spatial-OPSD-Lab/runs/phase924-channel/report.md) |

---

## 三、四大核心技术与工程亮点

1. **8 GiB 单卡零框架手写后训练引擎**：
   - **单权重双角色切换**：手写 `LoRALinear`（FP32 低秩分支 + BF16 冻结基座）通过 `enabled` 开关在在线学生与冻结特权教师之间零显存切换，每轮保存重载后断言教师锚点漂移 `<= 1e-6`。
   - **大词表显存与计算优化**：利用 `logits_to_keep` 仅对回答 token 位置执行 15 万维 `lm_head` 投影；利用 `register_forward_pre_hook` 在 `layers[-8]` 缓存冻结视觉编码器与前段解码器激活（断言 `torch.equal` 逐位一致），在 8 GiB 显存下高效完成多组 3 种子消融。
2. **梯度动力学排雷与难度门控闭环**：
   - 基于 `torch.autograd.grad` 逐样本提取 LoRA 梯度并拉平实现二任务 PCGrad 投影，同时追踪裁剪与 AdamW 更新后的实际一阶对齐率。
   - **定位梯度裁剪抵消加权的隐蔽 Bug（Phase 9.5）**：发现 360 步中有 358 步在标量加权前后均触及 `clip_grad_norm_(1.0)` 阈值，导致标量门控在裁剪公式中被约分抵消；改为批内多样本相对加权与“先裁剪后加权”对照。
   - **从正向门控失效推导出反向难度加权（Phase 9.8 → 9.9）**：用单格遮挡总变差（TV）构建无标签空间敏感度（开发集 AUC `0.994`），诊断出正向加权偏向低 KL 已对齐样本（`3.22` vs `10.69`），反转为低空间敏感度优先后取得 `+2.50pp` 统计显著提升。
3. **系统性反事实评测与防捷径审计协议**：
   - 组合**选项换序双测、纯灰图基线、单格反事实替换、180° 旋转裁图对照、像素级字形哈希零泄漏隔离**，精准拆解字母偏置、外角捷径（51.7% vs 基座 22.5%）、输出截断与解析器偏差。
4. **强裁图教师回蒸（Crop-to-Full Distillation）的边界与失效定位**：
   - 定量揭示了三条在设计真实多模态 *Thinking-with-Images* 后训练配方时必须规避的陷阱：① **高置信错位监督**（7 对错位裁图均读对错误格，其中 6 对两张图首 token 置信度均 >99%）；② **自然图像裁图教师表现下降**（COCO128 裁图教师反弱于整图基座，推测与全局上下文缺失等有关）；③ **自生成前缀与教师选格脱节**（220/240 监督错位）。

---

## 四、核心代码导航（10 分钟快速阅读入口）

仓库保留了完整历史实验脚本以保证 100% 离线审计可追溯；审阅核心算法与工程实现可直接阅读以下 **5 个入口文件**：

| 核心模块 | 代码路径 | 核心内容 |
|---|---|---|
| **手写 LoRA 切换 & 反向 KL** | [`outputs/Spatial-OPSD-Lab/train_opsd_smoke.py`](outputs/Spatial-OPSD-Lab/train_opsd_smoke.py) | `LoRALinear`、`attach_adapters`、`token_log_distributions`（`logits_to_keep` 对齐）、全词表 `reverse_kl` |
| **逐样本梯度与 PCGrad 投影** | [`outputs/Spatial-OPSD-Lab/phase68_train.py`](outputs/Spatial-OPSD-Lab/phase68_train.py) | `project_pair` 二任务梯度投影、逐样本 `autograd.grad` 释放计算图、AdamW 步长一阶对齐诊断 |
| **Hook 冻结前缀缓存** | [`outputs/Spatial-OPSD-Lab/phase98_cache.py`](outputs/Spatial-OPSD-Lab/phase98_cache.py) | `register_forward_pre_hook` 截获 `layers[-8]` 输入、`tail` 尾层前向、`verify_live` 逐位一致性校验 |
| **遮挡 TV 门控与难度加权训练** | [`outputs/Spatial-OPSD-Lab/phase99_train.py`](outputs/Spatial-OPSD-Lab/phase99_train.py) | 冻结教师单格遮挡 TV 可靠度估计、批内排名权重分配与首位置加权反向 KL 更新 |
| **规划与裁图工具解耦评测** | [`outputs/Spatial-OPSD-Lab/phase914_run.py`](outputs/Spatial-OPSD-Lab/phase914_run.py) | 纯文本路径坐标规划、固定解析器、预测位置裁图与 180° 旋转对照读数 |

---

## 五、一键离线复核与完整归档索引

本仓库包含全部源码、实验协议、原始预测、训练日志与离线报告（不含基座权重与原始图像数据集）。

### 1. 离线完整性与指标重算（无需 GPU、无需联网）
在仓库根目录运行（原环境为 Python 3.11 标准库；注：Python 3.12 因 `sum()` 浮点补偿求和精度差异会在 `phase918` 的 `1e-13` 级浮点字节比对处触发严格校验提示）：

```bash
python -X utf8 -B -S verify_924.py
```

脚本将依次核验 `SHA256SUMS`（871 项）、`LOCAL_SHA256SUMS`（304 项）、`PHASE924_SHA256SUMS`（65 项），并从原始回答日志离线重算 Phase 9.9 与 Phase 9.14–9.24 的全部统计结果与置信区间。

### 2. 训练环境依赖（可选重跑 GPU 实验）
- 原训练环境：`Python 3.11`、`PyTorch 2.14.1+cu126`、`Transformers 5.24.0`、`accelerate`、`safetensors`、`Pillow`、`NumPy`、`pyarrow`（准备 NYU Depth V2 另需 `h5py`）。
- 外部模型与数据目录可通过环境变量 `SPATIAL_WORK`（MNIST / COCO128 数据）与 `SPATIAL_WEIGHTS`（历史权重）配置，详见 [交接与复现说明](HANDOFF.md)。

### 3. 完整阶段报告与交互页面索引
- **Phase 6.8–9.14 复现与报告索引**：[`outputs/Spatial-OPSD-Lab/PHASE9.md`](outputs/Spatial-OPSD-Lab/PHASE9.md)
- **Phase 9.15–9.22 汇总报告**：[`LOCAL_RESULTS.md`](LOCAL_RESULTS.md)
- **Phase 9.23–9.24 续实验报告**：[`PHASE923_924.md`](PHASE923_924.md)
- **工程交接与环境恢复手册**：[`HANDOFF.md`](HANDOFF.md)
- **交互式离线复查页**（克隆后用浏览器本地打开）：
  - [Phase 6.8 梯度冲突与逐题轨迹](outputs/Spatial-OPSD-Lab/runs/phase68-01/index.html)
  - [Phase 8.6 BLINK 换序与灰图偏置](outputs/Spatial-OPSD-Lab/runs/phase86-01/index.html)
  - [Phase 9.4 5×5 外角捷径反事实干预](outputs/Spatial-OPSD-Lab/runs/phase94-01/index.html)
  - [Phase 9.12 规划与逐格裁图对照](outputs/Spatial-OPSD-Lab/runs/phase912-01/index.html)

---

© 2026 Roxie-0918. 本仓库仅用于个人研究记录与求职展示，未经许可请勿直接复用为个人作品。
