# Spatial-OPSD-Lab ｜ 不给候选答案，模型能按方向找对物体吗？

[核心代码](outputs/Spatial-OPSD-Lab/) · [实验复核](outputs/Spatial-OPSD-Lab/PHASE9.md) · [训练辅助脚本](outputs/Spatial-OPSD-Native/)

仓库收录项目源码、选定的实验回答和离线报告。模型权重、原始数据集、服务器环境与第三方训练仓库需另行准备。交互式 HTML 下载后用浏览器打开。

## Phase 9.15–9.24 · 裁图教师能把定位能力传给整图学生吗？

[工程交接与复现](HANDOFF.md) · [9.15–9.22 实验汇总](LOCAL_RESULTS.md) · [9.23–9.24 前缀与读数实验](PHASE923_924.md)

在 [9.16 的 160 组独立留出路径](outputs/Spatial-OPSD-Lab/runs/phase916-01/report.md)上，使用预测裁图教师的学生比使用相同预测坐标整图教师的学生高 0.42 个百分点，配对 95% 区间为 [−1.04, +1.88]。首回答位置蒸馏的迁移收益尚未确认。

[9.23](outputs/Spatial-OPSD-Lab/runs/phase923-prefix/report.md) 进一步比较按教师位置和按学生实际生成位置裁图。[9.24](outputs/Spatial-OPSD-Lab/runs/phase924-channel/report.md) 在同一批图上检查坐标表达及回答格式。路径加行列查询的基座首 token 两图得分为零，延长到 512 token 后有 20/64 组成功，另有 43 组至少一次截断。

从仓库根目录用 Python 3.11 运行 `python -X utf8 -B -S verify_924.py` 即可从已保存预测复算。脚本不联网，不加载模型，并列出缺失的可选权重数量。

## Phase 9.10–9.14 · 算出位置和从图中读出数字

[新路径验证](outputs/Spatial-OPSD-Lab/runs/phase914-01/report.md) · [逐格交互复查](outputs/Spatial-OPSD-Lab/runs/phase912-01/index.html) · [开发与复核步骤](outputs/Spatial-OPSD-Lab/PHASE9.md)

固定 Qwen3-VL-2B-Instruct 和同一组 LoRA，用 32 条新五步、六步路径测试。每条指令问两张图，第二张只替换终点数字。三个种子的平均两图正确率如下。

|条件|直接看整图|按模型预测位置裁图|按对面位置裁图|
|---|---:|---:|---:|
|基座（一次）|0.00%|68.75%|0.00%|
|教师纠错|3.12%|77.08%|1.04%|

**明确观察到的是工具流程的收益。** 文字规划后，程序利用已知的网格边界截取预测位置，再让模型读数字。相对直接看图，纠错组高 73.96 个百分点，配对 95% 区间 [+59.38, +87.50]。在相同工具流程下，纠错组相对基座高 8.33 个百分点，区间 [−3.12, +21.88]，没有确认训练带来额外改善。网格裁图方法还没有在真实照片上验证。

实验顺序为[跨尺寸和真实照片](outputs/Spatial-OPSD-Lab/runs/phase910-01/report.md)、[单格干预](outputs/Spatial-OPSD-Lab/runs/phase911-01/report.md)、[拆分规划与读数](outputs/Spatial-OPSD-Lab/runs/phase912-01/report.md)、[输出截断和解析复查](outputs/Spatial-OPSD-Lab/runs/phase913-01/report.md)、[固定解析器后测试新路径](outputs/Spatial-OPSD-Lab/runs/phase914-01/report.md)。五轮沿用已有适配器，无新增训练。

**Phase 9.9**　[首位置纠错蒸馏](outputs/Spatial-OPSD-Lab/runs/phase99-01/report.md) · [复核与训练步骤](outputs/Spatial-OPSD-Lab/PHASE9.md)。把权重向定位困难的训练样本倾斜，在 120 张新底图上比较四种方法。教师纠错组双序正确率为 48.06%，均匀组为 45.56%，配对差值为 +2.50 个百分点，95% 区间 [+0.83, +4.44]。仅反向加权同样达到 48.06%。未确认教师可靠度的额外收益，也未观察到教师纠错组的六答全对率提升。

**Phase 9.6–9.8**　[单格替换](outputs/Spatial-OPSD-Lab/runs/phase96-01/report.md) · [信号验证](outputs/Spatial-OPSD-Lab/runs/phase97-01/report.md) · [门控训练](outputs/Spatial-OPSD-Lab/runs/phase98-01/report.md)。对右上和左下两类问题，双序模型先水平走比先垂直走多 52.50 个百分点跟随同行错误角。遮白目标与干扰角的敏感度差能识别这种位置依赖。用这一信号给首个回答位置加权，训练 4 组 × 3 个种子的 LoRA，空间门控相对均匀蒸馏的双序正确率提高 0.83 个百分点，95% 区间 [−0.83, +2.50]，尚未确认改善。

**Phase 9.5**　[内圈和外角干预](outputs/Spatial-OPSD-Lab/runs/phase95-01/index.html) · [训练与对照报告](outputs/Spatial-OPSD-Lab/runs/phase95-01/report.md)。固定三个随机种子和训练步数，比较混合尺寸、终点配比与教师门控。降低对错误外角的依赖没有带来内圈定位改善。另核查了门控与梯度裁剪的相互影响，以及教师裁图后的表现。

**Phase 9.4**　[交换外角和正确内格](outputs/Spatial-OPSD-Lab/runs/phase94-01/index.html) · [跨任务评测报告](outputs/Spatial-OPSD-Lab/runs/phase94-01/report.md)。在独立的 40 组 5×5 网格中，每图双序模型跟随错误外角数字的比例平均比基座高 29.17 个百分点。真实照片计数能力保留，水平定位表现有明显左右差异。

**Phase 9.3**　[同一个终点，两种走法](outputs/Spatial-OPSD-Lab/runs/phase93-01/index.html) · [完整对照与计算成本](outputs/Spatial-OPSD-Lab/runs/phase93-01/report.md)。160 张新图上基座双序都对 50 张（31.25%）。三种子平均同对同序为 48.75%，每图双序为 52.92%。后者相对基座高 21.67 个百分点。相对同对同序高 4.17 个百分点，训练回答数翻倍，增量主要来自一个种子。先把路径按规则换算成行列，基座单次读数为 160/160。

[打开交互页](outputs/Spatial-OPSD-Lab/runs/phase9-results/index.html) · [Phase 9 报告](outputs/Spatial-OPSD-Lab/runs/phase9-results/report.md) · [数据和复现说明](outputs/Spatial-OPSD-Lab/PHASE9.md)。

模型自由生成计数、坐标、物体名和手写数字。相同网格按行列定位答对 78/80，按两步方向移动只答对 25/80。随后让冻结基座按行列读图，学生用方向指令在线生成并通过反向 KL 学习。三次独立初始化在同一批 80 对新图上，配对都正确从 21 对提高到 46、47、47 对。测试覆盖固定 3×3 网格和八条路径，不能据此推出真实场景的训练收益。

## 早期 NYU 选项换序与梯度冲突实验

学生只看 RGB 图，教师额外读取两件物体的深度。我们让学生自己生成回答，再用教师给同一段回答打分。同一张图分别以两种选项顺序呈现。训练时若两个梯度方向冲突，实验组采用 [PCGrad](https://arxiv.org/abs/2001.06782) 调整方向，对照组直接累加。

**结论**　同图两次回答的梯度更协调了，学生的最终选择没有改善。训练只用了一个随机种子。这是 Qwen3-VL-2B-Instruct 上的小规模 LoRA 实验，原论文完整主表尚未复现。

## 如何看结果

[灰图校正与新场景验证](outputs/Spatial-OPSD-Lab/runs/phase87-01/index.html) · [完整报告](outputs/Spatial-OPSD-Lab/runs/phase87-01/report.md)。用 32 个开发场景锁定灰图校正强度后，新增 64 个独立场景和 4 对同题换图测试。基座与学生双序答对均为 54/64。完全扣除灰图分数的固定对照分别达到 58/64 和 57/64，但学生在开发集退步。另回看五个 BLINK 检查点、打乱灰图分数及分开计分两类回答格式。作品集不含图片或权重。

先打开 [Phase 8.6 泛化与视觉依赖](outputs/Spatial-OPSD-Lab/runs/phase86-01/index.html)，对照 [完整报告](outputs/Spatial-OPSD-Lab/runs/phase86-01/report.md)。固定七题训练第 512 步，BLINK 原顺序从 93/124 提高到 106/124。双序都对新增 17 题、失去 16 题，合计从 83/124 到 84/124。原顺序的 45 次改选均为 A→B，灰图同步改选。NYU 留出集双序都对维持 15/16。这次诊断说明，单一排列的准确率提升会掩盖换序不稳定和字母偏好变化。

打开 [7 道错题的训练与遗忘检查](outputs/Spatial-OPSD-Lab/runs/phase85-01/index.html)，选择第 512 步、开发集、任一排列改选。训练的 7 道题从 0/7 变为 7/7 双序都答对，开发集从 27/32 变为 28/32。两处改对的排列均转向 B，灰图下也偏向 B。筛题时用过答案，不能把这轮诊断当作无标签选题或稳定泛化的证据。[查看报告](outputs/Spatial-OPSD-Lab/runs/phase85-01/report.md)

[单题过拟合与换序测试](outputs/Spatial-OPSD-Lab/runs/phase84-01/report.md) 追踪原先在两种排列中都答错的 nyu-0036。先看 64 步的三组对照，再看 192 步的延长实验。这里测量对一张训练图的拟合，不能由此推断其他图片上的收益。

[三种 KL 对照](outputs/Spatial-OPSD-Lab/runs/phase83-01/report.md) 的三组均未改对开发集错题。混合 KL 组原错题正确项概率平均增加 0.211 个百分点。去掉单个场景 nyu-0305 后变为下降 0.172 个百分点。

先看 [Phase 8 错题对照页](outputs/Spatial-OPSD-Lab/runs/phase81-01/index.html) 和 [训练信号分析](outputs/Spatial-OPSD-Lab/runs/phase81-01/report.md)。PCGrad 组开发集首位置 KL 净降幅的 97.7% 来自原先答对的排列。8 个原本答错的排列来自 5 个场景，最终没有改对。

解压整个文件夹后打开 [交互页](outputs/Spatial-OPSD-Lab/runs/phase68-01/index.html)。选“训练集 · 稳定纠错题”，看 nyu-0036。这道题正确物体是桌子，普通组和投影组都还在选门。展示包省略原图，保留物体、预测和逐步梯度。

[实验报告](outputs/Spatial-OPSD-Lab/runs/phase68-01/report.md) · [训练实现](outputs/Spatial-OPSD-Lab/phase68_train.py) · [简历和面试讲解](outputs/Spatial-OPSD-Lab/INTERVIEW.md)

| 指标 | 基座 | 普通累加 | 同图 PCGrad |
|---|---:|---:|---:|
| 处理后同图梯度夹角大于 90° | — | 118/128 | 0/128 |
| 实际更新对两种排列均有利（一阶近似） | — | 38/128 | 89/128 |
| NYU 开发集两种排列均正确 | 27/32 | 27/32 | 27/32 |
| NYU 留出集正确 | 15/16 | 15/16 | 15/16 |
| BLINK 原顺序正确 | 93/124 | 93/124 | 93/124 |
| BLINK 两种显示顺序均正确 | 83/124 | 83/124 | 83/124 |

前两行的 128 是 24 个场景在 32 步中的累计出现次数。每步有 4 个场景，每个场景问两次。最后两行统计同一批题，保留图片中 A、B 标识的含义，仅交换选项文字的显示顺序。

另见 [14 个未用场景的复核](outputs/Spatial-OPSD-Lab/runs/phase812-01/report.md)。在这批小样本中两种模型都达到满分，无法区分增益。

## 离线复核

在解压后的根目录打开终端。Python 3.11 标准库即可，无需 GPU 或网络。

```shell
cd outputs/Spatial-OPSD-Lab
python -B phase910_report.py --check
python -B phase911_report.py --check
python -B phase912_report.py --check
python -B phase913_report.py --check
python -B phase914_report.py --check
python -B -m unittest test_phase910
python -B phase93_report.py --check
python -B -m unittest test_phase93
python -B phase9_report.py --check
python -B -m unittest test_phase9
python -B phase812.py check
python -B phase87_report.py --check
python -B -m unittest test_phase87
python -B phase86_report.py runs/phase86-01 --check
python -B -m unittest test_phase86
python -B verify_phase68.py
python -B phase81.py --check
python -B -m unittest test_phase81
```

三个命令依次输出 `All checks passed`、`Verified 6 files in phase81-01` 和 `OK`。检查覆盖原始日志与汇总的一致性、换序、平局和重复计数。无法独立验证模型权重或原始数据。

在安装了 Pillow 和 NumPy 的环境中，还可运行 `python -B phase83_report.py runs/phase83-01 --check`，从训练日志和原始预测重算三种 KL 的对照结果。

检查单题曲线只需 Python 标准库。执行 `python -B phase84_report.py runs/phase84-01 --check` 和 `python -B -m unittest test_phase84`。

## 可选的重新训练

包中包含本次实验代码及固定筛选记录，省略模型、LoRA 权重、数据集和 Python 环境。原实验使用 Windows、Python 3.11、PyTorch 2.14.1+cu126、Transformers 5.24.0、Pillow、NumPy、accelerate、safetensors 和 pyarrow。准备 NYU 数据还需 h5py。训练脚本会检查框架版本、训练数据和筛选文件，换环境后不保证数值完全一致。

以下命令接续上面的工作目录。提前准备好 Qwen3-VL-2B-Instruct（原路径 `D:/models/Qwen3-VL-2B-Instruct`）、NYU Depth V2 标注文件和 [BLINK Relative Depth 验证集](https://huggingface.co/datasets/BLINK-Benchmark/BLINK/blob/main/Relative_Depth/val-00000-of-00001.parquet)（存为 `../../work/blink-depth-val.parquet`）。按实际位置替换下方 NYU 路径。只在新解压的目录里执行，结果写入新目录。

```shell
python ../Spatial-OPSD-Native/nyu_rgbd_pilot.py prepare D:/data/nyu_depth_v2_labeled.mat runs/nyu-pilot
python expand_nyu.py --source D:/data/nyu_depth_v2_labeled.mat --out runs/nyu-128
python phase68_train.py runs/phase68-repeat
python phase68_eval.py runs/phase68-repeat
python phase68_external.py runs/phase68-repeat
python phase68_report.py runs/phase68-repeat
python phase83_train.py train runs/phase83-repeat
python phase83_train.py eval runs/phase83-repeat
python phase83_report.py runs/phase83-repeat
```

独立复跑时请在新目录查看新报告。Phase 8.3 的反向 KL 对照固定使用随包提供的 `runs/phase68-01` 普通组记录。只重跑 Phase 8.3 时无需 BLINK 或重新训练 Phase 6.8。

### 单独复跑 Phase 8.4

准备好模型和 `runs/nyu-128` 后即可运行下面的单图诊断。每条训练命令分别从基座出发，输出路径需尚未创建。报告会核对双序训练前 64 步是否一致，出现差异时应先检查两次训练轨迹。

```shell
python phase63_one.py --scene nyu-0036 --out runs/phase84-repeat/single
python phase63_one.py --scene nyu-0036 --swap-only --out runs/phase84-repeat/swapped
python phase63_one.py --scene nyu-0036 --paired --out runs/phase84-repeat/paired
python phase63_one.py --scene nyu-0036 --paired --steps 192 --out runs/phase84-repeat/long
python phase63_gradients.py runs/phase84-repeat
python phase84_transfer.py runs/phase84-repeat
python phase84_report.py runs/phase84-repeat
```

### 单独复跑 Phase 8.5

可在 `outputs/Spatial-OPSD-Lab` 中用标准库运行 `python -B -m unittest test_phase85`，或安装 Pillow 与 NumPy 后执行 `python -B phase85_report.py runs/phase85-01 --check` 复算原始预测。准备好基座模型和 `runs/nyu-128` 后可从头训练，四个检查点来自同一次连续训练。

```shell
python phase85_train.py runs/phase85-repeat
python phase85_report.py runs/phase85-repeat
```
