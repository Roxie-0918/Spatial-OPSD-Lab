# Phase 9　非选择题评测与位置提示自蒸馏

## Phase 9.13–9.14　工具辅助定位能否迁移到新路径？

[长输出与解析复查](runs/phase913-01/report.md) · [独立长路径结果](runs/phase914-01/report.md) · [逐题记录](runs/phase914-01/per_group.csv)

1. [9.13 生成](phase913_run.py) 延长 9.12 的文本输出上限，并保留一个带固定回答开头的短输出对照。[解析规则](phase913_design.py) 不从解释中搜索答案。[事后复查](phase913_replay.py) 只去掉末行开头的一个 ✅，保留旧评分并按新坐标重新执行工具。[计分](phase913_report.py) 核对新旧输出开头及裁图哈希。9.13 的 32 条指令在四个模型间复用。
2. [9.14 设计](phase914_design.py) 先固定解析器，再取 32 条新路径，另抽 832 个未使用过的手写字形。[推理](phase914_run.py) 在文字规划和整图直接作答时都允许生成 512 个 token。只有工具分支获得精确起点行列和尺寸、已知网格边界及一次单格读数机会。另把预测位置旋转 180° 做对照。[计分](phase914_report.py) 检查每次选择的格子、像素摘要、终止条件、无效格式、坐标错误及读数错误。

离线复算无需模型。在本目录执行以下命令。

```shell
python -B phase913_report.py --check
python -B phase914_report.py --check
python -B -m unittest test_phase910
```

有完整数据与适配器时，在 9.12 之后依次运行 `phase913_run.py`、`phase913_replay.py`、`phase913_report.py`、`phase914_run.py`、`phase914_report.py`。9.13 长文本批量为 32，在 8 GiB 显卡上出现过显存分配重试，最后成功保存了全部输出。9.14 批量为 8。推理条件已经写进各轮协议。

## Phase 9.10–9.12　跨任务验证和错误定位

[跨任务结果](runs/phase910-01/report.md) · [提示与单格干预](runs/phase911-01/report.md) · [规划和裁图](runs/phase912-01/report.md) · [逐格复查](runs/phase912-01/index.html)

### 在完整项目或离线包复核

在本目录执行。只需要 Python 标准库。三个检查从原始回答重新计分，检查脚本及数据摘要、样本配对、协议和输出文件。离线包不含原始图片和权重，不能重跑模型前向或独立验证图像像素。

```shell
python -B phase910_report.py --check
python -B phase911_report.py --check
python -B phase912_report.py --check
python -B -m unittest test_phase910
```

1. [9.10 设计](phase910_design.py) 和 [数据](phase910_data.py) 构造共享中心九格的两种尺寸，加载既有 NYU、COCO128 和 CountBenchQA。用 [推理](phase910_run.py) 逐个切换 13 个配置。[审计](phase910_audit.py) 和 [报告](phase910_report.py) 核对训练记录和预测。主指标为 5×5 内圈两图都对。计数分母是 491 题，重采样按 485 个图片文件哈希分组。
2. [9.11 设计](phase911_design.py) 把交换两个数字改成单格替换，分别操纵目标、错误外角和对面角。[推理](phase911_run.py) 复用基座和三个纠错适配器，5 种提示 × 4 张图 × 80 组 × 4 个模型。[报告](phase911_report.py) 独立检查目标跟随和错误外角跟随。格式有效交集分析是看过部分回答后追加的。
3. [9.12 设计](phase912_design.py) 与 [推理](phase912_run.py) 将 9.11 的两步指令分别交给文本规划器和已知网格规则。前者按生成的行列裁图，后者按程序计算的行列裁图。直接裁中心九格的条件不使用终点。[报告](phase912_report.py) 检查预测裁图与规则裁图的一致性。交互页从实际输出和网格位置记录生成，只重绘数字示意。

### 本机重新运行

在完整工作区的副本中复跑。需要 9.8、9.9 的适配器和训练记录、本机基座、原始 MNIST 和照片数据。新目录按 9.10、9.11、9.12 顺序运行，每步推理后运行对应报告脚本，不加 `--check`。运行脚本检查已有文件，跳过已核验的完整批次。若想从零推理，在不含这三个输出目录的副本中运行，保留原始实验目录供比对。

```shell
python -B phase910_run.py
python -B phase910_report.py
python -B phase911_run.py
python -B phase911_report.py
python -B phase912_run.py
python -B phase912_report.py
```

9.9 的主指标要求同图双序都对，9.10 要求两张互换图都对，9.11 和 9.12 要求原图和只改一格的图都对。三组测试使用的字形和操作并不相同。9.12 沿用 9.11 图片，仅用于诊断。

## Phase 9.9　给定位困难的样本更多训练权重

[实验结果](runs/phase99-01/report.md) · [协议](runs/phase99-01/protocol.json) · [训练权重分配](runs/phase99-01/exposure.csv)

9.8 的正向空间组更偏向已能正确定位的样本。9.9 比较两种纠错方式。反向组优先学习对目标位置不敏感的题。教师纠错组还会降低教师缺乏把握、或依赖错误位置的题的优先级。主比较在训练前指定为教师纠错减均匀蒸馏的原图双序正确率。其余对照只作辅助分析。

### 复核已有结果

在本目录执行下列命令，仅使用 Python 标准库。离线代码从输出文本重新计分，复核字形互斥、训练批次、权重、反向 KL 的加权方式、事后分类和配对统计。原始全词表分布未打包，无法只靠文本独立重算模型前向。

```shell
python -B phase98_report.py --check
python -B phase99_report.py --check
python -B -m unittest test_phase99
```

### 计算规则和脚本

1. [phase99_design.py](phase99_design.py) 固定训练预算、三组种子、主要指标和分层重采样规则。新测试底图 120 张，四个终点各 30 张。每个数字在每种终点的目标和替换项各出现三次。1,200 个新字形与此前 9,200 个字形互斥。
2. [phase99_train.py](phase99_train.py) 从相同基座和初始化训练六个新 LoRA。令 S 为目标遮挡的 TV 减三个干扰角遮挡的平均 TV。反向优先级为 (1 − S) / 2，教师纠错优先级再乘教师可靠度 R。R 等于教师最高 token 概率乘目标遮挡 TV，再乘 (1 − 干扰角平均 TV)。三项都来自冻结教师。计算权重时在每批四条回答之间排序，分配 0.5 到 1.5 的权重，并列取均值。高优先级获得较大权重。梯度仅来自首位置全词表反向 KL。
3. [phase99_post.py](phase99_post.py) 在检查全部最终权重后重新生成训练标签，逐图核对像素哈希，另存事后核查记录。训练脚本不读取这些答案。教师答错指首 token 与目标数字不符。教师对学生错以当次更新前的学生作答为准。
4. [phase99_eval.py](phase99_eval.py) 重用 9.8 的均匀和正向组末步权重，连同新模型和基座逐个推理。三种图片输入、两种顺序、13 组权重共 9,360 条独立生成记录。无答案候选，不使用教师提示或门控。
5. [phase99_audit.py](phase99_audit.py) 检查训练日志，按 MNIST 首次出现的类别顺序独立重放构图随机数。[phase99_report.py](phase99_report.py) 汇总全部指标和新增、丢失的正确样本数。比较单位是底图，不能把多个种子或六次作答当作独立样本。

### 新训练

完整工作区需有本地基座、四个 MNIST 压缩文件、前序运行清单、9.8 的均匀和正向空间组各三个适配器。在独立副本的新 9.9 输出目录下运行。已完成的模型会跳过，训练没有半轮续训功能。

```shell
python -B -u phase99_train.py
python -B -u phase99_eval.py
python -B phase99_post.py
python -B phase99_report.py
```

9.8 归档后，phase9_data.py 增加了学习注释。保留原脚本快照 [phase98_data.py.txt](snapshots/phase98_data.py.txt) 供核验。复核会检查原快照哈希、当前文件的非注释 token 和语法树。旧的 9.8 GPU 评测入口仍按原始字节校验，整套重跑时请在独立副本中使用当时的快照。

## Phase 9.6–9.8　先诊断位置依赖，再检验门控

[单格替换](runs/phase96-01/report.md) · [开发集排序](runs/phase97-01/report.md) · [四组训练与留出评测](runs/phase98-01/report.md)

在 Spatial-OPSD-Lab 目录运行。以下命令只用 Python 标准库，按原始回答和日志重新计分。若目录保留了本地 9.8 权重，还核对权重文件哈希。作品集压缩包只含代码和文本结果。

```shell
python -B phase96_report.py --check
python -B phase97_report.py --check
python -B phase98_report.py --check
python -B -m unittest test_phase98
```

### 新数据和检验目标

在已有 7,200 个字形哈希之外，再抽取 2,000 个 MNIST 测试字形。每张底图从十个数字中拿出一个作为替换项，剩余九个数字各出现一次。每个终点、每种数字在构图时均衡。三份清单在第一次评测前同时写入 [9.6 协议](runs/phase96-01/protocol.json)。训练复用 9.1 的 120 对图，不从这三份样本挑题。

|阶段|新底图|操作|关键文件|
|---|---:|---|---|
|9.6|80|两种指令顺序，每次仅替换一个角。主要看右上、左下题的同行错误角跟随率差|[构图和生成](phase96_eval.py)、[计分](phase96_report.py)|
|9.7|40|用遮白引起的概率变化预测替换数字时的跟随行为|[首位置分布](phase97_probe.py)、[排序评测](phase97_report.py)|
|9.8|80|四种方法各三个种子，原图双序都对为空间门控对均匀组的主要指标|[权重](phase98_design.py)、[缓存](phase98_cache.py)、[训练](phase98_train.py)、[推理](phase98_eval.py)、[审计](phase98_report.py)|

9.7 用全词表分布的总变差距离 TV = ½ Σ |p − q|。空间分数等于目标格被遮白时的 TV 减去另外三角各自被遮白时的平均 TV。位置由移动指令推导。原图–灰图 KL 衡量整体视觉敏感度。可区分这两种信号，是因为单独改变某个角能够检验模型是否依赖正确位置。

9.8 只在第一个回答位置优化反向 KL。该位置没有学生生成的历史前缀，等价于对下一 token 分布做一次蒸馏。每步对当前学生四条回答的信号做批内排名，权重从 0.5 到 1.5，并列取平均，均值恒为 1。所有组都计算全部信号。数字标签用于构图和评测，教师提示仅含行列。首 token 的熵和 KL 均在整个词表上计算。评测时不使用行列教师、遮白探测或门控。

### 在完整工作区复跑

只在独立副本的新输出目录中进行整套重跑，保留前序阶段。需要 9.1 同对同序和 9.3 双序的六份适配器、前序清单、MNIST 的四个 gzip 文件及本地 Qwen3-VL-2B-Instruct。基座位置取自本地 8.5 的 step512/config.json。9.8 使用基座重新初始化 LoRA，不加载上述适配器。仅有压缩包时可做离线复核。

```shell
python -B -u phase96_eval.py
python -B phase96_report.py
python -B -u phase97_probe.py
python -B phase97_report.py
python -B -u phase98_train.py
python -B -u phase98_eval.py
python -B phase98_report.py
```

9.8 训练只临时缓存冻结前缀、位置编码等输入和冻结教师输出。每批缓存均与完整前向逐值比对，最后八层和输出头随当前学生重新前向，每个检查点另复核第一批。临时目录退出时自动清理。此实现依赖本地 Qwen3-VL 解码器接口。训练脚本会复核并跳过已完成的模型，没有保存半轮优化器状态。评测仅在全部模型都有最终权重时执行。

## Phase 9.5　混合尺寸、门控及教师裁图

[指标与实验边界](runs/phase95-01/report.md) · [逐图对照](runs/phase95-01/index.html) · [训练审计](runs/phase95-01/training.csv)

在本目录复核已保存的训练轨迹和评估结果只需 Python 标准库。复核不重新加载模型，不读取原始图像。

```shell
python -B phase95_report.py --check
python -B -m unittest test_phase95
```

完整重跑需要独立副本、此前 Phase 9 至 9.4 的记录、原训练的三个最终适配器、基座和四个 MNIST 文件。使用下方相同的 PyTorch 环境，开始前副本中应没有 runs/phase95-01。请保留原有结果。按顺序运行以下命令。

```shell
python -B phase95_train.py
python -B phase95_eval.py
python -B phase95_post.py
python -B phase95_diagnose.py
python -B phase95_crop.py
python -B phase95_report.py
```

1. **训练与主对照**　A 沿用原训练，B、C、D 的训练见 phase95_train.py。三种子 913、916、917，使用相同初始化和更新顺序。B 在原图外增加一圈数字，C 把 30 对内圈题换成外角题，D 在 C 上进行门控。权重由冻结教师在目标交换与无关交换下的首 Token 分布计算。按题型归一化，D 在梯度裁剪前乘权重。文件 gate.json 保存了所有权重和原始分数。
2. **测试集**　phase95_eval.py 的 prepare 使用种子 9507，事先确定两项主指标和 40 组题，每组 12 次推理。所有模型固定最终权重，评测时不选最优种子。每格标签仅用于构图与评测，学生未获得候选项。训练与测试共用的题型不代表全新推理模板。
3. **追加对照**　观察到 D 首个种子的梯度全部达到裁剪阈值，追加 E，在裁剪后、AdamW 更新前加权。主实验结束后对冻结教师的输入做三种诊断。F 在 C 的内圈题上给教师中心九格并重算行列，其余输入、学生可见内容和训练预算保持不变。E、F 单列为探索性结果。
4. **阅读顺序**　先从 phase95_data.py 的 training 看配对构造，再看 phase95_train.py 的 gates 和 fit，以及 phase95_report.py 的 measure。训练日志的 loss 保留加权前的逐 Token 均值。D 的 grad_norm 是加权后的裁剪前范数，E 的 grad_norm 是加权前的裁剪前范数。每个实验的训练状态和回答都在独立文件中，离线作品集省略原始权重与手写图片。

原始训练记录固定了 phase9_data.py 的逐字节校验值。学习注释会改变文件哈希。复核遇到此情况时，先核对 snapshots/phase9_data.py.txt 与原训练记录的 SHA-256，再检查当前文件的代码词元和语法树；若改变可执行逻辑则拒绝复核。

## Phase 9.4　跨任务和复杂路径

[结果与边界](runs/phase94-01/report.md) · [逐图复核](runs/phase94-01/index.html)

在本目录用 Python 标准库离线复核，不需要原始数据或 GPU。

```shell
python -B phase94_report.py --check
python -B -m unittest test_phase94
```

从头跑推理需在独立副本中新建实验，保留前序实验的训练目录、原始数据和权重，确保 runs/phase94-01 尚不存在。使用前序 Qwen3-VL-2B-Instruct 环境及下方列出的数据。固定 913、916、917 三个训练种子下三种方法的最后一步权重，不做新训练。计数保留基座和同对同序的既有输出，验证输入一致后补跑六个适配器。其余任务重跑基座和九个适配器。按顺序运行以下命令。

```shell
python -B phase94_infer.py count
python -B phase94_infer.py grid
python -B phase94_corner.py
python -B phase94_coco.py
python -B phase94_confirm.py
python -B phase94_report.py
```

主实验数据种子 9401。两步和绕行四步使用同一张图、同一终点。内圈三步题终点在中心相邻位置，5×5 外角四步题终点在外角。直接坐标提示单独生成。原有训练生成器的终点选择见 phase9_data.py 第 66 行，仅含四角。新增数据见 phase94_grids.py。

探索阶段仅改变外角。随后独立复核用种子 9497，将六个被干预位置的数字设为互不相同，四张图共享相同字形和指令，三种交换分别影响同方向外角、另外两个外角、正确内格。输入和评测约定在生成回答前保存到 confirm-plan.json。主实验和复核各占 1,000 个未使用的手写字形。两阶段样本选择不同，分开统计。交互页默认展示独立复核，建议先在第 1 对图上切换三种交换方式。

## 等价路径换序对照

[两步指令对照报告](runs/phase93-01/report.md) · [同一张图的四种模型输出](runs/phase93-01/index.html)

两次新增实验都复用原来的训练图。Phase 9.2 每对两张图分别给两种走法，每步两条回答。Phase 9.3 每张图都给两种走法，每步四条回答。三个种子逐一匹配原训练的初始化和批次顺序，均固定使用最终检查点。Phase 9.2 新增 40 对图；后续对照另设 80 对全新网格，避免用前 40 对图评判后续方案。已保留两次实验各自的预设条件与结果，不能把两个测试集的数字直接相减。

本地从日志复核用 `python -B phase93_report.py --check` 与 `python -B -m unittest test_phase93`。在已有 Phase 9 三套原始权重和训练文件、尚未建立新实验输出目录的独立副本中，可用下列命令从头运行换序对照。

```shell
python -B phase92_train.py 913
python -B phase92_train.py 916
python -B phase92_train.py 917
python -B phase93_train.py 913
python -B phase93_train.py 916
python -B phase93_train.py 917
python -B phase93_reference.py
python -B phase93_report.py
```

[查看结果](runs/phase9-results/report.md) · [逐图复查](runs/phase9-results/index.html) · [每种训练条件](runs/phase9-route-01/plan.json)

## 复核结果

在本目录执行以下命令。只需 Python 3.11 或更新的标准库，不读权重或图像。代码核对输出摘要、训练步数、样本身份、基座回答与计分规则。复核只能从日志重算，无法证明每次硬件推理完全相同。

```shell
python -B phase9_report.py --check
python -B -m unittest test_phase9
```

## 数据来源和范围

- [CountBenchQA](https://huggingface.co/datasets/vikhyatk/CountBenchQA) 取版本 76d600309e9d6147bd3713b4cd431518ac1206c8 的 test 全集，保存在工作区 work/countbench.parquet。只读取问题和图像作为模型输入，number 字段只用于评分。原图按比例缩小，长边不超过 512 像素。按行报告，并附重复问题检查。
- [MNIST](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py) 取 torchvision 下载地址中的四个 gzip 文件，放在工作区 work 下。九个手写字形组成一张图，格子中没有印刷坐标。项目生成问题和配对图，不能称为 MNIST 官方空间推理榜单。训练、预实验和最终测试按原始字形像素哈希互斥。两张配对图有意复用九个字形，交换目标和另一行的一个位置。
- [COCO128](https://www.kaggle.com/datasets/ultralytics/coco128) 使用 Ultralytics 的 Kaggle 压缩包 work/coco128-kaggle.zip 和 [类别表](https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/cfg/datasets/coco128.yaml) work/coco-names.yaml。只用相同类别在图中恰有一个实例、面积比例至少 0.03、最短归一化边长至少 0.09、中心距竖直中线至少 0.10 的框。每张图取符合条件的最大框。水平镜像后目标横坐标等于 1000 减去原值。COCO128 是 COCO 训练图子集，属于任务诊断，不保证基础模型预训练时没见过。
- 数字与坐标不提供答案范围内的候选项。COCO 仅告知坐标规范。源文件校验值见 [计数协议](runs/phase9-count-01/protocol.json)、[网格协议](runs/phase9-grid-01/protocol.json)、[定位协议](runs/phase9-coco-01/protocol.json) 和训练计划。压缩作品集不打包原始数据或模型。

## 训练与对照

1. 原始基座和第 512 步 NYU LoRA 跑四组诊断。计数、位置和直接识别按各自的格式评分。框转中心点与词名归并均为看到输出后补充的诊断，和严格计分分列。
2. 选用全新的 120 对训练网格，独立训练三个 LoRA。学生按方向指令贪心生成。教师关闭 LoRA 并使用相同行列转换规则，对学生生成序列逐位置计算概率。只使用完整词表上的反向 KL，不把标签拼进提示或作为交叉熵目标。使用数字标签构造和平衡网格。三轮共用一份测试集，不能把种子当成新增测试数据。
3. 在 80 对新网格上分别生成方向回答、改写回答和行列回答。每对测试题必须两张图都完全答对才记 1。追加同图路径换序及真实图片计数回测。改写问题的输出上限是 6 个 token，非单个数字均算错。
4. 对比行列直接提示时应注意，方向转坐标只用文本就可以算出。该任务不要求部署时使用不可获得的深度传感器信息。这里检验的是学生能否把显式中间步骤学到自身参数里。

## 重跑推理和训练

使用项目已有的 Qwen3-VL-2B-Instruct PyTorch 环境，另需 Pillow 和 pyarrow。数据位于项目根目录 work，模型路径来自此前训练配置。完整重跑还需要此前 NYU 第 512 步的适配器。下列命令用于独立副本中的新输出目录，保留原始日志以便对照。后三次训练都只使用基座初始化。

```shell
python -B phase9_infer.py count runs/phase9-count-01
python -B phase9_infer.py grid runs/phase9-grid-01
python -B phase9_infer.py coco runs/phase9-coco-01
python -B -c "from phase9_infer import run,Path; run('horizontal',Path('runs/phase9-horizontal-01'),4)"
python -B phase9_route.py runs/phase9-route-01
python -B phase9_repeat.py 916
python -B phase9_repeat.py 917
python -B phase9_gallery.py
python -B phase9_positions.py
python -B phase9_order.py
python -B phase9_retention.py
python -B phase9_report.py
```

脚本中带数字的词面和标注框都来自任务设计。交互页默认根据字形标签重绘，可勾选本机原图核对。格子高亮仅表示生成数字所在位置，不代表注意力。
