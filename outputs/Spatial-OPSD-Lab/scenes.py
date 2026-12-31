"""Deterministic, balanced synthetic stimuli for paired spatial probes."""
# 说明这个模块负责：确定性生成合成场景；生成左右、上下、距离三类空间问题；生成成对样本；渲染图像；保持每组选项在 A/B 上相对平衡。
import random #随机生成位置、颜色和配对顺序
from PIL import Image, ImageDraw #用于图像渲染.PIL.Image:创建和操作图像；PIL.ImageDraw:在图像上绘制形状和文本。

SIZE = 320
COLORS = {"red":"#e63232", "blue":"#235bdb", "green":"#159337",
          "orange":"#f49319", "purple":"#9234bf", "black":"#222222"}
TASKS = ("x", "y", "distance") # 生成左右x、上下y、距离distance三类空间问题，列表下标从0开始，x对应0，y对应1，distance对应2。
MODES = ("normal", "gray", "gray_plus", "normal_plus", "priv", "wrong") # normal:正常模式；gray:灰度模式；gray_plus:灰度模式+无法判断选项；normal_plus:正常模式+无法判断选项；priv:提供辅助中心估计；wrong:提供错误的辅助中心估计。
SEED = 20261223 #默认随机种子。使用相同种子和参数时，场景生成过程可以复现

# 计算两个二维坐标的平方欧氏距离。
# 比较距离时无需开平方，因为平方距离的大小顺序与欧氏距离相同。
def squared(a, b):
    return sum((x-y)**2 for x,y in zip(a,b))

def samples(n=16, seed=SEED):
    # n 是每个任务生成的图对数；必须至少为 4 且为 4 的倍数，任务是空间判断类型，图对是一组包含两张图的配对场景，即把目标和参照方块的坐标互换，问题和选项保持不变。
    # 以使简单/困难、奇偶选项等交替规则落在完整平衡周期中。 
    if n < 4 or n % 4:
        raise ValueError("Pairs per task must be a positive multiple of four")
    # 固定的独立随机数生成器保证相同种子下的场景可以复现。
    rng = random.Random(seed)
    for task in TASKS:
        for i in range(n):
            # target/ref 是比较对象；anchor 是距离任务锚点；extra 是难图干扰物。
            target, ref, anchor, extra1, extra2, extra3 = rng.sample(list(COLORS), 6) #从列表中随机抽取6个不同的颜色作为目标、参照、锚点（距离比较时作为固定参照的那个方块）和干扰物。
            # i 相邻两个场景为一组：easy、easy、hard、hard 循环。
            hard = bool((i // 2) % 2) #布尔值是True或False，表示当前场景是否为困难模式。每两个场景为一组，前两个为简单模式，后两个为困难模式。
            while True:   #不断生成随机方块位置，直到位置符合任务难度要求
                # 前三个位置分别是目标、参照、锚点；后三个是干扰物。
                pts = [(rng.randint(30,289),rng.randint(30,289)) for _ in range(6)] #随机生成6个方块的中心坐标，范围在30到289之间，确保方块不会超出图像边界。
                # 任意两个方块中心距离小于 56 像素时视为过近，重新生成全部位置。
                if any(squared(a,b)<56**2 for k,a in enumerate(pts) for b in pts[:k]):
                    continue #continue表示放弃这次生成，重新开始while循环，生成新的随机位置。
                p,q,r = pts[:3] #取前三个位置作为目标、参照和锚点的坐标。
                # 对距离任务比较到锚点的欧氏距离；对坐标任务比较 x 或 y。
                if task == "distance":
                    v,w = squared(p,r)**.5, squared(q,r)**.5 #v：目标到锚点的欧式距离，w：参照到锚点的欧式距离，**.5表示开平方。
                else:
                    # TASKS.index("x") == 0 对应 x；"y" == 1 对应 y。
                    idx = TASKS.index(task) #获取任务在TASKS列表中的索引，把任务名转换成坐标索引，0表示x坐标，1表示y坐标。
                    v,w = p[idx],q[idx]
                # 难图要求候选差值为 12 至 35 像素，易图要求至少相差 95 像素。
                if (12 <= abs(v-w) <= 35 if hard else abs(v-w) >= 95):
                    break
            # 随机交换成对的初始成员，避免 target/ref 始终固定在相同的视觉侧。
            # 成对关系不由文件名编码，而是由这里的随机逻辑决定。
            if rng.getrandbits(1): #getrandbits(1)随机返回0或1，1交换，0不交换。
                p,q = q,p
            if task == "distance":
                question = f"Which square's center is closer to the center of the {anchor} square?"
                options = [target, ref]
            else:
                axis = "horizontal" if task=="x" else "vertical"
                question = (f"Compare the {axis} positions of the centers. "
                            f"Where is the {target} square relative to the {ref} square?")
                options = ["Left","Right"] if task=="x" else ["Above","Below"]
            # 奇数 i 反转选项顺序，使自然语言答案在 A/B 字母之间相对平衡。
            if i%2:
                options.reverse() #奇数位置反转选项顺序，反转的是自然语言选项顺序，并不是答案本身（反转答案本身是故意做错）
            # 距离图额外保留锚点；难图额外保留三个干扰物方块。
            fixed = {anchor:r} if task=="distance" else {} #确定哪些方块保留在图中，距离任务保留锚点及其坐标，{}空字典表示左右和上下任务不保留额外方块
            if hard:
                fixed.update(dict(zip((extra1,extra2,extra3),pts[3:]))) #如果是困难模式，更新fixed字典，添加三个干扰物方块及其坐标。
            pair = f"{task}-{i:03d}" #生成当前场景的唯一标识符，格式为“任务名-三位数编号”，例如“x-001”表示第1个左右任务场景。
            # 每个 pair 同时生成两张图：p/q 互换，问题和选项保持不变，
            # 因而成对标签通常相反，可用于检验相对位置是否被真正理解。
            for j,(a,b) in enumerate(((p,q),(q,p))): #(p,q)是元组；表示同一个图对生成两张图；j=0和j=1分别对应两张图。
                if task=="distance":
                    answer = target if squared(a,r)<squared(b,r) else ref
                elif task=="x":
                    answer = "Left" if a[0]<b[0] else "Right"
                else:
                    answer = "Above" if a[1]<b[1] else "Below" #坐标的纵轴是向下增加的，所以 a[1]<b[1] 表示 a 在 b 上方。
                # gold 根据当前选项顺序，将自然语言答案映射为字母 A 或 B。
                #yield会把一个值产出给调用者，但不会立刻结束整个函数，下一次迭代时会从这里继续执行。这里生成一个字典，包含场景的所有信息，包括 id、pair、task、level、target、ref、centers、question、options 和 gold。
                #yield dict：创建一个字典，并把它作为本次迭代的结果产出
                yield dict(id=f"{pair}-{j}",pair=pair,task=task,level="hard" if hard else "easy",
                           target=target,ref=ref,centers={target:a,ref:b,**fixed},
                           question=question,options=options,gold="AB"[options.index(answer)]) #options.index(answer)找出答案在选项中的位置

def render(s, gray=False): #s是一个场景字典，gray是一个布尔值，表示是否只生成灰色背景图像。
    """将场景字典渲染（转换）为 320x320 RGB 图像。

    gray=True 时只生成纯灰背景，不绘制任何方块。
    """
    #Image.new 的参数顺序是：模式、大小、颜色。模式为 "RGB" 表示创建一个 RGB 图像，大小为 (SIZE, SIZE) 表示图像的宽度和高度均为 SIZE 像素，颜色为 (128, 128, 128) 表示灰色背景，第三个参数是整张图的初始填充颜色
    img=Image.new("RGB",(SIZE,SIZE),(128,128,128) if gray else "white") #创建一个新的RGB图像，大小为320x320像素，如果gray为True，则背景为灰色(128,128,128)，否则为白色。
    if not gray: #只在正常模式绘制方块
        draw=ImageDraw.Draw(img) #创建画笔
        # (x,y) 是方块中心，以中心向外各扩展 17 像素得到矩形边界。
        for name,(x,y) in s["centers"].items():  #遍历场景字典中的每个方块名称和其中心坐标，绘制方块。
            draw.rectangle((x-17,y-17,x+17,y+17),fill=COLORS[name]) #绘制一个矩形，左上角坐标为(x-17,y-17)，右下角坐标为(x+17,y+17)，填充颜色为COLORS字典中对应方块名称的颜色。
    return img

#根据场景生成发送给模型的文本问题，并限制允许回答的首字母
def prompt(s, mode): #s是一个场景字典，mode是一个字符串，表示当前的模式。
    """生成文本提示，并返回当前模式允许的首 token 选项字母。"""
    if mode not in MODES: #检查模式是否有效
        raise ValueError(mode) #raise用于主动抛出异常，ValueError表示值错误，mode是错误的模式值。
    t=s["question"]+"\n" #将场景字典中的问题文本添加到提示字符串 t 中，并换行。
    if mode in ("priv","wrong"): #只有这两个模式才提供方块的中心坐标
        
        centers=s["centers"].copy()# 复制坐标，避免 priv/wrong 模式修改原始场景字典。
        a,b=s["target"],s["ref"]
        if mode=="wrong":  # wrong 模式只交换 target/ref 的坐标，锚点和干扰物坐标不变。
           
            centers[a],centers[b]=centers[b],centers[a]
        t+="Auxiliary center estimates in pixels (x increases right, y increases down): "
        #join将多个字符串元素用指定分隔符链接成一个字符串
        t+=", ".join(f"{k}=({x},{y})" for k,(x,y) in sorted(centers.items()))+".\n" #sorted按方块名称排序
    # _plus 模式增加 C；灰图要求 C 为正确答案，正常图通常不应选择 C。
    options=s["options"]+(["Cannot determine from the image"] if mode.endswith("_plus") else []) #只有plus模式才增加选项 C，表示无法从图像中判断。
    t+="\n".join(f"{letter}. {v}" for letter,v in zip("ABC",options)) #zip("ABC",options)将字母 A/B/C 与选项文本配对，生成提示字符串 t 的选项部分，每个选项占一行。
    # 第二个返回值限制模型首 token，只允许当前选项对应的 A/B/C。
    return t+"\nReply with the option letter only.", "ABC"[:len(options)] #"ABC"[:len(options)]表示截取对应长度
