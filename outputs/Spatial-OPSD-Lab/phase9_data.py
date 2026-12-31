"""Reproducible free-response spatial tasks from public images. No model selection."""
import gzip #处理gzip压缩文件的模块
import hashlib #计算哈希值的模块
import io #在内存中读写数据
import random #生成随机数或随机选择内容
import re #使用正则表达式查找、匹配文本
import struct #按指定格式读取或组织二进制数据
from collections import Counter,defaultdict #Counter：统计元素出现次数，defaultdict：一种字典；访问不存在的键时，会自动创建默认值
from pathlib import Path #导入 Path，用于创建和组合文件路径
from zipfile import ZipFile #从标准库的 zipfile 模块导入 ZipFile，用于读取或处理 ZIP 压缩包
from PIL import Image, ImageDraw, ImageOps
from phase87_lock import LAB, require, sha

WORK = LAB.parents[1]/"work" #最终 WORK 指向数据文件所在的 work 目录
MNIST = {"t10k-images-idx3-ubyte.gz":"8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
         "t10k-labels-idx1-ubyte.gz":"f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6"}
SEED = 902
TASKS = ("locate","route","readrow","crop")
#locate：找出网格中指定位置的数字；route：从网格中心出发，按指定方向移动，找出最终位置的数字；resdrow：读出指定行的数字；crop：裁剪出指定位置的数字图像，并识别数字。

# 计算图像像素内容的 SHA256 哈希值，用于唯一标识图像内容，避免重复处理相同图像。
def image_sha(img):
    return hashlib.sha256(img.tobytes()).hexdigest()


def render(values,tiles): #values：网格中九个格子的数字；tiles：每个数字对应的图像
    # Each cell holds one distinct handwritten digit; no text labels or candidate lists.
    grid = Image.new("RGB",(336,336),"white") #创建一个新的 RGB 图像，大小为 336x336 像素，背景为白色
    draw = ImageDraw.Draw(grid)
    for k in range(1,3):#画两条竖线，两条横线，形成 3x3 网格，每格是112×112像素
        draw.line((112*k,0,112*k,335),fill="#9ca8ad",width=2)
        draw.line((0,112*k,335,112*k),fill="#9ca8ad",width=2)
    for j,v in enumerate(values): #enumerate(values) 同时给出每个元素的下标 j 和数字 v
        grid.paste(tiles[v],(112*(j%3)+14,112*(j//3)+14)) #+14 是为了让数字图像在每个格子中居中显示，避免贴边；tiles[v] 取出数字 v 对应的小图，并将它贴到网格中
    return grid


def grid_items(seed=SEED, pairs=40, train=False, exclude=(), selected=None): #定义一个生成网格样本的函数，返回一个生成器，生成指定数量的网格样本。seed：随机种子，pairs：生成的样本对数，train：是否使用训练集，exclude：排除的图像哈希值，selected：已选择的图像哈希值集合。
    if train:
        train_files = {"train-images-idx3-ubyte.gz":"f68b3c2dcbeaaa9fbdd348bbdeb94873",
                       "train-labels-idx1-ubyte.gz":"d53e105ee54ea40749a09fcbcd1e9432"}
        for name,digest in train_files.items():
            require(hashlib.md5((WORK/name).read_bytes(),usedforsecurity=False).hexdigest()==digest,name)
        files,n = train_files,60000
    else:
        for name,digest in MNIST.items():
            require(sha(WORK/name)==digest,name)
        files,n = MNIST,10000
    images,labels = [gzip.decompress((WORK/name).read_bytes()) for name in files]
    require(struct.unpack(">IIII",images[:16])==(2051,n,28,28) and
            struct.unpack(">II",labels[:8])==(2049,n) and len(images)==16+784*n and len(labels)==n+8,"IDX")
    rng = random.Random(seed)
    require(pairs%10==0,"Balanced groups of 10")
    pools = defaultdict(list)
    for i,digit in enumerate(labels[8:]):
        pools[digit].append(i)
    for pool in pools.values():
        rng.shuffle(pool)
    goals = []
    for _ in range(pairs//10):
        perm = rng.sample(range(10),10)
        goals.extend(zip(perm,perm[1:]+perm[:1]))
    rng.shuffle(goals)
    for i,(a,b) in enumerate(goals):
        # Both variants have the same nine distinct digit instances. Only two cells move.
        others = rng.sample([v for v in range(10) if v not in (a,b)],7)
        target = [0,2,6,8][i%4]
        y,x = divmod(target,3)
        swap = rng.choice([k for k in range(9) if k//3!=y and k!=4])
        values = [a if j==target else b if j==swap else others.pop() for j in range(9)]
        tiles = {}
        for digit in values:
            while True:
                j = pools[digit].pop()
                pixels = images[16+784*j:16+784*(j+1)]
                digest = hashlib.sha256(pixels).hexdigest()
                if digest not in exclude and (selected is None or digest not in selected):
                    break
            if selected is not None:
                selected.add(digest)
            tile = Image.frombytes("L",(28,28),pixels)
            tiles[digit] = ImageOps.invert(tile).resize((84,84),Image.Resampling.BICUBIC).convert("RGB")
        first,second = ("up" if y==0 else "down"),("left" if x==0 else "right")
        if (i//4)%2:
            first,second = second,first
        for variant in range(2):
            img = render(values,tiles)
            prompt = dict(locate=f"What handwritten digit is in row {y+1}, column {x+1} of the grid? Count rows from the top and columns from the left, starting at 1. Reply with the digit only.",
                          route=f"Start at the center cell of the grid. Move one cell {first}, then one cell {second}. What digit is in the final cell? Reply with the digit only.",
                          readrow=f"Read row {y+1} from the top of this grid, left to right. Reply with the three digits together with no spaces. Preserve any leading zeros.",
                          crop="What handwritten digit is shown? Reply with the digit only.")
            require(values[target]==(a if variant==0 else b),"Counterfactual failed")
            for task in TASKS:
                gold = str(values[target]) if task!="readrow" else "".join(map(str,values[3*y:3*y+3]))
                view = tiles[values[target]].resize((168,168),Image.Resampling.BICUBIC) if task=="crop" else img
                yield dict(id=f"grid-{i:02d}-{variant}-{task}",task=task,pair=f"grid-{i:02d}",image_sha256=image_sha(view),
                           prompt=prompt[task],gold=gold),view
            values[swap],values[target] = values[target],values[swap]


def dataset_items(name):
    if name=="grid":
        return grid_items(),dict(source="https://ossci-datasets.s3.amazonaws.com/mnist/",sha256=MNIST,
                                 seed=SEED,pairs=40,definition="project grid; crop is a privileged OCR control")
    if name=="coco":
        return coco_items(),coco_meta()
    if name=="horizontal":
        return horizontal(),coco_meta()
    raise ValueError(name)


COCO = WORK/"coco128-kaggle.zip"
NAMES = WORK/"coco-names.yaml"


def coco_meta():
    return dict(source="https://www.kaggle.com/datasets/ultralytics/coco128",
                labels="https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/cfg/datasets/coco128.yaml",
                files={COCO.name:"4f299028ca05e4571aa6ea51c2663592e4ce82b4688de76c69da63cac1e2db7d",
                       NAMES.name:"07a083c6edd3098d4c9b7c7e8915c46ccd8dd48c8eb970bfb14d958958392844"},
                selection="one largest eligible unique-category object per image, area >= 3%, |cx-.5| >= .10, min dim >= .09",
                units=1000,hit="both axes within 100 units")


def coco_items():
    for filename,digest in coco_meta()["files"].items():
        require(sha(WORK/filename)==digest,"COCO snapshot mismatch")
    names = {int(i):name for i,name in re.findall(r"^  (\d+): (.+)$",NAMES.read_text(encoding="utf-8"),re.M)}
    require(len(names)==80,"COCO classes")
    with ZipFile(COCO) as z:
        files = sorted(k for k in z.namelist() if k.endswith(".jpg"))
        require(len(files)==128 and z.testzip() is None,"COCO archive")
        for path in files:
            txt = path.replace("/images/","/labels/").replace(".jpg",".txt")
            if txt not in z.namelist():
                continue
            boxes = []
            for line in z.read(txt).decode().splitlines():
                cls,x,y,w,h = line.split()
                boxes.append((names[int(cls)],float(x),float(y),float(w),float(h)))
            counts = Counter(b[0] for b in boxes)
            choices = [b for b in boxes if counts[b[0]]==1 and b[3]*b[4]>=.03 and abs(b[1]-.5)>=.10 and min(b[3:])>=.09]
            if not choices:
                continue
            obj,x,y,w,h = max(choices,key=lambda b:b[3]*b[4])
            rgb = Image.open(io.BytesIO(z.read(path))).convert("RGB")
            rgb.thumbnail((512,512),Image.Resampling.LANCZOS)
            sid = "coco-"+Path(path).stem
            for j,img in enumerate([rgb,ImageOps.mirror(rgb)]):
                cx,cy = round(1000*x),round(1000*y)
                if j: cx = 1000-cx
                q = (f"Locate the {obj}. Return the center of its bounding box as two integer coordinates (x, y). "
                     "Use 0 to 1000 on each axis, from top left (0, 0) to bottom right (1000, 1000). Reply with the coordinates only.")
                yield dict(id=sid+f"-{j}",task="center",pair=sid,image_sha256=image_sha(img),
                           prompt=q,gold=f"{cx},{cy}"),img
            bbox = [max(0,min(1000,round(v*1000))) for v in (x-w/2,y-h/2,x+w/2,y+h/2)]
            q = (f"What object is enclosed by the bounding box {bbox}? Coordinates are [left, top, right, bottom], "
                 "using 0 to 1000 from top left to bottom right. Reply with its common English category name only.")
            yield dict(id=sid+"-name",task="name",pair="",image_sha256=image_sha(rgb),prompt=q,gold=obj),rgb


def horizontal():
    for r,img in coco_items():
        if r["task"]!="center":
            continue
        obj = r["prompt"].split("Locate the ",1)[1].split(".",1)[0]
        q = (f"Imagine a ruler going horizontally across the picture, with 0 at the left edge and 1000 at the right edge. "
             f"At what number on this ruler is the middle of the {obj}? Reply with just one integer. No box or coordinate pair.")
        yield dict(r,id=r["id"]+"-x",task="x",prompt=q,gold=r["gold"].split(",")[0]),img
