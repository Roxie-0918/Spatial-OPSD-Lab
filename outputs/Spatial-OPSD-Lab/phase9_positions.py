"""Recover cell labels by exact matching to the original MNIST test glyphs, without OCR."""
import gzip
from PIL import Image, ImageOps
from phase9_data import WORK,image_sha
from phase9_report import TRAIN,OUT,read,require,csv_text


def main():
    x = gzip.decompress((WORK/"t10k-images-idx3-ubyte.gz").read_bytes())[16:]
    y = gzip.decompress((WORK/"t10k-labels-idx1-ubyte.gz").read_bytes())[8:]
    catalog = {}
    for j,digit in enumerate(y):
        tile = Image.frombytes("L",(28,28),x[784*j:784*(j+1)])
        key = image_sha(ImageOps.invert(tile).resize((84,84),Image.Resampling.BICUBIC).convert("RGB"))
        require(catalog.setdefault(key,str(digit))==str(digit),"Ambiguous tile")
    cells = []
    for r in read(TRAIN/"split.json")["eval"]:
        img = Image.open(OUT/"grids"/(r["id"]+".png")).convert("RGB")
        require(image_sha(img)==r["image_sha256"],r["id"])
        grid = "".join(catalog[image_sha(img.crop((x,y,x+84,y+84)))] for y in (14,126,238) for x in (14,126,238))
        require(len(set(grid))==9 and r["gold"] in grid,r["id"])
        cells.append(dict(id=r["id"],grid=grid,image_sha256=r["image_sha256"]))
    (OUT/"positions.csv").write_bytes(csv_text(cells).encode("utf-8"))
    print("Matched all",len(cells)*9,"test glyphs")


if __name__=="__main__":
    main()
