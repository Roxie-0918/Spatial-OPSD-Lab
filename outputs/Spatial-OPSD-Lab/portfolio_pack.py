"""Create and check an offline portfolio from a text-only allowlist."""
import ast
import hashlib
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

LAB = Path(__file__).resolve().parent
ROOT = LAB.parents[1]
RUN = LAB / "runs/phase68-01"
OUT = LAB.parent / "Spatial-OPSD-Lab-Portfolio.zip"


def sources():
    local = {p.stem: p for p in LAB.glob("*.py")}
    queue = ["phase910_run","phase910_report","phase911_run","phase911_report","phase912_run","phase912_report","test_phase910",
             "phase913_run","phase913_report","phase913_replay","phase914_run","phase914_report",
             "phase99_train","phase99_design","phase99_eval","phase99_post","phase99_audit","phase99_report","test_phase99",
             "phase96_eval","phase96_report","phase97_probe","phase97_report","phase98_eval",
             "phase98_design","phase98_cache","phase98_train","phase98_report","test_phase98",
             "phase95_data","phase95_train","phase95_eval","phase95_post","phase95_audit","phase95_report",
             "phase95_diagnose","phase95_crop","test_phase95",
             "phase94_grids","phase94_infer","phase94_corner","phase94_coco","phase94_confirm","phase94_report","test_phase94",
             "phase92_train","phase93_train","phase93_reference","phase93_report","test_phase93",
             "phase9_infer","phase9_data","phase9_route","phase9_repeat","phase9_gallery","phase9_positions",
             "phase9_order","phase9_report","phase9_retention","test_phase9",
             "phase812", "phase87_lock", "phase87_report", "phase88_prepare", "phase88_eval", "phase89_eval", "test_phase87",
             "phase86_eval", "phase86_tokens", "phase86_report", "test_phase86",
             "phase85_train", "phase85_report", "test_phase85",
             "phase68_train", "phase68_eval", "phase68_external", "phase68_report",
             "test_phase68", "verify_phase68", "expand_nyu", "phase81", "test_phase81",
             "phase83_train", "phase83_report", "test_phase83",
             "phase63_one", "phase63_gradients", "phase84_transfer", "phase84_report", "test_phase84"]
    seen = set()
    while queue:
        module = queue.pop()
        if module in seen:
            continue
        seen.add(module)
        path = local[module]
        yield path
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, ast.ImportFrom) and node.module in local:
                queue.append(node.module)
            if isinstance(node, ast.Import):
                queue.extend(a.name for a in node.names if a.name in local)


def selected():
    yield from sources()
    yield LAB.parent / "Spatial-OPSD-Native/nyu_rgbd_pilot.py"
    yield LAB / "INTERVIEW.md"
    yield LAB / "phase68_view.html"
    yield LAB / "phase81_view.html"
    yield LAB / "phase85_view.html"
    yield LAB / "phase86_view.html"
    yield LAB / "phase87_view.html"
    yield LAB / "phase9_view.html"
    yield LAB / "phase93_view.html"
    yield LAB / "phase94_view.html"
    yield LAB / "phase95_view.html"
    yield LAB / "snapshots/phase9_data.py.txt"
    yield LAB / "snapshots/phase98_data.py.txt"
    yield LAB / "phase912_view.html"
    for num,extra in [(910,("manifest.json","predictions.csv","intervals.csv")),
                      (911,("manifest.json","intervals.csv")),(912,("plans.csv","index.html")),
                      (913,("plans.csv","replay.json")),(914,("manifest.json",))]:
        phase=RUN.parent/f"phase{num}-01"
        for f in ("protocol.json","report.md","summary.json","per_group.csv",*extra):
            yield phase/f
        arms=("uniform","spatial","inverse","correction") if num==910 else ("correction",)
        suffixes=("_small","_large","_nyu","_coco","_count") if num==910 else ("",)
        if num==913:
            suffixes=("_long","_prefill","_replay")
        for key in ["base"]+[a+"-"+s for a in arms for s in ("913","916","917")]:
            for suffix in suffixes:
                for ext in (".csv",".json"):
                    yield phase/(key+suffix+ext)
    stage99=RUN.parent/"phase99-01"
    for f in ("test.json","teacher.json","protocol.json","posthoc.json","per_board.csv","training.csv",
              "exposure.csv","report.md","summary.json"):
        yield stage99 / f
    for k in ["base"]+[a+"-"+s for a in ("uniform","spatial","inverse","correction") for s in ("913","916","917")]:
        yield stage99/(k+".csv")
        yield stage99/(k+".json")
        if k.startswith(("inverse-","correction-")):
            yield stage99/k/"train.json"
            yield stage99/k/"steps.json"
    for stage,extras in [(96,("confirm.json","dev.json","test.json","effects.csv")),
                         (97,("ranking.csv","gray.csv","within_route.csv")),
                         (98,("per_board.csv","training.csv","exposure.csv"))]:
        folder=RUN.parent/f"phase{stage}-01"
        for f in ("protocol.json","report.md","summary.json",*extras):
            yield folder/f
        arms=("original","dual") if stage<98 else ("uniform","entropy","vis","spatial")
        for key in ["base"]+[a+"-"+s for a in arms for s in ("913","916","917")]:
            for ext in ("json","csv"):
                yield folder/f"{key}.{ext}"
            if stage==98 and key!="base":
                yield folder/key/"steps.json"
                yield folder/key/"train.json"
    stage95=RUN.parent/"phase95-01"
    for f in ("protocol.json","gate.json","train-split.json","test.json","post.json","crop.json",
              "diagnostic.json","diagnostic.csv","report.md","index.html","summary.json","training.csv",
              "pairs.csv","predictions.csv"):
        yield stage95 / f
    for key in ["base"]+[a+"-"+s for a in "ABCDEF" for s in ("913","916","917")]:
        for ext in ("json","csv"):
            yield stage95 / f"scores-{key}.{ext}"
        if key[0] in "BCDEF":
            for f in ("train.json","steps.json"):
                yield stage95/key/f
    stage94=RUN.parent/"phase94-01"
    for f in ("report.md","index.html","summary.json","manifest.json","grid.json","count.json",
              "corner-plan.json","confirm-plan.json","corner.json","corner.csv","confirm.json","confirm.csv",
              "coco.json","coco.csv","predictions.csv","intervals.csv","corner_pairs.csv","confirm_pairs.csv"):
        yield stage94 / f
    for kind in ("grid","count"):
        arms=["mixed","dual"] if kind=="count" else ["original","mixed","dual"]
        for key in (["base"] if kind=="grid" else [])+[a+"-"+s for a in arms for s in ("913","916","917")]:
            for ext in ("json","csv"):
                yield stage94 / f"{kind}-{key}.{ext}"
    for stage in ("phase92-01","phase93-01"):
        for f in ("protocol.json","split.json"):
            yield RUN.parent / stage / f
        for seed in ("913","916","917"):
            for f in ("train.json","verified.json","match.json","steps.json","scores.csv"):
                yield RUN.parent / stage / seed / f
    for f in ("report.md","index.html","summary.json","directions.csv","comparison.csv","reference.csv","reference.json"):
        yield RUN.parent / "phase93-01" / f
    yield LAB / "PHASE9.md"
    yield RUN.parent / "phase9-results/retention.csv"
    yield RUN.parent / "phase9-results/retention.sha256"
    for f in ("report.md","summary.json","index.html","predictions.csv","paired.csv","routes.csv","positions.csv","order.csv","order.sha256"):
        yield RUN.parent / "phase9-results" / f
    for ds in ("grid","count","coco","horizontal"):
        for f in ("scores.csv","verified.json","protocol.json"):
            yield RUN.parent / f"phase9-{ds}-01" / f
    for seed in ("01","916","917"):
        for f in ("train.json","steps.json","plan.json","split.json","scores.csv","verified.json"):
            yield RUN.parent / f"phase9-route-{seed}" / f
    for f in ("plan.json","summary.json","verified.json","scores.csv","pairs.csv","report.md"):
        yield RUN.parent / "phase812-01" / f
    for f in ("lock.json","summary.json","decisions.csv","trajectory.csv","report.md","index.html"):
        yield RUN.parent / "phase87-01" / f
    for d in ("phase88-01","phase89-01"):
        for f in ("scores.csv","verified.json"):
            yield RUN.parent / d / f
    for f in ("protocol.json", "verified.json", "scores.csv", "tokens.csv", "tokens_verified.json",
              "pairs.csv", "summary.json", "report.md", "index.html"):
        yield RUN.parent / "phase86-01" / f
    seven = RUN.parent / "phase85-01"
    for f in ("config.json","schedule.json","steps.json","eval/verified.json","report.md",
              "summary.json","scores.csv","trajectory.csv","index.html"):
        yield seven / f
    for step in (32,128,256,512):
        yield seven / f"eval/step{step}.jsonl"
        for f in ("config.json","summary.json"):
            yield seven / f"step{step}" / f
    one = RUN.parent / "phase84-01"
    for f in ("report.md","summary.json","choices.csv","curve.svg","long.svg","gradients.json","transfer.json"):
        yield one / f
    for arm in ("single","swapped","paired","long"):
        for f in ("config.json","teacher.json","curve.csv","rollouts.json","verified.json"):
            yield one / arm / f
    for f in ("index.html", "report.md", "summary.json", "choices.csv", "external.csv", "signals.csv"):
        yield RUN.parent / "phase81-01" / f
    kl = RUN.parent / "phase83-01"
    for f in ("report.md","summary.json","scores.csv","schedule.json","eval/verified.json"):
        yield kl / f
    for arm in ("forward", "mixed"):
        yield kl / "eval" / (arm+".jsonl")
        for f in ("config.json","steps.json","rollouts.json","summary.json"):
            yield kl / arm / f
    for f in ("phase61-nyu-01/run.json", "phase61-nyu-01/train.csv",
              "phase66-01/config.json", "phase66-01/eval/verified.json",
              "phase66-01/eval/epoch0.jsonl", "phase67-01/selection.json",
              "phase67-01/audit.csv", "phase67-01/gate/config.json"):
        yield RUN.parent / f
    for f in ("index.html", "report.md", "summary.json", "pairs.csv", "scores.csv",
              "schedule.json", "eval/ordinary.jsonl", "eval/pcgrad.jsonl", "eval/verified.json",
              "external/scores.csv", "external/summary.json", "external/protocol.json"):
        yield RUN / f
    for arm in ("ordinary", "pcgrad"):
        for name in ("config", "summary", "steps", "rollouts", "pairs"):
            yield RUN / arm / (name + ".json")


def portable(path):
    data = path.read_bytes()
    raw = data.decode("utf-8-sig")
    if path == RUN / "index.html":
        src = "$('image').src='../nyu-128/images/'+id+'.png';"
        if raw.count(src) != 1:
            raise ValueError("Check the image template")
        raw = raw.replace(src, "").replace('<img id="image" alt="原图">',
              '<span id="image" hidden></span><p>离线展示版省略数据集原图。</p>')
        return raw.encode("utf-8")
    if path.name == "report.md":
        return re.sub(r"\[([^\]]+)\]\([^)]*\.(?:png|safetensors)\)", r"\1", raw).encode("utf-8")
    return data


def main():
    files = {p.relative_to(ROOT).as_posix(): portable(p) for p in selected()}
    files["README.md"] = (LAB / "PORTFOLIO.md").read_bytes()
    files[".gitattributes"] = b"* -text\n"
    files[".gitignore"] = (b"__pycache__/\n*.safetensors\n*.bin\n*.pt\n*.pth\n.env*\n"
                           b"work/\n*.mat\n*.parquet\nruns/nyu-*/\nruns/phase68-repeat*/\nruns/phase83-repeat*/\nruns/phase84-repeat*/\nruns/phase85-repeat*/\n")
    for name, data in files.items():
        if re.search(r"(?i)[a-z]:[\\/]+users[\\/]|hf_[A-Za-z0-9]{24,}|-----BEGIN .*PRIVATE KEY",
                     data.decode("utf-8-sig")):
            raise ValueError("Inspect private reference in " + name)
    files["SHA256SUMS"] = "".join(f"{hashlib.sha256(b).hexdigest()}  {p}\n"
                                  for p, b in sorted(files.items())).encode()
    with tempfile.TemporaryDirectory(dir=LAB.parent) as tmp:
        temp = Path(tmp) / OUT.name
        with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=9) as z:
            for p, b in sorted(files.items()):
                z.writestr(p, b)
        with ZipFile(temp) as z:
            if z.testzip() is not None or set(z.namelist()) != set(files):
                raise ValueError("Invalid archive")
            z.extractall(tmp)
        for name, b in files.items():
            path = Path(tmp) / name
            if path.read_bytes() != b:
                raise ValueError(name)
            if path.suffix == ".py":
                compile(b, name, "exec")
            if path.suffix == ".md":
                for link in re.findall(r"\]\(([^)]+)\)", b.decode("utf-8")):
                    if not link.startswith("https://") and not (path.parent/link).is_file():
                        raise ValueError((name, link))
        subprocess.run([sys.executable, "-I", "-B", "verify_phase68.py"],
                       cwd=Path(tmp) / LAB.relative_to(ROOT), check=True)
        subprocess.run([sys.executable, "-I", "-B", "phase81.py", "--check"],
                       cwd=Path(tmp) / LAB.relative_to(ROOT), check=True)
        subprocess.run([sys.executable, "-B", "phase86_report.py", "runs/phase86-01", "--check"],
                       cwd=Path(tmp) / LAB.relative_to(ROOT), check=True)
        subprocess.run([sys.executable, "-B", "phase93_report.py", "--check"],
                       cwd=Path(tmp) / LAB.relative_to(ROOT), check=True)
        subprocess.run([sys.executable, "-B", "phase9_report.py", "--check"],
                       cwd=Path(tmp) / LAB.relative_to(ROOT), check=True)
        subprocess.run([sys.executable, "-B", "phase812.py", "check"],
                       cwd=Path(tmp) / LAB.relative_to(ROOT), check=True)
        subprocess.run([sys.executable, "-B", "phase87_report.py", "--check"],
                       cwd=Path(tmp) / LAB.relative_to(ROOT), check=True)
        subprocess.run([sys.executable, "-B", "phase94_report.py", "--check"],
                       cwd=Path(tmp) / LAB.relative_to(ROOT), check=True)
        subprocess.run([sys.executable, "-B", "phase95_report.py", "--check"],
                       cwd=Path(tmp) / LAB.relative_to(ROOT), check=True)
        for stage in (96,97,98,99,910,911,912,913,914):
            subprocess.run([sys.executable,"-B",f"phase{stage}_report.py","--check"],
                           cwd=Path(tmp) / LAB.relative_to(ROOT),check=True)
        subprocess.run([sys.executable, "-B", "-m", "unittest", "test_phase81", "test_phase84", "test_phase85", "test_phase86", "test_phase87", "test_phase9","test_phase93","test_phase94","test_phase95","test_phase98","test_phase99","test_phase910"],
                       cwd=Path(tmp) / LAB.relative_to(ROOT), check=True)
        subprocess.run([sys.executable, "-B", "phase84_report.py", "runs/phase84-01", "--check"],
                       cwd=Path(tmp) / LAB.relative_to(ROOT), check=True)
        temp.replace(OUT)
    print(OUT.name, len(files), "files", OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
