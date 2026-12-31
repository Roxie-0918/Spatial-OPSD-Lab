"""Read-only, standard-library replication from the archived predictions."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
LAB = ROOT / "outputs/Spatial-OPSD-Lab"


def check_manifest(path):
    rows = path.read_text(encoding="utf-8-sig").splitlines()
    skipped = 0
    for line in rows:
        digest, name = line.split("  ", 1)
        file = ROOT / name
        if file.suffix == ".safetensors" and not file.exists():
            skipped += 1
            continue
        if sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Mismatch: {name}")
    print(path.name, len(rows) - skipped, "verified,", skipped, "optional weights absent", flush=True)


if __name__ == "__main__":
    check_manifest(ROOT / "SHA256SUMS")
    check_manifest(ROOT / "LOCAL_SHA256SUMS")
    for stage in [99, 914, *range(915, 923)]:
        for suffix in ["report"] + (["extras"] if stage in (915, 916) else ["repeat"] if stage == 922 else []):
            script = LAB / f"phase{stage}_{suffix}.py"
            subprocess.run([sys.executable, "-X", "utf8", "-B", "-S", str(script), "--check"],
                           cwd=LAB, check=True)
    print("All phase reports verified.")
