"""Offline verification extension for the 9.22 archive."""
from verify_local_phases import ROOT, LAB, check_manifest
import subprocess
import sys

if __name__ == "__main__":
    check_manifest(ROOT / "PHASE924_SHA256SUMS")
    for src in [ROOT / "verify_local_phases.py", LAB / "phase923_report.py",
                LAB / "phase924_report.py", LAB / "phase924_followup.py"]:
        subprocess.run([sys.executable, "-X", "utf8", "-B", "-S", str(src), "--check"], check=True)
