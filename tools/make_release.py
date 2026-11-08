"""
Build the shareable zip of the project from a commit.

It uses `git archive`, so the zip contains only the files tracked by the
repository (no .venv, .claude, __pycache__, RESULTS, LEGACY, raw datasets) and
skips the ones marked `export-ignore` in .gitattributes (tests, development
tools, generated plots, unofficial scripts).

Usage (from the project root or any folder):
    python tools/make_release.py                 # last commit (HEAD)
    python tools/make_release.py --ref v1.0-tesi # a specific tag or commit
    python tools/make_release.py --out C:\\path\\to\\folder

Uncommitted changes do NOT end up in the zip.
"""

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_NAME = "python_eeg_analysis"
REPO_ROOT = Path(__file__).resolve().parent.parent


def git(*args):
    """Run a git command in the repository and return its stripped stdout (exit on error)."""
    result = subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True
    )
    if result.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed:\n{result.stderr.strip()}")
    return result.stdout.strip()


def main():
    """Parse the arguments, run git archive and print a short report of the zip."""
    parser = argparse.ArgumentParser(description="Build the shareable zip of the project.")
    parser.add_argument("--ref", default="HEAD", help="Commit or tag to export (default: HEAD)")
    parser.add_argument("--out", default=str(REPO_ROOT / "tools"), help="Destination folder (default: tools/)")
    args = parser.parse_args()

    if args.ref == "HEAD" and git("status", "--porcelain", "--untracked-files=no"):
        print("WARNING: there are uncommitted changes, they will not be in the zip.\n")

    version = git("describe", "--tags", "--always", args.ref)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"{PROJECT_NAME}_{version}.zip"

    git(
        "archive",
        "--format=zip",
        f"--prefix={PROJECT_NAME}/",
        f"--output={zip_path}",
        args.ref,
    )

    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
    n_weights = sum(n.endswith(".pt") for n in names)

    print(f"Created: {zip_path}")
    print(f"  files: {len(names)}  (.pt weights: {n_weights})")
    print(f"  size: {zip_path.stat().st_size / 1e6:.1f} MB")
    if n_weights == 0:
        print("WARNING: no .pt weights in the zip. Were they committed?")


if __name__ == "__main__":
    main()
