"""
Crea lo zip condivisibile del progetto a partire da un commit.

Usa `git archive`, quindi lo zip contiene solo i file tracciati dal repository
(niente .venv, .claude, __pycache__, RESULTS, LEGACY, dataset grezzi) e salta
quelli marcati `export-ignore` in .gitattributes (test, strumenti di sviluppo,
plot generati, script non ufficiali).

Uso (dalla radice del progetto o da qualunque cartella):
    python tools/make_release.py                 # ultimo commit (HEAD)
    python tools/make_release.py --ref v1.0-tesi # un tag o un commit preciso
    python tools/make_release.py --out C:\\percorso\\cartella

Le modifiche non ancora committate NON finiscono nello zip.
"""

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_NAME = "python_eeg_analysis"
REPO_ROOT = Path(__file__).resolve().parent.parent


def git(*args):
    result = subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True
    )
    if result.returncode != 0:
        sys.exit(f"git {' '.join(args)} non riuscito:\n{result.stderr.strip()}")
    return result.stdout.strip()


def main():
    parser = argparse.ArgumentParser(description="Crea lo zip condivisibile del progetto.")
    parser.add_argument("--ref", default="HEAD", help="Commit o tag da esportare (default: HEAD)")
    parser.add_argument("--out", default=str(REPO_ROOT / "dist"), help="Cartella di destinazione")
    args = parser.parse_args()

    if args.ref == "HEAD" and git("status", "--porcelain", "--untracked-files=no"):
        print("ATTENZIONE: ci sono modifiche non committate, nello zip non ci saranno.\n")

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

    print(f"Creato: {zip_path}")
    print(f"  file: {len(names)}  (di cui pesi .pt: {n_weights})")
    print(f"  dimensione: {zip_path.stat().st_size / 1e6:.1f} MB")
    if n_weights == 0:
        print("ATTENZIONE: nessun peso .pt nello zip. Sono stati committati?")


if __name__ == "__main__":
    main()
