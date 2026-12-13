"""Rebuild standalone notebooks in dependency order and format their code cells."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    for script in ("build_colab.py", "build_text_colab.py", "build_final.py"):
        subprocess.run([sys.executable, ROOT / "analysis" / script], cwd=ROOT, check=True)
    notebooks = sorted((ROOT / "notebooks").glob("avito_*.ipynb"))
    subprocess.run(["ruff", "format", *notebooks], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
