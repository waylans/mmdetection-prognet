import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
OUTPUT_ROOT = ROOT / "dist"
OUTPUT_DIR = OUTPUT_ROOT / "mmdetection-prognet-v3.3.0"
IGNORE = shutil.ignore_patterns(
    ".git",
    "__pycache__",
    "*.pyc",
    ".pytest_cache",
    ".mypy_cache",
    ".venv",
    "data",
    "checkpoints",
    "work_dirs",
    "outputs",
    "dist",
    "*.pdf",
    "*.pth",
    "*.pt",
    "*.ckpt",
    "*.onnx",
)


def main():
    subprocess.run(
        [sys.executable, ROOT / "projects" / "ProGNet" / "tools" / "release_check.py"],
        cwd=ROOT,
        check=True,
    )
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT, OUTPUT_DIR, ignore=IGNORE)
    archive = shutil.make_archive(str(OUTPUT_DIR), "zip", OUTPUT_ROOT, OUTPUT_DIR.name)
    print(archive)


if __name__ == "__main__":
    main()
