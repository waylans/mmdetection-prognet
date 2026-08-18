import ast
import io
import subprocess
import sys
import tokenize
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
PROJECT = ROOT / "projects" / "ProGNet"


def main():
    failures = []
    for path in PROJECT.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        try:
            ast.parse(source, filename=str(path))
        except SyntaxError as error:
            failures.append(f"{path.relative_to(ROOT)}:{error.lineno}: syntax")
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.COMMENT:
                failures.append(f"{path.relative_to(ROOT)}:{token.start[0]}: comment")
    privacy = subprocess.run(
        [sys.executable, PROJECT / "tools" / "privacy_check.py"], cwd=ROOT
    )
    if privacy.returncode:
        failures.append("privacy check")
    required = (
        ROOT / "mmdet" / "__init__.py",
        ROOT / "tools" / "train.py",
        ROOT / "tools" / "test.py",
        ROOT / "LICENSE",
        PROJECT / "configs" / "prognet_sam_b_rgbt_640x512.py",
    )
    for path in required:
        if not path.is_file():
            failures.append(f"{path.relative_to(ROOT)}: missing")
    if failures:
        print("\n".join(failures))
        raise SystemExit(1)
    print("Release check passed")


if __name__ == "__main__":
    main()

