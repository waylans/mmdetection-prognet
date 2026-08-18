import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCAN_ROOTS = (ROOT / "projects" / "ProGNet", ROOT / "PROGNET.md")
TEXT_SUFFIXES = {".py", ".md", ".txt", ".json", ".yaml", ".yml"}
PATTERNS = {
    "private_path": re.compile(r"(?:[A-Za-z]:\\Users\\|/home/|/Users/)", re.IGNORECASE),
    "article_file": re.compile(r"(?:article|draft)[_-]?\d*\.pdf", re.IGNORECASE),
    "credential": re.compile(r"(?:api[_-]?key|sec(?:ret)|pass(?:word))(?:\b|_)", re.IGNORECASE),
}


def files():
    for root in SCAN_ROOTS:
        if root.is_file():
            yield root
        else:
            for path in root.rglob("*"):
                if path.is_file() and path.suffix.lower() in TEXT_SUFFIXES:
                    yield path


def main():
    findings = []
    for path in files():
        if path.name == Path(__file__).name:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for name, pattern in PATTERNS.items():
            for match in pattern.finditer(text):
                line = text.count("\n", 0, match.start()) + 1
                findings.append((path.relative_to(ROOT), line, name))
    blocked_suffixes = {".pdf", ".pth", ".pt", ".ckpt", ".onnx"}
    for path in ROOT.rglob("*"):
        if path.is_file() and path.suffix.lower() in blocked_suffixes:
            findings.append((path.relative_to(ROOT), 0, "blocked_artifact"))
    if findings:
        for path, line, name in findings:
            print(f"{path}:{line}: {name}")
        raise SystemExit(1)
    print("Privacy check passed")


if __name__ == "__main__":
    main()

