"""Run every python block of a chapter (or solutions file) as one script.

Usage, from the linear-algebra-for-statistics folder:

    python3 scripts/run_chapter_code.py chapters/ch01_vectors_and_geometry.md
    python3 scripts/run_chapter_code.py --all
    python3 scripts/run_chapter_code.py FILE --show-output

The blocks are joined top to bottom and run from the book folder, so
figures are written to figures/chNN/. The script reports the run time,
any error, and code lines longer than 79 characters. Compare the printed
output with the numbers quoted in the text.
"""

import argparse
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_LINE = 79
FENCE = re.compile(r"^```python\s*$(.*?)^```\s*$", re.S | re.M)


def extract_blocks(path: Path):
    """Return the python code blocks of a Markdown file, in order."""
    return [m.group(1).strip("\n") for m in FENCE.finditer(path.read_text())]


def long_lines(blocks):
    out = []
    for i, block in enumerate(blocks, start=1):
        for line in block.splitlines():
            if len(line) > MAX_LINE:
                out.append((i, len(line), line.strip()[:50]))
    return out


def run_file(path: Path, show_output: bool) -> bool:
    blocks = extract_blocks(path)
    rel = path.relative_to(ROOT)
    if not blocks:
        print(f"{rel}: no python blocks")
        return True
    ok = True
    for i, n, text in long_lines(blocks):
        print(f"  block {i}: line of {n} characters: {text}...")
        ok = False
    script = "\n\n".join(blocks) + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(script)
        tmp = f.name
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, "-I", tmp], cwd=ROOT, capture_output=True, text=True
    )
    secs = time.time() - t0
    Path(tmp).unlink()
    status = "ok" if proc.returncode == 0 else "ERROR"
    print(f"{rel}: {len(blocks)} blocks, {secs:.1f}s, {status}")
    if proc.returncode != 0:
        print(proc.stderr)
        ok = False
    if show_output:
        print(proc.stdout)
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--all", action="store_true",
                        help="run every chapter and solutions file")
    parser.add_argument("--show-output", action="store_true",
                        help="print what the code prints")
    args = parser.parse_args()
    files = [p.resolve() for p in args.files]
    if args.all:
        files = sorted((ROOT / "chapters").glob("*.md"))
        files += sorted((ROOT / "solutions").glob("*.md"))
    if not files:
        parser.error("give a file or --all")
    results = [run_file(p, args.show_output) for p in files]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
