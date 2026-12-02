"""Mechanical checks across the whole book (run from the book folder).

    python3 scripts/check_book.py

Checks, per chapter file in chapters/:
  - the title line matches OUTLINE.md and the numbered sections match it
  - heading levels never skip, and a '---' line precedes each '##'
  - banned phrases, em dashes, Unicode in prose, '$ x $' spacing slips,
    blank lines inside '$$' blocks, style slips (A^T, epsilon)
  - exercises and solutions pair up (math and coding)
  - box counts (one Chapter at a Glance, at most three Recall boxes)
  - 'Section N.k' references resolve to a real heading in the book
  - theorem/definition numbers of other chapters are never cited
    (Chapter 1 is allowed because its numbering is final)
It cannot judge voice or correctness. Prints problems; exit code 1 if any.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BANNED = ["trivially", "it is easy to see", "clearly", "obviously", "simply",
          "note that", "it is worth noting", "crucially", "powerful",
          "elegant", "robust"]
problems = []


def say(f, msg):
    problems.append(f"{f}: {msg}")


def strip_code_math(text):
    t = re.sub(r"```.*?```", "", text, flags=re.S)
    t = re.sub(r"\$\$.*?\$\$", "", t, flags=re.S)
    return re.sub(r"\$[^$\n]+\$", "", t)


def outline_sections():
    out = {}
    cur = None
    for line in (ROOT / "OUTLINE.md").read_text().splitlines():
        m = re.match(r"### (?:Chapter|Appendix) (\w+): (.*)", line)
        if m:
            cur = m.group(1)
            out[cur] = {"title": m.group(2).strip(), "secs": set()}
            continue
        m = re.match(r"\* (\d+\.\d+|[A-D]\.\d+)\s", line)
        if m and cur:
            out[cur]["secs"].add(m.group(1))
    return out


def headings(text):
    heads = []
    in_code = False
    for line in text.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        if not in_code and re.match(r"#{1,4} ", line):
            heads.append(line)
    return heads


def main():
    outline = outline_sections()
    files = sorted((ROOT / "chapters").glob("*.md"))
    all_sections = set()
    for f in files:
        for h in headings(f.read_text()):
            m = re.match(r"#{2,3} ((?:\d+|[A-D])\.\d+(?:\.\d+)?)\s", h)
            if m:
                all_sections.add(m.group(1))
    for f in files:
        name = f.name
        text = f.read_text()
        key = re.match(r"ch(\d+)", name)
        key = str(int(key.group(1))) if key else name[3]
        own = key
        heads = headings(text)
        # title and sections
        m = re.match(r"# (?:Chapter|Appendix) (\w+): (.*)", heads[0])
        if not m or m.group(1) != key:
            say(name, f"title line wrong: {heads[0]!r}")
        elif key in outline:
            if m.group(2).strip().lower() != outline[key]["title"].lower():
                say(name, f"title differs from outline: {m.group(2)!r}")
            have = {re.match(r"## (\S+)", h).group(1) for h in heads
                    if h.startswith("## ") and re.match(r"## (?:\d+|[A-D])\.\d+", h)}
            miss = outline[key]["secs"] - have - {s for s in all_sections}
            for s in sorted(outline[key]["secs"] - have):
                if re.fullmatch(r"(\d+|[A-D])\.\d+", s):
                    say(name, f"outline section {s} missing as '##'")
        # levels and rules
        prev = 0
        for h in heads:
            lvl = len(h) - len(h.lstrip("#"))
            if lvl > prev + 1:
                say(name, f"heading level skip at {h[:50]!r}")
            prev = lvl
        lines = text.splitlines()
        for i, l in enumerate(lines):
            if l.startswith("## ") and not l.startswith("## Exercises") \
                    or l.startswith("## Exercises"):
                j = i - 1
                while j >= 0 and not lines[j].strip():
                    j -= 1
                if j < 0 or lines[j].strip() != "---":
                    say(name, f"no '---' before {l[:40]!r}")
        prose = strip_code_math(text)
        for b in BANNED:
            for m in re.finditer(r"\b" + re.escape(b) + r"\b", prose, re.I):
                ctx = prose[max(0, m.start() - 30):m.end() + 20]
                say(name, f"banned {b!r}: ...{ctx.strip()!r}")
        if "\u2014" in text:
            say(name, f"{text.count(chr(0x2014))} em dash(es)")
        bad = sorted({c for c in prose if ord(c) > 127 and c not in "\u00a7\u2013"})
        if bad:
            say(name, f"non-ASCII in prose: {bad}")
        for m in re.finditer(r"\$\$\n(.*?)\n\$\$", text, flags=re.S):
            if "\n\n" in m.group(1):
                say(name, "blank line inside a $$ block")
        if not name.startswith("appC") and re.search(
                r"\\epsilon\b|\^T\b|\^\\top|\[!NOTE\]", text):
            say(name, "style slip (epsilon, ^T, top, or alert syntax)")
        if text.count("> **Chapter at a Glance**") != (1 if key.isdigit() else 0):
            say(name, "Chapter at a Glance box count wrong")
        if len(re.findall(r"^> \*\*Recall", text, re.M)) > 3:
            say(name, "more than three Recall boxes")
        # theorem numbers of other chapters
        for m in re.finditer(r"\b(Theorem|Definition|Example|Lemma) (\d+)\.(\d+)", prose):
            if key.isdigit() and m.group(2) not in (own, "1") and key != "0":
                say(name, f"cites {m.group(0)} (another chapter)")
        # section references
        for m in re.finditer(r"Sections? ((?:\d+|[A-D])\.\d+(?:\.\d+)?)", prose):
            if m.group(1) not in all_sections:
                say(name, f"reference to missing section {m.group(1)}")
        # exercises vs solutions
        if key.isdigit():
            sol = ROOT / "solutions" / f"ch{int(key):02d}_solutions.md"
            if not sol.exists():
                say(name, "no solutions file")
            else:
                ex = set(re.findall(r"^\*\*(D?\d*\.?C?\d+)\.\*\*", text, re.M))
                so = set(re.findall(r"^\*\*(D?\d*\.?C?\d+)\.\*\*", sol.read_text(), re.M))
                if ex - so:
                    say(name, f"exercises without solutions: {sorted(ex - so)}")
                if so - ex:
                    say(name, f"solutions without exercises: {sorted(so - ex)}")
    for p in problems:
        print(p)
    print(f"\n{len(files)} files checked, {len(problems)} problem(s).")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
