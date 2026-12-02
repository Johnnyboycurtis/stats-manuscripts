# stats-manuscripts

Textbook manuscripts in statistics, written in Markdown with runnable Python and compiled to a single Markdown file and a typeset PDF.

Two books live here. They are complementary and independent: each defines its own notation and can be read without the other.

| Book | Folder | Status |
| :--- | :--- | :--- |
| *Spatial Data Analysis: A Linear Models and Matrix Approach* | [`spatial-data-analysis/`](spatial-data-analysis/) | Working draft: Chapters 0 to 13 and Appendices A to D drafted |
| *Linear Algebra for Statistics: A Gentle Introduction with Python* | [`linear-algebra-for-statistics/`](linear-algebra-for-statistics/) | First draft: Chapters 0 to 23 and Appendices A to D drafted, with worked solutions to every exercise; not yet reviewed |

## The Books

**Spatial Data Analysis** teaches geostatistics, areal (lattice) models, and point patterns as extensions of linear models and generalized linear models, using matrix algebra, full derivations, and known-truth simulation in Python. Start with [`spatial-data-analysis/README.md`](spatial-data-analysis/README.md); the active manuscript is in `spatial-data-analysis/current/`, and `past/` holds earlier drafts for reference only.

**Linear Algebra for Statistics** is a gentle but complete course in linear algebra and matrix analysis for readers who took an introductory course years ago. It runs from vectors and elimination through the SVD, quadratic forms, Kronecker products, and abstract vector spaces, with three statistics threads (regression, covariance, and principal components) throughout and a closing chapter on matrices in statistics. Exercises are mostly mathematical, each with a fully worked solution, and a few coding exercises complement them. Start with [`linear-algebra-for-statistics/README.md`](linear-algebra-for-statistics/README.md), and see its [`OPEN_QUESTIONS.md`](linear-algebra-for-statistics/OPEN_QUESTIONS.md) for the decisions still waiting.

## Repository Layout

```
stats-manuscripts/
├── README.md                       # This file
├── LICENSE
├── tools/manuscript/               # Shared build tool (combine chapters, compile the PDF)
├── spatial-data-analysis/          # Book 1
│   ├── current/                    # Chapters, outline, notation, style guide, scripts
│   ├── past/                       # Earlier drafts (reference only)
│   ├── MANUSCRIPT.md               # Generated single-file manuscript
│   └── MANUSCRIPT.pdf              # Generated PDF
└── linear-algebra-for-statistics/  # Book 2
    ├── chapters/                   # Chapters (chNN_*.md) and appendices (appX_*.md)
    ├── solutions/                  # Worked solutions, one file per chapter
    ├── figures/                    # Figures, written by the chapter code
    ├── scripts/                    # Code runner and structural checker
    └── book.toml                   # Title page, parts, and chapter descriptions
```

Each book keeps its own `OUTLINE.md` (the table of contents and scope), `NOTATION.md` (the single source for symbols), and `MARKDOWNSTYLE.md` (writing, math, and code rules). Read those three before editing a chapter.

## Building a Book

The build tool reads the chapter files and the book's `book.toml`, writes one `MANUSCRIPT.md`, and compiles it to `MANUSCRIPT.pdf` with Pandoc and Typst. Run it from the repository root:

```bash
python3 -m tools.manuscript combine linear-algebra-for-statistics
```

```bash
python3 -m tools.manuscript build linear-algebra-for-statistics
```

Use `spatial-data-analysis` in place of the folder name to build the other book. `combine` only joins the chapters into Markdown, and `build` also compiles the PDF. The other subcommand, `pdf`, compiles an existing Markdown file. Add `--help` to any of them for options.

Requirements for the PDF step: Python 3.11 or later, Pandoc (or `pip install pypandoc_binary`), and Typst (or `pip install typst`). The `combine` step needs only Python.

The linear algebra book includes its appendices in the combined manuscript through `[appendices] include = true` in its `book.toml`. Its worked solutions in `solutions/` are deliberately kept out of the combined file.

## Running the Code

Every chapter's Python blocks form one script that runs top to bottom. The code uses `numpy` and `matplotlib`, with `scipy` and `sympy` in a few announced places. For the linear algebra book:

```bash
cd linear-algebra-for-statistics
python3 scripts/run_chapter_code.py chapters/ch01_vectors_and_geometry.md --show-output
```

```bash
python3 scripts/check_book.py
```

The first command runs one chapter's code (or a solutions file) and reports errors, run time, and over-long lines. The second checks the whole book for structure and style problems, such as titles that differ from the outline, banned phrases, unmatched exercises and solutions, and broken section references. The spatial book has its own scripts in `spatial-data-analysis/current/scripts/`.

## License

See [`LICENSE`](LICENSE).
