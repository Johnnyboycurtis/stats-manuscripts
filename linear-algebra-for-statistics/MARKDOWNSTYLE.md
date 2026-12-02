# Markdown Style Guide

This guide is for anyone, human or agent, who writes or edits chapters of *Linear Algebra for Statistics: A Gentle Introduction with Python*. Follow it exactly. When it conflicts with habits from other projects, this guide wins. When it conflicts with an explicit instruction from the author, the author wins.

The book is written in Markdown. One source file must read well on GitHub (which renders math with MathJax) and also compile to a clean PDF. Most rules below exist to protect both. A rule that looks fussy usually prevents a broken build.

Related files:

- `OUTLINE.md`: the table of contents, with running stories and the planned sections of each chapter. Section numbers, chapter titles, and scope come from there.
- `NOTATION.md`: the book's notation section, written for readers. It is the single source for symbols and says where each one is first introduced.
- `book.toml`: the title page, the grouping into parts, and the one-line chapter descriptions used by the build.

---

## 1. Build

From the root of the repository:

```bash
python -m tools.manuscript combine linear-algebra-for-statistics
python -m tools.manuscript build linear-algebra-for-statistics
```

`combine` joins the chapter files into a single `MANUSCRIPT.md`. `build` also compiles `MANUSCRIPT.pdf` (the tool needs Pandoc and Typst installed). Both outputs are generated: never edit them by hand.

- Do not add `\newcommand` macros for use in chapters. A macro defined in a build file does not exist on GitHub, so any chapter that used it would render as raw LaTeX there.
- Section numbers are written by hand in the headings (Section 3.2). Do not rely on automatic numbering.

---

## 2. Files and Layout

```
linear-algebra-for-statistics/
├── README.md        # Project overview and status
├── OUTLINE.md       # Table of contents and running stories
├── NOTATION.md      # Notation
├── MARKDOWNSTYLE.md # This guide
├── book.toml        # Title page, parts, chapter descriptions
├── chapters/        # chNN_short_title.md, appA_short_title.md
├── solutions/       # chNN_solutions.md: worked solutions to the exercises
├── figures/         # chNN/fig_N_k.png, produced by the chapter's code
└── scripts/         # Reusable tools (Section 10)
```

- Chapters are named `chNN_short_title.md`, with a two-digit number: `ch00_why_linear_algebra.md`, `ch10_least_squares.md`. Appendices are `appA_python_numpy.md`, and so on.
- Solutions are named `chNN_solutions.md` and are kept out of the chapter files, so a reader can attempt the exercises first. They are not included in the combined manuscript.
- Write one paragraph per line. Do not hard-wrap prose at a fixed width. This keeps diffs readable and avoids accidental breaks inside inline math.
- Use UTF-8. Prose may contain ASCII, `§`, en dashes (`–`), and accented letters. Do not type Unicode math symbols (≥, ×, −, →, λ, ∑) in prose. Write them as math: `$\ge$`, `$\times$`, `$-$`, `$\lambda$`.
- Build output (`MANUSCRIPT.md`, `MANUSCRIPT.pdf`) is generated. Do not edit it directly.

---

## 3. Chapter Structure

Every chapter follows the same skeleton:

```markdown
# Chapter N: Title From OUTLINE.md

Two to four opening paragraphs: the problem, why it matters, and what
the reader will be able to do by the end.

> **Chapter at a Glance**
>
> - **Topic (§N.1):** One sentence.
> - **Topic (§N.2):** One sentence.

---

## N.1 First Section Title

Opening paragraph.

> **Recall.** One to four sentences reminding the reader of something
> from an earlier course that this section builds on.

### N.1.1 First Subsection Title

...

---

## N.k Python Lab

---

## Exercises

### Math Exercises

#### Warm-Up

#### Core

#### Stretch

### Coding Exercises

---

## What Comes Next
```

Chapter 0 deviates in two ways. It has no Python Lab section and no theorems, and its math exercises are the ten-question diagnostic of Section 0.5 (labeled D1 to D10), followed by an `## Exercises` section that holds only coding exercises. It may also use symbols from later chapters, as `NOTATION.md` explains.

### 3.1 Headings

| Level | Use | Example |
| :--- | :--- | :--- |
| `#` | Chapter title, once per file | `# Chapter 10: Least Squares and Regression` |
| `##` | Numbered section | `## 10.3 The Projection (Hat) Matrix` |
| `###` | Numbered subsection | `### 10.3.1 Properties of the Hat Matrix` |
| `####` | Unnumbered label inside a subsection, used sparingly | `#### Why the trace equals the rank` |

- Never skip a level. A `###` must sit inside a `##`.
- Section numbers and titles must match `OUTLINE.md`. If a draft needs a section the outline lacks, add it and tell the author so the outline can be updated.
- Use title case in headings. Do not end headings with punctuation, except a question mark when the heading is a question.
- Put a line containing only `---` before each `##` section.
- Inside `## Exercises`, the `###` and `####` headings are unnumbered labels, as shown in the skeleton.

### 3.2 Boxes

Two kinds of boxes exist, both plain blockquotes with a bold first word. Do not use GitHub alert syntax (`> [!NOTE]`); it prints literally in the PDF. Do not add any other boxes, sidebars, icons, or emoji. Notes, warnings, and asides belong in the prose.

- **Chapter at a Glance.** One per chapter, after the opening paragraphs. It previews the chapter and may name symbols that the chapter defines later. The first-use rule in Section 5.1 applies from the first section onward and does not apply to the box.
- **Recall.** A short reminder of earlier-course material (one to four sentences), used at most three times per chapter, mainly in Chapters 1 to 9. It states the fact; it does not teach it. A reader who remembers the fact skips the box.

### 3.3 The rhythm inside a chapter

Each major topic follows this sequence:

1. **A picture or a small example first.** Start from something the reader can see: a plot, or a 2 by 2 or 3 by 3 matrix with real numbers. State the question the tool answers.
2. **The definition, in words and symbols.** Say what the object is, then give the formal definition.
3. **The result and its proof.** State the theorem exactly. Prove it in full (Section 5.4), unless the proof is marked optional or taken from the literature.
4. **A hand-sized example.** Work a 2 by 2, 3 by 3, or 4 by 3 matrix with every intermediate matrix printed, so the reader can check each entry with a calculator.
5. **The statistics link.** Say where the tool shows up in regression, covariance, or principal components, using the running datasets in `OUTLINE.md`.
6. **Code.** Translate the idea into a few lines of Python (Section 6). Where an algorithm is taught, build it from scratch first and then compare it with the library routine.
7. **Exercises.** Mostly math, in the style of a mathematical statistics text, then a few coding exercises.

The rhythm is a sequence, not a template of labeled boxes. Do not add headings such as "Definition" or "Hand Example" at the section level. Let the prose carry the structure. Code appears inside the section where it helps. The closing Python lab collects larger experiments and the plots.

### 3.4 Definitions, theorems, examples

Number every Definition, Theorem, Lemma, and Example in one running count per chapter, written by hand, as a bold lead-in on its own paragraph:

```markdown
**Definition 7.1 (Rank).** The rank of a matrix is the dimension of its column space.

**Theorem 7.2 (Rank-Nullity).** For an $m \times n$ matrix $\mathbf{A}$, ...

*Proof.* ...

$\square$

**Example 7.3.** Let $\mathbf{A} = ...$
```

- Name a result when it has a standard name. Refer to results by name ("the rank-nullity theorem") or by number within a chapter ("Theorem 7.2"), and by chapter and number across chapters ("Theorem 7.2 in Chapter 7").
- A proof opens with *Proof.* in italics and ends with a line holding `$\square$`.
- Corollaries and remarks go in the prose, introduced by what they say.

### 3.5 Optional sections

Material that a reader can skip on a first pass without losing the thread is marked optional. Add `(Optional)` at the end of the heading and open the section with one italic sentence saying what it contains and that it can be skipped:

```markdown
### 14.8 The Cauchy-Binet Formula and the Laplace Expansion (Optional)

*This section generalizes the product rule for determinants. It can be
skipped on a first reading.*
```

Later sections must not depend on optional ones. If a result proved in an optional section is needed later, state the result in the main text. Chapters 12 and 19 are optional as wholes.

### 3.6 Stories and placeholders

A story is a concrete setting that makes an abstract idea memorable: five students and their exam scores, four web pages linking to each other, a blurry photograph. Use one wherever it helps, and skip it where the mathematics is already concrete. Each chapter's planned stories are listed in `OUTLINE.md`.

When a section needs a story but no good one is available yet, leave a placeholder. Write it as its own paragraph, starting with the marker and saying what the story should do:

```markdown
**[STORY NEEDED]** A setting where two measurements carry the same
information, to motivate linear dependence before the definition.
```

Keep the marker spelled exactly as shown so it can be found with `grep -rn "STORY NEEDED" chapters/`. Placeholders must be resolved or removed before a chapter is final.

---

## 4. Voice and Prose

The book is written for a reader who took linear algebra about five years ago and remembers part of it. The goal is that the reader understands what is going on under the hood, can do the calculations by hand on small cases, and can use the methods in code.

- **Start gently.** Begin each topic from what the reader probably remembers. Name the thing, say what it does in plain language, then make it precise.
- **Explain why before how.** Each new tool appears because a problem needs it. State the problem first.
- **Show the picture.** Whenever a concept has a geometric meaning, draw it or describe it before the algebra.
- **Write plainly.** Short sentences, active voice, concrete nouns. Prefer "the matrix swaps the two axes" to "the matrix effects an axis transposition."
- **Be complete.** Gentle never means skipping a step. Never write "it is easy to show" or "it is trivial."
- **Avoid these:** "trivially," "it is easy to see," "clearly," "obviously," "simply," "note that," "it is worth noting," "crucially," "powerful," "elegant," "robust" (except as a technical term), and rhetorical questions used as filler.
- **Avoid em dashes** and "not X, but Y" constructions. Use a comma, a colon, parentheses, or a new sentence.
- **Address the reader as "you"** sparingly, mainly in instructions. Use "we" for derivations done together.
- **Be honest about limits.** When a result is taken from the literature instead of proved, say so in one sentence.
- **Cross-references:** write "Section 4.2" and "Chapter 5" in running prose. Use "§4.2" only inside parentheses, tables, and the Chapter at a Glance box. Appendices are "Appendix A."
- **Self-containment.** Every chapter defines what it uses. A forward reference points to a later chapter by name and says what will be done there. Never tell the reader to look elsewhere to understand the current point.

---

## 5. Mathematics

### 5.1 Notation

All symbols come from `NOTATION.md`. Two rules apply:

- **First use.** A symbol may not appear in a chapter before the section listed as its first introduction in `NOTATION.md`, except in the Chapter at a Glance box. When a symbol is introduced, define it in words in the same sentence or the next one. A forward reference to a later chapter is written in words ("the singular values of Chapter 18"), not with the symbol.
- **New symbols.** If a draft needs a symbol that is not in `NOTATION.md`, check for clashes, add it to the right table (or to "Symbols Used in One Chapter Only"), and tell the author.

The essentials:

- Vectors are bold lowercase, matrices bold uppercase, scalars italic. Greek vectors and matrices use `\boldsymbol`.
- Vectors are columns. Transpose is a prime: $\mathbf{A}'$, not $\mathbf{A}^T$ or $\mathbf{A}^\top$.
- The size of a generic matrix is $m \times n$. A data matrix is $n \times p$.
- The four fundamental subspaces are $\mathcal{C}(\mathbf{A})$, $\mathcal{N}(\mathbf{A})$, $\mathcal{C}(\mathbf{A}')$, $\mathcal{N}(\mathbf{A}')$.
- Singular values form $\mathbf{D}$, never $\boldsymbol{\Sigma}$. The covariance matrix is $\boldsymbol{\Sigma}$.

### 5.2 Typesetting rules

| Write | Not | Why |
| :--- | :--- | :--- |
| `\mathbf{x}`, `\mathbf{A}` | `\bm{x}`, `\vec{x}` | `\bm` is not in MathJax by default |
| `\boldsymbol{\beta}`, `\boldsymbol{\Sigma}` | `\mathbf{\beta}` | `\mathbf` does not bold Greek letters |
| `\operatorname{rank}`, `\operatorname{tr}`, `\det` | `rank`, `\text{tr}` | Upright operator names with correct spacing |
| `\lvert x \rvert`, `\lVert \mathbf{x} \rVert` | `|x|`, `\|x\|` | A bare `|` breaks Markdown tables |
| `\mathbf{a}_{\ast j}` | `\mathbf{a}_{*j}` | A bare `*` can be read as Markdown emphasis |
| `[\mathbf{A} \mid \mathbf{b}]` | `[A | b]` | Same reason |
| `\langle \mathbf{x}, \mathbf{y} \rangle` | `<x, y>` | Proper angle brackets |
| `\dots` | `...` | Proper ellipsis |
| `\begin{aligned}` inside `$$` | `\begin{align}` | `align` cannot sit inside display math |
| `\tfrac{1}{2}` inline | `\frac{1}{2}` inline | Keeps line spacing even |
| `\mathbb{R}` | `R`, `\Bbb{R}` | The standard blackboard bold |

### 5.3 Inline and display math

- Inline math uses single dollars: `$\hat{\boldsymbol{\beta}}$`. No space just inside the dollars. Write `$x$`, never `$ x $`.
- A literal dollar sign in prose must be escaped: `\$3,000`.
- Display math uses `$$` on its own line before and after, with **no blank lines inside**. A blank line ends the math block and breaks the build.

```markdown
The projection of $\mathbf{y}$ onto the line through $\mathbf{x}$ is

$$
\hat{\mathbf{y}} = \frac{\mathbf{x}'\mathbf{y}}{\mathbf{x}'\mathbf{x}}\,\mathbf{x}
$$

where ...
```

- Put a blank line before and after every display block. Punctuation after a display equation is optional; be consistent within a chapter.
- Do not number equations. Refer to them by what they say or by section.
- Matrices use `\begin{bmatrix} ... \end{bmatrix}`. Determinants use `\begin{vmatrix}` or `\det`. A partitioned matrix is a `bmatrix` with its blocks as entries.
- Write numbers in worked examples with the precision the reader can check by hand: integers or simple fractions where possible.

### 5.4 Proofs and derivations

- Show each step on its own line inside `\begin{aligned}`, or in prose between displays. Do not compress two algebraic moves into one line.
- Name an identity or earlier result when it is used ("by Theorem 7.2", "by the product rule for the transpose").
- After a result, say in one sentence what it means: "So a square matrix is invertible exactly when its columns are independent."
- Core theorems are proved in full. A proof that is long and not needed later goes in an optional subsection.
- When a result is cited without proof (for example the fundamental theorem of algebra), say so.

---

## 6. Code

### 6.1 Allowed libraries

`numpy` and `matplotlib` do almost everything. The Python standard library is always allowed.

`scipy` and `sympy` are allowed in a limited way. Use them only where `numpy` has no clean equivalent, and announce each use in the text with one sentence saying why:

- `scipy.sparse` for sparse storage and `scipy.sparse.linalg` for sparse solves (Chapters 2, 4, 20, 21).
- `scipy.linalg` where `numpy.linalg` lacks the routine: `lu`, `solve_triangular`, `cho_factor` and `cho_solve`, `schur`, `expm`.
- `sympy` for exact rational arithmetic in elimination (Chapter 3), the Jordan form (Chapter 19), and symbolic checks of small identities.

Nothing else is allowed: no `pandas`, `scikit-learn`, `statsmodels`, or `seaborn`. When both `numpy` and `scipy` could do a job, use `numpy`.

### 6.2 Style

- Fence code with ` ```python `. Use ` ```bash ` for shell commands.
- Keep every code line at **79 characters or fewer**. Code does not wrap in the PDF.
- Import as `import numpy as np`, `import matplotlib.pyplot as plt`, `import sympy as sp`, and `from scipy import linalg as sla` or the specific submodule.
- Seed every random computation with `rng = np.random.default_rng(<seed>)` and pass `rng` explicitly. Never use `np.random.seed` or the legacy global functions.
- Print small matrices readably: start the first block of a chapter with `np.set_printoptions(precision=3, suppress=True)`.
- Use `@` for matrix products and `A.T` for the transpose. Never use `np.matrix`.
- Matrices are always two-dimensional arrays. A vector is a one-dimensional array unless a column shape is needed, in which case say so with `reshape(-1, 1)`. Appendix A explains the difference once.
- Solve linear systems with `np.linalg.solve`. Do not form an explicit inverse unless the inverse itself is the point of the example.
- **From scratch, then compare.** When a chapter teaches an algorithm (elimination, Gram-Schmidt, the power method, Householder QR), write it first in plain `numpy` loops, then check it against the library routine and print the difference.
- **Check the math in code.** After a theorem, a short code block that tests it on a random matrix is welcome. Use `np.allclose` and say what is being checked.
- Each chapter's code blocks must run top to bottom as one script. Later blocks may use names defined in earlier blocks; never rely on a name from another chapter.

### 6.3 Numbers in the text

Every number reported in prose or tables that comes from computation must come from running the code shown in the chapter, with the seeds shown. Do not invent, round loosely, or carry over numbers from a different run. After any edit to code, re-run it and update the numbers. Hand-worked integer examples must be checked in code as well.

### 6.4 Figures

- Figures are produced by code the reader can run, either in a plotting block in the chapter or in the closing lab. The code saves to `figures/chNN/fig_N_k.png` from the repository's `linear-algebra-for-statistics` folder (or `figures/chNN/fig_sol_N_Ck.png` when produced by a coding solution).
- Use `matplotlib.use("Agg")` before importing `pyplot`, so the code runs without a display. Use `fig.tight_layout()` or `bbox_inches="tight"`.
- Link figures with a path relative to the chapter file:

```markdown
![Figure 1.2. The vector $\mathbf{y}$ and its shadow on the line through $\mathbf{x}$. The dashed segment is perpendicular to the line.](../figures/ch01/fig_1_2_projection.png)
```

- Number figures within the chapter, start the caption with the number, and say what the reader should notice.
- Look at every figure before describing it in the text. Describe only what the figure shows.
- Use colorblind-safe colors (the `viridis` colormap, or a fixed palette of blue, orange, and gray), one font size, labeled axes, and equal aspect ratio for any plot where angles or lengths matter.

---

## 7. Exercises and Solutions

Every chapter ends with an `## Exercises` section, then `## What Comes Next`.

### 7.1 Math exercises (the priority)

- 15 to 25 math exercises per chapter, in the style of a mathematical statistics text: computations by hand, short proofs, true-or-false with justification, and conceptual questions.
- Three groups, in this order:
  - **Warm-Up:** one or two steps, mostly hand computation on small matrices.
  - **Core:** the main ideas of the chapter, including proofs of results stated in the text.
  - **Stretch:** harder proofs, extensions, and questions that connect to the statistics threads.
- Number the exercises continuously through the chapter, `N.1`, `N.2`, and so on, in bold at the start of the paragraph: `**10.7.** Show that ...`
- Exercises use only symbols and results introduced up to the end of the chapter.
- Mark an exercise that needs a result from an optional section with "(uses Section N.k)".

### 7.2 Coding exercises (the complement)

- 3 to 5 per chapter, numbered `N.C1`, `N.C2`, and so on.
- Each one applies or checks an idea numerically: verify a theorem on random matrices, reproduce a figure, implement a short algorithm, or run a known-truth simulation.
- A coding exercise states what to print or plot, and what the reader should see.

### 7.3 Worked solutions

- Every exercise, math and coding, has a full worked solution in `solutions/chNN_solutions.md`.
- A solution shows its work: every algebraic step for a computation, a complete argument for a proof. A solution that only states the answer is incomplete.
- Format: a `# Solutions to Chapter N` heading, then each solution opening with the exercise number in bold, in the same order as the exercises.
- Coding solutions contain a complete python block that runs, with the output the reader should expect.
- Check numeric answers in code. Run the code in each solution block and compare with the answer written in the text.

---

## 8. Examples, Data, and Citations

- **Datasets.** Draw examples from the running threads in `OUTLINE.md`, and from small hand-made tables. Real data sets are not used.
- **Simulated data is labeled as simulated.** A story supplies the setting and the parameters supply the truth. Never present simulated numbers as real findings.
- **Known truth.** Prefer a simulation where the answer is known (for example two hidden abilities behind four subject scores), so the reader can check what a method recovers.
- **Citations.** Use pandoc citations, `[@key]`, with entries in `references.bib`, once the file exists. Cite only sources whose details you have checked. Never cite from memory. A sentence that names no author needs no key. Until `references.bib` exists, name sources in words and do not use keys.
- **Originality.** The text, examples, and exercises are written from scratch. Do not copy wording, worked examples, or exercises from other textbooks. Standard results and standard names are fine; the way they are explained and exercised must be this book's own.

---

## 9. Markdown Details

- Bullets use `-`. Numbered lists use `1.`, `2.`, and so on.
- Bold (`**...**`) is for lead-ins in lists, for a term at its definition, and for the Definition, Theorem, and Example lead-ins. Italic (`*...*`) is for book titles, light emphasis, and *Proof.* Do not use bold for emphasis in running prose.
- Tables use pipe syntax with a header row and a `| :--- |` separator. Keep tables to five columns or fewer and cells short.
- Never put a bare `|` inside a table cell, even in math. Use `\lvert` and `\rvert`, or `\mid`.
- Do not use raw HTML, footnotes, emoji, or images of equations.
- Do not use ASCII-art diagrams. Draw a figure instead.
- Escape Markdown-sensitive characters in prose when they are literal: `\$`, `\*`, `\_`.

---

## 10. Checklist Before Handing Off a Chapter

- [ ] Headings follow `#`, `##`, `###` without skipping, and match `OUTLINE.md`.
- [ ] The Chapter at a Glance box is present, Recall boxes number three or fewer, and there are no other boxes.
- [ ] All symbols match `NOTATION.md`, none appears before its first-introduced section, and any new symbol has been added there; no $\mathbf{A}^T$, no $\boldsymbol{\Sigma}$ for singular values, no bare `|` or `*` in math.
- [ ] Definitions, theorems, lemmas, and examples are numbered in one running count, and every proof ends with $\square$.
- [ ] Every core theorem is proved in full; skippable material is marked `(Optional)` and nothing later depends on it.
- [ ] Every abstract concept has a picture, a small example, or a `**[STORY NEEDED]**` placeholder.
- [ ] No Unicode math symbols in prose; no `$ x $` with inner spaces; no blank lines inside `$$` blocks.
- [ ] Every code line is 79 characters or fewer, only allowed libraries are used (each `scipy` or `sympy` use announced), and all code runs top to bottom.
- [ ] Every computed number in the text matches the output of the code shown.
- [ ] 15 to 25 math exercises and 3 to 5 coding exercises, in the three groups, and every exercise has a full worked solution in `solutions/`.
- [ ] No banned phrases ("trivially," "clearly," "it is easy to see") and no em dashes.
- [ ] The chapter defines everything it uses and does not require the reader to consult another book.

---

## 11. Scripts

Reusable tools live in `scripts/`. When you write a script that you run more than once while drafting (a linter for this guide, a check that solutions match exercises), save it there with a docstring that says what it does, and add it to this list. Do not leave working tools in a temporary folder.

| Script | What it does |
| :--- | :--- |
| `scripts/run_chapter_code.py` | Runs all python blocks of a chapter or solutions file (or `--all`) as one script from the book folder; reports errors, run time, and code lines over 79 characters; `--show-output` prints what the code prints |
| `scripts/check_book.py` | Structural and style checks across the whole book: titles and sections against `OUTLINE.md`, heading levels, `---` before each `##`, banned phrases, em dashes, Unicode in prose, math spacing, exercise and solution pairing, box counts, "Section N.k" references that must resolve, and citations of other chapters' theorem numbers (Chapter 1 excepted) |

Run both before handing off a chapter or a solutions file. The code runner takes the file to run (`--show-output` shows what the code prints), and the checker takes no arguments:

```bash
python3 scripts/check_book.py
```

Run the code runner on one file like this:

```bash
python3 scripts/run_chapter_code.py chapters/ch01_vectors_and_geometry.md --show-output
```
