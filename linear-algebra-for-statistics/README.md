# Linear Algebra for Statistics: A Gentle Introduction with Python

**Author:** Jonathan Navarrete
**Status:** Planning draft (outline, notation, and style guide written; no chapters yet)
**Tagline:** *Everything you half-remember from linear algebra, rebuilt so it works.*

---

## What This Is

A textbook on linear algebra and matrix analysis for statistics, for readers who took an introductory course about five years ago and remember part of it. It covers a full course, from vectors and elimination through the SVD, quadratic forms, Kronecker products, and abstract vector spaces. It starts slowly, leans on pictures and small examples, and applies each idea in Python.

It is a companion to *Spatial Data Analysis: A Linear Models and Matrix Approach* in the sibling folder, and it is independent of it. Each book is written to be read alone: this one defines every symbol and idea it uses, and nothing here requires the other book.

## Start Here

Read these files in this order:

1. **This README**: purpose, decisions made, status, and next steps.
2. **`OUTLINE.md`**: audience, design principles, the 24 chapters and 4 appendices with their sections and running stories, and a coverage checklist.
3. **`NOTATION.md`**: every symbol, where it is first introduced, and the letters that serve two roles.
4. **`MARKDOWNSTYLE.md`**: voice, structure, math typesetting, code rules, and the exercise system. Every chapter must follow it.
5. **`book.toml`**: title page, parts, and the one-line chapter descriptions used by the build.

## Decisions Made

| Topic | Decision |
| :--- | :--- |
| Reader | Took an introductory linear algebra course about five years ago. Early chapters recall and then rebuild. |
| Order | Geometry first (vectors, projection), then elimination and factorizations. Least squares arrives early, in Chapter 10. |
| Statistics | Three threads (regression, covariance, principal components) run through every part. A closing chapter covers matrices in statistics using means and covariances only. |
| Rigor | Full statements. Core theorems proved in full. Heavier proofs marked optional, and nothing later depends on them. |
| Exercises | Mostly math, in the style of a mathematical statistics text, with a full worked solution for every exercise (in `solutions/`). A few coding exercises complement them. |
| Python | `NumPy` and `matplotlib` by default. `SciPy` and `SymPy` only where `NumPy` has no clean equivalent, each announced in the text. |
| Notation | Its own, in `NOTATION.md`. It happens to agree with the spatial book on bold vectors and matrices and on the prime for transpose, but it is not bound to it. Appendix C is an optional bridge. |
| Independence | The two books never require each other. The spatial book is not edited as part of this project. |
| Originality | All text, examples, and exercises are written from scratch. The reference text appears only in the coverage checklist in `OUTLINE.md`. |

## Layout

```
linear-algebra-for-statistics/
├── README.md        # This file
├── OUTLINE.md       # Table of contents and running stories
├── NOTATION.md      # Notation
├── MARKDOWNSTYLE.md # Style guide
├── book.toml        # Build metadata
├── chapters/        # chNN_*.md and appX_*.md (empty so far)
├── solutions/       # chNN_solutions.md, worked solutions (empty so far)
├── figures/         # chNN/ figures produced by chapter code (empty so far)
└── scripts/         # reusable tools (none yet)
```

The build uses the shared tool in the repository's `tools/manuscript/`:

```bash
python -m tools.manuscript combine linear-algebra-for-statistics
```

## Next Steps

- [ ] Author reviews `OUTLINE.md`, `NOTATION.md`, and `MARKDOWNSTYLE.md` and decides on changes.
- [ ] Draft Chapter 0 and Chapter 1 as the reference chapters that set voice, structure, and level of detail, with their exercises and solutions.
- [ ] Write the helper scripts the style guide mentions (a linter, a runner for the python blocks of a chapter, and a check that every exercise has a solution).
- [ ] Draft Chapters 2 to 23 and Appendices A to D, in outline order, reviewing as we go.
- [ ] Create `references.bib` with checked entries once the book names sources.
