# Open Questions

Collected while drafting Chapters 2 to 23 and the appendices (December 2026). All mechanical, notation, cross-reference, style-guide, optional-proof, and build-tool items from the initial review have been resolved; only the items requiring your editorial judgment or human read-through remain below.

**State of the draft.** All 24 chapters (0 to 23) and Appendices A to D exist and compile into `MANUSCRIPT.md` and `MANUSCRIPT.pdf` (`python3 -m tools.manuscript build linear-algebra-for-statistics`). `scripts/check_book.py` reports 0 problems across all 28 files, and `scripts/run_chapter_code.py` runs clean. Remaining for human review: reading the chapters for voice and pedagogy, checking GitHub MathJax rendering, and deciding whether to trim any chapters.

---

## Remaining Editorial Decisions

1. **Length and trimming (was A.2).** The brief was 4,500 to 7,000 words (`wc -w`, which counts every LaTeX token, so real prose is roughly 60 to 70 percent of this). Chapters 2 to 8 and 21 to 22 run longer, led by Chapter 3 (12,086 tokens) and Chapter 7 (10,264 tokens).
   - Trim candidates: Chapter 2 (Theorem 2.13, Example 2.25's 4 by 4 display); Chapter 3 (the heat-pivot theorem, §3.8.1, the long proof of Theorem 3.13); Chapter 5 (Theorem 5.15, the second half of Example 5.29, exercises 5.8 and 5.18); Chapter 9 (the §9.1.3 narrative, the five-students code block in §9.3.1); Chapter 21 (§21.8, for example Theorem 21.26, and the sparse block); Chapter 22 (parts of §22.2 and §22.5).
   - **Recommendation:** Read Chapters 2 and 3 first, then trim only redundant examples or verbose displays while keeping complete proofs.

2. **Human read-through & external checks.**
   - Read Chapters 2 and 3 (longest, and where voice may drift furthest from Chapter 1) and spot-check the generated `MANUSCRIPT.pdf` and GitHub MathJax rendering (especially `array` vertical-bar augmented matrices in Chapter 3 and `\mathsf{H}` in Chapters 15+).
   - Verify Appendix D's book list and descriptions match the editions and multivariate-analysis texts you want to recommend, and create `references.bib` if you later cite sources with keys.
   - Have a second reader try selected exercises with solutions hidden.
   - Optional: review `git` history (`3093d99` / `preview-book.pdf`) before merging to `main`.

---

## Resolved in This Pass

- **A.1 (RREF naming):** Standardized on $\operatorname{rref}(\mathbf{A})$ across Chapters 5, 6, 7 and their solutions, and promoted $\operatorname{rref}(\mathbf{A})$ to the Chapter 3 table in `NOTATION.md`.
- **A.3 & E.6 (Symbol collisions):** Renamed Chapter 3's heat matrix $\mathbf{K}_n \to \mathbf{T}_n$ (matching Chapters 20 and 21) and Chapter 23's orthogonal matrix $\mathbf{O} \to \mathbf{Q}$ (avoiding collision with $\mathbf{O}$); kept Chapter 16's $\mathbf{E}_j$ local; added $\bar{z}, \forall, \exists$ to `NOTATION.md`.
- **A.6 & E.8 (`MARKDOWNSTYLE.md`):** Updated solutions heading to `# Solutions to Chapter N` and documented `fig_sol_N_Ck.png`.
- **B & C (Proofs & precision):** Added the spectral-norm Eckart-Young proof in Chapter 18, the OLS = GLS zero-eigenvalue verification in Chapter 23, the $(n+1)$ cofactor scaling phrasing in Chapter 14, and R's `qr(A)` `1e-7` tolerance note in Appendix C.
- **D.4 (Stale reference):** Updated Chapter 19's notes on Chapter 21 to reflect that Chapter 21 uses the Schur form so Chapter 19 remains optional.
- **E.9 (Figures):** Adjusted Figure 2.1 axis limits to remove right-side whitespace and moved Figure 21.1's legend outside the unit square.
- **A.9 & A.10 (Build & PDF):** Added `dot.o`/`plus.o` normalization in `tools/manuscript/typst_pdf.py`, added opt-in `[appendices] include = true` support in `tools/manuscript/combiner.py`, `templates/book.typ`, and `book.toml`, and verified the full `MANUSCRIPT.pdf` build.
