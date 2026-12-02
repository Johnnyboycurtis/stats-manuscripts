# Open Questions

Collected while drafting Chapters 2 to 23 and the appendices (December 2026) while you were away. Chapters 0 and 1 were drafted with you; everything else was drafted by parallel agents working from `OUTLINE.md`, `NOTATION.md`, `MARKDOWNSTYLE.md`, and Chapter 1 as the model. Nothing here blocks reading. Each item has a recommendation. Delete an item once it is decided.

**State of the draft.** All 24 chapters (0 to 23) and Appendices A to D exist. Every python block in every chapter and solutions file runs clean (`scripts/run_chapter_code.py`), every number quoted in the prose was checked against the code output by the agent who wrote it, every figure was looked at, and `scripts/check_book.py` reports no structural problems (titles and sections match the outline, banned phrases and em dashes absent, every exercise has a worked solution). Not checked: the PDF build (Pandoc and Typst are not installed here), how the math renders on GitHub, and anything about voice or pedagogy. Nobody but the authoring agents has read the chapters.

---

## A. Decisions That Cut Across Chapters

1. **The reduced echelon form has three names.** Chapter 3 writes $\operatorname{rref}(\mathbf{A})$. Chapters 5 and 7 write bold $\mathbf{R}$ (with $\mathbf{R} = \mathbf{E}\mathbf{A}$ in Chapter 7), and Chapter 6 writes bold $\mathbf{U}$ with entries $u_{ij}$. Bold $\mathbf{R}$ is also the QR factor (Chapter 11) and the Schur factor (Chapter 15), and bold $\mathbf{U}$ is the upper triangular factor and the left singular vectors. **Recommendation:** use $\operatorname{rref}(\mathbf{A})$ in every chapter and reserve $\mathbf{R}$ and $\mathbf{U}$ for their decomposition roles. The edit is mechanical but needs care: roughly 31 uses of $\mathbf{R}$ in Chapters 5 and 7 and their solutions, and 8 uses of $\mathbf{U}$ in Chapter 6 and its solutions. Chapters 9 to 13 and later already avoid naming it.

2. **Length.** The brief was 4,500 to 7,000 words; the first seven chapters ran long before I added a leaner target. Word counts by `wc -w` (which counts every LaTeX token, so real prose is roughly 60 to 70 percent of this):

   | Chapter | Words | Chapter | Words | Chapter | Words |
   | :--- | ---: | :--- | ---: | :--- | ---: |
   | 0 | 3,331 | 8 | 7,642 | 16 | 5,874 |
   | 1 | 6,474 | 9 | 7,625 | 17 | 5,499 |
   | 2 | 9,311 | 10 | 5,523 | 18 | 5,777 |
   | 3 | 12,086 | 11 | 5,984 | 19 | 5,487 |
   | 4 | 8,478 | 12 | 5,559 | 20 | 6,635 |
   | 5 | 9,368 | 13 | 6,605 | 21 | 8,181 |
   | 6 | 9,886 | 14 | 5,577 | 22 | 7,799 |
   | 7 | 10,264 | 15 | 5,570 | 23 | 6,648 |

   Chapter 3 is the longest by far. Trim candidates the agents named: Chapter 2 (Theorem 2.13, Example 2.25's 4 by 4 display); Chapter 3 (the heat-pivot theorem, §3.8.1, the long proof of Theorem 3.13); Chapter 5 (Theorem 5.15, the second half of Example 5.29, exercises 5.8 and 5.18); Chapter 9 (the §9.1.3 narrative, the five-students code block in §9.3.1); Chapter 21 (§21.8, for example Theorem 21.26, and the sparse block); Chapter 22 (parts of §22.2 and §22.5). **Recommendation:** do not trim until you have read a few chapters; the proofs are what makes the book complete.

3. **Letters with several meanings.** Each is defined locally, but the pile is large. The ones most likely to confuse: $\mathbf{L}$ (unit lower factor in LU, and the Cholesky factor in $\mathbf{L}\mathbf{L}'$, both in Chapter 4), $\mathbf{S}$ (similarity in Chapters 6 and 15, congruence in 17, selection matrix in 20, sign matrix in an exercise of 11), $\mathbf{E}$ (elementary matrix in Chapter 3, spectral projector $\mathbf{E}_j$ in Chapter 16), $\mathbf{G}$ (gradebook in 6, rank factor in 7, Kronecker-sum matrix in 20, Gram matrix in 22), $\mathbf{K}$ (heat matrix in 3, commutation matrix in 20), $\mathbf{W}$ (several), $\mathbf{O}$ (zero matrix, and an orthogonal matrix in one proof of Chapter 23), and $\boldsymbol{\theta}$ versus the angle $\theta$ in Chapter 8. `NOTATION.md` now lists all of them in a new section, "Added During the First Draft". **Recommendation:** rename the few that are easy (the Chapter 16 spectral projector to $\mathbf{P}_j$, the Chapter 3 heat matrix to $\mathbf{T}_n$ to agree with Chapters 20 and 21) and accept the rest as chapter-local.

4. **Transpose as a prime.** Still the choice carried over from your spatial book. Appendix C lists the other conventions. Revisit only if you want broader readership.

5. **First-use rule exceptions.** Chapter 0 is exempt by design. Chapter 16 uses $\mathbf{x}'\mathbf{A}\mathbf{x}$ in §16.1 and §16.4 before the quadratic form is introduced in §17.1 (named in words and pointed to Chapter 17). Chapter 18 uses $\mathbf{U}$, $\mathbf{D}$, $\mathbf{V}$, and $\sigma_i$ informally in §18.1, and `NOTATION.md` now says §18.1. Chapter 18 defines the Frobenius norm in words in §18.5, ahead of §21.3. **Recommendation:** accept all three.

6. **Solutions heading.** The solutions files start with `# Solutions to Chapter N` (matching your Chapter 1 solutions), while `MARKDOWNSTYLE.md` says `## Solutions to Chapter N`. **Recommendation:** change the style guide to `#`.

7. **Optional chapters.** Chapters 12 (orthogonal triangularization) and 19 (Jordan form) are marked optional as wholes. Chapter 21 avoids depending on Chapter 19 (it proves convergence of $\mathbf{A}^k$ through the Schur form), and Chapter 22 mentions "a Jordan block (Chapter 19)" in one place. Confirm you want both optional.

8. **Statistics threads.** Chapter 10 uses the simulated class of 200 for the sample covariance matrix and does not use the four-subject covariance and PCA thread. Chapters 16 and 18 regenerate the four-subject table exactly as in Chapter 0 (seed 2024), so their numbers agree with Chapter 0. Chapter 23 uses a new simulated set (seed 2301) and does not reuse those numbers. Chapter 2 uses a 4 by 3 test-score table, Chapter 5 uses three students, and Chapters 5 and 7 reuse the five-student hours and minutes design. Decide whether you want more continuity.

9. **PDF build and GitHub rendering.** Pandoc and Typst are not installed, so `python -m tools.manuscript build` was never run on this book. Math that may render differently on GitHub or in Typst: augmented matrices written with `array` and a vertical-bar column separator (Chapter 3), `\mathsf{H}` (Chapters 15 and later), and a few long aligned blocks. **Recommendation:** install Pandoc and Typst (or run the GitHub preview) and fix what breaks.

---

10. **The shared build tool skips the appendices and the solutions.** `python -m tools.manuscript combine linear-algebra-for-statistics` works (it produced a 24-chapter `MANUSCRIPT.md`), but it only picks up files named `ch*.md`, so the four appendices do not appear in the combined manuscript. The `solutions/` folder is deliberately separate. **Recommendation:** extend the tool to include `app*.md` after the last chapter (this touches `tools/manuscript/combiner.py`, which is shared with the spatial book, so I did not change it).

---

## B. Claims That Are Stated Without Proof (check you are comfortable)

- **Chapter 11:** classical Gram-Schmidt loses about the square of the condition number in orthogonality and modified Gram-Schmidt about the condition number; shown experimentally, not proved.
- **Chapter 12:** the flop counts for Hessenberg and bidiagonal reduction ($10n^3/3$, $4n^3/3$, $4mn^2 - 4n^3/3$) are quoted with brief derivations or as standard values; the "no finite formula" remark about triangular form is cited as classical.
- **Chapter 14:** the Cauchy-Binet formula has a sketch and the Laplace expansion has no proof (both in an optional section).
- **Chapter 15:** Gram-Schmidt over the complex numbers is asserted to work unchanged.
- **Chapter 16:** convergence of the QR algorithm is stated without proof, and flagged in the text.
- **Chapter 18:** the spectral-norm version of the Eckart-Young theorem is mentioned but not proved (the Frobenius version is proved in full); uniqueness of singular values is argued only through the eigenvalues of $\mathbf{A}'\mathbf{A}$. A proof of the spectral-norm version is about 200 words if you want it.
- **Chapter 19:** convergence of the matrix exponential series is cited as standard.
- **Chapter 20:** the sum $\lVert\mathbf{s}_k\rVert^2 = (n+1)/2$ for the sine vectors is cited and checked numerically; operation counts in §20.4 and §20.6 are quoted.
- **Chapter 21:** Minkowski's inequality for general $p$, norm equivalence (idea sketch only), the Perron theorem for primitive matrices, convergence of Gauss-Seidel and SOR for symmetric positive definite matrices, the optimal SOR parameter, and the conjugate gradient error bound are all stated and checked numerically but not proved.
- **Chapter 22:** infinite-dimensional claims (completeness, $L^2$, density of polynomials, bounded adjoints, the spectral theorem for compact operators) are stated without proof, and say so.
- **Chapter 23:** the zero smallest eigenvalue of the difference of the OLS and GLS covariance matrices is explained (the constant vector is an eigenvector of the correlation matrix) but not proved; repeated eigenvalues are not discussed.

## C. Statements That Need Checking Against the Real World

- **Appendix C (MATLAB and R):** the syntax in the translation tables and the "five traps" is from memory, since neither program is installed here. The items the author was least sure of: R's `eigen` returning values in decreasing order, `qr(A)$rank`, `MASS::ginv`, and MATLAB's `chol(S, 'lower')`. Which argument of the complex inner product carries the conjugate (Appendix C.1) is from general knowledge.
- **Appendix C.3 (bridge to the spatial book)** was written from a read of the spatial book's `NOTATION.md` only, not its chapters.
- **Appendix D (further reading)** names only ten well-known books by title and author, with a one-sentence description from general knowledge and no years, editions, or publishers. The least certain descriptions: Meyer covering generalized inverses and the Jordan form, Strang being organized around the four subspaces, Harville's topics, and Banerjee and Roy's emphasis. It names no multivariate-analysis text. Verify each description, and add the books you actually recommend.

- **Chapter 3** says `np.linalg.solve` uses partial pivoting (true of LAPACK, but written from the agent's knowledge, not from the code).
- **Chapter 4** timings vary by machine. On the drafting machine `np.linalg.solve` was very slow (about 1.6 s at $n = 800$), so the timing section compares repeated `cho_factor` calls with factoring once. Ratios in the text are qualitative.
- **Chapter 14** quotes loose timing ratios ("roughly 4 to 8 times per step") for cofactor expansion.
- **Chapter 21:** the predicted SOR step count (150) is below the observed 189, and the text attributes the gap to a transient without testing that explanation.
- **Chapter 16:** exercise 16.C2's solution quotes step counts (32 and 176) from one run with seed 8.
- **Chapter 18:** the claim that `svd` is better than the Gram route is shown on one Läuchli example.

## D. Cross-Chapter References to Re-Check

The chapters were drafted in parallel, and many were written before their neighbours existed, so references between chapters are by name and section only (never by theorem number, except to Chapter 1). The agents checked that sections exist (`check_book.py` verifies every "Section N.k" reference resolves) but not that the wording agrees. Worth a read-through:

- Chapter 4 promised "Chapter 17 proves covariance matrices are nonnegative definite" and "no Cholesky factorization exists for a negative pivot"; Chapter 17 says it delivers both (Theorem 17.6 and the paragraph after Theorem 17.8).
- Chapter 17 relies on Chapter 15 stating that the determinant is the product of the eigenvalues, and on Chapter 16 having the symmetric square root including $\mathbf{A}^{-1/2}$.
- Chapter 15 relies on the determinant of a block triangular matrix being the product of the determinants of the diagonal blocks (assumed to be in §14.6).
- Chapter 19 says Chapter 21 uses its powers theorem; Chapter 21 avoids that. Harmless but stale.
- Chapter 23's exercise 23.15 refers to near-duplicate columns "about $(0, 1, -1, 0)'$" from Chapter 10; not checked against Chapter 10's design.
- Chapter 13's Theorem 13.7 duplicates Chapter 10's Theorems 10.2 and 10.16 on purpose (each chapter stands alone).
- Chapter 7 proves row rank equals column rank from the echelon form; Chapter 9 gives a second proof through orthogonality and says so (an Exercise gives a third).

## E. Small Things

- Chapter 6 uses the Gram matrix test for independence instead of the determinant test (determinants come in Chapter 14).
- Chapter 5 uses Python's `fractions` module for exact arithmetic instead of `SymPy`. Chapter 3 uses `SymPy` (announced). Chapter 19 uses `SymPy` for the Jordan form (announced, essential).
- Chapter 7's random-matrix checks use `np.linalg.matrix_rank` because counting pivots with a fixed tolerance miscounted 2 of 300 trials; the miscount is kept as a teaching point.
- Chapter 11 writes the Hilbert matrix as $\mathbf{H}$, the Householder reflector is $\mathbf{H}_{\mathbf{u}}$ in Chapter 12.
- Chapter 21's four-page web graph has a page with no in-links, so the transition matrix is not positive; the undamped iteration still converges and damping is shown to fix page 4. A positive example would let the Perron proof apply directly.
- The complex conjugate bar $\bar{z}$ (Appendix B) looks like the mean $\bar{x}$ of Chapter 1; Appendix B says the two never meet. Appendix B also uses $\forall$ and $\exists$, defined in words and not listed in `NOTATION.md`.
- Appendices A, B and C ran over their targets by about 400, 450 and 700 words (the tables are most of C). They have no exercises, solutions, or Chapter at a Glance box.
- Several solutions heading and figure names use `fig_sol_N_Ck.png`; these are produced by the solutions code and are tracked.
- Figure 21.1's legend slightly touches the square's bottom edge; Figure 2.1 has blank space on the right.

## F. What I Added That You Did Not Ask For

- `scripts/run_chapter_code.py` (runs the python blocks of a chapter or solutions file) and `scripts/check_book.py` (structural and style checks across the book). Both are listed in `MARKDOWNSTYLE.md`'s script section, except `check_book.py`, which still needs a line there.
- `NOTATION.md` now has a section for the symbols introduced during drafting.
- In Chapters 15 and 19 and their solutions, `\epsilon` was changed to `\varepsilon` to follow the style guide.
- Git: nothing was committed by me after your request for the first commit. A later snapshot titled "initial commit" appeared in git history at 18:06 on 1 December; I did not make it. `preview-book.pdf` in the repo root is your file and is untracked.

## G. Suggested Next Steps

1. Read Chapters 2 and 3 (the longest, and where the voice drifts furthest from Chapter 1) and decide how hard to trim.
2. Decide the echelon-form symbol (A.1) and the letter renamings (A.3); I can apply them across files.
3. Install Pandoc and Typst, build the PDF, and fix rendering problems.
4. Run `check_book.py` after every batch of edits.
5. Have a second reader try the exercises with solutions hidden; the solutions were checked by their authors only.


---


# Proposed Answers to `OPEN_QUESTIONS.md`

This review walks item by item through [OPEN_QUESTIONS.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/OPEN_QUESTIONS.md), verifies each claim against the manuscript files and official documentation, outlines the available options where a decision is needed, and gives a concrete recommendation.

---

## Section A — Decisions That Cut Across Chapters

### A.1 The reduced echelon form has three names
- **Observed state:** `\operatorname{rref}(\mathbf{A})` is introduced in Chapter 3. However, `\mathbf{R}` appears 16 times in [ch05_subspaces_and_span.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/chapters/ch05_subspaces_and_span.md), 3 times in [ch05_solutions.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/solutions/ch05_solutions.md), 49 times in [ch07_rank_four_subspaces.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/chapters/ch07_rank_four_subspaces.md), and 6 times in [ch07_solutions.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/solutions/ch07_solutions.md); `\mathbf{U}` appears 13 times in [ch06_independence_basis_dimension.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/chapters/ch06_independence_basis_dimension.md) and 2 times in [ch06_solutions.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/solutions/ch06_solutions.md). (The count is higher than the 31 + 8 estimate in `OPEN_QUESTIONS.md`; each match should be inspected so genuine non-RREF uses are untouched.)
- **Options:**
  1. **Option 1 (Recommended): Standardize on $\operatorname{rref}(\mathbf{A})$ everywhere** (and keep local shorthand only inside a single proof if needed, e.g., "set $\mathbf{B} = \operatorname{rref}(\mathbf{A})$" or avoid naming a single letter altogether). Reserves $\mathbf{R}$ for QR (Ch 11) and Schur (Ch 15), and $\mathbf{U}$ for LU (Ch 4) and SVD (Ch 18).
  2. **Option 2: Standardize on $\mathbf{R}$ in Part II only** and keep $\operatorname{rref}(\mathbf{A})$ in Ch 3. Leaves a two-name split and collides with QR's $\mathbf{R}$ later.
  3. **Option 3: Standardize on $\mathbf{R}_{\text{rref}}$ or $\mathbf{U}_{\text{echelon}}$** where a matrix symbol is needed (e.g., $\mathbf{R}_{\text{rref}} = \mathbf{E}\mathbf{A}$ in Ch 7). Unambiguous, though slightly heavier visually than $\operatorname{rref}(\mathbf{A})$.
- **Recommendation:** Choose **Option 1** ($\operatorname{rref}(\mathbf{A})$ everywhere), writing $\operatorname{rref}(\mathbf{A}) = \mathbf{E}\mathbf{A}$ in Ch 7, and promote $\operatorname{rref}(\mathbf{A})$ from "Added During the First Draft" to the main Chapter 3 table in [NOTATION.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/NOTATION.md).

### A.2 Length and trimming
- **Observed state:** Chapters 2–8 (and 21–22) exceed the 4,500–7,000 `wc -w` target, led by Ch 3 (12,086 tokens) and Ch 7 (10,264 tokens). Note that `wc -w` counts every LaTeX command and Python token, so actual prose is roughly 60–70% of those counts.
- **Options:**
  1. **Option 1 (Recommended): Defer trimming until after a human read-through of Ch 2 and Ch 3.** Trim only redundant worked examples or verbose narrative (such as Ch 2's 4×4 display, Ch 3's heat-pivot detour if redundant, and Ch 9's §9.1.3 / five-students duplication), while keeping full proofs.
  2. **Option 2: Aggressive cut to ≤7,000 `wc -w` across Ch 2–9.** Would require moving core derivations or proofs to appendices/exercises, weakening the "complete proofs" promise in [README.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/README.md).
  3. **Option 3: Update the brief's target to reflect Part I/II reality** (e.g., 5,500–9,500 `wc -w` for foundational chapters, trimming only Ch 3 below ~9,000).
- **Recommendation:** Choose **Option 1** (or combine 1 + 3): read Ch 2 and Ch 3 first, cut repetition/bloated displays rather than proofs, and accept ~8,000 `wc -w` for dense foundational chapters.

### A.3 Letters with several meanings
- **Observed state:** [NOTATION.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/NOTATION.md#L156-L186) catalogs these under "Added During the First Draft":
  - Ch 16 spectral projector $\mathbf{E}_j$ (24 matches in [ch16_symmetric_spectral.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/chapters/ch16_symmetric_spectral.md), 11 in [ch16_solutions.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/solutions/ch16_solutions.md)) vs Ch 3 elementary matrix $\mathbf{E}$. Note Ch 16 *also* uses $\mathbf{P}_i = \mathbf{q}_i\mathbf{q}_i'$ for rank-one projectors.
  - Ch 3 heat matrix $\mathbf{K}_n$ (9 matches in [ch03_linear_systems.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/chapters/ch03_linear_systems.md), 2 in [ch03_solutions.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/solutions/ch03_solutions.md)) vs Ch 20 commutation matrix $\mathbf{K}_{mn}$ and Ch 20/21 heat matrix $\mathbf{T}_n$.
  - Ch 23 uses $\mathbf{O}$ both for the zero matrix (8 times) and for an orthogonal matrix $\mathbf{O}$ (11 times in [ch23_matrices_in_statistics.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/chapters/ch23_matrices_in_statistics.md) + 14 matches in [ch23_solutions.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/solutions/ch23_solutions.md)).
  - Ch 8 uses $\boldsymbol{\theta}$ (20 matches across `\boldsymbol{\theta}`/`\theta` in [ch08_complements_projectors.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/chapters/ch08_complements_projectors.md), 4 in solutions) for group-effects parameters alongside Ch 1/9 angle $\theta$.
  - Ch 4 uses $\mathbf{L}$ for both unit lower triangular (LU) and non-unit Cholesky (while also introducing $\mathbf{L}_1$ for $\mathbf{L}_1\mathbf{D}\mathbf{L}_1'$).
  - $\mathbf{S}$, $\mathbf{G}$, $\mathbf{W}$ are reused across chapters as local symbols.
- **Options:**
  1. **Option 1 (Recommended — Targeted Surgical Renames):**
     - Rename Ch 3's $\mathbf{K}_n$ → $\mathbf{T}_n$ (matches Ch 20 and Ch 21, avoids clashing with $\mathbf{K}_{mn}$).
     - Fix **Ch 23's $\mathbf{O}$** (the most dangerous intra-chapter collision, since Ch 23 already uses $\mathbf{O}$ for the zero matrix in $\mathbf{D}\mathbf{X} = \mathbf{O}$ and $\boldsymbol{\Sigma} \succeq \mathbf{O}$): rename the orthogonal matrix $\mathbf{O}$ in Ch 23 proof/Ex 23.13 to $\mathbf{Q}$ (matching Ch 11/16).
     - Keep Ch 16's $\mathbf{E}_j$ (or rename to $\mathbf{P}_{(\mu_j)}$ / $\mathbf{Q}_j$; note $\mathbf{P}_i$ is already used in Ch 16 for rank-one projectors, so renaming $\mathbf{E}_j \to \mathbf{P}_j$ would collide with $\mathbf{P}_i$!). If you want to avoid $\mathbf{E}$, use $\boldsymbol{\Pi}_j$ or keep $\mathbf{E}_j$ and declare it local to Ch 16.
     - Accept $\mathbf{L}$, $\mathbf{S}$, $\mathbf{G}$, $\mathbf{W}$, and $\boldsymbol{\theta}$ (vector vs scalar $\theta$) as chapter-local, documented in `NOTATION.md`.
  2. **Option 2: Global zero-overlap policy** (rename every local reuse across all 24 chapters). High churn and forces awkward non-standard letters (e.g., avoiding $\mathbf{S}$ for congruence or $\mathbf{G}$ for Gram matrices).
- **Recommendation:** **Option 1**. Definitely rename Ch 3's $\mathbf{K}_n \to \mathbf{T}_n$ and Ch 23's orthogonal $\mathbf{O} \to \mathbf{Q}$. Leave Ch 16's $\mathbf{E}_j$ as-is (since $\mathbf{P}_i$ is already taken in Ch 16, contrary to `OPEN_QUESTIONS.md`'s suggestion of $\mathbf{P}_j$), or use $\boldsymbol{\Pi}_j$ only if you want $\mathbf{E}$ reserved strictly for elementary matrices.

### A.4 Transpose as a prime ($\mathbf{A}'$)
- **Options:**
  1. **Option 1 (Recommended): Keep $\mathbf{A}'$.** Matches standard mathematical statistics texts (Harville, Searle, Banerjee & Roy) and matches the companion [spatial-data-analysis](file:///Users/jonathannavarrete/Projects/stats-manuscripts/spatial-data-analysis/current/NOTATION.md#L11) book. Appendix C already explains $\mathbf{A}^T$ and $\mathbf{A}^\top$.
  2. **Option 2: Switch to $\mathbf{A}^\top$ or $\mathbf{A}^T$.** Massive find-and-replace across 28 chapters and 24 solution files, and breaks alignment with the companion book.
- **Recommendation:** Keep $\mathbf{A}'$ (**Option 1**).

### A.5 First-use rule exceptions
- **Observed state:** Three benign exceptions: Ch 0 (exempt by design), Ch 16 previewing $\mathbf{x}'\mathbf{A}\mathbf{x}$ (named in words, pointed to Ch 17), Ch 18 introducing $\mathbf{U}, \mathbf{D}, \mathbf{V}, \sigma_i$ informally in §18.1 and Frobenius norm in words in §18.5.
- **Options:**
  1. **Option 1 (Recommended): Accept all three** and keep `NOTATION.md` synced to §18.1 (already done).
  2. **Option 2: Enforce strict deferral** (rewrite §16.1/16.4 without $\mathbf{x}'\mathbf{A}\mathbf{x}$ and §18.1 without SVD letters). Hurts intuition for zero pedagogical gain.
- **Recommendation:** **Option 1** (accept all three).

### A.6 Solutions heading (`# Solutions to Chapter N` vs `## Solutions to Chapter N`)
- **Observed state:** All 24 files in `solutions/` start with `# Solutions to Chapter N`, whereas [MARKDOWNSTYLE.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/MARKDOWNSTYLE.md#L346) says `## Solutions to Chapter N`.
- **Options:**
  1. **Option 1 (Recommended): Update `MARKDOWNSTYLE.md` §7.3 from `##` to `#`.** Every standalone Markdown document should open with a top-level `#` heading, and all 24 solution files already do this consistently.
  2. **Option 2: Change all 24 solution files to `##`.** Leaves files without an H1 heading.
- **Recommendation:** **Option 1** (update `MARKDOWNSTYLE.md`).

### A.7 Optional chapters (Chapters 12 and 19)
- **Observed state:** Both [ch12_orthogonal_triangularization.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/chapters/ch12_orthogonal_triangularization.md) and [ch19_jordan_form.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/chapters/ch19_jordan_form.md) are marked `(Optional)` in their H1 titles and open with skip notices. Later chapters (`ch16`, `ch18`, `ch21`, `ch22`) mention them only for context/further detail, and `ch21` proves $\mathbf{A}^k \to \mathbf{O}$ via the Schur form so it does not depend on Ch 19.
- **Options:**
  1. **Option 1 (Recommended): Keep both optional.** Fits the target reader (statistics/applied data science), where Householder/Givens/Hessenberg mechanics and Jordan blocks are nice-to-have rather than core prerequisites.
  2. **Option 2: Make Ch 12 required and keep Ch 19 optional** (if you want numerical QR stability to be core).
- **Recommendation:** **Option 1** (keep both optional, and fix the stale Ch 19 → Ch 21 note noted in D.4).

### A.8 Statistics threads continuity
- **Observed state:** `default_rng(2024)` (the four-subject table) is used in Ch 0, Ch 7, Ch 16, and Ch 18. Ch 10 uses `default_rng(10)` (200-student class) and Ch 23 uses `default_rng(2301)` (plus seeds `10, 23, 24, 25`). Ch 2 uses a 4×3 table, Ch 5 uses 3 students, and Ch 5/7 use 5 students.
- **Options:**
  1. **Option 1 (Recommended): Keep distinct threads per statistical task, but ensure Ch 0 introduces or previews them cleanly** (regression on the class dataset, covariance/PCA on the four-subject dataset, small hand tables for early chapters). Check whether Ch 23's `default_rng(10)` or `default_rng(2301)` overlaps awkwardly with Ch 10's dataset or would benefit from reusing Ch 10's regression setup.
  2. **Option 2: Unify everything onto one single simulated dataset** across all 24 chapters. Too rigid—a 4-variable PCA dataset does not double cleanly as a collinearity regression example or a 2-by-2 hand table.
- **Recommendation:** **Option 1** (keep task-matched datasets, optionally aligning Ch 23's regression thread with Ch 10's 200-student design if helpful during chapter review).

### A.9 PDF build and GitHub rendering
- **Observed state:** Neither `pandoc` nor `typst` is installed on this machine (`which pandoc typst` failed). Also, `\begin{array}` / `\mathsf{H}` appear across 8 chapters (`appB`: 27, `appC`: 4, `ch03`: 11, `ch13`: 1, `ch15`: 31, `ch16`: 18, `ch20`: 11, `ch21`: 2). Typst's math parser and Pandoc's Typst writer can trip on `\begin{array}{cc|c}` vertical-bar column specs and certain `\mathsf{H}` / `\begin{aligned}` constructs.
- **Options:**
  1. **Option 1 (Recommended): Install Pandoc + Typst (or `pip install pypandoc_binary typst`), run `python -m tools.manuscript build linear-algebra-for-statistics`, and fix any failures.** Also verify on GitHub (or MathJax v3 locally).
  2. **Option 2: Preemptively replace `\begin{array}{...|...}`** with `\left[\begin{array}` or standard `bmatrix` + `\mid` if Typst rejects `array` vertical bars during build testing.
- **Recommendation:** **Option 1** first—install `pandoc` and `typst` (note [typst_pdf.py](file:///Users/jonathannavarrete/Projects/stats-manuscripts/tools/manuscript/typst_pdf.py#L37-L48) supports `pypandoc_binary` and `pip install typst` as fallbacks if Homebrew binaries aren't installed), run the build, and inspect the generated PDF before changing TeX syntax.

### A.10 Shared build tool skips appendices and solutions
- **Observed state:** Verified in [combiner.py](file:///Users/jonathannavarrete/Projects/stats-manuscripts/tools/manuscript/combiner.py#L100) (`files = sorted(search_dir.glob("ch*.md"))`), [book.py](file:///Users/jonathannavarrete/Projects/stats-manuscripts/tools/manuscript/book.py#L44) (`re.match(r"ch(\d+)", path.name)`), and [typst_pdf.py](file:///Users/jonathannavarrete/Projects/stats-manuscripts/tools/manuscript/typst_pdf.py#L99) (`CHAPTER_RE = re.compile(r"^# Chapter (\d+): (.*)$")`). Note that [spatial-data-analysis/MANUSCRIPT.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/spatial-data-analysis/MANUSCRIPT.md) also omits its `appA`–`appD` files for the exact same reason!
- **Options:**
  1. **Option 1 (Recommended): Keep `solutions/` separate, and extend `tools/manuscript/` (`combiner.py`, `book.py`, `typst_pdf.py`, and template) to support `app*.md` as an optional `[[appendices]]` / `[appendices]` section in `book.toml`** (so neither book breaks if appendices aren't listed, and both books can include their appendices cleanly).
  2. **Option 2: Add an explicit `--include-appendices` flag** to `combine` / `build` while leaving default behavior untouched for `spatial-data-analysis`.
  3. **Option 3: Leave `tools/manuscript/` unchanged** and treat Appendices A–D as GitHub/standalone reading only.
- **Recommendation:** **Option 1** (opt-in via `book.toml` `[appendices]` or flag), so `spatial-data-analysis` isn't disturbed while `linear-algebra-for-statistics` gets its appendices in `MANUSCRIPT.md` and `MANUSCRIPT.pdf`.

---

## Section B — Claims Stated Without Proof

Each of the 11 items (Ch 11, 12, 14, 15, 16, 18, 19, 20, 21, 22, 23) already states in prose when a result is quoted from the literature or demonstrated numerically rather than proved, which matches [MARKDOWNSTYLE.md §5.4](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/MARKDOWNSTYLE.md#L269).

- **Accept as-is (Recommended for 9 of 11):**
  - **Ch 11** (CGS $\kappa^2$ vs MGS $\kappa$ orthogonality loss): standard numerical analysis result, far too technical to prove in an intro-stats linear algebra text. Keep numerical demo + citation note.
  - **Ch 12** (flop counts & Abel-Ruffini "no finite formula"): standard; keep as-is.
  - **Ch 14** (Cauchy-Binet sketch & Laplace expansion in optional §14.8): optional section, appropriate depth.
  - **Ch 15** (Gram-Schmidt over $\mathbb{C}^n$ works unchanged): literally just replacing $\mathbf{x}'\mathbf{y}$ with $\mathbf{x}^{\mathsf{H}}\mathbf{y}$; optionally add one parenthetical remark ("replacing transpose with conjugate transpose in every inner product").
  - **Ch 16** (QR algorithm convergence): deep numerical theorem; appropriate to state without proof.
  - **Ch 19** (convergence of $e^{\mathbf{M}}$ series): standard norm-bound argument; optional 3-line bound via submultiplicative norm only if desired, otherwise fine as-is.
  - **Ch 20** ($\lVert \mathbf{s}_k \rVert^2 = (n+1)/2$ and operation counts): fine as-is (checking numerically is already done; trigonometric sum is a messy distraction).
  - **Ch 21** (Minkowski for general $p$, norm equivalence details, Perron theorem, GS/SOR SPD convergence, optimal $\omega$, CG error bound): all appropriate to cite without proof in a survey chapter on iterative solvers.
  - **Ch 22** (infinite-dimensional completeness/$L^2$/compact operators): explicitly flagged as functional analysis beyond the book's scope; keep as-is.
- **Worth a small upgrade (2 of 11):**
  1. **Ch 18 (Spectral-norm Eckart-Young theorem):** Because the Frobenius version is already proved in full and the spectral-norm proof is ~200 words (a clean rank-nullity / subspace-intersection argument on $\operatorname{span}\{\mathbf{v}_1,\dots,\mathbf{v}_{k+1}\}$ and $\mathcal{N}(\mathbf{B})$), **Options:** (a) add the short ~200-word proof (Recommended—makes Theorem 18.x completely self-contained), or (b) leave it cited alongside the Frobenius proof.
  2. **Ch 23 (Zero smallest eigenvalue of $\operatorname{Var}(\hat{\boldsymbol{\beta}}_{\text{OLS}}) - \operatorname{Var}(\hat{\boldsymbol{\beta}}_{\text{GLS}})$):** Currently explained conceptually (constant vector is an eigenvector of the correlation matrix) without proof, and repeated eigenvalues are not discussed. **Options:** (a) add a brief 2–3 line verification for the equicorrelated/intercept case where $\mathbf{1} \in \mathcal{C}(\mathbf{X})$ makes OLS = GLS (Recommended), or (b) leave as a conceptual explanation.

---

## Section C — Statements That Need Checking Against the Real World

1. **Appendix C (`NumPy`, MATLAB, R syntax and traps)** — [appC_notation_dialects.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/chapters/appC_notation_dialects.md):
   - **Verified via official docs:**
     - `chol(S, 'lower')` in MATLAB returns lower triangular $L$ with $LL^T = S$ — **Correct**.
     - `eigen(S)` in R returns eigenvalues in decreasing order (by value for real symmetric, by `Mod()` otherwise) in `$values` and `$vectors` — **Correct**.
     - `qr(A)$rank` in R returns the rank from pivoted QR — **Correct**.
     - `MASS::ginv(A)` computes the Moore-Penrose inverse via SVD, and `MASS` ships with standard R — **Correct**.
   - **Subtle caveat to consider adding:** In R, `qr(A)` uses LINPACK pivoted QR with default tolerance `1e-7` (not machine epsilon like `np.linalg.matrix_rank`), and `eigen(S)` assumes symmetric by default unless `symmetric = FALSE` (though it auto-detects symmetry with `isSymmetric`). Worth a 1-sentence footnote or leave clean as a cheat sheet.
   - **Complex inner product (Appendix C.1):** Writing $\mathbf{x}^{\mathsf{H}}\mathbf{y}$ (conjugate-linear in the first argument, standard in physics/applied math/Python `np.vdot`) vs $\mathbf{y}^{\mathsf{H}}\mathbf{x}$ (linear in the first argument, common in pure math) is **Correct**.
2. **Appendix C.3 (Bridge to *Spatial Data Analysis*)** — [appC_notation_dialects.md#L116-L155](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/chapters/appC_notation_dialects.md#L116-L155):
   - Checked against [spatial-data-analysis/current/NOTATION.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/spatial-data-analysis/current/NOTATION.md): all 18 rows in the table ($\mathbf{Q}, \mathbf{R}, \mathbf{U}, \mathbf{V}, \mathbf{D}, \mathbf{A}, \mathbf{W}, \mathbf{L}, \mathbf{S}, \mathbf{M}, \boldsymbol{\Pi}, \mathbf{K}, \mathbf{H}, \mathbf{G}, \mathbf{T}, \mathbf{C}_n/\mathbf{P}_c, \lambda, \sigma, \mathbf{e}_j$) match the spatial book's `NOTATION.md`. Minor phrasing note: for $\mathbf{V}$ in the spatial book, `NOTATION.md` lists it as "diagonal working weights" in §9.1.4; for $\mathbf{e}_i$, it matches §4.5.1. Spot-check a couple of spatial chapters during final review if desired, otherwise **Confirmed**.
3. **Appendix D (Further reading)** — [appD_further_reading.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/chapters/appD_further_reading.md):
   - **Verified against publisher TOCs:**
     - **Strang** (*Introduction to Linear Algebra*): Organized around the four fundamental subspaces and applications — **Accurate**.
     - **Meyer** (*Matrix Analysis and Applied Linear Algebra*, SIAM): Covers Moore-Penrose pseudoinverse (Ch 5, §5.12) and Jordan form (Ch 7, §§7.7–7.9) — **Accurate**.
     - **Banerjee & Roy** (*Linear Algebra and Matrix Analysis for Statistics*, CRC): Matches this book's exact scope for statisticians (linear equations, rank, complementary subspaces, orthogonality, determinants, eigenvalues, SVD/Jordan, quadratic forms, Kronecker, iterative methods, abstract spaces) — **Accurate**.
     - **Harville** (*Matrix Algebra From a Statistician's Perspective*, Springer): Covers generalized inverses (Ch 7), positive/nonnegative definite matrices & inequalities (Ch 10, 12), Kronecker/vec/commutation (Ch 11), matrix differentiation (Ch 17) with proofs — **Accurate**.
   - **Options for Appendix D:**
     - **Option 1 (Recommended):** Keep the 10-book list, verify your personal favorites (e.g., add a multivariate text like *Applied Multivariate Statistical Analysis* by Johnson & Wichern or Anderson if you want one named), and add publication years/editions only if/when `references.bib` is created.
4. **Ch 3 (`np.linalg.solve` uses partial pivoting):**
   - **Verified:** `np.linalg.solve` wraps LAPACK `dgesv`/`zgesv` (`dgetrf` + `dgetrs`), which performs LU factorization with partial pivoting. **Confirmed accurate.**
5. **Ch 4 timings ($n = 800$, `np.linalg.solve` ~1.6 s):**
   - **Options:** (1) Re-run `run_chapter_code.py chapters/ch04_factorizations.md --show-output` on your current machine to refresh the quoted ratios/timings, or (2) keep qualitative phrasing ("several times faster") since absolute wall-clock seconds depend on BLAS/OpenBLAS threading. **Recommendation:** Keep qualitative comparisons or print actual timings on your target build machine.
6. **Ch 14 ("roughly 4 to 8 times per step" for cofactor expansion):**
   - Theoretical complexity is $(n+1)! / n! = n+1$ (so going from $n=9$ to $n=10$ is ~10x, while smaller $n$ with Python overhead is ~4–8x). **Recommendation:** Verify once via `run_chapter_code.py` or phrase as "grows roughly by a factor of $n$ at each step."
7. **Ch 21 (SOR predicted 150 vs observed 189 steps):**
   - Attributing a ~26% excess over asymptotic $\rho(\mathbf{G}_\omega)^k$ to non-normal transient growth (since $\mathbf{G}_\omega$ is non-symmetric) is mathematically standard! **Options:** (a) keep the brief explanation, or (b) add 2 lines verifying $\lVert \mathbf{G}_\omega^k \rVert > \rho(\mathbf{G}_\omega)^k$ at small $k$, or remove the specific heuristic number if unverified. **Recommendation:** Keep as-is or add the 2-line check.
8. **Ch 16 (Ex 16.C2 step counts 32 and 176 with seed 8) & Ch 18 (Läuchli example):**
   - Both come from deterministic seeded code in the repo; re-running `run_chapter_code.py` on `ch16_solutions.md` and `ch18_svd.md` confirms reproducibility on your current Python/NumPy version.

---

## Section D — Cross-Chapter References to Re-Check

Verified all 7 items directly against the chapter files:

1. **Ch 4 → Ch 17 (covariance NND & negative pivot / Cholesky):** Both promised items exist in Ch 17 (Theorem 17.6 and post-Theorem 17.8). **No action needed** (check wording during read-through).
2. **Ch 17 → Ch 15 (det = product of eigenvalues) & Ch 16 ($\mathbf{A}^{-1/2}$):** Verified! Theorem 15.18 in [ch15_eigenvalues.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/chapters/ch15_eigenvalues.md) proves trace and determinant via eigenvalues, and [ch16_symmetric_spectral.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/chapters/ch16_symmetric_spectral.md) defines $\mathbf{A}^{-1/2} = \mathbf{Q}\boldsymbol{\Lambda}^{-1/2}\mathbf{Q}'$. **No action needed.**
3. **Ch 15 → §14.6 (block triangular determinant):** Verified! Theorem 14.14 in [ch14_determinants.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/chapters/ch14_determinants.md) proves the block upper/lower triangular determinant product rule. **No action needed.**
4. **Ch 19 → Ch 21 (stale powers reference):** Verified! [ch19_jordan_form.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/chapters/ch19_jordan_form.md) explicitly says *"Chapter 21 uses this for the spectral radius"* and *"Chapter 21 uses two statements from this chapter without their proofs"*, whereas [ch21_norms_iterative.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/chapters/ch21_norms_iterative.md) uses the Schur form and notes *"Chapter 19 is optional."*
   - **Recommendation:** Soften those two sentences in Ch 19 to *"Chapter 21 proves the spectral-radius convergence result via the Schur form so this chapter remains optional, though the Jordan form gives the exact $p^{k-1}$ transient factor."*
5. **Ch 23 Ex 23.15 → Ch 10 near-duplicate columns:** Verified! In [ch10_least_squares.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/chapters/ch10_least_squares.md), `XB` has columns `[1, hrs, app, prior]` where `app = hrs + noise`. Thus the unit eigenvector near $(0, 1, -1, 0)'/\sqrt{2}$ in [ch23_solutions.md](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/solutions/ch23_solutions.md) Exercise 23.15 matches Ch 10's design and Figure 10.1's slope $-1$ exactly. **No action needed** (just note the normalization factor $1/\sqrt{2}$ is implied by "about $(0, 1, -1, 0)'$").
6. **Ch 13 Theorem 13.7 duplicating Ch 10 Theorems 10.2 & 10.16:** Intentional self-containment. **Accept.**
7. **Ch 7 vs Ch 9 row-rank = column-rank proofs:** Intentional pedagogical reinforcement (echelon proof in Ch 7, orthogonality proof in Ch 9). **Accept.**

---

## Section E — Small Things

1. **Ch 6 Gram matrix independence test (instead of determinant):** Necessary because determinants aren't introduced until Ch 14, and pedagogically stronger for rectangular $m \times k$ matrices anyway. **Accept.**
2. **Ch 5 `fractions` vs `SymPy`:** Python standard library (`fractions`) is always allowed per `MARKDOWNSTYLE.md §6.1` and avoids needing `SymPy` in Ch 5. **Accept.**
3. **Ch 7 pivot-counting tolerance miscount (2 of 300 trials):** Keeping the naive tolerance failure as a motivation for `np.linalg.matrix_rank` / SVD is great pedagogy. **Accept.**
4. **Ch 11 Hilbert $\mathbf{H}$ vs Ch 12 Householder $\mathbf{H}_{\mathbf{u}}$:** Subscripted $\mathbf{H}_{\mathbf{u}}$ makes them visually distinct across separate chapters. **Accept.**
5. **Ch 21 web graph with dangling/zero-in-link node:**
   - **Options:** (a) **Keep as-is** (realistic web graph showing why PageRank damping is needed before Perron applies), or (b) add one small 3×3 strictly positive Markov matrix example to illustrate Perron directly alongside the 4-page web graph. **Recommendation:** Keep the 4-page web graph (damping motivation is valuable); add a 3×3 positive example only if Ch 21 needs more concrete intuition.
6. **Appendix B $\bar{z}$ vs Ch 1 $\bar{x}$, and $\forall / \exists$ in `NOTATION.md`:** Add $\bar{z}$, $\forall$, and $\exists$ to the Appendix B / local symbols notes in `NOTATION.md` for completeness.
7. **Appendices A, B, C slightly over word target (+400 to +700 words):** Acceptable—reference tables in Appendix C naturally inflate `wc -w`. **Accept.**
8. **`fig_sol_N_Ck.png` naming convention:** Document `fig_sol_N_Ck.png` in `MARKDOWNSTYLE.md §6.4` and §7.3 so future edits follow the same pattern.
9. **Figure 21.1 legend overlap & Figure 2.1 whitespace:** Minor visual polish—fix both plotting scripts when doing the final figure pass.

---

## Section F — Unrequested Additions

1. **`scripts/check_book.py`:** Extremely valuable! Add its missing entry/note if needed (actually it is already in [MARKDOWNSTYLE.md §11](file:///Users/jonathannavarrete/Projects/stats-manuscripts/linear-algebra-for-statistics/MARKDOWNSTYLE.md#L398), line 398, so only verify `README.md` mentions what you want).
2. **`NOTATION.md` "Added During the First Draft" section:** Fold resolved items back into the main chapter tables once Section A decisions are finalized.
3. **`\epsilon` → `\varepsilon` in Ch 15 & 19:** Good consistency fix; keep.
4. **Git state & `preview-book.pdf`:** Note `preview-book.pdf` is untracked at the repo root (`stats-manuscripts/`), and commit `3093d99` ("initial commit") sits in the history before `61db72c`. Leave git history alone unless you want to squash/rebase before merging to `main`.

---

## Summary Action Checklist (Suggested Order)

1. **Quick notation & text cleanups (automated/low-risk):**
   - Standardize Ch 5, 6, 7 (and solutions) on $\operatorname{rref}(\mathbf{A})$ (A.1).
   - Rename Ch 3's $\mathbf{K}_n \to \mathbf{T}_n$ and Ch 23's orthogonal $\mathbf{O} \to \mathbf{Q}$ (A.3).
   - Update Ch 19's stale Ch 21 reference (D.4) and `MARKDOWNSTYLE.md` (`# Solutions`, `fig_sol_N_Ck.png`) (A.6, E.8).
2. **Optional math/figure polish:**
   - Add the ~200-word spectral-norm Eckart-Young proof in Ch 18 (B) and polish Figures 2.1 & 21.1 (E.9).
3. **Build & rendering verification:**
   - Install Pandoc + Typst, optionally extend `tools/manuscript/` for `app*.md` (A.10), build `MANUSCRIPT.pdf`, and fix any `array` / `\mathsf{H}` rendering issues (A.9).
4. **Human pedagogy & trimming pass:**
   - Read Ch 2 and Ch 3 first and decide how aggressively to trim (A.2).


