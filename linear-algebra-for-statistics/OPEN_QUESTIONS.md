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
