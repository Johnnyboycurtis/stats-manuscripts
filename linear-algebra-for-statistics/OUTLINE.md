# Linear Algebra for Statistics: A Gentle Introduction with Python

## About This Book

### Audience and Prerequisites

Written for readers who took an introductory linear algebra course years ago and now need the subject to work: first-year graduate students in statistics, biostatistics, and data science, and strong senior undergraduates. Picture someone who remembers that matrices multiply and that eigenvalues exist, but who sat through the course five years ago and could not now explain why elimination works or what an eigenvector is for.

Readers should have:

* **Calculus** (derivatives and basic integrals; used lightly).
* **One introductory linear algebra course, taken some time ago.** The early chapters assume the course is half-forgotten. Each begins by recalling what the reader probably remembers and then moves quickly to the parts that were never fully understood.
* **A little programming.** Appendix A teaches the Python used here, so no prior Python is needed.

No probability is assumed. The last chapter connects the book to statistics using means and covariances only.

### Design Principles

1. **Gentle, but complete.** The book covers a full course in linear algebra and matrix analysis for statistics, from vectors and elimination to the SVD, quadratic forms, Kronecker products, and abstract vector spaces. Gentle means slow starts, pictures, and small examples. It does not mean omitted topics.
2. **Geometry first, then machinery.** A column of data is a point in space. A matrix is a machine that moves points. Least squares is a projection. Each algebraic tool is introduced by the picture it makes precise.
3. **Three statistics threads.** Regression (projection and least squares), covariance (quadratic forms and positive semi-definiteness), and principal components (eigenvalues and the SVD) recur in every part, so the reader always knows what a tool is for.
4. **Full statements and proofs.** Every theorem is stated exactly. Core results are proved in full. Heavier proofs are marked optional, and later sections never depend on them.
5. **Hand-sized examples.** Each result is worked on a 2 by 2, 3 by 3, or 4 by 3 matrix with every intermediate matrix printed, so a reader with a calculator can check each entry.
6. **Math first, code as the application.** Exercises are mostly mathematical, in the style of a mathematical statistics text, and every one has a fully worked solution. Each chapter also has a few coding exercises that apply or check the ideas numerically.
7. **Python with a small footprint.** `NumPy` and `matplotlib` do almost everything. `SciPy` and `SymPy` appear only where `NumPy` has no clean equivalent (sparse matrices, exact arithmetic, the Jordan form), and each use is announced in the text. Core algorithms (elimination, Gram-Schmidt, power iteration) are built from scratch first and then compared with the library routine.
8. **Self-contained.** The book defines every symbol and idea it uses. It is written to be read alone.

### Scope

**Included:** vectors and geometry; matrices and block matrices; linear systems and the LU, LDU, and Cholesky factorizations; vector spaces, bases, rank, and the four fundamental subspaces; complementary subspaces and projectors; orthogonality, least squares, QR, and orthogonal reduction; generalized inverses; determinants; eigenvalues, the spectral theorem, quadratic forms, the SVD, and the Jordan form; Kronecker and Hadamard products; norms, convergence, and iterative methods; abstract vector spaces and Hilbert spaces; and a closing chapter on matrices in statistics.

**Deliberately excluded:** distribution theory and inference (no densities, likelihoods, or tests), measure theory, tensors, and numerical analysis beyond what is needed to use the algorithms sensibly.

### Running Threads and Datasets

All data are simulated or hand-made, and are labeled as such. The truth is known, so the reader can check what a method recovers.

* **Regression thread.** Five students with hours studied and exam score (hand-sized), then a simulated class of 200.
* **Covariance and PCA thread.** Simulated scores in four subjects (math, physics, reading, writing) driven by two hidden abilities, so principal components have a known answer.
* **Compression thread.** A synthetic 64 by 64 grayscale image built from a gradient and a checkerboard.
* **Network thread.** A four-page web graph for Markov chains and PageRank.
* **Grid thread.** A one-dimensional heat problem, whose tridiagonal system returns in elimination, Cholesky, and iterative methods.

## Notation

All notation, typographic conventions, and the first-use rule are in `NOTATION.md`. It is the single source for symbols. Its "First introduced" column says where each symbol is defined, and no chapter may use a symbol before that point.

## Table of Contents

Each chapter lists its sections, the statistics thread it feeds, and any use of `SciPy` or `SymPy`. Every chapter has the same ending: a Python lab, math exercises with worked solutions, coding exercises, and a short look ahead. Sections marked (Optional) can be skipped on a first reading.

## Getting Started

### Chapter 0: Why Statisticians Need Linear Algebra

*Running stories:* five students and their exam scores (opening); a table of four subject scores (§0.2); a diagnostic quiz (§0.5).

* 0.1 What this book assumes, and how to use it: for a reader returning to the subject after years away
* 0.2 Three threads: a taste of regression, covariance, and principal components using tiny tables, with no theory yet
    * 0.2.1 Regression: fitting a line is solving for one vector
    * 0.2.2 Covariance: how a table of variables moves together
    * 0.2.3 Principal components: the direction in which the data vary most
* 0.3 How the book works: the rhythm of a chapter, Recall notes, optional sections, theorems and proofs, and the exercise system with worked solutions
* 0.4 Setting up Python: `NumPy` and `matplotlib`, a first array and a first plot, and where `SciPy` and `SymPy` appear
* 0.5 A ten-question diagnostic: what you probably remember, with a pointer to the chapter that rebuilds each answer

---

## PART I: Vectors, Matrices, and Linear Systems

### Chapter 1: Vectors and Geometry

*Running stories:* two variables as arrows (§1.1); hours and scores as vectors in five-dimensional space (§1.4); correlation as an angle (§1.4).

* 1.1 Vectors as lists and as arrows: a variable measured on $n$ subjects is a point in $\mathbb{R}^n$
* 1.2 Adding and scaling vectors: linear combinations, the standard basis, and a first look at what combinations can reach
* 1.3 Length and distance: the norm, unit vectors, and the distance between two data columns
* 1.4 The dot product and the angle between vectors
    * 1.4.1 The dot product and what it measures
    * 1.4.2 The Cauchy-Schwarz and triangle inequalities
    * 1.4.3 Centered vectors, and correlation as a cosine
* 1.5 Lines, planes, and the shadow of one vector on another: projection onto a line, the first appearance of the idea behind least squares
* 1.6 Python lab: vectors in `NumPy`, drawing arrows with `matplotlib`, and checking the inequalities numerically

### Chapter 2: Matrices: Tables That Act

*Running stories:* a table of student scores (§2.1); a design matrix with a column of ones (§2.3); the Gram matrix $\mathbf{X}'\mathbf{X}$ of that design (§2.4).

* 2.1 What a matrix is: a table, a list of columns, and a function that turns vectors into vectors
* 2.2 Addition, scalar multiplication, and the transpose; symmetric and skew-symmetric matrices
* 2.3 The matrix-vector product: $\mathbf{A}\mathbf{x}$ as a combination of the columns of $\mathbf{A}$, and as a list of dot products with the rows
* 2.4 Matrix multiplication: four ways to see $\mathbf{A}\mathbf{B}$, why order matters, associativity, and the identity matrix
* 2.5 Partitioned matrices: multiplying by blocks, and why block thinking is used throughout the book
* 2.6 The trace of a square matrix and its cyclic property
* 2.7 Special matrices: diagonal, triangular, permutation, symmetric, banded, sparse, and Hessenberg
* 2.8 Python lab: shapes, the `@` operator, broadcasting pitfalls, and sparse storage (with `scipy.sparse`, flagged as an exception to the library rule)

### Chapter 3: Linear Systems and Elimination

*Running stories:* two lines that cross, are parallel, or coincide (§3.1); fitting a line through two points (§3.1); the grid thread, a three-point heat problem (§3.7).

* 3.1 Solving $\mathbf{A}\mathbf{x} = \mathbf{b}$: the row picture, the column picture, and the three possible outcomes (one solution, none, infinitely many)
* 3.2 Gaussian elimination: pivots, forward elimination, back substitution, and what a zero pivot means
* 3.3 Gauss-Jordan elimination and the reduced row echelon form
* 3.4 Elementary matrices: each row operation is a matrix multiplication
* 3.5 Homogeneous systems and free variables
* 3.6 The inverse of a matrix: when it exists, how to compute it, its properties, and why we rarely compute it
* 3.7 What elimination costs, and why the order of the rows matters for round-off
* 3.8 Python lab: elimination from scratch, `np.linalg.solve`, and exact arithmetic with `SymPy` (flagged)

### Chapter 4: Factorizations: LU, Cholesky, and Block Methods

*Running stories:* the grid thread, solving the heat system with a stored factorization (§4.7); simulating correlated measurements from independent ones with Cholesky (§4.4); adding one observation to a fitted regression (§4.6).

* 4.1 The LU decomposition: elimination, remembered
* 4.2 Row interchanges: $\boldsymbol{\Pi}\mathbf{A} = \mathbf{L}\mathbf{U}$ with a permutation matrix
* 4.3 Doolittle and Crout variants (Optional)
* 4.4 The LDU factorization for symmetric matrices, and the Cholesky factorization $\mathbf{A} = \mathbf{L}\mathbf{L}'$
* 4.5 Block elimination, the Schur complement, and the inverse of a partitioned matrix
* 4.6 The Sherman-Morrison-Woodbury formula: updating an inverse after a small change
* 4.7 Python lab: reusing one factorization for many right-hand sides, Cholesky from scratch, and timing

---

## PART II: Vector Spaces and Rank

### Chapter 5: Subspaces and Span

*Running stories:* planes through the origin in three dimensions (§5.1); the set of reachable fitted values (§5.3).

* 5.1 Vector spaces of columns, and subspaces: the three-line test
* 5.2 Linear combinations and spans
* 5.3 The column space and the null space of a matrix
* 5.4 Intersections and sums of subspaces
* 5.5 Python lab: drawing planes and lines in three dimensions with `matplotlib`

### Chapter 6: Independence, Basis, and Dimension

*Running stories:* redundant columns in a table of grades (§6.1); describing the same vector in two coordinate systems (§6.4).

* 6.1 Linear independence: what it says and four ways to test it
* 6.2 Basis and coordinates
* 6.3 Dimension: why every basis of a space has the same size
* 6.4 Change of basis and similar matrices
* 6.5 Python lab: testing independence, and moving between coordinate systems

### Chapter 7: Rank and the Four Fundamental Subspaces

*Running stories:* two predictors that carry the same information, and the matrix $\mathbf{X}'\mathbf{X}$ that becomes singular (§7.3); numerical rank of a nearly redundant table (§7.6).

* 7.1 Rank and nullity, and the rank-nullity theorem
* 7.2 The four fundamental subspaces, and bases for each from the echelon form
* 7.3 Rank and invertibility, and the rules for the rank of sums and products
* 7.4 Rank factorization and the rank-normal form
* 7.5 The rank of a partitioned matrix
* 7.6 Rank in practice: what `np.linalg.matrix_rank` does, previewing the SVD of Chapter 18
* 7.7 Python lab: bases for the four subspaces, and a collinear design matrix

### Chapter 8: Complementary Subspaces and Projectors

*Running stories:* splitting a score into an average part and a deviation part (§8.2); an overall mean plus group effects, and the constraint that makes the split unique (§8.4).

* 8.1 The sum of two subspaces and the dimension formula
* 8.2 Direct sums and complements
* 8.3 Projectors: idempotent matrices that project onto one subspace along another
* 8.4 The column space and null space decomposition
* 8.5 Invariant subspaces and the core-nilpotent decomposition (Optional)
* 8.6 Python lab: building and checking a projector

---

## PART III: Orthogonality and Least Squares

### Chapter 9: Orthogonality and Orthogonal Projection

*Running stories:* the residual is perpendicular to the fit (§9.3); the row space and the null space meeting at a right angle (§9.5).

* 9.1 Inner products, norms, and orthogonality in $\mathbb{R}^n$
* 9.2 Orthogonal complements
* 9.3 Orthogonal projection onto a subspace, and the formula $\mathbf{P}_{\mathcal{S}}$
* 9.4 Row rank equals column rank: a proof using orthogonality
* 9.5 The Fundamental Theorem of Linear Algebra
* 9.6 Python lab: projecting a vector and checking the right angle

### Chapter 10: Least Squares and Regression

*Running stories:* the regression thread: five students, then a simulated class of 200 (throughout); a rank-deficient design (§10.5); sums of squares as a Pythagorean identity (§10.6).

* 10.1 The least squares problem: the closest point in a subspace
* 10.2 The normal equations, and when $\mathbf{X}'\mathbf{X}$ is invertible
* 10.3 The projection (hat) matrix and the residual maker: idempotent, symmetric, and trace equal to rank
* 10.4 Centering, simple regression in matrix form, and $R^2$ as a squared cosine; the sample covariance matrix $\hat{\boldsymbol{\Sigma}}$
* 10.5 Adding predictors, collinearity, and leverage
* 10.6 Sums of orthogonal projectors, and the sum-of-squares decomposition
* 10.7 Python lab: fitting by the normal equations, by `np.linalg.lstsq`, and by projection, and comparing

### Chapter 11: Gram-Schmidt, Orthogonal Matrices, and QR

*Running stories:* orthogonalizing three correlated predictors (§11.2); the regression thread solved by QR (§11.4).

* 11.1 Orthogonal matrices: lengths, angles, and why they are numerically safe
* 11.2 Gram-Schmidt orthogonalization, classical and modified
* 11.3 The QR decomposition: thin and full
* 11.4 Least squares by QR, and why it beats the normal equations
* 11.5 Python lab: Gram-Schmidt from scratch, loss of orthogonality, and `np.linalg.qr`

### Chapter 12: Orthogonal Triangularization (Optional)

*This chapter explains how software computes QR and prepares matrices for eigenvalue and SVD algorithms. Later chapters state what they need from it, so it can be skipped.*

*Running stories:* rotating a vector onto an axis (§12.2); reflecting a vector across a mirror (§12.1).

* 12.1 Householder reflectors
* 12.2 Givens rotations
* 12.3 QR by reflectors and by rotations, the rectangular case, and the cost
* 12.4 Orthogonal reduction to Hessenberg form
* 12.5 Orthogonal reduction to bidiagonal form
* 12.6 Where to read more on statistical linear models
* 12.7 Python lab: a Householder QR in thirty lines

### Chapter 13: Generalized Inverses and the General Solution of Linear Systems

*Running stories:* a regression with an exactly redundant predictor has many answers, and one natural choice (§13.5).

* 13.1 Null spaces and the general solution of $\mathbf{A}\mathbf{x} = \mathbf{b}$: one particular solution plus the null space
* 13.2 Rank and the consistency of linear systems
* 13.3 The generalized inverse
* 13.4 Generalized inverses and solving linear systems
* 13.5 The Moore-Penrose inverse: definition, uniqueness, and formulas
* 13.6 Python lab: `np.linalg.pinv`, minimum-norm solutions, and a rank-deficient regression

---

## PART IV: Determinants and Spectral Theory

### Chapter 14: Determinants

*Running stories:* the area of a parallelogram (§14.1); generalized variance of two measurements (§14.6).

* 14.1 Area and volume: where determinants come from
* 14.2 Definition and basic properties, derived from row operations
* 14.3 The determinant of a product, a transpose, and an inverse
* 14.4 Computing determinants: elimination, and why cofactor expansion is only for small matrices
* 14.5 Cofactors, expansion theorems, the adjugate, and Cramer's rule
* 14.6 Determinants of partitioned matrices
* 14.7 Minors and the rank of a matrix
* 14.8 The Cauchy-Binet formula and the Laplace expansion (Optional)
* 14.9 Python lab: determinants, volume, and a nearly singular matrix

### Chapter 15: Eigenvalues and Eigenvectors

*Running stories:* directions a matrix does not turn (§15.1); Fibonacci numbers by diagonalization (§15.4); a two-state weather chain (§15.4).

* 15.1 The eigenvalue equation: directions that a matrix only stretches
* 15.2 The characteristic polynomial and its roots, including complex roots
* 15.3 Eigenspaces and multiplicities
* 15.4 Diagonalization, and powers of a matrix
* 15.5 Similarity with triangular matrices: the Schur form
* 15.6 Matrix polynomials and the Cayley-Hamilton theorem
* 15.7 Python lab: `np.linalg.eig`, checking $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$, and plotting the action of a matrix

### Chapter 16: Symmetric Matrices and the Spectral Theorem

*Running stories:* the covariance and PCA thread: the four-subject table has principal axes (§16.5); the power method finds the leading axis (§16.4).

* 16.1 Real symmetric matrices: real eigenvalues and orthogonal eigenvectors
* 16.2 The spectral decomposition, as a sum of projectors
* 16.3 Functions of a symmetric matrix: powers, the inverse, and the square root
* 16.4 Computing eigenvalues: the power method, inverse iteration, and a first look at the QR algorithm
* 16.5 The sample covariance matrix and its principal axes
* 16.6 Python lab: eigendecomposition of a covariance matrix, and the power method from scratch

### Chapter 17: Quadratic Forms and Definiteness

*Running stories:* why a variance can never be negative (§17.2); ellipses of equal distance for correlated data (§17.1); the Gram matrix of a design (§17.4).

* 17.1 Quadratic forms and the symmetric matrix behind each one
* 17.2 Positive and nonnegative definite matrices, and four tests: eigenvalues, pivots, minors, and Cholesky
* 17.3 Congruence and Sylvester's law of inertia
* 17.4 Nonnegative definite matrices, minors, and Gram matrices
* 17.5 Inequalities: the Rayleigh quotient, Cauchy-Schwarz, and other bounds
* 17.6 Simultaneous diagonalization and the generalized eigenvalue problem
* 17.7 Python lab: testing definiteness, plotting ellipses, and the Rayleigh quotient

### Chapter 18: The Singular Value Decomposition

*Running stories:* the compression thread: a 64 by 64 image rebuilt from a few terms (§18.5); the covariance and PCA thread: recovering two hidden abilities from four subject scores (§18.6).

* 18.1 The idea: every matrix rotates, stretches, and rotates again
* 18.2 Definition and existence, built from $\mathbf{A}'\mathbf{A}$
* 18.3 The SVD and the four fundamental subspaces
* 18.4 The SVD, the pseudo-inverse, and least squares
* 18.5 Low-rank approximation and data compression, with the Eckart-Young theorem
* 18.6 Principal components through the SVD
* 18.7 Computing the SVD
* 18.8 Python lab: compressing an image, and PCA with known truth

### Chapter 19: The Jordan Canonical Form (Optional)

*This chapter handles matrices that cannot be diagonalized. Later chapters use only the statements of its results (marked in Chapter 21), so it can be skipped.*

*Running stories:* a shear that has one eigendirection instead of two (§19.1); matrix powers that grow like $k\lambda^k$ (§19.4).

* 19.1 When diagonalization fails
* 19.2 Generalized eigenvectors and chains
* 19.3 The Jordan canonical form
* 19.4 Implications: powers, the minimal polynomial, and the matrix exponential
* 19.5 Python lab: Jordan forms with `SymPy` (flagged), and powers of a defective matrix

---

## PART V: Further Tools

### Chapter 20: The Kronecker Product and Related Operations

*Running stories:* the grid thread in two dimensions (§20.6); bilinear interpolation on a grid (§20.1).

* 20.1 Motivation: operations on grids and bilinear interpolation
* 20.2 Definition and basic properties of Kronecker products
* 20.3 Inverses, rank, eigenvalues, and determinants of Kronecker products
* 20.4 Matrix factorizations for Kronecker products
* 20.5 The vec operator and the commutation matrix
* 20.6 Linear systems involving Kronecker products, Sylvester's equation, and the Kronecker sum
* 20.7 The Hadamard product and the Schur product theorem
* 20.8 Python lab: `np.kron`, vec by reshaping, and solving a grid system without forming the big matrix

### Chapter 21: Norms, Convergence, and Iterative Methods

*Running stories:* the network thread: four web pages ranked by a random surfer (§21.7); the grid thread solved by iteration (§21.8); an ill-conditioned regression (§21.6).

* 21.1 Linear iterative systems and the convergence of matrix powers
* 21.2 Vector norms
* 21.3 Matrix norms: induced norms and the Frobenius norm
* 21.4 The spectral radius and convergence of $\mathbf{A}^k$
* 21.5 Gerschgorin circles
* 21.6 The condition number, with the SVD revisited
* 21.7 Markov chains and web page ranking
* 21.8 Iterative methods for linear systems: Jacobi, Gauss-Seidel, successive over-relaxation, and conjugate gradients
* 21.9 Python lab: PageRank by power iteration, and comparing four solvers on one system

### Chapter 22: Abstract Linear Algebra

*Running stories:* polynomials and functions as vectors (§22.1); the derivative as a matrix (§22.5).

* 22.1 General vector spaces: polynomials, functions, and matrices as vectors
* 22.2 General inner products, and angles between functions
* 22.3 Linear transformations, the adjoint, and rank
* 22.4 The four fundamental subspaces revisited, and inverses of transformations
* 22.5 Linear transformations and matrices, change of basis, equivalence, and similarity
* 22.6 Hilbert spaces: the finite-dimensional picture and what changes in infinite dimensions
* 22.7 Python lab: polynomials as vectors, and the matrix of the derivative

### Chapter 23: Matrices in Statistics

*Running stories:* the regression thread and the covariance and PCA thread, brought together on the simulated class of 200.

*This chapter uses means and covariances only. It uses no densities or distribution theory.*

* 23.1 Random vectors, the mean vector, and the covariance matrix
* 23.2 Linear transformations of random vectors: $\operatorname{Var}(\mathbf{A}\mathbf{Y}) = \mathbf{A}\boldsymbol{\Sigma}\mathbf{A}'$
* 23.3 The expected value of a quadratic form
* 23.4 The least squares estimator: its mean and covariance, and the projection argument for why it is best among linear unbiased estimators
* 23.5 Whitening: Cholesky and the spectral square root
* 23.6 Putting the threads together: regression, then principal components, on one data set
* 23.7 Python lab: a Monte Carlo check of every formula in the chapter

---

## Appendices

### Appendix A: Python and NumPy for This Book

* A.1 Installing and running Python; a script versus a notebook
* A.2 Arrays: shapes, indexing, and the difference between a 1-D array and a column
* A.3 Matrix operations in `NumPy`, with a table translating $\mathbf{A}'$, $\mathbf{A}\mathbf{B}$, and $\mathbf{A}^{-1}\mathbf{b}$ into code
* A.4 Random numbers with `default_rng`, and reproducibility
* A.5 Plotting with `matplotlib`: lines, arrows, images, and 3-D axes
* A.6 Common mistakes: integer division, aliasing, and shape errors

### Appendix B: Proofs and Complex Numbers

* B.1 Reading and writing proofs: direct proof, contrapositive, contradiction, induction, and proving "if and only if"
* B.2 Quantifiers and negation
* B.3 Complex numbers: arithmetic, conjugation, modulus, polar form, and the fundamental theorem of algebra (stated)
* B.4 Complex vectors and the conjugate transpose

### Appendix C: Notation Dialects

* C.1 Other conventions for the transpose, inner product, and decompositions
* C.2 A translation table to `NumPy`, MATLAB, and R
* C.3 For readers who also use *Spatial Data Analysis: A Linear Models and Matrix Approach* (an optional bridge, not needed to read either book)

### Appendix D: Further Reading and Where to Go Next

* D.1 Linear algebra texts, at three levels
* D.2 Numerical linear algebra
* D.3 Linear models and multivariate statistics
* D.4 Matrix calculus and matrix-variate methods

---

## Coverage Checklist

This table is a planning aid. It confirms that every topic of the reference text, *Linear Algebra and Matrix Analysis for Statistics* by Banerjee and Roy, has a home in this book. The chapters here are written from scratch, with their own order, examples, and exercises.

| Reference text | Where it lives here |
| :--- | :--- |
| 1. Matrices, vectors, and operations | Chapters 1 and 2 |
| 2. Systems of linear equations | Chapter 3 |
| 3. More on linear equations (LU, LDU, Cholesky, block inverses, Woodbury) | Chapter 4 |
| 4. Euclidean spaces | Chapters 5 and 6 |
| 5. The rank of a matrix | Chapter 7 |
| 6. Complementary subspaces | Chapter 8 |
| 7. Orthogonality and projections | Chapter 9 |
| 8. More on orthogonality (QR, projectors, reflectors, rotations, Hessenberg, bidiagonal) | Chapters 10, 11, and 12 |
| 9. Revisiting linear equations (generalized inverses, Moore-Penrose) | Chapter 13 |
| 10. Determinants | Chapter 14 |
| 11. Eigenvalues and eigenvectors | Chapters 15 and 16 |
| 12. SVD and Jordan decompositions | Chapters 18 and 19 |
| 13. Quadratic forms | Chapter 17 |
| 14. Kronecker product and related operations | Chapter 20 |
| 15. Linear iterative systems, norms, and convergence | Chapter 21 |
| 16. Abstract linear algebra | Chapter 22 |
| Not in the reference text | Chapter 0 (orientation and diagnostic), Chapter 10's least squares emphasis, Chapter 23 (matrices in statistics), and Appendices A to D |
