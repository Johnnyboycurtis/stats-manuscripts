# Appendix C: Notation Dialects

Linear algebra is written in several dialects, and a reader who moves between books, software packages, and papers will meet them all. This appendix lists the common alternatives to the notation of this book and shows how the main operations are written in `NumPy`, MATLAB, and R.

---

## C.1 Other Conventions for the Transpose, Inner Product, and Decompositions

The book follows the convention of most statistics texts, summarized in the notation section: vectors are columns, the transpose is a prime, and singular values form $\mathbf{D}$. The alternatives below are equally correct. Only the spelling differs.

### C.1.1 Transpose, inner product, norm, and conjugate transpose

| Object | This book | Other spellings |
| :--- | :--- | :--- |
| Transpose | $\mathbf{A}'$ | $\mathbf{A}^T$, $\mathbf{A}^\top$, $\mathbf{A}^t$, ${}^t\mathbf{A}$ |
| Conjugate transpose | $\mathbf{A}^{\mathsf{H}}$ | $\mathbf{A}^{\ast}$, $\mathbf{A}^{\dagger}$ |
| Inner product | $\mathbf{x}'\mathbf{y}$, $\langle\mathbf{x},\mathbf{y}\rangle$ | $\mathbf{x}^T\mathbf{y}$, $\mathbf{x}\cdot\mathbf{y}$, $(\mathbf{x},\mathbf{y})$ |
| Euclidean length | $\lVert\mathbf{x}\rVert$ | $\lVert\mathbf{x}\rVert_2$, $\lvert\mathbf{x}\rvert$ |
| Moore-Penrose inverse | $\mathbf{A}^{+}$ | $\mathbf{A}^{\dagger}$ |

The dagger is a conjugate transpose in some fields and the Moore-Penrose inverse in others, so its meaning depends on the text. For complex vectors, authors differ on which argument of the inner product carries the conjugate: this book writes $\mathbf{x}^{\mathsf{H}}\mathbf{y}$, and others write $\mathbf{y}^{\mathsf{H}}\mathbf{x}$. The two agree for real vectors.

### C.1.2 Decomposition letters

Each factorization has a standard shape and several common spellings of its factors.

| Factorization | This book | Other spellings |
| :--- | :--- | :--- |
| LU with row interchanges | $\boldsymbol{\Pi}\mathbf{A} = \mathbf{L}\mathbf{U}$ | $\mathbf{P}\mathbf{A} = \mathbf{L}\mathbf{U}$, $\mathbf{A} = \mathbf{P}\mathbf{L}\mathbf{U}$ |
| Cholesky | $\mathbf{A} = \mathbf{L}\mathbf{L}'$ | $\mathbf{A} = \mathbf{R}'\mathbf{R}$ with $\mathbf{R}$ upper triangular, $\mathbf{A} = \mathbf{L}\mathbf{L}^T$ |
| QR | $\mathbf{A} = \mathbf{Q}\mathbf{R}$ | The same letters nearly everywhere |
| Diagonalization | $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$ | $\mathbf{A} = \mathbf{P}\mathbf{D}\mathbf{P}^{-1}$, $\mathbf{A} = \mathbf{S}\boldsymbol{\Lambda}\mathbf{S}^{-1}$ |
| Symmetric case | $\mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}'$ | $\mathbf{A} = \mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^T$, $\mathbf{A} = \mathbf{P}\mathbf{D}\mathbf{P}^T$ |
| Singular values | $\mathbf{A} = \mathbf{U}\mathbf{D}\mathbf{V}'$ | $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^T$, $\mathbf{A} = \mathbf{U}\mathbf{S}\mathbf{V}^T$, $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^{\mathsf{H}}$ |

The row-interchange matrix appears on the left or on the right: $\mathbf{P}\mathbf{A} = \mathbf{L}\mathbf{U}$ and $\mathbf{A} = \mathbf{P}\mathbf{L}\mathbf{U}$ describe the same elimination with $\mathbf{P}$ replaced by its transpose, which is also its inverse. The big difference is the singular value decomposition. Most of the numerical and mathematical literature writes $\boldsymbol{\Sigma}$ for the diagonal matrix of singular values. This book writes $\mathbf{D}$ because $\boldsymbol{\Sigma}$ is the covariance matrix in statistics, and one letter would otherwise play both roles in the chapters that connect the two (principal components). When you read $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^T$ elsewhere, read $\boldsymbol{\Sigma}$ as $\mathbf{D}$.

Subspaces also have several names. The column space $\mathcal{C}(\mathbf{A})$ is written $\operatorname{col}(\mathbf{A})$, $\operatorname{range}(\mathbf{A})$, $\mathcal{R}(\mathbf{A})$, or $\operatorname{im}(\mathbf{A})$. The null space $\mathcal{N}(\mathbf{A})$ is written $\operatorname{null}(\mathbf{A})$ or $\ker(\mathbf{A})$. Some texts use $\mathcal{R}(\mathbf{A})$ for the row space instead, so it pays to check the definition on first use.

### C.1.3 Rows and columns

This book stores vectors as columns, a data matrix $\mathbf{X}$ as $n \times p$ with subjects in rows, and a linear map as $\mathbf{x} \mapsto \mathbf{A}\mathbf{x}$. Many sources choose differently, and the formulas change shape when they do.

- **Row vectors.** Some texts, especially in machine learning, treat a data point as a row and write a linear map as $\mathbf{x}\mathbf{W}$, with the matrix on the right. The formulas are the transposes of the ones here: $(\mathbf{A}\mathbf{x})' = \mathbf{x}'\mathbf{A}'$.
- **Data matrix.** In some fields, the data matrix is $p \times n$, with variables in rows and subjects in columns. Then the sample covariance matrix is written $\mathbf{X}\mathbf{C}_n\mathbf{X}'/(n-1)$ in place of $\mathbf{X}'\mathbf{C}_n\mathbf{X}/(n-1)$, with $\mathbf{C}_n$ the centering matrix of Chapter 10 (the letter also varies: $\mathbf{H}$ and $\mathbf{J}$ are common).
- **Markov chains.** This book writes a stationary distribution as a column with $\mathbf{M}\boldsymbol{\pi} = \boldsymbol{\pi}$, where each column of $\mathbf{M}$ sums to 1. Many probability texts instead use rows that sum to 1 and write $\boldsymbol{\pi}'\mathbf{P} = \boldsymbol{\pi}'$. The matrices are transposes of each other.

---

## C.2 A Translation Table to NumPy, MATLAB, and R

The first table gives the basic operations. Two differences affect every line of code. First, `NumPy` counts from 0, while MATLAB and R count from 1. Second, a range of positions ends at different places: the `NumPy` slice `v[1:4]` holds positions 1, 2, 3 (counting from 0), and the MATLAB range `v(2:4)` and R range `v[2:4]` hold positions 2, 3, 4 (counting from 1). In both programs the range includes its last index.

| Operation | This book | NumPy | MATLAB | R |
| :--- | :--- | :--- | :--- | :--- |
| Transpose | $\mathbf{A}'$ | `A.T` | `A.'` | `t(A)` |
| Matrix product | $\mathbf{A}\mathbf{B}$ | `A @ B` | `A * B` | `A %*% B` |
| Entrywise product | $\mathbf{A}\odot\mathbf{B}$ | `A * B` | `A .* B` | `A * B` |
| Solve a system | $\mathbf{A}^{-1}\mathbf{b}$ | `np.linalg.solve(A, b)` | `A \ b` | `solve(A, b)` |
| Inverse | $\mathbf{A}^{-1}$ | `np.linalg.inv(A)` | `inv(A)` | `solve(A)` |
| Identity | $\mathbf{I}_n$ | `np.eye(n)` | `eye(n)` | `diag(n)` |
| Trace | $\operatorname{tr}(\mathbf{A})$ | `np.trace(A)` | `trace(A)` | `sum(diag(A))` |
| Determinant | $\det(\mathbf{A})$ | `np.linalg.det(A)` | `det(A)` | `det(A)` |
| Rank | $\operatorname{rank}(\mathbf{A})$ | `np.linalg.matrix_rank(A)` | `rank(A)` | `qr(A)$rank` |
| Vector length | $\lVert\mathbf{x}\rVert$ | `np.linalg.norm(x)` | `norm(x)` | `sqrt(sum(x^2))` |
| Kronecker product | $\mathbf{A}\otimes\mathbf{B}$ | `np.kron(A, B)` | `kron(A, B)` | `kronecker(A, B)` |
| Pseudoinverse | $\mathbf{A}^{+}$ | `np.linalg.pinv(A)` | `pinv(A)` | `MASS::ginv(A)` |
| Row $i$, column $j$ (1-based) | $\mathbf{a}_{i\ast}'$, $\mathbf{a}_{\ast j}$ | `A[i - 1, :]`, `A[:, j - 1]` | `A(i, :)`, `A(:, j)` | `A[i, ]`, `A[, j]` |

In MATLAB, `A'` with a plain apostrophe is the conjugate transpose, which equals the transpose for real matrices, and `A.'` is the transpose without conjugation. In R, the function `MASS::ginv` comes from the `MASS` package, which ships with R, and `qr(A)` uses a default rank tolerance of `1e-7`, which is looser than `np.linalg.matrix_rank` (near machine precision). The second table gives the factorizations.

| Factorization | NumPy | MATLAB | R |
| :--- | :--- | :--- | :--- |
| $\mathbf{Q}\mathbf{R}$ | `Q, R = np.linalg.qr(A)` | `[Q, R] = qr(A)` | `qr.Q(qr(A))`, `qr.R(qr(A))` |
| Cholesky | `np.linalg.cholesky(S)` returns lower $\mathbf{L}$ | `chol(S)` returns upper $\mathbf{R}$ | `chol(S)` returns upper $\mathbf{R}$ |
| Symmetric eigen | `lam, Q = np.linalg.eigh(S)` | `[Q, L] = eig(S)` | `eigen(S)` |
| SVD | `U, d, Vt = np.linalg.svd(A)` | `[U, S, V] = svd(A)` | `svd(A)` |
| Least squares | `np.linalg.lstsq(X, y, rcond=None)[0]` | `X \ y` | `lm.fit(X, y)$coefficients` |

Five traps live in this table.

- The Cholesky routines of MATLAB and R return the upper triangular factor $\mathbf{R}$ with $\mathbf{R}'\mathbf{R} = \mathbf{S}$, and the `NumPy` routine returns the lower triangular factor $\mathbf{L}$ with $\mathbf{L}\mathbf{L}' = \mathbf{S}$. They are transposes of each other. MATLAB can return the lower factor with `chol(S, 'lower')`.
- `NumPy` returns `Vt`, which is $\mathbf{V}'$. MATLAB and R return $\mathbf{V}$ itself, as `V` and as the component `$v` of the result of `svd`. R returns the singular values as a vector `$d` and the left singular vectors as `$u`. MATLAB returns the singular values as a diagonal matrix.
- The eigenvalues from `NumPy` `eigh` are in increasing order, and R's `eigen` returns them in decreasing order, in the component `$values`, with the vectors in `$vectors`.
- The star in `NumPy` and R multiplies entry by entry, while the star in MATLAB multiplies matrices. Use `@`, `%*%`, and `*` as the table says.
- A vector in `NumPy` has one axis, so it is neither a row nor a column (Appendix A). A MATLAB vector is always a matrix, and an R vector has no shape until it meets a matrix operation.

When you fill a matrix by hand, `NumPy` reads the rows you type, as in `np.array([[1, 2], [3, 4]])`. MATLAB writes `[1 2; 3 4]`, with semicolons between rows. R fills by columns by default, so `matrix(c(1, 2, 3, 4), nrow = 2)` is the matrix with first column $(1, 2)'$, and `byrow = TRUE` fills by rows instead.

The `NumPy` claims of the traps are checked below on a random matrix. The MATLAB and R claims are not run in this book, because the book uses Python only.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)
rng = np.random.default_rng(4)
M = rng.normal(size=(5, 3))
S = M.T @ M

L = np.linalg.cholesky(S)
print(np.allclose(L, np.tril(L)), np.allclose(L @ L.T, S))
R = L.T
print(np.allclose(R.T @ R, S))

lam, Q = np.linalg.eigh(S)
print(lam, np.all(np.diff(lam) > 0))

U, d, Vt = np.linalg.svd(M, full_matrices=False)
print(Vt.shape, np.allclose(U @ np.diag(d) @ Vt, M))
print(np.allclose(M[1:4, 0], [M[1, 0], M[2, 0], M[3, 0]]))
print(np.array([[1, 2], [3, 4]]))
```

---

## C.3 For Readers Who Also Use *Spatial Data Analysis: A Linear Models and Matrix Approach*

This section is an optional bridge. Neither book needs the other: each defines every symbol it uses, and this book does not require spatial statistics. It is written for the reader who has both books open and wants to know when a letter changes meaning. Both books follow the same basic conventions. Vectors are bold lowercase columns, matrices are bold uppercase, the transpose is a prime, and uppercase letters name random quantities while lowercase letters name their observed values. The companion book keeps its notation in its own notation section, which is the authority for any symbol listed below.

### C.3.1 Letters that mean different things

Each row names a letter, its role in this book, and its role in the spatial book.

| Letter | In this book | In the spatial book |
| :--- | :--- | :--- |
| $\mathbf{Q}$ | Matrix with orthonormal columns (QR); orthogonal eigenvectors of a symmetric matrix | Precision matrix, the inverse covariance matrix of a Gaussian Markov random field |
| $\mathbf{R}$ | Upper triangular factor in $\mathbf{A} = \mathbf{Q}\mathbf{R}$ | Correlation matrix $\mathbf{R}(\phi)$ of the spatial random effect |
| $\mathbf{U}$ | Left singular vectors; upper triangular factor in LU | Eigenvector matrix in the eigendecomposition $\mathbf{U}\boldsymbol{\Lambda}\mathbf{U}'$ of a symmetric matrix |
| $\mathbf{V}$ | Eigenvector matrix of a diagonalization; right singular vectors | Working weights in generalized linear models |
| $\mathbf{D}$ | Diagonal matrix: pivots in LDU, singular values in the SVD | Degree matrix of an areal neighborhood graph |
| $\mathbf{A}$ | A generic matrix | Adjacency matrix of an areal neighborhood graph |
| $\mathbf{W}$ | A generic matrix in a few chapters; $\mathcal{W}$ is a subspace | Matrix of spatial weights |
| $\mathbf{L}$ | Lower triangular factor in LU (ones on the diagonal); Cholesky factor | Cholesky factor of a covariance matrix (the same idea, without the unit diagonal) |
| $\mathbf{S}$ | Invertible matrix in a similarity transformation | Coordinate matrix with one location per row |
| $\mathbf{M}$ | Column-stochastic transition matrix (Chapter 21) | Moran's central matrix; a generic symmetric matrix in a quadratic form |
| $\boldsymbol{\Pi}$ | Permutation matrix | Residual precision matrix |
| $\mathbf{K}$ | Commutation matrix $\mathbf{K}_{mn}$ | Kriging matrix |
| $\mathbf{H}$, $\mathbf{G}$ | Householder reflector $\mathbf{H}_{\mathbf{u}}$ and Givens rotation $\mathbf{G}_{ij}$ (Chapter 12) | Matrix of distances $\mathbf{H}$; anisotropy matrix $\mathbf{G}$ |
| $\mathbf{T}$, $T$ | Linear transformation $T:\mathcal{V}\to\mathcal{W}$ (italic) | Error-contrast matrix $\mathbf{T}$ in REML |
| $\mathbf{C}_n$ | Centering matrix $\mathbf{I}_n - \tfrac{1}{n}\mathbf{1}\mathbf{1}'$ | The same matrix is called $\mathbf{P}_c$ |
| $\lambda$ | Eigenvalue | Eigenvalue $\lambda_k$, but also kriging weights $\boldsymbol{\lambda}$ and point process intensity $\lambda(\mathbf{s})$ |
| $\sigma$ | Singular values $\sigma_i$ (the diagonal of $\mathbf{D}$) | $\sigma^2$ is the variance of the spatial random effect |
| $\mathbf{e}_j$ | Standard basis vector | The residual vector is $\mathbf{e}$ in both books; $\mathbf{e}_i$ is a basis vector only in one section |

Two of these deserve a second look. The row for $\sigma$ is a warning about variances: the classical error variance of the linear model, written $\sigma^2$ in many regression texts, is $\tau^2$ in both books, and $\sigma^2$ in the spatial book is reserved for the spatial random effect. The row for $\mathbf{Q}$ is the one most likely to cause confusion in code: in this book $\mathbf{Q}'\mathbf{Q} = \mathbf{I}$, and a spatial precision matrix $\mathbf{Q}$ has no such property.

### C.3.2 Where the books agree

The following are written alike in both books.

- Transpose is a prime, vectors are columns, bold type marks vectors and matrices, and $\mathbf{1}$ and $\mathbf{I}_n$ are the vector of ones and the identity matrix.
- The design or data matrix $\mathbf{X}$ is $n \times p$, with $\boldsymbol{\beta}$ for coefficients, $\hat{\boldsymbol{\beta}}$ for the least squares estimate, $\mathbf{e}$ for residuals, and $\mathbf{P}_{\mathbf{X}}$ for the projection (hat) matrix onto the column space of $\mathbf{X}$.
- $\boldsymbol{\Sigma}$ is a covariance matrix and $\tau^2$ is the noise variance of the classical model. Singular values never use $\boldsymbol{\Sigma}$.
- $\operatorname{E}$, $\operatorname{Var}$, $\operatorname{Cov}$, and $\operatorname{tr}$ are set in roman type, and $\langle\cdot,\cdot\rangle$ is an inner product.
- The symbol $\mathbf{L}$ with $\mathbf{L}\mathbf{L}' = \boldsymbol{\Sigma}$ is a Cholesky factor in both books.
