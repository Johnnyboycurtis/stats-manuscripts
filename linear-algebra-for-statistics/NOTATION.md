# Notation

This section collects the notation used in the book. Every symbol is defined in the text where it first appears; the "First introduced" column tells you where to look. If you meet a symbol you do not recognize, this is the place to check.

---

## Conventions

- **Scalars, vectors, matrices.** Italic letters are scalars ($n$, $\lambda$, $c$). Bold lowercase letters are vectors ($\mathbf{x}$, $\mathbf{b}$, $\boldsymbol{\beta}$). Bold uppercase letters are matrices ($\mathbf{A}$, $\mathbf{X}$, $\boldsymbol{\Sigma}$).
- **Vectors are columns.** A vector in $\mathbb{R}^n$ is an $n \times 1$ column. A row is written as a transpose, $\mathbf{x}'$.
- **Transpose.** A prime denotes the transpose: $\mathbf{A}'$. Many texts write $\mathbf{A}^T$ or $\mathbf{A}^\top$; Appendix C lists these and the code equivalent `A.T`.
- **Entries, columns, and rows.** The entry in row $i$ and column $j$ of $\mathbf{A}$ is $a_{ij}$. Column $j$ is $\mathbf{a}_{\ast j}$ and row $i$, written as a column, is $\mathbf{a}_{i\ast}$, so the row itself is $\mathbf{a}_{i\ast}'$.
- **Sizes.** A generic matrix is $m \times n$ ($m$ rows, $n$ columns). In the statistics threads a data matrix is $n \times p$: $n$ subjects and $p$ variables.
- **Operators.** Named operators are set in roman type: $\operatorname{rank}$, $\operatorname{tr}$, $\det$, $\operatorname{span}$, $\dim$, $\operatorname{diag}$, $\operatorname{vec}$, $\operatorname{E}$, $\operatorname{Var}$, $\operatorname{Cov}$.
- **Random and observed.** In Chapter 23, uppercase letters name random quantities and lowercase letters their observed values: $\mathbf{Y}$ is a random vector and $\mathbf{y}$ is its observed value. This is the one place where a bold uppercase letter is a vector.
- **Definitions in context.** A letter that serves one chapter only is defined where it is used, and listed under "Symbols Used in One Chapter Only" below. Do not carry it to another chapter without redefining it.
- **Generic names.** In Chapters 1 to 9 the letters $\mathbf{x}$, $\mathbf{y}$, $\mathbf{z}$, $\mathbf{u}$, $\mathbf{v}$, $\mathbf{w}$ are generic vectors, $\mathbf{p}$ is a projection, and $\mathbf{r}$ a residual of a projection, as in Chapter 1. From Chapter 10, $\mathbf{y}$ is the regression response.
- **Chapter at a Glance boxes** preview each chapter and may name symbols that the chapter defines later. The rule that no symbol appears before its first introduction applies from the first section onward.
- **Chapter 0** is a preview and a diagnostic. It may use symbols and ideas from later chapters, and says in words what each one means where it appears. The first-use rule starts in Chapter 1.

---

## Vectors and Geometry (Chapter 1)

| Symbol | Meaning | First introduced |
| :--- | :--- | :--- |
| $\mathbb{R}$, $\mathbb{R}^n$ | The real numbers; the space of real columns with $n$ entries | §1.1 |
| $\mathbf{x}$, $x_i$ | A vector; its $i$th entry | §1.1 |
| $\mathbf{x}'$ | The transpose of a column: the same entries as a row | §1.1 |
| $\mathbf{0}$, $\mathbf{1}$ | The vector of all zeros; the vector of all ones | §1.1 |
| $\mathbf{e}_j$ | The $j$th standard basis vector: a 1 in position $j$, zeros elsewhere | §1.2 |
| $\lVert\mathbf{x}\rVert$ | Length (Euclidean norm) of $\mathbf{x}$ | §1.3 |
| $\mathbf{x}'\mathbf{y}$, $\langle\mathbf{x},\mathbf{y}\rangle$ | Dot product, written two ways | §1.4 |
| $\theta$ | Angle between two vectors | §1.4 |
| $\mathbf{x} \perp \mathbf{y}$ | Orthogonal vectors: $\mathbf{x}'\mathbf{y} = 0$ | §1.4.2 |
| $\bar{x}$, $\mathbf{x}_c$ | Mean of the entries of $\mathbf{x}$; the centered vector $\mathbf{x} - \bar{x}\mathbf{1}$ | §1.4.3 |
| $s_x^2$, $s_{xy}$, $r_{xy}$ | Sample variance, sample covariance, and sample correlation (the cosine of the centered vectors) | §1.4.3 |
| $\mathbf{p}$, $\mathbf{r}$ | Projection of $\mathbf{y}$ onto the line through $\mathbf{x}$, and the residual $\mathbf{y} - \mathbf{p}$ | §1.5 |

## Matrices and Linear Systems (Chapters 2 to 4)

| Symbol | Meaning | First introduced |
| :--- | :--- | :--- |
| $\mathbf{A}$, $a_{ij}$, $m \times n$ | A matrix; its entries; its size | §2.1 |
| $\mathbf{a}_{\ast j}$, $\mathbf{a}_{i\ast}$ | Column $j$ of $\mathbf{A}$; row $i$ of $\mathbf{A}$ (as a column) | §2.1 |
| $\mathbf{X}$ | A data matrix ($n \times p$): rows are subjects, columns are variables | §2.1 |
| $\mathbf{A}'$ | Transpose of $\mathbf{A}$ | §2.2 |
| $\mathbf{I}_n$ | The $n \times n$ identity matrix; the size is dropped when clear | §2.4 |
| $\mathbf{O}$ | A zero matrix | §2.2 |
| $\operatorname{tr}(\mathbf{A})$ | Trace: the sum of the diagonal entries | §2.6 |
| $\mathbf{D}$, $\operatorname{diag}(d_1,\dots,d_n)$ | A diagonal matrix; the matrix with $d_1,\dots,d_n$ on the diagonal | §2.7 |
| $\mathbf{L}$, $\mathbf{U}$ | A lower triangular matrix; an upper triangular matrix | §2.7 |
| $\boldsymbol{\Pi}$ | A permutation matrix | §2.7 |
| $[\mathbf{A} \mid \mathbf{b}]$ | The augmented matrix of the system $\mathbf{A}\mathbf{x} = \mathbf{b}$ | §3.2 |
| $\mathbf{E}$ | An elementary matrix (one row operation) | §3.4 |
| $\mathbf{A}^{-1}$ | The inverse of $\mathbf{A}$ | §3.6 |
| $\mathbf{L}\mathbf{U}$, $\boldsymbol{\Pi}\mathbf{A} = \mathbf{L}\mathbf{U}$ | LU factorization, without and with row interchanges (here $\mathbf{L}$ has ones on the diagonal) | §4.1, §4.2 |
| $\mathbf{L}\mathbf{D}\mathbf{U}$ | LDU factorization ($\mathbf{L}$ and $\mathbf{U}$ both with ones on the diagonal) | §4.4 |
| $\mathbf{L}\mathbf{L}'$ | Cholesky factorization of a symmetric positive definite matrix | §4.4 |
| $\mathbf{A}/\mathbf{A}_{11}$ | Schur complement of the block $\mathbf{A}_{11}$ in $\mathbf{A}$ | §4.5 |

## Vector Spaces and Rank (Chapters 5 to 8)

| Symbol | Meaning | First introduced |
| :--- | :--- | :--- |
| $\mathcal{S}$, $\mathcal{T}$ | Subspaces | §5.1 |
| $\operatorname{span}\{\mathbf{v}_1,\dots,\mathbf{v}_k\}$ | The set of all linear combinations of $\mathbf{v}_1,\dots,\mathbf{v}_k$ | §5.2 |
| $\mathcal{C}(\mathbf{A})$ | Column space of $\mathbf{A}$ | §5.3 |
| $\mathcal{N}(\mathbf{A})$ | Null space of $\mathbf{A}$ | §5.3 |
| $\mathcal{S} \cap \mathcal{T}$, $\mathcal{S} + \mathcal{T}$ | Intersection and sum of subspaces | §5.4 |
| $\dim(\mathcal{S})$ | Dimension of a subspace | §6.3 |
| $[\mathbf{x}]_{\mathcal{B}}$ | Coordinates of $\mathbf{x}$ in the basis $\mathcal{B}$ | §6.2 |
| $\mathbf{S}$ | An invertible matrix in a similarity $\mathbf{B} = \mathbf{S}^{-1}\mathbf{A}\mathbf{S}$ | §6.4 |
| $\operatorname{rank}(\mathbf{A})$, $\operatorname{nullity}(\mathbf{A})$ | Rank and nullity | §7.1 |
| $\mathcal{C}(\mathbf{A}')$, $\mathcal{N}(\mathbf{A}')$ | Row space and left null space (the other two of the four fundamental subspaces) | §7.2 |
| $\mathcal{S} \oplus \mathcal{T}$ | Direct sum | §8.2 |
| $\mathbf{P}$ | A projector: $\mathbf{P}^2 = \mathbf{P}$ | §8.3 |

## Orthogonality and Least Squares (Chapters 9 to 13)

| Symbol | Meaning | First introduced |
| :--- | :--- | :--- |
| $\mathcal{S}^{\perp}$ | Orthogonal complement of $\mathcal{S}$ | §9.2 |
| $\mathbf{P}_{\mathcal{S}}$ | Orthogonal projector onto $\mathcal{S}$ | §9.3 |
| $\mathbf{y}$, $\boldsymbol{\beta}$, $\hat{\boldsymbol{\beta}}$, $\mathbf{e}$ | Response vector; coefficient vector; its least squares solution; residual vector $\mathbf{y} - \mathbf{X}\hat{\boldsymbol{\beta}}$ | §10.1 |
| $\hat{\mathbf{y}}$ | Fitted values $\mathbf{X}\hat{\boldsymbol{\beta}}$ | §10.1 |
| $\mathbf{P}_{\mathbf{X}}$, $\mathbf{I}_n - \mathbf{P}_{\mathbf{X}}$ | The projection (hat) matrix onto $\mathcal{C}(\mathbf{X})$; the residual maker | §10.3 |
| $\mathbf{C}_n$ | Centering matrix $\mathbf{I}_n - \tfrac{1}{n}\mathbf{1}\mathbf{1}'$ | §10.4 |
| $\hat{\boldsymbol{\Sigma}}$ | Sample covariance matrix $\tfrac{1}{n-1}\mathbf{X}'\mathbf{C}_n\mathbf{X}$ | §10.4 |
| $R^2$ | Coefficient of determination | §10.4 |
| $\mathbf{Q}$, $\mathbf{R}$ | Matrix with orthonormal columns; upper triangular factor in $\mathbf{A} = \mathbf{Q}\mathbf{R}$ | §11.1, §11.3 |
| $\mathbf{A}^{-}$ | A generalized inverse of $\mathbf{A}$ | §13.3 |
| $\mathbf{A}^{+}$ | The Moore-Penrose inverse of $\mathbf{A}$ | §13.5 |

## Determinants and Spectral Theory (Chapters 14 to 19)

| Symbol | Meaning | First introduced |
| :--- | :--- | :--- |
| $\det(\mathbf{A})$ | Determinant | §14.2 |
| $\operatorname{adj}(\mathbf{A})$ | Adjugate (transpose of the cofactor matrix) | §14.5 |
| $\lambda$, $\mathbf{v}$ | An eigenvalue; an eigenvector with $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ | §15.1 |
| $p_{\mathbf{A}}(\lambda)$ | Characteristic polynomial $\det(\mathbf{A} - \lambda\mathbf{I})$ | §15.2 |
| $\mathbf{A}^{\mathsf{H}}$ | Conjugate transpose, used when entries are complex | §15.2 |
| $\boldsymbol{\Lambda}$, $\mathbf{V}$ | Diagonal matrix of eigenvalues; matrix of eigenvectors, in $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$ | §15.4 |
| $\mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}'$ | Spectral decomposition of a symmetric matrix | §16.2 |
| $\mathbf{A}^{1/2}$ | The symmetric square root of a nonnegative definite matrix | §16.3 |
| $\mathbf{x}'\mathbf{A}\mathbf{x}$ | A quadratic form | §17.1 |
| $\succ$, $\succeq$ | Positive definite; nonnegative definite (written $\mathbf{A} \succ \mathbf{O}$, $\mathbf{A} \succeq \mathbf{O}$) | §17.2 |
| $\operatorname{In}(\mathbf{A})$ | Inertia: counts of positive, negative, and zero eigenvalues | §17.3 |
| $r_{\mathbf{A}}(\mathbf{x})$ | Rayleigh quotient $\mathbf{x}'\mathbf{A}\mathbf{x}/\mathbf{x}'\mathbf{x}$ | §17.5 |
| $\mathbf{U}\mathbf{D}\mathbf{V}'$, $\sigma_i$ | Singular value decomposition; singular values (the diagonal of $\mathbf{D}$) | §18.1 (informally), §18.2 |
| $\mathbf{A}_k$ | The best rank-$k$ approximation of $\mathbf{A}$ | §18.5 |
| $\mathbf{J}_k(\lambda)$ | A Jordan block of size $k$ with eigenvalue $\lambda$ | §19.3 |

## Further Tools (Chapters 20 to 23)

| Symbol | Meaning | First introduced |
| :--- | :--- | :--- |
| $\otimes$ | Kronecker product | §20.2 |
| $\operatorname{vec}(\mathbf{A})$ | Stack the columns of $\mathbf{A}$ into one long vector | §20.5 |
| $\mathbf{K}_{mn}$ | Commutation matrix | §20.5 |
| $\odot$ | Hadamard (entrywise) product | §20.7 |
| $\lVert\mathbf{x}\rVert_p$, $\lVert\mathbf{A}\rVert$, $\lVert\mathbf{A}\rVert_F$ | Vector $p$-norm; a matrix norm; the Frobenius norm | §21.2, §21.3 |
| $\rho(\mathbf{A})$ | Spectral radius: the largest eigenvalue in absolute value | §21.4 |
| $\kappa(\mathbf{A})$ | Condition number | §21.6 |
| $\mathcal{V}$, $\mathcal{W}$, $T$ | General vector spaces; a linear transformation $T: \mathcal{V} \to \mathcal{W}$ | §22.1, §22.3 |
| $\operatorname{E}$, $\operatorname{Var}$, $\operatorname{Cov}$ | Expectation, variance, covariance | §23.1 |
| $\boldsymbol{\mu}$, $\boldsymbol{\Sigma}$ | Mean vector and covariance matrix of a random vector | §23.1 |
| $\mathbf{Y}$ | A random vector (observed value $\mathbf{y}$) | §23.1 |

## Symbols Used in One Chapter Only

Declared in the chapter that uses them. Each is redefined in place if it appears again.

| Symbol | Meaning | Chapter |
| :--- | :--- | :--- |
| $\mathbf{H}_{\mathbf{u}}$, $\mathbf{G}_{ij}$ | Householder reflector; Givens rotation | 12 |
| $\mathbf{M}$ | Transition matrix of a Markov chain | 21 |
| $\boldsymbol{\pi}$ | Stationary distribution of a Markov chain | 21 |
| $\mathbf{N}$ | Nilpotent part in the core-nilpotent decomposition | 8 |

## Letters With Two Meanings

A few letters serve different roles in different parts of the book. Each role is defined where it begins, and no chapter uses one letter for two roles.

| Letter | Roles | Where |
| :--- | :--- | :--- |
| $\mathbf{L}$, $\mathbf{U}$ | Lower and upper triangular factors (LU, Cholesky) | Chapters 2 to 4 |
| $\mathbf{U}$ | Left singular vectors in $\mathbf{U}\mathbf{D}\mathbf{V}'$ | Chapter 18 |
| $\mathbf{V}$ | Eigenvector matrix (diagonalization); right singular vectors | Chapters 15 and 18 |
| $\mathbf{D}$ | A diagonal matrix: pivots in LDU, singular values in the SVD | Chapters 4 and 18 |
| $\mathbf{S}$ | Similarity matrix | Chapters 6 and 15 |
| $\mathbf{Q}$ | Orthonormal columns (QR); orthogonal eigenvectors (spectral decomposition) | Chapters 11 and 16 |
| $\boldsymbol{\Sigma}$ | Covariance matrix. It is never used for singular values; those form $\mathbf{D}$. | Chapter 23 |

## Added During the First Draft (To Be Reviewed)

These symbols were introduced by individual chapters while drafting. Each is defined in the chapter where it appears and is local to it unless stated. They are collected here so that clashes can be resolved in one pass. See `OPEN_QUESTIONS.md` for the decisions this needs.

| Symbol | Meaning | Chapter |
| :--- | :--- | :--- |
| $\tau$, $\mathbf{A}_{ij}$ | A permutation as a map; the blocks of a partitioned matrix (also in $\mathbf{A}/\mathbf{A}_{11}$) | 2 |
| $\operatorname{rref}(\mathbf{A})$ | The reduced row echelon form | 3 (also used in 5 to 7, 13) |
| $\mathbf{E}_{ij}(c)$, $\mathbf{E}_i(c)$, $\boldsymbol{\Pi}_{ij}$ | The three kinds of elementary matrix | 3 |
| $\mathbf{K}_n$ | The one-dimensional heat matrix (2 on the diagonal, $-1$ beside it); written $\mathbf{T}_n$ in Chapters 20 and 21 | 3 |
| $\mathbf{L}_1$, $\mathbf{S}_Z$ | Unit lower factor in $\mathbf{L}_1\mathbf{D}\mathbf{L}_1'$; sample covariance of simulated draws | 4 |
| $\mathbf{R}$ | The reduced row echelon form, $\mathbf{R} = \mathbf{E}\mathbf{A}$ (clashes with the QR factor of Chapter 11) | 5, 7 |
| $\mathbf{U}$ | The reduced row echelon form, with entries $u_{ij}$ (clashes with the triangular and singular-vector uses) | 6 |
| $\mathcal{B}_1$, $\mathcal{B}_2$, $\mathbf{S}_{1 \to 2}$, $\mathcal{Z}$ | Two bases; the change-of-basis matrix; the subspace of zero-sum vectors | 6 |
| $r$, $\mathbf{F}$, $\mathbf{G}$ | Rank as a scalar; the factors in a rank factorization $\mathbf{A} = \mathbf{F}\mathbf{G}$ | 7 (also 13) |
| $\mathbf{N}$, $\mathbf{B}$, $\boldsymbol{\theta}$ | Nilpotent block and invertible core block (§8.5); parameter vector in the group-effects example (clashes with the angle $\theta$) | 8 |
| $\mathrm{SST}$, $\mathrm{SSR}$, $\mathrm{SSE}$, $\mathbf{X}_c$, $\mathbf{P}_{\mathbf{1}}$, $h_{ii}$ | Sums of squares; the column-centered data matrix $\mathbf{C}_n\mathbf{X}$; the hat matrix of the constant column; leverage | 10 (also 18 for $\mathbf{X}_c$) |
| $\mathbf{T}$, $\mathbf{B}$, $\mathbf{W}$, $\mathbf{Z}$ | Hessenberg or tridiagonal matrix; bidiagonal matrix; the two orthogonal factors in $\mathbf{W}'\mathbf{A}\mathbf{Z}$ | 12 |
| $\mathbf{A}^{(ij)}$, $c_{ij}$, $\mathbf{A}_j(\mathbf{b})$, $\mathbf{A}[R,S]$ | Matrix with a row and column deleted; cofactor; column replaced by $\mathbf{b}$; submatrix on row set $R$ and column set $S$ | 14 |
| $\mathbb{C}$, $\mathbb{C}^n$ | The complex numbers; complex columns | 15 |
| unitary | A matrix with $\mathbf{Q}^{\mathsf{H}}\mathbf{Q} = \mathbf{I}$ | 15 |
| $\mathbf{R}$ | The upper triangular factor in the Schur form $\mathbf{A} = \mathbf{Q}\mathbf{R}\mathbf{Q}^{\mathsf{H}}$ | 15 |
| $\mathbf{E}_j$, $\mu_j$, $\mathbf{P}_i$ | Spectral projector for a distinct eigenvalue; the distinct eigenvalues; the rank-one projector $\mathbf{q}_i\mathbf{q}_i'$ (clashes with the elementary matrix $\mathbf{E}$) | 16 |
| $n_+$, $n_-$, $n_0$, $\mathbf{A}_{[k]}$, $\Delta_k$ | Inertia counts; leading $k \times k$ block and its determinant | 17 |
| $\mathbf{D}^+$, $\mathbf{U}_r$, $\mathbf{V}_r$, $\mathbf{D}_r$ | Pseudo-inverse of $\mathbf{D}$; first $r$ columns of $\mathbf{U}$ and $\mathbf{V}$; the $r \times r$ block of $\mathbf{D}$ | 18 |
| $\mathcal{G}_\lambda$, $m_{\mathbf{A}}(t)$, $\mathbf{N}_k$, $e^{\mathbf{M}}$ | Generalized eigenspace; minimal polynomial; the $k \times k$ shift matrix; matrix exponential | 19 |
| $\mathbf{T}_n$, $\mathbf{S}$, $\mathbf{G}$ | Heat matrix; the selection matrix with columns $\mathbf{e}_j \otimes \mathbf{e}_j$; a generic matrix in the Kronecker sum | 20 |
| $\mathbf{G}_J$, $\mathbf{G}_{GS}$, $\mathbf{G}_\omega$, $\alpha$, $\omega$ | Iteration matrices of Jacobi, Gauss-Seidel, and SOR; PageRank damping; SOR parameter | 21 |
| $\mathbf{D}$, $\mathbf{L}$, $\mathbf{U}$ | Diagonal, strictly lower, and strictly upper parts of $\mathbf{A}$ in a splitting (not the LU factors) | 21 |
| $\mathcal{P}_n$, $C[a,b]$, $T^{\ast}$, $\partial$, $[T]_{\mathcal{F},\mathcal{B}}$, $\mathbf{G}_{\mathcal{B}}$ | Polynomials of degree at most $n$; continuous functions; the adjoint; the derivative as a transformation; the matrix of $T$; the Gram matrix of a basis | 22 |
| $\tau^2$, $\boldsymbol{\varepsilon}$, $s^2$, $\mathbf{X}_e$, $\hat{\boldsymbol{\Sigma}}_e$, $\mathbf{W}$ | Noise variance; noise vector; $\mathbf{e}'\mathbf{e}/(n-p)$; residual matrix; residual covariance; whitening matrix | 23 |
