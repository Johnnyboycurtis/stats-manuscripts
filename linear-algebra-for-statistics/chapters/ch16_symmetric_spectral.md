# Chapter 16: Symmetric Matrices and the Spectral Theorem

Chapter 15 showed that a general square matrix can behave badly: its eigenvalues can be complex, and its eigenvectors can be too few to span the space. The matrices that statistics produces most often are better behaved. The covariance matrix of Chapter 0, the matrix $\mathbf{X}'\mathbf{X}$ of least squares, the hat matrix and the centering matrix are all symmetric: they equal their own transpose. A real symmetric matrix has real eigenvalues, its eigenvectors can be chosen at right angles, and it acts as a rotation, a stretch along perpendicular axes, and the rotation back.

This chapter proves that statement, the spectral theorem, and uses it. Writing a symmetric matrix as a sum of rank-one pieces, one per eigenvalue, lets us define powers, inverses, and square roots of the matrix by acting on the eigenvalues alone. We then build the power method, inverse iteration, and a first version of the QR algorithm from scratch. The statistics payoff is the principal axes of the four-subject table of Chapter 0, with the share of the variance each axis carries.

We rely on Chapter 15 for eigenvalues, eigenvectors, the characteristic polynomial, diagonalization, and the Schur form (a unitary change of basis that makes a matrix upper triangular), and on Chapters 9 and 11 for orthogonal projectors and orthonormal bases.

> **Chapter at a Glance**
>
> - **Real symmetric matrices (§16.1):** The eigenvalues are real, and eigenvectors for distinct eigenvalues are orthogonal.
> - **The spectral decomposition (§16.2):** $\mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}'$, a sum of rank-one orthogonal projectors weighted by the eigenvalues.
> - **Functions of a matrix (§16.3):** Powers, the inverse, and the symmetric square root $\mathbf{A}^{1/2}$ come from applying a function to the eigenvalues.
> - **Computing eigenvalues (§16.4):** The power method, inverse iteration, and the idea behind the QR algorithm.
> - **Covariance (§16.5):** The eigenvectors of $\hat{\boldsymbol{\Sigma}}$ are the principal axes, and the eigenvalues are the variances along them.
> - **Lab (§16.6):** `eigh`, and the power method with deflation, built from scratch.

---

## 16.1 Real Symmetric Matrices: Real Eigenvalues and Orthogonal Eigenvectors

A matrix $\mathbf{A}$ is *symmetric* if $\mathbf{A}' = \mathbf{A}$, so that $a_{ij} = a_{ji}$ for all $i$ and $j$. Three small matrices show what symmetry buys.

**Example 16.1.** Let $\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$. Its characteristic polynomial is $\lambda^2 - 4\lambda + 3 = (\lambda - 1)(\lambda - 3)$. The eigenvector for $\lambda = 3$ solves $(\mathbf{A} - 3\mathbf{I})\mathbf{v} = \mathbf{0}$, which gives $\mathbf{v} = (1, 1)'$, and for $\lambda = 1$ we get $\mathbf{w} = (1, -1)'$. The eigenvalues are real and $\mathbf{v}'\mathbf{w} = 1 - 1 = 0$: the eigenvectors are perpendicular.

Without symmetry, both properties can fail. The matrix $\begin{bmatrix} 1 & 1 \\ 0 & 2 \end{bmatrix}$ has eigenvectors $(1, 0)'$ and $(1, 1)'$ with dot product $1$, and the quarter turn $\begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix}$ has eigenvalues $\pm i$.

**Theorem 16.2 (Real eigenvalues).** Every eigenvalue of a real symmetric matrix is real.

*Proof.* Let $\mathbf{A}$ be real and symmetric, and let $\lambda \in \mathbb{C}$ be an eigenvalue with eigenvector $\mathbf{v} \in \mathbb{C}^n$, $\mathbf{v} \ne \mathbf{0}$. We use the conjugate transpose of Chapter 15, which for real $\mathbf{A}$ gives $\mathbf{A}^{\mathsf{H}} = \mathbf{A}'$. Compute the number $\mathbf{v}^{\mathsf{H}}\mathbf{A}\mathbf{v}$ in two ways. First, $\mathbf{v}^{\mathsf{H}}\mathbf{A}\mathbf{v} = \mathbf{v}^{\mathsf{H}}(\lambda\mathbf{v}) = \lambda\,\mathbf{v}^{\mathsf{H}}\mathbf{v}$. Second, because $\mathbf{A}^{\mathsf{H}} = \mathbf{A}' = \mathbf{A}$,

$$
\mathbf{v}^{\mathsf{H}}\mathbf{A}\mathbf{v} = (\mathbf{A}^{\mathsf{H}}\mathbf{v})^{\mathsf{H}}\mathbf{v} = (\mathbf{A}\mathbf{v})^{\mathsf{H}}\mathbf{v} = (\lambda\mathbf{v})^{\mathsf{H}}\mathbf{v} = \bar\lambda\,\mathbf{v}^{\mathsf{H}}\mathbf{v}
$$

So $\lambda\,\mathbf{v}^{\mathsf{H}}\mathbf{v} = \bar\lambda\,\mathbf{v}^{\mathsf{H}}\mathbf{v}$. Since $\mathbf{v}^{\mathsf{H}}\mathbf{v} = \sum_i\lvert v_i\rvert^2 > 0$, we get $\lambda = \bar\lambda$, so $\lambda$ is real.

$\square$

The expression $\mathbf{v}^{\mathsf{H}}\mathbf{A}\mathbf{v}$ (for real vectors, $\mathbf{x}'\mathbf{A}\mathbf{x}$) is a quadratic form, which Chapter 17 studies in its own right. Also, when $\lambda$ is real, $\mathbf{A} - \lambda\mathbf{I}$ is a real singular matrix, so its null space contains a nonzero *real* vector (the reduced echelon form of a real matrix is real). Every eigenvalue of a real symmetric matrix therefore has a real eigenvector.

**Theorem 16.3 (Orthogonal eigenvectors).** Let $\mathbf{A}$ be real and symmetric, with $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ and $\mathbf{A}\mathbf{w} = \mu\mathbf{w}$. If $\lambda \ne \mu$, then $\mathbf{v}'\mathbf{w} = 0$.

*Proof.* Using $\mathbf{A}' = \mathbf{A}$,

$$
\begin{aligned}
\lambda\,\mathbf{v}'\mathbf{w} &= (\mathbf{A}\mathbf{v})'\mathbf{w} \\
&= \mathbf{v}'\mathbf{A}'\mathbf{w} = \mathbf{v}'\mathbf{A}\mathbf{w} \\
&= \mu\,\mathbf{v}'\mathbf{w}
\end{aligned}
$$

Hence $(\lambda - \mu)\,\mathbf{v}'\mathbf{w} = 0$, and $\lambda \ne \mu$ forces $\mathbf{v}'\mathbf{w} = 0$.

$\square$

For a repeated eigenvalue the eigenspace has dimension two or more and contains non-perpendicular pairs of eigenvectors, so Theorem 16.3 says nothing there. Section 16.2 shows that an orthonormal basis of each eigenspace can still be chosen.

Here is a check on a random symmetric matrix `S`. The routine `np.linalg.eigh` is NumPy's eigenvalue routine for symmetric matrices: it returns real eigenvalues in increasing order and orthonormal eigenvectors as columns. A general random matrix `B` typically has complex eigenvalues.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)

rng = np.random.default_rng(16)
B = rng.normal(size=(5, 5))
S = B + B.T                     # a random symmetric matrix
print(np.linalg.eigvals(B))     # general matrix: complex pairs appear
lam, Q = np.linalg.eigh(S)
print(lam)
print(np.allclose(Q.T @ Q, np.eye(5)))
print(np.allclose(Q @ np.diag(lam) @ Q.T, S))
```

Next, the four-subject table of Section 0.2.2, regenerated with exactly that code (seed 2024, so the numbers agree with Chapter 0). Its covariance matrix has orthonormal eigenvectors.

```python
rng = np.random.default_rng(2024)
n = 200
quant = rng.normal(size=n)
verbal = rng.normal(size=n)
noise = rng.normal(size=(n, 4))
scores = np.column_stack([
    70 + 9 * quant + 4 * noise[:, 0],
    70 + 8 * quant + 5 * noise[:, 1],
    70 + 6 * verbal + 4 * noise[:, 2],
    70 + 5 * verbal + 5 * noise[:, 3],
])
cov = np.cov(scores, rowvar=False)
lam_c, Q_c = np.linalg.eigh(cov)
print(lam_c)
print(np.allclose(Q_c.T @ Q_c, np.eye(4)))
```

---

## 16.2 The Spectral Decomposition, as a Sum of Projectors

We now prove that a real symmetric matrix is always diagonalized by an orthogonal matrix.

**Theorem 16.4 (Spectral theorem).** Let $\mathbf{A}$ be a real symmetric $n \times n$ matrix. Then there are an orthogonal matrix $\mathbf{Q}$ (so $\mathbf{Q}'\mathbf{Q} = \mathbf{I}$) and a real diagonal matrix $\boldsymbol{\Lambda} = \operatorname{diag}(\lambda_1, \dots, \lambda_n)$ with

$$
\mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}'
$$

The columns $\mathbf{q}_1, \dots, \mathbf{q}_n$ of $\mathbf{Q}$ are orthonormal eigenvectors of $\mathbf{A}$, and $\lambda_i$ is the eigenvalue of $\mathbf{q}_i$.

*Proof.* We use induction on $n$. For $n = 1$ take $\mathbf{Q} = [1]$. Let $n \ge 2$ and assume the theorem for symmetric matrices of size $n - 1$.

By the fundamental theorem of algebra, $\mathbf{A}$ has an eigenvalue $\lambda_1$, which is real by Theorem 16.2, and it has a real eigenvector, which we scale to a unit vector $\mathbf{q}_1$. Extend $\mathbf{q}_1$ to an orthonormal basis of $\mathbb{R}^n$ by Gram-Schmidt (Chapter 11), and let $\mathbf{Q}_1 = [\mathbf{q}_1, \mathbf{Q}_2]$, an orthogonal matrix. The first column of $\mathbf{Q}_1'\mathbf{A}\mathbf{Q}_1$ is $\mathbf{Q}_1'\mathbf{A}\mathbf{q}_1 = \lambda_1\mathbf{Q}_1'\mathbf{q}_1 = \lambda_1\mathbf{e}_1$, so

$$
\mathbf{Q}_1'\mathbf{A}\mathbf{Q}_1 = \begin{bmatrix} \lambda_1 & \mathbf{b}' \\ \mathbf{0} & \mathbf{A}_2 \end{bmatrix}
$$

This matrix is symmetric, because $(\mathbf{Q}_1'\mathbf{A}\mathbf{Q}_1)' = \mathbf{Q}_1'\mathbf{A}'\mathbf{Q}_1 = \mathbf{Q}_1'\mathbf{A}\mathbf{Q}_1$. Symmetry forces the first row to mirror the first column, so $\mathbf{b} = \mathbf{0}$, and it forces $\mathbf{A}_2' = \mathbf{A}_2$. By the induction hypothesis $\mathbf{A}_2 = \mathbf{Q}_3\boldsymbol{\Lambda}_2\mathbf{Q}_3'$ with $\mathbf{Q}_3$ orthogonal and $\boldsymbol{\Lambda}_2$ real diagonal. Let $\mathbf{Q} = \mathbf{Q}_1\begin{bmatrix} 1 & \mathbf{0}' \\ \mathbf{0} & \mathbf{Q}_3 \end{bmatrix}$, a product of orthogonal matrices and so orthogonal. Then

$$
\mathbf{Q}'\mathbf{A}\mathbf{Q} = \begin{bmatrix} 1 & \mathbf{0}' \\ \mathbf{0} & \mathbf{Q}_3' \end{bmatrix}\begin{bmatrix} \lambda_1 & \mathbf{0}' \\ \mathbf{0} & \mathbf{A}_2 \end{bmatrix}\begin{bmatrix} 1 & \mathbf{0}' \\ \mathbf{0} & \mathbf{Q}_3 \end{bmatrix} = \begin{bmatrix} \lambda_1 & \mathbf{0}' \\ \mathbf{0} & \boldsymbol{\Lambda}_2 \end{bmatrix} = \boldsymbol{\Lambda}
$$

Multiplying on the left by $\mathbf{Q}$ and on the right by $\mathbf{Q}'$ gives $\mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}'$. Reading $\mathbf{A}\mathbf{Q} = \mathbf{Q}\boldsymbol{\Lambda}$ column by column gives $\mathbf{A}\mathbf{q}_i = \lambda_i\mathbf{q}_i$.

$\square$

The Schur form of Chapter 15 gives a second proof: if $\mathbf{A} = \mathbf{U}\mathbf{R}\mathbf{U}^{\mathsf{H}}$ with $\mathbf{R}$ upper triangular, then $\mathbf{R}^{\mathsf{H}} = \mathbf{R}$, which forces $\mathbf{R}$ to be diagonal and real.

Two facts follow at once. A symmetric matrix is always diagonalizable, so for each eigenvalue the geometric and algebraic multiplicities of Chapter 15 agree. And, since $\mathbf{Q}$ is invertible and $\operatorname{tr}(\mathbf{A}) = \operatorname{tr}(\boldsymbol{\Lambda})$, $\det(\mathbf{A}) = \det(\boldsymbol{\Lambda})$, we have $\operatorname{tr}(\mathbf{A}) = \sum\lambda_i$, $\det(\mathbf{A}) = \prod\lambda_i$, and $\operatorname{rank}(\mathbf{A})$ equals the number of nonzero $\lambda_i$.

### 16.2.1 A Sum of Rank-One Projectors

Multiplying out $\mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}'$ one column at a time turns the factorization into a sum. The matrix $\mathbf{Q}\boldsymbol{\Lambda}$ has columns $\lambda_i\mathbf{q}_i$, and $\mathbf{Q}'$ has rows $\mathbf{q}_i'$, so

$$
\mathbf{A} = \sum_{i=1}^n \lambda_i\,\mathbf{q}_i\mathbf{q}_i'
$$

Each $\mathbf{P}_i = \mathbf{q}_i\mathbf{q}_i'$ is the orthogonal projector onto the line through $\mathbf{q}_i$ (Chapter 9: for a unit vector the projector is $\mathbf{q}\mathbf{q}'$). Applied to a vector, $\mathbf{A}\mathbf{x} = \sum_i \lambda_i(\mathbf{q}_i'\mathbf{x})\mathbf{q}_i$: $\mathbf{Q}'$ rotates (or reflects) into the eigenvector coordinates, $\boldsymbol{\Lambda}$ stretches each coordinate, and $\mathbf{Q}$ rotates back. The matrix of Example 16.1 sends the unit circle to an ellipse with half-lengths $3$ along $(1, 1)'$ and $1$ along $(1, -1)'$.

When an eigenvalue is repeated, the pieces with the same eigenvalue can be grouped. Let $\mu_1, \dots, \mu_k$ be the distinct eigenvalues of $\mathbf{A}$ and put $\mathbf{E}_j = \sum_{i:\,\lambda_i = \mu_j}\mathbf{q}_i\mathbf{q}_i'$.

**Theorem 16.5 (Spectral decomposition into projectors).** Let $\mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}'$ be as in Theorem 16.4.

1. $\mathbf{P}_i\mathbf{P}_j = \mathbf{O}$ for $i \ne j$, $\mathbf{P}_i^2 = \mathbf{P}_i$, $\mathbf{P}_i' = \mathbf{P}_i$, and $\sum_i \mathbf{P}_i = \mathbf{I}$.
2. $\mathbf{E}_j$ is the orthogonal projector onto the eigenspace $\mathcal{N}(\mathbf{A} - \mu_j\mathbf{I})$, whose dimension is the number of times $\mu_j$ appears in $\boldsymbol{\Lambda}$.
3. $\mathbf{A} = \sum_j \mu_j\mathbf{E}_j$. The matrices $\mathbf{E}_j$ depend only on $\mathbf{A}$, not on which orthonormal eigenvectors were chosen inside the eigenspaces.

*Proof.* (1) $\mathbf{P}_i\mathbf{P}_j = \mathbf{q}_i(\mathbf{q}_i'\mathbf{q}_j)\mathbf{q}_j'$, which is $\mathbf{O}$ if $i \ne j$ and $\mathbf{P}_i$ if $i = j$ (the $\mathbf{q}$'s are orthonormal). Symmetry is clear from the formula, and $\sum_i\mathbf{P}_i = \mathbf{Q}\mathbf{Q}' = \mathbf{I}$ because $\mathbf{Q}$ is square with orthonormal columns.

(2) Let $\mathcal{E}$ be the eigenspace of $\mu_j$. Each $\mathbf{q}_i$ with $\lambda_i = \mu_j$ lies in $\mathcal{E}$. Conversely, if $\mathbf{x} = \sum_i c_i\mathbf{q}_i$ lies in $\mathcal{E}$, then $\sum_i c_i\lambda_i\mathbf{q}_i = \mathbf{A}\mathbf{x} = \mu_j\mathbf{x} = \sum_i c_i\mu_j\mathbf{q}_i$, so $c_i(\lambda_i - \mu_j) = 0$ for each $i$ by independence, and $c_i = 0$ unless $\lambda_i = \mu_j$. So those $\mathbf{q}_i$ form an orthonormal basis of $\mathcal{E}$, and with them as the columns of $\mathbf{Q}_j$, $\mathbf{E}_j = \mathbf{Q}_j\mathbf{Q}_j'$ is the orthogonal projector onto $\mathcal{E}$ (Chapter 9).

(3) Grouping the terms of $\sum_i\lambda_i\mathbf{P}_i$ gives $\sum_j\mu_j\mathbf{E}_j$. The orthogonal projector onto a subspace is determined by the subspace alone (Chapter 9), and the eigenspaces are determined by $\mathbf{A}$.

$\square$

**Example 16.6 (A repeated eigenvalue).** Let $\mathbf{A} = \mathbf{I}_3 + \mathbf{1}\mathbf{1}'$, the matrix with $2$ on the diagonal and $1$ elsewhere. We have $\mathbf{A}\mathbf{1} = \mathbf{1} + 3\cdot\mathbf{1} = 4\cdot\mathbf{1}$, and for any $\mathbf{x}$ with $\mathbf{1}'\mathbf{x} = 0$, $\mathbf{A}\mathbf{x} = \mathbf{x}$. So the eigenvalue $4$ is simple with eigenspace spanned by $\mathbf{1}$, and the eigenvalue $1$ has the two-dimensional eigenspace $\mathbf{1}^{\perp}$. The projectors are $\mathbf{E}_1 = \tfrac{1}{3}\mathbf{1}\mathbf{1}'$ and $\mathbf{E}_2 = \mathbf{I} - \tfrac{1}{3}\mathbf{1}\mathbf{1}'$, which is the centering matrix $\mathbf{C}_3$ of Chapter 10. Then

$$
4\mathbf{E}_1 + 1\cdot\mathbf{E}_2 = \frac{4}{3}\begin{bmatrix} 1 & 1 & 1 \\ 1 & 1 & 1 \\ 1 & 1 & 1 \end{bmatrix} + \frac{1}{3}\begin{bmatrix} 2 & -1 & -1 \\ -1 & 2 & -1 \\ -1 & -1 & 2 \end{bmatrix} = \begin{bmatrix} 2 & 1 & 1 \\ 1 & 2 & 1 \\ 1 & 1 & 2 \end{bmatrix}
$$

Any orthonormal basis of $\mathbf{1}^{\perp}$ may serve as $\mathbf{q}_2, \mathbf{q}_3$, so $\mathbf{Q}$ is not unique, while $\mathbf{E}_1$ and $\mathbf{E}_2$ are.

This block checks the sum of rank-one projectors on `S`, and Example 16.6.

```python
P = [np.outer(Q[:, i], Q[:, i]) for i in range(5)]
print(np.allclose(sum(lam[i] * P[i] for i in range(5)), S))
print(np.allclose(sum(P), np.eye(5)))
A3 = np.eye(3) + np.ones((3, 3))
E1 = np.ones((3, 3)) / 3
print(np.allclose(4 * E1 + (np.eye(3) - E1), A3))
print(np.linalg.eigvalsh(A3))
```

---

## 16.3 Functions of a Symmetric Matrix: Powers, the Inverse, and the Square Root

Since $\mathbf{A} = \sum_i\lambda_i\mathbf{q}_i\mathbf{q}_i'$ acts on each axis as multiplication by a number, any operation built from multiplication can be carried out on the numbers.

**Definition 16.7 (A function of a symmetric matrix).** Let $\mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}'$ be symmetric and let $f$ be a real function defined at every eigenvalue of $\mathbf{A}$. Then

$$
f(\mathbf{A}) = \mathbf{Q}\,f(\boldsymbol{\Lambda})\,\mathbf{Q}' = \sum_{i=1}^n f(\lambda_i)\,\mathbf{q}_i\mathbf{q}_i'
$$

where $f(\boldsymbol{\Lambda}) = \operatorname{diag}(f(\lambda_1), \dots, f(\lambda_n))$.

This does not depend on the choice of $\mathbf{Q}$: grouping equal eigenvalues, $f(\mathbf{A}) = \sum_j f(\mu_j)\mathbf{E}_j$, and the $\mathbf{E}_j$ are unique by Theorem 16.5.

**Theorem 16.8 (Powers, polynomials, and the inverse).** Let $\mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}'$ be symmetric.

1. For $k = 0, 1, 2, \dots$, $\mathbf{A}^k = \mathbf{Q}\boldsymbol{\Lambda}^k\mathbf{Q}'$. For a polynomial $p$, the usual matrix polynomial $p(\mathbf{A})$ equals $\mathbf{Q}\,p(\boldsymbol{\Lambda})\,\mathbf{Q}'$.
2. $\mathbf{A}$ is invertible if and only if every $\lambda_i \ne 0$. Then $\mathbf{A}^{-1} = \mathbf{Q}\boldsymbol{\Lambda}^{-1}\mathbf{Q}'$.
3. $f(\mathbf{A})$ has eigenvectors $\mathbf{q}_i$ with eigenvalues $f(\lambda_i)$.

*Proof.* (1) Since $\mathbf{Q}'\mathbf{Q} = \mathbf{I}$, the product $\mathbf{A}^k = (\mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}')(\mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}')\cdots(\mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}')$ collapses to $\mathbf{Q}\boldsymbol{\Lambda}^k\mathbf{Q}'$, and $\boldsymbol{\Lambda}^k$ is diagonal with entries $\lambda_i^k$. A polynomial is a sum of multiples of powers, and $\mathbf{Q}(\cdot)\mathbf{Q}'$ respects sums and multiples.

(2) $\mathbf{Q}$ and $\mathbf{Q}'$ are invertible, so $\mathbf{A}$ is invertible exactly when $\boldsymbol{\Lambda}$ is, that is, when no diagonal entry is zero. In that case $(\mathbf{Q}\boldsymbol{\Lambda}^{-1}\mathbf{Q}')(\mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}') = \mathbf{Q}\boldsymbol{\Lambda}^{-1}\boldsymbol{\Lambda}\mathbf{Q}' = \mathbf{I}$.

(3) $f(\mathbf{A})\mathbf{Q} = \mathbf{Q}f(\boldsymbol{\Lambda})$, read column by column.

$\square$

So $\mathbf{A}^{-1}$ has eigenvalues $1/\lambda_i$. An eigenvalue near zero produces an enormous eigenvalue of the inverse, which is what a nearly collinear design matrix does to $(\mathbf{X}'\mathbf{X})^{-1}$ in Chapter 10.

### 16.3.1 The Symmetric Square Root

A symmetric matrix is *nonnegative definite* if all of its eigenvalues are at least $0$. (Chapter 17 shows that this is equivalent to $\mathbf{x}'\mathbf{A}\mathbf{x} \ge 0$ for every $\mathbf{x}$, and develops the theory.) Matrices $\mathbf{B}'\mathbf{B}$ qualify: if $\mathbf{B}'\mathbf{B}\mathbf{v} = \lambda\mathbf{v}$ with $\lVert\mathbf{v}\rVert = 1$, then $\lambda = \mathbf{v}'\mathbf{B}'\mathbf{B}\mathbf{v} = \lVert\mathbf{B}\mathbf{v}\rVert^2 \ge 0$. A sample covariance matrix has this form, with $\mathbf{B}$ the centered data divided by $\sqrt{n-1}$.

**Theorem 16.9 (Symmetric square root).** Let $\mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}'$ be symmetric and nonnegative definite, and let $\mathbf{A}^{1/2} = \mathbf{Q}\boldsymbol{\Lambda}^{1/2}\mathbf{Q}'$, where $\boldsymbol{\Lambda}^{1/2} = \operatorname{diag}(\sqrt{\lambda_1}, \dots, \sqrt{\lambda_n})$. Then $\mathbf{A}^{1/2}$ is symmetric and nonnegative definite, $\mathbf{A}^{1/2}\mathbf{A}^{1/2} = \mathbf{A}$, and it is the only symmetric nonnegative definite matrix whose square is $\mathbf{A}$.

*Proof.* The transpose of $\mathbf{Q}\boldsymbol{\Lambda}^{1/2}\mathbf{Q}'$ is itself, and by Theorem 16.8 its eigenvalues are $\sqrt{\lambda_i} \ge 0$. Also $\mathbf{Q}\boldsymbol{\Lambda}^{1/2}\mathbf{Q}'\mathbf{Q}\boldsymbol{\Lambda}^{1/2}\mathbf{Q}' = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}' = \mathbf{A}$.

For uniqueness, let $\mathbf{B}$ be symmetric and nonnegative definite with $\mathbf{B}^2 = \mathbf{A}$. By the spectral theorem $\mathbf{B} = \sum_i\beta_i\mathbf{r}_i\mathbf{r}_i'$ with orthonormal $\mathbf{r}_i$ and $\beta_i \ge 0$. Then $\mathbf{A} = \mathbf{B}^2 = \sum_i\beta_i^2\mathbf{r}_i\mathbf{r}_i'$, so the $\mathbf{r}_i$ are an orthonormal eigenbasis of $\mathbf{A}$ with eigenvalues $\beta_i^2$. By Theorem 16.5, for each distinct eigenvalue $\mu$ of $\mathbf{A}$, the projector $\mathbf{E}_{\mu}$ equals $\sum_{i:\,\beta_i^2 = \mu}\mathbf{r}_i\mathbf{r}_i'$. Since $\beta_i \ge 0$, $\beta_i = \sqrt\mu$ for these $i$, hence $\mathbf{B} = \sum_\mu\sqrt\mu\,\mathbf{E}_\mu = \mathbf{A}^{1/2}$.

$\square$

If all eigenvalues are positive, $\mathbf{A}^{-1/2} = \mathbf{Q}\boldsymbol{\Lambda}^{-1/2}\mathbf{Q}'$ is the inverse of $\mathbf{A}^{1/2}$. Why introduce a symmetric square root? In statistics, multiplying centered data by $\hat{\boldsymbol{\Sigma}}^{-1/2}$ *whitens* the variables (turns correlated variables into uncorrelated unit-variance ones symmetrically, without picking an arbitrary variable order as Cholesky does; Section 16.5 and Chapter 23). The Cholesky factor of Chapter 4 also satisfies $\mathbf{L}\mathbf{L}' = \mathbf{A}$, but it is triangular, not symmetric, and it is a different matrix. The same recipe defines $e^{\mathbf{A}}$, and $\log\mathbf{A}$ for positive eigenvalues.

**Example 16.10.** Let $\mathbf{A} = \begin{bmatrix} 5 & 4 \\ 4 & 5 \end{bmatrix}$, which has eigenvalues $9$ and $1$ with the same eigenvectors as Example 16.1. With $\mathbf{E}_1 = \tfrac{1}{2}\begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}$ and $\mathbf{E}_2 = \tfrac{1}{2}\begin{bmatrix} 1 & -1 \\ -1 & 1 \end{bmatrix}$,

$$
\mathbf{A}^{1/2} = 3\mathbf{E}_1 + \mathbf{E}_2 = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}, \qquad
\mathbf{A}^{-1} = \tfrac{1}{9}\mathbf{E}_1 + \mathbf{E}_2 = \frac{1}{9}\begin{bmatrix} 5 & -4 \\ -4 & 5 \end{bmatrix}
$$

Check: $\begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}^2 = \begin{bmatrix} 5 & 4 \\ 4 & 5 \end{bmatrix}$ and $\mathbf{A}\mathbf{A}^{-1} = \tfrac{1}{9}\begin{bmatrix} 25 - 16 & 0 \\ 0 & 25 - 16 \end{bmatrix} = \mathbf{I}$.

The function `sym_fun` below applies a function to a symmetric matrix through `eigh` and checks the results above on a random matrix. The matrix `M` has rank 3, so it is nonnegative definite with two zero eigenvalues (rounding may make them slightly negative, which `np.maximum` repairs before the square root).

```python
def sym_fun(A, f):
    w, V = np.linalg.eigh(A)
    return V @ np.diag(f(w)) @ V.T

print(np.allclose(sym_fun(S, lambda t: t**3), S @ S @ S))
print(np.allclose(sym_fun(S, lambda t: 1 / t), np.linalg.inv(S)))
M = rng.normal(size=(3, 5))
M = M.T @ M                     # 5 x 5, rank 3, nonnegative definite
R = sym_fun(M, lambda t: np.sqrt(np.maximum(t, 0)))
print(np.allclose(R @ R, M), np.allclose(R, R.T))
A9 = np.array([[5.0, 4.0], [4.0, 5.0]])
print(sym_fun(A9, np.sqrt))
```

---

## 16.4 Computing Eigenvalues: The Power Method, Inverse Iteration, and a First Look at the QR Algorithm

By hand we find eigenvalues by solving $p_{\mathbf{A}}(\lambda) = 0$, which is a poor plan for a large matrix: no general formula in radicals exists for degree five or more, and the roots of $p_{\mathbf{A}}$ are very sensitive to small changes in its coefficients. Practical methods are iterative, each step costing a matrix-vector product or a linear solve. We treat symmetric matrices, where the theory is cleanest.

### 16.4.1 The Power Method

Multiply a vector by $\mathbf{A}$ again and again. If $\mathbf{x}_0 = \sum_i c_i\mathbf{q}_i$, then $\mathbf{A}^k\mathbf{x}_0 = \sum_i c_i\lambda_i^k\mathbf{q}_i$, and the term with the largest $\lvert\lambda_i\rvert$ grows fastest and takes over.

**Example 16.11.** For $\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$ and $\mathbf{x}_0 = (1, 0)'$, the vectors $\mathbf{A}^k\mathbf{x}_0$ are $(1,0)'$, $(2,1)'$, $(5,4)'$, $(14,13)'$, $(41,40)'$. Since $\mathbf{x}_0 = \tfrac{1}{2}(1,1)' + \tfrac{1}{2}(1,-1)'$, we have $\mathbf{A}^k\mathbf{x}_0 = \tfrac{1}{2}3^k(1,1)' + \tfrac{1}{2}(1,-1)'$. The direction approaches $(1,1)'$, the eigenvector for $\lambda_1 = 3$, and each step shrinks the error by about the ratio $\lambda_2/\lambda_1 = 1/3$.

Because $\mathbf{A}^k\mathbf{x}_0$ overflows or underflows quickly, we rescale to length one after each step.

**Theorem 16.12 (Convergence of the power method).** Let $\mathbf{A}$ be symmetric with orthonormal eigenvectors $\mathbf{q}_i$ and eigenvalues satisfying $\lvert\lambda_1\rvert > \lvert\lambda_2\rvert \ge \dots \ge \lvert\lambda_n\rvert$. Let $\mathbf{x}_0$ satisfy $c_1 = \mathbf{q}_1'\mathbf{x}_0 \ne 0$, and let $\mathbf{x}_k = \mathbf{A}\mathbf{x}_{k-1}/\lVert\mathbf{A}\mathbf{x}_{k-1}\rVert$. Let $\theta_k \in [0, \pi/2]$ be the angle between the line spanned by $\mathbf{x}_k$ and the line spanned by $\mathbf{q}_1$. Then

$$
\tan\theta_k \le \left(\frac{\lvert\lambda_2\rvert}{\lvert\lambda_1\rvert}\right)^k\tan\theta_0
$$

*Proof.* Dividing by a positive number does not change direction, so $\mathbf{x}_k$ is a positive multiple of $\mathbf{A}^k\mathbf{x}_0 = \sum_i c_i\lambda_i^k\mathbf{q}_i$. A vector with coordinates $a_i$ along the $\mathbf{q}_i$ makes an angle with the line of $\mathbf{q}_1$ whose tangent is $\sqrt{\sum_{i\ge 2}a_i^2}/\lvert a_1\rvert$ (the part orthogonal to $\mathbf{q}_1$ over the part along it). Hence

$$
\tan\theta_k = \frac{\sqrt{\sum_{i\ge 2}c_i^2\lambda_i^{2k}}}{\lvert c_1\rvert\lvert\lambda_1\rvert^k} \le \frac{\lvert\lambda_2\rvert^k\sqrt{\sum_{i\ge 2}c_i^2}}{\lvert c_1\rvert\lvert\lambda_1\rvert^k} = \left(\frac{\lvert\lambda_2\rvert}{\lvert\lambda_1\rvert}\right)^k\tan\theta_0
$$

$\square$

So the direction error shrinks by the factor $\lvert\lambda_2/\lambda_1\rvert$ per step. The eigenvalue is estimated by $\mathbf{x}_k'\mathbf{A}\mathbf{x}_k$, which converges faster still (Exercise 16.13). The method is fast when the top two eigenvalues are well separated and slow when they are close, and it fails when $\lvert\lambda_1\rvert = \lvert\lambda_2\rvert$ or $\mathbf{x}_0 \perp \mathbf{q}_1$ (a random start avoids the second with probability one). To find the next eigenpair, *deflate*: by Theorem 16.5, $\mathbf{A} - \lambda_1\mathbf{q}_1\mathbf{q}_1'$ has eigenvalues $0, \lambda_2, \dots, \lambda_n$ with the same eigenvectors, so the power method applied to it finds $\lambda_2$ and $\mathbf{q}_2$.

Here is the method on the covariance matrix of the four-subject table; `tan_angle` measures $\tan\theta$ against the top eigenvector from `eigh`.

```python
def power_method(A, x0, steps):
    x = x0 / np.linalg.norm(x0)
    path = [x]
    for _ in range(steps):
        x = A @ x
        x = x / np.linalg.norm(x)
        path.append(x)
    return np.array(path)

def tan_angle(x, q):
    along = q @ x
    return np.linalg.norm(x - along * q) / abs(along)

q1 = Q_c[:, -1]                 # eigh sorts increasing: last is largest
path = power_method(cov, np.ones(4), 30)
ratio = lam_c[-2] / lam_c[-1]
t0 = tan_angle(path[0], q1)
for k in [0, 1, 5, 10, 20, 30]:
    print(k, tan_angle(path[k], q1), ratio**k * t0)
print(path[-1] @ cov @ path[-1], lam_c[-1])
```

### 16.4.2 Inverse Iteration

The power method finds the largest eigenvalue in absolute value. To find an eigenvalue near a chosen number $\sigma$ (the *shift*), apply the power method to $(\mathbf{A} - \sigma\mathbf{I})^{-1}$. By Theorem 16.8 this symmetric matrix has the same eigenvectors as $\mathbf{A}$ and eigenvalues $1/(\lambda_i - \sigma)$. The largest of these in absolute value belongs to the eigenvalue of $\mathbf{A}$ closest to $\sigma$. If $\lambda_c$ is the closest and $\lambda_d$ the second closest, Theorem 16.12 gives the convergence factor

$$
\frac{\lvert\lambda_c - \sigma\rvert}{\lvert\lambda_d - \sigma\rvert}
$$

Taking $\sigma = 0$ finds the eigenvalue of smallest absolute value, and a shift near the target makes the factor tiny. Each step solves a linear system with `np.linalg.solve` (the shift must not equal an eigenvalue, or the matrix is singular).

For the covariance matrix, the smallest eigenvalue $19.75$ has the neighbor $25.70$. With $\sigma = 0$ the factor is $19.75/25.70 = 0.768$. With $\sigma = 18$ it is $1.75/7.70 = 0.227$. After $10$ steps the tangent of the angle error is $0.39$ for $\sigma = 0$ and $2.0 \times 10^{-6}$ for $\sigma = 18$, and the eigenvalue estimate is $19.752$ for the second shift.

```python
def inverse_iteration(A, shift, x0, steps):
    M = A - shift * np.eye(A.shape[0])
    x = x0 / np.linalg.norm(x0)
    path = [x]
    for _ in range(steps):
        x = np.linalg.solve(M, x)
        x = x / np.linalg.norm(x)
        path.append(x)
    return np.array(path)

q4 = Q_c[:, 0]                  # eigenvector of the smallest eigenvalue
for shift in [0.0, 18.0]:
    path = inverse_iteration(cov, shift, np.ones(4), 10)
    print(shift, tan_angle(path[10], q4), path[10] @ cov @ path[10])
```

### 16.4.3 The QR Algorithm, in Plain Language

The method used inside library routines, the *QR algorithm*, is built from the QR factorization of Chapter 11. Start with $\mathbf{A}_0 = \mathbf{A}$. At step $k$, factor $\mathbf{A}_k = \mathbf{Q}_k\mathbf{R}_k$ and multiply the factors in the opposite order: $\mathbf{A}_{k+1} = \mathbf{R}_k\mathbf{Q}_k$. Since $\mathbf{R}_k = \mathbf{Q}_k'\mathbf{A}_k$, we have $\mathbf{A}_{k+1} = \mathbf{Q}_k'\mathbf{A}_k\mathbf{Q}_k$, an orthogonal change of basis. So every $\mathbf{A}_k$ has the same eigenvalues as $\mathbf{A}$, and every $\mathbf{A}_k$ is symmetric when $\mathbf{A}$ is. For a symmetric matrix with eigenvalues of distinct absolute values, $\mathbf{A}_k$ converges to a diagonal matrix holding the eigenvalues in decreasing order of absolute value, and $\mathbf{Q}_1\cdots\mathbf{Q}_k$ converges to the eigenvector matrix. We state this without proof. In plain terms, the algorithm runs the power method on all $n$ columns at once, with the QR factorization keeping them orthogonal.

Real implementations add three refinements: a first reduction of $\mathbf{A}$ to tridiagonal form by Householder reflectors (Chapter 12), a shift at every step as in inverse iteration, which speeds convergence greatly, and deflation, which splits the problem in two once an off-diagonal entry is negligible. The demonstration uses the plain version with `np.linalg.qr`. The size of the off-diagonal part of $\mathbf{A}_k$ falls from $30.8$ after one step to $0.0020$ after $40$ and $1.0 \times 10^{-5}$ after $60$, and the diagonal then matches the four eigenvalues of Chapter 0.

```python
def qr_algorithm(A, steps):
    Ak = A.copy()
    off = []
    for _ in range(steps):
        Qk, Rk = np.linalg.qr(Ak)
        Ak = Rk @ Qk
        off.append(np.linalg.norm(Ak - np.diag(np.diag(Ak))))
    return Ak, np.array(off)

Ak, off = qr_algorithm(cov, 60)
for k in [0, 4, 9, 19, 39, 59]:
    print(k + 1, off[k])
print(np.diag(Ak))
print(lam_c[::-1])
```

---

## 16.5 The Sample Covariance Matrix and Its Principal Axes

For an $n \times p$ data matrix $\mathbf{X}$ with centered version $\mathbf{X}_c = \mathbf{C}_n\mathbf{X}$, the sample covariance matrix of Chapter 10 is $\hat{\boldsymbol{\Sigma}} = \mathbf{X}_c'\mathbf{X}_c/(n-1)$. It is symmetric, so $\hat{\boldsymbol{\Sigma}} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}'$ with eigenvalues $\lambda_1 \ge \dots \ge \lambda_p \ge 0$ (nonnegative, by Section 16.3.1). The columns of $\mathbf{Q}$ are the *principal axes*. The *score* of a subject on axis $i$ is that subject's coordinate along $\mathbf{q}_i$, and the vector of all $n$ scores is $\mathbf{z}_i = \mathbf{X}_c\mathbf{q}_i$.

**Theorem 16.13 (Principal axes).** With the notation above:

1. The scores $\mathbf{z}_i$ have variance $\lambda_i$, and $\mathbf{z}_i$ and $\mathbf{z}_j$ have covariance $0$ for $i \ne j$.
2. The total variance, the sum of the variances of the $p$ original variables, equals $\operatorname{tr}(\hat{\boldsymbol{\Sigma}}) = \sum_i\lambda_i$.
3. For every unit vector $\mathbf{u}$, the variance of the combination $\mathbf{X}_c\mathbf{u}$ is $\mathbf{u}'\hat{\boldsymbol{\Sigma}}\mathbf{u} \le \lambda_1$, with equality at $\mathbf{u} = \mathbf{q}_1$.

*Proof.* (1) Let $\mathbf{Z} = \mathbf{X}_c\mathbf{Q}$ hold the scores as columns. Its columns have mean zero, because $\mathbf{1}'\mathbf{X}_c = \mathbf{0}'$. Its sample covariance matrix is $\mathbf{Z}'\mathbf{Z}/(n-1) = \mathbf{Q}'\mathbf{X}_c'\mathbf{X}_c\mathbf{Q}/(n-1) = \mathbf{Q}'\hat{\boldsymbol{\Sigma}}\mathbf{Q} = \boldsymbol{\Lambda}$, which is diagonal with entries $\lambda_i$.

(2) The variances are the diagonal entries of $\hat{\boldsymbol{\Sigma}}$, and $\operatorname{tr}(\hat{\boldsymbol{\Sigma}}) = \operatorname{tr}(\boldsymbol{\Lambda})$ by Section 16.2.

(3) The variance of $\mathbf{X}_c\mathbf{u}$ is $\lVert\mathbf{X}_c\mathbf{u}\rVert^2/(n-1) = \mathbf{u}'\hat{\boldsymbol{\Sigma}}\mathbf{u}$. Put $\mathbf{a} = \mathbf{Q}'\mathbf{u}$, so $\mathbf{u} = \mathbf{Q}\mathbf{a}$ and $\sum_i a_i^2 = \lVert\mathbf{u}\rVert^2 = 1$. Then $\mathbf{u}'\hat{\boldsymbol{\Sigma}}\mathbf{u} = \mathbf{a}'\boldsymbol{\Lambda}\mathbf{a} = \sum_i\lambda_ia_i^2 \le \lambda_1\sum_ia_i^2 = \lambda_1$, with equality when $\mathbf{a} = \mathbf{e}_1$.

$\square$

In words: the first principal axis is the direction of greatest spread, scores along different axes are uncorrelated, and $\lambda_i/\sum_j\lambda_j$ is the share of the total variance carried by axis $i$. An axis is determined up to sign when its eigenvalue is simple, and only up to an orthonormal basis of the eigenspace when the eigenvalue is repeated.

For the four-subject table, which was simulated from two hidden abilities, the block below prints the eigenvalues, their shares, and the axes. It also checks part 1 by computing the covariance matrix of the scores. All four exams use the same scale, so the covariance matrix is appropriate (variables in different units call for the correlation matrix $\mathbf{D}^{-1/2}\hat{\boldsymbol{\Sigma}}\mathbf{D}^{-1/2}$, where $\mathbf{D} = \operatorname{diag}(s_1^2, \dots, s_p^2)$).

```python
lam_d = lam_c[::-1]
Q_d = Q_c[:, ::-1]
Q_d = Q_d * np.sign(Q_d.sum(axis=0))      # same sign rule as Chapter 0
print(lam_d)
print(lam_d / lam_d.sum(), np.cumsum(lam_d) / lam_d.sum())
print(Q_d)
Xc = scores - scores.mean(axis=0)
Z = Xc @ Q_d
print(np.cov(Z, rowvar=False))
print(np.trace(cov), lam_d.sum())
```

The eigenvalues are $152.0$, $76.0$, $25.7$, and $19.8$, as in Chapter 0, and their sum $273.5$ is the trace of `cov`. The first two axes carry $55.6\%$ and $27.8\%$ of the total variance, together $83.4\%$. The axes are the columns of

$$
\mathbf{Q} = \begin{bmatrix}
0.739 & 0.022 & -0.053 & -0.671 \\
0.671 & 0.063 & 0.063 & 0.736 \\
-0.042 & 0.740 & -0.670 & 0.032 \\
-0.042 & 0.669 & 0.737 & -0.083
\end{bmatrix}
$$

in the order math, physics, reading, writing. Axis 1 averages math and physics, and axis 2 averages reading and writing: these are the two hidden abilities, recovered from the table alone. Axis 3 contrasts reading with writing, and axis 4 contrasts physics with math, and each is mostly individual noise. The covariance matrix of the scores prints as $\boldsymbol{\Lambda}$ with off-diagonal entries zero to within rounding, as part 1 promises.

Figure 16.1 draws principal axes in the one place we can: the plane of the math and physics scores. The $2 \times 2$ covariance block of these two exams has axes along $(0.74, 0.67)'$ and $(-0.67, 0.74)'$ with variances $151.8$ and $19.9$, so $88.4\%$ of the variance of this pair lies along the first axis.

![Figure 16.1. Math and physics scores of the 200 simulated students. The arrows start at the mean and are the principal axes of the $2 \times 2$ covariance matrix of these two exams, with length twice the standard deviation along each. The long axis runs along the cloud, and the short axis is perpendicular to it.](../figures/ch16/fig_16_1_axes.png)

The matrix $\hat{\boldsymbol{\Sigma}}^{-1/2}$ of Section 16.3 whitens the data: $\mathbf{W} = \mathbf{X}_c\hat{\boldsymbol{\Sigma}}^{-1/2}$ has sample covariance $\hat{\boldsymbol{\Sigma}}^{-1/2}\hat{\boldsymbol{\Sigma}}\hat{\boldsymbol{\Sigma}}^{-1/2} = \mathbf{I}$, so the whitened variables are uncorrelated with variance one.

```python
W = Xc @ sym_fun(cov, lambda t: t ** -0.5)
print(np.allclose(np.cov(W, rowvar=False), np.eye(4)))
```

---

## 16.6 Python Lab: Eigendecomposition of a Covariance Matrix, and the Power Method From Scratch

First, `eig` on `cov`: for symmetric matrices `eigh` is the better routine, since it returns real eigenvalues and orthonormal eigenvectors and is faster. Second, the power method with deflation recovers all four eigenpairs of `cov` with no library eigenvalue routine, and we compare with `eigh`. The convergence factors here are $0.50$, $0.34$, and $0.77$, so $300$ steps per axis are ample: the largest eigenvalue error is about $3 \times 10^{-14}$.

```python
vals_g, vecs_g = np.linalg.eig(cov)
print(np.sort(vals_g.real)[::-1], np.abs(vals_g.imag).max())

def all_eigenpairs(A, steps, rng):
    Ad = A.copy()
    vals, vecs = [], []
    for _ in range(A.shape[0]):
        x = power_method(Ad, rng.normal(size=A.shape[0]), steps)[-1]
        lam_i = x @ Ad @ x
        vals.append(lam_i)
        vecs.append(x)
        Ad = Ad - lam_i * np.outer(x, x)     # deflation
    return np.array(vals), np.array(vecs).T

rng = np.random.default_rng(160)
vals_p, vecs_p = all_eigenpairs(cov, 300, rng)
print(vals_p)
print(np.abs(vals_p - lam_d).max())
print(np.abs(np.abs(np.sum(vecs_p * Q_d, axis=0)) - 1).max())
```

The last line compares each computed axis with the `eigh` axis through the absolute value of their dot product, which is $1$ when the axes agree up to sign (the largest deviation is below $10^{-15}$).

Now the two figures. Figure 16.2 shows, on the left, the measured $\tan\theta_k$ of the power method on `cov` against the bound of Theorem 16.12, and on the right the off-diagonal size of the plain QR algorithm.

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os
os.makedirs("figures/ch16", exist_ok=True)

# Figure 16.1: principal axes of the (math, physics) block
mean2 = scores[:, :2].mean(axis=0)
w2, V2 = np.linalg.eigh(cov[:2, :2])
V2 = V2 * np.sign(V2.sum(axis=0))
fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.scatter(scores[:, 0], scores[:, 1], s=14, color="#1f77b4", alpha=0.6)
for i, color in [(1, "#d95f02"), (0, "#555555")]:
    tip = 2 * np.sqrt(w2[i]) * V2[:, i]
    ax.annotate("", xy=mean2 + tip, xytext=mean2,
                arrowprops=dict(arrowstyle="->", color=color, lw=2.5))
ax.set_xlabel("math score")
ax.set_ylabel("physics score")
ax.set_aspect("equal")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figures/ch16/fig_16_1_axes.png", dpi=150)
plt.close(fig)
print(w2, V2[:, 1])

# Figure 16.2: power method and QR algorithm
path = power_method(cov, np.ones(4), 30)
ks = np.arange(31)
tans = np.array([tan_angle(x, q1) for x in path])
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
axes[0].semilogy(ks, tans, "o", color="#1f77b4", label="measured")
axes[0].semilogy(ks, ratio**ks * t0, "--", color="#d95f02",
                 label="bound")
axes[0].set_xlabel("iteration k")
axes[0].set_ylabel(r"$\tan\theta_k$")
axes[0].legend()
axes[0].grid(alpha=0.3)
axes[1].semilogy(np.arange(1, 61), off, "o-", color="#1f77b4", ms=3)
axes[1].set_xlabel("iteration k")
axes[1].set_ylabel("size of off-diagonal part of $A_k$")
axes[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figures/ch16/fig_16_2_iterations.png", dpi=150)
plt.close(fig)
```

![Figure 16.2. Left: the angle error of the power method on the covariance matrix of the four-subject table falls at the rate $\lambda_2/\lambda_1 = 0.50$ per step, as the bound of Theorem 16.12 says. Right: the off-diagonal part of the matrices produced by the plain QR algorithm falls steadily toward zero, leaving the eigenvalues on the diagonal.](../figures/ch16/fig_16_2_iterations.png)

---

## Exercises

### Math Exercises

#### Warm-Up

**16.1.** Let $\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 2 & -2 \end{bmatrix}$. Find its eigenvalues and unit eigenvectors, and write $\mathbf{A}$ as $\lambda_1\mathbf{q}_1\mathbf{q}_1' + \lambda_2\mathbf{q}_2\mathbf{q}_2'$. Multiply out to check.

**16.2.** Say whether the spectral theorem applies to each matrix, and if not, what fails: (a) $\begin{bmatrix} 1 & 2 \\ 2 & 3 \end{bmatrix}$, (b) $\begin{bmatrix} 1 & 2 \\ 0 & 3 \end{bmatrix}$, (c) $\begin{bmatrix} 0 & 1 \\ -1 & 0 \end{bmatrix}$.

**16.3.** Let $\mathbf{A} = \begin{bmatrix} 3 & 0 & 0 \\ 0 & 2 & 1 \\ 0 & 1 & 2 \end{bmatrix}$. Find its distinct eigenvalues and the projectors $\mathbf{E}_j$ onto its eigenspaces, and check that $\mathbf{A} = \sum_j\mu_j\mathbf{E}_j$.

**16.4.** For $\mathbf{A} = \begin{bmatrix} 10 & 6 \\ 6 & 10 \end{bmatrix}$ compute $\mathbf{A}^{1/2}$ and $\mathbf{A}^{-1}$ from the spectral decomposition, and verify $(\mathbf{A}^{1/2})^2 = \mathbf{A}$ and $\mathbf{A}\mathbf{A}^{-1} = \mathbf{I}$.

**16.5.** Let $\mathbf{A} = \begin{bmatrix} 4 & 1 \\ 1 & 3 \end{bmatrix}$ and $\mathbf{x}_0 = (1, 1)'$. Compute $\mathbf{A}\mathbf{x}_0$, $\mathbf{A}^2\mathbf{x}_0$, $\mathbf{A}^3\mathbf{x}_0$ and the ratios of first entries of successive vectors. Compare with the largest eigenvalue of $\mathbf{A}$.

**16.6.** A symmetric $3 \times 3$ matrix $\mathbf{A}$ has eigenvalues $5$, $1$, and $0$. Find $\operatorname{tr}(\mathbf{A})$, $\det(\mathbf{A})$, $\operatorname{rank}(\mathbf{A})$, $\operatorname{tr}(\mathbf{A}^2)$, and the eigenvalues of $\mathbf{A}^2 + \mathbf{I}$.

#### Core

**16.7.** Let $\mathbf{A}$ be symmetric with $\mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}'$. Prove that $\mathcal{C}(\mathbf{A})$ is spanned by the $\mathbf{q}_i$ with $\lambda_i \ne 0$, that $\mathcal{N}(\mathbf{A})$ is spanned by the $\mathbf{q}_i$ with $\lambda_i = 0$, and conclude that $\mathcal{C}(\mathbf{A}) \perp \mathcal{N}(\mathbf{A})$.

**16.8.** Let $\mathbf{P}$ be a symmetric matrix with $\mathbf{P}^2 = \mathbf{P}$. Show that every eigenvalue of $\mathbf{P}$ is $0$ or $1$, and that $\operatorname{tr}(\mathbf{P}) = \operatorname{rank}(\mathbf{P})$. Apply this to the hat matrix $\mathbf{P}_{\mathbf{X}}$ of an $n \times p$ matrix of rank $p$.

**16.9.** Let $\mathbf{A}$ and $\mathbf{B}$ be symmetric with $\mathbf{A}\mathbf{B} = \mathbf{B}\mathbf{A}$, and suppose $\mathbf{A}$ has $n$ distinct eigenvalues with eigenvectors $\mathbf{q}_1, \dots, \mathbf{q}_n$. Show that each $\mathbf{q}_i$ is also an eigenvector of $\mathbf{B}$, so $\mathbf{A}$ and $\mathbf{B}$ are diagonalized by the same orthogonal matrix.

**16.10.** (a) For $\mathbf{A} = \begin{bmatrix} 0 & 3 \\ 3 & 0 \end{bmatrix}$ and $\mathbf{x}_0 = (1, 0)'$, compute $\mathbf{A}^k\mathbf{x}_0$ for $k = 1, \dots, 4$ and say which hypothesis of Theorem 16.12 fails. (b) Show that the power method on $\mathbf{A} + 4\mathbf{I}$ converges, and say to which eigenvector. (c) In exact arithmetic, what does the power method find if $\mathbf{x}_0 \perp \mathbf{q}_1$ but $\mathbf{q}_2'\mathbf{x}_0 \ne 0$? Why does floating point arithmetic not follow this?

**16.11.** The eigenvalues of a symmetric $\mathbf{A}$ are $1$, $3$, and $7$. For inverse iteration with shift $\sigma$, find the convergence factor and the eigenvalue found when (a) $\sigma = 0$, (b) $\sigma = 2.8$, (c) $\sigma = 5.5$. Which shift gives the fastest convergence?

**16.12.** In the notation of Theorem 16.13, let $\mathbf{W} = \mathbf{X}_c\mathbf{Q}\boldsymbol{\Lambda}^{-1/2}$, assuming all $\lambda_i > 0$. Show that the sample covariance matrix of $\mathbf{W}$ is $\mathbf{I}$. Is $\mathbf{W}$ equal to $\mathbf{X}_c\hat{\boldsymbol{\Sigma}}^{-1/2}$? If not, how are they related?

#### Stretch

**16.13.** Let $\mathbf{A}$ be symmetric with $\lvert\lambda_1\rvert > \lvert\lambda_2\rvert \ge \dots$, and let $\mathbf{x}$ be a unit vector at angle $\theta$ from the line of $\mathbf{q}_1$. Show that $\lvert\mathbf{x}'\mathbf{A}\mathbf{x} - \lambda_1\rvert \le 2\lvert\lambda_1\rvert\sin^2\theta$. Why does this make the eigenvalue estimate of the power method converge at twice the rate of the direction?

**16.14.** The symmetry in the spectral theorem refers to *real* matrices. Let $\mathbf{A} = \begin{bmatrix} 1 & i \\ i & -1 \end{bmatrix}$, which satisfies $\mathbf{A}' = \mathbf{A}$ (a transpose, with no conjugation). Show that $\mathbf{A}^2 = \mathbf{O}$ while $\mathbf{A} \ne \mathbf{O}$, and conclude that $\mathbf{A}$ is not diagonalizable. Which step of the proof of Theorem 16.2 fails for this matrix?

**16.15.** In the notation of Theorem 16.13, show that if $\lambda_1 > \lambda_2$ and $\mathbf{u}$ is a unit vector orthogonal to $\mathbf{q}_1$, then $\mathbf{u}'\hat{\boldsymbol{\Sigma}}\mathbf{u} \le \lambda_2$, with equality at $\mathbf{u} = \pm\mathbf{q}_2$. Interpret this for principal components.

### Coding Exercises

**16.C1.** With seed 5, draw 200 random $6 \times 6$ matrices with `rng.normal`, symmetrize each as $\mathbf{B} + \mathbf{B}'$, and compute `np.linalg.eig` (not `eigh`). Print the largest absolute imaginary part of any eigenvalue and the largest of the values $\lVert\mathbf{V}'\mathbf{V} - \mathbf{I}\rVert_F$ (the Frobenius norm, i.e., the square root of the sum of squared entries via `np.linalg.norm`, defined formally in Chapter 18) over the 200 matrices, where $\mathbf{V}$ holds the normalized eigenvectors. Repeat with `eigh` and compare.

**16.C2.** Build two $5 \times 5$ symmetric matrices $\mathbf{Q}\operatorname{diag}(10, 5, 3, 2, 1)\mathbf{Q}'$ and $\mathbf{Q}\operatorname{diag}(10, 9, 3, 2, 1)\mathbf{Q}'$ from a random orthogonal $\mathbf{Q}$ (seed 8, the `Q` factor of a QR factorization of a normal matrix). For each, run the power method from a random start until $\tan\theta_k < 10^{-8}$ and print the number of steps. Compare with the prediction $\log(10^{-8}/\tan\theta_0)/\log(\lambda_2/\lambda_1)$.

**16.C3.** For the four-subject covariance matrix, compute $\hat{\boldsymbol{\Sigma}}^{-1/2}$ and the inverse of the Cholesky factor $\mathbf{L}$ (`np.linalg.cholesky`). Whiten the centered data with each, $\mathbf{X}_c\hat{\boldsymbol{\Sigma}}^{-1/2}$ and $\mathbf{X}_c(\mathbf{L}')^{-1}$, and print the sample covariance matrix of each result. Print whether the two whitened tables are equal. Then compute the matrix $\mathbf{T} = \hat{\boldsymbol{\Sigma}}^{1/2}(\mathbf{L}')^{-1}$, which satisfies $\mathbf{W}_{\mathrm{chol}} = \mathbf{W}_{\mathrm{sym}}\mathbf{T}$, and check that it is orthogonal.

---

## What Comes Next

Chapter 17 makes the expression $\mathbf{x}'\mathbf{A}\mathbf{x}$ the main object. For symmetric $\mathbf{A}$, its sign for all $\mathbf{x}$ is decided by the signs of the eigenvalues, which defines positive definite matrices and explains why a variance cannot be negative. Chapter 17 also proves the inequality of Theorem 16.13, part 3, in general. Chapter 18 extends the spectral theorem to rectangular matrices, giving principal components straight from the data matrix.
