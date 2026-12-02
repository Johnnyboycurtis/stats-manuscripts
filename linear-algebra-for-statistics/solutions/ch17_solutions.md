# Solutions to Chapter 17

Worked solutions to the exercises of Chapter 17, in the same order as the exercises. Try each exercise before you read its solution.

## Math Exercises

### Warm-Up

**17.1.** The squared terms give the diagonal $3, 5, 1$. Each cross term $c\,x_ix_j$ splits as $c/2$ in positions $(i, j)$ and $(j, i)$: $-4x_1x_2$ gives $-2$, $0$ for $x_1x_3$, and $2x_2x_3$ gives $1$. So

$$
\mathbf{A} = \begin{bmatrix} 3 & -2 & 0 \\ -2 & 5 & 1 \\ 0 & 1 & 1 \end{bmatrix}
$$

An upper triangular matrix keeps each cross term whole above the diagonal: $\mathbf{U} = \begin{bmatrix} 3 & -4 & 0 \\ 0 & 5 & 2 \\ 0 & 0 & 1 \end{bmatrix}$. Then $\mathbf{x}'\mathbf{U}\mathbf{x} = 3x_1^2 - 4x_1x_2 + 5x_2^2 + 2x_2x_3 + x_3^2$, and $\mathbf{A} = \tfrac12(\mathbf{U} + \mathbf{U}')$ as in Theorem 17.3.

**17.2.** Elimination: the first pivot is $2$ and the multiplier for row 2 is $-\tfrac12$, which makes the $(2,2)$ entry $2 - \tfrac12 = \tfrac32$. The multiplier for row 3 is $-1/(3/2) = -\tfrac23$, so the $(3,3)$ entry is $2 - \tfrac23 = \tfrac43$. The pivots are $2, \tfrac32, \tfrac43$ and the leading minors are $2$, $2 \cdot \tfrac32 = 3$, and $3 \cdot \tfrac43 = 4$ (Lemma 17.7). With $\mathbf{L}_1' $ having rows $(1, -\tfrac12, 0)$, $(0, 1, -\tfrac23)$, $(0, 0, 1)$,

$$
\mathbf{x}'\mathbf{A}\mathbf{x} = 2\bigl(x_1 - \tfrac12x_2\bigr)^2 + \tfrac32\bigl(x_2 - \tfrac23x_3\bigr)^2 + \tfrac43x_3^2
$$

Expanding gives $2x_1^2 - 2x_1x_2 + \tfrac12x_2^2 + \tfrac32x_2^2 - 2x_2x_3 + \tfrac23x_3^2 + \tfrac43x_3^2 = 2x_1^2 + 2x_2^2 + 2x_3^2 - 2x_1x_2 - 2x_2x_3$, the form of $\mathbf{A}$. All weights are positive, so $\mathbf{A} \succ \mathbf{O}$.

**17.3.** The first pivot is $1$. Subtracting $2$ times row 1 from row 2 gives $(0, -1)$, so the second pivot is $-1$. One pivot is negative, so the matrix is not positive definite, and since the second leading minor is $\det\mathbf{A} = 3 - 4 = -1 < 0$, it is indefinite (a positive and a negative eigenvalue, because the determinant is the product). The form is $x_1^2 + 4x_1x_2 + 3x_2^2$. At $\mathbf{x} = (-2, 1)'$ it equals $4 - 8 + 3 = -1 < 0$.

**17.4.** The leading minors are $1$ and $4 - c^2$. By Theorem 17.8 the matrix is positive definite exactly when $4 - c^2 > 0$, that is, $\lvert c\rvert < 2$. At $c = 2$ the form is $x_1^2 + 4x_1x_2 + 4x_2^2 = (x_1 + 2x_2)^2$, which is $0$ at $\mathbf{x} = (2, -1)'$. At $c = -2$ it is $(x_1 - 2x_2)^2$, which is $0$ at $(2, 1)'$.

**17.5.** The values $\mathbf{x}'\mathbf{A}\mathbf{x}$ are $2$ at $(1, 0)'$, $2 + 1 + 1 + 2 = 6$ at $(1, 1)'$, and $2 - 1 - 1 + 2 = 2$ at $(1, -1)'$. Dividing by $\mathbf{x}'\mathbf{x} = 1, 2, 2$ gives $r_{\mathbf{A}} = 2, 3, 1$. The eigenvalues are $3$ (eigenvector $(1, 1)'$) and $1$ (eigenvector $(1, -1)'$), so the second and third values are the extremes of Theorem 17.18, and the first lies between them.

### Core

**17.6.** For $\mathbf{x} \ne \mathbf{0}$, $\mathbf{x}'(\mathbf{A} + \mathbf{B})\mathbf{x} = \mathbf{x}'\mathbf{A}\mathbf{x} + \mathbf{x}'\mathbf{B}\mathbf{x} > 0$ (positive plus nonnegative), so $\mathbf{A} + \mathbf{B} \succ \mathbf{O}$. For $\mathbf{S}'\mathbf{A}\mathbf{S}$ (symmetric), $\mathbf{x}'\mathbf{S}'\mathbf{A}\mathbf{S}\mathbf{x} = (\mathbf{S}\mathbf{x})'\mathbf{A}(\mathbf{S}\mathbf{x})$, and $\mathbf{S}\mathbf{x} \ne \mathbf{0}$ when $\mathbf{x} \ne \mathbf{0}$ because $\mathbf{S}$ is invertible, so the value is positive. For the inverse, $(\mathbf{A}^{-1})' = (\mathbf{A}')^{-1} = \mathbf{A}^{-1}$ is symmetric, and if $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ then $\mathbf{A}^{-1}\mathbf{v} = \lambda^{-1}\mathbf{v}$. The eigenvalues of $\mathbf{A}^{-1}$ are the numbers $1/\lambda_i > 0$, so $\mathbf{A}^{-1} \succ \mathbf{O}$ by Theorem 17.8.

**17.7.** Since $\mathbf{e}_i \ne \mathbf{0}$, $a_{ii} = \mathbf{e}_i'\mathbf{A}\mathbf{e}_i > 0$. For $i \ne j$, take $\mathbf{x}$ supported on positions $i$ and $j$, with entries $(u, v)$ there. Then $\mathbf{x}'\mathbf{A}\mathbf{x} = \begin{bmatrix} u & v \end{bmatrix}\begin{bmatrix} a_{ii} & a_{ij} \\ a_{ij} & a_{jj} \end{bmatrix}\begin{bmatrix} u \\ v \end{bmatrix} > 0$ for $(u, v) \ne \mathbf{0}$, so this $2 \times 2$ principal submatrix is positive definite. Its determinant is positive (Theorem 17.8, test 4): $a_{ii}a_{jj} - a_{ij}^2 > 0$, which gives $\lvert a_{ij}\rvert < \sqrt{a_{ii}a_{jj}}$.

**17.8.** By Theorem 17.14, $\mathbf{e}_i'\mathbf{W}\mathbf{e}_i = w_{ii} = 0$ implies $\mathbf{W}\mathbf{e}_i = \mathbf{0}$, and $\mathbf{W}\mathbf{e}_i$ is column $i$. Then column $i$ is zero, and by symmetry row $i$ is zero. For a covariance matrix, $w_{ii} = 0$ means variable $i$ is constant across subjects, and then its covariance with every other variable is $0$.

**17.9.** If $\mathbf{A} = \mathbf{L}\mathbf{L}'$ with $\mathbf{L}$ invertible, then $\mathbf{x}'\mathbf{A}\mathbf{x} = \lVert\mathbf{L}'\mathbf{x}\rVert^2 > 0$ for $\mathbf{x} \ne \mathbf{0}$, because $\mathbf{L}'\mathbf{x} \ne \mathbf{0}$. For $\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 2 & 1 \end{bmatrix}$ the pivots are $1$ and $1 - 4 = -3$, so $\mathbf{A}$ is not positive definite (Theorem 17.8). A Cholesky factor would be invertible (positive diagonal), which would make $\mathbf{A}$ positive definite, a contradiction. Directly, $\mathbf{L} = \begin{bmatrix} l_{11} & 0 \\ l_{21} & l_{22} \end{bmatrix}$ needs $l_{11}^2 = 1$, so $l_{11} = 1$, then $l_{11}l_{21} = 2$ gives $l_{21} = 2$, then $l_{21}^2 + l_{22}^2 = 1$ gives $l_{22}^2 = -3$, which has no real solution.

**17.10.** The first pivot is $1$. Subtracting $2$ times row 1 from row 2 gives $(0, -1, -2)$, and subtracting row 1 from row 3 gives $(0, -2, 2)$. The second pivot is $-1$. Subtracting $2$ times the new row 2 from the new row 3: $(0, -2, 2) - 2(0, -1, -2) = (0, 0, 6)$, so the third pivot is $6$. The pivots are $1, -1, 6$, hence $\operatorname{In}(\mathbf{A}) = (2, 1, 0)$ by the signs of the pivots. Check: expanding $\det(\mathbf{A})$ along the first row gives $1(9 - 0) - 2(6 - 0) + 1(0 - 3) = -6 = 1 \cdot (-1) \cdot 6$. The determinant is negative, which fits one negative eigenvalue (and two positive ones).

**17.11.** For every $\mathbf{x} \in \mathbb{R}^m$, $\mathbf{x}'\mathbf{B}\mathbf{A}\mathbf{B}'\mathbf{x} = (\mathbf{B}'\mathbf{x})'\mathbf{A}(\mathbf{B}'\mathbf{x}) \ge 0$, and $\mathbf{B}\mathbf{A}\mathbf{B}'$ is symmetric. Take $\mathbf{A} = \mathbf{I}_2$ and $\mathbf{B} = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}$. Then $\mathbf{B}\mathbf{A}\mathbf{B}' = \begin{bmatrix} 2 & 2 \\ 2 & 2 \end{bmatrix}$, which gives $0$ at $(1, -1)'$, so it is not positive definite. If $\mathbf{A} \succ \mathbf{O}$, then $\mathbf{x}'\mathbf{B}\mathbf{A}\mathbf{B}'\mathbf{x} = 0$ exactly when $\mathbf{B}'\mathbf{x} = \mathbf{0}$, so $\mathbf{B}\mathbf{A}\mathbf{B}' \succ \mathbf{O}$ exactly when $\mathcal{N}(\mathbf{B}') = \{\mathbf{0}\}$, that is, when the rows of $\mathbf{B}$ are independent (full row rank).

### Stretch

**17.12.** For symmetric $\mathbf{A}$ the block factorization of Chapter 4 reads $\mathbf{A} = \mathbf{T}'\,\operatorname{diag}(\mathbf{A}_{11}, \mathbf{A}/\mathbf{A}_{11})\,\mathbf{T}$, with $\mathbf{T} = \begin{bmatrix} \mathbf{I} & \mathbf{A}_{11}^{-1}\mathbf{A}_{12} \\ \mathbf{O} & \mathbf{I} \end{bmatrix}$ invertible (and $\mathbf{A}_{21} = \mathbf{A}_{12}'$ gives the left factor as $\mathbf{T}'$). Suppose $\mathbf{A} \succ \mathbf{O}$. Then $\mathbf{A}_{11} \succ \mathbf{O}$, as a leading principal block (proof of $1 \Rightarrow 4$ in Theorem 17.8), so it is invertible, and the factorization applies. The block diagonal matrix equals $(\mathbf{T}^{-1})'\mathbf{A}\mathbf{T}^{-1}$, which is positive definite by Exercise 17.6, and a block diagonal matrix is positive definite exactly when both blocks are (its form is the sum of the two block forms, which vanishes only if both parts vanish). So $\mathbf{A}/\mathbf{A}_{11} \succ \mathbf{O}$. Conversely, if $\mathbf{A}_{11} \succ \mathbf{O}$ and $\mathbf{A}/\mathbf{A}_{11} \succ \mathbf{O}$, the block diagonal matrix is positive definite, and $\mathbf{A} = \mathbf{T}'(\cdot)\mathbf{T}$ is positive definite by Exercise 17.6.

**17.13.** The matrix is $\begin{bmatrix} 1 & 0.9 & 0.9 \\ 0.9 & 1 & r \\ 0.9 & r & 1 \end{bmatrix}$ with $r = r_{23}$. The $1 \times 1$ principal minors are $1$. The $2 \times 2$ principal minors are $1 - 0.81 = 0.19$ twice and $1 - r^2$. The determinant, by expanding along the first row, is $1(1 - r^2) - 0.9(0.9 - 0.9r) + 0.9(0.9r - 0.9) = 1 - r^2 - 0.81 + 0.81r + 0.81r - 0.81 = -r^2 + 1.62r - 0.62 = -(r - 0.62)(r - 1)$. By Theorem 17.15 the matrix is nonnegative definite exactly when all of these are nonnegative: $\det \ge 0$ means $0.62 \le r \le 1$, and then $1 - r^2 \ge 0$ holds too. So $0.62 \le r_{23} \le 1$. If two variables are each correlated $0.9$ with a third, they must be correlated at least $0.62$ with each other.

**17.14.** The matrix $\mathbf{A}^{1/2}$ exists and is invertible (Chapter 16, eigenvalues positive). Then $\mathbf{A}\mathbf{B} = \mathbf{A}^{1/2}(\mathbf{A}^{1/2}\mathbf{B}\mathbf{A}^{1/2})\mathbf{A}^{-1/2}$, so $\mathbf{A}\mathbf{B}$ is similar to $\mathbf{C} = \mathbf{A}^{1/2}\mathbf{B}\mathbf{A}^{1/2}$ and has the same eigenvalues. The matrix $\mathbf{C}$ is symmetric, so its eigenvalues are real. It is congruent to $\mathbf{B}$ (take $\mathbf{S} = \mathbf{A}^{1/2}$, which is symmetric and invertible), so by Theorem 17.12 $\operatorname{In}(\mathbf{C}) = \operatorname{In}(\mathbf{B})$. Since the eigenvalues of $\mathbf{A}\mathbf{B}$ are those of $\mathbf{C}$, they have the signs of those of $\mathbf{B}$, in the same numbers.

**17.15.** For $\mathbf{x} \in \mathbb{R}^n$, $\mathbf{x}'(\mathbf{A} + \mathbf{B})\mathbf{x} = \mathbf{x}'\mathbf{A}\mathbf{x} + \mathbf{x}'\mathbf{B}\mathbf{x}$, a sum of two nonnegative numbers, which is $0$ exactly when both are $0$. By Theorem 17.14, $\mathbf{x}'\mathbf{A}\mathbf{x} = 0$ gives $\mathbf{A}\mathbf{x} = \mathbf{0}$, and conversely $\mathbf{A}\mathbf{x} = \mathbf{0}$ gives $\mathbf{x}'\mathbf{A}\mathbf{x} = 0$. So $\mathbf{x}'(\mathbf{A} + \mathbf{B})\mathbf{x} = 0$ exactly when $\mathbf{x} \in \mathcal{N}(\mathbf{A}) \cap \mathcal{N}(\mathbf{B})$. Hence $\mathbf{A} + \mathbf{B} \succ \mathbf{O}$ exactly when this intersection holds only $\mathbf{0}$. For a design that stacks two batches of observations, $\mathbf{X} = \begin{bmatrix} \mathbf{X}_1 \\ \mathbf{X}_2 \end{bmatrix}$, we have $\mathbf{X}'\mathbf{X} = \mathbf{X}_1'\mathbf{X}_1 + \mathbf{X}_2'\mathbf{X}_2$, with $\mathcal{N}(\mathbf{X}_k'\mathbf{X}_k) = \mathcal{N}(\mathbf{X}_k)$. So the sum is positive definite exactly when no nonzero $\mathbf{b}$ has both $\mathbf{X}_1\mathbf{b} = \mathbf{0}$ and $\mathbf{X}_2\mathbf{b} = \mathbf{0}$, the same as independent columns of the stacked design. Each batch may have dependent columns on its own, as long as the batches together do not.

### Numerical Checks

The following block checks the numeric answers above.

```python
import numpy as np

np.set_printoptions(precision=4, suppress=True)
A12 = np.array([[2, -1, 0], [-1, 2, -1], [0, -1, 2]], dtype=float)
print("17.2 minors:", [round(np.linalg.det(A12[:k, :k]), 6)
                       for k in (1, 2, 3)])
print("17.3 eig:", np.linalg.eigvalsh(np.array([[1, 2], [2, 3.]])))
x = np.array([-2.0, 1.0])
print("17.3 form:", x @ np.array([[1, 2], [2, 3.]]) @ x)
A10 = np.array([[1, 2, 1], [2, 3, 0], [1, 0, 3]], dtype=float)
print("17.10 det, eig:", np.linalg.det(A10), np.linalg.eigvalsh(A10))
C = lambda r: np.array([[1, .9, .9], [.9, 1, r], [.9, r, 1]])
for r in (0.5, 0.62, 0.8, 1.0):
    print("17.13", r, np.linalg.eigvalsh(C(r)).min() > -1e-12)
```

The output shows the minors $2, 3, 4$; the eigenvalues in 17.3 are $-0.236$ and $4.236$, and the form value is $-1$; the determinant in 17.10 is $-6$ with one negative eigenvalue; and in 17.13 only $r = 0.5$ fails the test.

---

## Coding Exercises

**17.C1.** The block builds the four tests as in Section 17.7. Every $\mathbf{G}'\mathbf{G} + 0.1\mathbf{I}$ is positive definite (Theorem 17.14 with a shift by $0.1\mathbf{I}$), and few symmetrized normal matrices are.

```python
import numpy as np

rng = np.random.default_rng(1)


def pivots(A):
    U = A.astype(float).copy()
    d = []
    for j in range(len(U)):
        if abs(U[j, j]) < 1e-12:
            return None
        d.append(U[j, j])
        for i in range(j + 1, len(U)):
            U[i, :] -= (U[i, j] / U[j, j]) * U[j, :]
    return np.array(d)


def four_tests(A):
    eig = np.linalg.eigvalsh(A).min() > 1e-12
    d = pivots(A)
    piv = d is not None and bool(np.all(d > 0))
    minors = all(np.linalg.det(A[:k, :k]) > 1e-12
                 for k in range(1, len(A) + 1))
    try:
        np.linalg.cholesky(A)
        chol = True
    except np.linalg.LinAlgError:
        chol = False
    return eig, piv, minors, chol


counts = {"symmetrized": 0, "gram": 0}
disagree = 0
for kind in counts:
    for _ in range(2000):
        G = rng.standard_normal((4, 4))
        if kind == "symmetrized":
            A = (G + G.T) / 2
        else:
            A = G.T @ G + 0.1 * np.eye(4)
        res = four_tests(A)
        counts[kind] += res[0]
        disagree += len(set(res)) > 1
print(counts, "disagreements:", disagree)
```

Output: `{'symmetrized': 6, 'gram': 2000} disagreements: 0`. Six of the 2000 symmetrized matrices are positive definite, all 2000 Gram matrices are, and the four tests agree every time.

**17.C2.** The Rayleigh quotients of random vectors stay inside $[\lambda_{\min}, \lambda_{\max}]$ and come close to both ends. The iteration $\mathbf{x} \leftarrow \mathbf{A}\mathbf{x}/\lVert\mathbf{A}\mathbf{x}\rVert$ multiplies the weight $c_i$ of each eigenvector by $\lambda_i$ at every step, so the weights of the largest eigenvalue dominate and the quotient rises to $\lambda_{\max}$.

```python
import numpy as np

rng = np.random.default_rng(2)
G = rng.standard_normal((6, 6))
A = G.T @ G + 0.1 * np.eye(6)
w = np.linalg.eigvalsh(A)
V = rng.standard_normal((6, 50000))
r = np.einsum("ij,ij->j", V, A @ V) / np.einsum("ij,ij->j", V, V)
print("lambda range:", w[0], w[-1])
print("Rayleigh range:", r.min(), r.max())
x = rng.standard_normal(6)
for step in range(1, 31):
    x = A @ x
    x /= np.linalg.norm(x)
    if step in (1, 5, 10, 30):
        print(step, x @ A @ x)
```

Output: the eigenvalues range over $[0.1997, 15.2467]$ and the random quotients over $[0.2541, 15.0972]$, inside and near the ends. The iteration prints $11.82$, $14.87$, $15.23$, and $15.2467$ at steps 1, 5, 10, and 30.

**17.C3.** If $\hat{\boldsymbol{\Sigma}} = \mathbf{L}\mathbf{L}'$ and $\mathbf{u} = \mathbf{x}_i - \bar{\mathbf{x}}$, then $\mathbf{u}'\hat{\boldsymbol{\Sigma}}^{-1}\mathbf{u} = \mathbf{u}'(\mathbf{L}')^{-1}\mathbf{L}^{-1}\mathbf{u} = (\mathbf{L}^{-1}\mathbf{u})'(\mathbf{L}^{-1}\mathbf{u}) = \lVert\mathbf{L}^{-1}\mathbf{u}\rVert^2$. So the distance is the ordinary length of the whitened vector $\mathbf{L}^{-1}\mathbf{u}$, which `np.linalg.solve` finds without forming an inverse.

```python
import numpy as np

rng = np.random.default_rng(3)
T = np.array([[2.0, 0.0, 0.0], [1.0, 1.5, 0.0], [0.5, -1.0, 1.0]])
X = rng.standard_normal((300, 3)) @ T.T
S = np.cov(X, rowvar=False)
L = np.linalg.cholesky(S)
U = X - X.mean(axis=0)
d1 = np.sqrt(np.einsum("ij,jk,ik->i", U, np.linalg.inv(S), U))
d2 = np.linalg.norm(np.linalg.solve(L, U.T), axis=0)
print("largest difference:", np.abs(d1 - d2).max())
print("first three distances:", d1[:3])
```

Output: the largest difference is about $1.3 \times 10^{-15}$, and the first three distances are $3.31$, $0.82$, and $2.17$.
