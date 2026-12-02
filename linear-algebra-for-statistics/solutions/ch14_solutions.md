# Solutions to Chapter 14

Worked solutions to the exercises of Chapter 14, in the same order as the exercises. Try each exercise before you read its solution.

## Math Exercises

### Warm-Up

**14.1.** The first determinant is $3\cdot 5 - (-1)\cdot 2 = 15 + 2 = 17$. The second is $2\cdot 3 - 6\cdot 1 = 0$: the second column $(6, 3)'$ is 3 times the first column $(2, 1)'$, so the columns are dependent and the matrix is singular. The parallelogram with sides $(4, 1)'$ and $(-2, 3)'$ has area $\lvert 4\cdot 3 - (-2)\cdot 1\rvert = 14$, and the triangle with the same two sides from the origin has half the area, $7$.

**14.2.** Subtract 2 times row 1 from row 2 and 3 times row 1 from row 3:

$$
\begin{bmatrix} 1 & 3 & 2 \\ 2 & 6 & 9 \\ 3 & 8 & 7 \end{bmatrix}
\to \begin{bmatrix} 1 & 3 & 2 \\ 0 & 0 & 5 \\ 0 & -1 & 1 \end{bmatrix}
\to \begin{bmatrix} 1 & 3 & 2 \\ 0 & -1 & 1 \\ 0 & 0 & 5 \end{bmatrix}
$$

where the second step swaps rows 2 and 3. There is $s = 1$ swap and the pivots are $1, -1, 5$, so $\det = (-1)^1\cdot 1\cdot(-1)\cdot 5 = 5$.

**14.3.** By the product rule $\det(\mathbf{A}\mathbf{B}) = (-2)(5) = -10$. Scaling all three rows by 3 gives $\det(3\mathbf{A}) = 3^3(-2) = -54$, and $\det(-\mathbf{A}) = (-1)^3(-2) = 2$. Next, $\det(\mathbf{A}^{-1}\mathbf{B}) = \det(\mathbf{B})/\det(\mathbf{A}) = 5/(-2) = -2.5$, and $\det(\mathbf{A}^2\mathbf{B}^{-1}) = (-2)^2/5 = 0.8$.

**14.4.** The cofactors, with $c_{ij} = (-1)^{i+j}\det(\mathbf{A}^{(ij)})$:

$$
\begin{aligned}
c_{11} &= +(3\cdot 0 - 1\cdot 1) = -1, & c_{12} &= -(0\cdot 0 - 1\cdot 1) = 1, & c_{13} &= +(0\cdot 1 - 3\cdot 1) = -3, \\
c_{21} &= -(0\cdot 0 - 2\cdot 1) = 2, & c_{22} &= +(1\cdot 0 - 2\cdot 1) = -2, & c_{23} &= -(1\cdot 1 - 0\cdot 1) = -1, \\
c_{31} &= +(0\cdot 1 - 2\cdot 3) = -6, & c_{32} &= -(1\cdot 1 - 2\cdot 0) = -1, & c_{33} &= +(1\cdot 3 - 0\cdot 0) = 3
\end{aligned}
$$

Along column 1, $\det(\mathbf{A}) = 1(-1) + 0(2) + 1(-6) = -7$. The adjugate is the transpose of the cofactor matrix, and the inverse is the adjugate divided by $-7$:

$$
\operatorname{adj}(\mathbf{A}) = \begin{bmatrix} -1 & 2 & -6 \\ 1 & -2 & -1 \\ -3 & -1 & 3 \end{bmatrix}, \qquad
\mathbf{A}^{-1} = \tfrac17\begin{bmatrix} 1 & -2 & 6 \\ -1 & 2 & 1 \\ 3 & 1 & -3 \end{bmatrix}
$$

As a check, row 1 of $\mathbf{A}$ times column 1 of $\mathbf{A}^{-1}$ gives $\tfrac17(1 + 0 + 6) = 1$ and times column 2 gives $\tfrac17(-2 + 0 + 2) = 0$.

**14.5.** The coefficient matrix has $\det = 3(-1) - 2\cdot 1 = -5$. Replacing column 1 by $(7, 1)'$ gives $\det\begin{bmatrix} 7 & 2 \\ 1 & -1 \end{bmatrix} = -7 - 2 = -9$, so $x = -9/-5 = 9/5$. Replacing column 2 gives $\det\begin{bmatrix} 3 & 7 \\ 1 & 1 \end{bmatrix} = 3 - 7 = -4$, so $y = 4/5$. Check: $3\cdot\tfrac95 + 2\cdot\tfrac45 = \tfrac{27 + 8}{5} = 7$ and $\tfrac95 - \tfrac45 = 1$.

### Core

**14.6.** From $\mathbf{Q}'\mathbf{Q} = \mathbf{I}$ and the product and transpose rules, $1 = \det(\mathbf{Q}')\det(\mathbf{Q}) = \det(\mathbf{Q})^2$, so $\det(\mathbf{Q}) = \pm 1$. The rotation $\begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix}$ has determinant $0 + 1 = 1$, and the reflection $\begin{bmatrix} 1 & 0 \\ 0 & -1 \end{bmatrix}$ has determinant $-1$. Both satisfy $\mathbf{Q}'\mathbf{Q} = \mathbf{I}$.

**14.7.** Suppose $\mathbf{A}' = -\mathbf{A}$ and $\mathbf{A}$ is $n \times n$. By the transpose rule and the scalar rule, $\det(\mathbf{A}) = \det(\mathbf{A}') = \det(-\mathbf{A}) = (-1)^n\det(\mathbf{A})$. If $n$ is odd, this says $\det(\mathbf{A}) = -\det(\mathbf{A})$, so $\det(\mathbf{A}) = 0$. For even $n$ no conclusion follows, and the claim fails: $\begin{bmatrix} 0 & 1 \\ -1 & 0 \end{bmatrix}$ is skew-symmetric with determinant $0 + 1 = 1$.

**14.8.** (a) False. For $\mathbf{A} = \mathbf{B} = \mathbf{I}_2$, $\det(\mathbf{A} + \mathbf{B}) = \det(2\mathbf{I}) = 4$ but $\det(\mathbf{A}) + \det(\mathbf{B}) = 2$. (b) True. By the product rule, $\det(\mathbf{A}\mathbf{B}) = \det(\mathbf{A})\det(\mathbf{B}) = \det(\mathbf{B})\det(\mathbf{A}) = \det(\mathbf{B}\mathbf{A})$, because these are real numbers, even though $\mathbf{A}\mathbf{B} \ne \mathbf{B}\mathbf{A}$ in general. (c) True. The cofactors of an integer matrix are integers, so $\operatorname{adj}(\mathbf{A})$ is an integer matrix, and $\mathbf{A}^{-1} = \operatorname{adj}(\mathbf{A})/(\pm 1)$. (d) False. $\mathbf{A} = \begin{bmatrix} 1 & 1 \\ 0 & 0 \end{bmatrix}$ has $\det(\mathbf{A}) = 0$. Row 2 is a combination of row 1 (zero times it), but row 1 is not a combination of row 2. What is true is that some row is a combination of the others (Theorem 14.5).

**14.9.** The blocks are $\mathbf{A}_{11} = \begin{bmatrix} 1 & 2 \\ 0 & 1 \end{bmatrix}$, $\mathbf{A}_{12} = \mathbf{I}$, $\mathbf{A}_{21} = \begin{bmatrix} 2 & 1 \\ 0 & 2 \end{bmatrix}$, $\mathbf{A}_{22} = \begin{bmatrix} 3 & 1 \\ 1 & 4 \end{bmatrix}$. We have $\det(\mathbf{A}_{11}) = 1$ and $\mathbf{A}_{11}^{-1} = \begin{bmatrix} 1 & -2 \\ 0 & 1 \end{bmatrix}$. Then

$$
\mathbf{A}_{21}\mathbf{A}_{11}^{-1}\mathbf{A}_{12} = \begin{bmatrix} 2 & 1 \\ 0 & 2 \end{bmatrix}\begin{bmatrix} 1 & -2 \\ 0 & 1 \end{bmatrix} = \begin{bmatrix} 2 & -3 \\ 0 & 2 \end{bmatrix}, \qquad
\mathbf{A}/\mathbf{A}_{11} = \begin{bmatrix} 3 & 1 \\ 1 & 4 \end{bmatrix} - \begin{bmatrix} 2 & -3 \\ 0 & 2 \end{bmatrix} = \begin{bmatrix} 1 & 4 \\ 1 & 2 \end{bmatrix}
$$

with determinant $2 - 4 = -2$. By Theorem 14.15, $\det(\mathbf{A}) = 1\cdot(-2) = -2$.

**14.10.** Row 3 equals row 1 plus row 2, so any submatrix that contains all three rows has dependent rows and determinant 0. Every minor of order 3 uses all three rows, so all four of them vanish. The minor on rows 1, 2 and columns 1, 2 is $1\cdot 1 - 1\cdot 2 = -1 \ne 0$. By Theorem 14.19 the rank is 2.

**14.11.** The correlation is $r = 3/\sqrt{4\cdot 9} = 3/6 = 0.5$. The generalized variance is $4\cdot 9 - 3^2 = 27$, and $s_x^2s_y^2(1 - r^2) = 36\cdot 0.75 = 27$. With the first measurement in units ten times larger, $\mathbf{T} = \operatorname{diag}(10, 1)$ and the new matrix $\begin{bmatrix} 400 & 30 \\ 30 & 9 \end{bmatrix}$ has determinant $3600 - 900 = 2700 = 10^2\cdot 27$. For the pair $x$ and $y - 2x$, the variance of $y - 2x$ is $9 - 4\cdot 3 + 4\cdot 4 = 13$ and the covariance with $x$ is $3 - 2\cdot 4 = -5$, so the determinant is $4\cdot 13 - 25 = 27$, unchanged, as the shear $\begin{bmatrix} 1 & 0 \\ -2 & 1 \end{bmatrix}$ has determinant 1.

### Stretch

**14.12.** Let $\mathbf{M} = \begin{bmatrix} 1 & -\mathbf{v}' \\ \mathbf{u} & \mathbf{I}_n \end{bmatrix}$. Using the block $\mathbf{M}_{11} = [1]$ in Theorem 14.15, the Schur complement is $\mathbf{I} - \mathbf{u}\cdot 1\cdot(-\mathbf{v}') = \mathbf{I} + \mathbf{u}\mathbf{v}'$, so $\det(\mathbf{M}) = 1\cdot\det(\mathbf{I} + \mathbf{u}\mathbf{v}')$. Using the block $\mathbf{M}_{22} = \mathbf{I}$ and the second form of the theorem, $\det(\mathbf{M}) = \det(\mathbf{I})\det(1 - (-\mathbf{v}')\mathbf{I}^{-1}\mathbf{u}) = 1 + \mathbf{v}'\mathbf{u}$. Equating the two gives $\det(\mathbf{I} + \mathbf{u}\mathbf{v}') = 1 + \mathbf{v}'\mathbf{u}$. For invertible $\mathbf{A}$, write $\mathbf{A} + \mathbf{u}\mathbf{v}' = \mathbf{A}(\mathbf{I} + (\mathbf{A}^{-1}\mathbf{u})\mathbf{v}')$, so by the product rule and the first result with $\mathbf{u}$ replaced by $\mathbf{A}^{-1}\mathbf{u}$, $\det(\mathbf{A} + \mathbf{u}\mathbf{v}') = \det(\mathbf{A})(1 + \mathbf{v}'\mathbf{A}^{-1}\mathbf{u})$.

**14.13.** Subtract row 1 from rows 2 and 3 (no change), then factor $x_2 - x_1$ from row 2 and $x_3 - x_1$ from row 3, using $x_i^2 - x_1^2 = (x_i - x_1)(x_i + x_1)$:

$$
\begin{aligned}
\det\begin{bmatrix} 1 & x_1 & x_1^2 \\ 1 & x_2 & x_2^2 \\ 1 & x_3 & x_3^2 \end{bmatrix}
&= \det\begin{bmatrix} 1 & x_1 & x_1^2 \\ 0 & x_2 - x_1 & x_2^2 - x_1^2 \\ 0 & x_3 - x_1 & x_3^2 - x_1^2 \end{bmatrix} \\
&= (x_2 - x_1)(x_3 - x_1)\det\begin{bmatrix} 1 & x_1 & x_1^2 \\ 0 & 1 & x_2 + x_1 \\ 0 & 1 & x_3 + x_1 \end{bmatrix} \\
&= (x_2 - x_1)(x_3 - x_1)\bigl[(x_3 + x_1) - (x_2 + x_1)\bigr] = (x_2 - x_1)(x_3 - x_1)(x_3 - x_2)
\end{aligned}
$$

where the last determinant is expanded along column 1. The design matrix with columns $\mathbf{1}$, $\mathbf{x}$, $\mathbf{x}^2$ for three observations is therefore invertible exactly when the three $x$ values are distinct. Then a quadratic fits the three points exactly, and the coefficients are unique. If two $x$ values coincide, the determinant is 0, the columns are dependent, and the coefficients are not determined.

**14.14.** For $\mathbf{A} = [\mathbf{a}_1 \;\; \mathbf{a}_2]$, $\mathbf{A}'\mathbf{A} = \begin{bmatrix} \mathbf{a}_1'\mathbf{a}_1 & \mathbf{a}_1'\mathbf{a}_2 \\ \mathbf{a}_2'\mathbf{a}_1 & \mathbf{a}_2'\mathbf{a}_2 \end{bmatrix}$, so $\det(\mathbf{A}'\mathbf{A}) = \lVert\mathbf{a}_1\rVert^2\lVert\mathbf{a}_2\rVert^2 - (\mathbf{a}_1'\mathbf{a}_2)^2 \le \lVert\mathbf{a}_1\rVert^2\lVert\mathbf{a}_2\rVert^2$. Equality holds exactly when $\mathbf{a}_1'\mathbf{a}_2 = 0$, that is, when the columns are orthogonal (which includes the case of a zero column). For data, let $\mathbf{A}$ hold the centered columns $\mathbf{x}_c$ and $\mathbf{y}_c$. Then $\hat{\boldsymbol{\Sigma}} = \mathbf{A}'\mathbf{A}/(n-1)$, so $\det(\hat{\boldsymbol{\Sigma}}) = \det(\mathbf{A}'\mathbf{A})/(n-1)^2 \le \lVert\mathbf{x}_c\rVert^2\lVert\mathbf{y}_c\rVert^2/(n-1)^2 = s_x^2s_y^2$, with equality exactly when $s_{xy} = 0$.

**14.15.** Directly, $\mathbf{A}\mathbf{A}' = \begin{bmatrix} 5 & 2 \\ 2 & 10 \end{bmatrix}$ with determinant $50 - 4 = 46$. The three $2 \times 2$ minors of $\mathbf{A}$ use columns $\{1, 2\}$, $\{1, 3\}$, $\{2, 3\}$ and equal $1\cdot 1 - 2\cdot 0 = 1$, $1\cdot 3 - 0\cdot 0 = 3$, and $2\cdot 3 - 0\cdot 1 = 6$. Their squares sum to $1 + 9 + 36 = 46$, as the Cauchy-Binet formula with $\mathbf{B} = \mathbf{A}'$ predicts.

## Coding Exercises

The code for 14.C1 to 14.C3 runs as one script.

**14.C1.** The function builds the cofactor matrix with `np.delete` and transposes it.

```python
import time
import numpy as np

np.set_printoptions(precision=3, suppress=True)
det = np.linalg.det


def adjugate(A):
    n = A.shape[0]
    C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            minor = np.delete(np.delete(A, i, axis=0), j, axis=1)
            C[i, j] = (-1) ** (i + j) * det(minor)
    return C.T


rng = np.random.default_rng(21)
A = rng.normal(size=(5, 5))
B = rng.normal(size=(5, 5))
print("adjugate:", np.allclose(A @ adjugate(A), det(A) * np.eye(5)))
print("inverse:", np.allclose(np.linalg.inv(A), adjugate(A) / det(A)))
print("product:", np.isclose(det(A @ B), det(A) * det(B)))
print("swap:", np.isclose(det(A[[1, 0, 2, 3, 4]]), -det(A)))
print("sum:", det(A + B), det(A) + det(B))
```

Expected output: four lines ending in `True`, then `sum: 2.733 2.023`. The determinant of the sum differs from the sum of the determinants, so the determinant is not additive.

**14.C2.** Cramer's rule replaces one column at a time and needs $n + 1$ determinants.

```python
def cramer(A, b):
    x = np.zeros(len(b))
    for j in range(len(b)):
        Aj = A.copy()
        Aj[:, j] = b
        x[j] = det(Aj) / det(A)
    return x


rng = np.random.default_rng(22)
for n in (3, 5, 8):
    A = rng.normal(size=(n, n))
    b = rng.normal(size=n)
    t0 = time.perf_counter()
    xc = cramer(A, b)
    t1 = time.perf_counter()
    xs = np.linalg.solve(A, b)
    t2 = time.perf_counter()
    print(n, np.max(np.abs(xc - xs)), f"{t1 - t0:.1e}", f"{t2 - t1:.1e}")

n = 8
idx = np.arange(1, n + 1)
H = 1.0 / (idx[:, None] + idx[None, :] - 1)
bH = H @ np.ones(n)
err_c = np.max(np.abs(cramer(H, bH) - 1))
err_s = np.max(np.abs(np.linalg.solve(H, bH) - 1))
print(err_c, err_s)
print(det(H), np.linalg.cond(H))
```

On random systems the two answers agree to about $10^{-15}$ and Cramer's rule is several times slower already at $n = 8$ (the times vary by machine, and the gap grows with $n$). For the Hilbert matrix the determinant is about $2.7\times 10^{-33}$ and the condition number about $1.5\times 10^{10}$. Both methods lose about nine digits, with errors near $10^{-7}$ from the exact answer of ones: the near singularity of the matrix causes the loss, whichever method is used.

**14.C3.** The factor $\mathbf{L}$ from `np.linalg.cholesky` satisfies $\mathbf{L}\mathbf{L}' = \boldsymbol{\Sigma}$, so the rows of `Z @ L.T` have covariance $\boldsymbol{\Sigma}$.

```python
S = np.array([[4.0, 3.0], [3.0, 9.0]])
rng = np.random.default_rng(23)
L = np.linalg.cholesky(S)
X = rng.normal(size=(2000, 2)) @ L.T


def genvar(X):
    return det(np.cov(X, rowvar=False))


g0 = genvar(X)
X2 = X.copy()
X2[:, 0] *= 10
X3 = X.copy()
X3[:, 1] = X[:, 1] - 2 * X[:, 0]
print(det(S), g0)
print(genvar(X2) / g0, genvar(X3) / g0)
```

Expected output: `27.0 26.811...` for the true and sample generalized variances, then a ratio of $100.0$ for the change of units and $1.0$ for the shear. The ratios are exact up to rounding because $\operatorname{diag}(10, 1)$ has determinant 10, squared to give 100, and the shear has determinant 1.
