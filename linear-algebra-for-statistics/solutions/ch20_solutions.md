# Solutions to Chapter 20

Worked solutions to the exercises of Chapter 20, in the same order as the exercises. Try each exercise before you read its solution.

## Math Exercises

### Warm-Up

**20.1.** Here $\mathbf{A} \otimes \mathbf{B} = \begin{bmatrix} 1\cdot\mathbf{B} & -1\cdot\mathbf{B} \\ 2\mathbf{B} & 0\cdot\mathbf{B} \end{bmatrix}$ and $\mathbf{B} \otimes \mathbf{A} = \begin{bmatrix} 2\mathbf{A} & 1\mathbf{A} & 0\mathbf{A} \end{bmatrix}$, so

$$
\mathbf{A} \otimes \mathbf{B} = \begin{bmatrix} 2 & 1 & 0 & -2 & -1 & 0 \\ 4 & 2 & 0 & 0 & 0 & 0 \end{bmatrix},
\qquad
\mathbf{B} \otimes \mathbf{A} = \begin{bmatrix} 2 & -2 & 1 & -1 & 0 & 0 \\ 4 & 0 & 2 & 0 & 0 & 0 \end{bmatrix}
$$

Both are $2 \times 6$ (sizes $2\cdot 1$ by $2 \cdot 3$). They contain the same entries in different positions.

**20.2.** We have $\mathbf{A} \otimes \mathbf{B} = \begin{bmatrix} \mathbf{B} & \mathbf{B} \\ \mathbf{O} & \mathbf{B} \end{bmatrix} = \begin{bmatrix} 2 & 0 & 2 & 0 \\ 1 & 1 & 1 & 1 \\ 0 & 0 & 2 & 0 \\ 0 & 0 & 1 & 1 \end{bmatrix}$. Multiplying this matrix by itself row by row gives rows $(4, 0, 8, 0)$, $(3, 1, 6, 2)$, $(0, 0, 4, 0)$, $(0, 0, 3, 1)$. For example, row 2 times column 3 is $1\cdot2 + 1\cdot1 + 1\cdot2 + 1\cdot1 = 6$. On the other side, $\mathbf{A}^2 = \begin{bmatrix} 1 & 2 \\ 0 & 1 \end{bmatrix}$ and $\mathbf{B}^2 = \begin{bmatrix} 4 & 0 \\ 3 & 1 \end{bmatrix}$, so

$$
\mathbf{A}^2 \otimes \mathbf{B}^2 = \begin{bmatrix} \mathbf{B}^2 & 2\mathbf{B}^2 \\ \mathbf{O} & \mathbf{B}^2 \end{bmatrix}
= \begin{bmatrix} 4 & 0 & 8 & 0 \\ 3 & 1 & 6 & 2 \\ 0 & 0 & 4 & 0 \\ 0 & 0 & 3 & 1 \end{bmatrix}
$$

which agrees, as the mixed-product rule says.

**20.3.** The matrix $\mathbf{A}$ is lower triangular with eigenvalues $2, 3$. The matrix $\mathbf{B}$ has trace 2 and determinant 0, so its eigenvalues are $0, 2$. The eigenvalues of $\mathbf{A} \otimes \mathbf{B}$ are the products $2\cdot0, 2\cdot2, 3\cdot0, 3\cdot2$, that is, $0, 4, 0, 6$. The trace is $10 = \operatorname{tr}(\mathbf{A})\operatorname{tr}(\mathbf{B}) = 5\cdot2$. The determinant is $0$, and $\det(\mathbf{A})^2\det(\mathbf{B})^2 = 36\cdot 0 = 0$. The rank is $\operatorname{rank}(\mathbf{A})\operatorname{rank}(\mathbf{B}) = 2\cdot 1 = 2$, consistent with two nonzero eigenvalues.

**20.4.** The columns of $\mathbf{A}$ are $(1,2,3)'$ and $(4,5,6)'$, so $\operatorname{vec}(\mathbf{A}) = (1, 2, 3, 4, 5, 6)'$. Since $\mathbf{A}' = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix}$ has columns $(1,4)'$, $(2,5)'$, $(3,6)'$, $\operatorname{vec}(\mathbf{A}') = (1, 4, 2, 5, 3, 6)'$. With $m = 3$, $n = 2$, position $(j-1)3 + i$ moves to $(i-1)2 + j$:

| Position | 1 | 2 | 3 | 4 | 5 | 6 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Moves to | 1 | 3 | 5 | 2 | 4 | 6 |

Positions 1 and 6 are fixed.

**20.5.** Directly, $\mathbf{A}\mathbf{X} = \begin{bmatrix} 2 & 1 \\ 2 & 4 \end{bmatrix}$ and $\mathbf{A}\mathbf{X}\mathbf{B} = \begin{bmatrix} 2 & 5 \\ 2 & 8 \end{bmatrix}$, so the vec is $(2, 2, 5, 8)'$. With the identity, $\mathbf{B}' = \begin{bmatrix} 1 & 0 \\ 2 & 1 \end{bmatrix}$ gives $\mathbf{B}' \otimes \mathbf{A} = \begin{bmatrix} \mathbf{A} & \mathbf{O} \\ 2\mathbf{A} & \mathbf{A} \end{bmatrix}$, and $\operatorname{vec}(\mathbf{X}) = (2, 0, 1, 3)'$. The first block is $\mathbf{A}(2, 0)' = (2, 2)'$. The second is $2\mathbf{A}(2, 0)' + \mathbf{A}(1, 3)' = (4, 4)' + (1, 4)' = (5, 8)'$. The two answers agree.

**20.6.** The entrywise product is $\mathbf{A} \odot \mathbf{B} = \begin{bmatrix} 2 & -1 \\ -1 & 2 \end{bmatrix}$, with characteristic polynomial $(2 - \lambda)^2 - 1$, so the eigenvalues are $1$ and $3$. Now $\mathbf{A} \otimes \mathbf{B} = \begin{bmatrix} 2\mathbf{B} & \mathbf{B} \\ \mathbf{B} & 2\mathbf{B} \end{bmatrix}$ has rows $(2, -2, 1, -1)$, $(-2, 2, -1, 1)$, $(1, -1, 2, -2)$, $(-1, 1, -2, 2)$. Rows and columns 1 and 4 hold the entries $2, -1, -1, 2$, which form $\mathbf{A} \odot \mathbf{B}$.

### Core

**20.7.** The weights are $(1-s)(1-t)$, $s(1-t)$, $(1-s)t$, $st$, products of numbers in $[0, 1]$, so they are nonnegative. Their sum is $((1-s) + s)((1-t) + t) = 1$. With $w_{ab}$ the weight of corner $(a, b)$, we have $\sum w_{ab} = 1$, $\sum w_{ab}\,a = s(1-t) + st = s$, $\sum w_{ab}\,b = (1-s)t + st = t$, and $\sum w_{ab}\,ab = st$. Hence

$$
g = \sum w_{ab}(1 + 2a + 3b + 4ab) = 1 + 2s + 3t + 4st
$$

**20.8.** (a) The $(i, j)$ block of $\mathbf{A} \otimes \mathbf{B}$ is $a_{ij}\mathbf{B}$. It is zero for $i > j$ because $a_{ij} = 0$, and the diagonal blocks $a_{ii}\mathbf{B}$ are upper triangular. So the whole matrix is upper triangular. (b) By the transpose and mixed-product rules, $(\mathbf{Q}_1 \otimes \mathbf{Q}_2)'(\mathbf{Q}_1 \otimes \mathbf{Q}_2) = \mathbf{Q}_1'\mathbf{Q}_1 \otimes \mathbf{Q}_2'\mathbf{Q}_2 = \mathbf{I} \otimes \mathbf{I} = \mathbf{I}$, so the product is orthogonal. (c) By the transpose rule $\mathbf{A} \otimes \mathbf{B}$ is symmetric. By Theorem 20.7 its eigenvalues are products of positive eigenvalues, hence positive, and a symmetric matrix with positive eigenvalues is positive definite (Chapter 17).

**20.9.** The matrix $\mathbf{I}_n \otimes \mathbf{B}$ is block diagonal with $n$ copies of $\mathbf{B}$, so its determinant is $\det(\mathbf{B})^n$. For the other factor, Theorem 20.13 Part 4 with $\mathbf{A}$ of size $n \times n$ and the second matrix $\mathbf{I}_p$ gives $\mathbf{I}_p \otimes \mathbf{A} = \mathbf{K}_{pn}(\mathbf{A} \otimes \mathbf{I}_p)\mathbf{K}_{np}$. Since $\mathbf{K}_{np} = \mathbf{K}_{pn}^{-1}$, the two outer factors have determinants that cancel in the product rule, so $\det(\mathbf{A} \otimes \mathbf{I}_p) = \det(\mathbf{I}_p \otimes \mathbf{A}) = \det(\mathbf{A})^p$ (block diagonal with $p$ copies of $\mathbf{A}$). The product rule applied to $(\mathbf{A} \otimes \mathbf{I}_p)(\mathbf{I}_n \otimes \mathbf{B})$ gives $\det(\mathbf{A} \otimes \mathbf{B}) = \det(\mathbf{A})^p\det(\mathbf{B})^n$.

**20.10.** (a) For a $1 \times n$ matrix $\mathbf{A} = \mathbf{a}'$, $\operatorname{vec}(\mathbf{A}) = \mathbf{a} = \operatorname{vec}(\mathbf{A}')$ (a single row, read as a column, has the same entries in the same order). So $\mathbf{K}_{1n}\mathbf{z} = \mathbf{z}$ for every $\mathbf{z} \in \mathbb{R}^n$, and $\mathbf{K}_{1n} = \mathbf{I}_n$. By Theorem 20.13 Part 2, $\mathbf{K}_{n1} = \mathbf{K}_{1n}' = \mathbf{I}_n$. (b) $\operatorname{vec}(\mathbf{A})'\operatorname{vec}(\mathbf{B}) = \sum_{i,j}a_{ij}b_{ij}$, and $(\mathbf{A}'\mathbf{B})_{jj} = \sum_i a_{ij}b_{ij}$, so the trace $\sum_j(\mathbf{A}'\mathbf{B})_{jj}$ is the same sum. (c) By (b) with $\mathbf{X}$ and $\mathbf{A}\mathbf{X}\mathbf{B}$ in the two roles, $\operatorname{tr}(\mathbf{X}'\mathbf{A}\mathbf{X}\mathbf{B}) = \operatorname{vec}(\mathbf{X})'\operatorname{vec}(\mathbf{A}\mathbf{X}\mathbf{B})$, and Theorem 20.11 replaces the last factor by $(\mathbf{B}' \otimes \mathbf{A})\operatorname{vec}(\mathbf{X})$.

**20.11.** The matrix $\mathbf{A}$ has eigenvalues $3$ (eigenvector $(1,1)'$) and $1$ (eigenvector $(1,-1)'$), so $\mathbf{V}_1 = \tfrac{1}{\sqrt2}\begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}$ is symmetric and orthogonal and $\boldsymbol{\Lambda}_1 = \operatorname{diag}(3, 1)$. The matrix $\mathbf{B}$ is already diagonal, so $\mathbf{V}_2 = \mathbf{I}$ and $\boldsymbol{\Lambda}_2 = \operatorname{diag}(1, 2)$. Then

$$
\tilde{\mathbf{C}} = \mathbf{V}_1'\mathbf{C} = \frac{1}{\sqrt2}\begin{bmatrix} 1 + 3 & 2 + 4 \\ 1 - 3 & 2 - 4 \end{bmatrix} = \frac{1}{\sqrt2}\begin{bmatrix} 4 & 6 \\ -2 & -2 \end{bmatrix}
$$

Dividing entry $(i, j)$ by $\lambda_i + \mu_j$, where the sums are $3+1 = 4$, $3 + 2 = 5$, $1 + 1 = 2$, $1 + 2 = 3$:

$$
\tilde{\mathbf{X}} = \frac{1}{\sqrt2}\begin{bmatrix} 4/4 & 6/5 \\ -2/2 & -2/3 \end{bmatrix} = \frac{1}{\sqrt2}\begin{bmatrix} 1 & 6/5 \\ -1 & -2/3 \end{bmatrix}
$$

and $\mathbf{X} = \mathbf{V}_1\tilde{\mathbf{X}}\mathbf{V}_2^{-1} = \mathbf{V}_1\tilde{\mathbf{X}}$ is

$$
\mathbf{X} = \frac12\begin{bmatrix} 1 - 1 & 6/5 - 2/3 \\ 1 + 1 & 6/5 + 2/3 \end{bmatrix} = \begin{bmatrix} 0 & 4/15 \\ 1 & 14/15 \end{bmatrix}
$$

Check: $\mathbf{A}\mathbf{X} = \begin{bmatrix} 1 & 22/15 \\ 2 & 32/15 \end{bmatrix}$ and $\mathbf{X}\mathbf{B} = \begin{bmatrix} 0 & 8/15 \\ 1 & 28/15 \end{bmatrix}$, whose sum is $\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} = \mathbf{C}$.

**20.12.** (a) The eigenvalues of $\mathbf{A}$ are $1, 2$ and those of $\mathbf{B}' = \mathbf{B}$ are $-1, 4$. By Theorem 20.15 the Kronecker sum has eigenvalues $1 + (-1) = 0$, $1 + 4 = 5$, $2 + (-1) = 1$, $2 + 4 = 6$. (b) One eigenvalue is 0, so the Kronecker sum is singular, and the vec form of the equation has either no solution or infinitely many, depending on $\mathbf{C}$. (c) All matrices are diagonal, so entry $(i, j)$ of the equation reads $(\lambda_i + \mu_j)x_{ij} = c_{ij}$, that is, $0\cdot x_{11} = c_{11}$, $5x_{12} = c_{12}$, $1\cdot x_{21} = c_{21}$, $6x_{22} = c_{22}$. A solution exists exactly when $c_{11} = 0$. Then $x_{12} = c_{12}/5$, $x_{21} = c_{21}$, $x_{22} = c_{22}/6$, and $x_{11}$ is arbitrary, so the solution set is a line in the space of matrices.

### Stretch

**20.13.** The sum of squares of the entries of $\mathbf{A}\mathbf{X}\mathbf{B} - \mathbf{C}$ is $\lVert(\mathbf{B}' \otimes \mathbf{A})\operatorname{vec}(\mathbf{X}) - \operatorname{vec}(\mathbf{C})\rVert^2$ by Theorem 20.11, an ordinary least squares problem with matrix $\mathbf{M} = \mathbf{B}' \otimes \mathbf{A}$ of size $qm \times pn$. By the rank rule, $\operatorname{rank}(\mathbf{M}) = \operatorname{rank}(\mathbf{B})\operatorname{rank}(\mathbf{A}) = pn$, so $\mathbf{M}$ has independent columns and the minimizer is unique and solves the normal equations. Now $\mathbf{M}'\mathbf{M} = (\mathbf{B} \otimes \mathbf{A}')(\mathbf{B}' \otimes \mathbf{A}) = \mathbf{B}\mathbf{B}' \otimes \mathbf{A}'\mathbf{A}$, which is invertible with inverse $(\mathbf{B}\mathbf{B}')^{-1} \otimes (\mathbf{A}'\mathbf{A})^{-1}$ (Theorem 20.5), and $\mathbf{M}'\operatorname{vec}(\mathbf{C}) = (\mathbf{B} \otimes \mathbf{A}')\operatorname{vec}(\mathbf{C}) = \operatorname{vec}(\mathbf{A}'\mathbf{C}\mathbf{B}')$ by the vec identity (since $\mathbf{B} = (\mathbf{B}')'$). Hence

$$
\operatorname{vec}(\hat{\mathbf{X}}) = \bigl((\mathbf{B}\mathbf{B}')^{-1} \otimes (\mathbf{A}'\mathbf{A})^{-1}\bigr)\operatorname{vec}(\mathbf{A}'\mathbf{C}\mathbf{B}') = \operatorname{vec}\bigl((\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'\mathbf{C}\mathbf{B}'(\mathbf{B}\mathbf{B}')^{-1}\bigr)
$$

where the last step is the vec identity with the symmetric matrix $(\mathbf{B}\mathbf{B}')^{-1}$ on the right.

**20.14.** By Theorem 20.15 the eigenvalues of $\mathbf{I} \otimes \mathbf{T}_n + \mathbf{T}_n \otimes \mathbf{I}$ are $\lambda_k + \lambda_l$ with $\lambda_k = 4\sin^2(k\pi/(2n+2))$. The largest is $2\lambda_n$ and the smallest is $2\lambda_1$, so the ratio is $\lambda_n/\lambda_1$, the ratio for $\mathbf{T}_n$. Now $n\pi/(2n+2) = \pi/2 - \pi/(2n+2)$, so $\sin(n\pi/(2n+2)) = \cos(\pi/(2n+2))$, and

$$
\frac{\lambda_n}{\lambda_1} = \frac{\cos^2(\pi/(2n+2))}{\sin^2(\pi/(2n+2))} = \cot^2\!\left(\frac{\pi}{2n+2}\right)
$$

For small $x$, $\cot x = 1/\tan x \approx 1/x$, so the ratio is close to $(2n+2)^2/\pi^2 = (2(n+1)/\pi)^2$. Doubling the number of points per side roughly doubles $n+1$, which multiplies the square by about 4.

**20.15.** (a) The entry $(i, j)$ of $(\mathbf{q}\mathbf{q}') \odot (\mathbf{r}\mathbf{r}')$ is $q_iq_jr_ir_j = (q_ir_i)(q_jr_j)$, so $(\mathbf{q}\mathbf{q}') \odot (\mathbf{r}\mathbf{r}') = (\mathbf{q} \odot \mathbf{r})(\mathbf{q} \odot \mathbf{r})'$. The Hadamard product is linear in each argument, so expanding $\mathbf{A} \odot \mathbf{B}$ gives the stated double sum. Each term is a nonnegative multiple of $\mathbf{v}\mathbf{v}'$, which is nonnegative definite ($\mathbf{x}'\mathbf{v}\mathbf{v}'\mathbf{x} = (\mathbf{v}'\mathbf{x})^2 \ge 0$), and a sum of nonnegative definite matrices is nonnegative definite. (b) The matrix $\mathbf{A} - \alpha\mathbf{I}$ is symmetric with eigenvalues $\ge 0$, so it is nonnegative definite, and so is $\mathbf{B}$. By the theorem, $(\mathbf{A} - \alpha\mathbf{I}) \odot \mathbf{B} \succeq \mathbf{O}$, so $\mathbf{x}'(\mathbf{A} \odot \mathbf{B})\mathbf{x} \ge \alpha\,\mathbf{x}'(\mathbf{I} \odot \mathbf{B})\mathbf{x}$. Since $\mathbf{I} \odot \mathbf{B} = \operatorname{diag}(b_{11}, \dots, b_{nn})$, the right side is $\alpha\sum_i b_{ii}x_i^2 \ge \alpha(\min_i b_{ii})\lVert\mathbf{x}\rVert^2$, using $\alpha \ge 0$.

**20.16.** The vec form of the equation has the Kronecker sum of $\mathbf{A}$ and $\mathbf{A}'$, whose eigenvalues are $\lambda_i + \lambda_j$ (the matrices $\mathbf{A}$ and $\mathbf{A}'$ have the same eigenvalues). These are sums of positive reals, hence nonzero, so by Theorem 20.16 the solution exists and is unique. Transposing the equation gives $\mathbf{X}'\mathbf{A}' + \mathbf{A}\mathbf{X}' = \mathbf{C}' = \mathbf{C}$, so $\mathbf{X}'$ solves the same equation. By uniqueness, $\mathbf{X}' = \mathbf{X}$.

### Numerical check of the hand computations

```python
import numpy as np

np.set_printoptions(precision=4, suppress=True)

def vec(M):
    return M.reshape(-1, order="F")

A = np.array([[1, -1], [2, 0]])
B = np.array([[2, 1, 0]])
print(np.kron(A, B))
print(np.kron(B, A))

A = np.array([[1, 1], [0, 1]])
B = np.array([[2, 0], [1, 1]])
K = np.kron(A, B)
print(np.array_equal(K @ K, np.kron(A @ A, B @ B)))

A = np.array([[2, 0], [1, 3]])
B = np.array([[1, 1], [1, 1]])
K = np.kron(A, B)
print(np.sort(np.linalg.eigvals(K)))
print(np.trace(K), round(np.linalg.det(K), 6),
      np.linalg.matrix_rank(K))

M = np.array([[1, 4], [2, 5], [3, 6]])
print(vec(M), vec(M.T))

A = np.array([[1, 0], [1, 1]])
X = np.array([[2, 1], [0, 3]])
B = np.array([[1, 2], [0, 1]])
print(vec(A @ X @ B), np.kron(B.T, A) @ vec(X))

A = np.array([[2, 1], [1, 2]])
B = np.array([[1, -1], [-1, 1]])
print(A * B, np.linalg.eigvalsh(A * B))
print(np.kron(A, B)[np.ix_([0, 3], [0, 3])])

# 20.11
A = np.array([[2.0, 1.0], [1.0, 2.0]])
B = np.diag([1.0, 2.0])
C = np.array([[1.0, 2.0], [3.0, 4.0]])
lam, V = np.linalg.eigh(A)
lam, V = lam[::-1], V[:, ::-1]
Ct = V.T @ C
Xt = Ct / (lam[:, None] + np.array([1.0, 2.0])[None, :])
X = V @ Xt
print(X * 15)
print(np.allclose(A @ X + X @ B, C))

# 20.12: eigenvalues of the Kronecker sum
Ks = np.kron(np.eye(2), np.diag([1.0, 2.0]))
Ks = Ks + np.kron(np.diag([-1.0, 4.0]), np.eye(2))
print(np.sort(np.linalg.eigvals(Ks)))

# 20.13: matrix least squares against lstsq on the vec form
rng = np.random.default_rng(13)
A = rng.normal(size=(6, 3))
B = rng.normal(size=(2, 5))
C = rng.normal(size=(6, 5))
Xh = np.linalg.solve(A.T @ A, A.T @ C @ B.T) @ np.linalg.inv(B @ B.T)
v = np.linalg.lstsq(np.kron(B.T, A), vec(C), rcond=None)[0]
print(np.allclose(vec(Xh), v))

# 20.14: ratio of eigenvalues
for n in (3, 7, 15):
    T = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    w = np.linalg.eigvalsh(T)
    big = np.kron(np.eye(n), T) + np.kron(T, np.eye(n))
    wb = np.linalg.eigvalsh(big)
    cot2 = 1 / np.tan(np.pi / (2 * n + 2)) ** 2
    print(n, w[-1] / w[0], wb[-1] / wb[0], cot2)

# 20.15(b)
M1 = rng.normal(size=(5, 5))
M2 = rng.normal(size=(5, 5))
A = M1 @ M1.T
B = M2 @ M2.T
alpha = np.linalg.eigvalsh(A).min()
gap = np.linalg.eigvalsh(A * B).min() - alpha * np.diag(B).min()
print(gap >= 0)

# 20.16
A = np.array([[2.0, 1.0], [0.0, 3.0]])
C = np.array([[1.0, 2.0], [2.0, 5.0]])
S = np.kron(np.eye(2), A) + np.kron(A, np.eye(2))
X = np.linalg.solve(S, vec(C)).reshape(2, 2, order="F")
print(X, np.allclose(X, X.T))
```

The printed matrices match the hand answers: $\mathbf{A} \otimes \mathbf{B}$ and $\mathbf{B} \otimes \mathbf{A}$ of Exercise 20.1, the eigenvalues $0, 0, 4, 6$ with trace 10, determinant 0 and rank 2 of Exercise 20.3, the two vec vectors of Exercise 20.4, the equal vectors $(2, 2, 5, 8)'$ of Exercise 20.5, and the eigenvalues $1, 3$ and the submatrix of Exercise 20.6. The matrix printed as $15\mathbf{X}$ is $\begin{bmatrix} 0 & 4 \\ 15 & 14 \end{bmatrix}$, as in Exercise 20.11, and the Kronecker sum of Exercise 20.12 has eigenvalues $0, 1, 5, 6$. In Exercise 20.14 the three ratios agree for each $n$.

## Coding Exercises

**20.C1.**

```python
rng = np.random.default_rng(1)
A = rng.normal(size=(4, 4))
B = rng.normal(size=(3, 3))
la = np.linalg.eigvals(A)
mu = np.linalg.eigvals(B)
prod = (la[:, None] * mu[None, :]).ravel()
tot = (la[:, None] + mu[None, :]).ravel()
ev_kron = np.linalg.eigvals(np.kron(A, B))
S = np.kron(np.eye(3), A) + np.kron(B, np.eye(4))
ev_sum = np.linalg.eigvals(S)
print(np.allclose(np.sort_complex(prod), np.sort_complex(ev_kron)))
print(np.allclose(np.sort_complex(tot), np.sort_complex(ev_sum)))
```

Both lines print `True`. The eigenvalues are sorted (complex numbers sort by real part, then imaginary part) so the two lists can be compared entry by entry. Random real matrices often have complex-conjugate pairs, and the sort keeps conjugates in a consistent order. The check agrees with Theorems 20.7 and 20.15.

**20.C2.**

```python
rng = np.random.default_rng(2)
n, q = 50, 4
X = np.column_stack([np.ones(n), rng.normal(size=(n, 2))])
B0 = np.array([[1, 2, 0, -1], [2, -1, 1, 0], [0, 1, -2, 3]])
Y = X @ B0 + 0.5 * rng.normal(size=(n, q))

big = np.kron(np.eye(q), X)
b_stack = np.linalg.lstsq(big, vec(Y), rcond=None)[0]
b_cols = np.linalg.solve(X.T @ X, X.T @ Y)
print(np.abs(b_stack - vec(b_cols)).max())
print(b_cols)
```

The largest difference is at round-off level (about $10^{-15}$), since the stacked problem splits into the four column regressions (Section 20.5). The printed coefficient matrix is close to $\mathbf{B}_0$, with errors of the size of the noise.

**20.C3.**

```python
def plate_error(n):
    h = 1.0 / (n + 1)
    T = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    g = h * np.arange(1, n + 1)
    exact = np.outer(np.sin(np.pi * g), np.sin(np.pi * g))
    rhs = h ** 2 * 2 * np.pi ** 2 * exact
    lam, V = np.linalg.eigh(T)
    Ut = (V.T @ rhs @ V) / (lam[:, None] + lam[None, :])
    return np.abs(V @ Ut @ V.T - exact).max()

errs = [plate_error(n) for n in (7, 15, 31, 63)]
print(errs)
print([errs[i] / errs[i + 1] for i in range(3)])
```

Each doubling of the number of points halves $h$, and the error shrinks by a factor close to 4 (the printed ratios approach 4). So the error behaves like a constant times $h^2$.
