# Solutions to Chapter 18

Worked solutions to the exercises of Chapter 18, in the same order as the exercises. Try each exercise before you read its solution.

## Math Exercises

### Warm-Up

**18.1.** With $\mathbf{A} = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}$,

$$
\mathbf{A}'\mathbf{A} = \begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix}\begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 1 \\ 1 & 2 \end{bmatrix}
$$

The trace is $3$ and the determinant is $1$, so the characteristic polynomial is $\lambda^2 - 3\lambda + 1$ with roots $\lambda = (3 \pm \sqrt{5})/2$. Since $\bigl((1 \pm \sqrt{5})/2\bigr)^2 = (6 \pm 2\sqrt{5})/4 = (3 \pm \sqrt{5})/2$, the singular values are

$$
\sigma_1 = \frac{1 + \sqrt{5}}{2} \approx 1.618, \qquad \sigma_2 = \frac{\sqrt{5} - 1}{2} \approx 0.618
$$

Their product is $(5 - 1)/4 = 1 = \lvert\det\mathbf{A}\rvert$.

**18.2.** Here $\mathbf{a}'\mathbf{a} = 1 + 4 + 4 = 9$, so $\mathbf{V} = [1]$ and $\sigma_1 = 3$. Then $\mathbf{u}_1 = \mathbf{a}/3 = (1, 2, 2)'/3$. Complete with $\mathbf{u}_2 = (2, 1, -2)'/3$ and $\mathbf{u}_3 = (2, -2, 1)'/3$. The three vectors have length 1 (each squared length is $9/9$) and are orthogonal: $\mathbf{u}_1'\mathbf{u}_2 = (2 + 2 - 4)/9 = 0$, $\mathbf{u}_1'\mathbf{u}_3 = (2 - 4 + 2)/9 = 0$, $\mathbf{u}_2'\mathbf{u}_3 = (4 - 2 - 2)/9 = 0$. So $\mathbf{a} = \mathbf{U}\mathbf{D}\mathbf{V}'$ with $\mathbf{D} = (3, 0, 0)'$. The pseudo-inverse is $\mathbf{a}^{+} = \mathbf{V}\mathbf{D}^{+}\mathbf{U}' = \tfrac{1}{3}\mathbf{u}_1' = \tfrac{1}{9}\begin{bmatrix} 1 & 2 & 2 \end{bmatrix}$, and $\mathbf{a}^{+}\mathbf{a} = 9/9 = 1$.

**18.3.** Write $\mathbf{A} = \begin{bmatrix} 2 \\ 1 \end{bmatrix}\begin{bmatrix} 1 & 2 \end{bmatrix}$. Then

$$
\mathbf{A}'\mathbf{A} = \begin{bmatrix} 5 & 10 \\ 10 & 20 \end{bmatrix}
$$

has eigenvalues $25$ and $0$ (trace $25$, determinant $0$), so $\sigma_1 = 5$ and $r = 1$. The eigenvectors are $\mathbf{v}_1 = (1, 2)'/\sqrt{5}$ and $\mathbf{v}_2 = (2, -1)'/\sqrt{5}$, and $\mathbf{u}_1 = \mathbf{A}\mathbf{v}_1/5 = (2, 1)'\cdot 5/(5\sqrt{5}) = (2, 1)'/\sqrt{5}$. Choose $\mathbf{u}_2 = (1, -2)'/\sqrt{5}$. The compact SVD is $\mathbf{A} = 5\,\mathbf{u}_1\mathbf{v}_1'$, and $5\cdot\tfrac{1}{5}\begin{bmatrix} 2 \\ 1 \end{bmatrix}\begin{bmatrix} 1 & 2 \end{bmatrix} = \mathbf{A}$. By Theorem 18.4:

| Subspace | Orthonormal basis |
| :--- | :--- |
| $\mathcal{C}(\mathbf{A})$ | $\mathbf{u}_1$ |
| $\mathcal{N}(\mathbf{A}')$ | $\mathbf{u}_2$ |
| $\mathcal{C}(\mathbf{A}')$ | $\mathbf{v}_1$ |
| $\mathcal{N}(\mathbf{A})$ | $\mathbf{v}_2$ |

The pseudo-inverse is $\mathbf{A}^{+} = \tfrac{1}{5}\mathbf{v}_1\mathbf{u}_1' = \tfrac{1}{25}\begin{bmatrix} 1 \\ 2 \end{bmatrix}\begin{bmatrix} 2 & 1 \end{bmatrix} = \tfrac{1}{25}\begin{bmatrix} 2 & 1 \\ 4 & 2 \end{bmatrix}$. Check: $\mathbf{A}\mathbf{A}^{+} = \tfrac{1}{25}\begin{bmatrix} 20 & 10 \\ 10 & 5 \end{bmatrix} = \begin{bmatrix} 0.8 & 0.4 \\ 0.4 & 0.2 \end{bmatrix}$, the symmetric projector onto the line through $(2, 1)'$.

**18.4.** Write $\mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}' = 4\,\mathbf{q}_1\mathbf{q}_1' - 3\,\mathbf{q}_2\mathbf{q}_2' + 0\,\mathbf{q}_3\mathbf{q}_3'$. A negative eigenvalue is a positive stretch composed with a sign flip: $-3\,\mathbf{q}_2\mathbf{q}_2' = 3\,(-\mathbf{q}_2)\mathbf{q}_2'$. So $\mathbf{A} = \mathbf{U}\mathbf{D}\mathbf{V}'$ with $\mathbf{V} = \mathbf{Q}$, $\mathbf{U} = [\mathbf{q}_1\ \ -\mathbf{q}_2\ \ \mathbf{q}_3]$, and $\mathbf{D} = \operatorname{diag}(4, 3, 0)$. The singular values are the absolute values of the eigenvalues, $4$, $3$, $0$, for a symmetric matrix. The matrix of Exercise 18.1 is not symmetric: both its eigenvalues are $1$ (it is triangular with ones on the diagonal), but its singular values are $1.618$ and $0.618$.

**18.5.** The rank is $3$. By Lemma 18.11, $\lVert\mathbf{A}\rVert_F = \sqrt{36 + 9 + 4} = 7$. The best rank-1 error is $\sqrt{9 + 4} = \sqrt{13} \approx 3.606$, and the best rank-2 error is $\sqrt{4} = 2$. The fraction captured by $\mathbf{A}_1$ is $\lVert\mathbf{A}_1\rVert_F^2/\lVert\mathbf{A}\rVert_F^2 = 36/49 \approx 0.735$.

**18.6.** Rank $k$ stores $k(1000 + 500 + 1) = 1501k$ numbers. We need $1501k < 500{,}000$, that is $k < 333.1$, so $k \le 333$: $333\cdot 1501 = 499{,}833$ and $334\cdot 1501 = 501{,}334$.

### Core

**18.7.** If $\mathbf{A} = \mathbf{U}\mathbf{D}\mathbf{V}'$, then $\mathbf{A}' = \mathbf{V}\mathbf{D}'\mathbf{U}'$ with $\mathbf{V}$ and $\mathbf{U}$ orthogonal and $\mathbf{D}'$ having the same diagonal entries $\sigma_1 \ge \sigma_2 \ge \cdots$ in decreasing order. This is a singular value decomposition of $\mathbf{A}'$, so $\mathbf{A}'$ has the same singular values (the singular values are determined by $\mathbf{A}$, since they are square roots of eigenvalues). Next, $\mathbf{A}'\mathbf{A} = \mathbf{V}(\mathbf{D}'\mathbf{D})\mathbf{V}'$ and $\mathbf{A}\mathbf{A}' = \mathbf{U}(\mathbf{D}\mathbf{D}')\mathbf{U}'$ are spectral decompositions. The diagonal matrix $\mathbf{D}'\mathbf{D}$ ($n \times n$) has diagonal $\sigma_1^2, \dots, \sigma_r^2, 0, \dots, 0$, and $\mathbf{D}\mathbf{D}'$ ($m \times m$) has diagonal $\sigma_1^2, \dots, \sigma_r^2, 0, \dots, 0$ with a different number of zeros. So the nonzero eigenvalues of both are $\sigma_1^2, \dots, \sigma_r^2$ with the same multiplicities.

**18.8.** We have $\mathbf{Q}_1\mathbf{A}\mathbf{Q}_2 = (\mathbf{Q}_1\mathbf{U})\,\mathbf{D}\,(\mathbf{Q}_2'\mathbf{V})'$. The products $\mathbf{Q}_1\mathbf{U}$ and $\mathbf{Q}_2'\mathbf{V}$ are orthogonal, because a product of orthogonal matrices satisfies $(\mathbf{Q}\mathbf{U})'(\mathbf{Q}\mathbf{U}) = \mathbf{U}'\mathbf{Q}'\mathbf{Q}\mathbf{U} = \mathbf{I}$. So this is a singular value decomposition with the same $\mathbf{D}$, and since the singular values are unique, they equal those of $\mathbf{A}$.

**18.9.** Since $\mathbf{U}$ is orthogonal, $\det(\mathbf{U})^2 = \det(\mathbf{U}'\mathbf{U}) = 1$, so $\lvert\det\mathbf{U}\rvert = 1$, and likewise for $\mathbf{V}$. Hence $\lvert\det\mathbf{A}\rvert = \lvert\det\mathbf{U}\rvert\,\lvert\det\mathbf{D}\rvert\,\lvert\det\mathbf{V}'\rvert = \sigma_1\cdots\sigma_n$. For the inverse, $\mathbf{A}^{-1} = \mathbf{V}\mathbf{D}^{-1}\mathbf{U}'$ and $\mathbf{D}^{-1} = \operatorname{diag}(1/\sigma_1, \dots, 1/\sigma_n)$ is in increasing order. Let $\boldsymbol{\Pi}$ be the permutation matrix that reverses the order, so $\mathbf{D}^{-1} = \boldsymbol{\Pi}\tilde{\mathbf{D}}\boldsymbol{\Pi}'$ with $\tilde{\mathbf{D}} = \operatorname{diag}(1/\sigma_n, \dots, 1/\sigma_1)$. Then $\mathbf{A}^{-1} = (\mathbf{V}\boldsymbol{\Pi})\tilde{\mathbf{D}}(\mathbf{U}\boldsymbol{\Pi})'$ is a singular value decomposition, with singular values $1/\sigma_n \ge \cdots \ge 1/\sigma_1$. For the bounds, put $\mathbf{z} = \mathbf{V}'\mathbf{x}$, so $\lVert\mathbf{z}\rVert = \lVert\mathbf{x}\rVert$. Then $\lVert\mathbf{A}\mathbf{x}\rVert^2 = \lVert\mathbf{D}\mathbf{z}\rVert^2 = \sum\sigma_i^2z_i^2$, which lies between $\sigma_n^2\sum z_i^2$ and $\sigma_1^2\sum z_i^2$.

**18.10.** $\mathbf{Q}\mathbf{P} = (\mathbf{U}\mathbf{V}')(\mathbf{V}\mathbf{D}\mathbf{V}') = \mathbf{U}\mathbf{D}\mathbf{V}' = \mathbf{A}$, since $\mathbf{V}'\mathbf{V} = \mathbf{I}$. The matrix $\mathbf{Q}$ is a product of orthogonal matrices, hence orthogonal. The matrix $\mathbf{P}' = \mathbf{V}\mathbf{D}'\mathbf{V}' = \mathbf{P}$ is symmetric (here $\mathbf{D}$ is square diagonal), and $\mathbf{P} = \mathbf{V}\mathbf{D}\mathbf{V}'$ is its spectral decomposition, with eigenvalues $\sigma_i \ge 0$. Also $\mathbf{P}^2 = \mathbf{V}\mathbf{D}^2\mathbf{V}' = \mathbf{A}'\mathbf{A}$, so $\mathbf{P}$ is the symmetric square root of $\mathbf{A}'\mathbf{A}$. For $\mathbf{A} = \begin{bmatrix} 0 & 2 \\ -3 & 0 \end{bmatrix}$, $\mathbf{A}'\mathbf{A} = \operatorname{diag}(9, 4)$, so $\mathbf{P} = \operatorname{diag}(3, 2)$ and

$$
\mathbf{Q} = \mathbf{A}\mathbf{P}^{-1} = \begin{bmatrix} 0 & 2 \\ -3 & 0 \end{bmatrix}\begin{bmatrix} 1/3 & 0 \\ 0 & 1/2 \end{bmatrix} = \begin{bmatrix} 0 & 1 \\ -1 & 0 \end{bmatrix}
$$

a rotation by a quarter turn. Check: $\mathbf{Q}\mathbf{P} = \begin{bmatrix} 0 & 2 \\ -3 & 0 \end{bmatrix}$.

**18.11.** By the proof of Theorem 18.7, $\mathbf{A}\mathbf{A}^{+} = \mathbf{U}(\mathbf{D}\mathbf{D}^{+})\mathbf{U}'$ with $\mathbf{D}\mathbf{D}^{+} = \begin{bmatrix} \mathbf{I}_r & \mathbf{O} \\ \mathbf{O} & \mathbf{O} \end{bmatrix}$, so $\mathbf{A}\mathbf{A}^{+} = \mathbf{U}_r\mathbf{U}_r'$. This is symmetric, and idempotent because $\mathbf{U}_r'\mathbf{U}_r = \mathbf{I}_r$ gives $(\mathbf{U}_r\mathbf{U}_r')^2 = \mathbf{U}_r\mathbf{U}_r'$. Its column space is $\mathcal{C}(\mathbf{U}_r) = \mathcal{C}(\mathbf{A})$ by Theorem 18.4. A symmetric idempotent matrix is the orthogonal projector onto its column space. The trace is $\operatorname{tr}(\mathbf{U}_r\mathbf{U}_r') = \operatorname{tr}(\mathbf{U}_r'\mathbf{U}_r) = \operatorname{tr}(\mathbf{I}_r) = r$ by the cyclic property. For the fitted values, $\hat{\mathbf{y}} = \mathbf{U}_r\mathbf{U}_r'\mathbf{y} = \sum_{i\le r}(\mathbf{u}_i'\mathbf{y})\mathbf{u}_i$, and since the $\mathbf{u}_i$ are orthonormal, $\lVert\hat{\mathbf{y}}\rVert^2 = \sum_{i\le r}(\mathbf{u}_i'\mathbf{y})^2$.

**18.12.** With $\mathbf{A} = \mathbf{U}\mathbf{D}\mathbf{V}'$, $\mathbf{A}'\mathbf{A} = \mathbf{V}(\mathbf{D}'\mathbf{D})\mathbf{V}'$ is a decomposition of the symmetric matrix $\mathbf{A}'\mathbf{A}$ with orthogonal $\mathbf{V}$ and a diagonal middle factor with entries $\sigma_i^2 \ge 0$. By Definition 18.6 applied to this decomposition (with $\mathbf{U}$ replaced by $\mathbf{V}$), $(\mathbf{A}'\mathbf{A})^{+} = \mathbf{V}(\mathbf{D}'\mathbf{D})^{+}\mathbf{V}'$, where $(\mathbf{D}'\mathbf{D})^{+}$ is diagonal with entries $1/\sigma_i^2$ for $i \le r$ and zeros elsewhere. Then

$$
(\mathbf{A}'\mathbf{A})^{+}\mathbf{A}' = \mathbf{V}(\mathbf{D}'\mathbf{D})^{+}\mathbf{V}'\mathbf{V}\mathbf{D}'\mathbf{U}' = \mathbf{V}\bigl[(\mathbf{D}'\mathbf{D})^{+}\mathbf{D}'\bigr]\mathbf{U}'
$$

The bracket is $n \times m$ with entries $\sigma_i/\sigma_i^2 = 1/\sigma_i$ at positions $(i, i)$ for $i \le r$ and zeros elsewhere, which is $\mathbf{D}^{+}$. So the product is $\mathbf{V}\mathbf{D}^{+}\mathbf{U}' = \mathbf{A}^{+}$. If $\mathbf{A}$ has full column rank, $r = n$ and $\mathbf{A}'\mathbf{A}$ is invertible with $(\mathbf{D}'\mathbf{D})^{+} = (\mathbf{D}'\mathbf{D})^{-1}$, so $(\mathbf{A}'\mathbf{A})^{+} = (\mathbf{A}'\mathbf{A})^{-1}$ and $\mathbf{A}^{+} = (\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'$.

### Stretch

**18.13.** For $\mathbf{I}_2$, $\sigma_1 = \sigma_2 = 1$, so the best rank-1 error is $\sigma_2 = 1$. For any unit vector $\mathbf{u}$, the matrix $\mathbf{u}\mathbf{u}'$ has rank 1, and $\mathbf{I} - \mathbf{u}\mathbf{u}'$ is symmetric and idempotent, because $(\mathbf{I} - \mathbf{u}\mathbf{u}')^2 = \mathbf{I} - 2\mathbf{u}\mathbf{u}' + \mathbf{u}(\mathbf{u}'\mathbf{u})\mathbf{u}' = \mathbf{I} - \mathbf{u}\mathbf{u}'$. So $\lVert\mathbf{I} - \mathbf{u}\mathbf{u}'\rVert_F^2 = \operatorname{tr}\bigl((\mathbf{I} - \mathbf{u}\mathbf{u}')'(\mathbf{I} - \mathbf{u}\mathbf{u}')\bigr) = \operatorname{tr}(\mathbf{I} - \mathbf{u}\mathbf{u}') = 2 - 1 = 1$. Every $\mathbf{u} = (\cos t, \sin t)'$ attains the minimum, so the best approximation is not unique. This is the case $\sigma_k = \sigma_{k+1}$ with $k = 1$.

**18.14.** By Theorem 18.14 the eigenvalues of $\hat{\boldsymbol{\Sigma}}$ are $\sigma_i^2/(n-1)$, and the trace is the sum of the eigenvalues (or, $\operatorname{tr}(\mathbf{V}\mathbf{D}'\mathbf{D}\mathbf{V}') = \operatorname{tr}(\mathbf{D}'\mathbf{D})$ by the cyclic property), so $\operatorname{tr}(\hat{\boldsymbol{\Sigma}}) = \sum_i\sigma_i^2/(n-1)$. The first $k$ components carry $\sum_{i\le k}\sigma_i^2/(n-1)$ of this, so the unexplained fraction is $\sum_{i>k}\sigma_i^2/\sum_i\sigma_i^2$. By the error formula after Lemma 18.11, $\lVert\mathbf{X}_c - (\mathbf{X}_c)_k\rVert_F^2 = \sum_{i>k}\sigma_i^2$, and by Lemma 18.11, $\lVert\mathbf{X}_c\rVert_F^2 = \sum_i\sigma_i^2$. The ratio is the same fraction.

**18.15.** With $\mathbf{X} = \mathbf{U}\mathbf{D}\mathbf{V}'$ (full $\mathbf{V}$), $\mathbf{X}'\mathbf{X} + c\mathbf{I} = \mathbf{V}(\mathbf{D}'\mathbf{D} + c\mathbf{I})\mathbf{V}'$, whose eigenvalues $\sigma_i^2 + c$ are all at least $c > 0$ (with $\sigma_i = 0$ beyond $r$). A matrix with no zero eigenvalue is invertible. The solution is

$$
\mathbf{b}_c = (\mathbf{X}'\mathbf{X} + c\mathbf{I})^{-1}\mathbf{X}'\mathbf{y} = \mathbf{V}(\mathbf{D}'\mathbf{D} + c\mathbf{I})^{-1}\mathbf{D}'\mathbf{U}'\mathbf{y}
$$

The matrix $(\mathbf{D}'\mathbf{D} + c\mathbf{I})^{-1}\mathbf{D}'$ is $n \times m$ with entry $\sigma_i/(\sigma_i^2 + c)$ at $(i, i)$, which is $0$ for $i > r$. So $\mathbf{b}_c = \sum_{i\le r}\frac{\sigma_i}{\sigma_i^2 + c}(\mathbf{u}_i'\mathbf{y})\mathbf{v}_i$. As $c \to 0^{+}$, $\sigma_i/(\sigma_i^2 + c) \to 1/\sigma_i$ for each $i \le r$, so $\mathbf{b}_c \to \sum_{i\le r}(\mathbf{u}_i'\mathbf{y})\mathbf{v}_i/\sigma_i = \mathbf{X}^{+}\mathbf{y}$.

**18.16.** Let $\mathbf{B}$ be singular, so $\operatorname{rank}(\mathbf{B}) \le n - 1$. Here $r = n$, and the Eckart-Young theorem (Theorem 18.12) with $k = n - 1$ gives $\lVert\mathbf{A} - \mathbf{B}\rVert_F \ge \lVert\mathbf{A} - \mathbf{A}_{n-1}\rVert_F = \sqrt{\sigma_n^2} = \sigma_n$. The matrix $\mathbf{A}_{n-1} = \mathbf{A} - \sigma_n\mathbf{u}_n\mathbf{v}_n'$ has rank $n - 1$, so it is singular, and it attains the distance $\sigma_n$. So $\sigma_n$ is exactly the Frobenius distance from $\mathbf{A}$ to the nearest singular matrix. If $\sigma_n$ is tiny compared with the entries of $\mathbf{A}$, a perturbation of that size makes the columns dependent, which is near collinearity.

## Coding Exercises

**18.C1.** For each random rank-2 matrix $\mathbf{B}$, the best scalar multiple $\alpha\mathbf{B}$ is the projection of $\mathbf{M}$ onto $\mathbf{B}$ (as vectors of all entries), $\alpha = \langle\mathbf{M}, \mathbf{B}\rangle/\langle\mathbf{B}, \mathbf{B}\rangle$ with the entrywise inner product.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)
rng = np.random.default_rng(3)
M = rng.normal(size=(8, 5))
Um, sm, Vtm = np.linalg.svd(M, full_matrices=False)
k = 2
Mk = (Um[:, :k] * sm[:k]) @ Vtm[:k]
best = np.linalg.norm(M - Mk)
errs = []
for _ in range(5000):
    B = rng.normal(size=(8, k)) @ rng.normal(size=(k, 5))
    B = B * (np.sum(M * B) / np.sum(B * B))
    errs.append(np.linalg.norm(M - B))
errs = np.array(errs)
print(best, np.sqrt(np.sum(sm[k:]**2)))
print(errs.min(), np.all(errs > best))
```

The printed truncated-SVD error is $2.893$, equal to the tail formula. The smallest of the 5000 competitor errors is $5.667$, and `True` confirms that the truncated SVD beats all of them.

**18.C2.** The image has two Gaussian bumps, a stripe pattern (columns with $j \bmod 8 < 4$ raised), and seeded noise.

```python
side = 64
i, j = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")

def bump(a, b, w):
    return np.exp(-((i - a)**2 + (j - b)**2) / (2 * w**2))

rng = np.random.default_rng(7)
img = (bump(20, 20, 8) + 0.7 * bump(44, 40, 6) + 0.2 * (j % 8 < 4)
       + 0.02 * rng.normal(size=(side, side)))
s = np.linalg.svd(img, compute_uv=False)
total = np.sum(s**2)
rel = np.array([np.sqrt(np.sum(s[k:]**2) / total) for k in range(1, 65)])
for k in [1, 2, 4, 8, 16]:
    print(k, round(rel[k - 1], 4))
kmin = int(np.argmax(rel < 0.05)) + 1
print(kmin, kmin * 129 / img.size)
```

The errors for $k = 1, 2, 4, 8, 16$ are $0.4202$, $0.1290$, $0.0550$, $0.0486$, and $0.0379$. The smallest $k$ with error below $5\%$ is $8$, which stores $1032$ numbers, a fraction $0.252$ of the $4096$ pixels. (The tail of singular values is computed from the singular values alone, by the formula after Lemma 18.11.)

**18.C3.** The exact data make every error a rounding error. The normal equations square the ratio of the largest to the smallest singular value, here about $3.5 \times 10^6$, to about $10^{13}$, so they lose about 13 of the 16 digits.

```python
x = np.linspace(0, 1, 30)
X = np.vander(x, 10, increasing=True)
beta = np.arange(1, 11, dtype=float)
y = X @ beta
U, s, Vt = np.linalg.svd(X, full_matrices=False)
print(s[0] / s[-1])
b_normal = np.linalg.solve(X.T @ X, X.T @ y)
b_svd = Vt.T @ ((U.T @ y) / s)
b_lstsq = np.linalg.lstsq(X, y, rcond=None)[0]
for name, b in [("normal", b_normal), ("svd", b_svd), ("lstsq", b_lstsq)]:
    print(name, np.max(np.abs(b - beta)))
```

The ratio is $3.52 \times 10^6$. The maximum errors are about $1.7 \times 10^{-4}$ for the normal equations and about $4 \times 10^{-10}$ for the SVD and `lstsq`, which agree to rounding. The normal equations are the least accurate by a factor of about $10^5$, which is the effect of squaring the condition number that Section 18.7 describes.

## Check of the Numeric Answers

This block checks the hand computations of the math solutions.

```python
A1 = np.array([[1.0, 1.0], [0.0, 1.0]])
s1 = np.linalg.svd(A1, compute_uv=False)
print(s1, (1 + 5**0.5) / 2, (5**0.5 - 1) / 2, np.prod(s1))

a = np.array([[1.0], [2.0], [2.0]])
print(np.linalg.pinv(a), a.T / 9)

A3 = np.array([[2.0, 4.0], [1.0, 2.0]])
print(np.linalg.svd(A3, compute_uv=False))
print(np.allclose(np.linalg.pinv(A3), np.array([[2, 1], [4, 2]]) / 25))

print(np.sqrt(13), np.sqrt(36 + 9 + 4), 36 / 49)
print(333 * 1501, 334 * 1501)

A10 = np.array([[0.0, 2.0], [-3.0, 0.0]])
Q = np.array([[0.0, 1.0], [-1.0, 0.0]])
P = np.diag([3.0, 2.0])
print(np.allclose(Q @ P, A10), np.allclose(A10.T @ A10, P @ P))

rng = np.random.default_rng(18)
Y = rng.normal(size=(6, 4))
Uy, sy, Vty = np.linalg.svd(Y)
Yp = np.linalg.pinv(Y.T @ Y) @ Y.T
print(np.allclose(Yp, np.linalg.pinv(Y)))
Y4 = Y[:4]
print(np.isclose(abs(np.linalg.det(Y4)),
                 np.prod(np.linalg.svd(Y4, compute_uv=False))))
c = 1e-9
bc = np.linalg.solve(Y.T @ Y + c * np.eye(4), Y.T @ np.ones(6))
print(np.allclose(bc, np.linalg.pinv(Y) @ np.ones(6), atol=1e-6))
Sq = rng.normal(size=(4, 4))
Us, ss, Vts = np.linalg.svd(Sq)
near = Sq - ss[-1] * np.outer(Us[:, -1], Vts[-1])
print(np.isclose(np.linalg.norm(Sq - near), ss[-1]),
      np.linalg.matrix_rank(near))
```

All comparisons print `True` or the expected values.
