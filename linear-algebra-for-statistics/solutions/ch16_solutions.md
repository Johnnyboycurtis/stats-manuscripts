# Solutions to Chapter 16

Worked solutions to the exercises of Chapter 16, in the same order as the exercises. Try each exercise before you read its solution.

## Math Exercises

### Warm-Up

**16.1.** The trace is $-1$ and the determinant is $-2 - 4 = -6$, so $p(\lambda) = \lambda^2 + \lambda - 6 = (\lambda - 2)(\lambda + 3)$. For $\lambda_1 = 2$: $\mathbf{A} - 2\mathbf{I} = \begin{bmatrix} -1 & 2 \\ 2 & -4 \end{bmatrix}$, whose null space is spanned by $(2, 1)'$, so $\mathbf{q}_1 = (2, 1)'/\sqrt 5$. For $\lambda_2 = -3$: $\mathbf{A} + 3\mathbf{I} = \begin{bmatrix} 4 & 2 \\ 2 & 1 \end{bmatrix}$, null space spanned by $(1, -2)'$, so $\mathbf{q}_2 = (1, -2)'/\sqrt 5$. These are orthogonal: $2 - 2 = 0$. The projectors are

$$
\mathbf{q}_1\mathbf{q}_1' = \frac{1}{5}\begin{bmatrix} 4 & 2 \\ 2 & 1 \end{bmatrix}, \qquad
\mathbf{q}_2\mathbf{q}_2' = \frac{1}{5}\begin{bmatrix} 1 & -2 \\ -2 & 4 \end{bmatrix}
$$

and

$$
2\mathbf{q}_1\mathbf{q}_1' - 3\mathbf{q}_2\mathbf{q}_2' = \frac{1}{5}\begin{bmatrix} 8 - 3 & 4 + 6 \\ 4 + 6 & 2 - 12 \end{bmatrix} = \frac{1}{5}\begin{bmatrix} 5 & 10 \\ 10 & -10 \end{bmatrix} = \mathbf{A}
$$

**16.2.** (a) The matrix is real and symmetric, so the theorem applies. Its trace is $4$ and determinant $3 - 4 = -1$, so $\lambda = 2 \pm \sqrt 5$, both real, with orthogonal eigenvectors. (b) The matrix is upper triangular and not symmetric. Its eigenvalues are $1$ and $3$, with eigenvectors $(1, 0)'$ and $(1, 1)'$ (from $\mathbf{A} - 3\mathbf{I} = \begin{bmatrix} -2 & 2 \\ 0 & 0 \end{bmatrix}$). They have dot product $1 \ne 0$, so no orthonormal basis of eigenvectors exists: the matrix is diagonalizable but not by an orthogonal matrix. (c) The matrix is skew-symmetric, not symmetric. Its characteristic polynomial is $\lambda^2 + 1$, so the eigenvalues $\pm i$ are not real and there are no real eigenvectors.

**16.3.** The matrix is block diagonal, with the entry $3$ and the block $\begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$, whose eigenvalues are $3$ (eigenvector $(1,1)'$) and $1$ (eigenvector $(1,-1)'$). So the eigenvalues of $\mathbf{A}$ are $3, 3, 1$, with distinct values $\mu_1 = 3$ and $\mu_2 = 1$. The eigenspace of $1$ is spanned by $(0, 1, -1)'/\sqrt 2$, and the eigenspace of $3$ is spanned by $\mathbf{e}_1$ and $(0, 1, 1)'/\sqrt 2$. Hence

$$
\mathbf{E}_2 = \frac{1}{2}\begin{bmatrix} 0 & 0 & 0 \\ 0 & 1 & -1 \\ 0 & -1 & 1 \end{bmatrix}, \qquad
\mathbf{E}_1 = \mathbf{e}_1\mathbf{e}_1' + \frac{1}{2}\begin{bmatrix} 0 & 0 & 0 \\ 0 & 1 & 1 \\ 0 & 1 & 1 \end{bmatrix} = \mathbf{I} - \mathbf{E}_2
$$

and

$$
3\mathbf{E}_1 + \mathbf{E}_2 = \begin{bmatrix} 3 & 0 & 0 \\ 0 & \tfrac{3}{2} + \tfrac{1}{2} & \tfrac{3}{2} - \tfrac{1}{2} \\ 0 & \tfrac{3}{2} - \tfrac{1}{2} & \tfrac{3}{2} + \tfrac{1}{2} \end{bmatrix} = \begin{bmatrix} 3 & 0 & 0 \\ 0 & 2 & 1 \\ 0 & 1 & 2 \end{bmatrix}
$$

**16.4.** The eigenvalues are $16$ (eigenvector $(1,1)'/\sqrt 2$) and $4$ (eigenvector $(1,-1)'/\sqrt 2$), because the trace is $20$, the determinant is $100 - 36 = 64$, and $16 \cdot 4 = 64$. With the projectors $\mathbf{E}_1 = \tfrac{1}{2}\begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}$ and $\mathbf{E}_2 = \tfrac{1}{2}\begin{bmatrix} 1 & -1 \\ -1 & 1 \end{bmatrix}$:

$$
\mathbf{A}^{1/2} = 4\mathbf{E}_1 + 2\mathbf{E}_2 = \frac{1}{2}\begin{bmatrix} 6 & 2 \\ 2 & 6 \end{bmatrix} = \begin{bmatrix} 3 & 1 \\ 1 & 3 \end{bmatrix}
$$

$$
\mathbf{A}^{-1} = \tfrac{1}{16}\mathbf{E}_1 + \tfrac{1}{4}\mathbf{E}_2 = \frac{1}{2}\begin{bmatrix} \tfrac{5}{16} & -\tfrac{3}{16} \\ -\tfrac{3}{16} & \tfrac{5}{16} \end{bmatrix} = \frac{1}{32}\begin{bmatrix} 5 & -3 \\ -3 & 5 \end{bmatrix}
$$

Check: $\begin{bmatrix} 3 & 1 \\ 1 & 3 \end{bmatrix}^2 = \begin{bmatrix} 10 & 6 \\ 6 & 10 \end{bmatrix}$, and $\mathbf{A}\mathbf{A}^{-1} = \tfrac{1}{32}\begin{bmatrix} 50 - 18 & -30 + 30 \\ 30 - 30 & -18 + 50 \end{bmatrix} = \mathbf{I}$.

**16.5.** With $\mathbf{x}_0 = (1, 1)'$:

$$
\mathbf{A}\mathbf{x}_0 = \begin{bmatrix} 5 \\ 4 \end{bmatrix}, \qquad
\mathbf{A}^2\mathbf{x}_0 = \begin{bmatrix} 20 + 4 \\ 5 + 12 \end{bmatrix} = \begin{bmatrix} 24 \\ 17 \end{bmatrix}, \qquad
\mathbf{A}^3\mathbf{x}_0 = \begin{bmatrix} 96 + 17 \\ 24 + 51 \end{bmatrix} = \begin{bmatrix} 113 \\ 75 \end{bmatrix}
$$

The ratios of first entries are $5/1 = 5$, $24/5 = 4.8$, and $113/24 = 4.708$. The trace is $7$ and the determinant is $11$, so $\lambda = (7 \pm \sqrt 5)/2$, and the largest is $4.618$. The ratios approach it, with errors $0.382$, $0.182$, $0.090$ that roughly halve each time, matching $\lambda_2/\lambda_1 = 2.382/4.618 = 0.516$. The ratio tends to $\lambda_1$ because $\mathbf{A}^{k+1}\mathbf{x}_0 \approx \lambda_1\mathbf{A}^k\mathbf{x}_0$ once the $\mathbf{q}_1$ term dominates.

**16.6.** $\operatorname{tr}(\mathbf{A}) = 5 + 1 + 0 = 6$, $\det(\mathbf{A}) = 5\cdot 1\cdot 0 = 0$, and $\operatorname{rank}(\mathbf{A}) = 2$ (two nonzero eigenvalues). The eigenvalues of $\mathbf{A}^2$ are $25, 1, 0$, so $\operatorname{tr}(\mathbf{A}^2) = 26$. The matrix $\mathbf{A}^2 + \mathbf{I} = \mathbf{Q}(\boldsymbol{\Lambda}^2 + \mathbf{I})\mathbf{Q}'$ has eigenvalues $26$, $2$, $1$.

### Core

**16.7.** Write $\mathbf{A}\mathbf{x} = \sum_i\lambda_i(\mathbf{q}_i'\mathbf{x})\mathbf{q}_i$. This is a combination of the $\mathbf{q}_i$ with $\lambda_i \ne 0$, so $\mathcal{C}(\mathbf{A}) \subseteq \operatorname{span}\{\mathbf{q}_i : \lambda_i \ne 0\}$. Conversely, if $\lambda_i \ne 0$, then $\mathbf{q}_i = \mathbf{A}(\mathbf{q}_i/\lambda_i) \in \mathcal{C}(\mathbf{A})$. So the two spaces are equal.

For the null space, $\mathbf{A}\mathbf{x} = \mathbf{0}$ means $\sum_i\lambda_i(\mathbf{q}_i'\mathbf{x})\mathbf{q}_i = \mathbf{0}$. By the independence of the $\mathbf{q}_i$ this holds exactly when $\lambda_i(\mathbf{q}_i'\mathbf{x}) = 0$ for every $i$, that is, when $\mathbf{q}_i'\mathbf{x} = 0$ for every $i$ with $\lambda_i \ne 0$. Since $\mathbf{x} = \sum_i(\mathbf{q}_i'\mathbf{x})\mathbf{q}_i$, such an $\mathbf{x}$ lies in $\operatorname{span}\{\mathbf{q}_i : \lambda_i = 0\}$, and every vector of that span satisfies the condition. The two spans use disjoint subsets of an orthonormal set, so every vector of one is orthogonal to every vector of the other: $\mathcal{C}(\mathbf{A}) \perp \mathcal{N}(\mathbf{A})$. This agrees with Chapter 9, where $\mathcal{N}(\mathbf{A})$ is the orthogonal complement of the row space, here equal to the column space because $\mathbf{A}' = \mathbf{A}$.

**16.8.** Let $\mathbf{P}\mathbf{v} = \lambda\mathbf{v}$ with $\mathbf{v} \ne \mathbf{0}$. Then $\mathbf{P}\mathbf{v} = \mathbf{P}^2\mathbf{v} = \lambda\mathbf{P}\mathbf{v} = \lambda^2\mathbf{v}$, so $\lambda = \lambda^2$ and $\lambda \in \{0, 1\}$. By the spectral theorem and Section 16.2, $\operatorname{tr}(\mathbf{P}) = \sum_i\lambda_i$ is the number of eigenvalues equal to $1$, and the rank is the number of nonzero eigenvalues, which is the same number. For the hat matrix $\mathbf{P}_{\mathbf{X}} = \mathbf{X}(\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}'$ (symmetric and idempotent, Chapter 10) with $\operatorname{rank}(\mathbf{X}) = p$, the rank of $\mathbf{P}_{\mathbf{X}}$ is $p$ (its column space is $\mathcal{C}(\mathbf{X})$). So $\operatorname{tr}(\mathbf{P}_{\mathbf{X}}) = p$, with $p$ eigenvalues equal to $1$ and $n - p$ equal to $0$.

**16.9.** From $\mathbf{A}\mathbf{q}_i = \lambda_i\mathbf{q}_i$ and $\mathbf{A}\mathbf{B} = \mathbf{B}\mathbf{A}$,

$$
\mathbf{A}(\mathbf{B}\mathbf{q}_i) = \mathbf{B}\mathbf{A}\mathbf{q}_i = \lambda_i\mathbf{B}\mathbf{q}_i
$$

so $\mathbf{B}\mathbf{q}_i$ is zero or an eigenvector of $\mathbf{A}$ for $\lambda_i$, so it lies in the eigenspace of $\lambda_i$. Since the $n$ eigenvalues are distinct, this eigenspace has dimension one (Theorem 16.5), so it equals $\operatorname{span}\{\mathbf{q}_i\}$ and $\mathbf{B}\mathbf{q}_i = \beta_i\mathbf{q}_i$ for some number $\beta_i$. In matrix form $\mathbf{B}\mathbf{Q} = \mathbf{Q}\operatorname{diag}(\beta_1, \dots, \beta_n)$, so $\mathbf{B} = \mathbf{Q}\operatorname{diag}(\beta_i)\mathbf{Q}'$: the same $\mathbf{Q}$ diagonalizes both.

**16.10.** (a) $\mathbf{A}\mathbf{x}_0 = (0, 3)'$, $\mathbf{A}^2\mathbf{x}_0 = (9, 0)'$, $\mathbf{A}^3\mathbf{x}_0 = (0, 27)'$, $\mathbf{A}^4\mathbf{x}_0 = (81, 0)'$. After rescaling the iterates alternate between $(1, 0)'$ and $(0, 1)'$ and never settle. The eigenvalues are $3$ and $-3$, so $\lvert\lambda_1\rvert = \lvert\lambda_2\rvert$: the hypothesis $\lvert\lambda_1\rvert > \lvert\lambda_2\rvert$ fails.

(b) The matrix $\mathbf{A} + 4\mathbf{I}$ has the same eigenvectors, $(1,1)'/\sqrt 2$ and $(1,-1)'/\sqrt 2$, with eigenvalues $7$ and $1$. Now $7 > 1$, and $\mathbf{x}_0 = (1, 0)'$ has $\mathbf{q}_1'\mathbf{x}_0 = 1/\sqrt 2 \ne 0$. By Theorem 16.12 the direction converges to $(1, 1)'/\sqrt 2$ with factor $1/7$. The matching eigenvalue of $\mathbf{A}$ is $7 - 4 = 3$.

(c) Then $\mathbf{A}^k\mathbf{x}_0 = \sum_{i\ge 2}c_i\lambda_i^k\mathbf{q}_i$ has no $\mathbf{q}_1$ component at any step, so the proof of Theorem 16.12 applies to the remaining eigenvalues and the iteration converges to $\mathbf{q}_2$ if $\lvert\lambda_2\rvert > \lvert\lambda_3\rvert$. In floating point, each multiplication creates rounding errors of relative size about $10^{-16}$, which include a small $\mathbf{q}_1$ component. That component is multiplied by $\lambda_1$ at each step while the rest is multiplied by $\lambda_2$, so it eventually dominates and the iteration drifts to $\mathbf{q}_1$.

**16.11.** By Theorem 16.8, $(\mathbf{A} - \sigma\mathbf{I})^{-1}$ has eigenvalues $1/(\lambda_i - \sigma)$, and the convergence factor is the distance from $\sigma$ to the closest eigenvalue over the distance to the second closest.

- (a) $\sigma = 0$: distances $1, 3, 7$. The closest is $1$, so the method finds the eigenvalue $1$, with factor $1/3 = 0.333$.
- (b) $\sigma = 2.8$: distances $1.8, 0.2, 4.2$. It finds $3$, with factor $0.2/1.8 = 0.111$.
- (c) $\sigma = 5.5$: distances $4.5, 2.5, 1.5$. It finds $7$, with factor $1.5/2.5 = 0.6$.

The shift in (b) is closest to an eigenvalue and gives the fastest convergence.

**16.12.** The columns of $\mathbf{W}$ have mean zero because $\mathbf{1}'\mathbf{X}_c = \mathbf{0}'$. Its sample covariance matrix is

$$
\begin{aligned}
\frac{\mathbf{W}'\mathbf{W}}{n-1} &= \boldsymbol{\Lambda}^{-1/2}\mathbf{Q}'\,\frac{\mathbf{X}_c'\mathbf{X}_c}{n-1}\,\mathbf{Q}\boldsymbol{\Lambda}^{-1/2} \\
&= \boldsymbol{\Lambda}^{-1/2}\mathbf{Q}'\hat{\boldsymbol{\Sigma}}\mathbf{Q}\boldsymbol{\Lambda}^{-1/2} \\
&= \boldsymbol{\Lambda}^{-1/2}\boldsymbol{\Lambda}\boldsymbol{\Lambda}^{-1/2} = \mathbf{I}
\end{aligned}
$$

Since $\hat{\boldsymbol{\Sigma}}^{-1/2} = \mathbf{Q}\boldsymbol{\Lambda}^{-1/2}\mathbf{Q}'$, we have $\mathbf{X}_c\hat{\boldsymbol{\Sigma}}^{-1/2} = \mathbf{W}\mathbf{Q}'$. The two tables are not equal in general: they differ by the orthogonal matrix $\mathbf{Q}'$ on the right, a rotation of the whitened coordinates. They are equal only if $\mathbf{W}\mathbf{Q}' = \mathbf{W}$, which (since $\mathbf{W}$ has independent columns) requires $\mathbf{Q} = \mathbf{I}$.

### Stretch

**16.13.** Write $\mathbf{x} = \sum_ia_i\mathbf{q}_i$ with $\sum_ia_i^2 = 1$ and $a_1^2 = \cos^2\theta$. Then $\mathbf{x}'\mathbf{A}\mathbf{x} = \sum_i\lambda_ia_i^2$, so

$$
\mathbf{x}'\mathbf{A}\mathbf{x} - \lambda_1 = \sum_ia_i^2(\lambda_i - \lambda_1) = \sum_{i\ge 2}a_i^2(\lambda_i - \lambda_1)
$$

because $\sum_ia_i^2 = 1$ lets us subtract $\lambda_1 = \sum_i\lambda_1a_i^2$. Each $\lvert\lambda_i - \lambda_1\rvert \le \lvert\lambda_i\rvert + \lvert\lambda_1\rvert \le 2\lvert\lambda_1\rvert$ and $\sum_{i\ge 2}a_i^2 = 1 - \cos^2\theta = \sin^2\theta$, so $\lvert\mathbf{x}'\mathbf{A}\mathbf{x} - \lambda_1\rvert \le 2\lvert\lambda_1\rvert\sin^2\theta$. For the power method, $\sin^2\theta_k \le \tan^2\theta_k \le (\lvert\lambda_2/\lambda_1\rvert)^{2k}\tan^2\theta_0$ by Theorem 16.12. So the eigenvalue error shrinks by the factor $(\lambda_2/\lambda_1)^2$ per step, twice the rate of the direction on a logarithmic scale.

**16.14.** For $\mathbf{A} = \begin{bmatrix} 1 & i \\ i & -1 \end{bmatrix}$:

$$
\mathbf{A}^2 = \begin{bmatrix} 1 + i^2 & i - i \\ i - i & i^2 + 1 \end{bmatrix} = \begin{bmatrix} 0 & 0 \\ 0 & 0 \end{bmatrix}
$$

while $\mathbf{A} \ne \mathbf{O}$. If $\mathbf{A} = \mathbf{S}\mathbf{D}\mathbf{S}^{-1}$ with $\mathbf{D}$ diagonal, then $\mathbf{A}^2 = \mathbf{S}\mathbf{D}^2\mathbf{S}^{-1} = \mathbf{O}$ forces $\mathbf{D}^2 = \mathbf{O}$, hence $\mathbf{D} = \mathbf{O}$ (a diagonal matrix with squares all zero), hence $\mathbf{A} = \mathbf{O}$, a contradiction. So $\mathbf{A}$ is not diagonalizable. In the proof of Theorem 16.2 the step that fails is $\mathbf{A}^{\mathsf{H}} = \mathbf{A}$: here $\mathbf{A}^{\mathsf{H}} = \begin{bmatrix} 1 & -i \\ -i & -1 \end{bmatrix} \ne \mathbf{A}$, so $\mathbf{v}^{\mathsf{H}}\mathbf{A}\mathbf{v} = (\mathbf{A}\mathbf{v})^{\mathsf{H}}\mathbf{v}$ is no longer available. Symmetry in the real sense is the property that matters, and for complex matrices the right condition is $\mathbf{A}^{\mathsf{H}} = \mathbf{A}$.

**16.15.** Let $\mathbf{u}$ be a unit vector with $\mathbf{u} \perp \mathbf{q}_1$. Write $\mathbf{u} = \sum_ia_i\mathbf{q}_i$ with $a_1 = \mathbf{q}_1'\mathbf{u} = 0$ and $\sum_{i\ge 2}a_i^2 = 1$. Then

$$
\mathbf{u}'\hat{\boldsymbol{\Sigma}}\mathbf{u} = \sum_{i\ge 2}\lambda_ia_i^2 \le \lambda_2\sum_{i\ge 2}a_i^2 = \lambda_2
$$

using $\lambda_i \le \lambda_2$ for $i \ge 2$, and equality holds at $\mathbf{u} = \pm\mathbf{q}_2$. So among all directions perpendicular to the first principal axis, the second principal axis is the one with the greatest variance. Because the scores along different axes are uncorrelated (Theorem 16.13), the second component describes the most variable direction that the first does not already carry.

### Coding Exercises

**16.C1.** The code draws the 200 matrices, symmetrizes them, and compares `eig` and `eigh`.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)

rng = np.random.default_rng(5)
max_imag, dev_eig, dev_eigh = 0.0, 0.0, 0.0
for _ in range(200):
    B = rng.normal(size=(6, 6))
    S = B + B.T
    vals, V = np.linalg.eig(S)
    V = V / np.linalg.norm(V, axis=0)
    max_imag = max(max_imag, np.abs(np.imag(vals)).max())
    dev_eig = max(dev_eig, np.linalg.norm(V.T @ V - np.eye(6)))
    _, Qh = np.linalg.eigh(S)
    dev_eigh = max(dev_eigh, np.linalg.norm(Qh.T @ Qh - np.eye(6)))
print(max_imag)
print(dev_eig, dev_eigh)
```

The imaginary parts are exactly $0$ here (NumPy returns real arrays when all computed eigenvalues are real), as Theorem 16.2 says. The worst orthogonality deviation over the 200 matrices is about $1.4 \times 10^{-14}$ for `eig` and $3.1 \times 10^{-15}$ for `eigh`. The routine `eig` does not use the symmetry, so orthogonality holds only to rounding, and it degrades most when two eigenvalues are close. The routine `eigh` is built to preserve orthogonality, and its deviation is a few times the machine precision.

**16.C2.** The matrices have top ratios $\lambda_2/\lambda_1 = 0.5$ and $0.9$.

```python
def make(eigs, Qm):
    return Qm @ np.diag(eigs) @ Qm.T

def steps_needed(A, q1, rng, tol=1e-8):
    x = rng.normal(size=A.shape[0])
    x = x / np.linalg.norm(x)
    def tan_ang(x):
        a = q1 @ x
        return np.linalg.norm(x - a * q1) / abs(a)
    t0 = tan_ang(x)
    k = 0
    while tan_ang(x) >= tol:
        x = A @ x
        x = x / np.linalg.norm(x)
        k += 1
    return k, t0

rng = np.random.default_rng(8)
Qm, _ = np.linalg.qr(rng.normal(size=(5, 5)))
for eigs in ([10, 5, 3, 2, 1], [10, 9, 3, 2, 1]):
    A = make(eigs, Qm)
    k, t0 = steps_needed(A, Qm[:, 0], rng)
    pred = np.log(1e-8 / t0) / np.log(eigs[1] / eigs[0])
    print(eigs[:2], k, round(pred, 1))
```

The predicted count is an upper bound from Theorem 16.12, so the observed number of steps is at most the prediction (and close to it, since the bound is nearly attained). The ratio $0.5$ takes $32$ steps (prediction $32.8$) and the ratio $0.9$ takes $176$ steps (prediction $181.6$). The cost per digit of accuracy scales like $1/\log(\lambda_1/\lambda_2)$, which is $6.6$ times larger for $0.9$ than for $0.5$. The observed factor is $5.5$ because the two runs also start from different random angles.

**16.C3.** The symmetric square root and the Cholesky factor both give whitened data with identity covariance, but different tables.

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
Xc = scores - scores.mean(axis=0)
w, V = np.linalg.eigh(cov)
root = V @ np.diag(np.sqrt(w)) @ V.T
inv_root = V @ np.diag(1 / np.sqrt(w)) @ V.T
L = np.linalg.cholesky(cov)
W_sym = Xc @ inv_root
W_chol = Xc @ np.linalg.inv(L.T)
print(np.cov(W_sym, rowvar=False))
print(np.cov(W_chol, rowvar=False))
print(np.allclose(W_sym, W_chol))
T = root @ np.linalg.inv(L.T)
print(np.allclose(W_chol, W_sym @ T))
print(np.allclose(T.T @ T, np.eye(4)))
```

Both covariance matrices print as the identity (up to rounding), the two whitened tables are not equal, and $\mathbf{T} = \hat{\boldsymbol{\Sigma}}^{1/2}(\mathbf{L}')^{-1}$ is orthogonal: $\mathbf{T}'\mathbf{T} = \mathbf{L}^{-1}\hat{\boldsymbol{\Sigma}}^{1/2}\hat{\boldsymbol{\Sigma}}^{1/2}(\mathbf{L}')^{-1} = \mathbf{L}^{-1}\mathbf{L}\mathbf{L}'(\mathbf{L}')^{-1} = \mathbf{I}$. Whitening is therefore only determined up to a rotation: the symmetric square root is the choice whose whitened coordinates stay closest to the original variables, and the Cholesky factor is the choice that is triangular.

### Numerical Checks of the Hand Computations

This block verifies the numbers in the warm-up and core solutions above.

```python
A1 = np.array([[1.0, 2.0], [2.0, -2.0]])
print(np.linalg.eigvalsh(A1))                       # -3, 2
q1v = np.array([2.0, 1.0]) / np.sqrt(5)
q2v = np.array([1.0, -2.0]) / np.sqrt(5)
print(np.allclose(2 * np.outer(q1v, q1v) - 3 * np.outer(q2v, q2v), A1))
print(np.linalg.eigvalsh(np.array([[1.0, 2.0], [2.0, 3.0]])), 2 + 5**0.5)
A3 = np.array([[3.0, 0, 0], [0, 2, 1], [0, 1, 2]])
E2 = np.array([[0, 0, 0], [0, 0.5, -0.5], [0, -0.5, 0.5]])
print(np.allclose(3 * (np.eye(3) - E2) + E2, A3))
A4 = np.array([[10.0, 6.0], [6.0, 10.0]])
R4 = np.array([[3.0, 1.0], [1.0, 3.0]])
print(np.allclose(R4 @ R4, A4))
print(np.allclose(A4 @ np.array([[5.0, -3], [-3, 5]]) / 32, np.eye(2)))
A5 = np.array([[4.0, 1.0], [1.0, 3.0]])
x = np.ones(2)
for _ in range(3):
    x_new = A5 @ x
    print(x_new, x_new[0] / x[0])
    x = x_new
print(np.linalg.eigvalsh(A5)[::-1])
print((7 - 5**0.5) / (7 + 5**0.5))
print(np.linalg.eigvalsh(np.array([[0.0, 3.0], [3.0, 0.0]]) + 4 * np.eye(2)))
for sigma in (0.0, 2.8, 5.5):
    d = np.sort(np.abs(np.array([1.0, 3.0, 7.0]) - sigma))
    print(sigma, d[0] / d[1])
Ac = np.array([[1, 1j], [1j, -1]])
print(np.allclose(Ac @ Ac, 0), np.allclose(Ac.conj().T, Ac))
```
