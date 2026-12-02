# Solutions to Chapter 21

Worked solutions to the exercises of Chapter 21, in the same order as the exercises. Try each exercise before you read its solution. The first code block checks the numeric answers of the math exercises.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)

x = np.array([2.0, -1, -2, 4])
print([np.linalg.norm(x, p) for p in (1, 2, np.inf)])
C = np.array([[1.0, -3, 2], [0, 4, -1], [2, 1, 1]])
print(np.linalg.norm(C, 1), np.linalg.norm(C, np.inf),
      np.linalg.norm(C, "fro"), np.sqrt(37))
A = np.array([[3.0, 0], [4, 5]])
print(np.linalg.norm(A, 1), np.linalg.norm(A, np.inf),
      np.linalg.svd(A, compute_uv=False), np.linalg.cond(A))
A4 = np.array([[4.0, 1, 0], [1, 5, 2], [0, 2, 6]])
print(np.linalg.eigvalsh(A4))
M = np.array([[.5, .2, .3], [.3, .6, .3], [.2, .2, .4]])
pi = np.array([9, 12, 7]) / 28
print(M.sum(axis=0), np.allclose(M @ pi, pi), pi)

def rates(A):
    D, L, U = np.diag(np.diag(A)), np.tril(A, -1), np.triu(A, 1)
    Gj = -np.linalg.solve(D, L + U)
    Ggs = -np.linalg.solve(D + L, U)
    return [np.abs(np.linalg.eigvals(G)).max() for G in (Gj, Ggs)]

print(rates(np.array([[4.0, 1], [2, 5]])), np.sqrt(0.1))
print(rates(np.array([[1.0, 2], [3, 1]])), np.sqrt(6))
print(rates(np.array([[3.0, 1], [1, 2]])), np.sqrt(1 / 6))
print((1e-3) ** 10, np.linalg.cond(1e-3 * np.eye(10)))
n = 50
th = np.pi / (n + 1)
T = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
print((1 + np.cos(th)) / (1 - np.cos(th)), np.linalg.cond(T))
y = np.array([1.0, 2, 4, 9, 11])
cs = np.linspace(0, 12, 1201)
print(cs[np.argmin([np.abs(y - c).sum() for c in cs])],
      cs[np.argmin([np.abs(y - c).max() for c in cs])], y.mean())
print(5 * 9 * 0.9 ** 8, 5 * 10 * 0.9 ** 9)
```

## Math Exercises

### Warm-Up

**21.1.** $\lVert\mathbf{x}\rVert_1 = 2 + 1 + 2 + 4 = 9$, $\lVert\mathbf{x}\rVert_2 = \sqrt{4 + 1 + 4 + 16} = 5$, $\lVert\mathbf{x}\rVert_\infty = 4$. With $n = 4$ and $\sqrt{n} = 2$ the chain of Theorem 21.5 reads $4 \le 5 \le 9 \le 10 \le 16$, which is true.

**21.2.** The absolute column sums are $1 + 0 + 2 = 3$, $3 + 4 + 1 = 8$, $2 + 1 + 1 = 4$, so $\lVert\mathbf{C}\rVert_1 = 8$. The absolute row sums are $6$, $5$, $4$, so $\lVert\mathbf{C}\rVert_\infty = 6$. The sum of squares is $1 + 9 + 4 + 0 + 16 + 1 + 4 + 1 + 1 = 37$, so $\lVert\mathbf{C}\rVert_F = \sqrt{37} \approx 6.083$.

**21.3.** The absolute column sums are $7$ and $5$, so $\lVert\mathbf{A}\rVert_1 = 7$, and the row sums are $3$ and $9$, so $\lVert\mathbf{A}\rVert_\infty = 9$. Next $\mathbf{A}'\mathbf{A} = \begin{bmatrix} 25 & 20 \\ 20 & 25 \end{bmatrix}$ has eigenvalues $25 \pm 20 = 45$ and $5$, so $\sigma_1 = \sqrt{45} = 3\sqrt{5} \approx 6.708$, $\sigma_2 = \sqrt{5} \approx 2.236$, and $\lVert\mathbf{A}\rVert_2 = 6.708$. Then $\kappa(\mathbf{A}) = \sigma_1/\sigma_2 = \sqrt{9} = 3$.

**21.4.** The discs are centered at $4$, $5$, $6$ with radii $1$, $3$, $2$, so they cover $[3, 5]$, $[2, 8]$, $[4, 8]$ on the real line. The matrix is symmetric, so its eigenvalues are real and lie in $[2, 8]$. All are positive, so the matrix is positive definite (Chapter 17). The code prints the eigenvalues $2.855$, $4.476$, $7.669$.

**21.5.** The equations $(\mathbf{M} - \mathbf{I})\boldsymbol{\pi} = \mathbf{0}$ are $-0.5\pi_1 + 0.2\pi_2 + 0.3\pi_3 = 0$, $0.3\pi_1 - 0.4\pi_2 + 0.3\pi_3 = 0$, $0.2\pi_1 + 0.2\pi_2 - 0.6\pi_3 = 0$. The third gives $\pi_3 = (\pi_1 + \pi_2)/3$. Substituting into the first, $-0.5\pi_1 + 0.2\pi_2 + 0.1\pi_1 + 0.1\pi_2 = -0.4\pi_1 + 0.3\pi_2 = 0$, so $\pi_2 = \tfrac43\pi_1$ and $\pi_3 = \tfrac13\bigl(1 + \tfrac43\bigr)\pi_1 = \tfrac79\pi_1$. The sum is $\pi_1(1 + \tfrac43 + \tfrac79) = \tfrac{28}{9}\pi_1 = 1$, so $\boldsymbol{\pi} = (9, 12, 7)'/28 \approx (0.321, 0.429, 0.25)'$. The smallest entry is $\delta = 0.2$ and $n = 3$, so $c = 1 - n\delta = 0.4$.

### Core

**21.6.** *Axioms.* $\lVert\mathbf{x}\rVert_\infty = \max_i\lvert x_i\rvert \ge 0$, and it is 0 only if every $\lvert x_i\rvert = 0$. Next $\lVert c\mathbf{x}\rVert_\infty = \max_i\lvert c\rvert\lvert x_i\rvert = \lvert c\rvert\lVert\mathbf{x}\rVert_\infty$. For each $i$, $\lvert x_i + y_i\rvert \le \lvert x_i\rvert + \lvert y_i\rvert \le \lVert\mathbf{x}\rVert_\infty + \lVert\mathbf{y}\rVert_\infty$, and taking the maximum over $i$ gives the triangle inequality. *Bounds.* If $\lvert x_j\rvert = \lVert\mathbf{x}\rVert_\infty$, then $\lVert\mathbf{x}\rVert_\infty^2 = x_j^2 \le \sum_i x_i^2 = \lVert\mathbf{x}\rVert_2^2$, with equality for $\mathbf{x} = \mathbf{e}_1$. Each term of $\sum_i x_i^2$ is at most $\lVert\mathbf{x}\rVert_\infty^2$, so $\lVert\mathbf{x}\rVert_2^2 \le n\lVert\mathbf{x}\rVert_\infty^2$, with equality for $\mathbf{x} = \mathbf{1}$.

**21.7.** For $\mathbf{A} = \begin{bmatrix} 4 & 1 \\ 2 & 5 \end{bmatrix}$ we have $\mathbf{D} = \operatorname{diag}(4, 5)$, $\mathbf{L} = \begin{bmatrix} 0 & 0 \\ 2 & 0 \end{bmatrix}$, $\mathbf{U} = \begin{bmatrix} 0 & 1 \\ 0 & 0 \end{bmatrix}$. Then $\mathbf{G}_{\text{J}} = -\mathbf{D}^{-1}(\mathbf{L} + \mathbf{U}) = \begin{bmatrix} 0 & -\tfrac14 \\ -\tfrac25 & 0 \end{bmatrix}$, whose characteristic polynomial is $\lambda^2 - \tfrac{1}{10}$, so $\rho(\mathbf{G}_{\text{J}}) = 1/\sqrt{10} \approx 0.316$, while $\lVert\mathbf{G}_{\text{J}}\rVert_\infty = 0.4$ is larger, as Theorem 21.13 allows. For Gauss-Seidel, $(\mathbf{D} + \mathbf{L})^{-1} = \begin{bmatrix} \tfrac14 & 0 \\ -\tfrac1{10} & \tfrac15 \end{bmatrix}$, and
$$
\mathbf{G}_{\text{GS}} = -(\mathbf{D} + \mathbf{L})^{-1}\mathbf{U} = -\begin{bmatrix} 0 & \tfrac14 \\ 0 & -\tfrac1{10} \end{bmatrix} = \begin{bmatrix} 0 & -\tfrac14 \\ 0 & \tfrac1{10} \end{bmatrix}
$$
with eigenvalues $0$ and $\tfrac1{10}$, so $\rho(\mathbf{G}_{\text{GS}}) = 0.1 = \rho(\mathbf{G}_{\text{J}})^2$. For $\mathbf{F} = \begin{bmatrix} 1 & 2 \\ 3 & 1 \end{bmatrix}$, $\mathbf{G}_{\text{J}} = \begin{bmatrix} 0 & -2 \\ -3 & 0 \end{bmatrix}$ has characteristic polynomial $\lambda^2 - 6$, so $\rho = \sqrt{6} \approx 2.449 > 1$ and Jacobi diverges. Exchanging the rows gives $\begin{bmatrix} 3 & 1 \\ 1 & 2 \end{bmatrix}$, strictly diagonally dominant ($3 > 1$, $2 > 1$), so both methods converge by Theorem 21.25; the Jacobi radius is $1/\sqrt{6} \approx 0.408$ and the Gauss-Seidel radius is $1/6$.

**21.8.** Let $s = \max_i\sum_j\lvert a_{ij}\rvert$. For any $\mathbf{x}$, $\lvert(\mathbf{A}\mathbf{x})_i\rvert \le \sum_j\lvert a_{ij}\rvert\lvert x_j\rvert \le \lVert\mathbf{x}\rVert_\infty\sum_j\lvert a_{ij}\rvert \le s\lVert\mathbf{x}\rVert_\infty$, so $\lVert\mathbf{A}\mathbf{x}\rVert_\infty \le s\lVert\mathbf{x}\rVert_\infty$ and $\lVert\mathbf{A}\rVert_\infty \le s$. If row $i^\ast$ attains $s$, let $x_j = 1$ when $a_{i^\ast j} \ge 0$ and $x_j = -1$ otherwise. Then $\lVert\mathbf{x}\rVert_\infty = 1$ and $(\mathbf{A}\mathbf{x})_{i^\ast} = \sum_j\lvert a_{i^\ast j}\rvert = s$, so $\lVert\mathbf{A}\mathbf{x}\rVert_\infty \ge s$. Hence equality.

**21.9.** By Theorem 21.9, $\lVert\mathbf{A}\rVert_2 = \sigma_1$. If $\mathbf{A} = \mathbf{U}\mathbf{D}\mathbf{V}'$ then $\mathbf{A}' = \mathbf{V}\mathbf{D}'\mathbf{U}'$ has the same nonzero singular values, so $\lVert\mathbf{A}'\rVert_2 = \lVert\mathbf{A}\rVert_2$. For orthogonal $\mathbf{Q}$, $(\mathbf{Q}\mathbf{A})'(\mathbf{Q}\mathbf{A}) = \mathbf{A}'\mathbf{Q}'\mathbf{Q}\mathbf{A} = \mathbf{A}'\mathbf{A}$, so the singular values agree. For the inequality, $\lVert\mathbf{A}\rVert_2^2 = \sigma_1^2 = \rho(\mathbf{A}'\mathbf{A})$, and by Theorem 21.13 and submultiplicativity, $\rho(\mathbf{A}'\mathbf{A}) \le \lVert\mathbf{A}'\mathbf{A}\rVert_\infty \le \lVert\mathbf{A}'\rVert_\infty\lVert\mathbf{A}\rVert_\infty$. The absolute row sums of $\mathbf{A}'$ are the absolute column sums of $\mathbf{A}$, so $\lVert\mathbf{A}'\rVert_\infty = \lVert\mathbf{A}\rVert_1$.

**21.10.** $\lVert\mathbf{A}\rVert_F^2 = \sum_{i,j}a_{ij}^2 = \operatorname{tr}(\mathbf{A}'\mathbf{A})$, which is the sum of the eigenvalues of $\mathbf{A}'\mathbf{A}$ (Chapter 15), namely $\sigma_1^2, \dots, \sigma_r^2$ and zeros. For the product, $(\mathbf{A}\mathbf{B})_{ij} = \mathbf{a}_{i\ast}'\mathbf{b}_{\ast j}$, so by Cauchy-Schwarz $(\mathbf{A}\mathbf{B})_{ij}^2 \le \lVert\mathbf{a}_{i\ast}\rVert_2^2\lVert\mathbf{b}_{\ast j}\rVert_2^2$. Summing over $i$ and $j$ gives $\lVert\mathbf{A}\mathbf{B}\rVert_F^2 \le \bigl(\sum_i\lVert\mathbf{a}_{i\ast}\rVert_2^2\bigr)\bigl(\sum_j\lVert\mathbf{b}_{\ast j}\rVert_2^2\bigr) = \lVert\mathbf{A}\rVert_F^2\lVert\mathbf{B}\rVert_F^2$.

**21.11.** If $(\mathbf{I} - \mathbf{A})\mathbf{x} = \mathbf{0}$, then $\mathbf{x} = \mathbf{A}\mathbf{x}$ and $\lVert\mathbf{x}\rVert \le \lVert\mathbf{A}\rVert\lVert\mathbf{x}\rVert$, which forces $\mathbf{x} = \mathbf{0}$ since $\lVert\mathbf{A}\rVert < 1$. So $\mathbf{I} - \mathbf{A}$ is invertible. Let $\mathbf{S}_K = \sum_{k=0}^K\mathbf{A}^k$. Then $(\mathbf{I} - \mathbf{A})\mathbf{S}_K = \mathbf{I} - \mathbf{A}^{K+1}$ by cancelling the telescoping terms. Since $\lVert\mathbf{A}^k\rVert \le \lVert\mathbf{A}\rVert^k$ and $\sum_k\lVert\mathbf{A}\rVert^k$ converges, $\mathbf{S}_K$ converges (entrywise, since entries are bounded by the norm in the $\infty$-norm up to a constant) to some $\mathbf{S}$, and $\mathbf{A}^{K+1} \to \mathbf{O}$. Taking limits, $(\mathbf{I} - \mathbf{A})\mathbf{S} = \mathbf{I}$, so $\mathbf{S} = (\mathbf{I} - \mathbf{A})^{-1}$. Finally $\lVert\mathbf{S}_K\rVert \le \sum_{k=0}^K\lVert\mathbf{A}\rVert^k \le 1/(1 - \lVert\mathbf{A}\rVert)$, and the bound passes to the limit.

**21.12.** $\kappa(c\mathbf{A}) = \lVert c\mathbf{A}\rVert\lVert c^{-1}\mathbf{A}^{-1}\rVert = \lvert c\rvert\lvert c\rvert^{-1}\lVert\mathbf{A}\rVert\lVert\mathbf{A}^{-1}\rVert = \kappa(\mathbf{A})$. Also $\kappa(\mathbf{A}\mathbf{B}) = \lVert\mathbf{A}\mathbf{B}\rVert\lVert\mathbf{B}^{-1}\mathbf{A}^{-1}\rVert \le \lVert\mathbf{A}\rVert\lVert\mathbf{B}\rVert\lVert\mathbf{B}^{-1}\rVert\lVert\mathbf{A}^{-1}\rVert = \kappa(\mathbf{A})\kappa(\mathbf{B})$. An orthogonal $\mathbf{Q}$ has $\mathbf{Q}'\mathbf{Q} = \mathbf{I}$, so every singular value is 1 and $\kappa_2 = 1/1 = 1$. For $10^{-3}\mathbf{I}_{10}$ the determinant is $10^{-30}$, tiny, but the matrix is a multiple of the identity, so $\kappa = 1$: a solve with it is perfectly accurate. The determinant changes with the scale of the matrix, while $\kappa$ does not.

**21.13.** The trace is $2 - a - b$ and the determinant is $(1 - a)(1 - b) - ab = 1 - a - b$. The eigenvalues solve $\lambda^2 - (2 - a - b)\lambda + (1 - a - b) = 0$, which factors as $(\lambda - 1)(\lambda - (1 - a - b))$. For stationarity, $\mathbf{M}(b, a)' = \bigl((1-a)b + ba,\ ab + (1-b)a\bigr)' = (b, a)'$, and dividing by $a + b$ keeps this true. If $\mathbf{1}'\mathbf{x}_0 = 1$, then $\mathbf{e}_0 = \mathbf{x}_0 - \boldsymbol{\pi}$ has sum zero, so $\mathbf{e}_0 = t(1, -1)'$. And $\mathbf{M}(1, -1)' = (1 - a - b,\ a - 1 + b)' = (1 - a - b)(1, -1)'$. So each step multiplies the error by $1 - a - b$, whose absolute value is below 1 because $0 < a + b < 2$.

**21.14.** Since $\mathbf{1}'\mathbf{M} = \mathbf{1}'$, $\mathbf{1}'\mathbf{v}\cdot\lambda = \mathbf{1}'\mathbf{M}\mathbf{v} = \mathbf{1}'\mathbf{v}$, so $(1 - \lambda)\mathbf{1}'\mathbf{v} = 0$ and $\mathbf{1}'\mathbf{v} = 0$ because $\lambda \ne 1$. The contraction step in the proof of Theorem 21.22 applies to every real vector with sum zero, so $\lvert\lambda\rvert\lVert\mathbf{v}\rVert_1 = \lVert\mathbf{M}\mathbf{v}\rVert_1 \le (1 - n\delta)\lVert\mathbf{v}\rVert_1$. Dividing by $\lVert\mathbf{v}\rVert_1 > 0$ gives $\lvert\lambda\rvert \le 1 - n\delta$.

### Stretch

**21.15.** The entries of $\mathbf{G}_\alpha = \alpha\mathbf{M} + \tfrac{1-\alpha}{n}\mathbf{1}\mathbf{1}'$ are $\alpha m_{ij} + \tfrac{1-\alpha}{n} \ge \tfrac{1-\alpha}{n}$, and each column sums to $\alpha\cdot1 + n\cdot\tfrac{1-\alpha}{n} = 1$. The column sums of $\alpha\mathbf{M}$ are $\alpha$, so $\lVert\alpha\mathbf{M}\rVert_1 = \alpha < 1$, and Exercise 21.11 gives that $\mathbf{I} - \alpha\mathbf{M}$ is invertible with inverse $\sum_k\alpha^k\mathbf{M}^k$. By Theorem 21.24, $\boldsymbol{\pi} = \tfrac{1-\alpha}{n}(\mathbf{I} - \alpha\mathbf{M})^{-1}\mathbf{1} = \tfrac{1-\alpha}{n}\sum_{k\ge0}\alpha^k\mathbf{M}^k\mathbf{1}$. In words: $\tfrac1n\mathbf{1}$ is a crowd spread evenly over the pages, as just after a random jump. Then $\mathbf{M}^k$ applied to it is the crowd after $k$ link clicks, and $(1 - \alpha)\alpha^k$ is the share of surfers whose last jump was $k$ steps ago. PageRank is the average of the crowd after $k$ clicks, weighted by that share.

**21.16.** Fix $j$ and let $a = i j\theta$ and $b = j\theta$. Row $i$ of $\mathbf{T}\mathbf{v}_j$ is $-\sin((i-1)j\theta) + 2\sin(ij\theta) - \sin((i+1)j\theta) = 2\sin a - [\sin(a - b) + \sin(a + b)] = 2\sin a - 2\sin a\cos b = (2 - 2\cos j\theta)\sin(ij\theta)$. For $i = 1$ the missing term would be $\sin 0 = 0$, and for $i = n$ it would be $\sin((n+1)j\theta) = \sin(j\pi) = 0$, so the boundary rows follow the same formula. The vectors $\mathbf{v}_j$ are nonzero, so the eigenvalues are $\lambda_j = 2 - 2\cos j\theta$, $j = 1, \dots, n$. Since $\mathbf{D} = 2\mathbf{I}$, $\mathbf{G}_{\text{J}} = \mathbf{I} - \tfrac12\mathbf{T}$ has eigenvalues $1 - \lambda_j/2 = \cos j\theta$. These run from $\cos\theta$ down to $\cos n\theta = \cos(\pi - \theta) = -\cos\theta$, so $\rho(\mathbf{G}_{\text{J}}) = \cos\theta$. The matrix $\mathbf{T}$ is symmetric positive definite, so its singular values are its eigenvalues, with $\lambda_{\max} = 2 + 2\cos\theta$ and $\lambda_{\min} = 2 - 2\cos\theta$, and $\kappa_2(\mathbf{T}) = (1 + \cos\theta)/(1 - \cos\theta)$. For $n = 50$ this is $1053.5$, matching `np.linalg.cond(T)`.

**21.17.** For $c$ not equal to a data value, the derivative of $\sum_i\lvert y_i - c\rvert$ is $\#\{y_i < c\} - \#\{y_i > c\}$. With sorted data $1, 2, 4, 9, 11$ the slope is $-5, -3, -1$ on the intervals left of 1, $(1,2)$, $(2,4)$, then $+1$ on $(4, 9)$, $+3$, $+5$. The slope changes sign at 4, so the minimum is at the median, $c = 4$, with value $17$. For the maximum, $\max_i\lvert y_i - c\rvert = \max(c - 1, 11 - c)$, because only the smallest and largest values matter. The first term rises and the second falls with $c$, so the maximum is smallest where they are equal, $c = 6$, the midrange, with value 5. The mean is $5.4$, between the median and the midrange. The grid search in the code returns $4.0$, $6.0$, and the mean $5.4$.

**21.18.** For $k = 1$ the formula is $\mathbf{A}$. If it holds for $k$, then $\mathbf{A}^{k+1} = \mathbf{A}^k\mathbf{A}$ has diagonal entries $\lambda^{k+1}$, lower left entry $0$, and upper right entry $\lambda^k a + ak\lambda^{k-1}\lambda = a(k+1)\lambda^k$, which is the formula for $k + 1$. Both $\lambda^k \to 0$ and, for $u_k = ak\lambda^{k-1}$, the ratio $u_{k+1}/u_k = \lambda(k+1)/k \to \lambda < 1$, so the series $\sum u_k$ converges by the ratio test and its terms tend to 0. Hence $\mathbf{A}^k \to \mathbf{O}$. The ratio $u_{k+1}/u_k \ge 1$ exactly when $k \le \lambda/(1 - \lambda)$, so $u_k$ increases until about $k = \lambda/(1-\lambda)$ and then decreases. For $\lambda = 0.9$ this is $k = 9$, where the ratio is exactly 1 and $u_9 = u_{10}$. With $a = 5$ this is $5\cdot9\cdot0.9^8 = 19.371$, the corner entry of Example 21.1.

## Coding Exercises

**21.C1.** The code checks the four statements on 500 random matrices. For (c), the disc centers are the diagonal entries and the radii are the off-diagonal absolute row sums.

```python
rng = np.random.default_rng(11)
ok = np.zeros(4, dtype=int)
for _ in range(500):
    A = rng.normal(size=(6, 6))
    col, row = np.abs(A).sum(axis=0).max(), np.abs(A).sum(axis=1).max()
    s1 = np.linalg.svd(A, compute_uv=False)[0]
    ok[0] += (np.isclose(col, np.linalg.norm(A, 1))
              and np.isclose(row, np.linalg.norm(A, np.inf))
              and np.isclose(s1, np.linalg.norm(A, 2)))
    ev = np.linalg.eigvals(A)
    ok[1] += np.abs(ev).max() <= min(col, row, s1) + 1e-12
    cen = np.diag(A)
    rad = np.abs(A).sum(axis=1) - np.abs(cen)
    ok[2] += all((np.abs(e - cen) <= rad + 1e-12).any() for e in ev)
    k1, k2 = np.linalg.cond(A.T @ A), np.linalg.cond(A) ** 2
    ok[3] += abs(k1 - k2) <= 1e-6 * k2
print(ok)
```

The output is `[500 500 500 500]`: every check passes for every matrix.

**21.C2.** The routines are the ones of Section 21.8.3, reduced to return the step count only. The stopping rule is a relative residual below $10^{-8}$.

```python
def rel_res(A, b, x):
    return np.linalg.norm(b - A @ x) / np.linalg.norm(b)

def jacobi(A, b, tol=1e-8, maxit=200000):
    d = np.diag(A)
    x = np.zeros(len(b))
    for k in range(1, maxit + 1):
        x = (b - A @ x + d * x) / d
        if rel_res(A, b, x) < tol:
            break
    return k

def sor(A, b, omega=1.0, tol=1e-8, maxit=200000):
    n = len(b)
    x = np.zeros(n)
    for k in range(1, maxit + 1):
        for i in range(n):
            s = A[i, :i] @ x[:i] + A[i, i + 1:] @ x[i + 1:]
            x[i] = (1 - omega) * x[i] + omega * (b[i] - s) / A[i, i]
        if rel_res(A, b, x) < tol:
            break
    return k

def cg(A, b, tol=1e-8):
    x, r = np.zeros(len(b)), b.copy()
    p, rr = r.copy(), r @ r
    for k in range(1, len(b) + 1):
        Ap = A @ p
        a = rr / (p @ Ap)
        x = x + a * p
        r = r - a * Ap
        rn = r @ r
        if np.sqrt(rn) / np.linalg.norm(b) < tol:
            break
        p = r + (rn / rr) * p
        rr = rn
    return k

rng = np.random.default_rng(2)
print("n  Jacobi  GS  SOR  CG  CG(random)")
for n in (10, 20, 40, 80):
    h = 1 / (n + 1)
    T = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    b = 16 * h**2 * np.ones(n)
    w = 2 / (1 + np.sin(np.pi * h))
    print(n, jacobi(T, b), sor(T, b, 1.0), sor(T, b, w), cg(T, b),
          cg(T, rng.normal(size=n)))
```

The table is

| $n$ | Jacobi | Gauss-Seidel | SOR | CG | CG, random $\mathbf{b}$ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 10 | 444 | 223 | 40 | 5 | 10 |
| 20 | 1633 | 818 | 78 | 10 | 20 |
| 40 | 6238 | 3120 | 152 | 20 | 40 |
| 80 | 24354 | 12178 | 300 | 40 | 80 |

When $n$ doubles, the Jacobi and Gauss-Seidel counts grow by a factor of about $4$ (like $n^2$), the SOR count roughly doubles (like $n$), and the CG count doubles (also like $n$ here). Gauss-Seidel needs half the steps of Jacobi throughout. CG takes $n/2$ steps for the constant source, because the source involves only $n/2$ distinct eigenvalues, and $n$ steps for a random right-hand side, which involves all of them.

**21.C3.** A link from page $j$ to page $i$ is entry $(i, j)$ of the link matrix. The second `fill_diagonal` removes the self-link created when a column of zeros is replaced by ones, so a page with no links out links to every other page.

```python
rng = np.random.default_rng(4)
N = 30
Lk = (rng.random((N, N)) < 0.1).astype(float)
np.fill_diagonal(Lk, 0)
Lk[:, Lk.sum(axis=0) == 0] = 1.0
np.fill_diagonal(Lk, 0)
M30 = Lk / Lk.sum(axis=0)
alpha = 0.85
G30 = alpha * M30 + (1 - alpha) / N * np.ones((N, N))
pi30 = np.linalg.solve(np.eye(N) - alpha * M30,
                       (1 - alpha) / N * np.ones(N))
x = np.full(N, 1 / N)
for k in range(1, 1000):
    x = G30 @ x
    if np.abs(x - pi30).sum() < 1e-10:
        break
print(np.argsort(-pi30)[:5], np.round(np.sort(pi30)[::-1][:5], 4))
print(k, np.ceil(np.log(2 / 1e-10) / np.log(1 / alpha)), np.allclose(x, pi30))
```

The five top-ranked pages (numbered from 0) are 17, 12, 28, 2, 29, with ranks $0.100$, $0.073$, $0.069$, $0.067$, $0.049$. The power iteration reaches $10^{-10}$ in 37 steps, far below the guaranteed bound $\lceil\ln(2\cdot10^{10})/\ln(1/0.85)\rceil = 146$ steps from $2\alpha^k \le 10^{-10}$ (the true rate is the second eigenvalue of $\mathbf{G}_\alpha$, which is smaller than $\alpha$), and it agrees with the linear-system solution.
