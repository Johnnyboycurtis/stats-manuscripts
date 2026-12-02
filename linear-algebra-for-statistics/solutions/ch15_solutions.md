# Solutions to Chapter 15

Worked solutions to the exercises of Chapter 15, in the same order as the exercises. Try each exercise before you read its solution.

## Math Exercises

### Warm-Up

**15.1.** The characteristic polynomial is $p_{\mathbf{A}}(\lambda) = (1 - \lambda)(2 - \lambda) - 6 = \lambda^2 - 3\lambda - 4 = (\lambda - 4)(\lambda + 1)$, so the eigenvalues are $4$ and $-1$. For $\lambda = 4$, $\mathbf{A} - 4\mathbf{I} = \begin{bmatrix} -3 & 2 \\ 3 & -2 \end{bmatrix}$ has null vector $(2, 3)'$. For $\lambda = -1$, $\mathbf{A} + \mathbf{I} = \begin{bmatrix} 2 & 2 \\ 3 & 3 \end{bmatrix}$ has null vector $(1, -1)'$. To write $(3, 2)' = a(2, 3)' + b(1, -1)'$ we solve $2a + b = 3$ and $3a - b = 2$. Adding gives $5a = 5$, so $a = 1$ and $b = 1$. Then

$$
\mathbf{A}^3\begin{bmatrix} 3 \\ 2 \end{bmatrix} = 4^3\begin{bmatrix} 2 \\ 3 \end{bmatrix} + (-1)^3\begin{bmatrix} 1 \\ -1 \end{bmatrix} = \begin{bmatrix} 128 - 1 \\ 192 + 1 \end{bmatrix} = \begin{bmatrix} 127 \\ 193 \end{bmatrix}
$$

Directly, $\mathbf{A}(3, 2)' = (7, 13)'$, then $\mathbf{A}(7, 13)' = (33, 47)'$, then $\mathbf{A}(33, 47)' = (127, 193)'$.

**15.2.** The matrix is triangular, so the eigenvalues are the diagonal entries: $2$ with algebraic multiplicity $2$ and $-1$ with algebraic multiplicity $1$. For $\lambda = 2$, $\mathbf{A} - 2\mathbf{I} = \begin{bmatrix} 0 & 1 & 5 \\ 0 & 0 & 7 \\ 0 & 0 & -3 \end{bmatrix}$ has rank $2$ (the first column is zero, and the other two columns are independent), so the geometric multiplicity is $3 - 2 = 1$. For $\lambda = -1$ the geometric multiplicity is at least $1$ and at most the algebraic multiplicity $1$ (Theorem 15.10), so it is $1$. There are only $1 + 1 = 2$ independent eigenvectors in total, fewer than $3$, so $\mathbf{A}$ is not diagonalizable.

**15.3.** $p_{\mathbf{A}}(\lambda) = (1 - \lambda)^2 + 4$, which is zero when $1 - \lambda = \pm 2i$, so $\lambda = 1 \pm 2i$. For $\lambda = 1 + 2i$, $\mathbf{A} - \lambda\mathbf{I} = \begin{bmatrix} -2i & -2 \\ 2 & -2i \end{bmatrix}$. The first row gives $-2i\,v_1 - 2v_2 = 0$, so $v_2 = -i\,v_1$. Take $\mathbf{v} = (1, -i)'$. The second row checks: $2\cdot 1 + (-2i)(-i) = 2 + 2i^2 = 0$. For $\lambda = 1 - 2i$ the same steps give $v_2 = i\,v_1$ and $\mathbf{v} = (1, i)'$. The two eigenvalues are conjugates and so are the eigenvectors.

**15.4.** The eigenvalues satisfy $\lambda_1 + \lambda_2 = 5$ and $\lambda_1\lambda_2 = 6$, so they are the roots of $\lambda^2 - 5\lambda + 6 = (\lambda - 2)(\lambda - 3)$. For $\lambda = 2$, $\mathbf{A} - 2\mathbf{I} = \begin{bmatrix} 2 & -2 \\ 1 & -1 \end{bmatrix}$ has null vector $(1, 1)'$. For $\lambda = 3$, $\mathbf{A} - 3\mathbf{I} = \begin{bmatrix} 1 & -2 \\ 1 & -2 \end{bmatrix}$ has null vector $(2, 1)'$. So

$$
\mathbf{V} = \begin{bmatrix} 1 & 2 \\ 1 & 1 \end{bmatrix}, \quad \boldsymbol{\Lambda} = \begin{bmatrix} 2 & 0 \\ 0 & 3 \end{bmatrix}, \quad \mathbf{V}^{-1} = \begin{bmatrix} -1 & 2 \\ 1 & -1 \end{bmatrix}
$$

since $\det(\mathbf{V}) = -1$. Then

$$
\mathbf{A}^k = \begin{bmatrix} 1 & 2 \\ 1 & 1 \end{bmatrix}\begin{bmatrix} 2^k & 0 \\ 0 & 3^k \end{bmatrix}\begin{bmatrix} -1 & 2 \\ 1 & -1 \end{bmatrix} = \begin{bmatrix} -2^k + 2\cdot 3^k & 2\cdot 2^k - 2\cdot 3^k \\ -2^k + 3^k & 2\cdot 2^k - 3^k \end{bmatrix}
$$

At $k = 1$: $\begin{bmatrix} -2 + 6 & 4 - 6 \\ -2 + 3 & 4 - 3 \end{bmatrix} = \begin{bmatrix} 4 & -2 \\ 1 & 1 \end{bmatrix} = \mathbf{A}$.

**15.5.** $\operatorname{tr}(\mathbf{A}) = 3$, $\det(\mathbf{A}) = 2 - 6 = -4$, and $\mathbf{A}^2 = \begin{bmatrix} 1 + 6 & 2 + 4 \\ 3 + 6 & 6 + 4 \end{bmatrix} = \begin{bmatrix} 7 & 6 \\ 9 & 10 \end{bmatrix}$. Then

$$
\mathbf{A}^2 - 3\mathbf{A} - 4\mathbf{I} = \begin{bmatrix} 7 - 3 - 4 & 6 - 6 \\ 9 - 9 & 10 - 6 - 4 \end{bmatrix} = \mathbf{O}
$$

Rewrite as $\mathbf{A}(\mathbf{A} - 3\mathbf{I}) = 4\mathbf{I}$, so $\mathbf{A}^{-1} = \tfrac{1}{4}(\mathbf{A} - 3\mathbf{I}) = \tfrac{1}{4}\begin{bmatrix} -2 & 2 \\ 3 & -1 \end{bmatrix}$. Check: the first row of $\mathbf{A}\cdot\tfrac{1}{4}(\mathbf{A} - 3\mathbf{I})$ is $\tfrac{1}{4}(-2 + 6,\ 2 - 2) = (1, 0)$ and the second row is $\tfrac{1}{4}(-6 + 6,\ 6 - 2) = (0, 1)$.

### Core

**15.6.** (a) $\det(\mathbf{A}' - \lambda\mathbf{I}) = \det((\mathbf{A} - \lambda\mathbf{I})') = \det(\mathbf{A} - \lambda\mathbf{I})$, using $\mathbf{I}' = \mathbf{I}$ and $\det(\mathbf{M}') = \det(\mathbf{M})$ (Chapter 14). Equal characteristic polynomials have equal roots. (b) Let $\mathbf{A} = \begin{bmatrix} 1 & 1 \\ 0 & 2 \end{bmatrix}$. For $\lambda = 1$, $\mathbf{A} - \mathbf{I} = \begin{bmatrix} 0 & 1 \\ 0 & 1 \end{bmatrix}$ has null vector $(1, 0)'$. But $\mathbf{A}' - \mathbf{I} = \begin{bmatrix} 0 & 0 \\ 1 & 1 \end{bmatrix}$ has null vector $(1, -1)'$, which is not a multiple of $(1, 0)'$.

**15.7.** (a) Induction: $\mathbf{A}^{k+1}\mathbf{v} = \mathbf{A}(\lambda^k\mathbf{v}) = \lambda^k\mathbf{A}\mathbf{v} = \lambda^{k+1}\mathbf{v}$, and $\mathbf{A}^0\mathbf{v} = \mathbf{v} = \lambda^0\mathbf{v}$. For $q(\lambda) = c_0 + \dots + c_d\lambda^d$, $q(\mathbf{A})\mathbf{v} = \sum_j c_j\mathbf{A}^j\mathbf{v} = \sum_j c_j\lambda^j\mathbf{v} = q(\lambda)\mathbf{v}$. (b) If $\lambda = 0$ then $\mathbf{A}\mathbf{v} = \mathbf{0}$ with $\mathbf{v} \ne \mathbf{0}$, so $\mathbf{A}$ is singular. So $\lambda \ne 0$, and multiplying $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ by $\lambda^{-1}\mathbf{A}^{-1}$ gives $\lambda^{-1}\mathbf{v} = \mathbf{A}^{-1}\mathbf{v}$. (c) By part (a), $\mathbf{0} = \mathbf{A}^m\mathbf{v} = \lambda^m\mathbf{v}$ with $\mathbf{v} \ne \mathbf{0}$, so $\lambda^m = 0$ and $\lambda = 0$. Every eigenvalue is $0$.

**15.8.** Suppose $\sum_i a_i\mathbf{u}_i + \sum_j b_j\mathbf{w}_j = \mathbf{0}$, where the $\mathbf{u}_i$ form $\mathcal{B}_1$ and the $\mathbf{w}_j$ form $\mathcal{B}_2$. Put $\mathbf{x} = \sum_i a_i\mathbf{u}_i$, in the first eigenspace, and $\mathbf{y} = \sum_j b_j\mathbf{w}_j$, in the second. Then $\mathbf{x} + \mathbf{y} = \mathbf{0}$. If $\mathbf{x} \ne \mathbf{0}$, then $\mathbf{y} = -\mathbf{x} \ne \mathbf{0}$ as well, and $\mathbf{x}$, $\mathbf{y}$ are eigenvectors for distinct eigenvalues that are dependent. That contradicts Theorem 15.9. So $\mathbf{x} = \mathbf{y} = \mathbf{0}$. Since $\mathcal{B}_1$ and $\mathcal{B}_2$ are each independent, all $a_i$ and $b_j$ are $0$.

**15.9.** (a) If $b = 0$ the matrix is already diagonal. If $b \ne 0$, the only eigenvalue is $a$, with algebraic multiplicity $2$, and $\mathbf{A} - a\mathbf{I} = \begin{bmatrix} 0 & b \\ 0 & 0 \end{bmatrix}$ has rank $1$. The eigenspace is one-dimensional, so there is no pair of independent eigenvectors, and by Theorem 15.13 the matrix is not diagonalizable. (b) If $\mathbf{A}$ is diagonalizable with both eigenvalues equal to $\lambda$, then $\boldsymbol{\Lambda} = \lambda\mathbf{I}$ and $\mathbf{A} = \mathbf{V}(\lambda\mathbf{I})\mathbf{V}^{-1} = \lambda\mathbf{V}\mathbf{V}^{-1} = \lambda\mathbf{I}$. Conversely $\lambda\mathbf{I}$ is diagonal.

**15.10.** The recurrence gives $(u_{k+1}, u_k)' = \begin{bmatrix} 1 & 2 \\ 1 & 0 \end{bmatrix}(u_k, u_{k-1})'$, so $\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 1 & 0 \end{bmatrix}$ and $(u_{k+1}, u_k)' = \mathbf{A}^k(u_1, u_0)' = \mathbf{A}^k(1, 0)'$. We have $p_{\mathbf{A}}(\lambda) = \lambda^2 - \lambda - 2 = (\lambda - 2)(\lambda + 1)$. A vector $(\lambda, 1)'$ is an eigenvector when $\lambda^2 = \lambda + 2$, which holds for both roots, because $\mathbf{A}(\lambda, 1)' = (\lambda + 2, \lambda)'$. So $\mathbf{V} = \begin{bmatrix} 2 & -1 \\ 1 & 1 \end{bmatrix}$ with $\det(\mathbf{V}) = 3$ and $\mathbf{V}^{-1} = \tfrac{1}{3}\begin{bmatrix} 1 & 1 \\ -1 & 2 \end{bmatrix}$. Then $\mathbf{V}^{-1}(1, 0)' = \tfrac{1}{3}(1, -1)'$ and

$$
\begin{bmatrix} u_{k+1} \\ u_k \end{bmatrix} = \mathbf{V}\boldsymbol{\Lambda}^k\mathbf{V}^{-1}\begin{bmatrix} 1 \\ 0 \end{bmatrix} = \frac{1}{3}\left(2^k\begin{bmatrix} 2 \\ 1 \end{bmatrix} - (-1)^k\begin{bmatrix} -1 \\ 1 \end{bmatrix}\right)
$$

The second entry gives $u_k = \tfrac{1}{3}\left(2^k - (-1)^k\right)$. Check: $u_2 = (4 - 1)/3 = 1 = u_1 + 2u_0$, and $u_3 = (8 + 1)/3 = 3 = u_2 + 2u_1$.

**15.11.** The trace is $1.5$ and the determinant is $0.56 - 0.06 = 0.5$, so $p_{\mathbf{A}}(\lambda) = \lambda^2 - 1.5\lambda + 0.5 = (\lambda - 1)(\lambda - 0.5)$. For $\lambda = 1$, $\mathbf{A} - \mathbf{I} = \begin{bmatrix} -0.3 & 0.2 \\ 0.3 & -0.2 \end{bmatrix}$ has null vector $(2, 3)'$. For $\lambda = 0.5$, $\mathbf{A} - 0.5\mathbf{I} = \begin{bmatrix} 0.2 & 0.2 \\ 0.3 & 0.3 \end{bmatrix}$ has null vector $(1, -1)'$. Write the start as $\mathbf{x}_0 = a(2, 3)' + b(1, -1)'$. Adding the two entries gives $1 = 5a$ (the entries of $\mathbf{x}_0$ sum to $1$ and those of $(1, -1)'$ sum to $0$), so $a = 0.2$. Then $\mathbf{x}_k = 0.2(2, 3)' + b\,0.5^k(1, -1)'$ and $\mathbf{x}_k \to (0.4, 0.6)'$ for every start. For $\mathbf{x}_0 = (1, 0)'$, the first entry gives $0.4 + b = 1$, so $b = 0.6$, and the first entry of $\mathbf{x}_k$ is $0.4 + 0.6\cdot 0.5^k$. We need $0.6\cdot 0.5^k < 0.001$. At $k = 9$ it is $0.6/512 \approx 0.00117$, too big. At $k = 10$ it is $0.6/1024 \approx 0.00059$. The smallest $k$ is $10$.

**15.12.** Here $\operatorname{tr}(\mathbf{A}) = 4$ and $\det(\mathbf{A}) = 3 + 1 = 4$, so $p_{\mathbf{A}}(\lambda) = (\lambda - 2)^2$. The vector $\mathbf{q}_1 = (1, 1)'/\sqrt 2$ is an eigenvector: $\mathbf{A}(1, 1)' = (2, 2)'$. Complete it with $\mathbf{q}_2 = (1, -1)'/\sqrt 2$, so $\mathbf{Q} = \tfrac{1}{\sqrt 2}\begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}$. Since $\mathbf{A}(1, -1)' = (0, -4)'$,

$$
\mathbf{A}\mathbf{Q} = \frac{1}{\sqrt 2}\begin{bmatrix} 2 & 0 \\ 2 & -4 \end{bmatrix}, \qquad
\mathbf{Q}'\mathbf{A}\mathbf{Q} = \frac{1}{2}\begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}\begin{bmatrix} 2 & 0 \\ 2 & -4 \end{bmatrix} = \frac{1}{2}\begin{bmatrix} 4 & -4 \\ 0 & 4 \end{bmatrix} = \begin{bmatrix} 2 & -2 \\ 0 & 2 \end{bmatrix}
$$

So $\mathbf{R} = \begin{bmatrix} 2 & -2 \\ 0 & 2 \end{bmatrix}$ and $\mathbf{A} = \mathbf{Q}\mathbf{R}\mathbf{Q}'$. The diagonal of $\mathbf{R}$ holds the eigenvalues $2, 2$.

### Stretch

**15.13.** (a) With $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$, $\mathbf{A}^j = \mathbf{V}\boldsymbol{\Lambda}^j\mathbf{V}^{-1}$ for every $j$, so $p_{\mathbf{A}}(\mathbf{A}) = \mathbf{V}\,p_{\mathbf{A}}(\boldsymbol{\Lambda})\,\mathbf{V}^{-1}$. The matrix $p_{\mathbf{A}}(\boldsymbol{\Lambda})$ is diagonal with entries $p_{\mathbf{A}}(\lambda_i) = 0$ (Theorem 15.5), so it is $\mathbf{O}$ and so is $p_{\mathbf{A}}(\mathbf{A})$. (b) With $\mathbf{A}^2 = \begin{bmatrix} a^2 + bc & ab + bd \\ ac + cd & bc + d^2 \end{bmatrix}$ and $(a + d)\mathbf{A} = \begin{bmatrix} a^2 + ad & ab + bd \\ ac + cd & ad + d^2 \end{bmatrix}$,

$$
\mathbf{A}^2 - (a + d)\mathbf{A} = \begin{bmatrix} bc - ad & 0 \\ 0 & bc - ad \end{bmatrix} = -(ad - bc)\mathbf{I}
$$

which gives the claim. Then $\mathbf{A}\big((a + d)\mathbf{I} - \mathbf{A}\big) = (ad - bc)\mathbf{I}$, so for $ad - bc \ne 0$,

$$
\mathbf{A}^{-1} = \frac{1}{ad - bc}\big((a + d)\mathbf{I} - \mathbf{A}\big) = \frac{1}{ad - bc}\begin{bmatrix} d & -b \\ -c & a \end{bmatrix}
$$

**15.14.** Let $\mu_1, \dots, \mu_r$ be the distinct eigenvalues, with algebraic multiplicities $m_i$ (so $\sum m_i = n$) and geometric multiplicities $g_i \le m_i$ (Theorem 15.10). First, bases of the $r$ eigenspaces together form an independent list. Indeed, suppose $\mathbf{x}_1 + \dots + \mathbf{x}_r = \mathbf{0}$ with $\mathbf{x}_i$ in the $i$th eigenspace. The nonzero $\mathbf{x}_i$ are eigenvectors for distinct eigenvalues, so they are independent by Theorem 15.9, which makes a vanishing sum impossible unless all $\mathbf{x}_i = \mathbf{0}$. Each $\mathbf{x}_i$ is a combination of its basis, so independence of that basis forces its coefficients to be $0$.

($\Leftarrow$) If $g_i = m_i$ for all $i$, the combined list has $\sum g_i = n$ independent eigenvectors, so $\mathbf{A}$ is diagonalizable by Theorem 15.13. ($\Rightarrow$) If $\mathbf{A}$ is diagonalizable, it has $n$ independent eigenvectors. At most $g_i$ of them belong to $\mu_i$, since they are independent vectors in a space of dimension $g_i$. So $n \le \sum g_i \le \sum m_i = n$. Equality must hold throughout, and $g_i \le m_i$ for each $i$ with equal sums forces $g_i = m_i$.

**15.15.** Let $\lambda \ne 0$ and $\mathbf{X}'\mathbf{X}\mathbf{v} = \lambda\mathbf{v}$ with $\mathbf{v} \ne \mathbf{0}$. Then $\mathbf{X}\mathbf{v} \ne \mathbf{0}$, since otherwise $\lambda\mathbf{v} = \mathbf{X}'\mathbf{X}\mathbf{v} = \mathbf{0}$. Also $\mathbf{X}\mathbf{X}'(\mathbf{X}\mathbf{v}) = \mathbf{X}(\mathbf{X}'\mathbf{X}\mathbf{v}) = \lambda\mathbf{X}\mathbf{v}$, so $\lambda$ is an eigenvalue of $\mathbf{X}\mathbf{X}'$ with eigenvector $\mathbf{X}\mathbf{v}$. Exchanging the roles of $\mathbf{X}$ and $\mathbf{X}'$ gives the converse. When $n$ is much larger than $p$, the nonzero eigenvalues of the huge $n \times n$ matrix $\mathbf{X}\mathbf{X}'$ can be found from the small $p \times p$ matrix $\mathbf{X}'\mathbf{X}$.

**15.16.** (a) The characteristic polynomial is $\lambda^2 - (a + d)\lambda + (ad - b^2)$ with discriminant $(a + d)^2 - 4(ad - b^2) = (a - d)^2 + 4b^2 \ge 0$, so both roots $\lambda = \tfrac{1}{2}\left(a + d \pm \sqrt{(a - d)^2 + 4b^2}\right)$ are real. They are equal exactly when the discriminant is $0$, that is, $b = 0$ and $a = d$, which means $\mathbf{B} = a\mathbf{I}$. (b) Let $\mathbf{B}\mathbf{v}_1 = \lambda_1\mathbf{v}_1$ and $\mathbf{B}\mathbf{v}_2 = \lambda_2\mathbf{v}_2$ with $\lambda_1 \ne \lambda_2$. Using $\mathbf{B}' = \mathbf{B}$,

$$
\lambda_1\,\mathbf{v}_2'\mathbf{v}_1 = \mathbf{v}_2'\mathbf{B}\mathbf{v}_1 = (\mathbf{B}\mathbf{v}_2)'\mathbf{v}_1 = \lambda_2\,\mathbf{v}_2'\mathbf{v}_1
$$

so $(\lambda_1 - \lambda_2)\mathbf{v}_2'\mathbf{v}_1 = 0$ and $\mathbf{v}_2'\mathbf{v}_1 = 0$.

### Numerical Checks of Hand Answers

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)

A = np.array([[1.0, 2.0], [3.0, 2.0]])
print(np.linalg.eigvals(A))
print(np.linalg.matrix_power(A, 3) @ np.array([3.0, 2.0]))
print(np.linalg.inv(A) * 4)

A4 = np.array([[4.0, -2.0], [1.0, 1.0]])
k = 5
formula = np.array([[-2**k + 2 * 3**k, 2 * 2**k - 2 * 3**k],
                    [-2**k + 3**k, 2 * 2**k - 3**k]])
print(np.allclose(np.linalg.matrix_power(A4, k), formula))

W = np.array([[0.7, 0.2], [0.3, 0.8]])
x = np.array([1.0, 0.0])
k = 0
while abs(x[0] - 0.4) >= 0.001:
    x = W @ x
    k += 1
print("weather steps:", k, x)

u = [0, 1]
for _ in range(10):
    u.append(u[-1] + 2 * u[-2])
print(u[:8], [(2**j - (-1)**j) // 3 for j in range(8)])

A12 = np.array([[1.0, 1.0], [-1.0, 3.0]])
Q = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)
print(Q.T @ A12 @ Q)
```

The output confirms every hand-computed number above.

## Coding Exercises

**15.C1.** For each of 200 random matrices we compute the eigenvalues and compare the trace and determinant with the sum and product of the eigenvalues.

```python
rng = np.random.default_rng(3)
worst = 0.0
nonreal = 0
for _ in range(200):
    M = rng.normal(size=(4, 4))
    ev = np.linalg.eigvals(M)
    err_tr = abs(np.trace(M) - ev.sum())
    err_det = abs(np.linalg.det(M) - np.prod(ev))
    worst = max(worst, err_tr, err_det)
    nonreal += bool(np.any(np.abs(ev.imag) > 1e-12))
print("largest discrepancy:", worst)
print("fraction with a non-real eigenvalue:", nonreal / 200)
```

The discrepancy is at the level of rounding error, as Theorem 15.18 predicts. A sizable fraction of random real matrices has non-real eigenvalues, which is why complex numbers cannot be avoided.

**15.C2.** The integer recursion is exact. The matrix power with an integer array is exact as long as the numbers fit in 64 bits. The closed form in floating point uses numbers with about 16 significant digits.

```python
phi = (1 + np.sqrt(5)) / 2
psi = (1 - np.sqrt(5)) / 2
Fm = np.array([[1, 1], [1, 0]], dtype=np.int64)
a, b = 0, 1
fib = {0: 0}
for n in range(1, 81):
    a, b = b, a + b
    fib[n] = a
for n in [10, 40, 70, 80]:
    closed = (phi**n - psi**n) / np.sqrt(5)
    mp = np.linalg.matrix_power(Fm, n)[0, 1]
    print(n, fib[n], int(round(closed)), int(mp))
```

For $n = 10$, $40$, and $70$ all three agree. At $n = 80$ the floating-point closed form is off in its last digits (it prints 23416728348467744 instead of 23416728348467685), while the integer matrix power matches the recursion exactly. A 64-bit float keeps about 16 digits, so the closed form fails once $F_n$ passes about $2^{53} \approx 9 \times 10^{15}$, which happens near $n = 78$.

**15.C3.** The matrix $\mathbf{A}_\varepsilon$ is diagonalizable for $\varepsilon \ne 0$, since the eigenvalues $1$ and $1 + \varepsilon$ differ.

```python
for eps in [1e-1, 1e-4, 1e-8]:
    Ae = np.array([[1.0, 1.0], [0.0, 1.0 + eps]])
    lam, V = np.linalg.eig(Ae)
    c = abs(V[:, 0] @ V[:, 1])
    ang = np.degrees(np.arccos(min(c, 1.0)))
    print(eps, lam, "angle:", ang, "cond(V): %.3g" % np.linalg.cond(V))
```

As $\varepsilon$ shrinks, the two eigenvector columns, $(1, 0)'$ and $(1, \varepsilon)'$ up to scaling, become nearly parallel: the angle between them is about $\arctan\varepsilon$ (it prints as $0.0$ at $\varepsilon = 10^{-8}$) and $\operatorname{cond}(\mathbf{V})$ grows like $1/\varepsilon$. At $\varepsilon = 0$ the matrix is the defective matrix of Example 15.11 with a single eigenvector direction. A matrix that is diagonalizable in exact arithmetic can therefore be numerically close to one that is not, and then $\mathbf{V}^{-1}$ amplifies rounding errors.
