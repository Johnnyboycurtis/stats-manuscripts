# Chapter 4: Factorizations: LU, Cholesky, and Block Methods

Chapter 3 solved $\mathbf{A}\mathbf{x} = \mathbf{b}$ by elimination, one right-hand side at a time. In practice the same matrix comes back again and again: a regression design is refit to many response columns, a heat problem on a grid is solved for many heat sources, and a simulation turns one covariance structure into thousands of draws. Repeating the whole elimination throws away work that is the same every time, because the row operations depend only on $\mathbf{A}$.

This chapter keeps that work. Elimination, written down as matrices, becomes a factorization: the matrix is a product of a lower triangular and an upper triangular matrix, and each new right-hand side costs two cheap triangular solves. When the matrix is symmetric with positive pivots the factorization takes a symmetric form, the Cholesky factorization, which also turns independent random numbers into correlated ones. The second half of the chapter does elimination on blocks of a matrix at a time. That gives the Schur complement, a formula for the inverse of a partitioned matrix, and the Sherman-Morrison-Woodbury formula, which updates an inverse after a small change, such as one more observation in a regression.

By the end you will be able to compute and use these factorizations by hand and in Python, explain why row interchanges matter, simulate correlated measurements from independent ones, and update a regression without starting over. The chapter relies on these earlier results: matrix products and the transpose rule $(\mathbf{A}\mathbf{B})' = \mathbf{B}'\mathbf{A}'$ (Chapter 2), multiplying partitioned matrices block by block (Section 2.5), triangular, diagonal, and permutation matrices (Section 2.7), forward elimination, pivots, and back substitution (Chapter 3), the inverse and the rule $(\mathbf{A}\mathbf{B})^{-1} = \mathbf{B}^{-1}\mathbf{A}^{-1}$ (Section 3.6), and the operation count of elimination (Section 3.7).

> **Chapter at a Glance**
>
> - **LU (§4.1):** Forward elimination, remembered: $\mathbf{A} = \mathbf{L}\mathbf{U}$, with the multipliers stored in $\mathbf{L}$.
> - **Row interchanges (§4.2):** When a pivot is zero or tiny, swap rows first: $\boldsymbol{\Pi}\mathbf{A} = \mathbf{L}\mathbf{U}$.
> - **Doolittle and Crout (§4.3, optional):** Computing $\mathbf{L}$ and $\mathbf{U}$ directly, entry by entry.
> - **LDU and Cholesky (§4.4):** For symmetric $\mathbf{A}$, $\mathbf{U} = \mathbf{L}'$, and positive pivots give $\mathbf{A} = \mathbf{L}\mathbf{L}'$.
> - **Block elimination (§4.5):** The Schur complement $\mathbf{A}/\mathbf{A}_{11}$ and the inverse of a partitioned matrix.
> - **Sherman-Morrison-Woodbury (§4.6):** Updating $\mathbf{A}^{-1}$ after a low-rank change, such as one new observation.
> - **Lab (§4.7):** One factorization, many right-hand sides; Cholesky from scratch; fill-in and timing.

---

## 4.1 The LU Decomposition: Elimination, Remembered

Take the matrix and the right-hand side

$$
\mathbf{A} = \begin{bmatrix} 1 & 2 & 1 \\ 3 & 8 & 5 \\ 2 & 6 & 8 \end{bmatrix}, \qquad
\mathbf{b} = \begin{bmatrix} 8 \\ 34 \\ 38 \end{bmatrix}
$$

Forward elimination clears the entries below the first pivot (which is 1) by subtracting $3$ times row 1 from row 2 and $2$ times row 1 from row 3. It then clears the entry below the second pivot (which is 2) by subtracting $1$ times row 2 from row 3:

$$
\begin{bmatrix} 1 & 2 & 1 \\ 3 & 8 & 5 \\ 2 & 6 & 8 \end{bmatrix}
\to
\begin{bmatrix} 1 & 2 & 1 \\ 0 & 2 & 2 \\ 0 & 2 & 6 \end{bmatrix}
\to
\begin{bmatrix} 1 & 2 & 1 \\ 0 & 2 & 2 \\ 0 & 0 & 4 \end{bmatrix} = \mathbf{U}
$$

The three numbers $3$, $2$, $1$ (the *multipliers*) are the only record of what we did. Put them into a lower triangular matrix with ones on the diagonal, each in the position of the entry it cleared:

$$
\mathbf{L} = \begin{bmatrix} 1 & 0 & 0 \\ 3 & 1 & 0 \\ 2 & 1 & 1 \end{bmatrix}
$$

Multiplying out gives $\mathbf{L}\mathbf{U} = \mathbf{A}$: the matrix $\mathbf{L}$ undoes the row operations that produced $\mathbf{U}$.

**Definition 4.1 (LU factorization).** An *LU factorization* of an $n \times n$ matrix $\mathbf{A}$ is a product $\mathbf{A} = \mathbf{L}\mathbf{U}$ in which $\mathbf{L}$ is lower triangular with ones on the diagonal (*unit* lower triangular) and $\mathbf{U}$ is upper triangular.

Why is the multiplier table exactly $\mathbf{L}$? Section 3.4 showed that each row operation is multiplication by an elementary matrix, and the proof below follows these matrices.

**Theorem 4.2 (LU from elimination).** Let $\mathbf{A}$ be an $n \times n$ matrix for which forward elimination meets a nonzero pivot at every step, so that no row interchange is needed. Let $\mathbf{U}$ be the upper triangular matrix that elimination produces, and let $l_{ij}$, for $i > j$, be the multiplier used to clear the entry in row $i$ and column $j$ (the entry at that moment, divided by the pivot in column $j$). Let $\mathbf{L}$ be the unit lower triangular matrix with entries $l_{ij}$ below the diagonal. Then $\mathbf{A} = \mathbf{L}\mathbf{U}$.

*Proof.* Step $j$ of elimination subtracts $l_{ij}$ times row $j$ from row $i$, for each $i > j$. Let $\boldsymbol{\ell}_j$ be the vector with entries $l_{ij}$ in positions $i > j$ and zeros in positions $1, \dots, j$. Step $j$ is multiplication by

$$
\mathbf{G}_j = \mathbf{I} - \boldsymbol{\ell}_j\mathbf{e}_j'
$$

because $\boldsymbol{\ell}_j\mathbf{e}_j'$ is the matrix whose column $j$ is $\boldsymbol{\ell}_j$ and whose other columns are zero, and $(\mathbf{I} - \boldsymbol{\ell}_j\mathbf{e}_j')\mathbf{M}$ subtracts $l_{ij}$ times row $j$ of $\mathbf{M}$ from row $i$. So $\mathbf{G}_{n-1}\cdots\mathbf{G}_1\mathbf{A} = \mathbf{U}$. Since $\mathbf{e}_j'\boldsymbol{\ell}_j = 0$, we get $(\mathbf{I} - \boldsymbol{\ell}_j\mathbf{e}_j')(\mathbf{I} + \boldsymbol{\ell}_j\mathbf{e}_j') = \mathbf{I} - \boldsymbol{\ell}_j(\mathbf{e}_j'\boldsymbol{\ell}_j)\mathbf{e}_j' = \mathbf{I}$, so $\mathbf{G}_j^{-1} = \mathbf{I} + \boldsymbol{\ell}_j\mathbf{e}_j'$. Then

$$
\mathbf{A} = \mathbf{G}_1^{-1}\mathbf{G}_2^{-1}\cdots\mathbf{G}_{n-1}^{-1}\,\mathbf{U}
= (\mathbf{I} + \boldsymbol{\ell}_1\mathbf{e}_1')(\mathbf{I} + \boldsymbol{\ell}_2\mathbf{e}_2')\cdots(\mathbf{I} + \boldsymbol{\ell}_{n-1}\mathbf{e}_{n-1}')\,\mathbf{U}
$$

Expand the product of the first $n-1$ factors. A term that uses $\boldsymbol{\ell}_j\mathbf{e}_j'$ and later $\boldsymbol{\ell}_k\mathbf{e}_k'$ with $j < k$ contains $\mathbf{e}_j'\boldsymbol{\ell}_k$ between them, which is the $j$th entry of $\boldsymbol{\ell}_k$, and that entry is zero because $j < k$. Every term with two or more factors of this kind vanishes, leaving $\mathbf{I} + \sum_j \boldsymbol{\ell}_j\mathbf{e}_j'$. This is the unit lower triangular matrix with $l_{ij}$ in position $(i, j)$, which is $\mathbf{L}$.

$\square$

With the factorization in hand, solving $\mathbf{A}\mathbf{x} = \mathbf{b}$ means solving $\mathbf{L}(\mathbf{U}\mathbf{x}) = \mathbf{b}$ in two steps. First solve $\mathbf{L}\mathbf{y} = \mathbf{b}$ for $\mathbf{y}$ by *forward substitution* (the first equation gives $y_1$, the second gives $y_2$, and so on). Then solve $\mathbf{U}\mathbf{x} = \mathbf{y}$ by back substitution, as in Chapter 3.

**Example 4.3.** For the $\mathbf{A}$, $\mathbf{L}$, $\mathbf{U}$, and $\mathbf{b} = (8, 34, 38)'$ above, forward substitution gives

$$
y_1 = 8, \qquad y_2 = 34 - 3(8) = 10, \qquad y_3 = 38 - 2(8) - 1(10) = 12
$$

and back substitution on $\mathbf{U}\mathbf{x} = \mathbf{y}$ gives

$$
x_3 = \tfrac{12}{4} = 3, \qquad x_2 = \tfrac{10 - 2(3)}{2} = 2, \qquad x_1 = 8 - 2(2) - 1(3) = 1
$$

so $\mathbf{x} = (1, 2, 3)'$. The same $\mathbf{L}$ and $\mathbf{U}$ would solve any other right-hand side with two more triangular solves and no more elimination.

The savings are large. Section 3.7 counted about $\tfrac{1}{3}n^3$ multiply-subtract operations for elimination, and each triangular solve costs about $\tfrac{1}{2}n^2$, so a solve with a stored factorization is cheaper than the factorization by a factor of about $n/3$. The code builds the factorization from the proof, with a counter, and solves Example 4.3.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)


def lu_nopivot(A):
    """LU without row interchanges: returns L, U, and the number of
    multiply-subtract operations used."""
    n = A.shape[0]
    U = A.astype(float).copy()
    L = np.eye(n)
    count = 0
    for j in range(n - 1):
        if U[j, j] == 0.0:
            raise ZeroDivisionError("zero pivot: a row interchange is needed")
        for i in range(j + 1, n):
            L[i, j] = U[i, j] / U[j, j]
            U[i, j + 1:] -= L[i, j] * U[j, j + 1:]
            U[i, j] = 0.0
            count += n - j - 1
    return L, U, count


def forward_sub(L, b):
    """Solve L y = b for lower triangular L."""
    y = np.zeros(len(b))
    for i in range(len(b)):
        y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]
    return y


def back_sub(U, y):
    """Solve U x = y for upper triangular U."""
    n = len(y)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


A = np.array([[1.0, 2.0, 1.0], [3.0, 8.0, 5.0], [2.0, 6.0, 8.0]])
b = np.array([8.0, 34.0, 38.0])
L, U, count = lu_nopivot(A)
print(L)
print(U)
print(np.allclose(L @ U, A))
y = forward_sub(L, b)
x = back_sub(U, y)
print(y, x, np.linalg.solve(A, b))

n = 100
_, _, count = lu_nopivot(np.eye(n) + 0.01 * np.ones((n, n)))
print(count, (n - 1) * n * (2 * n - 1) // 6, n**3 / 3)
```

The counter matches $\sum_{k=1}^{n-1}k^2 = (n-1)n(2n-1)/6$, which is 328,350 for $n = 100$ and close to $n^3/3 = 333{,}333$. The factorization is also unique, and the proof needs two facts about triangular matrices.

**Lemma 4.4 (Triangular matrices).** (a) The product of two lower triangular matrices is lower triangular, and the product of two unit lower triangular matrices is unit lower triangular. The same holds for upper triangular matrices. (b) A lower triangular matrix is invertible exactly when its diagonal entries are all nonzero, and then its inverse is lower triangular, with ones on the diagonal if $\mathbf{L}$ has them. The same holds for upper triangular matrices.

*Proof.* (a) The $(i, j)$ entry of a product of lower triangular matrices $\mathbf{M}$ and $\mathbf{N}$ is $\sum_k m_{ik}n_{kj}$. A term can be nonzero only when $k \le i$ and $j \le k$, which forces $j \le i$, so entries above the diagonal are zero. For $i = j$ only $k = i$ survives, giving $m_{ii}n_{ii}$, which is $1$ when both diagonals are ones. The upper case is the mirror image. (b) The diagonal entries of a triangular matrix are its pivots, and Chapter 3 showed that a square matrix is invertible exactly when elimination finds $n$ nonzero pivots. If $\mathbf{L}$ is lower triangular with nonzero diagonal, forward substitution solves $\mathbf{L}\mathbf{x} = \mathbf{e}_j$ for every $j$: the first $j-1$ equations have right-hand side $0$, so $x_i = 0$ for $i < j$, and then $x_j = 1/l_{jj}$. These solutions, placed as columns, form a lower triangular $\mathbf{X}$ with $\mathbf{L}\mathbf{X} = \mathbf{I}$, and for square matrices a right inverse is the inverse (Section 3.6). Its diagonal is $1/l_{jj}$, which is $1$ when $\mathbf{L}$ has ones. The upper case is the mirror image, with back substitution.

$\square$

**Theorem 4.5 (Uniqueness of LU).** If $\mathbf{A}$ is invertible and $\mathbf{A} = \mathbf{L}_1\mathbf{U}_1 = \mathbf{L}_2\mathbf{U}_2$ with $\mathbf{L}_1, \mathbf{L}_2$ unit lower triangular and $\mathbf{U}_1, \mathbf{U}_2$ upper triangular, then $\mathbf{L}_1 = \mathbf{L}_2$ and $\mathbf{U}_1 = \mathbf{U}_2$.

*Proof.* The factors $\mathbf{U}_1, \mathbf{U}_2$ are invertible, since $\mathbf{U}_i = \mathbf{L}_i^{-1}\mathbf{A}$ is a product of invertible matrices. Multiply $\mathbf{L}_1\mathbf{U}_1 = \mathbf{L}_2\mathbf{U}_2$ on the left by $\mathbf{L}_2^{-1}$ and on the right by $\mathbf{U}_1^{-1}$:

$$
\mathbf{L}_2^{-1}\mathbf{L}_1 = \mathbf{U}_2\mathbf{U}_1^{-1}
$$

By Lemma 4.4 the left side is unit lower triangular and the right side is upper triangular. A matrix that is both is diagonal, and its diagonal entries are the ones of the left side. So both sides equal $\mathbf{I}$, which gives $\mathbf{L}_1 = \mathbf{L}_2$ and $\mathbf{U}_1 = \mathbf{U}_2$.

$\square$

So the multipliers and pivots of elimination are the only possible entries of $\mathbf{L}$ and $\mathbf{U}$. Any other method that finds a factorization of this form, such as the direct formulas of Section 4.3, finds the same one.

The statistical use of $\mathbf{L}\mathbf{U}$ is reuse. In Chapter 10 the fitted coefficients for a design matrix $\mathbf{X}$ and a response $\mathbf{y}$ solve the linear system $(\mathbf{X}'\mathbf{X})\mathbf{b} = \mathbf{X}'\mathbf{y}$. With the same $\mathbf{X}$ and a thousand response columns, $\mathbf{X}'\mathbf{X}$ is factored once and each system costs two triangular solves. An inverse is computed the same way, by solving $\mathbf{A}\mathbf{x}_j = \mathbf{e}_j$ for $j = 1, \dots, n$ with one factorization.

---

## 4.2 Row Interchanges: $\boldsymbol{\Pi}\mathbf{A} = \mathbf{L}\mathbf{U}$

Elimination can fail on a perfectly good matrix. The matrix

$$
\mathbf{A} = \begin{bmatrix} 1 & 2 & 1 \\ 2 & 4 & 3 \\ 1 & 3 & 5 \end{bmatrix}
$$

has first pivot 1. Clearing column 1 (subtract $2$ times row 1 from row 2, and $1$ times row 1 from row 3) leaves

$$
\begin{bmatrix} 1 & 2 & 1 \\ 0 & 0 & 1 \\ 0 & 1 & 4 \end{bmatrix}
$$

and the second pivot position holds a zero. The matrix is not a lost cause: swapping rows 2 and 3 puts a 1 in the pivot position and finishes the job, with $\mathbf{U}$ below. Had we swapped the two rows of $\mathbf{A}$ before starting, no zero would have appeared. The swap is multiplication by a permutation matrix $\boldsymbol{\Pi}$ (Section 2.7), and the factorization becomes

$$
\boldsymbol{\Pi}\mathbf{A} = \begin{bmatrix} 1 & 2 & 1 \\ 1 & 3 & 5 \\ 2 & 4 & 3 \end{bmatrix}
= \begin{bmatrix} 1 & 0 & 0 \\ 1 & 1 & 0 \\ 2 & 0 & 1 \end{bmatrix}
\begin{bmatrix} 1 & 2 & 1 \\ 0 & 1 & 4 \\ 0 & 0 & 1 \end{bmatrix}
= \mathbf{L}\mathbf{U},
\qquad
\boldsymbol{\Pi} = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 0 & 1 \\ 0 & 1 & 0 \end{bmatrix}
$$

Here $\mathbf{L}$ holds the multipliers for the rows in their new order: in $\boldsymbol{\Pi}\mathbf{A}$ the second row is the old third row, cleared with multiplier $1$, and the third row is the old second row, cleared with multiplier $2$. The $(3, 2)$ multiplier is $0$, since the third row already had a zero there after the swap.

Some invertible matrices have no LU factorization at all. The matrix with rows $(0, 1)$ and $(1, 0)$ would need $u_{11} = 0$ for its $(1,1)$ entry, and then its $(2,1)$ entry $l_{21}u_{11}$ is $0$, not $1$. A single row swap repairs it.

**Theorem 4.6 (Factorization with row interchanges).** Let $\mathbf{A}$ be an invertible $n \times n$ matrix. There is a permutation matrix $\boldsymbol{\Pi}$, a unit lower triangular $\mathbf{L}$, and an upper triangular $\mathbf{U}$ with $\boldsymbol{\Pi}\mathbf{A} = \mathbf{L}\mathbf{U}$.

*Proof.* Run elimination, interchanging two rows whenever the pivot position is zero. An invertible matrix always lets us do this: Chapter 3 showed that a square matrix is invertible exactly when elimination with row interchanges produces $n$ nonzero pivots. Step $j$ is therefore a swap of row $j$ with some row $r \ge j$, written $\mathbf{P}_j$ (a permutation matrix, with $\mathbf{P}_j = \mathbf{P}_j' = \mathbf{P}_j^{-1}$), followed by the elimination matrix $\mathbf{G}_j = \mathbf{I} - \boldsymbol{\ell}_j\mathbf{e}_j'$ of Theorem 4.2. Then

$$
\mathbf{U} = \mathbf{G}_{n-1}\mathbf{P}_{n-1}\cdots\mathbf{G}_2\mathbf{P}_2\mathbf{G}_1\mathbf{P}_1\mathbf{A}
$$

We move all the swaps to the right. For $k > j$, the swap $\mathbf{P}_k$ exchanges two positions that are both larger than $j$, so $\mathbf{P}_k\mathbf{e}_j = \mathbf{e}_j$, and

$$
\mathbf{P}_k\mathbf{G}_j\mathbf{P}_k = \mathbf{I} - (\mathbf{P}_k\boldsymbol{\ell}_j)(\mathbf{e}_j'\mathbf{P}_k) = \mathbf{I} - (\mathbf{P}_k\boldsymbol{\ell}_j)\mathbf{e}_j'
$$

because $\mathbf{P}_k\mathbf{P}_k = \mathbf{I}$ and $\mathbf{e}_j'\mathbf{P}_k = (\mathbf{P}_k\mathbf{e}_j)' = \mathbf{e}_j'$. The result has the same form as $\mathbf{G}_j$, with the entries of $\boldsymbol{\ell}_j$ below position $j$ permuted. Pushing $\mathbf{P}_{n-1}, \dots, \mathbf{P}_2$ past the matrices to their left with this rule (and $\mathbf{P}_k\mathbf{P}_k = \mathbf{I}$) gives $\mathbf{U} = \tilde{\mathbf{G}}_{n-1}\cdots\tilde{\mathbf{G}}_1\,\boldsymbol{\Pi}\mathbf{A}$ with $\boldsymbol{\Pi} = \mathbf{P}_{n-1}\cdots\mathbf{P}_1$, where $\tilde{\mathbf{G}}_j = \mathbf{I} - \tilde{\boldsymbol{\ell}}_j\mathbf{e}_j'$ and $\tilde{\boldsymbol{\ell}}_j = \mathbf{P}_{n-1}\cdots\mathbf{P}_{j+1}\boldsymbol{\ell}_j$ still has zeros in positions $1, \dots, j$. The argument of Theorem 4.2 applies to the $\tilde{\mathbf{G}}_j$ and gives $\boldsymbol{\Pi}\mathbf{A} = \mathbf{L}\mathbf{U}$ with $\mathbf{L} = \mathbf{I} + \sum_j \tilde{\boldsymbol{\ell}}_j\mathbf{e}_j'$.

$\square$

A permutation matrix satisfies $\boldsymbol{\Pi}'\boldsymbol{\Pi} = \mathbf{I}$: its columns are distinct standard basis vectors, so the dot product of two different columns is $0$ and of a column with itself is $1$. So $\boldsymbol{\Pi}^{-1} = \boldsymbol{\Pi}'$, and $\mathbf{A} = \boldsymbol{\Pi}'\mathbf{L}\mathbf{U}$. To solve $\mathbf{A}\mathbf{x} = \mathbf{b}$, multiply by $\boldsymbol{\Pi}$ to get $\mathbf{L}\mathbf{U}\mathbf{x} = \boldsymbol{\Pi}\mathbf{b}$, then use forward and back substitution as before.

### 4.2.1 Small Pivots and Round-Off

Swapping when the pivot is exactly zero is the minimum. Software swaps more often, for the reason of Section 3.7. Take $\mathbf{A}$ with rows $(\varepsilon, 1)$ and $(1, 1)$ and right-hand side $(1, 2)'$, where $\varepsilon = 10^{-17}$. The true solution is $x_1 = 1/(1 - \varepsilon)$ and $x_2 = 1 - \varepsilon x_1$, both within $10^{-16}$ of $1$. Without a swap, the multiplier is $10^{17}$ and the second pivot is $1 - 10^{17}$, which the computer rounds to $-10^{17}$. The original $1$ is lost, and back substitution returns $x_1 = 0$. With a swap, the pivot is $1$, the multiplier is $\varepsilon$, and nothing is lost. *Partial pivoting* swaps at every step: before clearing column $j$, bring up the row (among rows $j$ to $n$) whose entry in column $j$ is largest in absolute value, so that every multiplier has absolute value at most 1. The code builds this factorization, uses it on the system above, and compares it with `scipy.linalg.lu`, the first use of `scipy` in this chapter (`numpy` has no LU routine). The library returns $\mathbf{P}$, $\mathbf{L}$, $\mathbf{U}$ with $\mathbf{A} = \mathbf{P}\mathbf{L}\mathbf{U}$, so its $\mathbf{P}$ is our $\boldsymbol{\Pi}'$.

```python
from scipy import linalg as sla


def lu_pivot(A):
    """PA = LU with partial pivoting: returns Pi, L, U."""
    n = A.shape[0]
    U = A.astype(float).copy()
    L = np.zeros((n, n))
    perm = np.arange(n)
    for j in range(n - 1):
        r = j + np.argmax(np.abs(U[j:, j]))
        if r != j:
            U[[j, r], :] = U[[r, j], :]
            L[[j, r], :j] = L[[r, j], :j]
            perm[[j, r]] = perm[[r, j]]
        for i in range(j + 1, n):
            L[i, j] = U[i, j] / U[j, j]
            U[i, j + 1:] -= L[i, j] * U[j, j + 1:]
            U[i, j] = 0.0
    return np.eye(n)[perm], L + np.eye(n), U


eps = 1e-17
Ae = np.array([[eps, 1.0], [1.0, 1.0]])
be = np.array([1.0, 2.0])
L0, U0, _ = lu_nopivot(Ae)
x0 = back_sub(U0, forward_sub(L0, be))
Pi, L1, U1 = lu_pivot(Ae)
x1 = back_sub(U1, forward_sub(L1, Pi @ be))
print(x0, x1)

rng = np.random.default_rng(3)
B = rng.normal(size=(6, 6))
Pi, L, U = lu_pivot(B)
Ps, Ls, Us = sla.lu(B)
print(np.allclose(Pi @ B, L @ U), np.allclose(Pi.T, Ps))
print(np.allclose(L, Ls), np.allclose(U, Us), np.abs(L).max())
```

Without the swap the computed $x_1$ is $0$ and $x_2$ is $1$, so $x_1$ is wrong by 100 percent. With the swap both entries are $1$ to printed precision. On a random matrix, the factorization satisfies $\boldsymbol{\Pi}\mathbf{B} = \mathbf{L}\mathbf{U}$, agrees with the library, and has all multipliers at most 1 in absolute value.

---

## 4.3 Doolittle and Crout Variants (Optional)

*This section computes $\mathbf{L}$ and $\mathbf{U}$ by comparing entries of $\mathbf{A} = \mathbf{L}\mathbf{U}$ instead of by row operations. Nothing later depends on it, and it can be skipped.*

Write $\mathbf{A} = \mathbf{L}\mathbf{U}$ entry by entry: $a_{ij} = \sum_{k=1}^{\min(i,j)} l_{ik}u_{kj}$. With $\mathbf{L}$ unit lower triangular (*Doolittle's* convention, the one of this chapter), solve for row $i$ of $\mathbf{U}$ and then column $i$ of $\mathbf{L}$, for $i = 1, \dots, n$:

$$
u_{ij} = a_{ij} - \sum_{k=1}^{i-1} l_{ik}u_{kj} \quad (j \ge i),
\qquad
l_{ji} = \frac{1}{u_{ii}}\Bigl(a_{ji} - \sum_{k=1}^{i-1} l_{jk}u_{ki}\Bigr) \quad (j > i)
$$

Each formula uses only entries found earlier. *Crout's* convention puts the ones on $\mathbf{U}$ instead: if $\mathbf{U} = \mathbf{D}\mathbf{U}_1$ with $\mathbf{D} = \operatorname{diag}(u_{11}, \dots, u_{nn})$ and $\mathbf{U}_1$ unit upper triangular, then $\mathbf{A} = (\mathbf{L}\mathbf{D})\mathbf{U}_1$. By Theorem 4.5 both are unique.

**Example 4.7.** For $\mathbf{A}$ of Section 4.1, row 1 of $\mathbf{U}$ is $(1, 2, 1)$ and column 1 of $\mathbf{L}$ is $(1, 3, 2)'$. Then $u_{22} = 8 - 3(2) = 2$, $u_{23} = 5 - 3(1) = 2$, $l_{32} = (6 - 2(2))/2 = 1$, and $u_{33} = 8 - 2(1) - 1(2) = 4$, the entries of Section 4.1. The Crout factors are $\mathbf{L}\mathbf{D}$ with columns $(1, 3, 2)'$, $(0, 2, 2)'$, $(0, 0, 4)'$, and $\mathbf{U}_1$ with rows $(1, 2, 1)$, $(0, 1, 1)$, $(0, 0, 1)$. The arithmetic is that of elimination in a different order, which suits software that computes each sum as one inner product.

---

## 4.4 The LDU Factorization and the Cholesky Factorization

When $\mathbf{A}$ is symmetric, the two factors of an LU factorization are not independent. Take the symmetric matrix and its factorization from elimination (the multipliers are $\tfrac12$, $\tfrac12$, $\tfrac12$ and the pivots are $4, 4, 9$):

$$
\mathbf{A} = \begin{bmatrix} 4 & 2 & 2 \\ 2 & 5 & 3 \\ 2 & 3 & 11 \end{bmatrix}
= \begin{bmatrix} 1 & 0 & 0 \\ \tfrac12 & 1 & 0 \\ \tfrac12 & \tfrac12 & 1 \end{bmatrix}
\begin{bmatrix} 4 & 2 & 2 \\ 0 & 4 & 2 \\ 0 & 0 & 9 \end{bmatrix}
$$

The rows of $\mathbf{U}$ are the columns of $\mathbf{L}$ multiplied by the pivots. Pulling the pivots out of $\mathbf{U}$ makes this exact.

**Definition 4.8 (LDU factorization).** An *LDU factorization* of $\mathbf{A}$ is a product $\mathbf{A} = \mathbf{L}\mathbf{D}\mathbf{U}$ with $\mathbf{L}$ unit lower triangular, $\mathbf{U}$ unit upper triangular, and $\mathbf{D}$ diagonal. If $\mathbf{A} = \mathbf{L}\mathbf{U}_0$ is an LU factorization with nonzero diagonal in $\mathbf{U}_0$, divide each row of $\mathbf{U}_0$ by its diagonal entry to get $\mathbf{U}$, and let $\mathbf{D}$ hold the diagonal of $\mathbf{U}_0$, which is the list of pivots.

To keep the unit lower triangular factor apart from the Cholesky factor below, we write it $\mathbf{L}_1$ from here on.

**Theorem 4.9 (LDU of a symmetric matrix).** Let $\mathbf{A}$ be a symmetric matrix with an LDU factorization $\mathbf{A} = \mathbf{L}_1\mathbf{D}\mathbf{U}$ with nonzero pivots. Then $\mathbf{U} = \mathbf{L}_1'$, so $\mathbf{A} = \mathbf{L}_1\mathbf{D}\mathbf{L}_1'$.

*Proof.* Take the transpose of $\mathbf{A} = \mathbf{L}_1\mathbf{D}\mathbf{U}$ and use $\mathbf{A}' = \mathbf{A}$ and $\mathbf{D}' = \mathbf{D}$:

$$
\mathbf{A} = \mathbf{A}' = \mathbf{U}'\mathbf{D}\mathbf{L}_1' = \mathbf{U}'\,(\mathbf{D}\mathbf{L}_1')
$$

Here $\mathbf{U}'$ is unit lower triangular and $\mathbf{D}\mathbf{L}_1'$ is upper triangular, so this is an LU factorization of $\mathbf{A}$. The matrix $\mathbf{A}$ is invertible, because $\mathbf{L}_1$, $\mathbf{D}$, and $\mathbf{U}$ are. Also $\mathbf{A} = \mathbf{L}_1(\mathbf{D}\mathbf{U})$ is an LU factorization. By Theorem 4.5, $\mathbf{L}_1 = \mathbf{U}'$, that is, $\mathbf{U} = \mathbf{L}_1'$.

$\square$

So a symmetric matrix needs only half the storage and half the work: compute $\mathbf{L}_1$ and the pivots in $\mathbf{D}$, and the upper factor is free. If the pivots are all positive, we can split $\mathbf{D}$ into two equal halves. Write $\mathbf{D}^{1/2} = \operatorname{diag}(\sqrt{d_1}, \dots, \sqrt{d_n})$, so that $\mathbf{D}^{1/2}\mathbf{D}^{1/2} = \mathbf{D}$. Then

$$
\mathbf{A} = \mathbf{L}_1\mathbf{D}^{1/2}\mathbf{D}^{1/2}\mathbf{L}_1' = (\mathbf{L}_1\mathbf{D}^{1/2})(\mathbf{L}_1\mathbf{D}^{1/2})'
$$

using $(\mathbf{D}^{1/2})' = \mathbf{D}^{1/2}$ and the transpose rule.

**Definition 4.10 (Cholesky factorization).** A *Cholesky factorization* of a symmetric matrix $\mathbf{A}$ is a product $\mathbf{A} = \mathbf{L}\mathbf{L}'$ in which $\mathbf{L}$ is lower triangular with positive diagonal entries. The matrix $\mathbf{L}$ is the *Cholesky factor* of $\mathbf{A}$.

Here $\mathbf{L}$ differs from the unit lower triangular $\mathbf{L}_1$: its diagonal holds the square roots of the pivots, so $\mathbf{L} = \mathbf{L}_1\mathbf{D}^{1/2}$.

Which symmetric matrices have all pivots positive? Chapter 17 answers this with *positive definiteness*, which has four equivalent tests (eigenvalues, pivots, minors, and the existence of a Cholesky factorization). For now, a symmetric matrix whose elimination without row interchanges gives only positive pivots is the working definition. Two matrices common in statistics are of this kind: $\mathbf{X}'\mathbf{X}$ for a data matrix with no redundant columns, and the covariance matrix of variables that are not exactly dependent (Chapter 17 proves this).

**Theorem 4.11 (Cholesky).** (a) If $\mathbf{A}$ is symmetric and elimination without row interchanges produces positive pivots $d_1, \dots, d_n$, then $\mathbf{A}$ has a Cholesky factorization $\mathbf{A} = \mathbf{L}\mathbf{L}'$ with $l_{ii} = \sqrt{d_i}$. (b) A symmetric matrix has at most one Cholesky factorization.

*Proof.* (a) Elimination gives $\mathbf{A} = \mathbf{L}_1\mathbf{U}_0$ (Theorem 4.2), hence $\mathbf{A} = \mathbf{L}_1\mathbf{D}\mathbf{L}_1'$ (Theorem 4.9), and the displayed split of $\mathbf{D}$ gives $\mathbf{L} = \mathbf{L}_1\mathbf{D}^{1/2}$, which is lower triangular with diagonal $\sqrt{d_i} > 0$. (b) Suppose $\mathbf{A} = \mathbf{L}\mathbf{L}' = \mathbf{M}\mathbf{M}'$ with both factors lower triangular with positive diagonals. They are invertible (nonzero diagonals). From $\mathbf{L}\mathbf{L}' = \mathbf{M}\mathbf{M}'$ we get $\mathbf{M}^{-1}\mathbf{L} = \mathbf{M}'(\mathbf{L}')^{-1}$. The left side is lower triangular (Lemma 4.4), with diagonal entries $l_{ii}/m_{ii} > 0$. The right side is upper triangular. So $\boldsymbol{\Delta} = \mathbf{M}^{-1}\mathbf{L}$ is diagonal, hence symmetric, and
$$
\boldsymbol{\Delta}^2 = \boldsymbol{\Delta}\boldsymbol{\Delta}' = \mathbf{M}^{-1}\mathbf{L}\mathbf{L}'(\mathbf{M}')^{-1} = \mathbf{M}^{-1}\mathbf{M}\mathbf{M}'(\mathbf{M}')^{-1} = \mathbf{I}
$$
A diagonal matrix with positive diagonal and square $\mathbf{I}$ is $\mathbf{I}$, so $\mathbf{L} = \mathbf{M}$.

$\square$

**Example 4.12.** For the matrix at the start of this section the pivots are $4, 4, 9$, so $\mathbf{D}^{1/2} = \operatorname{diag}(2, 2, 3)$ and

$$
\mathbf{L} = \mathbf{L}_1\mathbf{D}^{1/2}
= \begin{bmatrix} 2 & 0 & 0 \\ 1 & 2 & 0 \\ 1 & 1 & 3 \end{bmatrix},
\qquad
\mathbf{L}\mathbf{L}' = \begin{bmatrix} 4 & 2 & 2 \\ 2 & 5 & 3 \\ 2 & 3 & 11 \end{bmatrix}
$$

For a symmetric matrix with a zero or negative pivot, such as the one with rows $(1, 2)$ and $(2, 1)$ whose pivots are $1$ and $-3$, the construction fails: a negative pivot has no real square root. Chapter 17 shows that no Cholesky factorization exists at all in that case. Libraries report the failure with an error, which makes the attempt a cheap test of positive definiteness.

```python
A3 = np.array([[4.0, 2.0, 2.0], [2.0, 5.0, 3.0], [2.0, 3.0, 11.0]])
L3 = np.linalg.cholesky(A3)
print(L3)
print(np.allclose(L3 @ L3.T, A3))
try:
    np.linalg.cholesky(np.array([[1.0, 2.0], [2.0, 1.0]]))
except np.linalg.LinAlgError as err:
    print("LinAlgError:", err)
```

The factor agrees with Example 4.12, and the second matrix triggers the error.

### 4.4.1 Simulating Correlated Measurements

Cholesky also runs in the other direction. Suppose we want three simulated measurements per subject with a prescribed table of variances and covariances, the symmetric matrix $\mathbf{A}$ of Example 4.12. A computer produces independent standard normal numbers: a long list of them has average about $0$ and variance about $1$, and knowing one tells you nothing about another. We take these draws as given and build correlation out of them.

Let $\mathbf{Z}$ be an $n \times 3$ matrix of such draws, one row per subject. Define the simulated data matrix $\mathbf{X} = \mathbf{Z}\mathbf{L}'$, where $\mathbf{L}$ is the Cholesky factor of $\mathbf{A}$, so that row $i$ of $\mathbf{X}$ is $\mathbf{L}$ times row $i$ of $\mathbf{Z}$ (written as columns). Each measurement in a row is then a combination of the draws: the first is $2z_1$, the second is $z_1 + 2z_2$, and the third is $z_1 + z_2 + 3z_3$. The sample covariance matrix of a data matrix $\mathbf{X}$ with $n$ rows is $\tfrac{1}{n-1}\mathbf{X}_c'\mathbf{X}_c$, where $\mathbf{X}_c$ is $\mathbf{X}$ with each column centered as in Section 1.4.3 (its $(j,k)$ entry is the sample covariance of columns $j$ and $k$).

**Theorem 4.13 (Sample covariance under a linear map).** Let $\mathbf{Z}$ be $n \times p$ and $\mathbf{L}$ be $p \times p$, and let $\mathbf{X} = \mathbf{Z}\mathbf{L}'$. If $\mathbf{S}_Z$ denotes the sample covariance matrix of $\mathbf{Z}$ (a name used in this section and its exercises only), then the sample covariance matrix of $\mathbf{X}$ is $\mathbf{L}\mathbf{S}_Z\mathbf{L}'$.

*Proof.* Column $j$ of $\mathbf{X}$ is $\sum_k l_{jk}\,\mathbf{z}_{\ast k}$, a linear combination of the columns of $\mathbf{Z}$, and its mean is the same combination of the column means. So centering commutes with the combination: $\mathbf{X}_c = \mathbf{Z}_c\mathbf{L}'$. Then $\tfrac{1}{n-1}\mathbf{X}_c'\mathbf{X}_c = \tfrac{1}{n-1}\mathbf{L}\mathbf{Z}_c'\mathbf{Z}_c\mathbf{L}' = \mathbf{L}\mathbf{S}_Z\mathbf{L}'$ by the transpose rule.

$\square$

For independent standard normal draws, $\mathbf{S}_Z$ is close to $\mathbf{I}$ when $n$ is large: its diagonal entries are sample variances near $1$, and its off-diagonal entries are sample covariances between unrelated columns, near $0$. This is a fact about random draws that we take as given in this book (Chapter 23 gives the exact version with expected values). Granting it, the sample covariance of $\mathbf{X}$ is close to $\mathbf{L}\mathbf{I}\mathbf{L}' = \mathbf{L}\mathbf{L}' = \mathbf{A}$. Adding a vector of means to every row sets the averages. The code below uses $n = 100{,}000$ rows, the means $(50, 60, 70)$, and checks both Theorem 4.13 (exactly) and the closeness to $\mathbf{A}$. All numbers are simulated.

```python
rng = np.random.default_rng(4)
n = 100000
Z = rng.normal(size=(n, 3))
X = np.array([50.0, 60.0, 70.0]) + Z @ L3.T
SZ = np.cov(Z, rowvar=False)
SX = np.cov(X, rowvar=False)
print(X.mean(axis=0))
print(SX)
print(np.allclose(SX, L3 @ SZ @ L3.T))
print(np.abs(SX - A3).max())
```

The sample means are close to $(50, 60, 70)$, the sample covariance matrix is close to $\mathbf{A}$ (the largest entry-wise error is about $0.05$), and the identity of Theorem 4.13 holds to rounding. Chapter 23 runs the same trick in the other direction, to whiten data.

---

## 4.5 Block Elimination, the Schur Complement, and the Inverse of a Partitioned Matrix

Elimination can clear a whole block of columns at once. Partition a square matrix as

$$
\mathbf{A} = \begin{bmatrix} \mathbf{A}_{11} & \mathbf{A}_{12} \\ \mathbf{A}_{21} & \mathbf{A}_{22} \end{bmatrix}
$$

with $\mathbf{A}_{11}$ square and invertible. To clear $\mathbf{A}_{21}$, subtract $\mathbf{A}_{21}\mathbf{A}_{11}^{-1}$ times the first block row from the second, which changes $\mathbf{A}_{22}$ to a new block.

**Definition 4.14 (Schur complement).** For $\mathbf{A}$ partitioned as above with $\mathbf{A}_{11}$ invertible, the *Schur complement* of $\mathbf{A}_{11}$ in $\mathbf{A}$ is

$$
\mathbf{A}/\mathbf{A}_{11} = \mathbf{A}_{22} - \mathbf{A}_{21}\mathbf{A}_{11}^{-1}\mathbf{A}_{12}
$$

**Example 4.15.** Partition the matrix $\mathbf{A}$ of Example 4.12 with $\mathbf{A}_{11} = [4]$, $\mathbf{A}_{12} = [2 \;\; 2]$, $\mathbf{A}_{21} = \mathbf{A}_{12}'$, and $\mathbf{A}_{22} = \begin{bmatrix} 5 & 3 \\ 3 & 11 \end{bmatrix}$. Then

$$
\mathbf{A}/\mathbf{A}_{11} = \begin{bmatrix} 5 & 3 \\ 3 & 11 \end{bmatrix} - \tfrac14\begin{bmatrix} 2 \\ 2 \end{bmatrix}\begin{bmatrix} 2 & 2 \end{bmatrix}
= \begin{bmatrix} 4 & 2 \\ 2 & 10 \end{bmatrix}
$$

which is the lower right $2 \times 2$ block that scalar elimination leaves after the first step (its pivots, $4$ and then $10 - 1 = 9$, are the remaining pivots of Example 4.12). In general the Schur complement is what remains of the second block after the first block has been eliminated.

**Theorem 4.16 (Block factorization).** If $\mathbf{A}_{11}$ is invertible, then

$$
\begin{bmatrix} \mathbf{A}_{11} & \mathbf{A}_{12} \\ \mathbf{A}_{21} & \mathbf{A}_{22} \end{bmatrix}
= \begin{bmatrix} \mathbf{I} & \mathbf{O} \\ \mathbf{A}_{21}\mathbf{A}_{11}^{-1} & \mathbf{I} \end{bmatrix}
\begin{bmatrix} \mathbf{A}_{11} & \mathbf{O} \\ \mathbf{O} & \mathbf{A}/\mathbf{A}_{11} \end{bmatrix}
\begin{bmatrix} \mathbf{I} & \mathbf{A}_{11}^{-1}\mathbf{A}_{12} \\ \mathbf{O} & \mathbf{I} \end{bmatrix}
$$

and $\mathbf{A}$ is invertible exactly when $\mathbf{A}/\mathbf{A}_{11}$ is.

*Proof.* Multiply the last two factors using blocks (Section 2.5):

$$
\begin{bmatrix} \mathbf{A}_{11} & \mathbf{O} \\ \mathbf{O} & \mathbf{A}/\mathbf{A}_{11} \end{bmatrix}
\begin{bmatrix} \mathbf{I} & \mathbf{A}_{11}^{-1}\mathbf{A}_{12} \\ \mathbf{O} & \mathbf{I} \end{bmatrix}
= \begin{bmatrix} \mathbf{A}_{11} & \mathbf{A}_{12} \\ \mathbf{O} & \mathbf{A}/\mathbf{A}_{11} \end{bmatrix}
$$

Multiplying on the left by the first factor leaves the first block row alone and adds $\mathbf{A}_{21}\mathbf{A}_{11}^{-1}$ times it to the second, giving block $(2,1)$ equal to $\mathbf{A}_{21}\mathbf{A}_{11}^{-1}\mathbf{A}_{11} = \mathbf{A}_{21}$ and block $(2,2)$ equal to $\mathbf{A}_{21}\mathbf{A}_{11}^{-1}\mathbf{A}_{12} + \mathbf{A}/\mathbf{A}_{11} = \mathbf{A}_{22}$. For the last claim, the outer factors are invertible (their inverses are the same matrices with the sign of the off-diagonal block flipped). So $\mathbf{A}$ is invertible if and only if the block diagonal matrix in the middle, call it $\mathbf{B}$, is. If $\mathbf{A}/\mathbf{A}_{11}$ has an inverse, then $\mathbf{B}$ has the inverse with diagonal blocks $\mathbf{A}_{11}^{-1}$ and $(\mathbf{A}/\mathbf{A}_{11})^{-1}$. Conversely, if $\mathbf{B}$ has an inverse with blocks $\mathbf{B}_{ij}$, then $\mathbf{B}\mathbf{B}^{-1} = \mathbf{I}$ gives $(\mathbf{A}/\mathbf{A}_{11})\mathbf{B}_{22} = \mathbf{I}$ in block $(2,2)$, and $\mathbf{B}^{-1}\mathbf{B} = \mathbf{I}$ gives $\mathbf{B}_{22}(\mathbf{A}/\mathbf{A}_{11}) = \mathbf{I}$, so $\mathbf{B}_{22}$ is the inverse of $\mathbf{A}/\mathbf{A}_{11}$.

$\square$

Inverting the three factors and multiplying in reverse order, $\mathbf{A}^{-1} = (\text{third})^{-1}(\text{second})^{-1}(\text{first})^{-1}$, gives the inverse of a partitioned matrix.

**Theorem 4.17 (Inverse of a partitioned matrix).** If $\mathbf{A}_{11}$ and $\mathbf{A}/\mathbf{A}_{11}$ are invertible, write $\mathbf{S}^{\ast} = (\mathbf{A}/\mathbf{A}_{11})^{-1}$ (an abbreviation local to this section). Then

$$
\mathbf{A}^{-1} = \begin{bmatrix}
\mathbf{A}_{11}^{-1} + \mathbf{A}_{11}^{-1}\mathbf{A}_{12}\mathbf{S}^{\ast}\mathbf{A}_{21}\mathbf{A}_{11}^{-1} & -\mathbf{A}_{11}^{-1}\mathbf{A}_{12}\mathbf{S}^{\ast} \\
-\mathbf{S}^{\ast}\mathbf{A}_{21}\mathbf{A}_{11}^{-1} & \mathbf{S}^{\ast}
\end{bmatrix}
$$

*Proof.* By Theorem 4.16 and the rule $(\mathbf{M}\mathbf{N}\mathbf{K})^{-1} = \mathbf{K}^{-1}\mathbf{N}^{-1}\mathbf{M}^{-1}$,

$$
\mathbf{A}^{-1}
= \begin{bmatrix} \mathbf{I} & -\mathbf{A}_{11}^{-1}\mathbf{A}_{12} \\ \mathbf{O} & \mathbf{I} \end{bmatrix}
\begin{bmatrix} \mathbf{A}_{11}^{-1} & \mathbf{O} \\ \mathbf{O} & \mathbf{S}^{\ast} \end{bmatrix}
\begin{bmatrix} \mathbf{I} & \mathbf{O} \\ -\mathbf{A}_{21}\mathbf{A}_{11}^{-1} & \mathbf{I} \end{bmatrix}
$$

The product of the first two factors has block rows $(\mathbf{A}_{11}^{-1},\; -\mathbf{A}_{11}^{-1}\mathbf{A}_{12}\mathbf{S}^{\ast})$ and $(\mathbf{O},\; \mathbf{S}^{\ast})$. Multiplying this on the right by the third factor gives block $(1,1)$ equal to $\mathbf{A}_{11}^{-1} + (-\mathbf{A}_{11}^{-1}\mathbf{A}_{12}\mathbf{S}^{\ast})(-\mathbf{A}_{21}\mathbf{A}_{11}^{-1})$, block $(1,2)$ equal to $-\mathbf{A}_{11}^{-1}\mathbf{A}_{12}\mathbf{S}^{\ast}$, block $(2,1)$ equal to $-\mathbf{S}^{\ast}\mathbf{A}_{21}\mathbf{A}_{11}^{-1}$, and block $(2,2)$ equal to $\mathbf{S}^{\ast}$, which are the blocks of the theorem.

$\square$

The theorem says that inverting a large matrix can be reduced to inverting two smaller ones, $\mathbf{A}_{11}$ and the Schur complement. Block elimination is also how to understand a regression with an intercept.

**Example 4.18 (The five students, with an intercept).** Let $\mathbf{X}$ be the $5 \times 2$ design matrix with a column of ones and the hours vector of Chapter 1, so that $\mathbf{X}'\mathbf{X}$ is a $2 \times 2$ matrix whose blocks are $1 \times 1$:

$$
\mathbf{X}'\mathbf{X} = \begin{bmatrix} 5 & 25 \\ 25 & 155 \end{bmatrix},
\qquad \mathbf{A}_{11} = [5],\quad
\mathbf{A}/\mathbf{A}_{11} = 155 - 25\cdot\tfrac15\cdot 25 = 30
$$

The Schur complement is $30 = \lVert\mathbf{x}_c\rVert^2$, the squared length of the centered hours of Example 1.18: eliminating the intercept column leaves the centered hours. By Theorem 4.17 the inverse is

$$
(\mathbf{X}'\mathbf{X})^{-1}
= \begin{bmatrix} \tfrac15 + \tfrac15\cdot 25\cdot\tfrac{1}{30}\cdot 25\cdot\tfrac15 & -\tfrac15\cdot 25\cdot\tfrac{1}{30} \\[2pt] -\tfrac{1}{30}\cdot 25\cdot\tfrac15 & \tfrac{1}{30} \end{bmatrix}
= \begin{bmatrix} \tfrac{31}{30} & -\tfrac16 \\[2pt] -\tfrac16 & \tfrac{1}{30} \end{bmatrix}
$$

The first entry is $\tfrac15 + \tfrac{25}{30}$, which is $\tfrac{1}{5} + \bar{x}^2/\lVert\mathbf{x}_c\rVert^2$ with $\bar{x} = 5$ and $5$ students. The bottom right entry $1/30$ is the number that Chapter 23 shows sets the uncertainty of the fitted slope.

```python
rng = np.random.default_rng(5)
M = rng.normal(size=(5, 5)) + 3 * np.eye(5)
A11, A12, A21, A22 = M[:2, :2], M[:2, 2:], M[2:, :2], M[2:, 2:]
A11i = np.linalg.inv(A11)
Sinv = np.linalg.inv(A22 - A21 @ A11i @ A12)
Minv = np.block([[A11i + A11i @ A12 @ Sinv @ A21 @ A11i,
                  -A11i @ A12 @ Sinv],
                 [-Sinv @ A21 @ A11i, Sinv]])
print(np.allclose(Minv, np.linalg.inv(M)))

hours = np.array([2.0, 3.0, 5.0, 6.0, 9.0])
Xd = np.column_stack([np.ones(5), hours])
G = Xd.T @ Xd
print(G, G[1, 1] - G[1, 0] * G[0, 1] / G[0, 0])
print(np.linalg.inv(G) * 30)
```

The first check confirms the partitioned inverse on a random $5 \times 5$ matrix with a $2 \times 2$ leading block. The second reproduces the Schur complement $30$ and the inverse of Example 4.18, scaled by $30$ to give integers.

---

## 4.6 The Sherman-Morrison-Woodbury Formula

A fitted regression has been computed from $n$ students, and a new student arrives. The design matrix gains one row, and the coefficients must change. Refitting from scratch means forming and factoring $\mathbf{X}'\mathbf{X}$ again, which costs on the order of $p^3$ operations for $p$ predictors. But the new $\mathbf{X}'\mathbf{X}$ differs from the old one by one rank-one matrix, and an inverse can be updated for much less.

Let $\mathbf{u}$ be the new row, written as a column of $p$ entries, so that the new design matrix is $\mathbf{X}$ with $\mathbf{u}'$ stacked below. By block multiplication the new Gram matrix is $\mathbf{X}'\mathbf{X} + \mathbf{u}\mathbf{u}'$. We want the inverse of a matrix plus a product of a column and a row. In the theorem the matrix $\mathbf{A}$ is $n \times n$; for the regression, $\mathbf{A} = \mathbf{X}'\mathbf{X}$ and $n$ is the number of predictors.

**Theorem 4.19 (Sherman-Morrison-Woodbury).** Let $\mathbf{A}$ be $n \times n$ and invertible, $\mathbf{B}$ be $n \times k$, $\mathbf{C}$ be $k \times k$ and invertible, and $\mathbf{F}$ be $k \times n$. If $\mathbf{C}^{-1} + \mathbf{F}\mathbf{A}^{-1}\mathbf{B}$ is invertible, then $\mathbf{A} + \mathbf{B}\mathbf{C}\mathbf{F}$ is invertible and

$$
(\mathbf{A} + \mathbf{B}\mathbf{C}\mathbf{F})^{-1}
= \mathbf{A}^{-1} - \mathbf{A}^{-1}\mathbf{B}\bigl(\mathbf{C}^{-1} + \mathbf{F}\mathbf{A}^{-1}\mathbf{B}\bigr)^{-1}\mathbf{F}\mathbf{A}^{-1}
$$

*Proof.* Write $\mathbf{K} = \mathbf{C}^{-1} + \mathbf{F}\mathbf{A}^{-1}\mathbf{B}$ and let $\mathbf{W}$ be the matrix on the right of the formula. We multiply $\mathbf{A} + \mathbf{B}\mathbf{C}\mathbf{F}$ by $\mathbf{W}$:

$$
\begin{aligned}
(\mathbf{A} + \mathbf{B}\mathbf{C}\mathbf{F})\,\mathbf{W}
&= \mathbf{I} + \mathbf{B}\mathbf{C}\mathbf{F}\mathbf{A}^{-1} - (\mathbf{B} + \mathbf{B}\mathbf{C}\mathbf{F}\mathbf{A}^{-1}\mathbf{B})\mathbf{K}^{-1}\mathbf{F}\mathbf{A}^{-1} \\
&= \mathbf{I} + \mathbf{B}\mathbf{C}\mathbf{F}\mathbf{A}^{-1} - \mathbf{B}\mathbf{C}\,(\mathbf{C}^{-1} + \mathbf{F}\mathbf{A}^{-1}\mathbf{B})\,\mathbf{K}^{-1}\mathbf{F}\mathbf{A}^{-1} \\
&= \mathbf{I} + \mathbf{B}\mathbf{C}\mathbf{F}\mathbf{A}^{-1} - \mathbf{B}\mathbf{C}\mathbf{F}\mathbf{A}^{-1} = \mathbf{I}
\end{aligned}
$$

where the second line factors $\mathbf{B}\mathbf{C}$ out on the left of $\mathbf{C}^{-1} + \mathbf{F}\mathbf{A}^{-1}\mathbf{B}$, and the third uses $\mathbf{K}\mathbf{K}^{-1} = \mathbf{I}$. For a square matrix a right inverse is the inverse (Section 3.6), so $\mathbf{W}$ is the inverse of $\mathbf{A} + \mathbf{B}\mathbf{C}\mathbf{F}$.

$\square$

The case $k = 1$, with $\mathbf{B} = \mathbf{u}$, $\mathbf{F} = \mathbf{v}'$, and $\mathbf{C} = [1]$, is the *Sherman-Morrison formula*:

$$
(\mathbf{A} + \mathbf{u}\mathbf{v}')^{-1} = \mathbf{A}^{-1} - \frac{\mathbf{A}^{-1}\mathbf{u}\mathbf{v}'\mathbf{A}^{-1}}{1 + \mathbf{v}'\mathbf{A}^{-1}\mathbf{u}}
$$

The matrix $\mathbf{C}^{-1} + \mathbf{F}\mathbf{A}^{-1}\mathbf{B}$ is now the number $1 + \mathbf{v}'\mathbf{A}^{-1}\mathbf{u}$, so the only inversion is a division. The cost is two matrix-vector products and one outer product, about $n^2$ operations, against about $n^3$ for a new inverse. When $n$ is huge and $k$ is small, the Woodbury form replaces an $n \times n$ inversion with a $k \times k$ one.

**Example 4.20 (A sixth student).** With the five students of Example 4.18, $\mathbf{A} = \mathbf{X}'\mathbf{X}$ and $\mathbf{A}^{-1}$ are known. A sixth student studied $4$ hours and scored $61$ (made-up values), so $\mathbf{u} = (1, 4)'$. Then

$$
\mathbf{g} = \mathbf{A}^{-1}\mathbf{u} = \begin{bmatrix} \tfrac{31}{30} - \tfrac{4}{6} \\[2pt] -\tfrac16 + \tfrac{4}{30} \end{bmatrix} = \begin{bmatrix} \tfrac{11}{30} \\[2pt] -\tfrac{1}{30} \end{bmatrix},
\qquad
h = 1 + \mathbf{u}'\mathbf{g} = 1 + \tfrac{11}{30} - \tfrac{4}{30} = \tfrac{37}{30}
$$

and, because $\mathbf{A}$ is symmetric, $\mathbf{v}'\mathbf{A}^{-1} = \mathbf{u}'\mathbf{A}^{-1} = \mathbf{g}'$. So

$$
(\mathbf{A} + \mathbf{u}\mathbf{u}')^{-1} = \mathbf{A}^{-1} - \frac{1}{h}\mathbf{g}\mathbf{g}'
= \begin{bmatrix} \tfrac{31}{30} & -\tfrac16 \\[2pt] -\tfrac16 & \tfrac1{30} \end{bmatrix}
- \frac{1}{1110}\begin{bmatrix} 121 & -11 \\ -11 & 1 \end{bmatrix}
= \frac{1}{185}\begin{bmatrix} 171 & -29 \\ -29 & 6 \end{bmatrix}
$$

and the new Gram matrix $\begin{bmatrix} 6 & 29 \\ 29 & 171 \end{bmatrix}$ times this matrix is $\mathbf{I}$, which checks the update.

The coefficients can be updated too, without forming the inverse. Let $\mathbf{b}$ solve $\mathbf{A}\mathbf{b} = \mathbf{X}'\mathbf{y}$ and let $y_0$ be the new student's score. The new coefficients solve $(\mathbf{A} + \mathbf{u}\mathbf{u}')\mathbf{b}_{\text{new}} = \mathbf{X}'\mathbf{y} + y_0\mathbf{u}$. Applying Sherman-Morrison and simplifying (Exercise 4.15) gives

$$
\mathbf{b}_{\text{new}} = \mathbf{b} + \mathbf{g}\,\frac{y_0 - \mathbf{u}'\mathbf{b}}{h}
$$

The factor $y_0 - \mathbf{u}'\mathbf{b}$ is how far the old fit misses the new student. The old fit gives $\mathbf{b} = (47.33, 4.133)'$, predicts $63.87$ for the new student, and misses by $-2.87$. The new coefficients are the old ones plus $\mathbf{g}$ times $-2.87/h$, a nudge in the direction of the miss.

```python
y = np.array([60.0, 55.0, 72.0, 66.0, 87.0])
Ginv = np.linalg.inv(G)
bcoef = Ginv @ (Xd.T @ y)
u = np.array([1.0, 4.0])
y0 = 61.0
g = Ginv @ u
h = 1.0 + u @ g
Ginv_new = Ginv - np.outer(g, g) / h
b_new = bcoef + g * (y0 - u @ bcoef) / h
X6 = np.vstack([Xd, u])
y6 = np.append(y, y0)
print(Ginv_new * 185)
print(bcoef, b_new)
print(np.linalg.solve(X6.T @ X6, X6.T @ y6))
```

The updated inverse times $185$ is the integer matrix of Example 4.20, and the updated coefficients $(46.48, 4.211)'$ match a full refit with all six students. The update is exact in exact arithmetic. In floating point, updating an explicit inverse many times lets rounding errors accumulate, and large software updates a factorization instead (the QR factorization of Chapter 11, for example). The formula remains the clearest way to see how one observation moves a fit, and it returns in the study of leverage in Chapter 10.

---

## 4.7 Python Lab

This lab collects the experiments that depend on having a factorization to reuse. It uses `scipy.linalg` for `solve_triangular`, `cho_factor`, and `cho_solve`, as an announced exception: `numpy` has no routine that solves with a triangular matrix, and its `solve` refactors each time.

### 4.7.1 Cholesky From Scratch

The entries of $\mathbf{L}$ can be read off $\mathbf{A} = \mathbf{L}\mathbf{L}'$ column by column. For $i \ge j$, the $(i, j)$ entry of $\mathbf{L}\mathbf{L}'$ is $\sum_{k=1}^{j} l_{ik}l_{jk}$, which gives $l_{jj}^2 = a_{jj} - \sum_{k<j} l_{jk}^2$ and $l_{ij}\,l_{jj} = a_{ij} - \sum_{k<j} l_{ik}l_{jk}$. The quantity under the square root is the $j$th pivot, so a nonpositive value signals that $\mathbf{A}$ has no Cholesky factorization.

```python
def cholesky(A):
    """Cholesky factor of a symmetric matrix, built column by column."""
    n = A.shape[0]
    L = np.zeros((n, n))
    for j in range(n):
        d = A[j, j] - L[j, :j] @ L[j, :j]
        if d <= 0.0:
            raise ValueError(f"not positive definite: pivot {d:.3g}")
        L[j, j] = np.sqrt(d)
        L[j + 1:, j] = (A[j + 1:, j] - L[j + 1:, :j] @ L[j, :j]) / L[j, j]
    return L


rng = np.random.default_rng(6)
W = rng.normal(size=(50, 6))
Aspd = W.T @ W + np.eye(6)
print(np.abs(cholesky(Aspd) - np.linalg.cholesky(Aspd)).max())
```

The difference from `np.linalg.cholesky` is at the level of rounding error.

### 4.7.2 The Heat Problem With a Stored Factorization

The grid thread is a rod with its two ends held at temperature $0$, and a heat source along its length. We record the temperature at $n$ equally spaced interior points, spaced $h = 1/(n+1)$ apart. The steady temperatures $u_1, \dots, u_n$ satisfy $-u_{i-1} + 2u_i - u_{i+1} = h^2 f_i$, where $f_i$ is the source at point $i$ (with $u_0 = u_{n+1} = 0$). In matrix form this is $\mathbf{T}\mathbf{u} = h^2\mathbf{f}$, where $\mathbf{T}$ has $2$ on the diagonal and $-1$ on the two neighboring diagonals. For $n = 3$ the pivots are $2$, $\tfrac32$, $\tfrac43$ (in general $(i+1)/i$), all positive, so the Cholesky factor exists, and it has nonzero entries only on the diagonal and the one below.

The source $f = 2$ (constant) has a known answer: the temperatures $u_i = x_i(1 - x_i)$ at the points $x_i = ih$, because second differences of a quadratic are exact. The source $f(x) = \pi^2\sin(\pi x)$ has the continuous answer $\sin(\pi x)$, which the grid reproduces only to about $h^2$. We solve both with one stored factorization, passing both right-hand sides as the columns of one matrix.

```python
n = 50
h = 1.0 / (n + 1)
xg = h * np.arange(1, n + 1)
T = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
Lc = np.linalg.cholesky(T)
F = np.column_stack([2 * np.ones(n), np.pi**2 * np.sin(np.pi * xg)])
Yc = sla.solve_triangular(Lc, h**2 * F, lower=True)
Uc = sla.solve_triangular(Lc.T, Yc, lower=False)
print(np.abs(Uc[:, 0] - xg * (1 - xg)).max())
print(np.abs(Uc[:, 1] - np.sin(np.pi * xg)).max())
cf = sla.cho_factor(T)
print(np.abs(sla.cho_solve(cf, h**2 * F) - Uc).max())
print(np.count_nonzero(Lc), np.count_nonzero(T), n * n)
```

The first line prints an error at the level of rounding for the quadratic profile, and the second prints about $3 \times 10^{-4}$ for the sine source, the error of the grid. The library pair `cho_factor` and `cho_solve` gives the same answer as the two triangular solves. The matrix $\mathbf{T}$ has $3n - 2 = 148$ nonzero entries, its Cholesky factor has $2n - 1 = 99$, and a dense matrix of this size would have $2500$.

### 4.7.3 Fill-In and Timing

The factor of a tridiagonal matrix is bidiagonal: elimination has only one entry to clear in each column, so nothing below the subdiagonal fills in. The inverse behaves differently. Figure 4.1 shows the nonzero patterns of $\mathbf{T}$, its Cholesky factor, and its inverse for $n = 12$. Figure 4.2 times the reuse of a factorization for a dense symmetric positive definite matrix of size $800$ and $k$ right-hand sides, comparing a fresh factorization for each right-hand side with one factorization for all of them.

```python
import time
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

Path("figures/ch04").mkdir(parents=True, exist_ok=True)
BLUE, ORANGE = "#1f77b4", "#d95f02"

n = 12
T12 = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
mats = [("T", T12), ("Cholesky factor of T", np.linalg.cholesky(T12)),
        ("inverse of T", np.linalg.inv(T12))]
fig, axes = plt.subplots(1, 3, figsize=(10, 4.0))
for ax, (name, M12) in zip(axes, mats):
    ax.imshow(np.abs(M12) > 1e-12, cmap="Blues", vmin=0, vmax=1.6)
    nnz = np.count_nonzero(np.abs(M12) > 1e-12)
    ax.set_title(f"{name}\n{nnz} nonzeros", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
fig.savefig("figures/ch04/fig_4_1_fill_in.png", dpi=150,
            bbox_inches="tight", pad_inches=0.15)
plt.close(fig)


def best_time(fn, reps=3):
    best = np.inf
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


rng = np.random.default_rng(8)
m, ks = 800, [1, 5, 10, 20, 40]
Wm = rng.normal(size=(m, m))
Am = Wm @ Wm.T + m * np.eye(m)
Bm = rng.normal(size=(m, max(ks)))
t_again, t_once = [], []
for k in ks:
    t_again.append(best_time(lambda: [
        sla.cho_solve(sla.cho_factor(Am), Bm[:, j]) for j in range(k)]))
    t_once.append(best_time(
        lambda: sla.cho_solve(sla.cho_factor(Am), Bm[:, :k])))

fig, ax = plt.subplots(figsize=(5.5, 3.8))
ax.plot(ks, t_again, "o-", color=BLUE, label="factor again each time")
ax.plot(ks, t_once, "s-", color=ORANGE, label="factor once, reuse")
ax.set_xlabel("number of right-hand sides k (n = 800)")
ax.set_ylabel("seconds")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figures/ch04/fig_4_2_timing.png", dpi=150)
plt.close(fig)
print(np.round(np.array(t_again) / np.array(t_once), 1))
```

![Figure 4.1. Nonzero patterns (dark squares) for $n = 12$. The tridiagonal matrix $\mathbf{T}$ and its Cholesky factor are sparse, and the inverse of $\mathbf{T}$ has no zero entries.](../figures/ch04/fig_4_1_fill_in.png)

![Figure 4.2. For a matrix of size $800$, the time to handle $k$ right-hand sides grows steadily with $k$ when the factorization is repeated for each one, and stays near the cost of a single solve when the factorization is done once.](../figures/ch04/fig_4_2_timing.png)

The printed ratios are the time with a fresh factorization each time divided by the time with one factorization. They grow with $k$ and are well above $1$ for $k = 10$ and beyond. The exact values depend on the machine, and the pattern holds on any machine: the factorization is the expensive part, and it is paid for once.

---

## Exercises

### Math Exercises

#### Warm-Up

**4.1.** Find the LU factorization of $\mathbf{A} = \begin{bmatrix} 2 & 1 & 1 \\ 4 & 5 & 4 \\ -2 & 8 & 9 \end{bmatrix}$ by forward elimination, listing the multipliers. Check by multiplying $\mathbf{L}\mathbf{U}$.

**4.2.** Using the factorization of Exercise 4.1, solve $\mathbf{A}\mathbf{x} = \mathbf{b}$ for $\mathbf{b} = (3, 7, 8)'$ and for $\mathbf{b} = (1, 0, 0)'$, showing each forward and back substitution.

**4.3.** Show that $\begin{bmatrix} 0 & 3 \\ 2 & 1 \end{bmatrix}$ has no LU factorization, and find $\boldsymbol{\Pi}$, $\mathbf{L}$, $\mathbf{U}$ with $\boldsymbol{\Pi}\mathbf{A} = \mathbf{L}\mathbf{U}$.

**4.4.** For $\mathbf{A} = \begin{bmatrix} 4 & 6 \\ 6 & 10 \end{bmatrix}$ find the LDL' factorization and the Cholesky factorization.

**4.5.** For each matrix, decide from its pivots whether a Cholesky factorization exists: (a) $\begin{bmatrix} 1 & 2 \\ 2 & 1 \end{bmatrix}$, (b) $\begin{bmatrix} 1 & 2 \\ 2 & 4 \end{bmatrix}$, (c) $\begin{bmatrix} 2 & -1 \\ -1 & 2 \end{bmatrix}$.

**4.6.** Let $\mathbf{A} = \begin{bmatrix} 1 & 0 & 2 & 1 \\ 0 & 1 & 1 & 3 \\ 2 & 1 & 7 & 5 \\ 1 & 3 & 5 & 12 \end{bmatrix}$ be partitioned into $2 \times 2$ blocks. Compute the Schur complement $\mathbf{A}/\mathbf{A}_{11}$.

#### Core

**4.7.** For the matrix $\mathbf{L}$ of Section 4.1, compute $\mathbf{L}^{-1} = \mathbf{G}_2\mathbf{G}_1$ from the elimination matrices of the proof of Theorem 4.2. Which entries of $\mathbf{L}^{-1}$ are the negatives of multipliers, and which are not? Explain why $\mathbf{L}$, not $\mathbf{L}^{-1}$, is the matrix in which the multipliers sit unchanged.

**4.8.** (a) Count the multiplications and divisions in forward substitution for a unit lower triangular $n \times n$ matrix, and in back substitution for an upper triangular matrix with a nonzero diagonal. (b) Conclude that one solve with a stored LU factorization uses $n^2$ multiplications and divisions in all.

**4.9.** Let $\mathbf{T}$ be an invertible tridiagonal matrix that elimination can factor without row interchanges. Show that $\mathbf{L}$ is zero except on the diagonal and the first subdiagonal, and that $\mathbf{U}$ is zero except on the diagonal and the first superdiagonal.

**4.10.** Find the Cholesky factor of $\mathbf{A} = \begin{bmatrix} 9 & 3 & -3 \\ 3 & 5 & 1 \\ -3 & 1 & 3 \end{bmatrix}$ by elimination, and use it to solve $\mathbf{A}\mathbf{x} = (9, 9, 1)'$ with two triangular solves.

**4.11.** (a) Find the Cholesky factor of $\begin{bmatrix} 1 & \rho \\ \rho & 1 \end{bmatrix}$ for $-1 < \rho < 1$. (b) Explain how this gives the construction $\mathbf{y} = 0.6\,\mathbf{x} + 0.8\,\mathbf{z}$ of Coding Exercise 1.C4, and say what the sample correlation of the two columns of $\mathbf{Z}\mathbf{L}'$ is close to.

**4.12.** Let $\mathbf{A}$ have the Cholesky factor $\mathbf{L}$. Show that for $c > 0$ the matrix $c\mathbf{A}$ has Cholesky factor $\sqrt{c}\,\mathbf{L}$, and that for a diagonal $\mathbf{D}$ with positive diagonal the matrix $\mathbf{D}\mathbf{A}\mathbf{D}$ has Cholesky factor $\mathbf{D}\mathbf{L}$. Where does a table of correlations come from, in this language?

**4.13.** Find the inverse of the matrix $\mathbf{A}$ of Exercise 4.6 using Theorem 4.17.

**4.14.** Prove the Sherman-Morrison formula directly, by multiplying $(\mathbf{A} + \mathbf{u}\mathbf{v}')$ by the proposed inverse. Then show that if $1 + \mathbf{v}'\mathbf{A}^{-1}\mathbf{u} = 0$, the matrix $\mathbf{A} + \mathbf{u}\mathbf{v}'$ is not invertible, by finding a nonzero vector that it sends to $\mathbf{0}$.

**4.15.** Derive the coefficient update $\mathbf{b}_{\text{new}} = \mathbf{b} + \mathbf{g}(y_0 - \mathbf{u}'\mathbf{b})/h$ of Section 4.6 from the Sherman-Morrison formula.

#### Stretch

**4.16.** (Removing an observation) Show that $(\mathbf{A} - \mathbf{u}\mathbf{u}')^{-1} = \mathbf{A}^{-1} + \dfrac{\mathbf{A}^{-1}\mathbf{u}\mathbf{u}'\mathbf{A}^{-1}}{1 - \mathbf{u}'\mathbf{A}^{-1}\mathbf{u}}$ when $1 - \mathbf{u}'\mathbf{A}^{-1}\mathbf{u} \ne 0$. Apply it to the six-student Gram matrix of Example 4.20 to remove the sixth student and recover $\mathbf{A}^{-1}$.

**4.17.** Suppose $\mathbf{A} = \mathbf{L}\mathbf{U}$ is an LU factorization with $\mathbf{A}$ partitioned in blocks and $\mathbf{L}$, $\mathbf{U}$ partitioned conformably, with $\mathbf{A}_{11}$ invertible. Show that $\mathbf{A}/\mathbf{A}_{11} = \mathbf{L}_{22}\mathbf{U}_{22}$, and conclude that the block of $\mathbf{A}$ that remains after the first block of columns is eliminated is the Schur complement.

**4.18.** Suppose $\mathbf{A}_{22}$ and $\mathbf{A}_{11}$ are both invertible, and write $\mathbf{A}/\mathbf{A}_{22} = \mathbf{A}_{11} - \mathbf{A}_{12}\mathbf{A}_{22}^{-1}\mathbf{A}_{21}$. Show that the $(1,1)$ block of $\mathbf{A}^{-1}$ is $(\mathbf{A}/\mathbf{A}_{22})^{-1}$, assuming this Schur complement is invertible. (Hint: the matrix with its two block rows and two block columns swapped is $\boldsymbol{\Pi}\mathbf{A}\boldsymbol{\Pi}'$ for a block permutation matrix $\boldsymbol{\Pi}$, and its inverse is $\boldsymbol{\Pi}\mathbf{A}^{-1}\boldsymbol{\Pi}'$. Apply Theorem 4.17 to it.)

**4.19.** Show that $(\mathbf{I}_n + \mathbf{B}\mathbf{B}')^{-1} = \mathbf{I}_n - \mathbf{B}(\mathbf{I}_k + \mathbf{B}'\mathbf{B})^{-1}\mathbf{B}'$ for an $n \times k$ matrix $\mathbf{B}$. Use it to explain how to invert $\mathbf{I}_{10000} + \mathbf{B}\mathbf{B}'$ with $k = 3$ using only a $3 \times 3$ inversion.

### Coding Exercises

**4.C1.** Simulate $n = 100{,}000$ correlated pairs with seed 12 and target correlation $0.6$, as $\mathbf{Z}\mathbf{L}'$ with $\mathbf{L}$ from Exercise 4.11. Print the sample covariance matrix. Then rotate the draws first, forming $\mathbf{Z}\mathbf{W}'\mathbf{L}'$ where $\mathbf{W} = \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}$ is the $30^\circ$ ($\theta = \pi/6$) rotation matrix (so $\mathbf{W}'\mathbf{W} = \mathbf{I}_2$), and print its sample covariance matrix. Compare both with the target and with each other. Which matrix plays the role of $\mathbf{L}$ in Theorem 4.13 for each sample, and why are both sample covariances near the target even though the draws differ?

**4.C2.** Start from the five students of Example 4.18. Simulate five more students with seed 21 (hours uniform on $[1, 10]$, score $= 50 + 4\cdot\text{hours} +$ normal noise with standard deviation $5$). Add them one at a time, updating $(\mathbf{X}'\mathbf{X})^{-1}$ and the coefficients with Sherman-Morrison. After each step print the largest difference between the updated inverse and a fresh `np.linalg.inv`, and the current slope. What do you see?

**4.C3.** For $\varepsilon = 10^{-k}$ with $k = 1, 3, 5, 7, 9, 11, 13, 15, 17$, solve $\begin{bmatrix} \varepsilon & 1 \\ 1 & 1 \end{bmatrix}\mathbf{x} = (1, 2)'$ with `lu_nopivot` and with `lu_pivot` (both from the chapter), and with `np.linalg.solve`. Print the error in $x_1$ for each method, using the exact value $1/(1 - \varepsilon)$. At what $k$ does the unpivoted error become visible, and why?

---

## What Comes Next

With Chapters 1 to 4 we have vectors, matrices, and the machinery of solving $\mathbf{A}\mathbf{x} = \mathbf{b}$. What we do not yet have is a language for what a matrix can and cannot reach. Chapter 5 begins that language with subspaces and span: the set of all vectors that a matrix can produce is a subspace, and the questions of Chapter 3 (is there a solution, is it unique) become questions about it. The factorizations of this chapter return in Chapter 11 as the QR factorization, in Chapter 17 as one of four tests for positive definiteness, and in Chapter 23, where Cholesky whitens and simulates.
