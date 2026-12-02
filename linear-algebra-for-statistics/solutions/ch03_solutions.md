# Solutions to Chapter 3

Worked solutions to the exercises of Chapter 3, in the same order as the exercises. Try each exercise before you read its solution. The routines of the chapter are repeated in the first code block so that this file runs on its own.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)


def forward_eliminate(A, b, partial=False):
    """Reduce [A | b] to upper triangular form. Returns U, c, ops."""
    U = np.array(A, dtype=float)
    c = np.array(b, dtype=float)
    n = U.shape[0]
    ops = 0
    for k in range(n - 1):
        col = U[k:, k]
        if partial:
            p = k + np.argmax(np.abs(col))
        else:
            nonzero = np.nonzero(col)[0]
            p = k + (nonzero[0] if len(nonzero) else 0)
        if U[p, k] == 0:
            continue
        if p != k:
            U[[k, p]] = U[[p, k]]
            c[[k, p]] = c[[p, k]]
        for i in range(k + 1, n):
            m = U[i, k] / U[k, k]
            U[i, k] = 0.0
            U[i, k + 1:] -= m * U[k, k + 1:]
            c[i] -= m * c[k]
            ops += n - k - 1
    return U, c, ops


def back_substitute(U, c):
    """Solve U x = c for upper triangular U with nonzero diagonal."""
    n = len(c)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (c[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


def solve_by_elimination(A, b, partial=False):
    U, c, _ = forward_eliminate(A, b, partial)
    zero = np.nonzero(np.diag(U) == 0)[0]
    if len(zero) > 0:
        raise np.linalg.LinAlgError(f"zero pivot in row {zero[0]}")
    return back_substitute(U, c)


def rref(A, tol=1e-12):
    """Gauss-Jordan elimination. Returns R and the pivot columns."""
    R = np.array(A, dtype=float)
    m, n = R.shape
    pivots = []
    row = 0
    for col in range(n):
        if row == m:
            break
        p = row + np.argmax(np.abs(R[row:, col]))
        if abs(R[p, col]) < tol:
            continue
        R[[row, p]] = R[[p, row]]
        R[row] /= R[row, col]
        for i in range(m):
            if i != row:
                R[i] -= R[i, col] * R[row]
        pivots.append(col)
        row += 1
    R[np.abs(R) < tol] = 0.0
    return R, pivots
```

## Math Exercises

### Warm-Up

**3.1.** The augmented matrix is

$$
\left[\begin{array}{ccc|c} 1 & 1 & 2 & 4 \\ 2 & 3 & 1 & 1 \\ 1 & -1 & -1 & 0 \end{array}\right]
$$

The first pivot is 1. The multipliers are $2$ (for row 2) and $1$ (for row 3). Subtracting $2$ times row 1 from row 2 and $1$ times row 1 from row 3 gives

$$
\left[\begin{array}{ccc|c} 1 & 1 & 2 & 4 \\ 0 & 1 & -3 & -7 \\ 0 & -2 & -3 & -4 \end{array}\right]
$$

The second pivot is 1 and the multiplier is $-2$, so we subtract $-2$ times row 2 from row 3, which means adding $2$ times row 2:

$$
\left[\begin{array}{ccc|c} 1 & 1 & 2 & 4 \\ 0 & 1 & -3 & -7 \\ 0 & 0 & -9 & -18 \end{array}\right]
$$

The pivots are $1$, $1$, $-9$ and the multipliers are $2$, $1$, $-2$. Back substitution: $-9x_3 = -18$ gives $x_3 = 2$. Then $x_2 - 3x_3 = -7$ gives $x_2 = -7 + 6 = -1$. Then $x_1 + x_2 + 2x_3 = 4$ gives $x_1 = 4 + 1 - 4 = 1$. The solution is $(1, -1, 2)'$. Check: $1 - 1 + 4 = 4$, $2 - 3 + 2 = 1$, $1 + 1 - 2 = 0$.

**3.2.** (a) The lines $2x_1 + x_2 = 3$ and $x_1 - x_2 = 0$ have different slopes ($-2$ and $1$), so they cross once. Adding the equations gives $3x_1 = 3$, so $x_1 = 1$, and $x_2 = x_1 = 1$. In the column picture the columns $(2, 1)'$ and $(1, -1)'$ point in different directions and reach every vector of the plane, in particular $\mathbf{b} = (3, 0)' = 1\cdot(2, 1)' + 1\cdot(1, -1)'$. One solution.

(b) The first equation times $-3$ is $-3x_1 + 6x_2 = -3$, while the second equation says $-3x_1 + 6x_2 = 2$. These contradict each other, so the lines (both of slope $1/2$) are parallel and distinct. The columns are $(1, -3)'$ and $(-2, 6)' = -2\,(1, -3)'$, which lie on one line through the origin, and $\mathbf{b} = (1, 2)'$ is not a multiple of $(1, -3)'$, so it is off that line. No solution.

(c) The second equation is $-\tfrac12$ times the first, on both sides ($-\tfrac12\cdot 6 = -3$), so both equations describe the same line $x_1 = 3 + 2x_2$. The columns $(2, -1)'$ and $(-4, 2)' = -2\,(2, -1)'$ lie on one line, and $\mathbf{b} = (6, -3)' = 3\,(2, -1)'$ is on it. Infinitely many solutions: $(3 + 2t, t)'$ for every $t$.

**3.3.** Subtract $2$ times row 1 from row 2 and $1$ times row 1 from row 3:

$$
\begin{bmatrix} 1 & 2 & 1 & 1 \\ 0 & 0 & 1 & 2 \\ 0 & 0 & -1 & -2 \end{bmatrix}
$$

Column 2 has no pivot candidate below row 1, so the next pivot is the 1 in row 2, column 3. Add row 2 to row 3, which gives a zero row, and then subtract row 2 from row 1 to clear above the pivot:

$$
\operatorname{rref} = \begin{bmatrix} 1 & 2 & 0 & -1 \\ 0 & 0 & 1 & 2 \\ 0 & 0 & 0 & 0 \end{bmatrix}
$$

The pivot columns are 1 and 3, and the free columns are 2 and 4.

**3.4.** (a) $\mathbf{E}_{21}(-3) = \begin{bmatrix} 1 & 0 & 0 \\ -3 & 1 & 0 \\ 0 & 0 & 1 \end{bmatrix}$. (b) $\boldsymbol{\Pi}_{23} = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 0 & 1 \\ 0 & 1 & 0 \end{bmatrix}$. (c) $\mathbf{E}_3(\tfrac15) = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & \tfrac15 \end{bmatrix}$. The product for (a) is

$$
\mathbf{E}_{21}(-3)\,\mathbf{A}
= \begin{bmatrix} 1 & 0 & 0 \\ -3 & 1 & 0 \\ 0 & 0 & 1 \end{bmatrix}
\begin{bmatrix} 1 & 2 & 0 \\ 3 & 7 & 1 \\ 2 & 4 & 5 \end{bmatrix}
= \begin{bmatrix} 1 & 2 & 0 \\ 3 - 3 & 7 - 6 & 1 - 0 \\ 2 & 4 & 5 \end{bmatrix}
= \begin{bmatrix} 1 & 2 & 0 \\ 0 & 1 & 1 \\ 2 & 4 & 5 \end{bmatrix}
$$

Applying the operation $\text{row}_2 \leftarrow \text{row}_2 - 3\,\text{row}_1$ directly to $\mathbf{A}$ gives the same matrix. The inverses are the matrices of the inverse operations: $\mathbf{E}_{21}(3)$ (add $3$ times row 1 to row 2), $\boldsymbol{\Pi}_{23}$ itself, and $\mathbf{E}_3(5)$.

**3.5.** For $\begin{bmatrix} 3 & 5 \\ 1 & 2 \end{bmatrix}$ the quantity $ad - bc = 6 - 5 = 1$, so the inverse is $\begin{bmatrix} 2 & -5 \\ -1 & 3 \end{bmatrix}$. Check: the product is $\begin{bmatrix} 6 - 5 & -15 + 15 \\ 2 - 2 & -5 + 6 \end{bmatrix} = \mathbf{I}$.

For the $3 \times 3$ matrix, swap rows 1 and 2 first (so the pivot is 1), then subtract $2$ times row 1 from row 2:

$$
\left[\begin{array}{ccc|ccc} 2 & 1 & 0 & 1 & 0 & 0 \\ 1 & 1 & 0 & 0 & 1 & 0 \\ 0 & 1 & 1 & 0 & 0 & 1 \end{array}\right]
\to
\left[\begin{array}{ccc|ccc} 1 & 1 & 0 & 0 & 1 & 0 \\ 0 & -1 & 0 & 1 & -2 & 0 \\ 0 & 1 & 1 & 0 & 0 & 1 \end{array}\right]
$$

Add row 2 to row 3, multiply row 2 by $-1$, and subtract the new row 2 from row 1:

$$
\left[\begin{array}{ccc|ccc} 1 & 1 & 0 & 0 & 1 & 0 \\ 0 & 1 & 0 & -1 & 2 & 0 \\ 0 & 0 & 1 & 1 & -2 & 1 \end{array}\right]
\to
\left[\begin{array}{ccc|ccc} 1 & 0 & 0 & 1 & -1 & 0 \\ 0 & 1 & 0 & -1 & 2 & 0 \\ 0 & 0 & 1 & 1 & -2 & 1 \end{array}\right]
$$

So the inverse is $\begin{bmatrix} 1 & -1 & 0 \\ -1 & 2 & 0 \\ 1 & -2 & 1 \end{bmatrix}$. Check: row 1 of $\mathbf{A}$ times the columns of the inverse is $2 - 1 = 1$, $-2 + 2 = 0$, $0$; row 2 gives $1 - 1 = 0$, $-1 + 2 = 1$, $0$; row 3 gives $-1 + 1 = 0$, $2 - 2 = 0$, $1$.

**3.6.** The augmented matrix is $\left[\begin{array}{cccc|c} 1 & 1 & 0 & 2 & 3 \\ 0 & 1 & 1 & 1 & 2 \\ 1 & 2 & 1 & 3 & 5 \end{array}\right]$. Subtract row 1 from row 3 to get $(0, 1, 1, 1 \mid 2)$, then subtract row 2 from row 3 to get a zero row (so the system is consistent). Subtract row 2 from row 1:

$$
\left[\begin{array}{cccc|c} 1 & 0 & -1 & 1 & 1 \\ 0 & 1 & 1 & 1 & 2 \\ 0 & 0 & 0 & 0 & 0 \end{array}\right]
$$

The pivot columns are 1 and 2, and the free variables are $x_3 = s$ and $x_4 = t$. The equations say $x_1 = 1 + s - t$ and $x_2 = 2 - s - t$. So

$$
\mathbf{x} = \begin{bmatrix} 1 \\ 2 \\ 0 \\ 0 \end{bmatrix}
+ s\begin{bmatrix} 1 \\ -1 \\ 1 \\ 0 \end{bmatrix}
+ t\begin{bmatrix} -1 \\ -1 \\ 0 \\ 1 \end{bmatrix}
$$

with $s, t$ arbitrary. The first vector is the particular solution (both free variables 0), and the other two are the special solutions of $\mathbf{A}\mathbf{x} = \mathbf{0}$.

### Core

**3.7.** Suppose the system $\mathbf{A}\mathbf{x} = \mathbf{b}$ has a solution $\mathbf{x}_p$. Since $n > m$, Theorem 3.17 gives a nonzero $\mathbf{z}$ with $\mathbf{A}\mathbf{z} = \mathbf{0}$. For every real $t$, $\mathbf{A}(\mathbf{x}_p + t\mathbf{z}) = \mathbf{b} + t\,\mathbf{0} = \mathbf{b}$, so $\mathbf{x}_p + t\mathbf{z}$ is a solution, and different values of $t$ give different vectors because $\mathbf{z} \ne \mathbf{0}$. So a consistent system has infinitely many solutions. An inconsistent system has none. There is no third case.

**3.8.** For three factors, using associativity and cancelling from the middle outward,

$$
\begin{aligned}
(\mathbf{A}_1\mathbf{A}_2\mathbf{A}_3)(\mathbf{A}_3^{-1}\mathbf{A}_2^{-1}\mathbf{A}_1^{-1})
&= \mathbf{A}_1\mathbf{A}_2(\mathbf{A}_3\mathbf{A}_3^{-1})\mathbf{A}_2^{-1}\mathbf{A}_1^{-1} \\
&= \mathbf{A}_1(\mathbf{A}_2\mathbf{A}_2^{-1})\mathbf{A}_1^{-1}
= \mathbf{A}_1\mathbf{A}_1^{-1} = \mathbf{I}
\end{aligned}
$$

and the product in the other order, $(\mathbf{A}_3^{-1}\mathbf{A}_2^{-1}\mathbf{A}_1^{-1})(\mathbf{A}_1\mathbf{A}_2\mathbf{A}_3)$, collapses to $\mathbf{I}$ the same way, starting from $\mathbf{A}_1^{-1}\mathbf{A}_1 = \mathbf{I}$. So the matrix on the right is the inverse. For the transpose, use $(\mathbf{B}\mathbf{C})' = \mathbf{C}'\mathbf{B}'$: $\mathbf{A}'(\mathbf{A}^{-1})' = (\mathbf{A}^{-1}\mathbf{A})' = \mathbf{I}' = \mathbf{I}$ and $(\mathbf{A}^{-1})'\mathbf{A}' = (\mathbf{A}\mathbf{A}^{-1})' = \mathbf{I}$. So $(\mathbf{A}^{-1})'$ is the inverse of $\mathbf{A}'$.

**3.9.** If $\mathbf{A}$ is invertible, Theorem 3.21 gives $\operatorname{rref}(\mathbf{A}) = \mathbf{I}$, so there are elementary matrices with $\mathbf{E}_k\cdots\mathbf{E}_1\mathbf{A} = \mathbf{I}$. Multiplying on the left by $\mathbf{E}_k^{*}$, then $\mathbf{E}_{k-1}^{*}$, and so on (the inverses of Theorem 3.15) gives $\mathbf{A} = \mathbf{E}_1^{*}\cdots\mathbf{E}_k^{*}$, and each factor is elementary. For $\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 3 & 7 \end{bmatrix}$: subtract $3$ times row 1 from row 2 to get $\begin{bmatrix} 1 & 2 \\ 0 & 1 \end{bmatrix}$, then subtract $2$ times row 2 from row 1 to get $\mathbf{I}$. So $\mathbf{E}_{12}(-2)\,\mathbf{E}_{21}(-3)\,\mathbf{A} = \mathbf{I}$ and

$$
\mathbf{A} = \mathbf{E}_{21}(3)\,\mathbf{E}_{12}(2)
= \begin{bmatrix} 1 & 0 \\ 3 & 1 \end{bmatrix}\begin{bmatrix} 1 & 2 \\ 0 & 1 \end{bmatrix}
= \begin{bmatrix} 1 & 2 \\ 3 & 7 \end{bmatrix}
$$

**3.10.** First, $\mathbf{B}$ is invertible. If $\mathbf{B}\mathbf{x} = \mathbf{0}$ then $(\mathbf{A}\mathbf{B})\mathbf{x} = \mathbf{A}\mathbf{0} = \mathbf{0}$, and since $\mathbf{A}\mathbf{B}$ is invertible, statement (3) of Theorem 3.21 gives $\mathbf{x} = \mathbf{0}$. So $\mathbf{B}\mathbf{x} = \mathbf{0}$ has only the zero solution, and by Theorem 3.21 (statement (3) implies (4)) $\mathbf{B}$ is invertible. Then $\mathbf{A} = (\mathbf{A}\mathbf{B})\mathbf{B}^{-1}$ is a product of two invertible matrices, which is invertible by Exercise 3.8 (the product rule for inverses, which holds for two factors by the same cancellation).

**3.11.** Fix $j$ and solve $\mathbf{U}\mathbf{x} = \mathbf{e}_j$ by back substitution (Theorem 3.8), which gives exactly one solution because the diagonal entries are nonzero. For $i > j$ the $i$th entry of $\mathbf{e}_j$ is 0. The last equation $u_{nn}x_n = 0$ gives $x_n = 0$ when $n > j$. Suppose $x_{i+1} = \cdots = x_n = 0$ for some $i > j$. Then the formula of Theorem 3.8 gives $x_i = (0 - \sum_{k > i} u_{ik}x_k)/u_{ii} = 0$. By downward induction, $x_i = 0$ for every $i > j$. Let $\mathbf{C}$ be the matrix whose $j$th column is this solution. Then $\mathbf{U}\mathbf{C} = \mathbf{I}$, and the entries of $\mathbf{C}$ below the diagonal vanish, so $\mathbf{C}$ is upper triangular. It remains to see that $\mathbf{C}$ is the inverse. The system $\mathbf{U}\mathbf{x} = \mathbf{0}$ has only the solution $\mathbf{0}$ by Theorem 3.8, so $\mathbf{U}$ is invertible by Theorem 3.21. Then $\mathbf{C} = \mathbf{U}^{-1}\mathbf{U}\mathbf{C} = \mathbf{U}^{-1}\mathbf{I} = \mathbf{U}^{-1}$, so $\mathbf{U}^{-1}$ is upper triangular.

**3.12.** For $m = 1$ both sides equal 1, since $1\cdot 2\cdot 3/6 = 1$. Suppose the formula holds for $m$. Then

$$
\begin{aligned}
1^2 + \cdots + m^2 + (m+1)^2
&= \frac{m(m+1)(2m+1)}{6} + (m+1)^2 \\
&= \frac{(m+1)\bigl[m(2m+1) + 6(m+1)\bigr]}{6} \\
&= \frac{(m+1)(2m^2 + 7m + 6)}{6}
= \frac{(m+1)(m+2)(2m+3)}{6}
\end{aligned}
$$

which is the formula for $m + 1$, since $2(m+1) + 1 = 2m + 3$. Putting $m = n - 1$ gives $1^2 + \cdots + (n-1)^2 = (n-1)n(2n-1)/6$, the count in Theorem 3.24 (the sum over $k$ of $(n-k)^2$ runs through the same squares in reverse order). For $n = 10$: $9\cdot 10\cdot 19/6 = 1710/6 = 285$.

**3.13.** The matrix has $4$ on the diagonal and $-1$ beside it. The argument of Theorem 3.23 applies with $4$ in place of $2$: if row $k$ has the pivot $p_k$ and a $-1$ to its right, the multiplier for row $k + 1$ is $-1/p_k$, and adding $1/p_k$ times row $k$ to row $k + 1$ changes its diagonal entry from $4$ to $4 - 1/p_k$. So $p_1 = 4$ and $p_{k+1} = 4 - 1/p_k$. Every pivot exceeds 3: $p_1 = 4 > 3$, and if $p_k > 3$ then $1/p_k < 1/3$ and $p_{k+1} > 4 - 1/3 > 3$. The first four pivots are $p_1 = 4$, $p_2 = 4 - 0.25 = 3.75$, $p_3 = 4 - 1/3.75 \approx 3.733$, and $p_4 = 4 - 1/3.7333 \approx 3.732$. All pivots are positive, hence nonzero, so no row swap is ever needed.

**3.14.** The design matrix has columns $\mathbf{1}$ and $(0, 1, 2, 3)'$. Then $\mathbf{1}'\mathbf{1} = 4$, $\mathbf{1}'\mathbf{t} = 0 + 1 + 2 + 3 = 6$, $\mathbf{t}'\mathbf{t} = 0 + 1 + 4 + 9 = 14$, $\mathbf{1}'\mathbf{y} = 1 + 3 + 4 + 8 = 16$, and $\mathbf{t}'\mathbf{y} = 0 + 3 + 8 + 24 = 35$. The normal equations are

$$
\begin{bmatrix} 4 & 6 \\ 6 & 14 \end{bmatrix}\begin{bmatrix} w_0 \\ w_1 \end{bmatrix} = \begin{bmatrix} 16 \\ 35 \end{bmatrix}
$$

with $ad - bc = 56 - 36 = 20$. By the $2 \times 2$ inverse formula,

$$
\begin{bmatrix} w_0 \\ w_1 \end{bmatrix}
= \frac{1}{20}\begin{bmatrix} 14 & -6 \\ -6 & 4 \end{bmatrix}\begin{bmatrix} 16 \\ 35 \end{bmatrix}
= \frac{1}{20}\begin{bmatrix} 224 - 210 \\ -96 + 140 \end{bmatrix}
= \begin{bmatrix} 0.7 \\ 2.2 \end{bmatrix}
$$

The line is $y = 0.7 + 2.2t$.

### Stretch

**3.15.** First person: subtract $3$ times row 1 from row 2, giving $\mathbf{U}_1 = \begin{bmatrix} 1 & 2 \\ 0 & -2 \end{bmatrix}$ with pivots $1$ and $-2$. Second person: swap the rows to get $\begin{bmatrix} 3 & 4 \\ 1 & 2 \end{bmatrix}$, then subtract $\tfrac13$ times row 1 from row 2: the entry is $2 - \tfrac43 = \tfrac23$, so $\mathbf{U}_2 = \begin{bmatrix} 3 & 4 \\ 0 & \tfrac23 \end{bmatrix}$ with pivots $3$ and $\tfrac23$. The two triangular matrices and their pivots differ. To reduce $\mathbf{U}_1$, multiply row 2 by $-\tfrac12$ to get $(0, 1)$ and subtract $2$ times it from row 1, giving $\mathbf{I}$. To reduce $\mathbf{U}_2$, multiply row 1 by $\tfrac13$ to get $(1, \tfrac43)$ and row 2 by $\tfrac32$ to get $(0, 1)$, then subtract $\tfrac43$ times row 2 from row 1, giving $\mathbf{I}$. Both reductions end at $\mathbf{I}$, as Theorem 3.13 says. The products of pivots are $1\cdot(-2) = -2$ and $3\cdot\tfrac23 = 2$. They have the same size and opposite sign, and the sign change comes from the one swap. Chapter 14 shows that this holds in general: the product of the pivots equals the determinant up to a sign that counts the swaps.

**3.16.** If $\mathbf{X}\mathbf{w} = \mathbf{0}$ then $\mathbf{X}'\mathbf{X}\mathbf{w} = \mathbf{X}'\mathbf{0} = \mathbf{0}$. Conversely, suppose $\mathbf{X}'\mathbf{X}\mathbf{w} = \mathbf{0}$. Multiplying on the left by $\mathbf{w}'$ gives $0 = \mathbf{w}'\mathbf{X}'\mathbf{X}\mathbf{w} = (\mathbf{X}\mathbf{w})'(\mathbf{X}\mathbf{w}) = \lVert\mathbf{X}\mathbf{w}\rVert^2$, so $\mathbf{X}\mathbf{w} = \mathbf{0}$, because only the zero vector has length zero (Section 1.3). Hence $\mathbf{X}'\mathbf{X}\mathbf{w} = \mathbf{0}$ and $\mathbf{X}\mathbf{w} = \mathbf{0}$ have the same solutions. The matrix $\mathbf{X}'\mathbf{X}$ is $p \times p$, so by Theorem 3.21 it is invertible exactly when $\mathbf{X}'\mathbf{X}\mathbf{w} = \mathbf{0}$ forces $\mathbf{w} = \mathbf{0}$, which by what we just proved is exactly when $\mathbf{X}\mathbf{w} = \mathbf{0}$ forces $\mathbf{w} = \mathbf{0}$. For the design matrix of Section 3.5, $\mathbf{w} = (-1, 1, 1)'$ gives $\mathbf{X}\mathbf{w} = \mathbf{0}$ (the intercept column is the sum of the other two columns), so $\mathbf{X}'\mathbf{X}\mathbf{w} = \mathbf{0}$ for a nonzero $\mathbf{w}$, and $\mathbf{X}'\mathbf{X}$ is not invertible.

**3.17.** In a tridiagonal matrix, row $k$ has nonzero entries only in columns $k - 1$, $k$, and $k + 1$. At step $k$ (with $k = 1, \dots, n - 1$) the pivot row $k$ has already lost its entry in column $k - 1$, so it has nonzero entries only in columns $k$ and $k + 1$. Only row $k + 1$ has a nonzero entry below the pivot, so there is one multiplier: one division. The update of row $k + 1$ subtracts a multiple of row $k$, and since row $k$ is zero beyond column $k + 1$, the only entries that change are column $k$ (set to zero by design, at no cost) and column $k + 1$, which is the diagonal entry: one multiply-subtract. The right-hand side takes one more. Summing over $n - 1$ steps gives $n - 1$ divisions, $n - 1$ multiply-subtracts on the diagonal, and $n - 1$ on the right-hand side, a total of $3(n - 1)$. For $n = 1000$ this is $2997$, against $332{,}833{,}500$ for a dense matrix, a ratio of about $111{,}000$ (the code below prints it).

**3.18.** For $\mathbf{b} = (2, 2.0001)'$ the vector $(1, 1)'$ works: $1 + 1 = 2$ and $1 + 1.0001 = 2.0001$. For $\mathbf{b} = (2, 2.0002)'$, subtract row 1 from row 2 to get $0.0001\,x_2 = 0.0002$, so $x_2 = 2$, and then $x_1 = 2 - 2 = 0$. The solution is $(0, 2)'$. The right-hand sides differ by $0.0001$ in one entry, and the solutions differ by $(-1, 1)'$, whose length is $\sqrt{2} \approx 1.414$, about $14{,}000$ times the size of the change in $\mathbf{b}$. In the row picture the two lines $x_1 + x_2 = 2$ and $x_1 + 1.0001\,x_2 = b_2$ have slopes $-1$ and $-1/1.0001$, which differ by about $10^{-4}$, so they are nearly parallel and cross at a shallow angle. Moving one of them by a tiny amount slides the crossing point a long way along the other.

**3.19.** Suppose $\mathbf{A}\mathbf{x}_1 = \mathbf{b}$ has exactly one solution $\mathbf{x}_1$. If there were a nonzero $\mathbf{z}$ with $\mathbf{A}\mathbf{z} = \mathbf{0}$, then by Theorem 3.18 the vector $\mathbf{x}_1 + \mathbf{z}$ would be a second solution of $\mathbf{A}\mathbf{x} = \mathbf{b}$, which contradicts uniqueness. So $\mathbf{A}\mathbf{z} = \mathbf{0}$ has only the zero solution, and by Theorem 3.21 (statement (3) implies (4)) the matrix $\mathbf{A}$ is invertible.

### Checks in code

The block below checks the numerical answers of the exercises above.

```python
A1 = np.array([[1, 1, 2], [2, 3, 1], [1, -1, -1]])
print(solve_by_elimination(A1, [4, 1, 0]))
print(forward_eliminate(A1, [4, 1, 0])[0].diagonal())

M = np.array([[1, 2, 1, 1], [2, 4, 3, 4], [1, 2, 0, -1]])
print(rref(M))

A4 = np.array([[1, 2, 0], [3, 7, 1], [2, 4, 5]], dtype=float)
E = np.array([[1, 0, 0], [-3, 1, 0], [0, 0, 1]], dtype=float)
print(E @ A4)

A5 = np.array([[2, 1, 0], [1, 1, 0], [0, 1, 1]], dtype=float)
print(np.linalg.inv(np.array([[3.0, 5.0], [1.0, 2.0]])))
print(np.linalg.inv(A5))

A6 = np.array([[1, 1, 0, 2], [0, 1, 1, 1], [1, 2, 1, 3]])
R6, piv6 = rref(np.column_stack([A6, [3, 2, 5]]))
print(R6, piv6)
for s, t in [(1.0, 2.0), (-3.0, 0.5)]:
    x = np.array([1 + s - t, 2 - s - t, s, t])
    print(A6 @ x)

E21, E12 = np.array([[1, 0], [3, 1]]), np.array([[1, 2], [0, 1]])
print(E21 @ E12)

p = 4.0
for k in range(4):
    print(k + 1, round(p, 3))
    p = 4 - 1 / p

t = np.array([0.0, 1.0, 2.0, 3.0])
y = np.array([1.0, 3.0, 4.0, 8.0])
Xt = np.column_stack([np.ones(4), t])
print(Xt.T @ Xt, Xt.T @ y, np.linalg.solve(Xt.T @ Xt, Xt.T @ y))

for B in (np.array([[1.0, 2.0], [3.0, 4.0]]),
          np.array([[3.0, 4.0], [1.0, 2.0]])):
    print(np.diag(forward_eliminate(B, [0, 0])[0]))

Ab = np.array([[1.0, 1.0], [1.0, 1.0001]])
print(np.linalg.solve(Ab, [2.0, 2.0001]), np.linalg.solve(Ab, [2.0, 2.0002]))
print(332833500 / (3 * 999))
```

The outputs reproduce the hand results: the solution $(1, -1, 2)'$ with pivots $1, 1, -9$ (Exercise 3.1), the RREF of Exercise 3.3, the product $\mathbf{E}_{21}(-3)\mathbf{A}$ (3.4), the two inverses (3.5), the RREF of $[\mathbf{A} \mid \mathbf{b}]$ with pivot columns 0 and 1 and two spot checks of the general solution (3.6), the product of the two elementary matrices (3.9), the pivots $4, 3.75, 3.733, 3.732$ (3.13), the line $(0.7, 2.2)'$ (3.14), the pivots $1, -2$ and $3, 0.667$ (3.15), the two solutions $(1, 1)'$ and $(0, 2)'$ (3.18), and the ratio $111{,}056$ (3.17).

## Coding Exercises

**3.C1.** Draw the systems with seed 5, solve with both routines, and track the largest difference and the largest residual of our routine.

```python
rng = np.random.default_rng(5)
for partial in (True, False):
    worst_diff, worst_res = 0.0, 0.0
    for _ in range(200):
        A = rng.normal(size=(6, 6))
        b = rng.normal(size=6)
        x = solve_by_elimination(A, b, partial=partial)
        worst_diff = max(worst_diff, np.max(np.abs(x - np.linalg.solve(A, b))))
        worst_res = max(worst_res, np.linalg.norm(A @ x - b))
    print(partial, worst_diff, worst_res)
```

With `partial=True` the largest difference from `np.linalg.solve` is about $1.8\times 10^{-11}$ and the largest residual is about $2.4\times 10^{-13}$. The difference is larger than the residual because for a matrix that is nearly singular, a tiny residual still allows a noticeably different solution (Chapter 21 measures this). With `partial=False` the figures rise to about $2.9\times 10^{-10}$ and $2.5\times 10^{-12}$, roughly ten times worse, because without pivoting a small pivot sometimes appears and produces a large multiplier. Neither run is wrong, and the pivoted one is more accurate, which is the point of Section 3.7.2. (The second pass draws fresh matrices from the same generator, so the comparison is between two samples of 200 and the exact ratio varies.)

**3.C2.** For each $\varepsilon$ we compute the error in $x_1$ relative to `np.linalg.solve`, and plot both errors, replacing an error of exactly zero by $10^{-17}$ so that it appears on a log scale.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

Path("figures/ch03").mkdir(parents=True, exist_ok=True)
ks = np.arange(2, 21, 2)
err_plain, err_piv = [], []
for k in ks:
    eps = 10.0 ** (-k)
    B = np.array([[eps, 2.0], [1.0, 3.0]])
    rhs = np.array([2.0, 4.0])
    ref = np.linalg.solve(B, rhs)[0]
    err_plain.append(abs(solve_by_elimination(B, rhs)[0] - ref))
    err_piv.append(abs(solve_by_elimination(B, rhs, True)[0] - ref))
    print(k, f"{err_plain[-1]:.1e}", f"{err_piv[-1]:.1e}")

fig, ax = plt.subplots(figsize=(6, 4))
ax.semilogy(ks, np.maximum(err_plain, 1e-17), "o-", color="#d95f02",
            label="no pivoting")
ax.semilogy(ks, np.maximum(err_piv, 1e-17), "s-", color="#1f77b4",
            label="partial pivoting")
ax.set_xlabel("k, where the small entry is 10^(-k)")
ax.set_ylabel("error in x1 (zero drawn as 1e-17)")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig("figures/ch03/fig_sol_3_C2.png", dpi=150)
plt.close(fig)
```

Without pivoting the error grows by about two orders of magnitude for each step of $k$ in the table, from $3\times 10^{-15}$ at $k = 2$ to $8\times 10^{-8}$ at $k = 10$ and $9\times 10^{-5}$ at $k = 12$, and reaches $1.0$ at $k = 16$, where the computed $x_1$ is $0$ and the true value is $1$ (the failure of Section 3.7.2). Partial pivoting stays at or below about $2\times 10^{-16}$ for every $k$. Figure `fig_sol_3_C2.png` shows the two curves: the unpivoted error climbs steadily and saturates at 1, and the pivoted error sits at the floor of rounding. The growth is the multiplier $10^{k}$ at work: the rounding error of about $10^{-16}$ in the second row is multiplied by it when $x_1$ is computed by dividing by the tiny pivot. The unpivoted method becomes useless once $\varepsilon$ is near $10^{-16}$, the size of the rounding error of the machine, and loses digits well before that.

**3.C3.** Build $\mathbf{K}_n$ for each $n$ and compare with the exact solution $\sin(\pi x)/\pi^2$ at the grid points.

```python
errs = []
for n in (3, 7, 15, 31):
    h = 1.0 / (n + 1)
    x = h * np.arange(1, n + 1)
    K = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    u = np.linalg.solve(K, h * h * np.sin(np.pi * x))
    errs.append(np.max(np.abs(u - np.sin(np.pi * x) / np.pi**2)))
    print(n, h, errs[-1])
print([errs[i] / errs[i + 1] for i in range(3)])
```

The errors are about $5.4\times 10^{-3}$, $1.3\times 10^{-3}$, $3.3\times 10^{-4}$, and $8.1\times 10^{-5}$. Each time $h$ is halved the error falls by a factor close to 4, namely $4.09$, $4.02$, and $4.01$. So the error is roughly proportional to $h^2$. For a quadratic source the discrete answer was exact (Section 3.7), and for $\sin(\pi x)$ the error comes from the difference formula for the second derivative, whose error is proportional to $h^2$.

**3.C4.** The first part counts operations on random matrices, and the second implements the tridiagonal solver.

```python
rng = np.random.default_rng(9)
prev = None
for n in (10, 20, 40, 80):
    A = rng.normal(size=(n, n))
    _, _, ops = forward_eliminate(A, np.ones(n))
    formula = (n - 1) * n * (2 * n - 1) // 6
    ratio = ops / prev if prev else float("nan")
    print(n, ops, formula, round(n**3 / 3), round(ratio, 2))
    prev = ops


def tridiagonal_solve(lower, diag, upper, rhs):
    """Solve a tridiagonal system without row swaps."""
    n = len(diag)
    d = np.array(diag, dtype=float)
    c = np.array(rhs, dtype=float)
    for k in range(n - 1):
        m = lower[k] / d[k]
        d[k + 1] -= m * upper[k]
        c[k + 1] -= m * c[k]
    x = np.zeros(n)
    x[-1] = c[-1] / d[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (c[i] - upper[i] * x[i + 1]) / d[i]
    return x


n = 1000
K = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
x_fast = tridiagonal_solve(-np.ones(n - 1), 2 * np.ones(n),
                           -np.ones(n - 1), np.ones(n))
print(np.max(np.abs(x_fast - np.linalg.solve(K, np.ones(n)))))
```

The counter equals the formula exactly ($285$, $2470$, $20540$, $167480$), and the ratio to $n^3/3$ is $0.86$ at $n = 10$ and tends to 1 as $n$ grows (the formula is $n^3/3 - n^2/2 + n/6$). When $n$ doubles the count is multiplied by $8.67$, $8.32$, and $8.15$, approaching 8. The tridiagonal solver stores three arrays of length about $n$, does about $3n$ operations in elimination and about $2n$ in back substitution, and its answer for $\mathbf{K}_{1000}$ matches the dense solver's. The largest difference printed in this run is $0$, and on other matrices one should expect a difference at the level of rounding. The matrix `K` is formed only for the comparison.
