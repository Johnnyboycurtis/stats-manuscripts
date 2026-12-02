# Solutions to Chapter 7

Worked solutions to the exercises of Chapter 7, in the same order as the exercises. Try each exercise before you read its solution.

## Math Exercises

### Warm-Up

**7.1.** Eliminate. Subtract $2\times$ row 1 from row 2 and $3\times$ row 1 from row 3, which gives rows $(1, 2, 1)$, $(0, 0, 1)$, $(0, 0, 1)$. Subtract the new row 2 from the new row 3 to get a zero row. Subtract row 2 from row 1 to clear above the second pivot:

$$
\operatorname{rref}(\mathbf{B}) = \begin{bmatrix} 1 & 2 & 0 \\ 0 & 0 & 1 \\ 0 & 0 & 0 \end{bmatrix}
$$

The pivots are in columns 1 and 3, so $\operatorname{rank}(\mathbf{B}) = 2$ and $\operatorname{nullity}(\mathbf{B}) = 3 - 2 = 1$. Tracking the row operations, row 3 of the result is $\text{row }3 - \text{row }1 - \text{row }2$, and rows 1 and 2 of $\mathbf{E}$ are $3\,\text{row }1 - \text{row }2$ and $\text{row }2 - 2\,\text{row }1$:

$$
\mathbf{E} = \begin{bmatrix} 3 & -1 & 0 \\ -2 & 1 & 0 \\ -1 & -1 & 1 \end{bmatrix},
\qquad
\mathbf{E}\mathbf{B} = \operatorname{rref}(\mathbf{B})
$$

By Theorem 7.5:

- $\mathcal{C}(\mathbf{B})$: the pivot columns of $\mathbf{B}$, $(1, 2, 3)'$ and $(1, 3, 4)'$.
- $\mathcal{C}(\mathbf{B}')$: the nonzero rows of $\operatorname{rref}(\mathbf{B})$, $(1, 2, 0)'$ and $(0, 0, 1)'$.
- $\mathcal{N}(\mathbf{B})$: column 2 is free, and column 2 of $\operatorname{rref}(\mathbf{B})$ is $(2, 0, 0)'$, so $\mathbf{s}_2 = (-2, 1, 0)'$. Check: $\mathbf{B}\mathbf{s}_2 = (-2 + 2, -4 + 4, -6 + 6)' = \mathbf{0}$.
- $\mathcal{N}(\mathbf{B}')$: the last row of $\mathbf{E}$, $(-1, -1, 1)'$. Check: $-(1, 2, 1) - (2, 4, 3) + (3, 6, 4) = (0, 0, 0)$.

The dimensions $2, 2, 1, 1$ match $r$, $r$, $n - r$, $m - r$.

**7.2.** With $m = 5$, $n = 8$, $r = 3$: $\dim\mathcal{C}(\mathbf{A}) = 3$, $\dim\mathcal{N}(\mathbf{A}') = 5 - 3 = 2$, $\dim\mathcal{C}(\mathbf{A}') = 3$, $\dim\mathcal{N}(\mathbf{A}) = 8 - 3 = 5$. For a $4 \times 7$ matrix the rank is at most $\min(4, 7) = 4$, so by rank-nullity the nullity is $7 - \operatorname{rank} \ge 3$. Nullity 2 would need rank 5, which is impossible. So no.

**7.3.** Every row is a multiple of $(1, 2, 3)$: row 1 is $2(1, 2, 3)$, row 2 is $1\cdot(1, 2, 3)$, row 3 is $3(1, 2, 3)$. With $\mathbf{u} = (2, 1, 3)'$ and $\mathbf{v} = (1, 2, 3)'$ we get $\mathbf{u}\mathbf{v}'$ with entry $(i, j)$ equal to $u_iv_j$, which reproduces $\mathbf{A}$ entry by entry. Every column is a multiple of $\mathbf{u}$ and $\mathbf{u} \neq \mathbf{0}$, so $\operatorname{rank}(\mathbf{A}) = 1$, the nullity is $3 - 1 = 2$, a basis of $\mathcal{C}(\mathbf{A})$ is $\{\mathbf{u}\}$, and a basis of $\mathcal{C}(\mathbf{A}')$ is $\{\mathbf{v}\}$.

**7.4.** The rows of $\mathbf{X}$ are $(1, 1, 1)$ twice and $(1, 2, 4)$ twice:

$$
\mathbf{X} = \begin{bmatrix} 1 & 1 & 1 \\ 1 & 1 & 1 \\ 1 & 2 & 4 \\ 1 & 2 & 4 \end{bmatrix}
$$

Only two distinct rows, and they are independent (neither is a multiple of the other), so the row space has dimension 2 and $\operatorname{rank}(\mathbf{X}) = 2 < 3$. A null vector must be orthogonal to both rows: $c_0 + c_1 + c_2 = 0$ and $c_0 + 2c_1 + 4c_2 = 0$. Subtracting gives $c_1 + 3c_2 = 0$, so take $c_2 = 1$, $c_1 = -3$, $c_0 = 2$. Check: $2 - 3 + 1 = 0$ and $2 - 6 + 4 = 0$. So $(2, -3, 1)' \in \mathcal{N}(\mathbf{X})$. By Theorem 7.12, $\operatorname{rank}(\mathbf{X}'\mathbf{X}) = 2 < 3$, so $\mathbf{X}'\mathbf{X}$ is not invertible (Theorem 7.8). The reason: a quadratic is determined by three points, and the data have only two distinct values of $x$.

**7.5.** Each student in group A has row $(1, 1, 0)$ and each in group B has row $(1, 0, 1)$. There are two distinct rows, independent, so $\operatorname{rank}(\mathbf{X}) = 2 < 3$. The vector $(1, -1, -1)'$ is orthogonal to both rows ($1 - 1 - 0 = 0$ and $1 - 0 - 1 = 0$), so it is a null vector: $\mathbf{1} - \mathbf{d}_A - \mathbf{d}_B = \mathbf{0}$, that is, the two dummy columns add up to the column of ones. By Theorem 7.12, $\operatorname{rank}(\mathbf{X}'\mathbf{X}) = 2$, so $\mathbf{X}'\mathbf{X}$ is not invertible. This is the dummy variable trap: with an intercept, one dummy column per group is redundant.

**7.6.** For $\mathbf{b}_1 = (3, 6)'$: $[\mathbf{A} \;\; \mathbf{b}_1] = \begin{bmatrix} 1 & 2 & 3 \\ 2 & 4 & 6 \end{bmatrix}$. The second row is twice the first, so its rank is 1, equal to $\operatorname{rank}(\mathbf{A}) = 1$. Hence the system is consistent (Theorem 7.17(b)); for instance $\mathbf{x} = (3, 0)'$ works. For $\mathbf{b}_2 = (1, 0)'$: $[\mathbf{A} \;\; \mathbf{b}_2] = \begin{bmatrix} 1 & 2 & 1 \\ 2 & 4 & 0 \end{bmatrix}$ has rows that are not multiples of each other, so rank 2, which exceeds $\operatorname{rank}(\mathbf{A}) = 1$: inconsistent (the second row of $\mathbf{A}\mathbf{x}$ is always twice the first, but $\mathbf{b}_2$ breaks that). For the block diagonal matrix, Theorem 7.17(a) gives $\operatorname{rank}(\mathbf{A}) + \operatorname{rank}(\mathbf{I}_2) = 1 + 2 = 3$.

### Core

**7.7.** Apply Theorem 7.3 to $\mathbf{A}'$, which is $n \times m$ and so has $m$ columns: $\operatorname{rank}(\mathbf{A}') + \operatorname{nullity}(\mathbf{A}') = m$. Since $\operatorname{rank}(\mathbf{A}') = \operatorname{rank}(\mathbf{A}) = r$ (row rank equals column rank, Section 7.2), $\operatorname{nullity}(\mathbf{A}') = m - r$. Together: $\dim\mathcal{C}(\mathbf{A}) = r$ by definition, $\dim\mathcal{N}(\mathbf{A}) = n - r$ by Theorem 7.3, $\dim\mathcal{C}(\mathbf{A}') = \operatorname{rank}(\mathbf{A}') = r$, and $\dim\mathcal{N}(\mathbf{A}') = m - r$.

**7.8.** *First claim.* If $\mathbf{x} \in \mathcal{N}(\mathbf{B})$ then $\mathbf{A}\mathbf{B}\mathbf{x} = \mathbf{A}\mathbf{0} = \mathbf{0}$, so $\mathcal{N}(\mathbf{B}) \subseteq \mathcal{N}(\mathbf{A}\mathbf{B})$. Conversely, if $\mathbf{A}\mathbf{B}\mathbf{x} = \mathbf{0}$, then $\mathbf{B}\mathbf{x} \in \mathcal{N}(\mathbf{A})$. Since $\mathbf{A}$ has rank $n$, its nullity is $0$ by rank-nullity, so $\mathcal{N}(\mathbf{A}) = \{\mathbf{0}\}$ and $\mathbf{B}\mathbf{x} = \mathbf{0}$. So the two null spaces are equal. Both $\mathbf{A}\mathbf{B}$ and $\mathbf{B}$ have $p$ columns, so equal nullity gives equal rank by Theorem 7.3.

*Analogous claim.* Let $\mathbf{B}$ be $n \times p$ with full row rank, $\operatorname{rank}(\mathbf{B}) = n$, and let $\mathbf{A}$ be $m \times n$. Then $\mathcal{C}(\mathbf{B})$ is a subspace of $\mathbb{R}^n$ of dimension $n$, so $\mathcal{C}(\mathbf{B}) = \mathbb{R}^n$, and every vector $\mathbf{z} \in \mathbb{R}^n$ has the form $\mathbf{B}\mathbf{w}$. Therefore $\mathcal{C}(\mathbf{A}\mathbf{B}) = \{\mathbf{A}\mathbf{B}\mathbf{w}\} = \{\mathbf{A}\mathbf{z} : \mathbf{z} \in \mathbb{R}^n\} = \mathcal{C}(\mathbf{A})$, and $\operatorname{rank}(\mathbf{A}\mathbf{B}) = \operatorname{rank}(\mathbf{A})$. In words: multiplying by a matrix that loses nothing (full column rank on the left, full row rank on the right) leaves the rank alone.

**7.9.** Every column of $\mathbf{A}'\mathbf{A}$ is $\mathbf{A}'$ times a column of $\mathbf{A}$, so $\mathcal{C}(\mathbf{A}'\mathbf{A}) \subseteq \mathcal{C}(\mathbf{A}')$. By Theorem 7.12, $\operatorname{rank}(\mathbf{A}'\mathbf{A}) = \operatorname{rank}(\mathbf{A}) = \operatorname{rank}(\mathbf{A}')$, so the two subspaces have the same dimension, and a subspace contained in another of the same dimension equals it. For the normal equations, $\mathbf{A}'\mathbf{b} \in \mathcal{C}(\mathbf{A}') = \mathcal{C}(\mathbf{A}'\mathbf{A})$, so $\mathbf{A}'\mathbf{b} = \mathbf{A}'\mathbf{A}\mathbf{x}$ for some $\mathbf{x}$. A solution exists for every $\mathbf{b}$. (It is unique exactly when $\mathbf{A}'\mathbf{A}$ is invertible.)

**7.10.** Sylvester's inequality (Theorem 7.10) with $\mathbf{B} = \mathbf{A}$ and all sizes $n$ gives $2\operatorname{rank}(\mathbf{A}) - n \le \operatorname{rank}(\mathbf{A}^2) = \operatorname{rank}(\mathbf{O}) = 0$, so $\operatorname{rank}(\mathbf{A}) \le n/2$. For $n = 4$ take

$$
\mathbf{A} = \begin{bmatrix} 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \\ 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & 0 \end{bmatrix}
= \begin{bmatrix} \mathbf{O} & \mathbf{I}_2 \\ \mathbf{O} & \mathbf{O} \end{bmatrix}
$$

Then $\mathbf{A}^2 = \begin{bmatrix} \mathbf{O} & \mathbf{O} \\ \mathbf{O} & \mathbf{O} \end{bmatrix}$ by block multiplication, and the first two rows are independent, so $\operatorname{rank}(\mathbf{A}) = 2 = n/2$.

**7.11.** By Theorem 7.9, $3 = \operatorname{rank}(\mathbf{I}_3) = \operatorname{rank}(\mathbf{A}\mathbf{B}) \le \operatorname{rank}(\mathbf{A})$ and also $\le \operatorname{rank}(\mathbf{B})$. But $\mathbf{A}$ has 3 rows and $\mathbf{B}$ has 3 columns, so each has rank at most 3. Hence both ranks equal 3. The product $\mathbf{B}\mathbf{A}$ is $4 \times 4$ with $\operatorname{rank}(\mathbf{B}\mathbf{A}) \le \operatorname{rank}(\mathbf{A}) = 3 < 4 = \operatorname{rank}(\mathbf{I}_4)$, so $\mathbf{B}\mathbf{A} \ne \mathbf{I}_4$. In words: a one-sided inverse of a non-square matrix is never two-sided.

**7.12.** First, $\mathbf{A}(\mathbf{I} - \mathbf{A}) = \mathbf{A} - \mathbf{A}^2 = \mathbf{O}$. Sylvester's inequality with the two factors $\mathbf{A}$ and $\mathbf{I} - \mathbf{A}$ gives $\operatorname{rank}(\mathbf{A}) + \operatorname{rank}(\mathbf{I} - \mathbf{A}) - n \le \operatorname{rank}(\mathbf{O}) = 0$. Second, $\mathbf{I} = \mathbf{A} + (\mathbf{I} - \mathbf{A})$, so by the rank of a sum (Theorem 7.11), $n = \operatorname{rank}(\mathbf{I}) \le \operatorname{rank}(\mathbf{A}) + \operatorname{rank}(\mathbf{I} - \mathbf{A})$. The two inequalities together give equality.

**7.13.** Eliminate on $\mathbf{A}$: subtract $2\times$ row 1 and $3\times$ row 1 from rows 2 and 3, giving rows $(1, 0, 2)$, $(0, 1, 1)$, $(0, 1, 1)$; subtract row 2 from row 3 to get $(0, 0, 0)$. So

$$
\operatorname{rref}(\mathbf{A}) = \begin{bmatrix} 1 & 0 & 2 \\ 0 & 1 & 1 \\ 0 & 0 & 0 \end{bmatrix}
$$

with pivots in columns 1 and 2 and rank 2. Then $\mathbf{F}$ is columns 1 and 2 of $\mathbf{A}$ and $\mathbf{G}$ is the nonzero rows of $\operatorname{rref}(\mathbf{A})$:

$$
\mathbf{A} = \begin{bmatrix} 1 & 0 \\ 2 & 1 \\ 3 & 1 \end{bmatrix}
\begin{bmatrix} 1 & 0 & 2 \\ 0 & 1 & 1 \end{bmatrix}
$$

Check row 3: $3(1, 0, 2) + 1(0, 1, 1) = (3, 1, 7)$. As a sum of outer products,

$$
\mathbf{A} = \begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix}\begin{bmatrix} 1 & 0 & 2 \end{bmatrix}
+ \begin{bmatrix} 0 \\ 1 \\ 1 \end{bmatrix}\begin{bmatrix} 0 & 1 & 1 \end{bmatrix}
= \begin{bmatrix} 1 & 0 & 2 \\ 2 & 0 & 4 \\ 3 & 0 & 6 \end{bmatrix}
+ \begin{bmatrix} 0 & 0 & 0 \\ 0 & 1 & 1 \\ 0 & 1 & 1 \end{bmatrix}
$$

and the sum is $\begin{bmatrix} 1 & 0 & 2 \\ 2 & 1 & 5 \\ 3 & 1 & 7 \end{bmatrix}$, as required.

**7.14.** Suppose $\mathbf{A} = \mathbf{u}\mathbf{v}'$ with $\mathbf{u}$ and $\mathbf{v}$ nonzero. Column $j$ of $\mathbf{A}$ is $v_j\mathbf{u}$, a multiple of $\mathbf{u}$, so $\mathcal{C}(\mathbf{A}) \subseteq \operatorname{span}\{\mathbf{u}\}$. Some $v_j \ne 0$ because $\mathbf{v} \ne \mathbf{0}$, and that column is a nonzero multiple of $\mathbf{u}$, so $\mathcal{C}(\mathbf{A}) = \operatorname{span}\{\mathbf{u}\}$ and the rank is 1. Conversely, suppose $\operatorname{rank}(\mathbf{A}) = 1$. By Theorem 7.13, $\mathbf{A} = \mathbf{F}\mathbf{G}$ with $\mathbf{F}$ of size $m \times 1$ and $\mathbf{G}$ of size $1 \times n$, both of rank 1. A rank 1 matrix is nonzero, so $\mathbf{u} = \mathbf{F}$ and $\mathbf{v}' = \mathbf{G}$ are nonzero vectors with $\mathbf{A} = \mathbf{u}\mathbf{v}'$.

**7.15.** The column space of $[\mathbf{A} \;\; \mathbf{B}]$ is $\mathcal{C}(\mathbf{A}) + \mathcal{C}(\mathbf{B})$, since a combination of its columns is a combination of the columns of $\mathbf{A}$ plus a combination of the columns of $\mathbf{B}$. If every column of $\mathbf{B}$ lies in $\mathcal{C}(\mathbf{A})$, then $\mathcal{C}(\mathbf{A}) + \mathcal{C}(\mathbf{B}) = \mathcal{C}(\mathbf{A})$ and the rank is $\operatorname{rank}(\mathbf{A})$. Conversely, if the rank is $\operatorname{rank}(\mathbf{A})$, then $\mathcal{C}(\mathbf{A}) \subseteq \mathcal{C}(\mathbf{A}) + \mathcal{C}(\mathbf{B})$ have equal dimension, so they are equal, and $\mathcal{C}(\mathbf{B}) \subseteq \mathcal{C}(\mathbf{A})$.

Now take $\mathbf{A} = \mathbf{X}$ with rank $p$ and $\mathbf{B} = \mathbf{z}$. The matrix $[\mathbf{X} \;\; \mathbf{z}]$ has $p + 1$ columns, so it has full column rank when its rank is $p + 1$. If $\mathbf{z} \in \mathcal{C}(\mathbf{X})$, the rank is $p$, not $p + 1$. If $\mathbf{z} \notin \mathcal{C}(\mathbf{X})$, the rank is not $p$ by what we just proved, and it lies between $p$ (the rank is at least $\operatorname{rank}(\mathbf{X})$) and $p + 1$ (the number of columns), so it equals $p + 1$. A new predictor adds information exactly when it is not an exact combination of the old ones.

**7.16.** The matrix $\mathbf{u}\mathbf{v}'$ has rank 1 (Exercise 7.14), so Theorem 7.11 gives $\operatorname{rank}(\mathbf{A} + \mathbf{u}\mathbf{v}') \le \operatorname{rank}(\mathbf{A}) + 1$. Also $\mathbf{A} = (\mathbf{A} + \mathbf{u}\mathbf{v}') + (-\mathbf{u}\mathbf{v}')$ gives $\operatorname{rank}(\mathbf{A}) \le \operatorname{rank}(\mathbf{A} + \mathbf{u}\mathbf{v}') + 1$. Together, the difference has absolute value at most 1. Examples with $\mathbf{u} = \mathbf{v} = \mathbf{e}_1$ in $\mathbb{R}^2$ (so $\mathbf{u}\mathbf{v}' = \operatorname{diag}(1, 0)$): rank goes up with $\mathbf{A} = \mathbf{O}$, since $\mathbf{O} + \operatorname{diag}(1, 0)$ has rank 1; stays the same with $\mathbf{A} = \mathbf{I}_2$, since $\mathbf{I}_2 + \operatorname{diag}(1, 0) = \operatorname{diag}(2, 1)$ has rank 2; goes down with $\mathbf{A} = \mathbf{I}_2$ and the vector $-\mathbf{e}_1$ in place of $\mathbf{u}$, since $\mathbf{I}_2 - \operatorname{diag}(1, 0) = \operatorname{diag}(0, 1)$ has rank 1.

### Stretch

**7.17.** Let $k = \dim(\mathcal{N}(\mathbf{A}) \cap \mathcal{C}(\mathbf{B}))$ and let $\mathbf{u}_1, \dots, \mathbf{u}_k$ be a basis of this intersection. Extend it to a basis $\mathbf{u}_1, \dots, \mathbf{u}_k, \mathbf{w}_1, \dots, \mathbf{w}_s$ of $\mathcal{C}(\mathbf{B})$, so $k + s = \operatorname{rank}(\mathbf{B})$. We claim that $\mathbf{A}\mathbf{w}_1, \dots, \mathbf{A}\mathbf{w}_s$ is a basis of $\mathcal{C}(\mathbf{A}\mathbf{B})$.

*Span.* A vector of $\mathcal{C}(\mathbf{A}\mathbf{B})$ is $\mathbf{A}\mathbf{B}\mathbf{x}$ with $\mathbf{B}\mathbf{x} \in \mathcal{C}(\mathbf{B})$, so $\mathbf{B}\mathbf{x} = \sum_i \alpha_i\mathbf{u}_i + \sum_j \beta_j\mathbf{w}_j$. Since $\mathbf{A}\mathbf{u}_i = \mathbf{0}$, we get $\mathbf{A}\mathbf{B}\mathbf{x} = \sum_j \beta_j\mathbf{A}\mathbf{w}_j$.

*Independence.* If $\sum_j \beta_j\mathbf{A}\mathbf{w}_j = \mathbf{0}$, then $\sum_j \beta_j\mathbf{w}_j$ lies in $\mathcal{N}(\mathbf{A})$ and in $\mathcal{C}(\mathbf{B})$, so it equals $\sum_i \alpha_i\mathbf{u}_i$ for some weights. Then $\sum_i \alpha_i\mathbf{u}_i - \sum_j \beta_j\mathbf{w}_j = \mathbf{0}$, and independence of the basis of $\mathcal{C}(\mathbf{B})$ forces all $\beta_j = 0$.

Hence $\operatorname{rank}(\mathbf{A}\mathbf{B}) = s = \operatorname{rank}(\mathbf{B}) - k$. Since $k \ge 0$, $\operatorname{rank}(\mathbf{A}\mathbf{B}) = \operatorname{rank}(\mathbf{B})$ exactly when $\mathcal{N}(\mathbf{A}) \cap \mathcal{C}(\mathbf{B}) = \{\mathbf{0}\}$: the rank survives when $\mathbf{A}$ kills nothing of the column space of $\mathbf{B}$. If $\mathbf{A}$ has full column rank, $\mathcal{N}(\mathbf{A}) = \{\mathbf{0}\}$, so the intersection is $\{\mathbf{0}\}$ and $\operatorname{rank}(\mathbf{A}\mathbf{B}) = \operatorname{rank}(\mathbf{B})$, the first claim of Exercise 7.8. (The proof of rank-nullity in Theorem 7.3 is the special case $\mathbf{B} = \mathbf{I}_n$.)

**7.18.** The matrix is

$$
\mathbf{X}'\mathbf{X} = \begin{bmatrix} \mathbf{x}_1'\mathbf{x}_1 & \mathbf{x}_1'\mathbf{x}_2 \\ \mathbf{x}_2'\mathbf{x}_1 & \mathbf{x}_2'\mathbf{x}_2 \end{bmatrix}
$$

with $\mathbf{A}_{11} = \mathbf{x}_1'\mathbf{x}_1 = \lVert\mathbf{x}_1\rVert^2 > 0$, a $1 \times 1$ invertible block. The Schur complement is the number

$$
S = \mathbf{x}_2'\mathbf{x}_2 - (\mathbf{x}_2'\mathbf{x}_1)(\mathbf{x}_1'\mathbf{x}_1)^{-1}(\mathbf{x}_1'\mathbf{x}_2)
= \lVert\mathbf{x}_2\rVert^2 - \frac{(\mathbf{x}_1'\mathbf{x}_2)^2}{\lVert\mathbf{x}_1\rVert^2}
$$

By Theorem 7.18, $\operatorname{rank}(\mathbf{X}'\mathbf{X}) = 1 + \operatorname{rank}(S)$, and the rank of a $1 \times 1$ matrix is 1 if $S \ne 0$ and 0 if $S = 0$. By Theorem 7.12, $\operatorname{rank}(\mathbf{X}) = \operatorname{rank}(\mathbf{X}'\mathbf{X})$. So $\mathbf{X}$ has rank 2 exactly when $S \ne 0$. By the Cauchy-Schwarz inequality (Chapter 1), $(\mathbf{x}_1'\mathbf{x}_2)^2 \le \lVert\mathbf{x}_1\rVert^2\lVert\mathbf{x}_2\rVert^2$, which says $S \ge 0$, so $S \ne 0$ means $S > 0$. Equality in Cauchy-Schwarz holds exactly when one vector is a scalar multiple of the other; here that means $\mathbf{x}_2$ is a multiple of $\mathbf{x}_1$ (as $\mathbf{x}_1 \ne \mathbf{0}$), which is exactly the case where the columns of $\mathbf{X}$ are dependent. The two characterizations of rank 1 agree.

**7.19.** Let $\mathbf{F}$ be the $m \times r$ matrix of pivot columns of $\mathbf{A}$. It has rank $r$, so $\operatorname{rank}(\mathbf{F}') = r$ as well, and $\mathbf{F}'$ has $r$ independent columns. These columns are $r$ of the rows of $\mathbf{F}$ (transposed), so $\mathbf{F}$ has $r$ independent rows. Let $\mathbf{F}_S$ be the $r \times r$ matrix formed by those rows. Its rows are independent, so by Theorem 7.8 it is invertible. The matrix $\mathbf{F}_S$ is the submatrix of $\mathbf{A}$ in those $r$ rows and the $r$ pivot columns.

**7.20.** By Theorem 7.12, $\operatorname{rank}(\mathbf{X}'\mathbf{X}) = \operatorname{rank}(\mathbf{X}) \le \min(n, p) = n$, since $\mathbf{X}$ has only $n$ rows. As $n < p$, the $p \times p$ matrix $\mathbf{X}'\mathbf{X}$ has rank less than $p$, so it is not invertible by Theorem 7.8. In words: the nullity of $\mathbf{X}$ is at least $p - n > 0$, so there is a whole subspace of coefficient vectors that change no fitted value, and the data cannot choose among them. A regression needs at least as many observations as coefficients, and the observations must also span enough directions.

## Coding Exercises

**7.C1.** The code copies the elimination routines of Section 7.2, builds 500 random matrices of known rank, and counts the trials that pass each check.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)


def rref(A, tol=1e-10):
    """Reduced row echelon form R, pivot columns, and E with E A = R."""
    m, n = A.shape
    W = np.hstack([A.astype(float), np.eye(m)])
    pivots = []
    row = 0
    for col in range(n):
        if row == m:
            break
        below = np.nonzero(np.abs(W[row:, col]) > tol)[0]
        if len(below) == 0:
            continue
        k = row + below[0]
        W[[row, k]] = W[[k, row]]
        W[row] /= W[row, col]
        for i in range(m):
            if i != row:
                W[i] -= W[i, col] * W[row]
        pivots.append(col)
        row += 1
    return W[:, :n], pivots, W[:, n:]


def four_subspaces(A, tol=1e-10):
    """Bases (as columns) of C(A), C(A'), N(A), N(A')."""
    m, n = A.shape
    R, piv, E = rref(A, tol)
    r = len(piv)
    free = [j for j in range(n) if j not in piv]
    null = np.zeros((n, len(free)))
    for k, j in enumerate(free):
        null[j, k] = 1.0
        null[piv, k] = -R[:r, j]
    return A[:, piv], R[:r].T, null, E[r:].T


rng = np.random.default_rng(10)
counts = {"dimensions": 0, "A kills null": 0, "left kills A": 0,
          "row perp null": 0}
trials = 500
for _ in range(trials):
    m, n = rng.integers(2, 10, size=2)
    r = rng.integers(1, min(m, n) + 1)
    A = rng.normal(size=(m, r)) @ rng.normal(size=(r, n))
    col, row, null, left = four_subspaces(A)
    dims = (col.shape[1], row.shape[1], null.shape[1], left.shape[1])
    counts["dimensions"] += dims == (r, r, n - r, m - r)
    counts["A kills null"] += np.allclose(A @ null, 0)
    counts["left kills A"] += np.allclose(left.T @ A, 0)
    counts["row perp null"] += np.allclose(row.T @ null, 0)
for name, c in counts.items():
    print(f"{name:14s} {c} of {trials}")
```

All four counts are 500 of 500. The last check is the orthogonality of the row space and the null space from Section 7.2: every row-space basis vector is orthogonal to every null-space basis vector, up to rounding.

**7.C2.** The simulation builds the design with an exactly redundant minutes column, fits it with `np.linalg.lstsq`, and then moves the coefficients along the null vector.

```python
rng = np.random.default_rng(5)
n = 100
hours = rng.uniform(1, 10, size=n)
score = 40 + 5 * hours + 3 * rng.normal(size=n)
X3 = np.column_stack([np.ones(n), hours, 60 * hours])
X2 = X3[:, :2]
print(np.linalg.matrix_rank(X3), np.linalg.matrix_rank(X3.T @ X3))
b3 = np.linalg.lstsq(X3, score, rcond=None)[0]
b2 = np.linalg.lstsq(X2, score, rcond=None)[0]
print(b2, b3, b3[1] + 60 * b3[2])
print(np.max(np.abs(X3 @ b3 - X2 @ b2)))
c = np.array([0.0, 60.0, -1.0])
worst = 0.0
for t in rng.normal(scale=10, size=50):
    worst = max(worst, np.max(np.abs(X3 @ (b3 + t * c) - X3 @ b3)))
print(worst)
```

Both $\mathbf{X}$ and $\mathbf{X}'\mathbf{X}$ have rank 2. The two-column fit gives intercept $41.235$ and slope $4.832$, near the truth of 40 and 5 (a sample of 100 with noise standard deviation 3). The three-column fit returns the same intercept and the coefficients $0.001$ and $0.081$ for hours and minutes, which separately mean nothing but combine to $0.001 + 60 \times 0.081 = 4.832$, the slope. The fitted values of the two fits differ by at most about $6 \times 10^{-14}$. Adding any of 50 random multiples of $(0, 60, -1)'$ to the coefficients changes the fitted values by less than $10^{-11}$, which is rounding error: the null vector moves the coefficients without moving the fit.

**7.C3.** Build a rank 3 matrix, add noise of increasing size, and print the rank and the relevant singular values.

```python
rng = np.random.default_rng(21)
M0 = rng.normal(size=(50, 3)) @ rng.normal(size=(3, 5))
Z = rng.normal(size=(50, 5))
eps = np.finfo(float).eps
for k in range(-15, 0):
    s = 10.0 ** k
    M = M0 + s * Z
    sv = np.linalg.svd(M, compute_uv=False)
    tol = sv[0] * max(M.shape) * eps
    print(f"{s:6.0e} rank {np.linalg.matrix_rank(M)}  third {sv[2]:.2e}  "
          f"fourth {sv[3]:.2e}  fifth {sv[4]:.2e}  tol {tol:.2e}")
```

The computed rank is 3 for noise of size $10^{-15}$ and $10^{-14}$, and 5 from $10^{-13}$ on. The tolerance is about $1.9 \times 10^{-13}$, which is the largest singular value (about 17) times $50 \times 2.2 \times 10^{-16}$. The fourth and fifth singular values are about $6.5$ and $5.3$ times the noise size, so at $10^{-14}$ they are $6.5 \times 10^{-14}$ and $5.3 \times 10^{-14}$, below the tolerance, and at $10^{-13}$ they are $6.5 \times 10^{-13}$ and $5.3 \times 10^{-13}$, above it. The rank jumps from 3 straight to 5, not 4, because the noise touches every entry of the $50 \times 5$ matrix and lifts both of the two singular values that were zero. The third singular value stays near 3.19 throughout: the three real directions are untouched.

**7.C4.** Each part is a loop over random matrices with controlled ranks.

```python
rng = np.random.default_rng(33)


def rand_rank(m, n, r):
    return rng.normal(size=(m, r)) @ rng.normal(size=(r, n))




def rank(M):
    # absolute tolerance: every matrix here has entries of order one
    return np.linalg.matrix_rank(M, tol=1e-8)


# (a) product bounds and Sylvester's lower bound
upper_ok = lower_ok = equal = 0
for _ in range(1000):
    m, n, p = rng.integers(2, 9, size=3)
    ra = rng.integers(1, min(m, n) + 1)
    rb = rng.integers(1, min(n, p) + 1)
    rab = rank(rand_rank(m, n, ra) @ rand_rank(n, p, rb))
    upper_ok += rab <= min(ra, rb)
    lower_ok += rab >= ra + rb - n
    equal += rab == ra + rb - n
print(upper_ok, lower_ok, equal)

# (b) Schur complement identity, 8 x 8 of rank 4, leading 3 x 3 block
good = 0
for _ in range(200):
    S = rand_rank(8, 8, 4)
    schur = S[3:, 3:] - S[3:, :3] @ np.linalg.solve(S[:3, :3], S[:3, 3:])
    good += rank(S) == rank(S[:3, :3]) + rank(schur)
print(good)

# (c) strict inequality for block upper triangular matrices
A1, C1 = rand_rank(3, 3, 1), rand_rank(3, 3, 1)
B1 = rng.normal(size=(3, 3))
blockM = np.block([[A1, B1], [np.zeros((3, 3)), C1]])
print(rank(A1) + rank(C1), rank(blockM))
```

In part (a), the upper bound holds in 1000 of 1000 trials and Sylvester's lower bound in 1000 of 1000 (ranks are computed with the absolute tolerance $10^{-8}$; with the library default, one trial of the 1000 reports a rank one too large, because a product of two nearly orthogonal rank 1 factors has a tiny largest singular value and so a tiny default tolerance, an instance of the tolerance issue of Section 7.6); the lower bound holds with equality in 284 trials. Equality is not rare: for random matrices $\operatorname{rank}(\mathbf{A}\mathbf{B})$ is typically $\min(r_A, r_B)$, which equals $r_A + r_B - n$ exactly when the larger of the two ranks is $n$. In part (b), the identity $\operatorname{rank}(\mathbf{S}) = \operatorname{rank}(\mathbf{S}_{11}) + \operatorname{rank}(\mathbf{S}/\mathbf{S}_{11})$ holds in 200 of 200 trials, with a Schur complement of rank $4 - 3 = 1$ each time (a looser tolerance of $10^{-8}$ is used for the computed Schur complement). In part (c), the diagonal blocks have rank 1 each, so $\operatorname{rank}(\mathbf{A}) + \operatorname{rank}(\mathbf{C}) = 2$, but the block upper triangular matrix has rank 4: the off-diagonal block $\mathbf{B}$ contributes rank in the directions that neither $\mathbf{A}$ nor $\mathbf{C}$ uses.
