# Chapter 14: Determinants

Every square matrix carries one number that answers several questions at once. Is the matrix invertible? Does it flip space over? By what factor does it stretch areas and volumes? How much does a cloud of data spread out in all directions together? That number is the determinant. You met it in school as $ad - bc$ and perhaps as a long alternating sum for a $3 \times 3$ matrix, presented as rules to follow. This chapter explains where the rules come from.

We start from the area of a parallelogram and read off three properties that area must have. We define the determinant as the one function with those properties, prove that it exists and is unique, and derive the rest from them. The statistics story is the generalized variance, the determinant of a sample covariance matrix.

> **Chapter at a Glance**
>
> - **Area and volume (§14.1):** A matrix scales areas by a fixed factor.
> - **Definition (§14.2):** $\det(\mathbf{A})$ is the unique function that is linear in each row, alternating, and 1 at $\mathbf{I}$.
> - **Product, transpose, inverse (§14.3):** $\det(\mathbf{A}\mathbf{B}) = \det(\mathbf{A})\det(\mathbf{B})$ and $\det(\mathbf{A}') = \det(\mathbf{A})$.
> - **Computing (§14.4):** Elimination costs about $n^3/3$ operations, cofactor expansion about $n!$.
> - **Cofactors (§14.5):** The adjugate and Cramer's rule.
> - **Partitioned matrices (§14.6):** The Schur complement and the generalized variance.
> - **Minors (§14.7):** The rank is the order of the largest nonzero minor.
> - **Lab (§14.9):** Volume, timing, and a nearly singular matrix.

---

## 14.1 Area and Volume: Where Determinants Come From

You may remember that $\begin{bmatrix} a & b \\ c & d \end{bmatrix}$ is invertible exactly when $ad - bc \ne 0$. Take this matrix, with columns $\mathbf{u} = (a, c)'$ and $\mathbf{v} = (b, d)'$. It sends the unit square, with sides $\mathbf{e}_1$ and $\mathbf{e}_2$, to the parallelogram with sides $\mathbf{u}$ and $\mathbf{v}$. What is the area? It is $\lVert\mathbf{u}\rVert\lVert\mathbf{v}\rVert\sin\theta$ with $\theta$ the angle between the sides. By $\cos^2\theta + \sin^2\theta = 1$ and the dot product formula of Chapter 1,

$$
\begin{aligned}
\text{area}^2 &= \lVert\mathbf{u}\rVert^2\lVert\mathbf{v}\rVert^2 - (\mathbf{u}'\mathbf{v})^2 \\
&= (a^2 + c^2)(b^2 + d^2) - (ab + cd)^2 \\
&= a^2d^2 + b^2c^2 - 2abcd = (ad - bc)^2
\end{aligned}
$$

So the area is $\lvert ad - bc \rvert$. Without the absolute value, $ad - bc$ is a *signed area*: positive when $\mathbf{v}$ lies counterclockwise from $\mathbf{u}$ and negative when clockwise, so the sign records whether the matrix keeps or reverses orientation.

**Example 14.1.** For $\mathbf{u} = (3, 1)'$ and $\mathbf{v} = (1, 2)'$ the signed area is $3\cdot 2 - 1\cdot 1 = 5$. Three experiments show how area behaves.

1. Replace $\mathbf{v}$ by $\mathbf{v} - \mathbf{u} = (-2, 1)'$. The signed area is $3\cdot 1 + 2\cdot 1 = 5$, unchanged: base and height are the same (a shear).
2. Replace $\mathbf{v}$ by $2\mathbf{v}$. The area doubles. Scaling one edge by $c$ scales the area by $c$.
3. Swap the edges, $\mathbf{u} = (1, 2)'$ and $\mathbf{v} = (3, 1)'$. The parallelogram is the same set and the signed area is $1\cdot 1 - 3\cdot 2 = -5$.

Figure 14.1 shows the first experiment. Every region is scaled by the same factor, since the matrix acts the same way on every small square.

![Figure 14.1. The unit square (gray), its image under the matrix with columns $(3,1)'$ and $(1,2)'$ (blue, area 5), and the sheared parallelogram with columns $(3,1)'$ and $(-2,1)'$ (dashed orange), which has the same area because the base and height are unchanged.](../figures/ch14/fig_14_1_area.png)

The same holds for a parallelepiped and its volume. In $\mathbb{R}^n$ we cannot draw it, but we can keep the three behaviors and ask for a function that has them. A singular matrix has dependent columns, so the parallelogram collapses onto a line with area 0, which is why the determinant detects invertibility.

---

## 14.2 Definition and Basic Properties, Derived From Row Operations

Write the rows of an $n \times n$ matrix $\mathbf{A}$ as $\mathbf{a}_{1\ast}', \dots, \mathbf{a}_{n\ast}'$. In Section 14.1 we built area from columns; here we state the axioms in terms of rows because elimination changes rows, and Theorem 14.7 soon shows that columns obey the exact same rules ($\det(\mathbf{A}') = \det(\mathbf{A})$). Scaling and shear invariance are special cases of linearity in each row (Theorem 14.3).

**Definition 14.2 (Determinant).** The *determinant* is a function $\det$ that assigns a number $\det(\mathbf{A})$ to every $n \times n$ matrix and satisfies

- **(D1) Normalization.** $\det(\mathbf{I}) = 1$.
- **(D2) Linearity in each row.** If row $i$ is $\alpha\mathbf{r}' + \beta\mathbf{s}'$ and the other rows are fixed, then $\det(\mathbf{A}) = \alpha\det(\mathbf{A}_{\mathbf{r}}) + \beta\det(\mathbf{A}_{\mathbf{s}})$, with $\mathbf{A}_{\mathbf{r}}$, $\mathbf{A}_{\mathbf{s}}$ the matrix $\mathbf{A}$ with row $i$ replaced by $\mathbf{r}'$, $\mathbf{s}'$.
- **(D3) Alternating.** Swapping two rows changes the sign of $\det(\mathbf{A})$.

Is there such a function, and only one? Theorem 14.4 says yes. First we see what (D2) and (D3) force, for any function $g$ of $n \times n$ matrices with those two properties and no assumption on $g(\mathbf{I})$.

**Theorem 14.3 (Consequences of (D2) and (D3)).** Let $g$ satisfy (D2) and (D3).

1. If two rows of $\mathbf{A}$ are equal, $g(\mathbf{A}) = 0$.
2. Adding a multiple of one row to another does not change $g(\mathbf{A})$.
3. Multiplying one row by $c$ multiplies $g(\mathbf{A})$ by $c$.
4. If the rows of $\mathbf{A}$ are dependent, $g(\mathbf{A}) = 0$.

*Proof.* (1) Swapping the equal rows leaves $\mathbf{A}$ unchanged and flips the sign, so $g(\mathbf{A}) = -g(\mathbf{A}) = 0$. (3) is (D2) with $\beta = 0$. (2) Adding $t$ times row $j$ to row $i$ gives $g(\mathbf{A}) + t\,g(\mathbf{A}^{\circ})$ by (D2), where $\mathbf{A}^{\circ}$ has a copy of row $j$ in position $i$, so $g(\mathbf{A}^{\circ}) = 0$. (4) If $\mathbf{a}_{i\ast} = \sum_{j\ne i}c_j\mathbf{a}_{j\ast}$, then $g(\mathbf{A}) = \sum_{j\ne i}c_j\,g(\mathbf{A}_j)$ by (D2), where $\mathbf{A}_j$ has a copy of row $j$ in position $i$, and each term is 0.

$\square$

So a row addition leaves the determinant unchanged, a scaling scales it, and a swap flips its sign.

**Theorem 14.4 (Existence and uniqueness).** Exactly one function $\det$ has (D1), (D2), and (D3). Moreover, every $g$ with (D2) and (D3) satisfies $g(\mathbf{A}) = g(\mathbf{I})\det(\mathbf{A})$.

*Proof of uniqueness and of the last statement.* If $\mathbf{A}$ is singular, its rows are dependent and $g(\mathbf{A}) = 0$ by Theorem 14.3. If $\mathbf{A}$ is invertible, Gauss-Jordan elimination reduces it to $\mathbf{I}$ by swaps, scalings by nonzero constants, and additions, which multiply $g$ by $-1$, by the constant, and by $1$. Let $m \ne 0$ be the product of these multipliers, so $g(\mathbf{I}) = m\,g(\mathbf{A})$, where $m$ does not depend on $g$. With $g = \det$ and (D1), $\det(\mathbf{A}) = 1/m$ if $\mathbf{A}$ is invertible and $0$ if not. This fixes $\det$ and gives $g(\mathbf{A}) = g(\mathbf{I})\det(\mathbf{A})$.

*Proof of existence.* Induct on $n$, starting with $d_1(a) = a$. Suppose $d_{n-1}$ has (D1) to (D3). Let $\mathbf{A}^{(ij)}$ be $\mathbf{A}$ with row $i$ and column $j$ deleted, and define

$$
d_n(\mathbf{A}) = \sum_{j=1}^n (-1)^{1+j}\,a_{1j}\,d_{n-1}\bigl(\mathbf{A}^{(1j)}\bigr)
$$

(D1): $\mathbf{I}$ has only $a_{11} = 1$ in row 1, and $\mathbf{I}^{(11)} = \mathbf{I}_{n-1}$. (D2): the $a_{1j}$ enter linearly and the $\mathbf{A}^{(1j)}$ do not involve row 1; a row $i \ge 2$ appears in every $\mathbf{A}^{(1j)}$, where $d_{n-1}$ is linear in it.

(D3), step 1: suppose adjacent rows $k$ and $k+1$ are equal. If $k \ge 2$, every $\mathbf{A}^{(1j)}$ has two equal rows, so each term is 0 by Theorem 14.3. If $k = 1$ and $n \ge 3$ (for $n = 2$ the formula gives $a_{11}a_{12} - a_{12}a_{11} = 0$), the first row of $\mathbf{A}^{(1j)}$ is row 1 of $\mathbf{A}$ without entry $j$. Expanding each $d_{n-1}(\mathbf{A}^{(1j)})$ along that row,

$$
d_n(\mathbf{A}) = \sum_{j \ne m} s_{jm}\,a_{1j}a_{1m}\,d_{n-2}(\mathbf{C}_{jm})
$$

where $\mathbf{C}_{jm} = \mathbf{C}_{mj}$ is $\mathbf{A}$ without rows 1 and 2 and columns $j$ and $m$. For $j < m$, the entry $a_{1m}$ sits in position $m - 1$ of the shortened row, so $s_{jm} = (-1)^{1+j}(-1)^{m} = (-1)^{j+m-1}$, while $s_{mj} = (-1)^{1+m}(-1)^{1+j} = (-1)^{j+m}$. The terms for $(j, m)$ and $(m, j)$ cancel, and $d_n(\mathbf{A}) = 0$.

(D3), step 2: for adjacent rows $\mathbf{p}'$, $\mathbf{q}'$, (D2) gives $0 = d(\dots, \mathbf{p}' + \mathbf{q}', \mathbf{p}' + \mathbf{q}', \dots) = d(\dots, \mathbf{p}', \mathbf{q}', \dots) + d(\dots, \mathbf{q}', \mathbf{p}', \dots)$, so an adjacent swap flips the sign. Swapping rows $i < j$ takes $2(j - i) - 1$ adjacent swaps, an odd number.

$\square$

From here on $\det$ is this function. The recursion is the *expansion along the first row*; Section 14.5 shows any row or column works.

**Theorem 14.5 (Invertibility, triangular matrices, elimination).**

1. $\det(\mathbf{A}) \ne 0$ if and only if $\mathbf{A}$ is invertible, if and only if its rows are independent.
2. The determinant of a triangular matrix is the product of its diagonal entries.
3. If forward elimination reduces $\mathbf{A}$ to the upper triangular $\mathbf{U}$ using $s$ row swaps, then $\det(\mathbf{A}) = (-1)^s u_{11}\cdots u_{nn}$.

*Proof.* (1) was shown in the proof of Theorem 14.4. (2) Let $\mathbf{U}$ be upper triangular. If every $u_{ii} \ne 0$, dividing row $i$ by $u_{ii}$ and then clearing the entries above the diagonal by additions reaches $\mathbf{I}$, so $\det(\mathbf{U})/\prod u_{ii} = 1$. If some $u_{kk} = 0$, take the first one: rows $k, \dots, n$ have zeros in columns $1, \dots, k$, so these $n - k + 1$ rows lie in a space of dimension $n - k$, are dependent, and $\det(\mathbf{U}) = 0$. The lower triangular case follows from Theorem 14.7. (3) Additions keep $\det$ and each swap flips its sign.

$\square$

So a square matrix is invertible exactly when elimination finds $n$ pivots, when its columns are independent, and when its determinant is nonzero.

---

## 14.3 The Determinant of a Product, a Transpose, and an Inverse

The uniqueness theorem makes the product rule almost automatic.

**Theorem 14.6 (Product rule).** For $n \times n$ matrices, $\det(\mathbf{A}\mathbf{B}) = \det(\mathbf{A})\det(\mathbf{B})$.

*Proof.* Fix $\mathbf{B}$ and let $g(\mathbf{A}) = \det(\mathbf{A}\mathbf{B})$. Row $i$ of $\mathbf{A}\mathbf{B}$ is $\mathbf{a}_{i\ast}'\mathbf{B}$, which depends linearly on row $i$ of $\mathbf{A}$ and on no other row, so $g$ has (D2). Swapping two rows of $\mathbf{A}$ swaps the same rows of $\mathbf{A}\mathbf{B}$, so $g$ has (D3). By Theorem 14.4, $g(\mathbf{A}) = g(\mathbf{I})\det(\mathbf{A}) = \det(\mathbf{B})\det(\mathbf{A})$.

$\square$

**Theorem 14.7 (Transpose rule).** $\det(\mathbf{A}') = \det(\mathbf{A})$.

*Proof.* If $\mathbf{A}$ is singular so is $\mathbf{A}'$ (equal ranks, Chapter 7), and both determinants are 0. Otherwise $\mathbf{A} = \mathbf{E}_1\cdots\mathbf{E}_k$ with elementary matrices (Chapter 3), and $\det(\mathbf{E}') = \det(\mathbf{E})$ for each type: a swap matrix is symmetric, a scaling matrix is diagonal, and the transpose of a row-addition matrix is another row-addition matrix, both with determinant 1 by Theorem 14.3, part 2, applied to $\mathbf{I}$. Then $\det(\mathbf{A}') = \det(\mathbf{E}_k'\cdots\mathbf{E}_1') = \prod\det(\mathbf{E}_i') = \det(\mathbf{A})$.

$\square$

Every statement about rows now holds for columns. Further rules follow from the product and transpose rules.

- **Inverse.** $\det(\mathbf{A})\det(\mathbf{A}^{-1}) = \det(\mathbf{I}) = 1$, so $\det(\mathbf{A}^{-1}) = 1/\det(\mathbf{A})$.
- **Scalars.** $\det(c\mathbf{A}) = c^n\det(\mathbf{A})$, one factor of $c$ per row.
- **Similarity.** $\det(\mathbf{S}^{-1}\mathbf{A}\mathbf{S}) = \det(\mathbf{S})^{-1}\det(\mathbf{A})\det(\mathbf{S}) = \det(\mathbf{A})$, so similar matrices (Chapter 6) share it.
- **Orthogonal matrices.** If $\mathbf{Q}'\mathbf{Q} = \mathbf{I}$ then $\det(\mathbf{Q})^2 = 1$: rotations have $+1$ and reflections $-1$.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)
rng = np.random.default_rng(14)
det = np.linalg.det

A = rng.normal(size=(4, 4))
B = rng.normal(size=(4, 4))
swap = A[[1, 0, 2, 3]]
add = A.copy()
add[2] += 3.0 * A[0]
scale = A.copy()
scale[1] *= 5.0
print([det(M) / det(A) for M in (swap, add, scale)])
print(np.isclose(det(A @ B), det(A) * det(B)))
print(np.isclose(det(A.T), det(A)))
print(np.isclose(det(np.linalg.inv(A)), 1 / det(A)))
```

The three ratios are $-1$, $1$, and $5$, and the three checks print `True`.

---

## 14.4 Computing Determinants: Elimination, and Why Cofactor Expansion Is Only for Small Matrices

Theorem 14.5 makes elimination a determinant algorithm: reduce to upper triangular form, count the swaps, multiply the pivots.

**Example 14.8.** Let $\mathbf{A} = \begin{bmatrix} 0 & 2 & 1 \\ 1 & 1 & 3 \\ 2 & 0 & 4 \end{bmatrix}$. Swap rows 1 and 2 (one sign change), subtract 2 times row 1 from row 3, then add row 2 to row 3:

$$
\begin{bmatrix} 0 & 2 & 1 \\ 1 & 1 & 3 \\ 2 & 0 & 4 \end{bmatrix}
\to \begin{bmatrix} 1 & 1 & 3 \\ 0 & 2 & 1 \\ 2 & 0 & 4 \end{bmatrix}
\to \begin{bmatrix} 1 & 1 & 3 \\ 0 & 2 & 1 \\ 0 & -2 & -2 \end{bmatrix}
\to \begin{bmatrix} 1 & 1 & 3 \\ 0 & 2 & 1 \\ 0 & 0 & -1 \end{bmatrix}
$$

With $s = 1$ and pivots $1, 2, -1$, $\det(\mathbf{A}) = (-1)^1(1)(2)(-1) = 2$.

This is the LU factorization of Chapter 4: from $\boldsymbol{\Pi}\mathbf{A} = \mathbf{L}\mathbf{U}$ we get $(-1)^s\det(\mathbf{A}) = \det(\mathbf{U})$, since $\det(\mathbf{L}) = 1$.

Many courses teach cofactor expansion instead. The recursion of Theorem 14.4 is an algorithm: expand along the first row into $n$ determinants of size $n - 1$, and repeat. It suits $2 \times 2$ and $3 \times 3$ matrices. If $M(n)$ counts multiplications, each of the $n$ terms costs one multiplication plus a smaller determinant, so $M(n) = n(M(n-1) + 1)$ with $M(1) = 0$. Elimination needs about $n^3/3$.

```python
def det_elim(A):
    """Determinant by forward elimination with row swaps."""
    U = np.array(A, dtype=float)
    n = U.shape[0]
    sign = 1.0
    for k in range(n):
        p = k + np.argmax(np.abs(U[k:, k]))
        if U[p, k] == 0.0:
            return 0.0
        if p != k:
            U[[k, p]] = U[[p, k]]
            sign = -sign
        for i in range(k + 1, n):
            U[i, k:] -= (U[i, k] / U[k, k]) * U[k, k:]
    return sign * np.prod(np.diag(U))


def det_cofactor(A):
    """Determinant by expansion along the first row."""
    n = A.shape[0]
    if n == 1:
        return A[0, 0]
    total = 0.0
    for j in range(n):
        minor = np.delete(np.delete(A, 0, axis=0), j, axis=1)
        total += (-1) ** j * A[0, j] * det_cofactor(minor)
    return total


E = np.array([[0.0, 2, 1], [1, 1, 3], [2, 0, 4]])
print(det_elim(E), det_cofactor(E), det(E))

M = 0
for n in range(2, 21):
    M = n * (M + 1)
    if n in (5, 10, 15, 20):
        print(n, M, round(n**3 / 3))
```

At $n = 10$ the recursion needs $6{,}235{,}300$ multiplications against about 333 for elimination, and at $n = 20$ it needs about $4.2 \times 10^{18}$, which no computer will finish. The lab times both routines.

---

## 14.5 Cofactors, Expansion Theorems, the Adjugate, and Cramer's Rule

**Definition 14.9 (Minor and cofactor).** The *minor* of $a_{ij}$ is $\det(\mathbf{A}^{(ij)})$ (Section 14.2), and the *cofactor* is $c_{ij} = (-1)^{i+j}\det(\mathbf{A}^{(ij)})$. The signs form a checkerboard that starts with plus in the corner.

**Theorem 14.10 (Cofactor expansion).** For every row $i$ and every column $j$,

$$
\det(\mathbf{A}) = \sum_{j=1}^n a_{ij}c_{ij} = \sum_{i=1}^n a_{ij}c_{ij}
$$

where the first sum runs along row $i$ and the second along column $j$.

*Proof.* Move row $i$ to the top with $i - 1$ adjacent swaps. The other rows keep their order, so the new matrix has first row $\mathbf{a}_{i\ast}'$ and its first-row minors are the $\mathbf{A}^{(ij)}$. By (D3) and the first-row expansion of Theorem 14.4, $\det(\mathbf{A}) = (-1)^{i-1}\sum_j(-1)^{1+j}a_{ij}\det(\mathbf{A}^{(ij)}) = \sum_j(-1)^{i+j}a_{ij}\det(\mathbf{A}^{(ij)})$. For columns, apply this to $\mathbf{A}'$ and use Theorem 14.7.

$\square$

Expansion pays off along a row or column with many zeros. For the matrix of Example 14.8, for instance $c_{11} = +(1\cdot 4 - 3\cdot 0) = 4$ and $c_{12} = -(1\cdot 4 - 3\cdot 2) = 2$, the cofactors are

$$
\begin{bmatrix} c_{11} & c_{12} & c_{13} \\ c_{21} & c_{22} & c_{23} \\ c_{31} & c_{32} & c_{33} \end{bmatrix}
= \begin{bmatrix} 4 & 2 & -2 \\ -8 & -2 & 4 \\ 5 & 1 & -2 \end{bmatrix}
$$

Expanding along row 1 gives $0\cdot 4 + 2\cdot 2 + 1\cdot(-2) = 2$, matching Example 14.8.

Now multiply the entries of row $k$ by the cofactors of a different row $i$. The sum $\sum_j a_{kj}c_{ij}$ is the expansion along row $i$ of the matrix with row $i$ replaced by a copy of row $k$, which has two equal rows, so the sum is 0. With Theorem 14.10, $\sum_j a_{kj}c_{ij}$ is $\det(\mathbf{A})$ if $k = i$ and 0 otherwise. This is entry $(k, i)$ of a product.

**Definition 14.11 (Adjugate).** The *adjugate* $\operatorname{adj}(\mathbf{A})$ is the transpose of the matrix of cofactors: its $(j, i)$ entry is $c_{ij}$.

**Theorem 14.12 (Adjugate formula).** $\mathbf{A}\operatorname{adj}(\mathbf{A}) = \operatorname{adj}(\mathbf{A})\mathbf{A} = \det(\mathbf{A})\mathbf{I}$. Hence if $\det(\mathbf{A}) \ne 0$, $\mathbf{A}^{-1} = \operatorname{adj}(\mathbf{A})/\det(\mathbf{A})$.

*Proof.* Entry $(k, i)$ of $\mathbf{A}\operatorname{adj}(\mathbf{A})$ is $\sum_j a_{kj}c_{ij}$, computed above. The other order follows the same way using columns.

$\square$

For a $2 \times 2$ matrix, $\operatorname{adj}(\mathbf{A}) = \begin{bmatrix} d & -b \\ -c & a \end{bmatrix}$, the familiar formula. For Example 14.8,

$$
\operatorname{adj}(\mathbf{A}) = \begin{bmatrix} 4 & -8 & 5 \\ 2 & -2 & 1 \\ -2 & 4 & -2 \end{bmatrix}, \qquad \mathbf{A}^{-1} = \tfrac12\operatorname{adj}(\mathbf{A})
$$

Row 1 of $\mathbf{A}$ times the three columns of the adjugate gives $2$, $0$, $0$, the first row of $2\mathbf{I}$.

**Theorem 14.13 (Cramer's rule).** If $\mathbf{A}$ is invertible, the solution of $\mathbf{A}\mathbf{x} = \mathbf{b}$ is $x_j = \det(\mathbf{A}_j(\mathbf{b}))/\det(\mathbf{A})$, where $\mathbf{A}_j(\mathbf{b})$ is $\mathbf{A}$ with column $j$ replaced by $\mathbf{b}$.

*Proof.* By Theorem 14.12, $x_j\det(\mathbf{A}) = (\operatorname{adj}(\mathbf{A})\mathbf{b})_j = \sum_i c_{ij}b_i$. The matrix $\mathbf{A}_j(\mathbf{b})$ differs from $\mathbf{A}$ only in column $j$, so its cofactors along column $j$ are the $c_{ij}$, and expanding its determinant along column $j$ gives $\sum_i b_ic_{ij}$.

$\square$

For Example 14.8 and $\mathbf{b} = (1, 2, 3)'$, replacing column 1 by $\mathbf{b}$ gives determinant $1(4 - 0) - 2(8 - 9) + 1(0 - 3) = 3$, so $x_1 = 3/2$; likewise $x_2 = 1/2$ and $x_3 = 0$. These formulas serve understanding and tiny systems, since a solution blows up as $\det(\mathbf{A}) \to 0$. For computing they are too expensive: Cramer's rule needs $n + 1$ determinants.

Exercises 14.C1 and 14.C2 code the adjugate and Cramer's rule.

---

## 14.6 Determinants of Partitioned Matrices

Chapter 4 eliminated whole blocks and introduced the Schur complement $\mathbf{A}/\mathbf{A}_{11} = \mathbf{A}_{22} - \mathbf{A}_{21}\mathbf{A}_{11}^{-1}\mathbf{A}_{12}$. The determinant splits the same way.

**Theorem 14.14 (Block triangular matrices).** If $\mathbf{A}_{11}$ is $n_1 \times n_1$ and $\mathbf{A}_{22}$ is $n_2 \times n_2$, then

$$
\det\begin{bmatrix} \mathbf{A}_{11} & \mathbf{A}_{12} \\ \mathbf{O} & \mathbf{A}_{22} \end{bmatrix} = \det(\mathbf{A}_{11})\det(\mathbf{A}_{22})
$$

and the same holds for a block lower triangular matrix.

*Proof.* Fix $\mathbf{A}_{11}$ and $\mathbf{A}_{12}$ and call the left side $h(\mathbf{A}_{22})$. The last $n_2$ rows are $(\mathbf{0}', \text{a row of }\mathbf{A}_{22})$, so $h$ has (D2) and (D3) in $\mathbf{A}_{22}$, and $h(\mathbf{A}_{22}) = h(\mathbf{I})\det(\mathbf{A}_{22})$ by Theorem 14.4. Expanding $h(\mathbf{I})$ along its last row, whose only nonzero entry is the corner 1, and repeating $n_2$ times gives $h(\mathbf{I}) = \det(\mathbf{A}_{11})$. The lower case follows by transposing.

$\square$

**Theorem 14.15 (Determinant and the Schur complement).** If $\mathbf{A}_{11}$ is invertible, then $\det(\mathbf{A}) = \det(\mathbf{A}_{11})\det(\mathbf{A}/\mathbf{A}_{11})$.

*Proof.* By the block factorization of Chapter 4,

$$
\mathbf{A} = \begin{bmatrix} \mathbf{I} & \mathbf{O} \\ \mathbf{A}_{21}\mathbf{A}_{11}^{-1} & \mathbf{I} \end{bmatrix}
\begin{bmatrix} \mathbf{A}_{11} & \mathbf{O} \\ \mathbf{O} & \mathbf{A}/\mathbf{A}_{11} \end{bmatrix}
\begin{bmatrix} \mathbf{I} & \mathbf{A}_{11}^{-1}\mathbf{A}_{12} \\ \mathbf{O} & \mathbf{I} \end{bmatrix}
$$

By Theorem 14.14 the outer factors have determinant $1\cdot 1 = 1$ and the middle factor has determinant $\det(\mathbf{A}_{11})\det(\mathbf{A}/\mathbf{A}_{11})$. Apply the product rule.

$\square$

The determinant is the product of the pivots of block elimination. Exchanging the roles of the blocks gives $\det(\mathbf{A}) = \det(\mathbf{A}_{22})\det(\mathbf{A}_{11} - \mathbf{A}_{12}\mathbf{A}_{22}^{-1}\mathbf{A}_{21})$ when $\mathbf{A}_{22}$ is invertible.

**Example 14.16.** Partition $\mathbf{A} = \begin{bmatrix} 2 & 1 & 1 & 0 \\ 1 & 2 & 0 & 1 \\ 1 & 0 & 3 & 1 \\ 0 & 1 & 1 & 3 \end{bmatrix}$ into $2 \times 2$ blocks, so $\mathbf{A}_{12} = \mathbf{A}_{21} = \mathbf{I}$ and $\mathbf{A}_{11}$ has $\det(\mathbf{A}_{11}) = 3$ and inverse $\tfrac13\begin{bmatrix} 2 & -1 \\ -1 & 2 \end{bmatrix}$. Then

$$
\mathbf{A}/\mathbf{A}_{11} = \begin{bmatrix} 3 & 1 \\ 1 & 3 \end{bmatrix} - \tfrac13\begin{bmatrix} 2 & -1 \\ -1 & 2 \end{bmatrix} = \tfrac13\begin{bmatrix} 7 & 4 \\ 4 & 7 \end{bmatrix}
$$

with determinant $\tfrac19(49 - 16) = \tfrac{11}{3}$, and $\det(\mathbf{A}) = 3\cdot\tfrac{11}{3} = 11$.

### 14.6.1 Generalized Variance

One measurement has a variance. Two measurements have a sample covariance matrix, which for columns $\mathbf{x}$ and $\mathbf{y}$ (Chapters 1 and 10) is

$$
\hat{\boldsymbol{\Sigma}} = \begin{bmatrix} s_x^2 & s_{xy} \\ s_{xy} & s_y^2 \end{bmatrix}
$$

The *generalized variance* is $\det(\hat{\boldsymbol{\Sigma}}) = s_x^2s_y^2 - s_{xy}^2$, a single number for the spread of the pair. Since $s_{xy} = r_{xy}s_xs_y$,

$$
\det(\hat{\boldsymbol{\Sigma}}) = s_x^2s_y^2\,(1 - r_{xy}^2)
$$

The factor $1 - r_{xy}^2$ shrinks the spread of unrelated measurements as the correlation grows. At $r_{xy} = \pm 1$ the data lie on a line and the generalized variance is 0, in agreement with Theorem 14.5: $\hat{\boldsymbol{\Sigma}}$ is singular exactly when the centered columns are dependent.

Theorem 14.15 gives a second reading: $\det(\hat{\boldsymbol{\Sigma}}) = s_x^2\,(s_y^2 - s_{xy}^2/s_x^2)$, and the Schur complement is the residual variance of $\mathbf{y}$ after regressing on $\mathbf{x}$. Geometrically, $(n-1)^2\det(\hat{\boldsymbol{\Sigma}}) = \lVert\mathbf{x}_c\rVert^2\lVert\mathbf{y}_c\rVert^2 - (\mathbf{x}_c'\mathbf{y}_c)^2$ for the centered columns, which is the squared area of the parallelogram they span in $\mathbb{R}^n$ (the computation of Section 14.1 used only dot products).

**Example 14.17 (Five students, made-up data).** For the hours and scores of Chapter 1, $\mathbf{x}_c = (-3, -2, 0, 1, 4)'$ and $\mathbf{y}_c = (-8, -13, 4, -2, 19)'$, so $\lVert\mathbf{x}_c\rVert^2 = 30$, $\lVert\mathbf{y}_c\rVert^2 = 614$, and $\mathbf{x}_c'\mathbf{y}_c = 124$. Dividing by $n - 1 = 4$ gives $s_x^2 = 7.5$, $s_y^2 = 153.5$, $s_{xy} = 31$, and

$$
\det(\hat{\boldsymbol{\Sigma}}) = 7.5\cdot 153.5 - 31^2 = 1151.25 - 961 = 190.25
$$

Here $r_{xy}^2 = 961/1151.25 \approx 0.835$ and $30\cdot 614 - 124^2 = 3044 = 16\cdot 190.25$.

If each observation $\mathbf{z}$ (a row of the data, written as a column) is replaced by $\mathbf{T}\mathbf{z}$ for a $2 \times 2$ matrix $\mathbf{T}$, such as a change of units, the sample covariance matrix becomes $\mathbf{T}\hat{\boldsymbol{\Sigma}}\mathbf{T}'$, and the generalized variance is multiplied by $\det(\mathbf{T})^2$. Measuring $x$ in units ten times smaller multiplies it by 100, and replacing $y$ by $y - 2x$ (a shear, $\det(\mathbf{T}) = 1$) changes nothing. For $p \ge 3$ variables, $\det(\hat{\boldsymbol{\Sigma}})$ still scales as the squared $p$-dimensional volume of the centered data cloud; one warning is that a single redundant or near-constant variable sends $\det(\hat{\boldsymbol{\Sigma}}) \to 0$ even when the remaining variables have large spread.

```python
x = np.array([2.0, 3, 5, 6, 9])
y = np.array([60.0, 55, 72, 66, 87])
n = len(x)
Xc = np.column_stack([x - x.mean(), y - y.mean()])
S = Xc.T @ Xc / (n - 1)
r = S[0, 1] / np.sqrt(S[0, 0] * S[1, 1])
print(S, det(S), S[0, 0] * S[1, 1] * (1 - r**2))
print(det(Xc.T @ Xc), (n - 1) ** 2 * det(S))
T = np.diag([10.0, 1.0])
print(det(T @ S @ T.T) / det(S))

A4 = np.array([[2.0, 1, 1, 0], [1, 2, 0, 1], [1, 0, 3, 1], [0, 1, 1, 3]])
print(det(A4))
```

---

## 14.7 Minors and the Rank of a Matrix

A rectangular matrix has no determinant, but its square submatrices do, and they decide its rank.

**Definition 14.18 (Minor of order $k$).** Let $\mathbf{A}$ be $m \times n$. For a set $R$ of $k$ row indices and a set $S$ of $k$ column indices, let $\mathbf{A}[R, S]$ be the $k \times k$ submatrix with those rows and columns. Its determinant is a *minor of order $k$*.

**Theorem 14.19 (Rank and minors).** The rank of $\mathbf{A}$ is the largest $k$ for which some minor of order $k$ is nonzero.

*Proof.* Let $r = \operatorname{rank}(\mathbf{A})$. If $\det(\mathbf{A}[R, S]) \ne 0$ with $\lvert S\rvert = k$, its columns are independent (Theorem 14.5). A dependence among the columns of $\mathbf{A}$ indexed by $S$ would persist in the rows $R$, so those $k$ columns of $\mathbf{A}$ are independent and $k \le r$. Conversely, put $r$ independent columns of $\mathbf{A}$ in an $m \times r$ matrix $\mathbf{B}$. Its row space has dimension $r$, so $\mathbf{B}$ has $r$ independent rows (Chapter 7), which form an invertible $r \times r$ submatrix of $\mathbf{A}$ with a nonzero determinant.

$\square$

**Example 14.20.** For $\mathbf{A} = \begin{bmatrix} 1 & 2 & 0 & 3 \\ 2 & 4 & 1 & 7 \\ 3 & 6 & 1 & 10 \end{bmatrix}$, row 3 is row 1 plus row 2, so every $3 \times 3$ submatrix has dependent rows and every minor of order 3 is 0. The minor on rows 1, 2 and columns 1, 3 is $1\cdot 1 - 0\cdot 2 = 1 \ne 0$. The rank is 2.

Minors are a theoretical tool, since checking all of them is costly and a numerical rank needs a tolerance (Chapter 18). In regression the columns of a design matrix $\mathbf{X}$ are independent exactly when some $p \times p$ minor is nonzero.

```python
import itertools

A3 = np.array([[1.0, 2, 0, 3], [2, 4, 1, 7], [3, 6, 1, 10]])
print(np.linalg.matrix_rank(A3), det(A3[:2, [0, 2]]), det(A3[:, :3]))
```

The two minors are the nonzero one of Example 14.20 and a vanishing one of order 3, and `matrix_rank` returns 2.

---

## 14.8 The Cauchy-Binet Formula and the Laplace Expansion (Optional)

*This section generalizes the product rule to rectangular matrices and the cofactor expansion to blocks of rows. It can be skipped on a first reading.*

Let $\mathbf{A}$ be $m \times n$ and $\mathbf{B}$ be $n \times m$. If $m > n$ then $\mathbf{A}\mathbf{B}$ has rank at most $n < m$ and $\det(\mathbf{A}\mathbf{B}) = 0$. If $m \le n$:

**Theorem 14.21 (Cauchy-Binet).** $\det(\mathbf{A}\mathbf{B}) = \sum_S\det(\mathbf{A}[\{1..m\}, S])\det(\mathbf{B}[S, \{1..m\}])$, where $S$ runs over all sets of $m$ indices from $\{1, \dots, n\}$.

*Proof.* Row $i$ of $\mathbf{A}\mathbf{B}$ is $\sum_k a_{ik}\mathbf{b}_{k\ast}'$. Expanding by (D2) row by row gives a sum over choices of $m$ rows of $\mathbf{B}$. Choices with a repeated row give 0, and grouping the others by the set $S$ of rows chosen and using (D3) yields the formula. We omit the sign bookkeeping.

$\square$

With $\mathbf{B} = \mathbf{A}'$, $\det(\mathbf{A}\mathbf{A}')$ is the sum of the squares of the maximal minors of $\mathbf{A}$ (Exercise 14.15): the squared area of a parallelogram in $\mathbb{R}^n$ is the sum of the squared areas of its shadows on the coordinate planes. The *Laplace expansion* generalizes Theorem 14.10 to a set of $k$ rows at once, with signed products of a $k \times k$ minor and its complementary minor. We state it without proof.

---

## 14.9 Python Lab: Determinants, Volume, and a Nearly Singular Matrix

This lab draws Figure 14.1, checks the volume-scaling factor, times `det_elim` and `det_cofactor` from Section 14.4, and shows why the determinant is a poor gauge of near singularity.

### 14.9.1 The Figure

```python
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figures/ch14", exist_ok=True)
blue, orange, gray = "#0072B2", "#E69F00", "#7f7f7f"
sq = np.array([[0, 1, 1, 0, 0], [0, 0, 1, 1, 0]], dtype=float)
M1 = np.array([[3.0, 1], [1, 2]])
M1s = np.array([[3.0, -2], [1, 1]])

fig = plt.figure(figsize=(5.5, 4))
plt.plot(*sq, color=gray, lw=2, label="unit square")
plt.plot(*(M1 @ sq), color=blue, lw=2, label="image, area 5")
plt.plot(*(M1s @ sq), color=orange, ls="--", lw=2, label="sheared, area 5")
plt.axis("equal")
plt.legend(loc="upper left", frameon=False)
plt.xlabel("$x_1$")
plt.ylabel("$x_2$")
fig.tight_layout()
fig.savefig("figures/ch14/fig_14_1_area.png", dpi=150,
            bbox_inches="tight")
plt.close(fig)
```

### 14.9.2 Volume, Cost, and Near Singularity

The image of the unit cube under a $3 \times 3$ matrix $\mathbf{A}$ is a parallelepiped. We estimate its volume by sampling points in a bounding box and counting those whose preimage $\mathbf{A}^{-1}\mathbf{p}$ lies in the unit cube. 

```python
rng = np.random.default_rng(141)
A3d = rng.normal(size=(3, 3))
cube = np.array(list(itertools.product([0, 1], repeat=3))).T
img = A3d @ cube
lo, hi = img.min(axis=1), img.max(axis=1)
P = lo[:, None] + (hi - lo)[:, None] * rng.random((3, 400_000))
pre = np.linalg.solve(A3d, P)
inside = np.all((pre >= 0) & (pre <= 1), axis=0)
print(np.prod(hi - lo) * inside.mean(), abs(det(A3d)))
```

Next, the cost of the two algorithms.

```python
import time

for n in range(4, 9):
    Z = rng.normal(size=(n, n))
    t0 = time.perf_counter()
    d1 = det_cofactor(Z)
    t1 = time.perf_counter()
    d2 = det_elim(Z)
    t2 = time.perf_counter()
    print(n, np.isclose(d1, d2), f"{t1 - t0:.4f}", f"{t2 - t1:.5f}")
```

In one run each step in $n$ multiplied the cofactor time roughly by $n$ (about 4 to 8 for $n \le 9$, matching $(n+1)!/n! = n + 1$), while the elimination time stayed near $10^{-4}$ seconds (times vary by machine).

Finally, near singularity. The matrix with rows $(1, 1)$ and $(1, 1 + \varepsilon)$ has determinant $\varepsilon$. The matrix $0.1\,\mathbf{I}_{20}$ has determinant $10^{-20}$ yet is as well behaved as a matrix can be, so the determinant depends on the scale. A better signal is the condition number (Chapter 21), the ratio of the largest to the smallest stretching the matrix performs.

```python
eps = 1e-10
Ns = np.array([[1.0, 1.0], [1.0, 1.0 + eps]])
bv = np.array([2.0, 2.0 + eps])
x0 = np.linalg.solve(Ns, bv)
x1 = np.linalg.solve(Ns, bv + np.array([0.0, 1e-8]))
print(det(Ns), np.linalg.cond(Ns))
print(x0, x1)
W = 0.1 * np.eye(20)
print(det(W), np.linalg.cond(W))
big = rng.normal(size=(500, 500))
print(det(big), np.linalg.slogdet(big))
```

The first matrix has a tiny determinant and a huge condition number, and a change of $10^{-8}$ in the right-hand side moves the solution by about 100. The second has a tiny determinant and a condition number of 1. The $500 \times 500$ determinant overflows to $-\infty$, while `slogdet` returns `(sign, log(|det|))`, giving a finite logarithm without overflow.

---

## Exercises

### Math Exercises

#### Warm-Up

**14.1.** Compute $\det\begin{bmatrix} 3 & -1 \\ 2 & 5 \end{bmatrix}$ and $\det\begin{bmatrix} 2 & 6 \\ 1 & 3 \end{bmatrix}$, and say what the second says about its columns. Find the area of the parallelogram with sides $(4, 1)'$, $(-2, 3)'$ and of the triangle with vertices $(0,0)$, $(4,1)$, $(-2,3)$.

**14.2.** Use elimination to compute $\det\begin{bmatrix} 1 & 3 & 2 \\ 2 & 6 & 9 \\ 3 & 8 & 7 \end{bmatrix}$, stating the swaps and the pivots.

**14.3.** Let $\mathbf{A}$, $\mathbf{B}$ be $3 \times 3$ with $\det(\mathbf{A}) = -2$, $\det(\mathbf{B}) = 5$. Find $\det(\mathbf{A}\mathbf{B})$, $\det(3\mathbf{A})$, $\det(-\mathbf{A})$, $\det(\mathbf{A}^{-1}\mathbf{B})$, and $\det(\mathbf{A}^2\mathbf{B}^{-1})$.

**14.4.** For $\mathbf{A} = \begin{bmatrix} 1 & 0 & 2 \\ 0 & 3 & 1 \\ 1 & 1 & 0 \end{bmatrix}$, find the cofactors, $\det(\mathbf{A})$ by column 1, $\operatorname{adj}(\mathbf{A})$, and $\mathbf{A}^{-1}$.

**14.5.** Solve $3x + 2y = 7$, $x - y = 1$ by Cramer's rule and check both equations.

#### Core

**14.6.** Show that $\mathbf{Q}'\mathbf{Q} = \mathbf{I}$ implies $\det(\mathbf{Q}) = \pm 1$, and give a $2 \times 2$ example of each sign.

**14.7.** Prove that a skew-symmetric matrix ($\mathbf{A}' = -\mathbf{A}$) of odd order has determinant 0, and show the claim fails for even order.

**14.8.** True or false, with a proof or counterexample: (a) $\det(\mathbf{A} + \mathbf{B}) = \det(\mathbf{A}) + \det(\mathbf{B})$; (b) $\det(\mathbf{A}\mathbf{B}) = \det(\mathbf{B}\mathbf{A})$; (c) an integer matrix with $\det(\mathbf{A}) = \pm 1$ has an integer inverse; (d) if $\det(\mathbf{A}) = 0$, every row is a combination of the other rows.

**14.9.** Compute $\det\begin{bmatrix} 1 & 2 & 1 & 0 \\ 0 & 1 & 0 & 1 \\ 2 & 1 & 3 & 1 \\ 0 & 2 & 1 & 4 \end{bmatrix}$ using $2 \times 2$ blocks and a Schur complement.

**14.10.** For $\mathbf{B} = \begin{bmatrix} 1 & 1 & 2 & 0 \\ 2 & 1 & 3 & 1 \\ 3 & 2 & 5 & 1 \end{bmatrix}$, find the rank with minors: show that all minors of order 3 vanish and exhibit a nonzero minor of order 2.

**14.11.** A sample covariance matrix is $\hat{\boldsymbol{\Sigma}} = \begin{bmatrix} 4 & 3 \\ 3 & 9 \end{bmatrix}$. Find the correlation and the generalized variance, and check $\det(\hat{\boldsymbol{\Sigma}}) = s_x^2s_y^2(1 - r^2)$. Find it when the first measurement is in units ten times larger, and for the pair $x$ and $y - 2x$.

#### Stretch

**14.12.** (Matrix determinant lemma) For $\mathbf{u}, \mathbf{v} \in \mathbb{R}^n$, compute $\det\begin{bmatrix} 1 & -\mathbf{v}' \\ \mathbf{u} & \mathbf{I}_n \end{bmatrix}$ in two ways with Section 14.6 to show $\det(\mathbf{I} + \mathbf{u}\mathbf{v}') = 1 + \mathbf{v}'\mathbf{u}$. Deduce $\det(\mathbf{A} + \mathbf{u}\mathbf{v}') = \det(\mathbf{A})(1 + \mathbf{v}'\mathbf{A}^{-1}\mathbf{u})$.

**14.13.** (Vandermonde) Prove $\det\begin{bmatrix} 1 & x_1 & x_1^2 \\ 1 & x_2 & x_2^2 \\ 1 & x_3 & x_3^2 \end{bmatrix} = (x_2 - x_1)(x_3 - x_1)(x_3 - x_2)$. What does it say about regressing a response on $1$, $x$, $x^2$ with three observations?

**14.14.** Let $\mathbf{A}$ be $n \times 2$ with columns $\mathbf{a}_1$, $\mathbf{a}_2$. Show $\det(\mathbf{A}'\mathbf{A}) \le \lVert\mathbf{a}_1\rVert^2\lVert\mathbf{a}_2\rVert^2$, with equality exactly when the columns are orthogonal or one is zero. Deduce $\det(\hat{\boldsymbol{\Sigma}}) \le s_x^2s_y^2$.

**14.15.** (uses Section 14.8) For $\mathbf{A} = \begin{bmatrix} 1 & 2 & 0 \\ 0 & 1 & 3 \end{bmatrix}$ compute $\det(\mathbf{A}\mathbf{A}')$ directly and as the sum of squares of the three $2 \times 2$ minors.

### Coding Exercises

**14.C1.** Write a function `adjugate(A)` that builds the matrix of cofactors with `np.delete` and `np.linalg.det`. With seed 21, draw random $5 \times 5$ matrices $\mathbf{A}$ and $\mathbf{B}$ and verify with `np.isclose` that $\mathbf{A}\operatorname{adj}(\mathbf{A}) = \det(\mathbf{A})\mathbf{I}$, that $\mathbf{A}^{-1} = \operatorname{adj}(\mathbf{A})/\det(\mathbf{A})$, that $\det(\mathbf{A}\mathbf{B}) = \det(\mathbf{A})\det(\mathbf{B})$, and that $\det(\mathbf{A} + \mathbf{B}) \ne \det(\mathbf{A}) + \det(\mathbf{B})$.

**14.C2.** Write a function `cramer(A, b)` that replaces column $j$ by $\mathbf{b}$ and divides determinants. Compare it with `np.linalg.solve` on random systems with $n = 3, 5, 8$ (seed 22): print the largest difference and the time each takes at $n = 8$. Then use the Hilbert matrix with $n = 8$ (entries $1/(i + j - 1)$) and $\mathbf{b} = \mathbf{H}\mathbf{1}$, and print how far each answer is from the exact solution $\mathbf{1}$.

**14.C3.** With seed 23, simulate $n = 2000$ pairs with covariance matrix $\begin{bmatrix} 4 & 3 \\ 3 & 9 \end{bmatrix}$ (standard normal pairs times the factor from `np.linalg.cholesky`). Print the true generalized variance (27) and the sample value. Multiply the first column by 10 and show that the sample value is multiplied by 100, then replace the second column by $y - 2x$ and show that it does not change.

---

## What Comes Next

The determinant is a volume-scaling factor and a test for invertibility. Chapter 15 uses it to find the directions that a matrix only stretches: $\lambda$ is an eigenvalue of $\mathbf{A}$ exactly when $\mathbf{A} - \lambda\mathbf{I}$ is singular, so $\det(\mathbf{A} - \lambda\mathbf{I}) = 0$, a polynomial equation in $\lambda$. Chapter 18 gives the singular values, a more reliable measure of nearness to singularity than the determinant.
