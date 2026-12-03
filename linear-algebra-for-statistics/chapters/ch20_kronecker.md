# Chapter 20: The Kronecker Product and Related Operations

A photograph is a grid of numbers. So is a map of temperature readings, a table of scores by school and by year, and the set of values a simulation computes on a mesh. When data live on a grid, the operations we want are built from two one-dimensional operations, one along the rows and one along the columns: smooth along each row and then along each column, interpolate between rows and then between columns. Written as one matrix acting on the grid unrolled into a long vector, such an operation has a very regular pattern. The pattern has a name, the Kronecker product, and its rules explain why the big matrices are almost never needed.

This chapter defines the Kronecker product and proves how inverses, ranks, eigenvalues, and determinants behave under it. It connects the product to the operation that unrolls a matrix into a vector (vec), solves Sylvester's matrix equation, and ends with the entrywise (Hadamard) product and the Schur product theorem. By the end you will be able to solve the two-dimensional heat problem on a grid with $n^2$ unknowns using only matrices of size $n$, and to say why that works.

> **Chapter at a Glance**
>
> - **Grids (§20.1):** Bilinear interpolation and the two-dimensional heat problem.
> - **Definition (§20.2):** The Kronecker product $\mathbf{A} \otimes \mathbf{B}$ and the mixed-product rule.
> - **Spectral facts (§20.3):** Inverse, rank, eigenvalues, trace, and determinant of $\mathbf{A} \otimes \mathbf{B}$.
> - **Factorizations (§20.4):** Factor the two small matrices and the product factors itself.
> - **vec and commutation (§20.5):** $\operatorname{vec}(\mathbf{A}\mathbf{X}\mathbf{B}) = (\mathbf{B}' \otimes \mathbf{A})\operatorname{vec}(\mathbf{X})$, and the permutation matrix $\mathbf{K}_{mn}$.
> - **Sylvester (§20.6):** $\mathbf{A}\mathbf{X} + \mathbf{X}\mathbf{B} = \mathbf{C}$, the Kronecker sum, and the grid solve.
> - **Hadamard (§20.7):** The entrywise product $\mathbf{A} \odot \mathbf{B}$ and the Schur product theorem.
> - **Lab (§20.8):** `np.kron`, vec by reshaping, and the grid solve against a direct solve.

---

## 20.1 Motivation: Operations on Grids and Bilinear Interpolation

Four weather stations sit at the corners of a unit square (made-up readings). We want an estimate at a point $(s, t)$ inside, with $s$ and $t$ between 0 and 1. Write $f_{ab}$ for the reading at the corner $(a, b)$, with $a, b \in \{0, 1\}$. Bilinear interpolation interpolates linearly in $s$ along each edge and then linearly in $t$ between the results:

$$
g(s, t) = (1-s)(1-t)\,f_{00} + s(1-t)\,f_{10} + (1-s)\,t\,f_{01} + s\,t\,f_{11}
$$

Each weight is a product of one entry of $\mathbf{a} = (1-s,\ s)'$ and one entry of $\mathbf{b} = (1-t,\ t)'$. The four weights are nonnegative and add to 1.

**Example 20.1 (Four corner stations).** Let $f_{00} = 10$, $f_{01} = 14$, $f_{10} = 18$, $f_{11} = 30$ and $(s, t) = (0.25, 0.5)$. The weights for $f_{00}, f_{10}, f_{01}, f_{11}$ are $0.375, 0.125, 0.375, 0.125$, so $g = 3.75 + 2.25 + 5.25 + 3.75 = 15$. With the readings in the matrix $\mathbf{F}$ whose row $a + 1$ and column $b + 1$ hold $f_{ab}$, also $g = \mathbf{a}'\mathbf{F}\mathbf{b}$: $\mathbf{a}'\mathbf{F} = (12, 18)$ and $(12, 18)\mathbf{b} = 15$.

The list of all pairwise products of the entries of $\mathbf{a}$ and $\mathbf{b}$ is what the Kronecker product builds. Section 20.5 shows that $g$ is the dot product of that list with the readings stacked column by column.

The second motivation is the grid thread. In Chapter 3 a rod was cut into points and the heat equation became a tridiagonal system. Now take a square plate held at temperature 0 along its edge and heated by a steady source (a made-up model, arbitrary units). Cut each side into $n + 1$ pieces, $h = 1/(n+1)$, and let $u_{ij}$ be the temperature at the interior point in row $i$ and column $j$. Summing the horizontal second difference $(2u_{ij} - u_{i,j-1} - u_{i,j+1})/h^2$ and the vertical second difference $(2u_{ij} - u_{i-1,j} - u_{i+1,j})/h^2$ gives the equation at each point:

$$
4u_{ij} - u_{i-1,j} - u_{i+1,j} - u_{i,j-1} - u_{i,j+1} = h^2 f_{ij}
$$

with $u = 0$ on the edge. Listing the $n^2$ unknowns in one vector gives an $n^2 \times n^2$ matrix: for $n = 31$ it has $961^2 \approx 9 \times 10^5$ entries, and for $n = 1000$ it would have $10^{12}$. As in Chapters 3 and 4, we write $\mathbf{T}_n$ for the $n \times n$ tridiagonal matrix with $2$ on the diagonal and $-1$ on the two neighboring diagonals. Section 20.6 solves the plate problem with $\mathbf{T}_n$ alone.

---

## 20.2 Definition and Basic Properties of Kronecker Products

**Definition 20.2 (Kronecker product).** Let $\mathbf{A}$ be $m \times n$ with entries $a_{ij}$ and $\mathbf{B}$ be $p \times q$. The *Kronecker product* $\mathbf{A} \otimes \mathbf{B}$ is the $mp \times nq$ block matrix whose $(i, j)$ block is $a_{ij}\mathbf{B}$:

$$
\mathbf{A} \otimes \mathbf{B} = \begin{bmatrix} a_{11}\mathbf{B} & \cdots & a_{1n}\mathbf{B} \\ \vdots & & \vdots \\ a_{m1}\mathbf{B} & \cdots & a_{mn}\mathbf{B} \end{bmatrix}
$$

**Example 20.3 (A hand-sized product).** Let $\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$ and $\mathbf{B} = \begin{bmatrix} 1 & 2 \\ 3 & 0 \end{bmatrix}$. Then

$$
\mathbf{A} \otimes \mathbf{B} = \begin{bmatrix} 2\mathbf{B} & \mathbf{B} \\ \mathbf{B} & 2\mathbf{B} \end{bmatrix}
= \begin{bmatrix} 2 & 4 & 1 & 2 \\ 6 & 0 & 3 & 0 \\ 1 & 2 & 2 & 4 \\ 3 & 0 & 6 & 0 \end{bmatrix},
\qquad
\mathbf{B} \otimes \mathbf{A} = \begin{bmatrix} \mathbf{A} & 2\mathbf{A} \\ 3\mathbf{A} & \mathbf{O} \end{bmatrix}
= \begin{bmatrix} 2 & 1 & 4 & 2 \\ 1 & 2 & 2 & 4 \\ 6 & 3 & 0 & 0 \\ 3 & 6 & 0 & 0 \end{bmatrix}
$$

The two products differ, so the Kronecker product does not commute. Figure 20.1 draws a larger case: $\mathbf{A}$ sets the block pattern, a zero entry of $\mathbf{A}$ gives a block of zeros, and every other block is a scaled copy of $\mathbf{B}$.

![Figure 20.1. A Kronecker product drawn as an image. Left and middle: a $3 \times 3$ matrix $\mathbf{A}$ and a $2 \times 2$ matrix $\mathbf{B}$ with their entries. Right: the $6 \times 6$ matrix $\mathbf{A} \otimes \mathbf{B}$, with thick lines between the blocks. Each block is the entry of $\mathbf{A}$ times a copy of $\mathbf{B}$.](../figures/ch20/fig_20_1_kron_pattern.png)

Two special cases occur constantly: $\mathbf{I}_m \otimes \mathbf{B}$ is block diagonal with $m$ copies of $\mathbf{B}$, and $\mathbf{A} \otimes \mathbf{I}_p$ replaces each entry $a_{ij}$ by $a_{ij}\mathbf{I}_p$.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)

A = np.array([[2, 1], [1, 2]])
B = np.array([[1, 2], [3, 0]])
print(np.kron(A, B))
print(np.kron(B, A))
```

The two printed matrices are those of Example 20.3. The first argument of `np.kron` sets the block pattern.

**Theorem 20.4 (Rules for the Kronecker product).** For matrices of compatible sizes and a scalar $c$:

1. $(c\mathbf{A}) \otimes \mathbf{B} = \mathbf{A} \otimes (c\mathbf{B}) = c(\mathbf{A} \otimes \mathbf{B})$, the product distributes over sums in each argument, and $(\mathbf{A} \otimes \mathbf{B}) \otimes \mathbf{C} = \mathbf{A} \otimes (\mathbf{B} \otimes \mathbf{C})$.
2. (Mixed product) If $\mathbf{A}$ is $m \times n$, $\mathbf{B}$ is $p \times q$, $\mathbf{C}$ is $n \times r$, and $\mathbf{D}$ is $q \times s$, then $(\mathbf{A} \otimes \mathbf{B})(\mathbf{C} \otimes \mathbf{D}) = (\mathbf{A}\mathbf{C}) \otimes (\mathbf{B}\mathbf{D})$.
3. $(\mathbf{A} \otimes \mathbf{B})' = \mathbf{A}' \otimes \mathbf{B}'$.

*Proof.* Part 1 compares the two sides block by block, using the rules for scalar multiples and sums of matrices. For Part 2, partition $\mathbf{A} \otimes \mathbf{B}$ into $m \times n$ blocks of size $p \times q$ and $\mathbf{C} \otimes \mathbf{D}$ into $n \times r$ blocks of size $q \times s$. The $(i, k)$ block of the product is

$$
\sum_{j=1}^{n} (a_{ij}\mathbf{B})(c_{jk}\mathbf{D}) = \Bigl(\sum_{j=1}^{n} a_{ij}c_{jk}\Bigr)\mathbf{B}\mathbf{D} = (\mathbf{A}\mathbf{C})_{ik}\,\mathbf{B}\mathbf{D}
$$

the $(i, k)$ block of $(\mathbf{A}\mathbf{C}) \otimes (\mathbf{B}\mathbf{D})$. For Part 3, the $(j, i)$ block of $(\mathbf{A} \otimes \mathbf{B})'$ is the transpose of the $(i, j)$ block, $(a_{ij}\mathbf{B})' = a_{ij}\mathbf{B}'$, which is the $(j, i)$ block of $\mathbf{A}' \otimes \mathbf{B}'$.

$\square$

The mixed-product rule is the engine of the chapter: products and factorizations of Kronecker products reduce to those of the two factors. For square $\mathbf{A}$ ($n \times n$) and $\mathbf{B}$ ($p \times p$) it gives $\mathbf{A} \otimes \mathbf{B} = (\mathbf{A} \otimes \mathbf{I}_p)(\mathbf{I}_n \otimes \mathbf{B}) = (\mathbf{I}_n \otimes \mathbf{B})(\mathbf{A} \otimes \mathbf{I}_p)$.

---

## 20.3 Inverses, Rank, Eigenvalues, and Determinants of Kronecker Products

**Theorem 20.5 (Inverse).** If $\mathbf{A}$ ($n \times n$) and $\mathbf{B}$ ($p \times p$) are invertible, then $(\mathbf{A} \otimes \mathbf{B})^{-1} = \mathbf{A}^{-1} \otimes \mathbf{B}^{-1}$.

*Proof.* By the mixed-product rule, $(\mathbf{A} \otimes \mathbf{B})(\mathbf{A}^{-1} \otimes \mathbf{B}^{-1}) = \mathbf{A}\mathbf{A}^{-1} \otimes \mathbf{B}\mathbf{B}^{-1} = \mathbf{I}_n \otimes \mathbf{I}_p = \mathbf{I}_{np}$, and the other order is the same. $\square$

**Theorem 20.6 (Rank).** $\operatorname{rank}(\mathbf{A} \otimes \mathbf{B}) = \operatorname{rank}(\mathbf{A})\operatorname{rank}(\mathbf{B})$.

*Proof.* By the rank-normal form of Chapter 7, $\mathbf{A} = \mathbf{W}_1\mathbf{N}_1\mathbf{Z}_1$ and $\mathbf{B} = \mathbf{W}_2\mathbf{N}_2\mathbf{Z}_2$ with invertible $\mathbf{W}_i$, $\mathbf{Z}_i$, where $\mathbf{N}_1$ is zero except for $r_1 = \operatorname{rank}(\mathbf{A})$ ones on its diagonal, and $\mathbf{N}_2$ likewise with $r_2 = \operatorname{rank}(\mathbf{B})$. The mixed-product rule gives

$$
\mathbf{A} \otimes \mathbf{B} = (\mathbf{W}_1 \otimes \mathbf{W}_2)(\mathbf{N}_1 \otimes \mathbf{N}_2)(\mathbf{Z}_1 \otimes \mathbf{Z}_2)
$$

The outer factors are invertible by Theorem 20.5, and multiplying by invertible matrices does not change rank (Chapter 7). The entries of $\mathbf{N}_1 \otimes \mathbf{N}_2$ are 0 or 1, and an entry is 1 only when both factors are, which happens at $r_1r_2$ positions, no two in the same row or column. So $\operatorname{rank}(\mathbf{N}_1 \otimes \mathbf{N}_2) = r_1r_2$. $\square$

So for square factors, $\mathbf{A} \otimes \mathbf{B}$ is invertible exactly when both $\mathbf{A}$ and $\mathbf{B}$ are. For eigenvalues we work over the complex numbers, as in Chapter 15, so that every square matrix has a Schur triangularization.

**Theorem 20.7 (Eigenvalues of a Kronecker product).** Let $\mathbf{A}$ ($n \times n$) have eigenvalues $\lambda_1, \dots, \lambda_n$ and $\mathbf{B}$ ($p \times p$) have eigenvalues $\mu_1, \dots, \mu_p$, each with its algebraic multiplicity. The $np$ eigenvalues of $\mathbf{A} \otimes \mathbf{B}$ are the products $\lambda_i\mu_j$. If $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ and $\mathbf{B}\mathbf{w} = \mu\mathbf{w}$, then $\mathbf{v} \otimes \mathbf{w}$ is an eigenvector of $\mathbf{A} \otimes \mathbf{B}$ for $\lambda\mu$.

*Proof.* The mixed-product rule applied to columns gives $(\mathbf{A} \otimes \mathbf{B})(\mathbf{v} \otimes \mathbf{w}) = \mathbf{A}\mathbf{v} \otimes \mathbf{B}\mathbf{w} = \lambda\mu\,(\mathbf{v} \otimes \mathbf{w})$, and $\mathbf{v} \otimes \mathbf{w} \ne \mathbf{0}$ since it contains the entries $v_iw_j$. For the first claim, take Schur triangularizations (Chapter 15) $\mathbf{A} = \mathbf{Q}_1\mathbf{R}_1\mathbf{Q}_1^{\mathsf{H}}$ and $\mathbf{B} = \mathbf{Q}_2\mathbf{R}_2\mathbf{Q}_2^{\mathsf{H}}$, with unitary $\mathbf{Q}_i$ and upper triangular $\mathbf{R}_i$ whose diagonals hold the $\lambda_i$ and the $\mu_j$. The mixed-product rule (valid for complex matrices by the same proof) gives

$$
\mathbf{A} \otimes \mathbf{B} = (\mathbf{Q}_1 \otimes \mathbf{Q}_2)(\mathbf{R}_1 \otimes \mathbf{R}_2)(\mathbf{Q}_1 \otimes \mathbf{Q}_2)^{\mathsf{H}}
$$

and $\mathbf{Q}_1 \otimes \mathbf{Q}_2$ is unitary, because $(\mathbf{Q}_1 \otimes \mathbf{Q}_2)^{\mathsf{H}}(\mathbf{Q}_1 \otimes \mathbf{Q}_2) = \mathbf{Q}_1^{\mathsf{H}}\mathbf{Q}_1 \otimes \mathbf{Q}_2^{\mathsf{H}}\mathbf{Q}_2 = \mathbf{I}$. The matrix $\mathbf{R}_1 \otimes \mathbf{R}_2$ is upper triangular: its block $(\mathbf{R}_1)_{ij}\mathbf{R}_2$ is zero for $i > j$, and the diagonal blocks $(\mathbf{R}_1)_{ii}\mathbf{R}_2$ are upper triangular. Its diagonal entries are $\lambda_i\mu_j$, and a matrix similar to a triangular matrix has the diagonal of that matrix as its eigenvalues. $\square$

The trace is the sum of the eigenvalues and the determinant is their product (Chapters 15 and 14), so

$$
\operatorname{tr}(\mathbf{A} \otimes \mathbf{B}) = \sum_{i,j}\lambda_i\mu_j = \operatorname{tr}(\mathbf{A})\operatorname{tr}(\mathbf{B}),
\qquad
\det(\mathbf{A} \otimes \mathbf{B}) = \prod_{i,j}\lambda_i\mu_j = \det(\mathbf{A})^{p}\det(\mathbf{B})^{n}
$$

In the determinant each $\lambda_i$ appears in $p$ products and each $\mu_j$ in $n$ products, so the exponents are the sizes of the *other* matrix, a common place for slips.

**Example 20.8 (Eigenvalues and determinant).** For Example 20.3, $\mathbf{A}$ has eigenvalues $1, 3$ (eigenvectors $(1, -1)'$, $(1, 1)'$) and $\mathbf{B}$ has characteristic polynomial $\lambda^2 - \lambda - 6 = (\lambda - 3)(\lambda + 2)$, with eigenvalues $3, -2$ (eigenvectors $(1, 1)'$, $(2, -3)'$). The products are $3, -2, 9, -6$. The trace is $4 = 4 \cdot 1$ and $\det(\mathbf{A} \otimes \mathbf{B}) = 3 \cdot (-2) \cdot 9 \cdot (-6) = 324 = 3^2 (-6)^2$. For $\mathbf{v} = \mathbf{w} = (1, 1)'$, every row of $\mathbf{A} \otimes \mathbf{B}$ sums to $9 = 3 \cdot 3$, so $(1,1,1,1)' = \mathbf{v} \otimes \mathbf{w}$ is an eigenvector for $9$.

```python
K = np.kron(A, B)
print(np.sort(np.linalg.eigvals(K)))
print(np.trace(K), np.linalg.det(K), np.linalg.matrix_rank(K))
print(K @ np.ones(4))
```

---

## 20.4 Matrix Factorizations for Kronecker Products

If you can factor the two small matrices, you can factor the large one. A Kronecker product of two matrices of the same special type is again of that type.

**Theorem 20.9 (Factorizations of $\mathbf{A} \otimes \mathbf{B}$).** Let $\mathbf{A}$ be $n \times n$ and $\mathbf{B}$ be $p \times p$.

1. If $\mathbf{A} = \mathbf{L}_1\mathbf{U}_1$ and $\mathbf{B} = \mathbf{L}_2\mathbf{U}_2$ are LU factorizations, then $\mathbf{A} \otimes \mathbf{B} = (\mathbf{L}_1 \otimes \mathbf{L}_2)(\mathbf{U}_1 \otimes \mathbf{U}_2)$ is one. If $\mathbf{A} = \mathbf{L}_1\mathbf{L}_1'$ and $\mathbf{B} = \mathbf{L}_2\mathbf{L}_2'$ are Cholesky factorizations, so is $\mathbf{A} \otimes \mathbf{B} = (\mathbf{L}_1 \otimes \mathbf{L}_2)(\mathbf{L}_1 \otimes \mathbf{L}_2)'$.
2. If $\mathbf{A} = \mathbf{Q}_1\mathbf{R}_1$ and $\mathbf{B} = \mathbf{Q}_2\mathbf{R}_2$ are QR factorizations, then $\mathbf{A} \otimes \mathbf{B} = (\mathbf{Q}_1 \otimes \mathbf{Q}_2)(\mathbf{R}_1 \otimes \mathbf{R}_2)$ is one.
3. If $\mathbf{A} = \mathbf{V}_1\boldsymbol{\Lambda}_1\mathbf{V}_1^{-1}$ and $\mathbf{B} = \mathbf{V}_2\boldsymbol{\Lambda}_2\mathbf{V}_2^{-1}$, then $\mathbf{A} \otimes \mathbf{B} = (\mathbf{V}_1 \otimes \mathbf{V}_2)(\boldsymbol{\Lambda}_1 \otimes \boldsymbol{\Lambda}_2)(\mathbf{V}_1 \otimes \mathbf{V}_2)^{-1}$. If $\mathbf{A}$ and $\mathbf{B}$ are symmetric with $\mathbf{A} = \mathbf{Q}_1\boldsymbol{\Lambda}_1\mathbf{Q}_1'$ and $\mathbf{B} = \mathbf{Q}_2\boldsymbol{\Lambda}_2\mathbf{Q}_2'$, this is a spectral decomposition with orthogonal $\mathbf{Q}_1 \otimes \mathbf{Q}_2$.

*Proof.* In each part, multiplying the two factorizations with the mixed-product rule gives $\mathbf{A} \otimes \mathbf{B}$, so it remains to check the types. If $\mathbf{L}_1$ and $\mathbf{L}_2$ are lower triangular, the block $(\mathbf{L}_1)_{ij}\mathbf{L}_2$ is zero for $j > i$ and lower triangular for $j = i$, so $\mathbf{L}_1 \otimes \mathbf{L}_2$ is lower triangular, and likewise for upper triangular. Its diagonal entries are the products $(\mathbf{L}_1)_{ii}(\mathbf{L}_2)_{kk}$, so unit diagonals stay unit and positive ones stay positive. For orthonormal columns, $(\mathbf{Q}_1 \otimes \mathbf{Q}_2)'(\mathbf{Q}_1 \otimes \mathbf{Q}_2) = \mathbf{Q}_1'\mathbf{Q}_1 \otimes \mathbf{Q}_2'\mathbf{Q}_2 = \mathbf{I}$. A Kronecker product of diagonal matrices is diagonal, and $(\mathbf{V}_1 \otimes \mathbf{V}_2)^{-1} = \mathbf{V}_1^{-1} \otimes \mathbf{V}_2^{-1}$ by Theorem 20.5. $\square$

The singular value decomposition of Chapter 18 behaves the same way, with singular values multiplying. The saving is large: Cholesky of an $np \times np$ matrix costs about $(np)^3/3$ operations, while factoring the two factors costs about $(n^3 + p^3)/3$. In statistics a Kronecker product arises when one pattern applies along two crossed directions, such as sites crossed with time points, and this theorem is what keeps such models tractable.

---

## 20.5 The vec Operator and the Commutation Matrix

A matrix equation such as $\mathbf{A}\mathbf{X}\mathbf{B} = \mathbf{C}$ is linear in the unknown matrix $\mathbf{X}$ but does not look like $\mathbf{M}\mathbf{x} = \mathbf{b}$. The vec operator fixes that.

**Definition 20.10 (vec).** For an $m \times n$ matrix $\mathbf{A}$ with columns $\mathbf{a}_{\ast 1}, \dots, \mathbf{a}_{\ast n}$, $\operatorname{vec}(\mathbf{A}) \in \mathbb{R}^{mn}$ stacks the columns, first column on top.

For example $\operatorname{vec}\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} = (1, 3, 2, 4)'$. The entry $a_{ij}$ sits in position $(j-1)m + i$. The operator is linear, and $\operatorname{vec}(\mathbf{a}\mathbf{b}') = \mathbf{b} \otimes \mathbf{a}$ for column vectors, because column $j$ of $\mathbf{a}\mathbf{b}'$ is $b_j\mathbf{a}$. This explains Section 20.1: the interpolation weights are $\mathbf{b} \otimes \mathbf{a}$, so $g = (\mathbf{b} \otimes \mathbf{a})'\operatorname{vec}(\mathbf{F}) = \mathbf{a}'\mathbf{F}\mathbf{b}$.

**Theorem 20.11 (The vec identity).** If $\mathbf{A}$ is $m \times n$, $\mathbf{X}$ is $n \times p$, and $\mathbf{B}$ is $p \times q$, then $\operatorname{vec}(\mathbf{A}\mathbf{X}\mathbf{B}) = (\mathbf{B}' \otimes \mathbf{A})\operatorname{vec}(\mathbf{X})$.

*Proof.* The $(j, k)$ block of $\mathbf{B}' \otimes \mathbf{A}$ is $(\mathbf{B}')_{jk}\mathbf{A} = b_{kj}\mathbf{A}$, so block $j$ of $(\mathbf{B}' \otimes \mathbf{A})\operatorname{vec}(\mathbf{X})$ is $\sum_{k=1}^{p} b_{kj}\mathbf{A}\mathbf{x}_{\ast k}$. On the other side, column $j$ of $\mathbf{X}\mathbf{B}$ is $\sum_k b_{kj}\mathbf{x}_{\ast k}$ (a combination of the columns of $\mathbf{X}$ with weights from column $j$ of $\mathbf{B}$), and multiplying by $\mathbf{A}$ gives column $j$ of $\mathbf{A}\mathbf{X}\mathbf{B}$, which is $\sum_k b_{kj}\mathbf{A}\mathbf{x}_{\ast k}$. The blocks agree for every $j$. $\square$

Setting $\mathbf{B} = \mathbf{I}$ or $\mathbf{A} = \mathbf{I}$ gives $\operatorname{vec}(\mathbf{A}\mathbf{X}) = (\mathbf{I} \otimes \mathbf{A})\operatorname{vec}(\mathbf{X})$ and $\operatorname{vec}(\mathbf{X}\mathbf{B}) = (\mathbf{B}' \otimes \mathbf{I})\operatorname{vec}(\mathbf{X})$.

### 20.5.1 The Commutation Matrix

The vector $\operatorname{vec}(\mathbf{A}')$ lists the rows of $\mathbf{A}$, so it holds the entries of $\operatorname{vec}(\mathbf{A})$ in another order.

**Definition 20.12 (Commutation matrix).** The *commutation matrix* $\mathbf{K}_{mn}$ is the $mn \times mn$ matrix with $\mathbf{K}_{mn}\operatorname{vec}(\mathbf{A}) = \operatorname{vec}(\mathbf{A}')$ for every $m \times n$ matrix $\mathbf{A}$.

Here $\mathbf{K}_{mn}$, always with two subscripts, is the commutation matrix (distinct from the 1D heat matrix $\mathbf{T}_n$).

**Theorem 20.13 (Properties of the commutation matrix).**

1. $\mathbf{K}_{mn}$ exists, is unique, and is a permutation matrix: it sends position $(j-1)m + i$ to position $(i-1)n + j$.
2. $\mathbf{K}_{mn}' = \mathbf{K}_{mn}^{-1} = \mathbf{K}_{nm}$.
3. For $\mathbf{a} \in \mathbb{R}^m$ and $\mathbf{b} \in \mathbb{R}^n$, $\mathbf{K}_{mn}(\mathbf{b} \otimes \mathbf{a}) = \mathbf{a} \otimes \mathbf{b}$.
4. If $\mathbf{A}$ is $m \times n$ and $\mathbf{B}$ is $p \times q$, then $\mathbf{B} \otimes \mathbf{A} = \mathbf{K}_{pm}(\mathbf{A} \otimes \mathbf{B})\mathbf{K}_{nq}$.

*Proof.* (1) The entry $a_{ij}$ is in position $(j-1)m + i$ of $\operatorname{vec}(\mathbf{A})$. In $\mathbf{A}'$ (size $n \times m$) it is in row $j$, column $i$, so it is in position $(i-1)n + j$ of $\operatorname{vec}(\mathbf{A}')$. The map $(j-1)m + i \mapsto (i-1)n + j$ is one-to-one on $\{1, \dots, mn\}$. Let $\mathbf{K}$ have a 1 in row $(i-1)n + j$ and column $(j-1)m + i$ for each pair $(i, j)$ and zeros elsewhere. It has one 1 in each row and column, so it is a permutation matrix, and $\mathbf{K}\operatorname{vec}(\mathbf{A}) = \operatorname{vec}(\mathbf{A}')$. If $\mathbf{K}_1$ and $\mathbf{K}_2$ both work, then $\mathbf{K}_1\mathbf{z} = \mathbf{K}_2\mathbf{z}$ for every $\mathbf{z} \in \mathbb{R}^{mn}$ (every $\mathbf{z}$ is a vec), so $\mathbf{K}_1 = \mathbf{K}_2$.

(2) A permutation matrix is orthogonal, so $\mathbf{K}_{mn}' = \mathbf{K}_{mn}^{-1}$. Also $\mathbf{K}_{nm}\mathbf{K}_{mn}\operatorname{vec}(\mathbf{A}) = \operatorname{vec}(\mathbf{A}'') = \operatorname{vec}(\mathbf{A})$ for all $\mathbf{A}$, so $\mathbf{K}_{nm}\mathbf{K}_{mn} = \mathbf{I}$.

(3) $\mathbf{K}_{mn}(\mathbf{b} \otimes \mathbf{a}) = \mathbf{K}_{mn}\operatorname{vec}(\mathbf{a}\mathbf{b}') = \operatorname{vec}(\mathbf{b}\mathbf{a}') = \mathbf{a} \otimes \mathbf{b}$.

(4) Let $\mathbf{X}$ be $q \times n$. By Theorem 20.11, $(\mathbf{A} \otimes \mathbf{B})\operatorname{vec}(\mathbf{X}) = \operatorname{vec}(\mathbf{B}\mathbf{X}\mathbf{A}')$, a $p \times m$ matrix. Applying $\mathbf{K}_{pm}$ transposes it, giving $\operatorname{vec}(\mathbf{A}\mathbf{X}'\mathbf{B}') = (\mathbf{B} \otimes \mathbf{A})\operatorname{vec}(\mathbf{X}') = (\mathbf{B} \otimes \mathbf{A})\mathbf{K}_{qn}\operatorname{vec}(\mathbf{X})$. So $\mathbf{K}_{pm}(\mathbf{A} \otimes \mathbf{B}) = (\mathbf{B} \otimes \mathbf{A})\mathbf{K}_{qn}$ on all vectors, and multiplying on the right by $\mathbf{K}_{qn}^{-1} = \mathbf{K}_{nq}$ gives the claim. $\square$

Part 4 explains Example 20.3: $\mathbf{A} \otimes \mathbf{B}$ and $\mathbf{B} \otimes \mathbf{A}$ differ by a permutation of rows and of columns. For square factors the two permutations are inverse to each other, so the two products are similar and have the same eigenvalues.

**Example 20.14 (The matrix $\mathbf{K}_{23}$).** For $2 \times 3$ matrices, $\operatorname{vec}(\mathbf{A}) = (a_{11}, a_{21}, a_{12}, a_{22}, a_{13}, a_{23})'$ and $\operatorname{vec}(\mathbf{A}') = (a_{11}, a_{12}, a_{13}, a_{21}, a_{22}, a_{23})'$. Positions $1, \dots, 6$ move to $1, 4, 2, 5, 3, 6$, so the 1s of $\mathbf{K}_{23}$ sit in columns $1, 3, 5, 2, 4, 6$ of rows $1, \dots, 6$.

```python
def vec(M):
    return M.reshape(-1, order="F")

def commutation(m, n):
    K = np.zeros((m * n, m * n))
    for i in range(m):
        for j in range(n):
            K[i * n + j, j * m + i] = 1.0
    return K

M = np.arange(1, 7).reshape(2, 3)
print(vec(M), vec(M.T), M.flatten())
K23 = commutation(2, 3)
print(np.allclose(K23 @ vec(M), vec(M.T)))
print(np.where(K23 == 1)[1] + 1)
```

The argument `order="F"` makes `reshape` read the matrix column by column, the order of vec. `NumPy` stores matrices row by row, so the plain `M.flatten()` gives $\operatorname{vec}(\mathbf{M}')$, not $\operatorname{vec}(\mathbf{M})$, as the first line shows. This is the most common slip when translating vec formulas into code.

**Statistics link: multivariate regression.** Suppose $q$ responses are measured on the same $n$ subjects and regressed on the same $n \times p$ design matrix $\mathbf{X}$ (Chapter 10), so $\mathbf{Y} \approx \mathbf{X}\mathbf{B}$ with $\mathbf{Y}$ of size $n \times q$ and $\mathbf{B}$ of size $p \times q$. By the vec identity $\operatorname{vec}(\mathbf{X}\mathbf{B}) = (\mathbf{I}_q \otimes \mathbf{X})\operatorname{vec}(\mathbf{B})$, so least squares for the stacked response is ordinary least squares with design $\mathbf{I}_q \otimes \mathbf{X}$. Its normal equations matrix is $\mathbf{I} \otimes \mathbf{X}'\mathbf{X}$, and the solution is $(\mathbf{I} \otimes (\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}')\operatorname{vec}(\mathbf{Y}) = \operatorname{vec}((\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}'\mathbf{Y})$. With uncorrelated outcomes the big problem splits into $q$ ordinary regressions; when outcomes are correlated across a $q \times q$ covariance $\boldsymbol{\Sigma}$, stacking with $\operatorname{vec}$ and $\boldsymbol{\Sigma} \otimes \mathbf{I}_n$ keeps the full system in one matrix.

**Grid link: refining a grid.** Linear interpolation from three equally spaced points to five is the $5 \times 3$ matrix $\mathbf{P}$ with rows $\mathbf{e}_1'$, $\tfrac12(\mathbf{e}_1 + \mathbf{e}_2)'$, $\mathbf{e}_2'$, $\tfrac12(\mathbf{e}_2 + \mathbf{e}_3)'$, $\mathbf{e}_3'$. Interpolating a $3 \times 3$ grid of values $\mathbf{F}$ down the columns and then along the rows is $\mathbf{P}\mathbf{F}\mathbf{P}'$, which in vec form is $(\mathbf{P} \otimes \mathbf{P})\operatorname{vec}(\mathbf{F})$. Bilinear interpolation of a whole grid is a Kronecker product that never needs to be formed. Section 20.8 checks it.

---

## 20.6 Linear Systems, Sylvester's Equation, and the Kronecker Sum

*Sylvester's equation* asks for a matrix $\mathbf{X}$ with $\mathbf{A}\mathbf{X} + \mathbf{X}\mathbf{B} = \mathbf{C}$, where $\mathbf{A}$ is $n \times n$, $\mathbf{B}$ is $p \times p$, and $\mathbf{C}$ is $n \times p$. The plate problem of Section 20.1 is one with $\mathbf{A} = \mathbf{B} = \mathbf{T}_n$. By the vec identity, the equation is the ordinary system

$$
(\mathbf{I}_p \otimes \mathbf{A} + \mathbf{B}' \otimes \mathbf{I}_n)\operatorname{vec}(\mathbf{X}) = \operatorname{vec}(\mathbf{C})
$$

A matrix $\mathbf{I}_p \otimes \mathbf{A} + \mathbf{G} \otimes \mathbf{I}_n$ with $\mathbf{A}$ of size $n \times n$ and $\mathbf{G}$ of size $p \times p$ is called a *Kronecker sum* of $\mathbf{A}$ and $\mathbf{G}$. Its eigenvalues are sums, where those of a Kronecker product were products.

**Theorem 20.15 (Eigenvalues of a Kronecker sum).** If $\mathbf{A}$ has eigenvalues $\lambda_1, \dots, \lambda_n$ and $\mathbf{G}$ has eigenvalues $\mu_1, \dots, \mu_p$, the $np$ eigenvalues of $\mathbf{I}_p \otimes \mathbf{A} + \mathbf{G} \otimes \mathbf{I}_n$ are the sums $\lambda_i + \mu_j$.

*Proof.* Take Schur triangularizations $\mathbf{A} = \mathbf{Q}_1\mathbf{R}_1\mathbf{Q}_1^{\mathsf{H}}$ and $\mathbf{G} = \mathbf{Q}_2\mathbf{R}_2\mathbf{Q}_2^{\mathsf{H}}$, and let $\mathbf{U} = \mathbf{Q}_2 \otimes \mathbf{Q}_1$, which is unitary. By the mixed-product rule,

$$
\mathbf{U}^{\mathsf{H}}(\mathbf{I}_p \otimes \mathbf{A})\mathbf{U} = \mathbf{I}_p \otimes \mathbf{R}_1,
\qquad
\mathbf{U}^{\mathsf{H}}(\mathbf{G} \otimes \mathbf{I}_n)\mathbf{U} = \mathbf{R}_2 \otimes \mathbf{I}_n
$$

The first is block diagonal with triangular blocks, and the second is block upper triangular with diagonal blocks $(\mathbf{R}_2)_{jj}\mathbf{I}_n$. So $\mathbf{U}^{\mathsf{H}}(\mathbf{I}_p \otimes \mathbf{A} + \mathbf{G} \otimes \mathbf{I}_n)\mathbf{U}$ is upper triangular, and its diagonal entry at row $i$ of block $j$ is $(\mathbf{R}_1)_{ii} + (\mathbf{R}_2)_{jj} = \lambda_i + \mu_j$. $\square$

A matrix and its transpose have the same characteristic polynomial, so for $\mathbf{G} = \mathbf{B}'$ the $\mu_j$ are the eigenvalues of $\mathbf{B}$.

**Theorem 20.16 (Sylvester's equation).** The equation $\mathbf{A}\mathbf{X} + \mathbf{X}\mathbf{B} = \mathbf{C}$ has exactly one solution for every $\mathbf{C}$ if and only if $\lambda_i + \mu_j \ne 0$ for all eigenvalues $\lambda_i$ of $\mathbf{A}$ and $\mu_j$ of $\mathbf{B}$. If $\mathbf{A} = \mathbf{V}_1\boldsymbol{\Lambda}_1\mathbf{V}_1^{-1}$ and $\mathbf{B} = \mathbf{V}_2\boldsymbol{\Lambda}_2\mathbf{V}_2^{-1}$ are diagonalizable, the solution is $\mathbf{X} = \mathbf{V}_1\tilde{\mathbf{X}}\mathbf{V}_2^{-1}$, where $\tilde{x}_{ij} = \tilde{c}_{ij}/(\lambda_i + \mu_j)$ and $\tilde{\mathbf{C}} = \mathbf{V}_1^{-1}\mathbf{C}\mathbf{V}_2$.

*Proof.* The vec form is a square system, uniquely solvable for every right side exactly when its matrix is invertible, that is, when no eigenvalue $\lambda_i + \mu_j$ (Theorem 20.15) is zero. For the computation, multiply the equation on the left by $\mathbf{V}_1^{-1}$ and on the right by $\mathbf{V}_2$ and insert $\mathbf{V}_1\mathbf{V}_1^{-1}$ and $\mathbf{V}_2\mathbf{V}_2^{-1}$:

$$
\boldsymbol{\Lambda}_1(\mathbf{V}_1^{-1}\mathbf{X}\mathbf{V}_2) + (\mathbf{V}_1^{-1}\mathbf{X}\mathbf{V}_2)\boldsymbol{\Lambda}_2 = \mathbf{V}_1^{-1}\mathbf{C}\mathbf{V}_2
$$

With $\tilde{\mathbf{X}} = \mathbf{V}_1^{-1}\mathbf{X}\mathbf{V}_2$, entry $(i, j)$ reads $\lambda_i\tilde{x}_{ij} + \tilde{x}_{ij}\mu_j = \tilde{c}_{ij}$. $\square$

The three steps need a few products of size $n$ and $p$, while eliminating the big system costs about $(np)^3/3$ operations.

**Example 20.17 (A two-by-two plate).** Take $n = 2$, $h = 1/3$, $\mathbf{T}_2 = \begin{bmatrix} 2 & -1 \\ -1 & 2 \end{bmatrix}$, and $h^2 f_{ij} = 1$ at all four points, so $\mathbf{C} = \mathbf{1}\mathbf{1}'$. The matrix $\mathbf{T}_2$ has eigenvalues $1, 3$ with eigenvectors $(1, 1)'/\sqrt2$, $(1, -1)'/\sqrt2$, which form a symmetric orthogonal matrix $\mathbf{V}$. Then $\mathbf{V}'\mathbf{1} = (\sqrt2, 0)'$, so $\tilde{\mathbf{C}} = \begin{bmatrix} 2 & 0 \\ 0 & 0 \end{bmatrix}$, $\tilde{x}_{11} = 2/(1+1) = 1$, and the other entries are 0. Hence $\mathbf{U} = \mathbf{V}\tilde{\mathbf{X}}\mathbf{V}' = \tfrac12\mathbf{1}\mathbf{1}'$: every point has temperature $0.5$. Check: $4u_{11} - u_{21} - u_{12} = 2 - 0.5 - 0.5 = 1$.

For the full problem we need the eigenpairs of $\mathbf{T}_n$, which have a closed form.

**Theorem 20.18 (Eigenpairs of $\mathbf{T}_n$).** For $k = 1, \dots, n$ let $\theta_k = k\pi/(n+1)$. Then $\mathbf{T}_n$ has eigenvalue $\lambda_k = 2 - 2\cos\theta_k$ with eigenvector $\mathbf{s}_k$ whose $j$th entry is $\sin(j\theta_k)$. The eigenvalues are positive and distinct.

*Proof.* Row $j$ of $\mathbf{T}_n\mathbf{s}_k$ is $-\sin((j-1)\theta_k) + 2\sin(j\theta_k) - \sin((j+1)\theta_k)$, where the first term is absent for $j = 1$ and the last for $j = n$. The absent terms would be $\sin 0 = 0$ and $\sin((n+1)\theta_k) = \sin(k\pi) = 0$, so the formula holds for every $j$. Using $\sin((j-1)\theta) + \sin((j+1)\theta) = 2\sin(j\theta)\cos\theta$, the row equals $(2 - 2\cos\theta_k)\sin(j\theta_k)$. The angles $\theta_k$ lie in $(0, \pi)$, where cosine is strictly decreasing, so the $\lambda_k$ are distinct and positive. $\square$

Since $\mathbf{T}_n$ is symmetric with distinct eigenvalues, the $\mathbf{s}_k$ are orthogonal (Chapter 16). A standard trigonometric sum gives $\lVert\mathbf{s}_k\rVert^2 = (n+1)/2$, so $\mathbf{V}$ with columns $\sqrt{2/(n+1)}\,\mathbf{s}_k$ is orthogonal, and symmetric because its $(j, k)$ entry is symmetric in $j$ and $k$.

**The plate problem.** Let $\mathbf{U}$ be the $n \times n$ matrix of the $u_{ij}$. Then $(\mathbf{T}_n\mathbf{U})_{ij} = 2u_{ij} - u_{i-1,j} - u_{i+1,j}$ takes differences between rows, and $(\mathbf{U}\mathbf{T}_n)_{ij} = 2u_{ij} - u_{i,j-1} - u_{i,j+1}$ takes them between columns. Their sum is the left side of the equation at each point, so the problem is Sylvester's equation

$$
\mathbf{T}_n\mathbf{U} + \mathbf{U}\mathbf{T}_n = h^2\mathbf{F}
$$

with vec matrix $\mathbf{I} \otimes \mathbf{T}_n + \mathbf{T}_n \otimes \mathbf{I}$. By Theorem 20.15 its eigenvalues $\lambda_k + \lambda_l$ are all positive, and it is symmetric, so it is positive definite (Chapter 17). With $\mathbf{T}_n = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}'$, Theorem 20.16 gives the solution: transform $\tilde{\mathbf{C}} = \mathbf{V}'(h^2\mathbf{F})\mathbf{V}$, divide entry $(k, l)$ by $\lambda_k + \lambda_l$, and transform back with $\mathbf{U} = \mathbf{V}\tilde{\mathbf{X}}\mathbf{V}'$. Only $n \times n$ matrices are stored.

In vec order the unknown in row $i$, column $j$ is entry $(j-1)n + i$, so its neighbors in the same column are adjacent entries and its neighbors in the same row are $n$ entries away. Figure 20.2 shows this.

![Figure 20.2. The five-point stencil. Left: a $5 \times 5$ grid of points numbered in vec order (down the columns); the point 13 is joined to its neighbors 8, 12, 14, 18. Right: the nonzero pattern of the $25 \times 25$ matrix $\mathbf{I} \otimes \mathbf{T}_5 + \mathbf{T}_5 \otimes \mathbf{I}$, whose nonzeros lie on the main diagonal and on the diagonals at distance 1 and 5.](../figures/ch20/fig_20_2_grid.png)

---

## 20.7 The Hadamard Product and the Schur Product Theorem

The Kronecker product multiplies every entry of one matrix by every entry of another. The Hadamard product multiplies matching entries only.

**Definition 20.19 (Hadamard product).** For matrices $\mathbf{A}$ and $\mathbf{B}$ of the same size, the *Hadamard product* $\mathbf{A} \odot \mathbf{B}$ has entries $a_{ij}b_{ij}$.

It is commutative, associative, and distributes over addition, because the entries are real numbers. It is also a submatrix of the Kronecker product. For $n \times n$ matrices, let $\mathbf{S}$ be the $n^2 \times n$ matrix whose $j$th column is $\mathbf{e}_j \otimes \mathbf{e}_j$ (a 1 in position $(j-1)n + j$). The mixed-product rule gives the $(i, j)$ entry

$$
(\mathbf{S}'(\mathbf{A} \otimes \mathbf{B})\mathbf{S})_{ij} = (\mathbf{e}_i \otimes \mathbf{e}_i)'(\mathbf{A} \otimes \mathbf{B})(\mathbf{e}_j \otimes \mathbf{e}_j) = (\mathbf{e}_i'\mathbf{A}\mathbf{e}_j)(\mathbf{e}_i'\mathbf{B}\mathbf{e}_j) = a_{ij}b_{ij}
$$

so $\mathbf{A} \odot \mathbf{B} = \mathbf{S}'(\mathbf{A} \otimes \mathbf{B})\mathbf{S}$, the principal submatrix of $\mathbf{A} \otimes \mathbf{B}$ on rows and columns $1, n+2, \dots, n^2$. For Example 20.3 these are rows and columns 1 and 4, where $\mathbf{A} \otimes \mathbf{B}$ has entries $2, 2, 3, 0$, giving $\mathbf{A} \odot \mathbf{B} = \begin{bmatrix} 2 & 2 \\ 3 & 0 \end{bmatrix}$.

**Theorem 20.20 (Schur product theorem).** If $\mathbf{A} \succeq \mathbf{O}$ and $\mathbf{B} \succeq \mathbf{O}$ are $n \times n$, then $\mathbf{A} \odot \mathbf{B} \succeq \mathbf{O}$. If $\mathbf{A} \succ \mathbf{O}$ and $\mathbf{B} \succ \mathbf{O}$, then $\mathbf{A} \odot \mathbf{B} \succ \mathbf{O}$.

*Proof.* The matrices $\mathbf{A}$ and $\mathbf{B}$ are symmetric with nonnegative eigenvalues $\lambda_i$ and $\mu_j$ (Chapter 17). By the transpose rule $\mathbf{A} \otimes \mathbf{B}$ is symmetric, and by Theorem 20.7 its eigenvalues $\lambda_i\mu_j$ are nonnegative, so $\mathbf{A} \otimes \mathbf{B} \succeq \mathbf{O}$. For any $\mathbf{x}$ put $\mathbf{z} = \mathbf{S}\mathbf{x}$. Then $\mathbf{x}'(\mathbf{A} \odot \mathbf{B})\mathbf{x} = \mathbf{z}'(\mathbf{A} \otimes \mathbf{B})\mathbf{z} \ge 0$, and $\mathbf{A} \odot \mathbf{B}$ is symmetric, so it is nonnegative definite. If $\mathbf{A}$ and $\mathbf{B}$ are positive definite, every $\lambda_i\mu_j > 0$, so $\mathbf{A} \otimes \mathbf{B} \succ \mathbf{O}$. The columns of $\mathbf{S}$ are distinct standard basis vectors, hence independent, so $\mathbf{x} \ne \mathbf{0}$ gives $\mathbf{z} \ne \mathbf{0}$ and the form is positive. $\square$

**Example 20.21 (Two correlation matrices).** Let $\mathbf{R}_\rho$ be the $n \times n$ matrix with entries $\rho^{\lvert i-j\rvert}$, the correlation matrix of an autoregressive series (positive definite for $0 < \rho < 1$). The entries of $\mathbf{R}_{0.8} \odot \mathbf{R}_{0.5}$ are $0.8^d\,0.5^d = 0.4^d$ with $d = \lvert i-j\rvert$, so $\mathbf{R}_{0.8} \odot \mathbf{R}_{0.5} = \mathbf{R}_{0.4}$, again a correlation matrix, as the theorem promises.

**Statistics link: tapering.** A covariance matrix estimated from a short sample can have noisy entries far from the diagonal. A common remedy multiplies the estimate entrywise by a taper matrix $\mathbf{W}$ whose entries decay with $\lvert i-j\rvert$. If $\mathbf{W} \succeq \mathbf{O}$, the Schur product theorem guarantees that $\hat{\boldsymbol{\Sigma}} \odot \mathbf{W}$ is still nonnegative definite, hence still a legitimate covariance matrix. For the same reason, a product of two covariance functions evaluated at the same points is again a covariance function.

---

## 20.8 Python Lab: `np.kron`, vec by Reshaping, and Solving a Grid System Without Forming the Big Matrix

This lab continues the code above, so `vec` and `commutation` are defined. It checks the rules on random matrices, solves the plate problem two ways, and draws the figures.

### 20.8.1 Checking the Rules and the vec Identity

```python
rng = np.random.default_rng(20)
A = rng.normal(size=(3, 3))
B = rng.normal(size=(2, 2))
C = rng.normal(size=(3, 3))
D = rng.normal(size=(2, 2))
K = np.kron(A, B)
print(np.allclose(K @ np.kron(C, D), np.kron(A @ C, B @ D)))
print(np.allclose(K.T, np.kron(A.T, B.T)))
Ki = np.kron(np.linalg.inv(A), np.linalg.inv(B))
print(np.allclose(np.linalg.inv(K), Ki))
print(np.isclose(np.linalg.det(K),
                 np.linalg.det(A) ** 2 * np.linalg.det(B) ** 3))
ev = np.linalg.eigvals(A)[:, None] * np.linalg.eigvals(B)[None, :]
print(np.allclose(np.sort_complex(ev.ravel()),
                  np.sort_complex(np.linalg.eigvals(K))))
A2 = rng.normal(size=(4, 2)) @ rng.normal(size=(2, 5))
B2 = rng.normal(size=(3, 1)) @ rng.normal(size=(1, 3))
print(np.linalg.matrix_rank(np.kron(A2, B2)))

X = rng.normal(size=(3, 4))
A3 = rng.normal(size=(2, 3))
B3 = rng.normal(size=(4, 5))
print(np.allclose(vec(A3 @ X @ B3), np.kron(B3.T, A3) @ vec(X)))
print(np.allclose(commutation(3, 4) @ vec(X), vec(X.T)))
K22 = commutation(2, 2)
Asq, Bsq = A3[:, :2], B3[:2, :2]
print(np.allclose(K22 @ np.kron(Asq, Bsq) @ K22.T, np.kron(Bsq, Asq)))
```

All checks print `True`, and the rank is 2, the product of $2$ and $1$. In the determinant check $\mathbf{A}$ is $3 \times 3$ and $\mathbf{B}$ is $2 \times 2$, so $\det(\mathbf{A})$ is squared and $\det(\mathbf{B})$ is cubed. The last line is Part 4 of Theorem 20.13 for square factors, where the right-hand permutation is the transpose of the left.

The grid refinement of Section 20.5 is checked on the function $1 + 2x + 3y + 4xy$, which linear interpolation in each variable reproduces exactly:

```python
P = np.array([[1, 0, 0], [.5, .5, 0], [0, 1, 0],
              [0, .5, .5], [0, 0, 1]])
x = np.array([0.0, 0.5, 1.0])
fine = np.linspace(0, 1, 5)

def bil(u, w):
    u, w = u[:, None], w[None, :]
    return 1 + 2 * u + 3 * w + 4 * u * w

F = bil(x, x)
print(np.allclose(P @ F @ P.T, bil(fine, fine)))
print(np.allclose(vec(P @ F @ P.T), np.kron(P, P) @ vec(F)))
```

### 20.8.2 The Plate Problem Two Ways

We solve the plate problem with $n = 31$ and source $f(x, y) = 2\pi^2\sin(\pi x)\sin(\pi y)$, whose exact temperature is $\sin(\pi x)\sin(\pi y)$. The direct way forms the $961 \times 961$ matrix. The other way is Theorem 20.16.

```python
n = 31
h = 1.0 / (n + 1)
T = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
g = h * np.arange(1, n + 1)
exact = np.outer(np.sin(np.pi * g), np.sin(np.pi * g))
rhs = h ** 2 * 2 * np.pi ** 2 * exact

big = np.kron(np.eye(n), T) + np.kron(T, np.eye(n))
u_direct = np.linalg.solve(big, vec(rhs)).reshape(n, n, order="F")

lam, V = np.linalg.eigh(T)
Ct = V.T @ rhs @ V
u_grid = V @ (Ct / (lam[:, None] + lam[None, :])) @ V.T

k = np.arange(1, n + 1)
print(np.allclose(lam, 2 - 2 * np.cos(k * np.pi / (n + 1))))
print(np.abs(u_direct - u_grid).max())
print(np.abs(u_grid - exact).max())
print(big.size, T.size)
```

The first line confirms the eigenvalue formula of Theorem 20.18. The second number is the largest difference between the two solutions, about $10^{-14}$, so the methods agree. The third, about $8 \times 10^{-4}$, is the distance from the exact temperature: the discretization error of the five-point scheme, which shrinks like $h^2$ (Exercise 20.C3). The last line compares stored entries, $923{,}521$ for the big matrix against $961$ for $\mathbf{T}$.

### 20.8.3 The Schur Product Theorem

```python
def ar1(rho, size):
    d = np.abs(np.arange(size)[:, None] - np.arange(size)[None, :])
    return rho ** d

print(np.allclose(ar1(0.8, 6) * ar1(0.5, 6), ar1(0.4, 6)))
M1 = rng.normal(size=(6, 3))
M2 = rng.normal(size=(6, 4))
W = (M1 @ M1.T) * (M2 @ M2.T)
print(np.linalg.eigvalsh(W).min() > -1e-12)
print(np.linalg.eigvalsh(ar1(0.4, 6)).min())
```

The first line is Example 20.21. The second multiplies two random nonnegative definite matrices of ranks 3 and 4 entrywise and finds no eigenvalue below zero beyond round-off. The third prints the smallest eigenvalue of $\mathbf{R}_{0.4}$, which is positive.

### 20.8.4 Drawing the Figures

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

os.makedirs("figures/ch20", exist_ok=True)

def show(ax, M, title):
    ax.imshow(M, cmap="RdBu_r", vmin=-12, vmax=12)
    for (i, j), v in np.ndenumerate(M):
        ax.text(j, i, f"{v:g}", ha="center", va="center", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])

Fa = np.array([[2, 0, 1], [0, 1, 0], [3, 0, -1]])
Fb = np.array([[1, 2], [3, 0]])
fig, ax = plt.subplots(1, 3, figsize=(10, 3.6),
                       gridspec_kw={"width_ratios": [3, 2, 6]})
show(ax[0], Fa, "A (3 by 3)")
show(ax[1], Fb, "B (2 by 2)")
show(ax[2], np.kron(Fa, Fb), "A kron B (6 by 6)")
for t in (1.5, 3.5):
    ax[2].axhline(t, color="k", lw=2)
    ax[2].axvline(t, color="k", lw=2)
fig.tight_layout()
fig.savefig("figures/ch20/fig_20_1_kron_pattern.png", dpi=150)
plt.close(fig)

m = 5
Tm = 2 * np.eye(m) - np.eye(m, k=1) - np.eye(m, k=-1)
Bg = np.kron(np.eye(m), Tm) + np.kron(Tm, np.eye(m))
fig, ax = plt.subplots(1, 2, figsize=(10, 4.6))
for i in range(m):
    for j in range(m):
        num = j * m + i + 1
        col = "#ff7f0e" if num in (8, 12, 13, 14, 18) else "#7f7f7f"
        ax[0].scatter(j, -i, s=420, color=col, zorder=3)
        ax[0].text(j, -i, str(num), ha="center", va="center",
                   fontsize=8, zorder=4)
for dj, di in ((1, 0), (-1, 0), (0, 1), (0, -1)):
    ax[0].plot([2, 2 + dj], [-2, -2 - di], color="#ff7f0e", lw=2)
ax[0].set_aspect("equal")
ax[0].axis("off")
ax[0].set_title("Grid points in vec order")
ax[1].spy(Bg, markersize=5, color="#1f77b4")
ax[1].set_title("I kron T + T kron I (25 by 25)")
fig.tight_layout()
fig.savefig("figures/ch20/fig_20_2_grid.png", dpi=150)
plt.close(fig)
```

---

## Exercises

### Math Exercises

#### Warm-Up

**20.1.** For $\mathbf{A} = \begin{bmatrix} 1 & -1 \\ 2 & 0 \end{bmatrix}$ and $\mathbf{B} = \begin{bmatrix} 2 & 1 & 0 \end{bmatrix}$, compute $\mathbf{A} \otimes \mathbf{B}$ and $\mathbf{B} \otimes \mathbf{A}$ and give their sizes.

**20.2.** For $\mathbf{A} = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}$ and $\mathbf{B} = \begin{bmatrix} 2 & 0 \\ 1 & 1 \end{bmatrix}$, compute $(\mathbf{A} \otimes \mathbf{B})^2$ directly and as $\mathbf{A}^2 \otimes \mathbf{B}^2$.

**20.3.** For $\mathbf{A} = \begin{bmatrix} 2 & 0 \\ 1 & 3 \end{bmatrix}$ and $\mathbf{B} = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}$, find the eigenvalues, trace, determinant, and rank of $\mathbf{A} \otimes \mathbf{B}$ from those of the factors.

**20.4.** For $\mathbf{A} = \begin{bmatrix} 1 & 4 \\ 2 & 5 \\ 3 & 6 \end{bmatrix}$ write $\operatorname{vec}(\mathbf{A})$ and $\operatorname{vec}(\mathbf{A}')$, give the position to which each position moves under $\mathbf{K}_{32}$, and say which positions stay fixed.

**20.5.** For $\mathbf{A} = \begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix}$, $\mathbf{X} = \begin{bmatrix} 2 & 1 \\ 0 & 3 \end{bmatrix}$, $\mathbf{B} = \begin{bmatrix} 1 & 2 \\ 0 & 1 \end{bmatrix}$, compute $\mathbf{A}\mathbf{X}\mathbf{B}$ directly and compute $(\mathbf{B}' \otimes \mathbf{A})\operatorname{vec}(\mathbf{X})$.

**20.6.** For $\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$ and $\mathbf{B} = \begin{bmatrix} 1 & -1 \\ -1 & 1 \end{bmatrix}$, compute $\mathbf{A} \odot \mathbf{B}$, find its eigenvalues, and identify it as a principal submatrix of $\mathbf{A} \otimes \mathbf{B}$.

#### Core

**20.7.** In Section 20.1, show that the weights $\mathbf{b} \otimes \mathbf{a}$ are nonnegative and add to 1, and that interpolating the corner values $f_{ab} = 1 + 2a + 3b + 4ab$ reproduces $1 + 2s + 3t + 4st$ exactly.

**20.8.** (a) Show that a Kronecker product of two upper triangular matrices is upper triangular. (b) Show that a Kronecker product of two orthogonal matrices is orthogonal. (c) Show that if $\mathbf{A} \succ \mathbf{O}$ and $\mathbf{B} \succ \mathbf{O}$, then $\mathbf{A} \otimes \mathbf{B} \succ \mathbf{O}$.

**20.9.** Prove $\det(\mathbf{A} \otimes \mathbf{B}) = \det(\mathbf{A})^p\det(\mathbf{B})^n$ without eigenvalues, from $\mathbf{A} \otimes \mathbf{B} = (\mathbf{A} \otimes \mathbf{I}_p)(\mathbf{I}_n \otimes \mathbf{B})$, the product rule for determinants, and the fact that the determinant of a block diagonal matrix is the product of the block determinants. For $\det(\mathbf{A} \otimes \mathbf{I}_p)$, write $\mathbf{I}_p \otimes \mathbf{A}$ as $\mathbf{A} \otimes \mathbf{I}_p$ surrounded by commutation matrices (Theorem 20.13, Part 4).

**20.10.** (a) Prove $\mathbf{K}_{1n} = \mathbf{K}_{n1} = \mathbf{I}_n$. (b) Prove $\operatorname{vec}(\mathbf{A})'\operatorname{vec}(\mathbf{B}) = \operatorname{tr}(\mathbf{A}'\mathbf{B})$ for $m \times n$ matrices. (c) Deduce $\operatorname{tr}(\mathbf{X}'\mathbf{A}\mathbf{X}\mathbf{B}) = \operatorname{vec}(\mathbf{X})'(\mathbf{B}' \otimes \mathbf{A})\operatorname{vec}(\mathbf{X})$ for $\mathbf{X}$ of size $n \times p$, $\mathbf{A}$ of size $n \times n$, $\mathbf{B}$ of size $p \times p$.

**20.11.** By the eigenvalue method of Theorem 20.16, solve $\mathbf{A}\mathbf{X} + \mathbf{X}\mathbf{B} = \mathbf{C}$ for $\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$, $\mathbf{B} = \begin{bmatrix} 1 & 0 \\ 0 & 2 \end{bmatrix}$, $\mathbf{C} = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$, and verify the answer in the equation.

**20.12.** Let $\mathbf{A} = \operatorname{diag}(1, 2)$ and $\mathbf{B} = \operatorname{diag}(-1, 4)$. (a) List the eigenvalues of $\mathbf{I} \otimes \mathbf{A} + \mathbf{B}' \otimes \mathbf{I}$. (b) Explain why $\mathbf{A}\mathbf{X} + \mathbf{X}\mathbf{B} = \mathbf{C}$ lacks a unique solution for some $\mathbf{C}$. (c) For which $\mathbf{C}$ is there a solution, and what is the solution set?

#### Stretch

**20.13.** Let $\mathbf{A}$ be $m \times n$ with independent columns and $\mathbf{B}$ be $p \times q$ with independent rows. Show that the $n \times p$ matrix $\mathbf{X}$ minimizing the sum of squares of all entries of $\mathbf{A}\mathbf{X}\mathbf{B} - \mathbf{C}$ is $\hat{\mathbf{X}} = (\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'\mathbf{C}\mathbf{B}'(\mathbf{B}\mathbf{B}')^{-1}$. (Hint: vec, and the normal equations of Chapter 10.)

**20.14.** Show that $\mathbf{I} \otimes \mathbf{T}_n + \mathbf{T}_n \otimes \mathbf{I}$ and $\mathbf{T}_n$ have the same ratio of largest to smallest eigenvalue, and that this ratio is $\cot^2\bigl(\pi/(2n+2)\bigr)$. For large $n$ it is close to $(2(n+1)/\pi)^2$, using $\tan x \approx x$ for small $x$. Explain why doubling the number of grid points per side multiplies the ratio by about 4.

**20.15.** Let $\mathbf{A} = \sum_k \alpha_k\mathbf{q}_k\mathbf{q}_k'$ and $\mathbf{B} = \sum_l \beta_l\mathbf{r}_l\mathbf{r}_l'$ be spectral decompositions with $\alpha_k, \beta_l \ge 0$. (a) Show that $\mathbf{A} \odot \mathbf{B} = \sum_{k,l}\alpha_k\beta_l(\mathbf{q}_k \odot \mathbf{r}_l)(\mathbf{q}_k \odot \mathbf{r}_l)'$, which proves the Schur product theorem a second way. (b) With $\alpha$ the smallest eigenvalue of $\mathbf{A}$, apply the theorem to $\mathbf{A} - \alpha\mathbf{I}$ and $\mathbf{B}$ to show $\mathbf{x}'(\mathbf{A} \odot \mathbf{B})\mathbf{x} \ge \alpha(\min_i b_{ii})\lVert\mathbf{x}\rVert^2$.

**20.16.** Let $\mathbf{A}$ have all eigenvalues real and positive, and let $\mathbf{C}$ be symmetric. Show that $\mathbf{A}\mathbf{X} + \mathbf{X}\mathbf{A}' = \mathbf{C}$ has a unique solution and that it is symmetric.

### Coding Exercises

**20.C1.** With seed 1, draw random $\mathbf{A}$ ($4 \times 4$) and $\mathbf{B}$ ($3 \times 3$). Verify with `np.allclose` that the eigenvalues of $\mathbf{A} \otimes \mathbf{B}$ are the products $\lambda_i\mu_j$ and those of $\mathbf{I}_3 \otimes \mathbf{A} + \mathbf{B} \otimes \mathbf{I}_4$ are the sums $\lambda_i + \mu_j$.

**20.C2.** With seed 2, simulate $n = 50$ subjects, $p = 3$ predictors (a column of ones and two standard normal columns), and $q = 4$ responses $\mathbf{Y} = \mathbf{X}\mathbf{B}_0 + \mathbf{E}$ with integer $\mathbf{B}_0$ and normal noise. Solve the stacked regression with design `np.kron(np.eye(q), X)` by `np.linalg.lstsq`, solve the $q$ regressions column by column, and print the largest difference.

**20.C3.** For $n = 7, 15, 31, 63$ solve the plate problem of Section 20.8.2 by the eigenvalue method only and print the largest error against $\sin(\pi x)\sin(\pi y)$. Print the ratios of successive errors and say what they suggest about the error as a power of $h$.

---

## What Comes Next

Chapter 21 turns to norms and to the convergence of iterations. When a grid problem has coefficients that vary from point to point, the eigenvalue trick of this chapter fails, and Jacobi, Gauss-Seidel, and conjugate gradient iterations take over; Chapter 21 demonstrates those solvers on the 1D heat matrix and explains how eigenvalues control convergence speed. Chapter 22 steps back to abstract vector spaces and inner products on functions, and Chapter 23 brings the regression and covariance threads together through random vectors.
