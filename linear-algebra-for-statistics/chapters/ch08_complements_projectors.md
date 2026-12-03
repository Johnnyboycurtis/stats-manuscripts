# Chapter 8: Complementary Subspaces and Projectors

Chapter 5 showed how to combine two subspaces by intersecting them and by adding them. This chapter studies the best case: two subspaces that meet only at the origin and together reach every vector. Then each vector splits in exactly one way into a piece from the first subspace and a piece from the second. A score splits into a class average plus a deviation from it. A vector of fitted values splits into an overall level plus group effects. A matrix called a projector carries out any such split.

A projector squeezes space onto one subspace while sliding every vector along another. In Chapter 1 the sliding happened at a right angle. Here the sliding direction is a free choice, so the projection is usually slanted, or oblique. Chapter 9 adds the right angle back and gets the orthogonal projectors of least squares, and working out the general case first shows which properties depend on the right angle.

The chapter also settles a practical question from regression. When a design matrix has a redundant column, the coefficients are not determined by the fitted values, and a constraint such as "the group effects add to zero" restores uniqueness. Section 8.4 shows which constraints work and why. By the end you will be able to decide whether two subspaces are complementary, build the projector that goes with them, and read off what any projector does from its column space and null space.

> **Chapter at a Glance**
>
> - **Sums and the dimension formula (§8.1):** $\dim(\mathcal{S}+\mathcal{T}) = \dim(\mathcal{S}) + \dim(\mathcal{T}) - \dim(\mathcal{S}\cap\mathcal{T})$.
> - **Direct sums and complements (§8.2):** $\mathbb{R}^n = \mathcal{S} \oplus \mathcal{T}$ means every vector splits uniquely into a piece from each. Complements exist, and they are not unique unless the subspace is $\{\mathbf{0}\}$ or all of $\mathbb{R}^n$.
> - **Projectors (§8.3):** A matrix $\mathbf{P}$ with $\mathbf{P}^2 = \mathbf{P}$ is the projection onto $\mathcal{C}(\mathbf{P})$ along $\mathcal{N}(\mathbf{P})$, and every split into complementary subspaces has such a matrix.
> - **Column space and null space (§8.4):** A constraint on the coefficients is a choice of complement of $\mathcal{N}(\mathbf{A})$. For a square matrix, $\mathbb{R}^n = \mathcal{C}(\mathbf{A}) \oplus \mathcal{N}(\mathbf{A})$ exactly when $\operatorname{rank}(\mathbf{A}^2) = \operatorname{rank}(\mathbf{A})$.
> - **Invariant subspaces (§8.5, optional):** Every square matrix splits into an invertible core and a nilpotent part $\mathbf{N}$.
> - **Lab (§8.6):** Build a projector from two bases, test it, and draw an oblique projection.

The chapter builds on the following results, each stated again where it is used. From Chapter 5: subspaces, spans, the column space $\mathcal{C}(\mathbf{A})$ and null space $\mathcal{N}(\mathbf{A})$, and the intersection $\mathcal{S} \cap \mathcal{T}$ and sum $\mathcal{S} + \mathcal{T}$ of subspaces. From Chapter 6: bases, dimension, and the fact that an independent list in a subspace extends to a basis. From Chapter 7: the rank-nullity theorem, the equality of row rank and column rank, and the fact that a square matrix with independent columns is invertible.

---

## 8.1 The Sum of Two Subspaces and the Dimension Formula

Two planes through the origin in $\mathbb{R}^3$ meet in a line, and together they reach all of $\mathbb{R}^3$. The dimensions are $2 + 2 = 3 + 1$: the overlap, a line, has been counted twice. The dimension formula says that this bookkeeping is exact in every dimension.

> **Recall.** For subspaces $\mathcal{S}$ and $\mathcal{T}$ of $\mathbb{R}^n$, the intersection $\mathcal{S}\cap\mathcal{T}$ is the set of vectors lying in both, and the sum $\mathcal{S}+\mathcal{T} = \{\mathbf{s}+\mathbf{t} : \mathbf{s}\in\mathcal{S},\ \mathbf{t}\in\mathcal{T}\}$ is the set of all sums of one vector from each. Both are subspaces. A subspace of dimension $n$ in $\mathbb{R}^n$ is all of $\mathbb{R}^n$.

**Example 8.1 (Two planes in $\mathbb{R}^3$).** Let $\mathcal{S}$ be spanned by $\mathbf{a}_1 = (1, 0, 1)'$ and $\mathbf{a}_2 = (0, 1, 1)'$, and let $\mathcal{T}$ be spanned by $\mathbf{b}_1 = (1, 1, 0)'$ and $\mathbf{b}_2 = (0, 0, 1)'$. A vector in the intersection has the form $c_1\mathbf{a}_1 + c_2\mathbf{a}_2 = d_1\mathbf{b}_1 + d_2\mathbf{b}_2$. Matching entries gives

$$
\begin{bmatrix} c_1 \\ c_2 \\ c_1 + c_2 \end{bmatrix} = \begin{bmatrix} d_1 \\ d_1 \\ d_2 \end{bmatrix}
$$

so $c_1 = c_2 = d_1$ and $d_2 = c_1 + c_2 = 2c_1$. The intersection is the line spanned by $(1, 1, 2)'$, and $\dim(\mathcal{S}\cap\mathcal{T}) = 1$. The sum contains $\mathbf{a}_1$, $\mathbf{a}_2$, and $\mathbf{b}_2$, which are independent (in a zero combination the first two entries force the first two weights to be zero, and then the third weight is zero). So $\mathcal{S}+\mathcal{T} = \mathbb{R}^3$ and $\dim(\mathcal{S}+\mathcal{T}) = 3 = 2 + 2 - 1$.

**Theorem 8.2 (Dimension formula).** For subspaces $\mathcal{S}$ and $\mathcal{T}$ of $\mathbb{R}^n$,

$$
\dim(\mathcal{S}+\mathcal{T}) = \dim(\mathcal{S}) + \dim(\mathcal{T}) - \dim(\mathcal{S}\cap\mathcal{T})
$$

*Proof.* Let $\mathbf{u}_1,\dots,\mathbf{u}_r$ be a basis of $\mathcal{S}\cap\mathcal{T}$. This list is independent and lies in $\mathcal{S}$, so it extends to a basis $\mathbf{u}_1,\dots,\mathbf{u}_r,\mathbf{v}_1,\dots,\mathbf{v}_s$ of $\mathcal{S}$. In the same way it extends to a basis $\mathbf{u}_1,\dots,\mathbf{u}_r,\mathbf{w}_1,\dots,\mathbf{w}_t$ of $\mathcal{T}$. We show that the combined list $\mathbf{u}_1,\dots,\mathbf{u}_r,\mathbf{v}_1,\dots,\mathbf{v}_s,\mathbf{w}_1,\dots,\mathbf{w}_t$ is a basis of $\mathcal{S}+\mathcal{T}$.

It spans: a vector $\mathbf{s}+\mathbf{t}$ of the sum expands $\mathbf{s}$ in the basis of $\mathcal{S}$ and $\mathbf{t}$ in the basis of $\mathcal{T}$, and both expansions use vectors of the combined list.

It is independent. Suppose

$$
\sum_i a_i\mathbf{u}_i + \sum_j b_j\mathbf{v}_j + \sum_k c_k\mathbf{w}_k = \mathbf{0}
$$

Then $\sum_k c_k\mathbf{w}_k = -\sum_i a_i\mathbf{u}_i - \sum_j b_j\mathbf{v}_j$. The left side lies in $\mathcal{T}$ and the right side lies in $\mathcal{S}$, so this vector lies in $\mathcal{S}\cap\mathcal{T}$ and equals $\sum_i d_i\mathbf{u}_i$ for some weights $d_i$. Then $\sum_k c_k\mathbf{w}_k - \sum_i d_i\mathbf{u}_i = \mathbf{0}$, which is a combination of the basis of $\mathcal{T}$, so every $c_k = 0$ and every $d_i = 0$. The original equation becomes $\sum_i a_i\mathbf{u}_i + \sum_j b_j\mathbf{v}_j = \mathbf{0}$, a combination of the basis of $\mathcal{S}$, so every $a_i = 0$ and every $b_j = 0$.

Counting, $\dim(\mathcal{S}+\mathcal{T}) = r + s + t = (r+s) + (r+t) - r$.

$\square$

Two consequences follow at once. First, $\dim(\mathcal{S}+\mathcal{T}) \le \dim(\mathcal{S}) + \dim(\mathcal{T})$, with equality exactly when $\mathcal{S}\cap\mathcal{T} = \{\mathbf{0}\}$. Second, the formula gives a rank formula for side-by-side matrices. If $\mathbf{A}$ and $\mathbf{B}$ have $m$ rows, then $\mathcal{C}([\mathbf{A}\ \mathbf{B}]) = \mathcal{C}(\mathbf{A}) + \mathcal{C}(\mathbf{B})$, because a combination of all the columns is a combination of the columns of $\mathbf{A}$ plus a combination of the columns of $\mathbf{B}$. So

$$
\operatorname{rank}([\mathbf{A}\ \mathbf{B}]) = \operatorname{rank}(\mathbf{A}) + \operatorname{rank}(\mathbf{B}) - \dim\bigl(\mathcal{C}(\mathbf{A}) \cap \mathcal{C}(\mathbf{B})\bigr)
$$

In regression terms, adding a predictor $\mathbf{z}$ to a design matrix $\mathbf{X}$ replaces $\mathcal{C}(\mathbf{X})$ by $\mathcal{C}(\mathbf{X}) + \operatorname{span}\{\mathbf{z}\}$. The new space has one more dimension when $\mathbf{z}$ lies outside $\mathcal{C}(\mathbf{X})$ and the same dimension when it lies inside.

The code below checks Example 8.1. It also builds two helpers that the rest of the chapter reuses, returning bases of $\mathcal{N}(\mathbf{M})$ and $\mathcal{C}(\mathbf{M})$ by way of the singular value decomposition. Chapter 18 explains that decomposition, and for now the helpers are routines that return bases.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)


def rank(M):
    return np.linalg.matrix_rank(M)


def null_space(M):
    """Basis of N(M) from the SVD (Chapter 18 explains the SVD)."""
    r = rank(M)
    return np.linalg.svd(M)[2][r:].T


def col_space(M):
    """Basis of C(M) from the SVD."""
    r = rank(M)
    return np.linalg.svd(M)[0][:, :r]


A = np.array([[1, 0], [0, 1], [1, 1]], dtype=float)
B = np.array([[1, 0], [1, 0], [0, 1]], dtype=float)
dim_S, dim_T = rank(A), rank(B)
dim_sum = rank(np.hstack([A, B]))
print(dim_S, dim_T, dim_sum)
print(dim_S + dim_T - dim_sum)

z = np.array([1.0, 1.0, 2.0])
print(rank(np.column_stack([A, z])), rank(np.column_stack([B, z])))

# the intersection: solve A c = B d, that is [A  -B] (c, d)' = 0
N_AB = null_space(np.hstack([A, -B]))
w = A @ N_AB[:2, 0]
print(N_AB.shape[1], w / w[0])
```

The dimensions are $2, 2, 3$ and the overlap is $2 + 2 - 3 = 1$. Appending $\mathbf{z} = (1, 1, 2)'$ to either set of columns leaves the rank at 2, so $\mathbf{z}$ lies in both planes. The last lines solve $\mathbf{A}\mathbf{c} = \mathbf{B}\mathbf{d}$ as a null space problem and recover a multiple of $(1, 1, 2)'$.

---

## 8.2 Direct Sums and Complements

When the overlap of two subspaces is as small as possible, every vector in the sum has a unique address.

**Definition 8.3 (Direct sum and complement).** Let $\mathcal{S}$ and $\mathcal{T}$ be subspaces of $\mathbb{R}^n$. The sum $\mathcal{S}+\mathcal{T}$ is a *direct sum*, written $\mathcal{S}\oplus\mathcal{T}$, when $\mathcal{S}\cap\mathcal{T} = \{\mathbf{0}\}$. If moreover $\mathcal{S}\oplus\mathcal{T} = \mathbb{R}^n$, then $\mathcal{S}$ and $\mathcal{T}$ are *complementary*, and each is a *complement* of the other.

**Theorem 8.4 (Unique splitting).** For subspaces $\mathcal{S}$ and $\mathcal{T}$ of $\mathbb{R}^n$, the following statements are equivalent.

1. $\mathcal{S}\cap\mathcal{T} = \{\mathbf{0}\}$.
2. Every $\mathbf{x}$ in $\mathcal{S}+\mathcal{T}$ can be written as $\mathbf{x} = \mathbf{s}+\mathbf{t}$ with $\mathbf{s}\in\mathcal{S}$ and $\mathbf{t}\in\mathcal{T}$ in exactly one way.
3. $\dim(\mathcal{S}+\mathcal{T}) = \dim(\mathcal{S}) + \dim(\mathcal{T})$.
4. Combining a basis of $\mathcal{S}$ with a basis of $\mathcal{T}$ gives a basis of $\mathcal{S}+\mathcal{T}$.

*Proof.* (1) and (3) are equivalent by Theorem 8.2, since $\dim(\mathcal{S}\cap\mathcal{T}) = 0$ exactly when $\mathcal{S}\cap\mathcal{T} = \{\mathbf{0}\}$.

(1) implies (2). A vector of the sum has at least one splitting by definition. If $\mathbf{s}+\mathbf{t} = \mathbf{s}'+\mathbf{t}'$, then $\mathbf{s}-\mathbf{s}' = \mathbf{t}'-\mathbf{t}$. The left side lies in $\mathcal{S}$ and the right side in $\mathcal{T}$, so both equal $\mathbf{0}$ by (1), and the two splittings agree.

(2) implies (1). If $\mathbf{z}\in\mathcal{S}\cap\mathcal{T}$, then $\mathbf{z} = \mathbf{z}+\mathbf{0}$ and $\mathbf{z} = \mathbf{0}+\mathbf{z}$ are two splittings of $\mathbf{z}$, with the first piece in $\mathcal{S}$ and the second in $\mathcal{T}$ both times. By uniqueness they coincide, so $\mathbf{z} = \mathbf{0}$.

(3) and (4) are equivalent. The combined list spans $\mathcal{S}+\mathcal{T}$ and has $\dim(\mathcal{S})+\dim(\mathcal{T})$ vectors. A spanning list whose length equals the dimension is a basis (Chapter 6), and a basis has length $\dim(\mathcal{S}+\mathcal{T})$.

$\square$

**Example 8.5 (An average part and a deviation part).** In $\mathbb{R}^n$, let $\mathcal{S} = \mathcal{C}(\mathbf{1})$ be the line of constant vectors and let $\mathcal{T} = \mathcal{N}(\mathbf{1}')$ be the set of vectors whose entries sum to zero. A constant vector $c\mathbf{1}$ with entries summing to zero has $nc = 0$, so $c = 0$ and the intersection is $\{\mathbf{0}\}$. The row $\mathbf{1}'$ has rank 1, so by rank-nullity $\dim(\mathcal{T}) = n - 1$. Then $\dim(\mathcal{S}) + \dim(\mathcal{T}) = n$, so by Theorem 8.4 the sum has dimension $n$ and equals $\mathbb{R}^n$. The two subspaces are complementary.

Theorem 8.4 says that every $\mathbf{y}\in\mathbb{R}^n$ splits in exactly one way into a constant vector and a zero-sum vector, and Chapter 1 found the split: $\mathbf{y} = \bar{y}\mathbf{1} + (\mathbf{y}-\bar{y}\mathbf{1})$. For the five exam scores $\mathbf{y} = (60, 55, 72, 66, 87)'$,

$$
\begin{bmatrix} 60 \\ 55 \\ 72 \\ 66 \\ 87 \end{bmatrix}
= 68\begin{bmatrix} 1 \\ 1 \\ 1 \\ 1 \\ 1 \end{bmatrix}
+ \begin{bmatrix} -8 \\ -13 \\ 4 \\ -2 \\ 19 \end{bmatrix}
$$

The first piece is the class average and the second is the vector of deviations.

The same constant line has other complements, and each one gives a different split.

**Example 8.6 (A second complement: the baseline).** Let $\tilde{\mathcal{T}}$ be the set of vectors in $\mathbb{R}^n$ whose first entry is zero. A constant vector with first entry zero is the zero vector, so $\mathcal{C}(\mathbf{1})\cap\tilde{\mathcal{T}} = \{\mathbf{0}\}$, and $\dim(\tilde{\mathcal{T}}) = n-1$ (it is spanned by $\mathbf{e}_2,\dots,\mathbf{e}_n$). So $\tilde{\mathcal{T}}$ is also a complement of $\mathcal{C}(\mathbf{1})$. Its split of $\mathbf{y}$ is $\mathbf{y} = y_1\mathbf{1} + (\mathbf{y}-y_1\mathbf{1})$: the constant piece is the first student's score, and the other piece measures everyone against that student. For the five scores,

$$
\begin{bmatrix} 60 \\ 55 \\ 72 \\ 66 \\ 87 \end{bmatrix}
= 60\begin{bmatrix} 1 \\ 1 \\ 1 \\ 1 \\ 1 \end{bmatrix}
+ \begin{bmatrix} 0 \\ -5 \\ 12 \\ 6 \\ 27 \end{bmatrix}
$$

The "constant part" of $\mathbf{y}$ is $68\,\mathbf{1}$ or $60\,\mathbf{1}$ depending on the complement, so "the part of $\mathbf{y}$ in $\mathcal{S}$" has no meaning until the complement is chosen. Chapter 9 explains why the zero-sum complement is special: it is the one at right angles to $\mathcal{C}(\mathbf{1})$.

```python
y = np.array([60.0, 55, 72, 66, 87])
one = np.ones(5)
avg = y.mean() * one
print(avg, y - avg, (y - avg).sum())
base = y[0] * one
print(base, y - base, (y - base)[0])
```

Both splits reassemble $\mathbf{y}$.

Complements always exist, and they have a fixed size.

**Theorem 8.7 (Existence and size of complements).** Every subspace $\mathcal{S}$ of $\mathbb{R}^n$ has a complement. Every complement of $\mathcal{S}$ has dimension $n - \dim(\mathcal{S})$. If $\mathcal{S}$ is neither $\{\mathbf{0}\}$ nor $\mathbb{R}^n$, it has more than one complement.

*Proof.* Let $\mathbf{s}_1,\dots,\mathbf{s}_k$ be a basis of $\mathcal{S}$. Extend it to a basis $\mathbf{s}_1,\dots,\mathbf{s}_k,\mathbf{t}_1,\dots,\mathbf{t}_{n-k}$ of $\mathbb{R}^n$ and let $\mathcal{T} = \operatorname{span}\{\mathbf{t}_1,\dots,\mathbf{t}_{n-k}\}$. A vector in $\mathcal{S}\cap\mathcal{T}$ is a combination of the $\mathbf{s}_i$ and also of the $\mathbf{t}_j$, and subtracting the two expressions gives a combination of the whole basis equal to $\mathbf{0}$, so all the weights are zero and the vector is $\mathbf{0}$. Hence the sum is direct, and $\dim(\mathcal{S}+\mathcal{T}) = k + (n-k) = n$, so $\mathcal{S}\oplus\mathcal{T} = \mathbb{R}^n$.

Any complement has dimension $n - \dim(\mathcal{S})$ by Theorem 8.4(3). For the last claim, suppose $1 \le k \le n-1$ and replace $\mathbf{t}_1$ by $\mathbf{t}_1 + \mathbf{s}_1$. The new list is still a basis of $\mathbb{R}^n$ (subtract $\mathbf{s}_1$ from the new vector to recover $\mathbf{t}_1$), so the span of its last $n-k$ vectors is another complement. It differs from $\mathcal{T}$: if $\mathbf{t}_1+\mathbf{s}_1$ were in $\mathcal{T}$, then $\mathbf{s}_1$ would be in $\mathcal{S}\cap\mathcal{T} = \{\mathbf{0}\}$, which is false.

$\square$

Later chapters split a space into more than two pieces, so we need the definition for several subspaces.

**Definition 8.8 (Direct sum of several subspaces).** The sum $\mathcal{S}_1+\dots+\mathcal{S}_k$ of subspaces of $\mathbb{R}^n$ is a *direct sum*, written $\mathcal{S}_1\oplus\dots\oplus\mathcal{S}_k$, when $\mathbf{s}_1+\dots+\mathbf{s}_k = \mathbf{0}$ with each $\mathbf{s}_i\in\mathcal{S}_i$ forces every $\mathbf{s}_i = \mathbf{0}$.

For $k=2$ this says $\mathcal{S}\cap\mathcal{T}=\{\mathbf{0}\}$: if $\mathbf{s}+\mathbf{t} = \mathbf{0}$ then $\mathbf{s} = -\mathbf{t}$ lies in both. The proof of Theorem 8.4 carries over. Two splittings of one vector differ by a splitting of $\mathbf{0}$, and combining bases of the $\mathcal{S}_i$ gives an independent list, because grouping the terms of a zero combination by subspace gives a zero sum of vectors $\mathbf{s}_i$. Hence the dimensions add. Exercise 8.16 shows that it is not enough for each pair to meet only at $\mathbf{0}$.

---

## 8.3 Projectors: Idempotent Matrices That Project Onto One Subspace Along Another

Take complementary subspaces $\mathcal{S}$ and $\mathcal{T}$ of $\mathbb{R}^n$. Each $\mathbf{x}$ splits uniquely as $\mathbf{x} = \mathbf{s}+\mathbf{t}$. The map that sends $\mathbf{x}$ to its $\mathcal{S}$-piece $\mathbf{s}$ is called the *projection onto $\mathcal{S}$ along $\mathcal{T}$*: it slides $\mathbf{x}$ in a direction parallel to $\mathcal{T}$ until it lands in $\mathcal{S}$. Figure 8.1 shows two such maps in the plane, with the same $\mathcal{S}$ and two choices of $\mathcal{T}$. In the left panel the sliding direction is at a right angle to $\mathcal{S}$, as in Chapter 1. In the right panel it is slanted, so the shadow of $\mathbf{x}$ lands in a different place.

![Figure 8.1. The same vector $\mathbf{x} = (3, 2)'$ and the same line $\mathcal{S}$ (the horizontal axis), projected along two different lines $\mathcal{T}$. Left: $\mathcal{T}$ is the vertical axis, and $\mathbf{p} = (3, 0)'$. Right: $\mathcal{T}$ is the line through $(1, 1)'$, and $\mathbf{p} = (1, 0)'$. In both panels $\mathbf{x} = \mathbf{p} + \mathbf{r}$ with $\mathbf{p}$ in $\mathcal{S}$ and $\mathbf{r}$ in $\mathcal{T}$, and the dashed sides complete a parallelogram.](../figures/ch08/fig_8_1_oblique.png)

Is this map a matrix? Do it by hand in the right panel. Write $\mathbf{x} = (x_1, x_2)'$ as $c_1(1, 0)' + c_2(1, 1)'$. The second entry gives $c_2 = x_2$ and the first gives $c_1 = x_1 - x_2$, so the $\mathcal{S}$-piece is $(x_1 - x_2, 0)'$. This is $\mathbf{P}\mathbf{x}$ for $\mathbf{P} = \begin{bmatrix} 1 & -1 \\ 0 & 0 \end{bmatrix}$, so the map is multiplication by a matrix. The matrix is not symmetric, and applying it twice changes nothing, since a vector that has landed in $\mathcal{S}$ stays there.

**Definition 8.9 (Projector).** A square matrix $\mathbf{P}$ is a *projector* when $\mathbf{P}^2 = \mathbf{P}$. Such a matrix is also called *idempotent*.

The next theorem says that this one equation captures the whole picture. Its matrix $\mathbf{S}$ is a similarity matrix in the sense of Section 6.4.

**Theorem 8.10 (Projectors and complementary subspaces).** Let $\mathbb{R}^n = \mathcal{S}\oplus\mathcal{T}$ with $\dim(\mathcal{S}) = k$. Let $\mathbf{S}_1$ be $n \times k$ and $\mathbf{S}_2$ be $n\times(n-k)$, with bases of $\mathcal{S}$ and $\mathcal{T}$ as their columns, and put $\mathbf{S} = [\mathbf{S}_1\ \mathbf{S}_2]$. Then:

1. $\mathbf{S}$ is invertible. Partition its inverse by rows as $\mathbf{S}^{-1} = \begin{bmatrix} \mathbf{R}_1 \\ \mathbf{R}_2 \end{bmatrix}$ with $\mathbf{R}_1$ of size $k\times n$. Then $\mathbf{P} = \mathbf{S}_1\mathbf{R}_1$ satisfies $\mathbf{P}\mathbf{x} = \mathbf{s}$ for every $\mathbf{x} = \mathbf{s}+\mathbf{t}$, and it is the only matrix that does.
2. $\mathbf{P}^2 = \mathbf{P}$, $\mathcal{C}(\mathbf{P}) = \mathcal{S}$, and $\mathcal{N}(\mathbf{P}) = \mathcal{T}$. We call $\mathbf{P}$ the *projector onto $\mathcal{S}$ along $\mathcal{T}$*.
3. $\mathbf{I}-\mathbf{P} = \mathbf{S}_2\mathbf{R}_2$ is the projector onto $\mathcal{T}$ along $\mathcal{S}$.
4. $\operatorname{tr}(\mathbf{P}) = \operatorname{rank}(\mathbf{P}) = k$.

Conversely, if $\mathbf{P}$ is any square matrix with $\mathbf{P}^2 = \mathbf{P}$, then $\mathbb{R}^n = \mathcal{C}(\mathbf{P})\oplus\mathcal{N}(\mathbf{P})$, and $\mathbf{P}$ is the projector onto $\mathcal{C}(\mathbf{P})$ along $\mathcal{N}(\mathbf{P})$.

*Proof.* The columns of $\mathbf{S}$ form a basis of $\mathbb{R}^n$ by Theorem 8.4(4), so $\mathbf{S}$ is a square matrix with independent columns and is invertible. From $\mathbf{S}^{-1}\mathbf{S} = \mathbf{I}$ and the row partition,

$$
\begin{bmatrix} \mathbf{R}_1\mathbf{S}_1 & \mathbf{R}_1\mathbf{S}_2 \\ \mathbf{R}_2\mathbf{S}_1 & \mathbf{R}_2\mathbf{S}_2 \end{bmatrix} = \begin{bmatrix} \mathbf{I}_k & \mathbf{O} \\ \mathbf{O} & \mathbf{I}_{n-k} \end{bmatrix}
$$

and from $\mathbf{S}\mathbf{S}^{-1} = \mathbf{I}$ we get $\mathbf{S}_1\mathbf{R}_1 + \mathbf{S}_2\mathbf{R}_2 = \mathbf{I}$.

(1) The identity $\mathbf{x} = \mathbf{S}_1\mathbf{R}_1\mathbf{x} + \mathbf{S}_2\mathbf{R}_2\mathbf{x}$ splits $\mathbf{x}$ into a vector in $\mathcal{C}(\mathbf{S}_1) = \mathcal{S}$ and a vector in $\mathcal{C}(\mathbf{S}_2) = \mathcal{T}$. By the uniqueness in Theorem 8.4, the first piece is $\mathbf{s}$, so $\mathbf{P}\mathbf{x} = \mathbf{s}$. A matrix is determined by its action on every vector (its columns are $\mathbf{P}\mathbf{e}_j$), so $\mathbf{P}$ is the only matrix with this action.

(2) By the block identity, $\mathbf{P}^2 = \mathbf{S}_1(\mathbf{R}_1\mathbf{S}_1)\mathbf{R}_1 = \mathbf{S}_1\mathbf{I}_k\mathbf{R}_1 = \mathbf{P}$. Every $\mathbf{P}\mathbf{x}$ lies in $\mathcal{S}$, and every $\mathbf{s}\in\mathcal{S}$ has the splitting $\mathbf{s}+\mathbf{0}$, so $\mathbf{P}\mathbf{s} = \mathbf{s}$. Thus $\mathcal{C}(\mathbf{P}) = \mathcal{S}$. And $\mathbf{P}\mathbf{x} = \mathbf{0}$ exactly when $\mathbf{s} = \mathbf{0}$, which means $\mathbf{x} = \mathbf{t}\in\mathcal{T}$. Thus $\mathcal{N}(\mathbf{P}) = \mathcal{T}$.

(3) The identity gives $\mathbf{I}-\mathbf{P} = \mathbf{S}_2\mathbf{R}_2$, and $(\mathbf{I}-\mathbf{P})\mathbf{x} = \mathbf{t}$. This is (1) and (2) with the roles of $\mathcal{S}$ and $\mathcal{T}$ exchanged.

(4) By the cyclic property of the trace (which holds for any two matrices whose products in both orders are defined), $\operatorname{tr}(\mathbf{S}_1\mathbf{R}_1) = \operatorname{tr}(\mathbf{R}_1\mathbf{S}_1) = \operatorname{tr}(\mathbf{I}_k) = k$. The rank is $\dim\mathcal{C}(\mathbf{P}) = \dim(\mathcal{S}) = k$.

For the converse, suppose $\mathbf{P}^2 = \mathbf{P}$. Every $\mathbf{x}$ satisfies $\mathbf{x} = \mathbf{P}\mathbf{x} + (\mathbf{x}-\mathbf{P}\mathbf{x})$, where $\mathbf{P}\mathbf{x}\in\mathcal{C}(\mathbf{P})$ and $\mathbf{P}(\mathbf{x}-\mathbf{P}\mathbf{x}) = \mathbf{P}\mathbf{x}-\mathbf{P}^2\mathbf{x} = \mathbf{0}$. Hence $\mathbb{R}^n = \mathcal{C}(\mathbf{P})+\mathcal{N}(\mathbf{P})$. If $\mathbf{z} = \mathbf{P}\mathbf{w}$ also lies in $\mathcal{N}(\mathbf{P})$, then $\mathbf{0} = \mathbf{P}\mathbf{z} = \mathbf{P}^2\mathbf{w} = \mathbf{P}\mathbf{w} = \mathbf{z}$, so the sum is direct. The first piece of the splitting above is $\mathbf{P}\mathbf{x}$, so by part (1) $\mathbf{P}$ is the projector onto $\mathcal{C}(\mathbf{P})$ along $\mathcal{N}(\mathbf{P})$.

$\square$

For a projector the rank equals the trace, which Chapter 10 uses to count the degrees of freedom of a fit.

**Example 8.11.** In the right panel of Figure 8.1, $\mathbf{S}_1 = (1, 0)'$ and $\mathbf{S}_2 = (1, 1)'$, so

$$
\mathbf{S} = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix},\qquad
\mathbf{S}^{-1} = \begin{bmatrix} 1 & -1 \\ 0 & 1 \end{bmatrix},\qquad
\mathbf{R}_1 = \begin{bmatrix} 1 & -1 \end{bmatrix},\qquad
\mathbf{R}_2 = \begin{bmatrix} 0 & 1 \end{bmatrix}
$$

and

$$
\mathbf{P} = \mathbf{S}_1\mathbf{R}_1 = \begin{bmatrix} 1 & -1 \\ 0 & 0 \end{bmatrix},\qquad
\mathbf{I}-\mathbf{P} = \mathbf{S}_2\mathbf{R}_2 = \begin{bmatrix} 0 & 1 \\ 0 & 1 \end{bmatrix}
$$

The two add to $\mathbf{I}$, and multiplying out gives $\mathbf{P}^2 = \mathbf{P}$. The column space of $\mathbf{P}$ is the line through $\mathbf{e}_1$, and $\mathbf{P}\mathbf{x} = \mathbf{0}$ when $x_1 = x_2$, so the null space is the line through $(1, 1)'$. For $\mathbf{x} = (3, 2)'$ we get $\mathbf{P}\mathbf{x} = (1, 0)'$ and $(\mathbf{I}-\mathbf{P})\mathbf{x} = (2, 2)'$, which add to $\mathbf{x}$. The trace of $\mathbf{P}$ is 1, its rank. The matrix $\mathbf{P}$ is not symmetric. The projector onto the same line along the vertical axis is $\operatorname{diag}(1, 0)$, which is symmetric, and Chapter 9 shows that symmetric projectors are the orthogonal ones. Oblique projectors can also lengthen a vector, which an orthogonal projector never does (Exercise 8.C2).

Projectors of rank 1 have a formula. It extends the projection onto a line from Chapter 1.

**Theorem 8.12 (Rank-one projectors).** Let $\mathbf{u}$ and $\mathbf{v}$ be vectors in $\mathbb{R}^n$ with $\mathbf{v}'\mathbf{u}\ne 0$. Then

$$
\mathbf{P} = \frac{\mathbf{u}\mathbf{v}'}{\mathbf{v}'\mathbf{u}}
$$

is the projector onto $\operatorname{span}\{\mathbf{u}\}$ along $\mathcal{N}(\mathbf{v}')$.

*Proof.* We have $\mathbf{P}^2 = \mathbf{u}(\mathbf{v}'\mathbf{u})\mathbf{v}'/(\mathbf{v}'\mathbf{u})^2 = \mathbf{P}$. Every $\mathbf{P}\mathbf{x} = \mathbf{u}\,(\mathbf{v}'\mathbf{x}/\mathbf{v}'\mathbf{u})$ is a multiple of $\mathbf{u}$, and $\mathbf{P}\mathbf{u} = \mathbf{u}$, so $\mathcal{C}(\mathbf{P}) = \operatorname{span}\{\mathbf{u}\}$. Since $\mathbf{u}\ne\mathbf{0}$, we have $\mathbf{P}\mathbf{x} = \mathbf{0}$ exactly when $\mathbf{v}'\mathbf{x} = 0$, so $\mathcal{N}(\mathbf{P}) = \mathcal{N}(\mathbf{v}')$. Theorem 8.10 now identifies $\mathbf{P}$.

$\square$

In Example 8.11, $\mathbf{u} = (1, 0)'$ and $\mathbf{v} = (1, -1)'$, so $\mathbf{v}'\mathbf{u} = 1$ and $\mathbf{u}\mathbf{v}' = \mathbf{P}$. Choosing $\mathbf{v} = \mathbf{u}$ gives $\mathbf{u}\mathbf{u}'/\mathbf{u}'\mathbf{u}$, the matrix form of the projection onto a line in Theorem 1.19. The vector $\mathbf{v}$ sets the sliding direction.

**Example 8.13 (The mean and the baseline as projectors).** Take $\mathbf{u} = \mathbf{1}$ in $\mathbb{R}^5$. With $\mathbf{v} = \mathbf{1}$, the projector is $\mathbf{P}_{\text{mean}} = \tfrac{1}{5}\mathbf{1}\mathbf{1}'$. It sends $\mathbf{y}$ to $\bar{y}\mathbf{1}$ and slides along $\mathcal{N}(\mathbf{1}')$, the split of Example 8.5. With $\mathbf{v} = \mathbf{e}_1$ we have $\mathbf{v}'\mathbf{u} = 1$, and the projector is $\mathbf{P}_{\text{base}} = \mathbf{1}\mathbf{e}_1'$, the matrix whose first column is $\mathbf{1}$ and whose other columns are zero. It sends $\mathbf{y}$ to $y_1\mathbf{1}$ and slides along $\mathcal{N}(\mathbf{e}_1')$, the split of Example 8.6. The deviation parts are $(\mathbf{I}-\mathbf{P}_{\text{mean}})\mathbf{y}$ and $(\mathbf{I}-\mathbf{P}_{\text{base}})\mathbf{y}$, as in Theorem 8.10(3).

The code builds a projector from two bases as in Theorem 8.10: it solves $\mathbf{S}\mathbf{X} = \mathbf{I}$ for $\mathbf{S}^{-1}$, takes the first $k$ rows as $\mathbf{R}_1$, and multiplies by $\mathbf{S}_1$.

```python
def projector(S1, S2):
    """Projector onto C(S1) along C(S2); [S1 S2] must be invertible."""
    n, k = S1.shape
    S = np.hstack([S1, S2])
    R1 = np.linalg.solve(S, np.eye(n))[:k]
    return S1 @ R1


S1 = np.array([[1.0], [0.0]])
S2 = np.array([[1.0], [1.0]])
P = projector(S1, S2)
print(P)
print(np.allclose(P @ P, P), P @ np.array([3.0, 2.0]))
print(np.trace(P), rank(P))

one_col = np.ones((5, 1))
e1_col = np.eye(5)[:, :1]
P_mean = projector(one_col, null_space(one_col.T))
P_base = projector(one_col, np.eye(5)[:, 1:])
print(np.allclose(P_mean, one_col @ one_col.T / 5))
print(np.allclose(P_base, one_col @ e1_col.T))
print(np.allclose(P_mean, P_mean.T), np.allclose(P_base, P_base.T))
print(P_mean @ y, P_base @ y)
```

The first block reproduces Example 8.11, with trace and rank both equal to 1. The second builds $\mathbf{P}_{\text{mean}}$ and $\mathbf{P}_{\text{base}}$ from bases and confirms the formulas of Theorem 8.12. Only the first is symmetric, and applied to the scores they give $68\,\mathbf{1}$ and $60\,\mathbf{1}$.

---

## 8.4 The Column Space and Null Space Decomposition

A matrix $\mathbf{A}$ loses information on its null space: two vectors that differ by a null space vector have the same image. This section asks how to arrange the domain so that nothing is lost, and when the column space and the null space are themselves complementary.

### 8.4.1 Splitting the Domain: Constraints as Complements

**Example 8.14 (An overall mean plus group effects).** A made-up class of nine students sits in three tutoring sections of three. The scores are $(70, 74, 78)'$ in section 1, $(60, 64, 68)'$ in section 2, and $(84, 87, 90)'$ in section 3, so the section means are 74, 64, and 87, and the overall mean is 75. We describe the section means by an overall level $\mu$ plus an effect $\alpha_j$ for section $j$. With $\boldsymbol{\theta} = (\mu, \alpha_1, \alpha_2, \alpha_3)'$, the vector of nine section means (the fitted values of Chapter 10) is $\mathbf{X}\boldsymbol{\theta}$, where the $9\times 4$ design matrix $\mathbf{X}$ has rows $(1, 1, 0, 0)$ for students 1 to 3, $(1, 0, 1, 0)$ for students 4 to 6, and $(1, 0, 0, 1)$ for students 7 to 9.

The last three columns add to the first, so $\mathbf{X}$ has rank 3 and, by rank-nullity, a null space of dimension 1. The vector $\mathbf{z} = (1, -1, -1, -1)'$ satisfies $\mathbf{X}\mathbf{z} = \mathbf{0}$, so $\mathcal{N}(\mathbf{X}) = \operatorname{span}\{\mathbf{z}\}$. In words: raise $\mu$ by 1 and lower every $\alpha_j$ by 1, and every fitted value stays put. Three parameter vectors with the same fitted values are

$$
\begin{bmatrix} 75 \\ -1 \\ -11 \\ 12 \end{bmatrix},\qquad
\begin{bmatrix} 74 \\ 0 \\ -10 \\ 13 \end{bmatrix},\qquad
\begin{bmatrix} 0 \\ 74 \\ 64 \\ 87 \end{bmatrix}
$$

and each gives the section means $74$, $64$, $87$. Their differences are multiples of $\mathbf{z}$. The first has $\mu$ equal to the overall mean and effects that add to zero. The second takes section 1 as a baseline. The third has no overall level. The fitted values cannot tell them apart, so reporting "the" coefficients needs one more rule. Any such rule picks one parameter vector from each family $\boldsymbol{\theta} + \mathcal{N}(\mathbf{X})$, and that is exactly a complement of $\mathcal{N}(\mathbf{X})$.

**Theorem 8.15 (Unique representatives).** Let $\mathbf{A}$ be an $m\times n$ matrix and let $\mathcal{T}$ be a complement of $\mathcal{N}(\mathbf{A})$ in $\mathbb{R}^n$. Then every $\mathbf{x}\in\mathbb{R}^n$ splits uniquely as $\mathbf{x} = \mathbf{w}+\mathbf{t}$ with $\mathbf{w}\in\mathcal{N}(\mathbf{A})$ and $\mathbf{t}\in\mathcal{T}$, and $\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{t}$. Moreover, every $\mathbf{b}\in\mathcal{C}(\mathbf{A})$ equals $\mathbf{A}\mathbf{t}$ for exactly one $\mathbf{t}\in\mathcal{T}$.

*Proof.* The splitting is Theorem 8.4, and $\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{w}+\mathbf{A}\mathbf{t} = \mathbf{A}\mathbf{t}$. If $\mathbf{b} = \mathbf{A}\mathbf{x}$, then $\mathbf{b} = \mathbf{A}\mathbf{t}$ for the $\mathcal{T}$-piece $\mathbf{t}$ of $\mathbf{x}$, so a $\mathbf{t}$ exists. If $\mathbf{A}\mathbf{t} = \mathbf{A}\mathbf{t}'$ with both in $\mathcal{T}$, then $\mathbf{t}-\mathbf{t}'\in\mathcal{N}(\mathbf{A})\cap\mathcal{T} = \{\mathbf{0}\}$, so $\mathbf{t} = \mathbf{t}'$.

$\square$

So $\mathbf{A}$ matches $\mathcal{T}$ one to one with $\mathcal{C}(\mathbf{A})$. A single linear constraint $\mathbf{c}'\boldsymbol{\theta} = 0$ selects the subspace $\mathcal{N}(\mathbf{c}')$. When does it work?

**Theorem 8.16 (One constraint).** Let $\mathcal{N}(\mathbf{A}) = \operatorname{span}\{\mathbf{z}\}$ with $\mathbf{z}\ne\mathbf{0}$, and let $\mathbf{c}\ne\mathbf{0}$ be a vector in $\mathbb{R}^n$. Then $\mathcal{N}(\mathbf{c}')$ is a complement of $\mathcal{N}(\mathbf{A})$ exactly when $\mathbf{c}'\mathbf{z}\ne 0$. In that case the representative of $\boldsymbol{\theta}$ in $\mathcal{N}(\mathbf{c}')$ is

$$
\boldsymbol{\theta} - \frac{\mathbf{c}'\boldsymbol{\theta}}{\mathbf{c}'\mathbf{z}}\,\mathbf{z} = \left(\mathbf{I}-\frac{\mathbf{z}\mathbf{c}'}{\mathbf{c}'\mathbf{z}}\right)\boldsymbol{\theta}
$$

*Proof.* The row $\mathbf{c}'$ has rank 1, so $\dim\mathcal{N}(\mathbf{c}') = n-1$. A multiple $a\mathbf{z}$ lies in $\mathcal{N}(\mathbf{c}')$ exactly when $a\,\mathbf{c}'\mathbf{z} = 0$. If $\mathbf{c}'\mathbf{z}\ne 0$, only $a = 0$ works, so the intersection is $\{\mathbf{0}\}$, and the dimensions $1 + (n-1) = n$ give $\mathbb{R}^n = \mathcal{N}(\mathbf{A})\oplus\mathcal{N}(\mathbf{c}')$ by Theorem 8.4(3). If $\mathbf{c}'\mathbf{z} = 0$, the intersection is the whole line, so the sum is not direct. For the formula, write $\boldsymbol{\theta} = a\mathbf{z}+\mathbf{t}$ with $\mathbf{c}'\mathbf{t} = 0$. Applying $\mathbf{c}'$ gives $\mathbf{c}'\boldsymbol{\theta} = a\,\mathbf{c}'\mathbf{z}$, so $a = \mathbf{c}'\boldsymbol{\theta}/\mathbf{c}'\mathbf{z}$ and $\mathbf{t} = \boldsymbol{\theta}-a\mathbf{z}$. The matrix form is Theorem 8.12 with $\mathbf{u} = \mathbf{z}$ and $\mathbf{v} = \mathbf{c}$, followed by Theorem 8.10(3).

$\square$

**Example 8.17 (Which constraints work).** With $\mathbf{z} = (1, -1, -1, -1)'$, start from $\boldsymbol{\theta}_0 = (0, 74, 64, 87)'$.

- *Effects add to zero*, $\mathbf{c} = (0, 1, 1, 1)'$: $\mathbf{c}'\mathbf{z} = -3\ne 0$ and $\mathbf{c}'\boldsymbol{\theta}_0 = 225$, so the representative is $\boldsymbol{\theta}_0 + 75\mathbf{z} = (75, -1, -11, 12)'$. Here $\mu = 75$ is the overall mean and the $\alpha_j$ are the deviations of the section means from it.
- *Section 1 is the baseline*, $\alpha_1 = 0$, $\mathbf{c} = (0, 1, 0, 0)'$: $\mathbf{c}'\mathbf{z} = -1$ and $\mathbf{c}'\boldsymbol{\theta}_0 = 74$, so the representative is $\boldsymbol{\theta}_0 + 74\mathbf{z} = (74, 0, -10, 13)'$. Now $\mu = 74$ is the mean of section 1.
- *No overall level*, $\mu = 0$, $\mathbf{c} = (1, 0, 0, 0)'$: $\mathbf{c}'\mathbf{z} = 1$, and $\boldsymbol{\theta}_0$ already satisfies it.

All three fix the same fitted values and give the parameters different meanings. A constraint that fails is $\alpha_1 = \alpha_2$, with $\mathbf{c} = (0, 1, -1, 0)'$. Here $\mathbf{c}'\mathbf{z} = -1 + 1 = 0$, so $\mathcal{N}(\mathbf{c}')$ contains $\mathbf{z}$ and is not a complement. Some parameter vectors then have no representative (the section means 74 and 64 differ, and $\alpha_1 = \alpha_2$ forces them to agree), and others have infinitely many.

```python
g = np.repeat(np.eye(3), 3, axis=0)
X = np.column_stack([np.ones(9), g])
ys = np.array([70, 74, 78, 60, 64, 68, 84, 87, 90], dtype=float)
means = g.T @ ys / 3
m = g @ means
print(means, ys.mean(), X.shape, rank(X))

z = np.array([1.0, -1.0, -1.0, -1.0])
print(X @ z)
for th in ([75, -1, -11, 12], [74, 0, -10, 13], [0, 74, 64, 87]):
    print(np.allclose(X @ np.array(th, dtype=float), m))


def constrain(theta, c, z):
    """Representative of theta in N(c'); Theorem 8.16."""
    return theta - (c @ theta) / (c @ z) * z


theta0 = np.array([0.0, 74, 64, 87])
for c in ([0, 1, 1, 1], [0, 1, 0, 0], [1, 0, 0, 0], [0, 1, -1, 0]):
    c = np.array(c, dtype=float)
    print(c, c @ z)
    if c @ z != 0:
        print(constrain(theta0, c, z))

c = np.array([0.0, 1, 1, 1])
T_basis = null_space(c.reshape(1, -1))
P_T = projector(T_basis, z.reshape(-1, 1))
print(np.allclose(P_T, np.eye(4) - np.outer(z, c) / (c @ z)))
```

The output shows the section means $(74, 64, 87)$, the overall mean 75, rank 3, and $\mathbf{X}\mathbf{z} = \mathbf{0}$. All three parameter vectors reproduce the section means. The loop prints the representatives of Example 8.17, and the fourth constraint has $\mathbf{c}'\mathbf{z} = 0$ and prints none. The last line confirms that the projector onto $\mathcal{N}(\mathbf{c}')$ along $\mathcal{N}(\mathbf{X})$, built from bases as in Theorem 8.10, equals $\mathbf{I} - \mathbf{z}\mathbf{c}'/(\mathbf{c}'\mathbf{z})$.

### 8.4.2 When the Column Space and Null Space Are Complements

For a square matrix, the column space and the null space live in the same $\mathbb{R}^n$, and their dimensions add to $n$ by rank-nullity. They need not be complementary: for $\mathbf{A} = \begin{bmatrix} 0 & 1 \\ 0 & 0 \end{bmatrix}$ both are the line through $\mathbf{e}_1$.

**Theorem 8.18 (Column space and null space of a square matrix).** For an $n\times n$ matrix $\mathbf{A}$ the following are equivalent.

1. $\mathcal{C}(\mathbf{A})\cap\mathcal{N}(\mathbf{A}) = \{\mathbf{0}\}$.
2. $\operatorname{rank}(\mathbf{A}^2) = \operatorname{rank}(\mathbf{A})$.
3. $\mathbb{R}^n = \mathcal{C}(\mathbf{A})\oplus\mathcal{N}(\mathbf{A})$.

*Proof.* Let $r = \operatorname{rank}(\mathbf{A})$, and let $\mathbf{S}_1$ be an $n\times r$ matrix whose columns are a basis of $\mathcal{C}(\mathbf{A})$. The matrix $\mathbf{A}\mathbf{S}_1$ has column space $\{\mathbf{A}\mathbf{y} : \mathbf{y}\in\mathcal{C}(\mathbf{A})\} = \{\mathbf{A}^2\mathbf{x}\} = \mathcal{C}(\mathbf{A}^2)$, so its rank is $\operatorname{rank}(\mathbf{A}^2)$. A vector $\mathbf{c}\in\mathbb{R}^r$ is in $\mathcal{N}(\mathbf{A}\mathbf{S}_1)$ exactly when $\mathbf{S}_1\mathbf{c}\in\mathcal{N}(\mathbf{A})$. Since $\mathbf{c}\mapsto\mathbf{S}_1\mathbf{c}$ matches $\mathbb{R}^r$ one to one with $\mathcal{C}(\mathbf{A})$, the nullity of $\mathbf{A}\mathbf{S}_1$ is $\dim\bigl(\mathcal{C}(\mathbf{A})\cap\mathcal{N}(\mathbf{A})\bigr)$. Rank-nullity for the $n\times r$ matrix $\mathbf{A}\mathbf{S}_1$ gives

$$
\operatorname{rank}(\mathbf{A}^2) + \dim\bigl(\mathcal{C}(\mathbf{A})\cap\mathcal{N}(\mathbf{A})\bigr) = r = \operatorname{rank}(\mathbf{A})
$$

so (1) and (2) are equivalent. By rank-nullity, $\dim\mathcal{C}(\mathbf{A})+\dim\mathcal{N}(\mathbf{A}) = n$. If (1) holds, Theorem 8.4(3) says the sum has dimension $n$, so it is $\mathbb{R}^n$, which is (3). Statement (3) contains (1) by definition.

$\square$

The condition holds for an invertible matrix, for a projector (because $\mathbf{P}^2 = \mathbf{P}$), and for a symmetric matrix: if $\mathbf{x} = \mathbf{A}\mathbf{w}$ and $\mathbf{A}\mathbf{x} = \mathbf{0}$, then $\mathbf{x}'\mathbf{x} = \mathbf{w}'\mathbf{A}'\mathbf{x} = \mathbf{w}'\mathbf{A}\mathbf{x} = 0$, so $\mathbf{x} = \mathbf{0}$. In regression, $\mathbf{X}'\mathbf{X}$ is symmetric, so $\mathbb{R}^p = \mathcal{C}(\mathbf{X}'\mathbf{X})\oplus\mathcal{N}(\mathbf{X}'\mathbf{X})$ even when $\mathbf{X}$ has redundant columns. The same $\mathbf{x}'\mathbf{x}$ trick works for every real matrix.

**Theorem 8.19 (Row space and null space).** For a real $m\times n$ matrix $\mathbf{A}$, $\mathbb{R}^n = \mathcal{C}(\mathbf{A}')\oplus\mathcal{N}(\mathbf{A})$ and $\mathbb{R}^m = \mathcal{C}(\mathbf{A})\oplus\mathcal{N}(\mathbf{A}')$.

*Proof.* Let $\mathbf{z}\in\mathcal{C}(\mathbf{A}')\cap\mathcal{N}(\mathbf{A})$, so $\mathbf{z} = \mathbf{A}'\mathbf{w}$ and $\mathbf{A}\mathbf{z} = \mathbf{0}$. Then $\mathbf{z}'\mathbf{z} = \mathbf{w}'\mathbf{A}\mathbf{z} = 0$, so $\mathbf{z} = \mathbf{0}$ by Theorem 1.9. The row space has dimension $\operatorname{rank}(\mathbf{A})$ (Chapter 7) and the null space has dimension $n-\operatorname{rank}(\mathbf{A})$, so the dimensions add to $n$ and Theorem 8.4(3) gives the first statement. The second is the first applied to $\mathbf{A}'$.

$\square$

So the row space is always a complement of the null space. It is the complement at right angles to $\mathcal{N}(\mathbf{A})$, which Chapter 9 makes precise. In Example 8.14, every row of $\mathbf{X}$ satisfies $\mathbf{x}_{i\ast}'\mathbf{z} = 0$ (since $\mathbf{X}\mathbf{z} = \mathbf{0}$), and since $\operatorname{rank}(\mathbf{X}) = 3 = \dim\mathcal{N}(\mathbf{z}')$, we have $\mathcal{C}(\mathbf{X}') = \mathcal{N}(\mathbf{z}')$. Thus $\mathcal{C}(\mathbf{X}')$ is the complement for the constraint $\mathbf{c} = \mathbf{z}$, that is, $\mu = \alpha_1+\alpha_2+\alpha_3$, and the representative of $\boldsymbol{\theta}_0$ is $(56.25, 17.75, 7.75, 30.75)'$. Chapter 13 shows that this is the representative of smallest length.

```python
print(constrain(theta0, z, z))
for M in ([[1, 1], [0, 0]], [[0, 1], [0, 0]], [[1, 2], [2, 4]]):
    M = np.array(M, dtype=float)
    print(rank(M), rank(M @ M))
```

The first line prints $(56.25, 17.75, 7.75, 30.75)$. For the three small matrices, the ranks of $\mathbf{M}$ and $\mathbf{M}^2$ agree for the first and third and differ for the second (Exercise 8.13).

---

## 8.5 Invariant Subspaces and the Core-Nilpotent Decomposition (Optional)

*This section shows that every square matrix splits into an invertible part and a nilpotent part. It prepares the Jordan form of Chapter 19, has no statistics thread, and can be skipped on a first reading. Nothing later depends on it.*

Section 8.4 left a loose end: for a square $\mathbf{A}$ the column space and null space can overlap. The fix is to raise $\mathbf{A}$ to a power. Two definitions come first. A subspace $\mathcal{S}$ is *invariant* under an $n\times n$ matrix $\mathbf{A}$ when $\mathbf{A}\mathbf{s}\in\mathcal{S}$ for every $\mathbf{s}\in\mathcal{S}$. A square matrix $\mathbf{N}$ is *nilpotent* when $\mathbf{N}^k = \mathbf{O}$ for some $k\ge 1$. The subspaces $\mathcal{C}(\mathbf{A}^j)$ and $\mathcal{N}(\mathbf{A}^j)$ are invariant under $\mathbf{A}$ for every $j$: if $\mathbf{x} = \mathbf{A}^j\mathbf{w}$, then $\mathbf{A}\mathbf{x} = \mathbf{A}^j(\mathbf{A}\mathbf{w})$, and if $\mathbf{A}^j\mathbf{x} = \mathbf{0}$, then $\mathbf{A}^j(\mathbf{A}\mathbf{x}) = \mathbf{A}(\mathbf{A}^j\mathbf{x}) = \mathbf{0}$.

**Theorem 8.20 (Core-nilpotent decomposition).** Let $\mathbf{A}$ be $n\times n$ and let $k$ be the smallest integer $k\ge 0$ with $\operatorname{rank}(\mathbf{A}^k) = \operatorname{rank}(\mathbf{A}^{k+1})$, where $\mathbf{A}^0 = \mathbf{I}$. Put $r = \operatorname{rank}(\mathbf{A}^k)$. Then $\mathbb{R}^n = \mathcal{C}(\mathbf{A}^k)\oplus\mathcal{N}(\mathbf{A}^k)$, and if $\mathbf{S}_1$ and $\mathbf{S}_2$ hold bases of the two subspaces and $\mathbf{S} = [\mathbf{S}_1\ \mathbf{S}_2]$, then

$$
\mathbf{S}^{-1}\mathbf{A}\mathbf{S} = \begin{bmatrix} \mathbf{B} & \mathbf{O} \\ \mathbf{O} & \mathbf{N} \end{bmatrix}
$$

where $\mathbf{B}$ is an invertible $r\times r$ matrix (the *core*) and $\mathbf{N}$ is nilpotent with $\mathbf{N}^k = \mathbf{O}$.

*Proof.* Since $\mathcal{C}(\mathbf{A}^{j+1})\subseteq\mathcal{C}(\mathbf{A}^j)$, the ranks never increase, and a nonincreasing sequence of nonnegative integers cannot keep decreasing, so $k$ exists. At $j = k$ the nested spaces $\mathcal{C}(\mathbf{A}^{k+1})\subseteq\mathcal{C}(\mathbf{A}^k)$ have equal dimension, so they are equal. Applying $\mathbf{A}$ to both gives $\mathcal{C}(\mathbf{A}^{k+2}) = \mathcal{C}(\mathbf{A}^{k+1})$, and repeating, $\mathcal{C}(\mathbf{A}^j) = \mathcal{C}(\mathbf{A}^k)$ for all $j\ge k$. In particular $\operatorname{rank}(\mathbf{A}^{2k}) = \operatorname{rank}(\mathbf{A}^k)$, and Theorem 8.18 applied to $\mathbf{A}^k$ gives $\mathbb{R}^n = \mathcal{C}(\mathbf{A}^k)\oplus\mathcal{N}(\mathbf{A}^k)$.

Both subspaces are invariant, so each column of $\mathbf{A}\mathbf{S}_1$ is a combination of the columns of $\mathbf{S}_1$, and likewise for $\mathbf{S}_2$. Collecting the weights gives $\mathbf{A}\mathbf{S}_1 = \mathbf{S}_1\mathbf{B}$ and $\mathbf{A}\mathbf{S}_2 = \mathbf{S}_2\mathbf{N}$ with square $\mathbf{B}$ and $\mathbf{N}$. Then $\mathbf{A}\mathbf{S} = \mathbf{S}\operatorname{diag}(\mathbf{B},\mathbf{N})$, which is the block form after multiplying by $\mathbf{S}^{-1}$.

The columns of $\mathbf{S}_1\mathbf{B} = \mathbf{A}\mathbf{S}_1$ span $\mathbf{A}\,\mathcal{C}(\mathbf{A}^k) = \mathcal{C}(\mathbf{A}^{k+1}) = \mathcal{C}(\mathbf{A}^k)$, of dimension $r$. So $r = \operatorname{rank}(\mathbf{S}_1\mathbf{B})\le\operatorname{rank}(\mathbf{B})\le r$, and the $r\times r$ matrix $\mathbf{B}$ is invertible. The columns of $\mathbf{S}_2$ lie in $\mathcal{N}(\mathbf{A}^k)$, so $\mathbf{O} = \mathbf{A}^k\mathbf{S}_2 = \mathbf{S}_2\mathbf{N}^k$, and since $\mathbf{S}_2$ has independent columns, $\mathbf{N}^k = \mathbf{O}$. If $k = 0$, then $\mathbf{A}$ is invertible and the second block is empty.

$\square$

**Example 8.21.** Let

$$
\mathbf{A} = \begin{bmatrix} 1 & 1 & 0 \\ 0 & 0 & 1 \\ 0 & 0 & 0 \end{bmatrix},\qquad
\mathbf{A}^2 = \begin{bmatrix} 1 & 1 & 1 \\ 0 & 0 & 0 \\ 0 & 0 & 0 \end{bmatrix} = \mathbf{A}^3
$$

The ranks of $\mathbf{I}$, $\mathbf{A}$, $\mathbf{A}^2$, $\mathbf{A}^3$ are $3, 2, 1, 1$, so $k = 2$ and $r = 1$. The space $\mathcal{C}(\mathbf{A}^2)$ is spanned by $\mathbf{e}_1$, and $\mathcal{N}(\mathbf{A}^2)$ is the plane $x_1+x_2+x_3 = 0$. Choose $\mathbf{w}_1 = (-1, 0, 1)'$ in that plane. Then $\mathbf{w}_2 = \mathbf{A}\mathbf{w}_1 = (-1, 1, 0)'$ also lies in the plane, and $\mathbf{A}\mathbf{w}_2 = \mathbf{0}$. With $\mathbf{S} = [\mathbf{e}_1\ \mathbf{w}_1\ \mathbf{w}_2]$ we have $\mathbf{A}\mathbf{e}_1 = \mathbf{e}_1$, $\mathbf{A}\mathbf{w}_1 = \mathbf{w}_2$, and $\mathbf{A}\mathbf{w}_2 = \mathbf{0}$, so

$$
\mathbf{S}^{-1}\mathbf{A}\mathbf{S} = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 0 & 0 \\ 0 & 1 & 0 \end{bmatrix}
= \begin{bmatrix} \mathbf{B} & \mathbf{O} \\ \mathbf{O} & \mathbf{N} \end{bmatrix},\qquad
\mathbf{B} = \begin{bmatrix} 1 \end{bmatrix},\quad
\mathbf{N} = \begin{bmatrix} 0 & 0 \\ 1 & 0 \end{bmatrix}
$$

and $\mathbf{N}^2 = \mathbf{O}$. The matrix $\mathbf{A}$ keeps vectors of $\mathcal{C}(\mathbf{A}^2)$ and moves vectors of $\mathcal{N}(\mathbf{A}^2)$ down the chain $\mathbf{w}_1\mapsto\mathbf{w}_2\mapsto\mathbf{0}$. Chapter 19 refines the nilpotent block into such chains.

```python
A = np.array([[1, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=float)
print([rank(np.linalg.matrix_power(A, j)) for j in range(5)])

k = 2
Ak = np.linalg.matrix_power(A, k)
S_gen = np.hstack([col_space(Ak), null_space(Ak)])
print(np.linalg.solve(S_gen, A @ S_gen))

S_hand = np.array([[1, -1, -1], [0, 0, 1], [0, 1, 0]], dtype=float)
print(np.linalg.solve(S_hand, A @ S_hand))
```

The ranks of $\mathbf{A}^0,\dots,\mathbf{A}^4$ are $3, 2, 1, 1, 1$. With bases from the SVD the result is block diagonal with a $1\times 1$ core and a $2\times 2$ nilpotent block that differs from $\mathbf{N}$ because the basis differs. With the chain basis it is the matrix above.

---

## 8.6 Python Lab: Building and Checking a Projector

This lab tests Theorem 8.10 on random examples and draws Figure 8.1.

### 8.6.1 Random Checks

Draw 1,000 random pairs of complementary subspaces of $\mathbb{R}^6$ from random bases (random columns are independent with probability 1), build each projector, and check the properties in Theorem 8.10: idempotent, identity on $\mathcal{S}$, zero on $\mathcal{T}$, and trace equal to rank. Exercise 8.C1 does the same for the dimension formula.

```python
rng = np.random.default_rng(8)
ok = True
for _ in range(1000):
    n = 6
    k = int(rng.integers(1, n))
    S1 = rng.normal(size=(n, k))
    S2 = rng.normal(size=(n, n - k))
    P = projector(S1, S2)
    errs = [np.abs(P @ P - P).max(), np.abs(P @ S1 - S1).max(),
            np.abs(P @ S2).max(), abs(np.trace(P) - k)]
    ok = ok and max(errs) < 1e-8 and rank(P) == k
print(ok)
```

The check prints `True`: every random projector passes every test.

### 8.6.2 Drawing Figure 8.1

Each panel draws $\mathcal{S}$, $\mathcal{T}$, the vector $\mathbf{x}$, its pieces $\mathbf{p}$ and $\mathbf{r}$, and the dashed sides of the parallelogram. The helpers are the ones from Chapter 1, repeated so that this chapter runs alone.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

Path("figures/ch08").mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GRAY = "#1f77b4", "#d95f02", "#666666"


def arrow(ax, v, start=(0.0, 0.0), color=BLUE, label=None, ls="-",
          off=(0.1, 0.1)):
    tip = (start[0] + v[0], start[1] + v[1])
    ax.annotate("", xy=tip, xytext=start, arrowprops=dict(
        arrowstyle="-|>", color=color, lw=2, ls=ls, shrinkA=0, shrinkB=0))
    if label:
        ax.text(tip[0] + off[0], tip[1] + off[1], label, color=color,
                fontsize=12)


def setup(ax, title):
    ax.set_xlim(-1.5, 4.5)
    ax.set_ylim(-1.0, 3.2)
    ax.set_aspect("equal")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.grid(alpha=0.3)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("first entry")
    ax.set_ylabel("second entry")


x = np.array([3.0, 2.0])
panels = [("T along the vertical axis", np.array([0.0, 1.0])),
          ("T along (1, 1)'", np.array([1.0, 1.0]))]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, (title, d) in zip(axes, panels):
    setup(ax, title)
    Pm = projector(np.array([[1.0], [0.0]]), d.reshape(-1, 1))
    p = Pm @ x
    r = x - p
    ax.plot([-1.5, 4.5], [0, 0], color=BLUE, lw=6, alpha=0.2)
    ax.plot([-4 * d[0], 4 * d[0]], [-4 * d[1], 4 * d[1]],
            color=ORANGE, lw=6, alpha=0.2)
    arrow(ax, x, label="x", color="black")
    arrow(ax, p, label="p", color=BLUE, off=(0.1, -0.35))
    arrow(ax, r, label="r", color=ORANGE, off=(-0.5, 0.15))
    arrow(ax, r, start=tuple(p), color=ORANGE, ls="--")
    arrow(ax, p, start=tuple(r), color=BLUE, ls="--")
    ax.text(-1.3, -0.45, "S", color=BLUE, fontsize=12)
    ax.text(2.7 * d[0] + 0.1, 2.7 * d[1], "T", color=ORANGE, fontsize=12)
fig.tight_layout()
fig.savefig("figures/ch08/fig_8_1_oblique.png", dpi=150)
plt.close(fig)
```

Open `figures/ch08/fig_8_1_oblique.png` and compare it with Example 8.11: in the right panel, $\mathbf{p} = (1, 0)'$ and $\mathbf{r} = (2, 2)'$ lie on the two lines.

---

## Exercises

### Math Exercises

#### Warm-Up

**8.1.** Let $\mathcal{S} = \operatorname{span}\{(1, 1, 0, 0)', (0, 1, 1, 0)'\}$ and $\mathcal{T} = \operatorname{span}\{(1, 0, -1, 0)', (0, 0, 0, 1)'\}$ in $\mathbb{R}^4$. Find a basis of $\mathcal{S}\cap\mathcal{T}$, then $\dim(\mathcal{S}+\mathcal{T})$, and check the dimension formula.

**8.2.** Let $\mathcal{S} = \operatorname{span}\{\mathbf{e}_1, \mathbf{e}_2\}$ in $\mathbb{R}^3$. Show that $\operatorname{span}\{(1, 1, 1)'\}$ is a complement of $\mathcal{S}$ and split $\mathbf{x} = (2, 3, 5)'$ into its two pieces. Show that $\operatorname{span}\{(1, 1, 0)'\}$ is not a complement.

**8.3.** True or false, with justification. (a) Two distinct planes through the origin in $\mathbb{R}^3$ are complementary. (b) A line and a plane through the origin in $\mathbb{R}^3$, the line not inside the plane, are complementary. (c) A line in $\mathbb{R}^2$ has exactly one complement.

**8.4.** Which of these matrices are projectors? For each projector, give $\mathcal{C}(\mathbf{P})$ and $\mathcal{N}(\mathbf{P})$.

$$
\mathbf{A}_1 = \begin{bmatrix} 1 & 2 \\ 0 & 0 \end{bmatrix},\quad
\mathbf{A}_2 = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix},\quad
\mathbf{A}_3 = \begin{bmatrix} 2 & -2 \\ 1 & -1 \end{bmatrix},\quad
\mathbf{A}_4 = \begin{bmatrix} 0 & 1 \\ 0 & 1 \end{bmatrix}
$$

**8.5.** Find the projector onto $\operatorname{span}\{(1, 1)'\}$ along $\operatorname{span}\{(1, -2)'\}$. Apply it to $(4, 1)'$ and check that the two pieces lie in the right lines.

**8.6.** For $\mathbf{y} = (3, 5, 6, 10)'$, compute the splits of Examples 8.5 and 8.6 (average and deviations, and first entry and differences), and check that the second pieces lie in $\mathcal{N}(\mathbf{1}')$ and $\mathcal{N}(\mathbf{e}_1')$ respectively.

#### Core

**8.7.** Let $\mathbf{A}$ be $m\times p$ and $\mathbf{B}$ be $m\times q$. Prove that $\operatorname{rank}([\mathbf{A}\ \mathbf{B}]) = \operatorname{rank}(\mathbf{A})+\operatorname{rank}(\mathbf{B})$ if and only if $\mathcal{C}(\mathbf{A})\cap\mathcal{C}(\mathbf{B}) = \{\mathbf{0}\}$. For a matrix $\mathbf{X}$ and a vector $\mathbf{z}$, when is $\operatorname{rank}([\mathbf{X}\ \mathbf{z}]) = \operatorname{rank}(\mathbf{X}) + 1$?

**8.8.** Let $\mathbb{R}^n = \mathcal{S}\oplus\mathcal{T}$ and let $\mathcal{U}$ be a subspace with $\mathcal{S}\subseteq\mathcal{U}$. Prove that $\mathcal{U} = \mathcal{S}\oplus(\mathcal{U}\cap\mathcal{T})$.

**8.9.** Let $\mathbf{P}$ be a projector. Prove: (a) $\mathbf{P}\mathbf{x} = \mathbf{x}$ if and only if $\mathbf{x}\in\mathcal{C}(\mathbf{P})$; (b) $\mathbf{I}-\mathbf{P}$ is a projector with $\mathcal{C}(\mathbf{I}-\mathbf{P}) = \mathcal{N}(\mathbf{P})$ and $\mathcal{N}(\mathbf{I}-\mathbf{P}) = \mathcal{C}(\mathbf{P})$; (c) $\operatorname{rank}(\mathbf{P})+\operatorname{rank}(\mathbf{I}-\mathbf{P}) = n$.

**8.10.** Let $\mathbf{u} = (1, 2, 1)'$ and $\mathbf{v} = (1, 0, 1)'$. Compute $\mathbf{P} = \mathbf{u}\mathbf{v}'/\mathbf{v}'\mathbf{u}$, verify $\mathbf{P}^2 = \mathbf{P}$ by multiplying out, and describe $\mathcal{C}(\mathbf{P})$ and $\mathcal{N}(\mathbf{P})$. If $\mathbf{v}'\mathbf{u} = 0$, show that $\mathbf{M} = \mathbf{u}\mathbf{v}'$ is nilpotent (meaning $\mathbf{M}^k = \mathbf{O}$ for some $k \ge 1$; here $k = 2$).

**8.11.** Show that $\mathbf{P}'$ is a projector whenever $\mathbf{P}$ is. For $\mathbf{P} = \begin{bmatrix} 1 & -1 \\ 0 & 0 \end{bmatrix}$, find $\mathcal{C}(\mathbf{P}')$ and $\mathcal{N}(\mathbf{P}')$ and compare them with $\mathcal{C}(\mathbf{P})$ and $\mathcal{N}(\mathbf{P})$.

**8.12.** In Example 8.14, consider the constraint $w_1\alpha_1 + w_2\alpha_2 + w_3\alpha_3 = 0$. Show that it gives a unique representative of every parameter vector if and only if $w_1+w_2+w_3\ne 0$. For $\mathbf{w} = (1, 2, 1)'$, find the representative of $\boldsymbol{\theta}_0 = (0, 74, 64, 87)'$ and check that it reproduces the section means.

**8.13.** For $\mathbf{M}_1 = \begin{bmatrix} 1 & 1 \\ 0 & 0 \end{bmatrix}$, $\mathbf{M}_2 = \begin{bmatrix} 0 & 1 \\ 0 & 0 \end{bmatrix}$, $\mathbf{M}_3 = \begin{bmatrix} 1 & 2 \\ 2 & 4 \end{bmatrix}$, decide whether $\mathbb{R}^2 = \mathcal{C}(\mathbf{M})\oplus\mathcal{N}(\mathbf{M})$ by finding both subspaces, and confirm with Theorem 8.18.

#### Stretch

**8.14.** Let $\mathbf{P}_1$ and $\mathbf{P}_2$ be projectors. Prove that $\mathbf{P}_1+\mathbf{P}_2$ is a projector if and only if $\mathbf{P}_1\mathbf{P}_2 = \mathbf{P}_2\mathbf{P}_1 = \mathbf{O}$, and that then $\mathcal{C}(\mathbf{P}_1+\mathbf{P}_2) = \mathcal{C}(\mathbf{P}_1)\oplus\mathcal{C}(\mathbf{P}_2)$.

**8.15.** Let $\mathbf{X}$ and $\mathbf{Z}$ be $n\times k$ matrices with $\mathbf{X}$ of rank $k$ and $\mathbf{Z}'\mathbf{X}$ invertible. Show that $\mathbf{P} = \mathbf{X}(\mathbf{Z}'\mathbf{X})^{-1}\mathbf{Z}'$ is the projector onto $\mathcal{C}(\mathbf{X})$ along $\mathcal{N}(\mathbf{Z}')$. (This is the matrix of regression with instrumental variables.) Compute it for $\mathbf{X} = (1, 2, 3)'$ and $\mathbf{Z} = (1, 0, 1)'$.

**8.16.** Show that three distinct lines through the origin in $\mathbb{R}^2$ meet pairwise only at $\mathbf{0}$ but have a sum that is not direct. Then prove that for three subspaces the sum is direct if and only if $\mathcal{S}_1\cap\mathcal{S}_2 = \{\mathbf{0}\}$ and $\mathcal{S}_3\cap(\mathcal{S}_1+\mathcal{S}_2) = \{\mathbf{0}\}$.

**8.17.** Prove that every $n\times n$ projector of rank $k$ is similar to $\begin{bmatrix} \mathbf{I}_k & \mathbf{O} \\ \mathbf{O} & \mathbf{O} \end{bmatrix}$, and hence that two projectors of the same rank are similar.

**8.18.** (uses Section 8.5) Let $\mathbf{N}$ be an $n\times n$ nilpotent matrix with $n\ge 1$. Show that $\mathbf{N}$ is not invertible and that $\mathbf{N}^n = \mathbf{O}$. *Hint:* once two consecutive ranks in $\operatorname{rank}(\mathbf{N}^j)$ agree, all later ranks agree.

**8.19.** (uses Section 8.5) For $\mathbf{A} = \begin{bmatrix} 2 & 1 & 0 \\ 0 & 0 & 1 \\ 0 & 0 & 0 \end{bmatrix}$, find $k$, bases of $\mathcal{C}(\mathbf{A}^k)$ and $\mathcal{N}(\mathbf{A}^k)$ for which the nilpotent block is $\begin{bmatrix} 0 & 0 \\ 1 & 0 \end{bmatrix}$, and the matrix $\mathbf{S}$ with $\mathbf{S}^{-1}\mathbf{A}\mathbf{S} = \operatorname{diag}(\mathbf{B},\mathbf{N})$.

### Coding Exercises

**8.C1.** With `rng = np.random.default_rng(81)`, draw 500 pairs of subspaces of $\mathbb{R}^8$ with dimensions 5 and 4, built from random bases that share $q$ columns, with $q$ drawn from $\{0, 1, 2, 3\}$. Compute $\dim(\mathcal{S}+\mathcal{T})$ from a rank and $\dim(\mathcal{S}\cap\mathcal{T})$ from the null space of $[\mathbf{M}_1\ \ -\mathbf{M}_2]$, and verify the dimension formula. Print $q$ against the observed intersection dimensions, and explain why the intersection can be larger than $q$.

**8.C2.** Fix $\mathcal{S} = \operatorname{span}\{\mathbf{e}_1,\mathbf{e}_2\}$ in $\mathbb{R}^4$. Using seed 82, draw 5 random complements from random bases and build each projector with the function `projector` of Section 8.3. For each, print the largest value of $\lVert\mathbf{P}\mathbf{x}\rVert/\lVert\mathbf{x}\rVert$ over 20,000 random vectors and whether $\mathbf{P}$ is symmetric. Print the same for $\operatorname{diag}(1, 1, 0, 0)$. Which projectors lengthen vectors?

**8.C3.** Simulate four groups of sizes $(5, 8, 12, 15)$ with seed 83, group means $(50, 60, 55, 70)$, and noise standard deviation 5 (made-up data with known truth). Build the $40\times 5$ design matrix, find the null space vector $\mathbf{z}$, and take the group means as fitted values. Using Theorem 8.16, compute the representatives of $(0, \text{group means})'$ under $\sum_j\alpha_j = 0$ and under $\sum_j n_j\alpha_j = 0$, where $n_j$ is the size of group $j$. Show that $\mu$ is the mean of the four group means under the first and the mean of all 40 scores under the second, and that both reproduce the fitted values.

**8.C4.** (uses Section 8.5) With seed 84, build $\mathbf{A} = \mathbf{S}\operatorname{diag}(\mathbf{B},\mathbf{N})\mathbf{S}^{-1}$ in $\mathbb{R}^{5\times 5}$, where $\mathbf{S}$ and the $3\times 3$ matrix $\mathbf{B}$ are random normal matrices and $\mathbf{N} = \begin{bmatrix} 0 & 0 \\ 1 & 0 \end{bmatrix}$. Print the ranks of $\mathbf{A}^0,\dots,\mathbf{A}^4$ to find $k$. Then build bases of $\mathcal{C}(\mathbf{A}^k)$ and $\mathcal{N}(\mathbf{A}^k)$, form a matrix $\tilde{\mathbf{S}}$ from them, and show that $\tilde{\mathbf{S}}^{-1}\mathbf{A}\tilde{\mathbf{S}}$ is block diagonal with an invertible $3\times 3$ block and a nilpotent $2\times 2$ block.

---

## What Comes Next

This chapter placed no restriction on the sliding direction of a projection. Chapter 9 asks for the direction at a right angle, which singles out one complement of each subspace, the orthogonal complement, and one projector, the orthogonal projector. It is symmetric and never lengthens a vector, and the row space and null space of Theorem 8.19 will turn out to meet at a right angle. Chapter 10 uses the orthogonal projector onto $\mathcal{C}(\mathbf{X})$ as the hat matrix of least squares, and Chapter 13 returns to the constraints of Section 8.4 to choose one solution of a system with many. Chapter 15 splits $\mathbb{R}^n$ into a direct sum of eigenspaces, Chapter 16 writes a symmetric matrix as a sum of orthogonal projectors, and Chapter 19 refines the nilpotent block of Section 8.5 into the chains of the Jordan form.
