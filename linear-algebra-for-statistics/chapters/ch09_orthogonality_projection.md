# Chapter 9: Orthogonality and Orthogonal Projection

A regression line leaves a residual for every student, and the residuals are not arbitrary. They add to zero, and they are uncorrelated with the hours studied. In Chapter 1 we saw the first instance of this fact: when we project a vector onto a line, the leftover piece meets the line at a right angle. This chapter proves the same statement for every subspace, not only a line, and turns it into a matrix formula. A fit with several predictors is the point of a subspace closest to the response, and the residual is perpendicular to every vector in that subspace.

The formula is $\mathbf{A}(\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'$, a matrix built from the columns of $\mathbf{A}$, and it works when those columns are independent. The inverse inside it needs a reason to exist, and the reason is the heart of Section 9.3. Along the way we define the orthogonal complement, show that an orthogonal projector is symmetric and idempotent, give a second proof that row rank equals column rank, and prove the Fundamental Theorem of Linear Algebra: the four subspaces of a matrix pair up as orthogonal complements.

By the end you will be able to find the orthogonal complement of a subspace by solving a homogeneous system, write down the orthogonal projector onto a column space and check it on a small example, decide whether a projector is orthogonal by looking at its symmetry, and say why the row space and the null space meet at a right angle.

> **Chapter at a Glance**
>
> - **Orthogonality in $\mathbb{R}^n$ (§9.1):** Orthogonal lists, the Pythagorean theorem for many vectors, and the rule $(\mathbf{A}\mathbf{x})'\mathbf{y} = \mathbf{x}'(\mathbf{A}'\mathbf{y})$.
> - **Orthogonal complements (§9.2):** $\mathcal{S}^{\perp}$ is the set of vectors orthogonal to all of $\mathcal{S}$, and $\mathcal{C}(\mathbf{A})^{\perp} = \mathcal{N}(\mathbf{A}')$.
> - **Orthogonal projection (§9.3):** $\mathbf{P}_{\mathcal{S}} = \mathbf{A}(\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'$ gives the closest point of $\mathcal{S}$, and a matrix is an orthogonal projector exactly when it is symmetric and idempotent.
> - **Row rank and column rank (§9.4):** A second proof that $\operatorname{rank}(\mathbf{A}') = \operatorname{rank}(\mathbf{A})$, from orthogonal complements.
> - **The Fundamental Theorem (§9.5):** The row space and null space are orthogonal complements in $\mathbb{R}^n$, and the column space and left null space are orthogonal complements in $\mathbb{R}^m$.
> - **Lab (§9.6):** Projectors checked on random matrices, compared with library routines, and the three figures drawn.

---

## 9.1 Inner Products, Norms, and Orthogonality in $\mathbb{R}^n$

This section adds three tools to Chapter 1: the Pythagorean theorem for a list of vectors, a shortcut for testing orthogonality to a subspace, and a rule for moving a matrix across a dot product.

> **Recall.** The dot product is $\mathbf{x}'\mathbf{y} = x_1y_1 + \cdots + x_ny_n$. It is symmetric and linear in each argument, and $\mathbf{x}'\mathbf{x} = \lVert\mathbf{x}\rVert^2$. Two vectors are orthogonal, $\mathbf{x} \perp \mathbf{y}$, when $\mathbf{x}'\mathbf{y} = 0$. A vector of length zero is the zero vector, and for orthogonal $\mathbf{x}$ and $\mathbf{y}$ we have $\lVert\mathbf{x} + \mathbf{y}\rVert^2 = \lVert\mathbf{x}\rVert^2 + \lVert\mathbf{y}\rVert^2$.

### 9.1.1 Orthogonal Lists

**Definition 9.1 (Orthogonal and orthonormal lists).** A list of vectors $\mathbf{v}_1, \dots, \mathbf{v}_k$ in $\mathbb{R}^n$ is *orthogonal* when $\mathbf{v}_i'\mathbf{v}_j = 0$ for every pair $i \ne j$. It is *orthonormal* when it is orthogonal and every vector has length 1, so that $\mathbf{v}_i'\mathbf{v}_j$ is 1 if $i = j$ and 0 otherwise.

**Theorem 9.2 (Pythagoras and independence).** Let $\mathbf{v}_1, \dots, \mathbf{v}_k$ be an orthogonal list in $\mathbb{R}^n$.

1. $\lVert\mathbf{v}_1 + \cdots + \mathbf{v}_k\rVert^2 = \lVert\mathbf{v}_1\rVert^2 + \cdots + \lVert\mathbf{v}_k\rVert^2$.
2. If every $\mathbf{v}_i$ is nonzero, the list is linearly independent.

*Proof.* For the first claim, expand the squared length as a double sum:

$$
\lVert\mathbf{v}_1 + \cdots + \mathbf{v}_k\rVert^2
= \Bigl(\sum_{i=1}^k \mathbf{v}_i\Bigr)'\Bigl(\sum_{j=1}^k \mathbf{v}_j\Bigr)
= \sum_{i=1}^k \sum_{j=1}^k \mathbf{v}_i'\mathbf{v}_j
= \sum_{i=1}^k \mathbf{v}_i'\mathbf{v}_i
$$

because every term with $i \ne j$ is zero. For the second claim, suppose $c_1\mathbf{v}_1 + \cdots + c_k\mathbf{v}_k = \mathbf{0}$. Take the dot product of both sides with $\mathbf{v}_j$. Every term except the $j$th vanishes, which leaves $c_j\,\mathbf{v}_j'\mathbf{v}_j = c_j\lVert\mathbf{v}_j\rVert^2 = 0$. Since $\mathbf{v}_j \ne \mathbf{0}$, its squared length is positive, so $c_j = 0$. This holds for each $j$.

$\square$

So orthogonal nonzero vectors are automatically independent, and the squared length of a sum of orthogonal pieces is the sum of the squared lengths.

**Example 9.3.** The vectors $\mathbf{u} = (1, -1, 2)'$, $\mathbf{v} = (2, 0, -1)'$, and $\mathbf{w} = (1, 5, 2)'$ satisfy $\mathbf{u}'\mathbf{v} = 2 + 0 - 2 = 0$, $\mathbf{u}'\mathbf{w} = 1 - 5 + 4 = 0$, and $\mathbf{v}'\mathbf{w} = 2 + 0 - 2 = 0$, so they form an orthogonal list. Their squared lengths are $6$, $5$, and $30$. The sum is $\mathbf{u} + \mathbf{v} + \mathbf{w} = (4, 4, 3)'$, with squared length $16 + 16 + 9 = 41 = 6 + 5 + 30$, as Theorem 9.2 says. Dividing each vector by its length gives an orthonormal list.

### 9.1.2 Orthogonal to a Whole Subspace

Say that a vector $\mathbf{x}$ is *orthogonal to a subspace* $\mathcal{S}$ when $\mathbf{x}'\mathbf{s} = 0$ for every $\mathbf{s}$ in $\mathcal{S}$. A subspace has infinitely many vectors, so this looks like infinitely many checks. It is not.

**Lemma 9.4 (Check a spanning list).** Let $\mathcal{S} = \operatorname{span}\{\mathbf{v}_1, \dots, \mathbf{v}_k\}$. A vector $\mathbf{x}$ is orthogonal to $\mathcal{S}$ exactly when $\mathbf{x}'\mathbf{v}_i = 0$ for $i = 1, \dots, k$.

*Proof.* If $\mathbf{x}$ is orthogonal to $\mathcal{S}$, then in particular $\mathbf{x}'\mathbf{v}_i = 0$, because each $\mathbf{v}_i$ is in $\mathcal{S}$. Conversely, every $\mathbf{s}$ in $\mathcal{S}$ has the form $c_1\mathbf{v}_1 + \cdots + c_k\mathbf{v}_k$, and by linearity of the dot product $\mathbf{x}'\mathbf{s} = c_1\,\mathbf{x}'\mathbf{v}_1 + \cdots + c_k\,\mathbf{x}'\mathbf{v}_k = 0$.

$\square$

### 9.1.3 Moving a Matrix Across a Dot Product

Matrices enter through one identity. Let $\mathbf{A}$ be $m \times n$, let $\mathbf{x}$ be in $\mathbb{R}^n$, and let $\mathbf{y}$ be in $\mathbb{R}^m$.

**Theorem 9.5 (The transpose rule).** $(\mathbf{A}\mathbf{x})'\mathbf{y} = \mathbf{x}'(\mathbf{A}'\mathbf{y})$.

*Proof.* The transpose of a product reverses the order of the factors, so $(\mathbf{A}\mathbf{x})' = \mathbf{x}'\mathbf{A}'$. Then $(\mathbf{A}\mathbf{x})'\mathbf{y} = \mathbf{x}'\mathbf{A}'\mathbf{y} = \mathbf{x}'(\mathbf{A}'\mathbf{y})$ by associativity of the matrix product.

$\square$

Two readings of the rule matter. First, entry $j$ of $\mathbf{A}'\mathbf{y}$ is $\mathbf{a}_{\ast j}'\mathbf{y}$, the dot product of $\mathbf{y}$ with column $j$ of $\mathbf{A}$. So $\mathbf{A}'\mathbf{y}$ lists the dot products of $\mathbf{y}$ with all the columns. Second, the entry of $\mathbf{A}'\mathbf{A}$ in position $(i, j)$ is $\mathbf{a}_{\ast i}'\mathbf{a}_{\ast j}$, so $\mathbf{A}'\mathbf{A}$ is the table of dot products among the columns of $\mathbf{A}$. If the columns of $\mathbf{A}$ are orthonormal, that table is the identity, $\mathbf{A}'\mathbf{A} = \mathbf{I}$.

Combining the first reading with Lemma 9.4 gives the statement we use most: $\mathbf{y}$ is orthogonal to every column of $\mathbf{A}$, and hence to $\mathcal{C}(\mathbf{A})$, exactly when $\mathbf{A}'\mathbf{y} = \mathbf{0}$.

In statistics the first example is the vector $\mathbf{1}$. For a centered vector $\mathbf{x}_c = \mathbf{x} - \bar{x}\mathbf{1}$ we have $\mathbf{1}'\mathbf{x}_c = \sum_i x_i - n\bar{x} = 0$, so every centered vector is orthogonal to $\mathbf{1}$. This is the right angle behind Example 1.21 of Chapter 1, where the mean was the projection onto the line through $\mathbf{1}$.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)

u = np.array([1.0, -1.0, 2.0])
v = np.array([2.0, 0.0, -1.0])
w = np.array([1.0, 5.0, 2.0])
print(u @ v, u @ w, v @ w)
print(np.sum((u + v + w) ** 2), u @ u + v @ v + w @ w)

rng = np.random.default_rng(9)
A = rng.integers(-3, 4, size=(4, 3)).astype(float)
x = rng.normal(size=3)
y = rng.normal(size=4)
print((A @ x) @ y, x @ (A.T @ y))

hours = np.array([2.0, 3.0, 5.0, 6.0, 9.0])
score = np.array([60.0, 55.0, 72.0, 66.0, 87.0])
one = np.ones(5)
print(one @ (hours - hours.mean()), one @ (score - score.mean()))
```

The output confirms Example 9.3, the transpose rule, and the orthogonality of centered vectors to $\mathbf{1}$ (up to rounding).

---

## 9.2 Orthogonal Complements

In the plane, take a line through the origin. There is exactly one other line through the origin at a right angle to it, and every vector on the second line is orthogonal to every vector on the first. In $\mathbb{R}^3$ a plane through the origin has a line at a right angle to it (its normal line), and a line has a whole plane of orthogonal vectors. The question of this section is how to describe such a set for any subspace, and how to compute it.

**Definition 9.6 (Orthogonal complement).** Let $\mathcal{S}$ be a subspace of $\mathbb{R}^n$. Its *orthogonal complement* is the set of all vectors orthogonal to $\mathcal{S}$:

$$
\mathcal{S}^{\perp} = \{\mathbf{x} \in \mathbb{R}^n : \mathbf{x}'\mathbf{s} = 0 \text{ for every } \mathbf{s} \in \mathcal{S}\}
$$

The symbol is read "$\mathcal{S}$ perp". Chapter 8 defined a complement of $\mathcal{S}$ as any subspace $\mathcal{T}$ with $\mathcal{S} \oplus \mathcal{T} = \mathbb{R}^n$, and there were many choices. The orthogonal complement is one particular candidate. Section 9.3 shows that it is always a complement in the sense of Chapter 8, and it is the one at right angles.

**Theorem 9.7 (Basic facts about $\mathcal{S}^{\perp}$).** For subspaces $\mathcal{S}$ and $\mathcal{T}$ of $\mathbb{R}^n$:

1. $\mathcal{S}^{\perp}$ is a subspace of $\mathbb{R}^n$.
2. $\mathcal{S} \cap \mathcal{S}^{\perp} = \{\mathbf{0}\}$.
3. If $\mathcal{S} \subseteq \mathcal{T}$, then $\mathcal{T}^{\perp} \subseteq \mathcal{S}^{\perp}$.
4. If $\mathcal{S} = \mathcal{C}(\mathbf{A})$ for a matrix $\mathbf{A}$ with $n$ rows, then $\mathcal{S}^{\perp} = \mathcal{N}(\mathbf{A}')$.

*Proof.* (4) By Lemma 9.4, $\mathbf{x}$ is in $\mathcal{S}^{\perp}$ exactly when $\mathbf{a}_{\ast j}'\mathbf{x} = 0$ for every column $\mathbf{a}_{\ast j}$ of $\mathbf{A}$, and these dot products are the entries of $\mathbf{A}'\mathbf{x}$. So $\mathbf{x} \in \mathcal{S}^{\perp}$ exactly when $\mathbf{A}'\mathbf{x} = \mathbf{0}$.

(1) Every subspace has a basis (Chapter 6). Put a basis of $\mathcal{S}$ in the columns of a matrix $\mathbf{A}$. By (4), $\mathcal{S}^{\perp} = \mathcal{N}(\mathbf{A}')$, and a null space is a subspace (Chapter 5).

(2) If $\mathbf{x}$ is in $\mathcal{S}$ and in $\mathcal{S}^{\perp}$, then $\mathbf{x}$ is orthogonal to itself, so $\lVert\mathbf{x}\rVert^2 = \mathbf{x}'\mathbf{x} = 0$ and $\mathbf{x} = \mathbf{0}$.

(3) A vector orthogonal to everything in $\mathcal{T}$ is orthogonal to everything in the smaller set $\mathcal{S}$.

$\square$

Part (4) is the working tool: to find the orthogonal complement of a subspace, write the subspace as a column space and solve a homogeneous system. Part (2) says the subspace and its orthogonal complement meet only at $\mathbf{0}$, which is the first half of being complementary in the sense of Chapter 8.

**Example 9.8 (A plane in $\mathbb{R}^3$).** Let $\mathcal{S}$ be the column space of

$$
\mathbf{A} = \begin{bmatrix} 1 & 0 \\ 1 & 1 \\ 1 & 2 \end{bmatrix}
$$

The columns $(1, 1, 1)'$ and $(0, 1, 2)'$ are independent, so $\mathcal{S}$ is a plane. By Theorem 9.7, $\mathcal{S}^{\perp} = \mathcal{N}(\mathbf{A}')$, the solutions of

$$
\begin{aligned}
x_1 + x_2 + x_3 &= 0 \\
\phantom{x_1 + {}} x_2 + 2x_3 &= 0
\end{aligned}
$$

Subtracting the second equation from the first gives $x_1 - x_3 = 0$, so $x_1 = x_3$. The second equation gives $x_2 = -2x_3$. With $x_3 = t$ the solutions are $t\,(1, -2, 1)'$. So $\mathcal{S}^{\perp}$ is the line spanned by $(1, -2, 1)'$. Check: $(1, -2, 1)\cdot(1, 1, 1) = 0$ and $(1, -2, 1)\cdot(0, 1, 2) = -2 + 2 = 0$. A plane has an orthogonal complement of dimension 1, a line, and $2 + 1 = 3$.

**Example 9.9 (Constant vectors and zero-sum vectors).** Let $\mathcal{S} = \operatorname{span}\{\mathbf{1}\}$ in $\mathbb{R}^n$, the line of constant vectors. Then $\mathcal{S}^{\perp} = \mathcal{N}(\mathbf{1}')$, the vectors whose entries add to zero. These are exactly the centered vectors: if the entries of $\mathbf{x}$ add to zero then $\bar{x} = 0$ and $\mathbf{x} = \mathbf{x}_c$, and every $\mathbf{x}_c$ has entries adding to zero. Chapter 8 split every vector into a constant part and a zero-sum part, and showed that another complement gives a different split. The zero-sum complement is the orthogonal one, so the split $\mathbf{y} = \bar{y}\mathbf{1} + (\mathbf{y} - \bar{y}\mathbf{1})$ is the one whose two pieces are at right angles, and Pythagoras applies to it and to no other.

The next block checks Examples 9.8 and 9.9. It uses `np.linalg.svd` (Chapter 18 explains it) only as a routine that returns an orthonormal basis of a null space.

```python
def null_basis(M, tol=1e-10):
    """Orthonormal basis (as columns) of N(M), from the SVD."""
    d, Vt = np.linalg.svd(M)[1:]
    return Vt[int(np.sum(d > tol)):].T


A = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
Z = null_basis(A.T)
print(Z.shape, Z.T / Z[0, 0])
print(A.T @ Z)
print(null_basis(one.reshape(1, -1)).shape)
```

The null space of $\mathbf{A}'$ has one basis vector, which after rescaling is $(1, -2, 1)'$. The null space of $\mathbf{1}'$ in $\mathbb{R}^5$ has four basis vectors, so the centered vectors form a subspace of dimension 4.

---

## 9.3 Orthogonal Projection onto a Subspace, and the Formula $\mathbf{P}_{\mathcal{S}}$

Take the plane $\mathcal{S}$ of Example 9.8 and a vector $\mathbf{y}$ that is not in it. Which point of the plane is closest to $\mathbf{y}$? Chapter 1 answered the question for a line: drop a perpendicular. Figure 9.1 suggests the same answer for a plane. The point $\mathbf{p}$ of $\mathcal{S}$ nearest to $\mathbf{y}$ is the one where the segment from $\mathbf{p}$ to $\mathbf{y}$ is perpendicular to the plane, so the residual $\mathbf{r} = \mathbf{y} - \mathbf{p}$ lies along the normal line $\mathcal{S}^{\perp}$ (the faint line in the figure).

![Figure 9.1. Orthogonal projection onto the plane $\mathcal{S}$ of Example 9.8, with its orthogonal complement drawn as the faint line. The vector $\mathbf{y} = (3, -1, 2)'$ (chosen so that the residual is long enough to see) splits as $\mathbf{p} + \mathbf{r}$, where $\mathbf{p}$ lies in the plane and the dashed residual $\mathbf{r}$ is parallel to the normal line. Every other point of the plane is farther from $\mathbf{y}$ than $\mathbf{p}$ is.](../figures/ch09/fig_9_1_projection.png)

Here is how to compute $\mathbf{p}$. Let $\mathcal{S}$ be a $k$-dimensional subspace of $\mathbb{R}^n$ and let $\mathbf{A}$ be an $n \times k$ matrix whose columns are a basis of $\mathcal{S}$. The point $\mathbf{p}$ is in $\mathcal{S}$, so $\mathbf{p} = \mathbf{A}\mathbf{c}$ for some weights $\mathbf{c}$. The condition "$\mathbf{y} - \mathbf{p}$ is orthogonal to $\mathcal{S}$" becomes $\mathbf{A}'(\mathbf{y} - \mathbf{A}\mathbf{c}) = \mathbf{0}$ by Section 9.1, that is,

$$
\mathbf{A}'\mathbf{A}\,\mathbf{c} = \mathbf{A}'\mathbf{y}
$$

If the $k \times k$ matrix $\mathbf{A}'\mathbf{A}$ has an inverse, then $\mathbf{c} = (\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'\mathbf{y}$ and $\mathbf{p} = \mathbf{A}(\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'\mathbf{y}$. The matrix $\mathbf{A}'\mathbf{A}$ is called the *Gram matrix* of the columns, since its entries are the dot products among them. Is it invertible?

**Lemma 9.10 (The Gram matrix).** Let $\mathbf{A}$ be a real $n \times k$ matrix. Then $\mathbf{A}'\mathbf{A}$ is a symmetric $k \times k$ matrix, $\mathcal{N}(\mathbf{A}'\mathbf{A}) = \mathcal{N}(\mathbf{A})$, and $\mathbf{A}'\mathbf{A}$ is invertible exactly when the columns of $\mathbf{A}$ are independent.

*Proof.* The transpose of $\mathbf{A}'\mathbf{A}$ is $\mathbf{A}'(\mathbf{A}')' = \mathbf{A}'\mathbf{A}$, so the matrix is symmetric. If $\mathbf{A}\mathbf{x} = \mathbf{0}$ then $\mathbf{A}'\mathbf{A}\mathbf{x} = \mathbf{0}$, so $\mathcal{N}(\mathbf{A}) \subseteq \mathcal{N}(\mathbf{A}'\mathbf{A})$. Conversely, if $\mathbf{A}'\mathbf{A}\mathbf{x} = \mathbf{0}$, then

$$
0 = \mathbf{x}'\mathbf{A}'\mathbf{A}\mathbf{x} = (\mathbf{A}\mathbf{x})'(\mathbf{A}\mathbf{x}) = \lVert\mathbf{A}\mathbf{x}\rVert^2
$$

so $\mathbf{A}\mathbf{x} = \mathbf{0}$. The two null spaces are equal. The columns of $\mathbf{A}$ are independent exactly when $\mathcal{N}(\mathbf{A}) = \{\mathbf{0}\}$, which now says $\mathcal{N}(\mathbf{A}'\mathbf{A}) = \{\mathbf{0}\}$. A square matrix has a trivial null space exactly when it is invertible (the invertibility criterion of Chapter 7), which gives the last claim.

$\square$

The proof uses real entries: a sum of squares is zero only when every term is zero. With this lemma the computation above is justified.

**Theorem 9.11 (Orthogonal projection onto a subspace).** Let $\mathcal{S}$ be a subspace of $\mathbb{R}^n$ with basis matrix $\mathbf{A}$ ($n \times k$, independent columns), and let $\mathbf{y}$ be in $\mathbb{R}^n$.

1. There is exactly one vector $\mathbf{p}$ in $\mathcal{S}$ such that $\mathbf{y} - \mathbf{p}$ is orthogonal to $\mathcal{S}$. It is $\mathbf{p} = \mathbf{A}(\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'\mathbf{y}$.
2. With $\mathbf{r} = \mathbf{y} - \mathbf{p}$, for every $\mathbf{s}$ in $\mathcal{S}$,
$$
\lVert\mathbf{y} - \mathbf{s}\rVert^2 = \lVert\mathbf{r}\rVert^2 + \lVert\mathbf{p} - \mathbf{s}\rVert^2
$$
so $\mathbf{p}$ is the closest point of $\mathcal{S}$ to $\mathbf{y}$, and no other point of $\mathcal{S}$ is as close.
3. $\lVert\mathbf{y}\rVert^2 = \lVert\mathbf{p}\rVert^2 + \lVert\mathbf{r}\rVert^2$.

*Proof.* (1) *Existence.* By Lemma 9.10 the matrix $\mathbf{A}'\mathbf{A}$ is invertible. Put $\mathbf{c} = (\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'\mathbf{y}$ and $\mathbf{p} = \mathbf{A}\mathbf{c}$, which lies in $\mathcal{C}(\mathbf{A}) = \mathcal{S}$. Then

$$
\mathbf{A}'(\mathbf{y} - \mathbf{p}) = \mathbf{A}'\mathbf{y} - \mathbf{A}'\mathbf{A}(\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'\mathbf{y} = \mathbf{A}'\mathbf{y} - \mathbf{A}'\mathbf{y} = \mathbf{0}
$$

so $\mathbf{y} - \mathbf{p}$ is in $\mathcal{N}(\mathbf{A}') = \mathcal{S}^{\perp}$ by Theorem 9.7. *Uniqueness.* Suppose $\mathbf{p}_1$ and $\mathbf{p}_2$ are in $\mathcal{S}$ and both $\mathbf{y} - \mathbf{p}_1$ and $\mathbf{y} - \mathbf{p}_2$ are in $\mathcal{S}^{\perp}$. Then $\mathbf{p}_1 - \mathbf{p}_2$ is in $\mathcal{S}$, and also equals $(\mathbf{y} - \mathbf{p}_2) - (\mathbf{y} - \mathbf{p}_1)$, which is in $\mathcal{S}^{\perp}$. So $\mathbf{p}_1 - \mathbf{p}_2 \in \mathcal{S} \cap \mathcal{S}^{\perp} = \{\mathbf{0}\}$, and $\mathbf{p}_1 = \mathbf{p}_2$.

(2) Write $\mathbf{y} - \mathbf{s} = (\mathbf{y} - \mathbf{p}) + (\mathbf{p} - \mathbf{s})$. The first piece is in $\mathcal{S}^{\perp}$, and the second is in $\mathcal{S}$ because both $\mathbf{p}$ and $\mathbf{s}$ are. The two pieces are orthogonal, so Pythagoras (Theorem 9.2) gives the identity. The right side is at least $\lVert\mathbf{r}\rVert^2$, with equality only when $\lVert\mathbf{p} - \mathbf{s}\rVert = 0$, that is, $\mathbf{s} = \mathbf{p}$.

(3) Take $\mathbf{s} = \mathbf{0}$ in part (2).

$\square$

The description of $\mathbf{p}$ ("the vector of $\mathcal{S}$ whose residual is orthogonal to $\mathcal{S}$") does not mention $\mathbf{A}$, so $\mathbf{p}$ depends on $\mathcal{S}$ and $\mathbf{y}$ only, and any basis of $\mathcal{S}$ gives the same $\mathbf{p}$.

**Definition 9.12 (Orthogonal projection and orthogonal projector).** The vector $\mathbf{p}$ of Theorem 9.11 is the *orthogonal projection* of $\mathbf{y}$ onto $\mathcal{S}$, and $\mathbf{r} = \mathbf{y} - \mathbf{p}$ is the *residual*. The matrix that sends $\mathbf{y}$ to $\mathbf{p}$ is the *orthogonal projector* onto $\mathcal{S}$:

$$
\mathbf{P}_{\mathcal{S}} = \mathbf{A}(\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'
$$

For the zero subspace $\mathbf{P}_{\mathcal{S}} = \mathbf{O}$. When $\mathcal{S}$ is the line through a single vector $\mathbf{x}$, we have $\mathbf{A} = \mathbf{x}$ and $\mathbf{A}'\mathbf{A} = \mathbf{x}'\mathbf{x}$, so $\mathbf{P}_{\mathcal{S}} = \mathbf{x}\mathbf{x}'/\mathbf{x}'\mathbf{x}$, the projection of Theorem 1.19 written as a matrix.

Now the picture is complete: every $\mathbf{y}$ splits into a piece in $\mathcal{S}$ and a piece in $\mathcal{S}^{\perp}$.

**Theorem 9.13 (Orthogonal decomposition).** For every subspace $\mathcal{S}$ of $\mathbb{R}^n$:

1. $\mathbb{R}^n = \mathcal{S} \oplus \mathcal{S}^{\perp}$, so $\dim(\mathcal{S}) + \dim(\mathcal{S}^{\perp}) = n$.
2. $(\mathcal{S}^{\perp})^{\perp} = \mathcal{S}$.

*Proof.* (1) Every $\mathbf{y}$ equals $\mathbf{p} + \mathbf{r}$ with $\mathbf{p} \in \mathcal{S}$ and $\mathbf{r} \in \mathcal{S}^{\perp}$ (Theorem 9.11), so $\mathcal{S} + \mathcal{S}^{\perp} = \mathbb{R}^n$. The intersection is $\{\mathbf{0}\}$ by Theorem 9.7, so the sum is direct, and the dimensions add (Chapter 8). (2) A vector of $\mathcal{S}$ is orthogonal to every vector of $\mathcal{S}^{\perp}$, so $\mathcal{S} \subseteq (\mathcal{S}^{\perp})^{\perp}$. By part (1) applied twice, $\dim(\mathcal{S}^{\perp})^{\perp} = n - (n - \dim\mathcal{S}) = \dim(\mathcal{S})$. A subspace inside another subspace of the same dimension is equal to it (Chapter 6).

$\square$

So the orthogonal complement is a complement in the sense of Chapter 8 whose two pieces are at right angles. In the language of Chapter 8, $\mathbf{P}_{\mathcal{S}}$ is the projector onto $\mathcal{S}$ along $\mathcal{S}^{\perp}$.

> **Recall.** A projector is a square matrix $\mathbf{P}$ with $\mathbf{P}^2 = \mathbf{P}$. It satisfies $\mathbb{R}^n = \mathcal{C}(\mathbf{P}) \oplus \mathcal{N}(\mathbf{P})$ and sends each vector to its $\mathcal{C}(\mathbf{P})$-piece along $\mathcal{N}(\mathbf{P})$. Its trace equals its rank. The projector of Chapter 8 need not be symmetric.

**Theorem 9.14 (Properties of the orthogonal projector).** Let $\mathbf{P} = \mathbf{P}_{\mathcal{S}}$ for a subspace $\mathcal{S}$ of $\mathbb{R}^n$ with $\dim(\mathcal{S}) = k$.

1. $\mathbf{P}' = \mathbf{P}$ and $\mathbf{P}^2 = \mathbf{P}$.
2. $\mathcal{C}(\mathbf{P}) = \mathcal{S}$ and $\mathcal{N}(\mathbf{P}) = \mathcal{S}^{\perp}$.
3. $\mathbf{I} - \mathbf{P} = \mathbf{P}_{\mathcal{S}^{\perp}}$.
4. $\operatorname{tr}(\mathbf{P}) = \operatorname{rank}(\mathbf{P}) = k$.
5. $\lVert\mathbf{P}\mathbf{y}\rVert \le \lVert\mathbf{y}\rVert$ for every $\mathbf{y}$.
6. Conversely, if a matrix $\mathbf{M}$ satisfies $\mathbf{M}' = \mathbf{M}$ and $\mathbf{M}^2 = \mathbf{M}$, then $\mathbf{M} = \mathbf{P}_{\mathcal{S}}$ for $\mathcal{S} = \mathcal{C}(\mathbf{M})$.

So a projector of Chapter 8 is orthogonal exactly when it is symmetric.

*Proof.* Write $\mathbf{P} = \mathbf{A}(\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'$ as above.

(1) The matrix $\mathbf{A}'\mathbf{A}$ is symmetric, so its inverse is symmetric too. Then $\mathbf{P}' = \mathbf{A}\bigl((\mathbf{A}'\mathbf{A})^{-1}\bigr)'\mathbf{A}' = \mathbf{A}(\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}' = \mathbf{P}$, and

$$
\mathbf{P}^2 = \mathbf{A}(\mathbf{A}'\mathbf{A})^{-1}(\mathbf{A}'\mathbf{A})(\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}' = \mathbf{A}(\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}' = \mathbf{P}
$$

(2) Every $\mathbf{P}\mathbf{y}$ is in $\mathcal{S}$. If $\mathbf{s}$ is in $\mathcal{S}$, its own splitting is $\mathbf{s} = \mathbf{s} + \mathbf{0}$, so $\mathbf{P}\mathbf{s} = \mathbf{s}$. Hence $\mathcal{C}(\mathbf{P}) = \mathcal{S}$. Next, $\mathbf{P}\mathbf{y} = \mathbf{0}$ means $\mathbf{p} = \mathbf{0}$, so $\mathbf{y} = \mathbf{r} \in \mathcal{S}^{\perp}$. Conversely, if $\mathbf{y} \in \mathcal{S}^{\perp}$ then $\mathbf{y} = \mathbf{0} + \mathbf{y}$ is its splitting and $\mathbf{P}\mathbf{y} = \mathbf{0}$. Hence $\mathcal{N}(\mathbf{P}) = \mathcal{S}^{\perp}$.

(3) The vector $(\mathbf{I} - \mathbf{P})\mathbf{y} = \mathbf{r}$ is in $\mathcal{S}^{\perp}$, and $\mathbf{y} - \mathbf{r} = \mathbf{p}$ is in $\mathcal{S} = (\mathcal{S}^{\perp})^{\perp}$ (Theorem 9.13). So $\mathbf{r}$ has the defining property of the orthogonal projection of $\mathbf{y}$ onto $\mathcal{S}^{\perp}$, and Theorem 9.11 says there is only one such vector.

(4) By the cyclic property of the trace, $\operatorname{tr}(\mathbf{A}(\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}') = \operatorname{tr}((\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'\mathbf{A}) = \operatorname{tr}(\mathbf{I}_k) = k$. The rank is $\dim\mathcal{C}(\mathbf{P}) = k$ by (2).

(5) By Theorem 9.11(3), $\lVert\mathbf{y}\rVert^2 = \lVert\mathbf{P}\mathbf{y}\rVert^2 + \lVert(\mathbf{I} - \mathbf{P})\mathbf{y}\rVert^2 \ge \lVert\mathbf{P}\mathbf{y}\rVert^2$.

(6) Let $\mathcal{S} = \mathcal{C}(\mathbf{M})$. For every $\mathbf{y}$, the vector $\mathbf{M}\mathbf{y}$ is in $\mathcal{S}$, and $\mathbf{M}(\mathbf{y} - \mathbf{M}\mathbf{y}) = \mathbf{M}\mathbf{y} - \mathbf{M}^2\mathbf{y} = \mathbf{0}$, so $\mathbf{y} - \mathbf{M}\mathbf{y}$ is in $\mathcal{N}(\mathbf{M})$. Because $\mathbf{M}$ is symmetric, $\mathcal{N}(\mathbf{M}) = \mathcal{N}(\mathbf{M}') = \mathcal{C}(\mathbf{M})^{\perp}$ by Theorem 9.7(4). So $\mathbf{M}\mathbf{y}$ is a vector of $\mathcal{S}$ whose residual is orthogonal to $\mathcal{S}$, and Theorem 9.11 says $\mathbf{M}\mathbf{y}$ is the orthogonal projection of $\mathbf{y}$. This holds for every $\mathbf{y}$, so $\mathbf{M} = \mathbf{P}_{\mathcal{S}}$.

$\square$

Symmetry is what distinguishes the orthogonal projector from the oblique projectors of Chapter 8. The matrix $\begin{bmatrix} 1 & -1 \\ 0 & 0 \end{bmatrix}$ of that chapter is idempotent but not symmetric, so it does not project at right angles (it can lengthen a vector, Exercise 9.8), while $\operatorname{diag}(1, 0)$ with the same column space is symmetric and is the orthogonal projector onto it.

**Example 9.15 (A hand computation).** Take $\mathbf{A}$ and $\mathcal{S}$ from Example 9.8 and $\mathbf{y} = (1, 2, 4)'$. The Gram matrix and its inverse are

$$
\mathbf{A}'\mathbf{A} = \begin{bmatrix} 3 & 3 \\ 3 & 5 \end{bmatrix},
\qquad
(\mathbf{A}'\mathbf{A})^{-1} = \frac{1}{6}\begin{bmatrix} 5 & -3 \\ -3 & 3 \end{bmatrix}
$$

since $3 \cdot 5 - 3 \cdot 3 = 6$ (the $2 \times 2$ inverse formula of Section 3.6). Multiply on the left by $\mathbf{A}$ and on the right by $\mathbf{A}'$:

$$
\mathbf{P}_{\mathcal{S}} = \frac{1}{6}\begin{bmatrix} 5 & -3 \\ 2 & 0 \\ -1 & 3 \end{bmatrix}\begin{bmatrix} 1 & 1 & 1 \\ 0 & 1 & 2 \end{bmatrix}
= \frac{1}{6}\begin{bmatrix} 5 & 2 & -1 \\ 2 & 2 & 2 \\ -1 & 2 & 5 \end{bmatrix}
$$

The matrix is symmetric. Its trace is $(5 + 2 + 5)/6 = 2 = \dim(\mathcal{S})$. Idempotence holds because the square of the integer matrix in braces, call it $\mathbf{M}$, has first row $(30, 12, -6)$, second row $(12, 12, 12)$, and third row $(-6, 12, 30)$, which is $6\mathbf{M}$, so $\mathbf{P}_{\mathcal{S}}^2 = 6\mathbf{M}/36 = \mathbf{P}_{\mathcal{S}}$. The projection and the residual are

$$
\mathbf{p} = \mathbf{P}_{\mathcal{S}}\mathbf{y} = \frac{1}{6}\begin{bmatrix} 5 + 4 - 4 \\ 2 + 4 + 8 \\ -1 + 4 + 20 \end{bmatrix} = \frac{1}{6}\begin{bmatrix} 5 \\ 14 \\ 23 \end{bmatrix},
\qquad
\mathbf{r} = \mathbf{y} - \mathbf{p} = \frac{1}{6}\begin{bmatrix} 1 \\ -2 \\ 1 \end{bmatrix}
$$

The residual is a multiple of $(1, -2, 1)'$, the basis of $\mathcal{S}^{\perp}$ found in Example 9.8, and $\mathbf{A}'\mathbf{r} = \mathbf{0}$. Pythagoras: $\lVert\mathbf{p}\rVert^2 + \lVert\mathbf{r}\rVert^2 = 125/6 + 1/6 = 21 = \lVert\mathbf{y}\rVert^2$, and the distance from $\mathbf{y}$ to the plane is $\lVert\mathbf{r}\rVert = 1/\sqrt{6} \approx 0.408$. Also $\mathbf{I} - \mathbf{P}_{\mathcal{S}} = \mathbf{u}\mathbf{u}'/\mathbf{u}'\mathbf{u}$ for $\mathbf{u} = (1, -2, 1)'$, the projector onto the line $\mathcal{S}^{\perp}$ (Theorem 9.14(3)).

```python
def proj_matrix(A):
    """Orthogonal projector onto C(A); A needs independent columns."""
    return A @ np.linalg.solve(A.T @ A, A.T)


A = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
y = np.array([1.0, 2.0, 4.0])
P = proj_matrix(A)
print(6 * P)
print(np.allclose(P, P.T), np.allclose(P @ P, P), np.trace(P))
p = P @ y
r = y - p
print(6 * p, 6 * r, A.T @ r)
print(p @ p, r @ r, y @ y)
u3 = np.array([1.0, -2.0, 1.0])
print(np.allclose(np.eye(3) - P, np.outer(u3, u3) / (u3 @ u3)))
```

The output reproduces $6\mathbf{P}_{\mathcal{S}}$, $6\mathbf{p} = (5, 14, 23)'$, $6\mathbf{r} = (1, -2, 1)'$, and the squared lengths $20.833$, $0.167$, and $21$.

### 9.3.1 The Five Students, Projected

Use the five students of Chapter 1 and let $\mathcal{S}$ be the column space of $\mathbf{A} = [\mathbf{1}\ \ \mathbf{x}]$, where $\mathbf{x} = (2, 3, 5, 6, 9)'$ holds the hours. A vector in $\mathcal{S}$ has the form $c_0\mathbf{1} + c_1\mathbf{x}$, the fitted values of a straight line. The Gram matrix and the right side are

$$
\mathbf{A}'\mathbf{A} = \begin{bmatrix} 5 & 25 \\ 25 & 155 \end{bmatrix},
\qquad
\mathbf{A}'\mathbf{y} = \begin{bmatrix} 340 \\ 1824 \end{bmatrix}
$$

with $\mathbf{y} = (60, 55, 72, 66, 87)'$ the scores. Since $5 \cdot 155 - 25^2 = 150$, solving $\mathbf{A}'\mathbf{A}\mathbf{c} = \mathbf{A}'\mathbf{y}$ gives

$$
\mathbf{c} = \frac{1}{150}\begin{bmatrix} 155 & -25 \\ -25 & 5 \end{bmatrix}\begin{bmatrix} 340 \\ 1824 \end{bmatrix}
= \frac{1}{150}\begin{bmatrix} 7100 \\ 620 \end{bmatrix}
\approx \begin{bmatrix} 47.333 \\ 4.133 \end{bmatrix}
$$

The slope $4.133 = 124/30$ is the number found in Chapter 1 by projecting the centered scores onto the centered hours. The residual $\mathbf{r} = \mathbf{y} - \mathbf{A}\mathbf{c}$ satisfies $\mathbf{A}'\mathbf{r} = \mathbf{0}$, which says two things at once: $\mathbf{1}'\mathbf{r} = 0$, so the residuals add to zero, and $\mathbf{x}'\mathbf{r} = 0$, so the residuals are orthogonal to the hours. Chapter 10 builds regression on this projection.

```python
X = np.column_stack([one, hours])
coef = np.linalg.solve(X.T @ X, X.T @ score)
fit = X @ coef
res = score - fit
print(coef)
print(fit)
print(res, X.T @ res)
print(fit @ fit, res @ res, score @ score)
print(np.trace(proj_matrix(X)))
```

The coefficients are $47.333$ and $4.133$. The fitted values are $55.6$, $59.733$, $68$, $72.133$, and $84.533$, and the residuals are $4.4$, $-4.733$, $4$, $-6.133$, and $2.467$. Both entries of $\mathbf{X}'\mathbf{r}$ are zero up to rounding. The squared lengths satisfy $23632.533 + 101.467 = 23734$, which is Theorem 9.11(3), and the trace of the projector is 2, the number of columns.

One shortcut is worth knowing now. If the columns of $\mathbf{A}$ are orthonormal, then $\mathbf{A}'\mathbf{A} = \mathbf{I}$ and the formula collapses to $\mathbf{P}_{\mathcal{S}} = \mathbf{A}\mathbf{A}'$, so $\mathbf{p} = \sum_j (\mathbf{a}_{\ast j}'\mathbf{y})\,\mathbf{a}_{\ast j}$: the projection is the sum of the projections onto the separate columns, with no matrix to invert. Chapter 11 shows how to manufacture an orthonormal basis for any subspace.

---

## 9.4 Row Rank Equals Column Rank: A Proof Using Orthogonality

Chapter 7 proved that the number of independent rows of a matrix equals the number of independent columns, by counting the pivots in the reduced echelon form. That proof works, and it also yields bases. This section gives a second proof that uses the geometry of Section 9.2 and no elimination. Its payoff is the picture it draws: the rows are orthogonal to the null space, and the dimensions add up because the two spaces are orthogonal complements.

**Theorem 9.16 (Row rank equals column rank).** For every real $m \times n$ matrix $\mathbf{A}$, $\operatorname{rank}(\mathbf{A}') = \operatorname{rank}(\mathbf{A})$.

*Proof.* We show that $\mathcal{N}(\mathbf{A})$ is the orthogonal complement of the row space $\mathcal{C}(\mathbf{A}')$. Theorem 9.7(4) applied to the matrix $\mathbf{A}'$ (which has $n$ rows) says that $\mathcal{C}(\mathbf{A}')^{\perp} = \mathcal{N}((\mathbf{A}')') = \mathcal{N}(\mathbf{A})$. In words, $\mathbf{x}$ is orthogonal to every row of $\mathbf{A}$ exactly when $\mathbf{A}\mathbf{x} = \mathbf{0}$, since entry $i$ of $\mathbf{A}\mathbf{x}$ is the dot product of row $i$ with $\mathbf{x}$.

Now apply Theorem 9.13 to the subspace $\mathcal{C}(\mathbf{A}')$ of $\mathbb{R}^n$:

$$
\dim\mathcal{C}(\mathbf{A}') + \dim\mathcal{N}(\mathbf{A}) = n
$$

The rank-nullity theorem of Chapter 7, applied to $\mathbf{A}$, says $\dim\mathcal{C}(\mathbf{A}) + \dim\mathcal{N}(\mathbf{A}) = n$. Subtracting the two equations gives $\dim\mathcal{C}(\mathbf{A}') = \dim\mathcal{C}(\mathbf{A})$.

$\square$

The argument is not circular: the proof of rank-nullity in Chapter 7 does not use the equality of row and column rank, and neither do Lemma 9.10 and Theorems 9.11 and 9.13. The orthogonality proof says the row space is whatever the null space leaves over at right angles, so it has dimension $n - \operatorname{nullity}$, which is the rank. Exercise 9.12 gives a third proof, from the equation $\mathcal{N}(\mathbf{A}'\mathbf{A}) = \mathcal{N}(\mathbf{A})$ of Lemma 9.10.

```python
rng = np.random.default_rng(94)
for m, n, r in [(6, 4, 2), (3, 8, 3), (7, 7, 5), (5, 9, 1)]:
    M = rng.normal(size=(m, r)) @ rng.normal(size=(r, n))
    rows = np.linalg.matrix_rank(M.T)
    N = null_basis(M)
    print(m, n, np.linalg.matrix_rank(M), rows, N.shape[1], n - rows)
    print(np.allclose(M @ N, 0))
```

Each test matrix has rank $r$ with probability 1. The ranks of $\mathbf{M}$ and $\mathbf{M}'$ agree, the null space has dimension $n$ minus the rank, and `M @ N` is zero, so every row is orthogonal to every null vector.

---

## 9.5 The Fundamental Theorem of Linear Algebra

Figure 7.1 of Chapter 7 drew the four fundamental subspaces of a matrix with small squares marking right angles, and the text promised to prove that the squares belong there. We now have the tools.

> **Recall.** For an $m \times n$ matrix $\mathbf{A}$ of rank $r$, the column space and the left null space live in $\mathbb{R}^m$ with dimensions $r$ and $m - r$. The row space and the null space live in $\mathbb{R}^n$ with dimensions $r$ and $n - r$. The rank-nullity theorem says $r + (n - r) = n$.

**Theorem 9.17 (The Fundamental Theorem of Linear Algebra).** Let $\mathbf{A}$ be a real $m \times n$ matrix of rank $r$.

1. In $\mathbb{R}^n$, $\mathcal{N}(\mathbf{A}) = \mathcal{C}(\mathbf{A}')^{\perp}$ and $\mathcal{C}(\mathbf{A}') = \mathcal{N}(\mathbf{A})^{\perp}$. Hence $\mathbb{R}^n = \mathcal{C}(\mathbf{A}') \oplus \mathcal{N}(\mathbf{A})$, with dimensions $r$ and $n - r$.
2. In $\mathbb{R}^m$, $\mathcal{N}(\mathbf{A}') = \mathcal{C}(\mathbf{A})^{\perp}$ and $\mathcal{C}(\mathbf{A}) = \mathcal{N}(\mathbf{A}')^{\perp}$. Hence $\mathbb{R}^m = \mathcal{C}(\mathbf{A}) \oplus \mathcal{N}(\mathbf{A}')$, with dimensions $r$ and $m - r$.
3. Every $\mathbf{x}$ in $\mathbb{R}^n$ splits in exactly one way as $\mathbf{x} = \mathbf{x}_r + \mathbf{x}_n$ with $\mathbf{x}_r \in \mathcal{C}(\mathbf{A}')$ and $\mathbf{x}_n \in \mathcal{N}(\mathbf{A})$, the two pieces are orthogonal, and $\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{x}_r$. The map $\mathbf{x}_r \mapsto \mathbf{A}\mathbf{x}_r$ is a one-to-one correspondence from $\mathcal{C}(\mathbf{A}')$ onto $\mathcal{C}(\mathbf{A})$.

*Proof.* (1) The first equation is the one shown in the proof of Theorem 9.16. Taking orthogonal complements and using Theorem 9.13(2) gives $\mathcal{N}(\mathbf{A})^{\perp} = (\mathcal{C}(\mathbf{A}')^{\perp})^{\perp} = \mathcal{C}(\mathbf{A}')$. Theorem 9.13(1) gives the direct sum, and the dimensions are $r$ (Section 9.4, or Chapter 7) and $n - r$ (rank-nullity).

(2) Apply part (1) to $\mathbf{A}'$, whose row space is $\mathcal{C}(\mathbf{A})$ and whose null space is $\mathcal{N}(\mathbf{A}')$.

(3) The splitting and the orthogonality come from part (1). For any $\mathbf{x}$, $\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{x}_r + \mathbf{A}\mathbf{x}_n = \mathbf{A}\mathbf{x}_r$ because $\mathbf{A}\mathbf{x}_n = \mathbf{0}$. So every vector $\mathbf{A}\mathbf{x}$ of $\mathcal{C}(\mathbf{A})$ equals $\mathbf{A}\mathbf{x}_r$ for some $\mathbf{x}_r$ in the row space, which means the map is onto. If $\mathbf{x}_r$ and $\tilde{\mathbf{x}}_r$ are in $\mathcal{C}(\mathbf{A}')$ and $\mathbf{A}\mathbf{x}_r = \mathbf{A}\tilde{\mathbf{x}}_r$, then $\mathbf{x}_r - \tilde{\mathbf{x}}_r$ is in $\mathcal{C}(\mathbf{A}') \cap \mathcal{N}(\mathbf{A}) = \{\mathbf{0}\}$, so $\mathbf{x}_r = \tilde{\mathbf{x}}_r$, which means the map is one-to-one.

$\square$

In words: $\mathbf{A}$ ignores the part of $\mathbf{x}$ in its null space and sends the part in the row space to the column space without loss. Chapter 13 uses this correspondence to define a generalized inverse that undoes it.

**Example 9.18 (The four subspaces of a $3 \times 4$ matrix).** Take the matrix of Chapter 7,

$$
\mathbf{A} = \begin{bmatrix} 1 & 2 & 1 & 0 \\ 2 & 4 & 0 & -2 \\ 3 & 6 & 1 & -2 \end{bmatrix}
$$

with rank 2. Chapter 7 found bases: $(1, 2, 0, -1)'$ and $(0, 0, 1, 1)'$ for the row space, $(-2, 1, 0, 0)'$ and $(1, 0, -1, 1)'$ for the null space, $(1, 2, 3)'$ and $(1, 0, 1)'$ for the column space, and $(-1, -1, 1)'$ for the left null space. The theorem says each row-space vector is orthogonal to each null vector. For instance $(1, 2, 0, -1)\cdot(-2, 1, 0, 0) = 0$ and $(1, 2, 0, -1)\cdot(1, 0, -1, 1) = 0$, and the other two row-null pairs and the two column-left-null pairs in $\mathbb{R}^3$ are checked the same way (the code below checks them all). The dimensions are $2 + 2 = 4 = n$ and $2 + 1 = 3 = m$.

Now split $\mathbf{x} = (1, 1, 1, 1)'$. Let $\mathbf{B}$ have the two row-space basis vectors as columns, so $\mathbf{B}'\mathbf{B} = \begin{bmatrix} 6 & -1 \\ -1 & 2 \end{bmatrix}$ with determinant 11 and $\mathbf{B}'\mathbf{x} = (2, 2)'$. Then

$$
\mathbf{c} = \frac{1}{11}\begin{bmatrix} 2 & 1 \\ 1 & 6 \end{bmatrix}\begin{bmatrix} 2 \\ 2 \end{bmatrix} = \frac{1}{11}\begin{bmatrix} 6 \\ 14 \end{bmatrix},
\qquad
\mathbf{x}_r = \mathbf{B}\mathbf{c} = \frac{1}{11}\begin{bmatrix} 6 \\ 12 \\ 14 \\ 8 \end{bmatrix},
\qquad
\mathbf{x}_n = \mathbf{x} - \mathbf{x}_r = \frac{1}{11}\begin{bmatrix} 5 \\ -1 \\ -3 \\ 3 \end{bmatrix}
$$

and $\mathbf{A}\mathbf{x}_n = \mathbf{0}$: its three entries are $(5 - 2 - 3 + 0)/11$, $(10 - 4 + 0 - 6)/11$, and $(15 - 6 - 3 - 6)/11$. Also $\mathbf{A}\mathbf{x} = (4, 4, 8)'$ and $\mathbf{A}\mathbf{x}_r = (44, 44, 88)'/11 = (4, 4, 8)'$, as part (3) says.

```python
A = np.array([[1, 2, 1, 0], [2, 4, 0, -2], [3, 6, 1, -2]], dtype=float)
row_b = np.array([[1, 2, 0, -1], [0, 0, 1, 1]], dtype=float).T
null_b = np.array([[-2, 1, 0, 0], [1, 0, -1, 1]], dtype=float).T
left_b = np.array([[-1.0], [-1.0], [1.0]])
print(row_b.T @ null_b, A[:, [0, 2]].T @ left_b)
xv = np.ones(4)
x_r = proj_matrix(row_b) @ xv
print(11 * x_r, 11 * (xv - x_r), A @ xv, A @ x_r)
```

The two products are zero blocks, $11\mathbf{x}_r = (6, 12, 14, 8)'$, $11\mathbf{x}_n = (5, -1, -3, 3)'$, and $\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{x}_r = (4, 4, 8)'$.

Part (2) also settles which right sides $\mathbf{b}$ can be reached: $\mathbf{A}\mathbf{x} = \mathbf{b}$ has a solution exactly when $\mathbf{b}$ is orthogonal to the left null space. Here that is the single condition $-b_1 - b_2 + b_3 = 0$, the relation "row 3 equals row 1 plus row 2" of Chapter 7. The vector $(4, 4, 8)'$ passes the test.

Figure 9.2 shows the theorem for the smallest interesting case, a rank-1 matrix.

![Figure 9.2. The four subspaces of $\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 3 & 6 \end{bmatrix}$. Left, the input space: the row space is the line through $(1, 2)'$, the null space is the perpendicular line through $(-2, 1)'$, and the vector $\mathbf{x} = (3, 1)'$ splits into $\mathbf{x}_r = (1, 2)'$ and $\mathbf{x}_n = (2, -1)'$. Right, the output space: the column space is the line through $(1, 3)'$, the left null space is the perpendicular line through $(3, -1)'$, and $\mathbf{A}\mathbf{x} = (5, 15)'$ lies on the column space.](../figures/ch09/fig_9_2_four_subspaces.png)

In regression, let $\mathbf{X}$ be an $n \times p$ design matrix of rank $p$. Then $\mathbb{R}^n = \mathcal{C}(\mathbf{X}) \oplus \mathcal{N}(\mathbf{X}')$: the fitted values live in the first piece (dimension $p$) and the residual vector lives in the second (dimension $n - p$), because it is orthogonal to every column of $\mathbf{X}$. For the five students the residual vector is confined to a three-dimensional subspace of $\mathbb{R}^5$. This is the geometry behind the "$n - p$ degrees of freedom for error" that appears in Chapter 10.

---

## 9.6 Python Lab: Projecting a Vector and Checking the Right Angle

This lab runs the properties of Theorem 9.14 on a random example, compares the projector with two library routes, and draws the two figures.

### 9.6.1 Random Checks and Library Comparisons

Project a random vector in $\mathbb{R}^8$ onto the column space of a random $8 \times 3$ matrix. A random matrix has independent columns with probability 1, so the formula applies.

```python
rng = np.random.default_rng(96)
A = rng.normal(size=(8, 3))
y = rng.normal(size=8)
P = proj_matrix(A)
p = P @ y
r = y - p
print(np.abs(A.T @ r).max() < 1e-12)
print(np.allclose(P, P.T), np.allclose(P @ P, P), np.trace(P))
print(np.isclose(p @ p + r @ r, y @ y))

# no point of the column space is closer to y than p is
best = np.linalg.norm(r)
dists = [np.linalg.norm(y - A @ rng.normal(size=3)) for _ in range(2000)]
print(best < min(dists), best, min(dists))
```

The residual is orthogonal to every column, the projector is symmetric and idempotent with trace 3, Pythagoras holds, and none of 2000 random points of the column space is closer to $\mathbf{y}$ than $\mathbf{p}$ (the closest random point is at distance $2.449$, against $2.438$ for $\mathbf{p}$).

Two library routes give the same answer. The routine `np.linalg.lstsq` minimizes $\lVert\mathbf{y} - \mathbf{A}\mathbf{c}\rVert$ over $\mathbf{c}$, which by Theorem 9.11 means $\mathbf{A}\mathbf{c} = \mathbf{p}$. The singular value decomposition (Chapter 18) returns an orthonormal basis of $\mathcal{C}(\mathbf{A})$, and for an orthonormal basis the projector is the basis times its transpose (end of Section 9.3).

```python
coef = np.linalg.lstsq(A, y, rcond=None)[0]
print(np.allclose(A @ coef, p))

basis = np.linalg.svd(A, full_matrices=False)[0]
print(np.allclose(basis.T @ basis, np.eye(3)))
print(np.allclose(basis @ basis.T, P))
```

All three comparisons print `True`.

### 9.6.2 Drawing the Figures

The code draws Figures 9.1 and 9.2. The helper `plane` shades the plane of Example 9.8, and `arrow` draws a vector in the plane.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

Path("figures/ch09").mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GRAY = "#1f77b4", "#d95f02", "#666666"

# Figure 9.1: orthogonal projection onto the plane of Example 9.8
a1 = np.array([1.0, 1.0, 1.0])
a2 = np.array([0.0, 1.0, 2.0])
nrm = np.array([1.0, -2.0, 1.0])
y = np.array([3.0, -1.0, 2.0])
A = np.column_stack([a1, a2])
p = proj_matrix(A) @ y
fig = plt.figure(figsize=(6.5, 5.5))
ax = fig.add_subplot(projection="3d")
s, t = np.meshgrid([-0.5, 2.3], [-1.0, 1.0])
pts = s[..., None] * a1 + t[..., None] * a2
ax.plot_surface(pts[..., 0], pts[..., 1], pts[..., 2], color=BLUE,
                alpha=0.18, linewidth=0)
ax.plot(*np.array([-0.8 * nrm, 1.0 * nrm]).T, color=ORANGE, lw=1,
        alpha=0.6)
for v, start, col, ls in [(y, (0, 0, 0), "black", "-"),
                          (p, (0, 0, 0), BLUE, "-"),
                          (y - p, tuple(p), ORANGE, "--")]:
    ax.quiver(*start, *v, color=col, lw=2, arrow_length_ratio=0.08,
              linestyle=ls)
ax.text(*(y + 0.12), "$\\mathbf{y}$", fontsize=12)
ax.text(*(p + 0.12), "$\\mathbf{p}$", color=BLUE, fontsize=12)
ax.text(*(p + 0.55 * (y - p) + np.array([0.25, 0, 0])), "$\\mathbf{r}$",
        color=ORANGE, fontsize=12)
ax.text(2.0, 0.4, -1.5, "$\\mathcal{S}$", color=BLUE, fontsize=13)
ax.text(*(1.0 * nrm + 0.1), "$\\mathcal{S}^{\\perp}$", color=ORANGE,
        fontsize=13)
ax.set_xlim(-1, 3.5)
ax.set_ylim(-3, 3.5)
ax.set_zlim(-2.5, 4.5)
ax.set_box_aspect((4.5, 6.5, 7))
ax.view_init(elev=45, azim=150)
ax.set_xlabel("first entry")
ax.set_ylabel("second entry")
ax.set_zlabel("third entry")
fig.tight_layout()
fig.savefig("figures/ch09/fig_9_1_projection.png", dpi=150)
plt.close(fig)


# Figure 9.2: the four subspaces of a rank-1 matrix
def arrow(ax, v, color=BLUE, label=None, off=(0.1, 0.1)):
    ax.annotate("", xy=tuple(v), xytext=(0, 0), arrowprops=dict(
        arrowstyle="-|>", color=color, lw=2, shrinkA=0, shrinkB=0))
    if label:
        ax.text(v[0] + off[0], v[1] + off[1], label, color=color,
                fontsize=12)


def square(ax, d1, d2, size):
    d1, d2 = d1 / np.linalg.norm(d1), d2 / np.linalg.norm(d2)
    pts = np.array([size * d1, size * (d1 + d2), size * d2])
    ax.plot(pts[:, 0], pts[:, 1], color="black", lw=1)


def panel(ax, lim, title, d1, d2):
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.axhline(0, color=GRAY, lw=0.6)
    ax.axvline(0, color=GRAY, lw=0.6)
    ax.grid(alpha=0.3)
    ax.set_title(title, fontsize=11)
    for d, col in [(d1, BLUE), (d2, ORANGE)]:
        ax.plot(*np.array([-lim * d, lim * d]).T / np.abs(d).max(),
                color=col, lw=5, alpha=0.25)


A2 = np.array([[1.0, 2.0], [3.0, 6.0]])
row_d, null_d = np.array([1.0, 2.0]), np.array([-2.0, 1.0])
col_d, left_d = np.array([1.0, 3.0]), np.array([3.0, -1.0])
xx = np.array([3.0, 1.0])
xr = (xx @ row_d) / (row_d @ row_d) * row_d
xn = xx - xr
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
panel(axes[0], 4.2, "Input space: row space (blue), null space (orange)",
      row_d, null_d)
arrow(axes[0], xx, color="black", label="x")
arrow(axes[0], xr, color=BLUE, label="$x_r$", off=(-0.5, 0.1))
arrow(axes[0], xn, color=ORANGE, label="$x_n$", off=(0.1, -0.4))
square(axes[0], row_d, null_d, 0.35)
panel(axes[1], 16, "Output space: column space (blue), left null (orange)",
      col_d, left_d)
arrow(axes[1], A2 @ xx, color="black", label="Ax", off=(0.5, 0.0))
square(axes[1], col_d, left_d, 1.5)
fig.tight_layout()
fig.savefig("figures/ch09/fig_9_2_four_subspaces.png", dpi=150)
plt.close(fig)
```

Open the two PNG files in `figures/ch09/` and compare them with the text: the residual parallel to the normal line in Figure 9.1, and the two right angles in Figure 9.2.

---

## Exercises

### Math Exercises

#### Warm-Up

**9.1.** Let $\mathbf{u} = (1, -1, 2)'$, $\mathbf{v} = (2, 0, -1)'$, and $\mathbf{w} = (1, 3, 1)'$. Which pairs among them are orthogonal? For an orthogonal pair, check the Pythagorean identity $\lVert\mathbf{a} + \mathbf{b}\rVert^2 = \lVert\mathbf{a}\rVert^2 + \lVert\mathbf{b}\rVert^2$.

**9.2.** Find a basis for $\mathcal{S}^{\perp}$ when $\mathcal{S}$ is spanned by $(1, 1, 0)'$ and $(0, 1, 1)'$ in $\mathbb{R}^3$, and check that your basis vector is orthogonal to both.

**9.3.** Let $\mathcal{S}$ be the line through $\mathbf{x} = (3, 4)'$ in $\mathbb{R}^2$. Find $\mathbf{P}_{\mathcal{S}}$, show that it is symmetric and idempotent with trace 1, and compute the projection and the residual of $\mathbf{y} = (7, 1)'$.

**9.4.** Let $\mathbf{A} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}$. Compute $\mathbf{A}'\mathbf{A}$, its inverse, and the projector $\mathbf{P}_{\mathcal{S}}$ onto $\mathcal{S} = \mathcal{C}(\mathbf{A})$. Then project $\mathbf{y} = (3, 0, 0)'$ and verify that the residual is orthogonal to both columns of $\mathbf{A}$.

**9.5.** True or false, with a one-line justification each. (a) If $\mathbf{x} \perp \mathbf{y}$ and $\mathbf{y} \perp \mathbf{z}$, then $\mathbf{x} \perp \mathbf{z}$. (b) For every subspace $\mathcal{S}$, $\mathcal{S} \cap \mathcal{S}^{\perp} = \{\mathbf{0}\}$. (c) Every idempotent matrix is symmetric. (d) A $5 \times 8$ matrix of rank 3 has a left null space of dimension 2 and a null space of dimension 5.

#### Core

**9.6.** Let $\mathbf{A}$ have the orthonormal columns $\mathbf{a}_1 = \tfrac{1}{2}(1, 1, 1, 1)'$ and $\mathbf{a}_2 = \tfrac{1}{2}(1, 1, -1, -1)'$. Show that $\mathbf{A}'\mathbf{A} = \mathbf{I}_2$ and that $\mathbf{P}_{\mathcal{S}} = \mathbf{A}\mathbf{A}'$ for $\mathcal{S} = \mathcal{C}(\mathbf{A})$. Compute the projection and residual of $\mathbf{y} = (4, 2, 0, 2)'$ using $\mathbf{p} = (\mathbf{a}_1'\mathbf{y})\mathbf{a}_1 + (\mathbf{a}_2'\mathbf{y})\mathbf{a}_2$, and verify $\mathbf{r} \perp \mathbf{a}_1$ and $\mathbf{r} \perp \mathbf{a}_2$.

**9.7.** Let $\mathbf{A}$ and $\mathbf{B}$ both have independent columns and the same column space $\mathcal{S}$. Show that $\mathbf{A}(\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}' = \mathbf{B}(\mathbf{B}'\mathbf{B})^{-1}\mathbf{B}'$. (Hint: use the characterization of $\mathbf{p}$ in Theorem 9.11(1), which does not mention a basis.)

**9.8.** The matrix $\mathbf{P} = \begin{bmatrix} 1 & -1 \\ 0 & 0 \end{bmatrix}$ satisfies $\mathbf{P}^2 = \mathbf{P}$. Show that it is not symmetric, find a vector $\mathbf{x}$ with $\lVert\mathbf{P}\mathbf{x}\rVert > \lVert\mathbf{x}\rVert$, and say which part of Theorem 9.14 this contradicts if $\mathbf{P}$ were an orthogonal projector. Then find the orthogonal projector onto $\mathcal{C}(\mathbf{P})$.

**9.9.** Let $\mathcal{T} \subseteq \mathcal{S}$ be subspaces of $\mathbb{R}^n$. Show that $\mathbf{P}_{\mathcal{S}}\mathbf{P}_{\mathcal{T}} = \mathbf{P}_{\mathcal{T}}\mathbf{P}_{\mathcal{S}} = \mathbf{P}_{\mathcal{T}}$. Say in words what this means for projecting first onto a small subspace and then onto a large one.

**9.10.** Let $\mathbf{A} = \begin{bmatrix} 1 & 2 & 1 \\ 2 & 4 & 3 \end{bmatrix}$. Find the rank and a basis of each of the four fundamental subspaces, verify that the row space and the null space are orthogonal, and split $\mathbf{x} = (1, 0, 0)'$ as $\mathbf{x}_r + \mathbf{x}_n$ with $\mathbf{x}_r \in \mathcal{C}(\mathbf{A}')$ and $\mathbf{x}_n \in \mathcal{N}(\mathbf{A})$. Check that $\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{x}_r$.

**9.11.** Prove that $\mathbf{A}\mathbf{x} = \mathbf{b}$ has a solution if and only if $\mathbf{y}'\mathbf{b} = 0$ for every $\mathbf{y} \in \mathcal{N}(\mathbf{A}')$. Apply this to $\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 2 & 4 \\ 3 & 6 \end{bmatrix}$ with $\mathbf{b} = (1, 2, 3)'$ and with $\mathbf{b} = (1, 2, 4)'$.

**9.12.** (A third proof of row rank equals column rank.) Use $\mathcal{N}(\mathbf{A}'\mathbf{A}) = \mathcal{N}(\mathbf{A})$ from Lemma 9.10 and the rank-nullity theorem to show $\operatorname{rank}(\mathbf{A}'\mathbf{A}) = \operatorname{rank}(\mathbf{A})$. Show also that $\mathcal{C}(\mathbf{A}'\mathbf{A}) \subseteq \mathcal{C}(\mathbf{A}')$, and deduce $\operatorname{rank}(\mathbf{A}) \le \operatorname{rank}(\mathbf{A}')$. Then apply the result to $\mathbf{A}'$.

#### Stretch

**9.13.** Let $\mathcal{S}$ and $\mathcal{T}$ be subspaces of $\mathbb{R}^n$ such that every vector of $\mathcal{S}$ is orthogonal to every vector of $\mathcal{T}$. Prove that $\mathbf{P}_{\mathcal{S}}\mathbf{P}_{\mathcal{T}} = \mathbf{O}$ and that $\mathbf{P}_{\mathcal{S}} + \mathbf{P}_{\mathcal{T}}$ is the orthogonal projector onto $\mathcal{S} + \mathcal{T}$. (Chapter 10 uses this to split sums of squares.)

**9.14.** Let $\mathbf{M} = \mathbf{I}_n - \tfrac{1}{n}\mathbf{1}\mathbf{1}'$. Show that $\mathbf{M}$ is the orthogonal projector onto $\mathbf{1}^{\perp}$, that $\mathbf{M}\mathbf{y}$ is the centered vector $\mathbf{y}_c$, that $\operatorname{rank}(\mathbf{M}) = n - 1$, and that the sample variance of $\mathbf{y}$ is $\mathbf{y}'\mathbf{M}\mathbf{y}/(n - 1)$. Evaluate $\mathbf{y}'\mathbf{M}\mathbf{y}$ for $\mathbf{y} = (60, 55, 72, 66, 87)'$.

**9.15.** Let $\mathbf{A}$ be $n \times k$ with independent columns and let $\mathbf{L} = (\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'$. Show that $\mathbf{L}\mathbf{A} = \mathbf{I}_k$ and $\mathbf{A}\mathbf{L} = \mathbf{P}_{\mathcal{C}(\mathbf{A})}$. Deduce that the weights of Section 9.3 are $\mathbf{c} = \mathbf{L}\mathbf{y}$, and that $\mathbf{c}$ is the only solution of $\mathbf{A}\mathbf{c} = \mathbf{p}$.

**9.16.** Use the Fundamental Theorem to show that $\mathcal{C}(\mathbf{A}'\mathbf{A}) = \mathcal{C}(\mathbf{A}')$ and $\mathcal{N}(\mathbf{A}\mathbf{A}') = \mathcal{N}(\mathbf{A}')$ for every real matrix $\mathbf{A}$. (Hint: $\mathbf{A}'\mathbf{A}$ is symmetric.)

### Coding Exercises

**9.C1.** Using `rng = np.random.default_rng(1)`, generate 200 random matrices $\mathbf{A}$ with a random number of rows from 4 to 12 and a random number of columns from 1 to 3 (standard normal entries), and a random $\mathbf{y}$ of the right length. For each, compute $\mathbf{P}_{\mathcal{C}(\mathbf{A})}$ by the formula and report the largest values over all trials of: the asymmetry $\lvert\mathbf{P} - \mathbf{P}'\rvert$, the idempotence error $\lvert\mathbf{P}^2 - \mathbf{P}\rvert$, the gap between $\operatorname{tr}(\mathbf{P})$ and the number of columns, the size of $\mathbf{A}'\mathbf{r}$, and the Pythagorean gap $\lvert\lVert\mathbf{y}\rVert^2 - \lVert\mathbf{p}\rVert^2 - \lVert\mathbf{r}\rVert^2\rvert$. All five should be near machine precision.

**9.C2.** Simulate a class of $n = 200$ students with seed 5: hours $x_i$ uniform on 0 to 10 (use `rng.uniform`), and scores $y_i = 50 + 4x_i + \varepsilon_i$ with $\varepsilon_i$ standard normal times 5. The true intercept is 50 and the true slope is 4. Project $\mathbf{y}$ onto $\mathcal{C}([\mathbf{1}\ \ \mathbf{x}])$ with the formula of Section 9.3, print the coefficients, compare them with `np.linalg.lstsq`, and show that the residuals sum to zero and are orthogonal to $\mathbf{x}$. State how close the estimates are to the truth.

**9.C3.** Build a design with nearly redundant columns: with seed 3, let $\mathbf{x}$ be 50 standard normal values and $\mathbf{A} = [\mathbf{x}\ \ \mathbf{x} + 10^{-7}\mathbf{z}]$ with $\mathbf{z}$ standard normal. Compute the projector by the formula $\mathbf{A}(\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'$ and by the orthonormal basis `U = np.linalg.svd(A, full_matrices=False)[0]` (projector `U @ U.T`). Print the asymmetry and the idempotence error of each, and the largest entry of the difference of the two projectors. Which route do you trust, and why does the Gram matrix make the formula less accurate?

---

## What Comes Next

This chapter showed that the closest point of a subspace to a vector is found by dropping a perpendicular, and that the matrix doing it is symmetric and idempotent. Chapter 10 puts this to work on regression: the fitted values are the projection of the response onto the column space of the design matrix, the normal equations are the equation $\mathbf{A}'\mathbf{A}\mathbf{c} = \mathbf{A}'\mathbf{y}$ of Section 9.3, and sums of squares are Pythagorean identities. Chapter 11 builds orthonormal bases by Gram-Schmidt, so that the formula for the projector needs no inverse and the computation is numerically safer.
