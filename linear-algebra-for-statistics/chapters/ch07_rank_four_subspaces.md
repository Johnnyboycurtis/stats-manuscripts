# Chapter 7: Rank and the Four Fundamental Subspaces

A table can have more columns than it has information. The hours a student studied and the minutes the same student studied say one thing in two units. Two dummy variables, one for group A and one for group B, together repeat the column of ones. Such a table looks large but holds less than its size suggests, and a regression run on it fails in a specific way: the matrix $\mathbf{X}'\mathbf{X}$ that the normal equations need cannot be inverted. This chapter gives the number that counts the independent information in a matrix, called its rank, and the four subspaces that describe everything a matrix does to vectors.

Chapters 5 and 6 supplied the pieces: the column space and the null space of a matrix, and the dimension of a subspace. Here we put them side by side. The rank-nullity theorem says that their dimensions always add up to the number of columns. Elimination then gives a basis for each of four subspaces, two of which (the row space and the left null space) are new. With those in place we prove how rank behaves under sums, products, and block constructions, factor a matrix into two thin matrices, and see why a computer cannot decide the rank of a nearly redundant table without a judgment about what counts as zero.

By the end you will be able to find the rank, the nullity, and a basis for each of the four subspaces of a small matrix by hand, to prove the standard rank rules, to say exactly which combination of predictors is redundant in a rank-deficient design matrix, and to read `np.linalg.matrix_rank` with the right amount of suspicion.

> **Chapter at a Glance**
>
> - **Rank and nullity (§7.1):** $\operatorname{rank}(\mathbf{A})$ is the dimension of $\mathcal{C}(\mathbf{A})$, and the rank-nullity theorem says $\operatorname{rank}(\mathbf{A}) + \operatorname{nullity}(\mathbf{A}) = n$.
> - **Four subspaces (§7.2):** $\mathcal{C}(\mathbf{A})$, $\mathcal{N}(\mathbf{A})$, $\mathcal{C}(\mathbf{A}')$, and $\mathcal{N}(\mathbf{A}')$ have dimensions $r$, $n - r$, $r$, and $m - r$, and the reduced echelon form gives a basis for each.
> - **Invertibility and rank rules (§7.3):** A square matrix is invertible exactly when its rank is full, rank rules bound $\operatorname{rank}(\mathbf{A}\mathbf{B})$ and $\operatorname{rank}(\mathbf{A} + \mathbf{B})$, and $\operatorname{rank}(\mathbf{X}'\mathbf{X}) = \operatorname{rank}(\mathbf{X})$.
> - **Factorizations (§7.4):** Every matrix of rank $r$ is a product of an $m \times r$ and an $r \times n$ matrix, and is equivalent to a block of $\mathbf{I}_r$ padded with zeros.
> - **Partitioned matrices (§7.5):** The rank of a block matrix, and the Schur complement as a rank counter.
> - **Rank in practice (§7.6):** Floating-point rank needs a tolerance, and the singular values of Chapter 18 supply it.
> - **Lab (§7.7):** The four subspaces by code, a collinear regression, and a numerical check of every rule.

---

## 7.1 Rank and Nullity, and the Rank-Nullity Theorem

Look at this $3 \times 4$ matrix:

$$
\mathbf{A} = \begin{bmatrix} 1 & 2 & 1 & 0 \\ 2 & 4 & 0 & -2 \\ 3 & 6 & 1 & -2 \end{bmatrix}
$$

It has twelve entries, but they are not twelve independent pieces of information. The second column is twice the first, the fourth column is the third minus the first, and the third row is the sum of the first two. The question of this section is how to count what is left once the redundancy is removed.

> **Recall.** From Chapters 5 and 6 we use three facts. A subspace has a dimension, the common size of all its bases. A set of independent vectors inside a subspace can be extended to a basis of it, and a set that spans a subspace contains a basis of it, so a subspace spanned by $k$ vectors has dimension at most $k$. If $\mathcal{S} \subseteq \mathcal{T}$ then $\dim(\mathcal{S}) \le \dim(\mathcal{T})$, and equal dimensions force $\mathcal{S} = \mathcal{T}$.

**Definition 7.1 (Rank and nullity).** Let $\mathbf{A}$ be an $m \times n$ matrix. The *rank* of $\mathbf{A}$ is the dimension of its column space, $\operatorname{rank}(\mathbf{A}) = \dim(\mathcal{C}(\mathbf{A}))$. The *nullity* of $\mathbf{A}$ is the dimension of its null space, $\operatorname{nullity}(\mathbf{A}) = \dim(\mathcal{N}(\mathbf{A}))$.

The rank counts how many columns do independent work. The nullity counts how many independent ways there are to combine the columns and get zero, that is, how many independent redundancies the columns contain.

**Example 7.2.** For the matrix $\mathbf{A}$ above, write $\mathbf{a}_{\ast 1}, \dots, \mathbf{a}_{\ast 4}$ for its columns. We have $\mathbf{a}_{\ast 2} = 2\mathbf{a}_{\ast 1}$ and $\mathbf{a}_{\ast 4} = \mathbf{a}_{\ast 3} - \mathbf{a}_{\ast 1}$. So every column is a combination of $\mathbf{a}_{\ast 1}$ and $\mathbf{a}_{\ast 3}$, and these two are independent because neither is a multiple of the other. They form a basis of $\mathcal{C}(\mathbf{A})$, so $\operatorname{rank}(\mathbf{A}) = 2$.

Each relation among the columns is a vector in the null space. The relation $2\mathbf{a}_{\ast 1} - \mathbf{a}_{\ast 2} = \mathbf{0}$ says $\mathbf{A}\mathbf{x} = \mathbf{0}$ for $\mathbf{x} = (2, -1, 0, 0)'$, and $\mathbf{a}_{\ast 4} - \mathbf{a}_{\ast 3} + \mathbf{a}_{\ast 1} = \mathbf{0}$ says the same for $(1, 0, -1, 1)'$. These two null vectors are independent (look at positions 2 and 4). We will see in a moment that the nullity is exactly 2.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)

A = np.array([[1, 2, 1, 0], [2, 4, 0, -2], [3, 6, 1, -2]], dtype=float)
rank = np.linalg.matrix_rank(A)
print(rank, A.shape[1] - rank)
print(A @ np.array([2, -1, 0, 0]), A @ np.array([1, 0, -1, 1]))
```

The library reports rank 2, so the nullity is $4 - 2 = 2$, and both relations give the zero vector. Section 7.6 says how the library decides the rank. The count $2 + 2 = 4$ is no accident.

**Theorem 7.3 (Rank-Nullity).** For every $m \times n$ matrix $\mathbf{A}$,

$$
\operatorname{rank}(\mathbf{A}) + \operatorname{nullity}(\mathbf{A}) = n
$$

*Proof.* Let $k = \operatorname{nullity}(\mathbf{A})$ and let $\mathbf{v}_1, \dots, \mathbf{v}_k$ be a basis of $\mathcal{N}(\mathbf{A})$ (an empty list if $k = 0$). Extend it to a basis $\mathbf{v}_1, \dots, \mathbf{v}_n$ of $\mathbb{R}^n$. We claim that the $n - k$ vectors $\mathbf{A}\mathbf{v}_{k+1}, \dots, \mathbf{A}\mathbf{v}_n$ form a basis of $\mathcal{C}(\mathbf{A})$. Then $\operatorname{rank}(\mathbf{A}) = n - k$, which is the theorem.

*They span $\mathcal{C}(\mathbf{A})$.* Every vector of $\mathcal{C}(\mathbf{A})$ has the form $\mathbf{A}\mathbf{x}$. Write $\mathbf{x} = c_1\mathbf{v}_1 + \cdots + c_n\mathbf{v}_n$. Since $\mathbf{A}\mathbf{v}_i = \mathbf{0}$ for $i \le k$,

$$
\mathbf{A}\mathbf{x} = c_1\mathbf{A}\mathbf{v}_1 + \cdots + c_n\mathbf{A}\mathbf{v}_n = c_{k+1}\mathbf{A}\mathbf{v}_{k+1} + \cdots + c_n\mathbf{A}\mathbf{v}_n
$$

*They are independent.* Suppose $d_{k+1}\mathbf{A}\mathbf{v}_{k+1} + \cdots + d_n\mathbf{A}\mathbf{v}_n = \mathbf{0}$. Then $\mathbf{A}(d_{k+1}\mathbf{v}_{k+1} + \cdots + d_n\mathbf{v}_n) = \mathbf{0}$, so the vector $d_{k+1}\mathbf{v}_{k+1} + \cdots + d_n\mathbf{v}_n$ lies in $\mathcal{N}(\mathbf{A})$. Every vector of $\mathcal{N}(\mathbf{A})$ is a combination of $\mathbf{v}_1, \dots, \mathbf{v}_k$, so for some weights $e_1, \dots, e_k$,

$$
e_1\mathbf{v}_1 + \cdots + e_k\mathbf{v}_k - d_{k+1}\mathbf{v}_{k+1} - \cdots - d_n\mathbf{v}_n = \mathbf{0}
$$

The vectors $\mathbf{v}_1, \dots, \mathbf{v}_n$ are a basis, hence independent, so every weight is zero. In particular every $d_i = 0$.

$\square$

In words: of the $n$ columns of $\mathbf{A}$, exactly $\operatorname{rank}(\mathbf{A})$ do independent work, and the remaining $n - \operatorname{rank}(\mathbf{A})$ are accounted for by the null space. For Example 7.2 this gives $\operatorname{nullity}(\mathbf{A}) = 4 - 2 = 2$, so the two null vectors we found are a basis of $\mathcal{N}(\mathbf{A})$.

Two quick consequences. The column space is spanned by $n$ vectors and lives in $\mathbb{R}^m$, so $\operatorname{rank}(\mathbf{A}) \le \min(m, n)$. And $\operatorname{rank}(\mathbf{A}) = 0$ exactly when every column is the zero vector, that is, when $\mathbf{A} = \mathbf{O}$. We say $\mathbf{A}$ has *full column rank* when $\operatorname{rank}(\mathbf{A}) = n$. By Theorem 7.3 this happens exactly when $\mathcal{N}(\mathbf{A}) = \{\mathbf{0}\}$, which is the same as saying the columns are independent (Chapter 6).

In regression terms, a design matrix $\mathbf{X}$ with $n$ subjects and $p$ columns has full column rank when no predictor is an exact combination of the others. If the rank is $p - 1$, the nullity is 1, and exactly one combination of the columns, up to scale, adds to zero. Section 7.3 shows what that does to the normal equations.

---

## 7.2 The Four Fundamental Subspaces, and Bases for Each From the Echelon Form

A matrix $\mathbf{A}$ with $m$ rows and $n$ columns takes inputs from $\mathbb{R}^n$ and gives outputs in $\mathbb{R}^m$. We already have one subspace on each side: the null space $\mathcal{N}(\mathbf{A})$ inside $\mathbb{R}^n$ (inputs that are sent to zero) and the column space $\mathcal{C}(\mathbf{A})$ inside $\mathbb{R}^m$ (outputs that can be reached). Transposing the matrix gives a second pair, one on each side again.

**Definition 7.4 (Row space and left null space).** The *row space* of $\mathbf{A}$ is the column space of its transpose,

$$
\mathcal{C}(\mathbf{A}') = \{\mathbf{A}'\mathbf{y} : \mathbf{y} \in \mathbb{R}^m\} \subseteq \mathbb{R}^n
$$

It is the set of all combinations of the rows of $\mathbf{A}$, each row written as a column. The *left null space* of $\mathbf{A}$ is the null space of its transpose,

$$
\mathcal{N}(\mathbf{A}') = \{\mathbf{y} \in \mathbb{R}^m : \mathbf{A}'\mathbf{y} = \mathbf{0}\} = \{\mathbf{y} : \mathbf{y}'\mathbf{A} = \mathbf{0}'\} \subseteq \mathbb{R}^m
$$

The name "left" refers to the second form: $\mathbf{y}$ multiplies $\mathbf{A}$ from the left, and each such $\mathbf{y}$ records a combination of the rows of $\mathbf{A}$ that adds to zero. The four subspaces $\mathcal{C}(\mathbf{A})$, $\mathcal{N}(\mathbf{A}')$ in $\mathbb{R}^m$ and $\mathcal{C}(\mathbf{A}')$, $\mathcal{N}(\mathbf{A})$ in $\mathbb{R}^n$ are the *four fundamental subspaces* of $\mathbf{A}$.

![Figure 7.1. The four fundamental subspaces. The input space $\mathbb{R}^n$ (left) holds the row space and the null space, and the output space $\mathbb{R}^m$ (right) holds the column space and the left null space. Each box is labeled with the dimensions proved in this section. The small squares mark right angles, which Section 7.2 verifies and Chapter 9 completes.](../figures/ch07/fig_7_1_four_subspaces.png)

Figure 7.1 is a schematic, not a plot of a particular matrix. We now prove the dimensions it shows and compute a basis for each subspace. The tool is elimination.

> **Recall.** Gauss-Jordan elimination (Chapter 3) applies row operations to $\mathbf{A}$ until it reaches the reduced row echelon form $\operatorname{rref}(\mathbf{A})$. Each row operation is multiplication by an invertible elementary matrix, so $\operatorname{rref}(\mathbf{A}) = \mathbf{E}\mathbf{A}$ for an invertible $m \times m$ matrix $\mathbf{E}$. In $\operatorname{rref}(\mathbf{A})$ the nonzero rows come first, each begins with a leading 1 (a pivot), the pivot is the only nonzero entry in its column, and the pivots move to the right as we go down. The columns without a pivot are the free columns.

Let $r$ be the number of pivots, in columns $p_1 < \dots < p_r$, and let $f_1 < \dots < f_{n-r}$ be the free columns. Write $[\operatorname{rref}(\mathbf{A})]_{ij}$ for the entry of $\operatorname{rref}(\mathbf{A})$ in row $i$ and column $j$. For each free column $f$, the *special solution* $\mathbf{s}_f$ is the vector in $\mathbb{R}^n$ with a 1 in position $f$, zeros in the other free positions, and $-[\operatorname{rref}(\mathbf{A})]_{if}$ in position $p_i$ for $i = 1, \dots, r$.

**Theorem 7.5 (Bases from the echelon form).** With $\operatorname{rref}(\mathbf{A}) = \mathbf{E}\mathbf{A}$ as above:

1. The pivot columns of $\mathbf{A}$, namely $\mathbf{a}_{\ast p_1}, \dots, \mathbf{a}_{\ast p_r}$, form a basis of $\mathcal{C}(\mathbf{A})$.
2. The $r$ nonzero rows of $\operatorname{rref}(\mathbf{A})$, written as columns, form a basis of $\mathcal{C}(\mathbf{A}')$.
3. The $n - r$ special solutions $\mathbf{s}_{f_1}, \dots, \mathbf{s}_{f_{n-r}}$ form a basis of $\mathcal{N}(\mathbf{A})$.
4. The last $m - r$ rows of $\mathbf{E}$, written as columns, form a basis of $\mathcal{N}(\mathbf{A}')$.

*Proof.* *Part 1.* Because $\mathbf{E}$ is invertible, $\mathbf{A}\mathbf{c} = \mathbf{0}$ holds exactly when $\operatorname{rref}(\mathbf{A})\mathbf{c} = \mathbf{0}$. A combination of columns of $\mathbf{A}$ with weights $\mathbf{c}$ is $\mathbf{A}\mathbf{c}$, and the same combination of the columns of $\operatorname{rref}(\mathbf{A})$ is $\operatorname{rref}(\mathbf{A})\mathbf{c}$. So a set of weights gives a zero combination of the columns of $\mathbf{A}$ exactly when it does so for the columns of $\operatorname{rref}(\mathbf{A})$: the columns of $\mathbf{A}$ and of $\operatorname{rref}(\mathbf{A})$ satisfy the same linear relations. In $\operatorname{rref}(\mathbf{A})$ the pivot columns are $\mathbf{e}_1, \dots, \mathbf{e}_r$, which are independent, so the pivot columns of $\mathbf{A}$ are independent. Every other column $\operatorname{rref}(\mathbf{A})\mathbf{e}_j$ has zeros below row $r$, so it is a combination $c_1\mathbf{e}_1 + \cdots + c_r\mathbf{e}_r$ of the pivot columns of $\operatorname{rref}(\mathbf{A})$, and the same weights give $\mathbf{a}_{\ast j} = c_1\mathbf{a}_{\ast p_1} + \cdots + c_r\mathbf{a}_{\ast p_r}$. Hence the pivot columns of $\mathbf{A}$ span $\mathcal{C}(\mathbf{A})$.

*Part 2.* The equation $\operatorname{rref}(\mathbf{A}) = \mathbf{E}\mathbf{A}$ says every row of $\operatorname{rref}(\mathbf{A})$ is a combination of rows of $\mathbf{A}$, and $\mathbf{A} = \mathbf{E}^{-1}\operatorname{rref}(\mathbf{A})$ says every row of $\mathbf{A}$ is a combination of rows of $\operatorname{rref}(\mathbf{A})$. So the two matrices have the same row space. The zero rows of $\operatorname{rref}(\mathbf{A})$ add nothing, so the nonzero rows span. They are independent: row $i$ has a 1 in column $p_i$, where every other row has a 0, so a zero combination $w_1(\text{row }1) + \cdots + w_r(\text{row }r)$ has $w_i = 0$ when we look at entry $p_i$.

*Part 3.* A vector $\mathbf{x}$ lies in $\mathcal{N}(\mathbf{A})$ exactly when $\operatorname{rref}(\mathbf{A})\mathbf{x} = \mathbf{0}$. Row $i$ of $\operatorname{rref}(\mathbf{A})$ has a 1 in column $p_i$, a 0 in the other pivot columns, and arbitrary entries in the free columns, so row $i$ of the system reads $x_{p_i} + \sum_{f} [\operatorname{rref}(\mathbf{A})]_{if}\,x_f = 0$. The free entries $x_f$ can be chosen freely, and then $x_{p_i} = -\sum_f [\operatorname{rref}(\mathbf{A})]_{if}\,x_f$ is forced. This says exactly that $\mathbf{x} = \sum_f x_f\,\mathbf{s}_f$, so the special solutions span $\mathcal{N}(\mathbf{A})$. They are independent because $\mathbf{s}_f$ is the only one with a nonzero entry in position $f$.

*Part 4.* A vector $\mathbf{y}$ lies in $\mathcal{N}(\mathbf{A}')$ exactly when $\mathbf{y}'\mathbf{A} = \mathbf{0}'$. Write $\mathbf{y}' = \mathbf{w}'\mathbf{E}$, which is possible with $\mathbf{w}' = \mathbf{y}'\mathbf{E}^{-1}$. Then $\mathbf{y}'\mathbf{A} = \mathbf{w}'\mathbf{E}\mathbf{A} = \mathbf{w}'\operatorname{rref}(\mathbf{A})$, the combination of the rows of $\operatorname{rref}(\mathbf{A})$ with weights $\mathbf{w}$. The nonzero rows of $\operatorname{rref}(\mathbf{A})$ are independent (Part 2) and the others are zero, so $\mathbf{w}'\operatorname{rref}(\mathbf{A}) = \mathbf{0}'$ exactly when $w_1 = \cdots = w_r = 0$, with $w_{r+1}, \dots, w_m$ free. Therefore $\mathbf{y}' = \mathbf{w}'\mathbf{E}$ is a combination of the last $m - r$ rows of $\mathbf{E}$, and these rows span $\mathcal{N}(\mathbf{A}')$. They are independent because $\mathbf{w}'\mathbf{E} = \mathbf{0}'$ forces $\mathbf{w}' = \mathbf{0}'\mathbf{E}^{-1} = \mathbf{0}'$.

$\square$

Reading off the dimensions gives the summary.

| Subspace | Lives in | Dimension | Basis from elimination |
| :--- | :--- | :--- | :--- |
| $\mathcal{C}(\mathbf{A})$ | $\mathbb{R}^m$ | $r$ | Pivot columns of $\mathbf{A}$ |
| $\mathcal{N}(\mathbf{A}')$ | $\mathbb{R}^m$ | $m - r$ | Last $m - r$ rows of $\mathbf{E}$ |
| $\mathcal{C}(\mathbf{A}')$ | $\mathbb{R}^n$ | $r$ | Nonzero rows of $\operatorname{rref}(\mathbf{A})$ |
| $\mathcal{N}(\mathbf{A})$ | $\mathbb{R}^n$ | $n - r$ | Special solutions |

Part 1 and Part 2 show that the column space and the row space both have dimension $r$, the number of pivots. So $\operatorname{rank}(\mathbf{A}') = \operatorname{rank}(\mathbf{A})$: the number of independent rows equals the number of independent columns. This is *row rank equals column rank*, and it is a result that surprises people the first time they see it, because rows and columns of a rectangular matrix live in different spaces. Chapter 9 gives a second proof, from orthogonality. Applying Theorem 7.3 to $\mathbf{A}'$, which has $m$ columns, gives $\operatorname{rank}(\mathbf{A}) + \operatorname{nullity}(\mathbf{A}') = m$, which is the dimension of the left null space in the table.

Two warnings. First, the pivot columns of $\mathbf{A}$ are the basis of $\mathcal{C}(\mathbf{A})$, not the pivot columns of $\operatorname{rref}(\mathbf{A})$. Row operations change the column space: in the example below the column space of $\operatorname{rref}(\mathbf{A})$ lies in the plane of vectors with third entry 0, and the column space of $\mathbf{A}$ does not. Row operations do not change the row space or the null space. Second, the right angles in Figure 7.1 have a short explanation. The $i$th entry of $\mathbf{A}\mathbf{x} = \mathbf{0}$ is the dot product of row $i$ with $\mathbf{x}$, so every vector of $\mathcal{N}(\mathbf{A})$ is orthogonal to every row, hence to the whole row space. In the same way, $\mathbf{y}'\mathbf{A} = \mathbf{0}'$ says that every vector of $\mathcal{N}(\mathbf{A}')$ is orthogonal to every column of $\mathbf{A}$. That each pair fills its space as orthogonal complements is the subject of Chapters 8 and 9.

**Example 7.6 (All four subspaces).** Return to the matrix of Example 7.2. Just as Chapter 3 found $\mathbf{A}^{-1}$ by reducing $[\mathbf{A} \mid \mathbf{I}]$, we find $\mathbf{E}$ by applying the same row operations to $[\mathbf{A} \mid \mathbf{I}_3]$ (equivalently, eliminating $\mathbf{A}'$ finds $\mathcal{N}(\mathbf{A}')$ directly). Elimination (clear below the first pivot, scale the second pivot row, clear above and below it) gives

$$
\operatorname{rref}(\mathbf{A}) = \begin{bmatrix} 1 & 2 & 0 & -1 \\ 0 & 0 & 1 & 1 \\ 0 & 0 & 0 & 0 \end{bmatrix},
\qquad
\mathbf{E} = \begin{bmatrix} 0 & \tfrac{1}{2} & 0 \\ 1 & -\tfrac{1}{2} & 0 \\ -1 & -1 & 1 \end{bmatrix}
$$

and one checks $\mathbf{E}\mathbf{A} = \operatorname{rref}(\mathbf{A})$, for instance in the first row $\tfrac{1}{2}(2, 4, 0, -2) = (1, 2, 0, -1)$. There are $r = 2$ pivots, in columns 1 and 3, and the free columns are 2 and 4. By Theorem 7.5:

- $\mathcal{C}(\mathbf{A})$ has basis $(1, 2, 3)'$ and $(1, 0, 1)'$, columns 1 and 3 of $\mathbf{A}$.
- $\mathcal{C}(\mathbf{A}')$ has basis $(1, 2, 0, -1)'$ and $(0, 0, 1, 1)'$, the nonzero rows of $\operatorname{rref}(\mathbf{A})$.
- $\mathcal{N}(\mathbf{A})$ has basis $\mathbf{s}_2 = (-2, 1, 0, 0)'$ and $\mathbf{s}_4 = (1, 0, -1, 1)'$. The entries come from the free columns of $\operatorname{rref}(\mathbf{A})$: column 2 is $(2, 0, 0)'$, so $\mathbf{s}_2$ has $-2$ in position 1 and $0$ in position 3, and column 4 is $(-1, 1, 0)'$, so $\mathbf{s}_4$ has $+1$ in position 1 and $-1$ in position 3.
- $\mathcal{N}(\mathbf{A}')$ has basis $(-1, -1, 1)'$, the last row of $\mathbf{E}$. Indeed $-1\cdot(\text{row }1) - 1\cdot(\text{row }2) + 1\cdot(\text{row }3) = \mathbf{0}'$, which is the relation we noticed at the start of Section 7.1.

The dimensions are $2$, $2$, $2$, and $1$, matching $r$, $n - r$, $r$, and $m - r$ with $m = 3$, $n = 4$, $r = 2$. (Example 7.2 found the null vector $(2, -1, 0, 0)'$, which is $-\mathbf{s}_2$.)

In regression terms, take $\mathbf{X}$ to be an $n \times p$ design matrix. The column space $\mathcal{C}(\mathbf{X})$ is the set of all fitted vectors the model can produce. The null space $\mathcal{N}(\mathbf{X})$ is the set of coefficient vectors that change no fitted value, so it measures how much the coefficients are not determined by the data. Its complement, the row space $\mathcal{C}(\mathbf{X}')$, holds the combinations $\mathbf{c}'\boldsymbol{\beta}$ that *are* uniquely determined (Chapter 13 calls these *estimable*). The left null space $\mathcal{N}(\mathbf{X}')$ holds the vectors in $\mathbb{R}^n$ orthogonal to every predictor, and Chapter 10 shows that the residual vector of a regression lives there. When $\mathbf{X}$ has full column rank it has dimension $n - p$.

Code for the whole procedure takes two short functions. The first is Gauss-Jordan elimination on the augmented matrix $[\mathbf{A} \mid \mathbf{I}]$, so that the same row operations also build $\mathbf{E}$. The second reads the four bases out of $\mathbf{R}$ and $\mathbf{E}$ as Theorem 7.5 describes.

```python
def rref(A, tol=1e-10):
    """Reduced row echelon form R, pivot columns, and E with E A = R."""
    m, n = A.shape
    W = np.hstack([A.astype(float), np.eye(m)])   # the matrix [A | I]
    pivots = []
    row = 0
    for col in range(n):
        if row == m:
            break
        below = np.nonzero(np.abs(W[row:, col]) > tol)[0]
        if len(below) == 0:
            continue                               # a free column
        k = row + below[0]
        W[[row, k]] = W[[k, row]]                  # row interchange
        W[row] /= W[row, col]                      # make the pivot 1
        for i in range(m):
            if i != row:
                W[i] -= W[i, col] * W[row]         # clear the column
        pivots.append(col)
        row += 1
    return W[:, :n], pivots, W[:, n:]


def four_subspaces(A, tol=1e-10):
    """Bases (as columns) of C(A), C(A'), N(A), N(A') from Theorem 7.5."""
    m, n = A.shape
    R, piv, E = rref(A, tol)
    r = len(piv)
    free = [j for j in range(n) if j not in piv]
    null = np.zeros((n, len(free)))
    for k, j in enumerate(free):
        null[j, k] = 1.0
        null[piv, k] = -R[:r, j]
    return A[:, piv], R[:r].T, null, E[r:].T


R, piv, E = rref(A)
print(R + 0.0)
print(piv)
print(E + 0.0)
print(np.allclose(E @ A, R))
col, row, null, left = four_subspaces(A)
print(row.T + 0.0)
print(null.T + 0.0)
print(left.T + 0.0)
print(np.allclose(A @ null, 0), np.allclose(left.T @ A, 0))
```

The printed $\operatorname{rref}(\mathbf{A})$, $\mathbf{E}$, and bases match Example 7.6. Adding `0.0` only turns the signed zeros that elimination leaves behind into plain zeros, so the printout is readable. The last line checks that the columns of `null` are annihilated by $\mathbf{A}$ and that the vector in `left` kills $\mathbf{A}$ from the left.

---

## 7.3 Rank and Invertibility, and the Rules for the Rank of Sums and Products

We begin with the statistics problem that motivates this section. Five students studied for 2, 3, 5, 6, and 9 hours. A careless analyst builds a design matrix with a column of ones, the hours, and also the same hours measured in minutes.

**Example 7.7 (Two predictors with the same information).** The columns are $\mathbf{1}$, the hours $\mathbf{h}$, and the minutes $\mathbf{m} = 60\,\mathbf{h}$, so

$$
\mathbf{X} = \begin{bmatrix} 1 & 2 & 120 \\ 1 & 3 & 180 \\ 1 & 5 & 300 \\ 1 & 6 & 360 \\ 1 & 9 & 540 \end{bmatrix},
\qquad
\mathbf{X}'\mathbf{X} = \begin{bmatrix} 5 & 25 & 1500 \\ 25 & 155 & 9300 \\ 1500 & 9300 & 558000 \end{bmatrix}
$$

The entries of $\mathbf{X}'\mathbf{X}$ are dot products of the columns: for instance $\mathbf{h}'\mathbf{h} = 4 + 9 + 25 + 36 + 81 = 155$, and $\mathbf{h}'\mathbf{m} = 60 \cdot 155 = 9300$. The vector $\mathbf{c} = (0, 60, -1)'$ satisfies $\mathbf{X}\mathbf{c} = 60\,\mathbf{h} - \mathbf{m} = \mathbf{0}$, so $\mathbf{X}$ has a nonzero null vector. Then $\mathbf{X}'\mathbf{X}\mathbf{c} = \mathbf{X}'(\mathbf{X}\mathbf{c}) = \mathbf{0}$ too: for the second row of $\mathbf{X}'\mathbf{X}$, $155 \cdot 60 - 9300 = 0$. A square matrix with a nonzero vector in its null space cannot be inverted: if $\mathbf{X}'\mathbf{X}$ had an inverse, then $\mathbf{c} = (\mathbf{X}'\mathbf{X})^{-1}\mathbf{0} = \mathbf{0}$ would follow. So the normal equations $\mathbf{X}'\mathbf{X}\boldsymbol{\beta} = \mathbf{X}'\mathbf{y}$ cannot be solved by inverting $\mathbf{X}'\mathbf{X}$, and if one solution $\boldsymbol{\beta}$ exists then $\boldsymbol{\beta} + t\,\mathbf{c}$ is another for every $t$: raising the hours coefficient by 60 and lowering the minutes coefficient by 1 changes nothing.

```python
hours = np.array([2, 3, 5, 6, 9], dtype=float)
X = np.column_stack([np.ones(5), hours, 60 * hours])
gram = X.T @ X
print(gram)
print(np.linalg.matrix_rank(X), np.linalg.matrix_rank(gram))
print(X @ np.array([0, 60, -1.0]), gram @ np.array([0, 60, -1.0]))
```

Both $\mathbf{X}$ and $\mathbf{X}'\mathbf{X}$ have rank 2, one less than the number of columns. The theorems of this section explain why the two ranks always agree and which matrices can be inverted.

### 7.3.1 Rank and Invertibility

**Theorem 7.8 (Rank and invertibility).** For an $n \times n$ matrix $\mathbf{A}$, the following statements are equivalent.

1. $\operatorname{rank}(\mathbf{A}) = n$.
2. The columns of $\mathbf{A}$ are independent.
3. $\mathcal{N}(\mathbf{A}) = \{\mathbf{0}\}$.
4. $\mathcal{C}(\mathbf{A}) = \mathbb{R}^n$, so $\mathbf{A}\mathbf{x} = \mathbf{b}$ has a solution for every $\mathbf{b}$.
5. $\mathbf{A}$ is invertible.
6. The rows of $\mathbf{A}$ are independent.

*Proof.* (1) and (3) are equivalent by Theorem 7.3, since $\operatorname{nullity}(\mathbf{A}) = n - \operatorname{rank}(\mathbf{A})$. (1) and (2): if the rank is $n$, then $\mathbf{A}$'s $n$ columns span a space of dimension $n$, so they form a basis of it and are independent. Conversely, independent columns form a basis of $\mathcal{C}(\mathbf{A})$, which then has dimension $n$. (1) and (4): $\mathcal{C}(\mathbf{A})$ is a subspace of $\mathbb{R}^n$ with dimension $n$ exactly when it equals $\mathbb{R}^n$, by the Recall in Section 7.1. (1) and (6): $\operatorname{rank}(\mathbf{A}') = \operatorname{rank}(\mathbf{A})$ by Section 7.2, so the rows are independent exactly when the rank is $n$. For (5), suppose (1) holds. Then $\mathbf{R}$ has $n$ pivots in $n$ columns, so every column is a pivot column and $\mathbf{R} = \mathbf{I}$. Then $\mathbf{E}\mathbf{A} = \mathbf{I}$ with $\mathbf{E}$ invertible, so $\mathbf{A} = \mathbf{E}^{-1}$ is invertible. Conversely, if $\mathbf{A}$ is invertible and $\mathbf{A}\mathbf{x} = \mathbf{0}$, then $\mathbf{x} = \mathbf{A}^{-1}\mathbf{0} = \mathbf{0}$, which is (3).

$\square$

So a square matrix is invertible exactly when its columns, equivalently its rows, are independent. This single statement is the reason rank matters for statistics.

### 7.3.2 Rank of a Product

**Theorem 7.9 (Rank of a product).** Let $\mathbf{A}$ be $m \times n$ and $\mathbf{B}$ be $n \times p$. Then $\operatorname{rank}(\mathbf{A}\mathbf{B}) \le \operatorname{rank}(\mathbf{A})$ and $\operatorname{rank}(\mathbf{A}\mathbf{B}) \le \operatorname{rank}(\mathbf{B})$.

*Proof.* Each column of $\mathbf{A}\mathbf{B}$ is $\mathbf{A}$ times a column of $\mathbf{B}$, so it lies in $\mathcal{C}(\mathbf{A})$. Hence $\mathcal{C}(\mathbf{A}\mathbf{B}) \subseteq \mathcal{C}(\mathbf{A})$ and $\operatorname{rank}(\mathbf{A}\mathbf{B}) \le \operatorname{rank}(\mathbf{A})$. For the second bound, if $\mathbf{B}\mathbf{x} = \mathbf{0}$ then $\mathbf{A}\mathbf{B}\mathbf{x} = \mathbf{0}$, so $\mathcal{N}(\mathbf{B}) \subseteq \mathcal{N}(\mathbf{A}\mathbf{B})$ and $\operatorname{nullity}(\mathbf{B}) \le \operatorname{nullity}(\mathbf{A}\mathbf{B})$. Both matrices have $p$ columns, so Theorem 7.3 gives $\operatorname{rank}(\mathbf{A}\mathbf{B}) = p - \operatorname{nullity}(\mathbf{A}\mathbf{B}) \le p - \operatorname{nullity}(\mathbf{B}) = \operatorname{rank}(\mathbf{B})$.

$\square$

A product can lose rank but cannot gain it. One consequence is that multiplying by an invertible matrix leaves the rank alone. If $\mathbf{P}$ ($m \times m$) and $\mathbf{Q}$ ($n \times n$) are invertible, then $\operatorname{rank}(\mathbf{P}\mathbf{A}) \le \operatorname{rank}(\mathbf{A}) = \operatorname{rank}(\mathbf{P}^{-1}\mathbf{P}\mathbf{A}) \le \operatorname{rank}(\mathbf{P}\mathbf{A})$, so $\operatorname{rank}(\mathbf{P}\mathbf{A}) = \operatorname{rank}(\mathbf{A})$, and the same argument gives $\operatorname{rank}(\mathbf{A}\mathbf{Q}) = \operatorname{rank}(\mathbf{A})$. Row operations and column operations therefore never change the rank. We use this repeatedly below.

The upper bounds have a matching lower bound: $\mathbf{B}$ sends $\mathbb{R}^p$ into an output space of dimension $\operatorname{rank}(\mathbf{B})$ inside $\mathbb{R}^n$, and $\mathbf{A}$ can kill at most $\operatorname{nullity}(\mathbf{A}) = n - \operatorname{rank}(\mathbf{A})$ of those dimensions, leaving at least $\operatorname{rank}(\mathbf{B}) - (n - \operatorname{rank}(\mathbf{A}))$.

**Theorem 7.10 (Sylvester's rank inequality).** For $\mathbf{A}$ of size $m \times n$ and $\mathbf{B}$ of size $n \times p$,

$$
\operatorname{rank}(\mathbf{A}) + \operatorname{rank}(\mathbf{B}) - n \le \operatorname{rank}(\mathbf{A}\mathbf{B})
$$

*Proof.* We first show $\operatorname{nullity}(\mathbf{A}\mathbf{B}) \le \operatorname{nullity}(\mathbf{A}) + \operatorname{nullity}(\mathbf{B})$. Let $\mathbf{u}_1, \dots, \mathbf{u}_k$ be a basis of $\mathcal{N}(\mathbf{B})$, which sits inside $\mathcal{N}(\mathbf{A}\mathbf{B})$, and extend it to a basis $\mathbf{u}_1, \dots, \mathbf{u}_k, \mathbf{w}_1, \dots, \mathbf{w}_s$ of $\mathcal{N}(\mathbf{A}\mathbf{B})$. For each $j$, $\mathbf{A}(\mathbf{B}\mathbf{w}_j) = \mathbf{0}$, so $\mathbf{B}\mathbf{w}_j \in \mathcal{N}(\mathbf{A})$. These $s$ vectors are independent: if $\sum_j d_j\mathbf{B}\mathbf{w}_j = \mathbf{0}$ then $\sum_j d_j\mathbf{w}_j \in \mathcal{N}(\mathbf{B})$, so it is a combination of $\mathbf{u}_1, \dots, \mathbf{u}_k$, and independence of the whole basis forces every $d_j = 0$. Hence $s \le \operatorname{nullity}(\mathbf{A})$, and $\operatorname{nullity}(\mathbf{A}\mathbf{B}) = k + s \le \operatorname{nullity}(\mathbf{B}) + \operatorname{nullity}(\mathbf{A})$. Now use Theorem 7.3 with $\operatorname{nullity}(\mathbf{A}) = n - \operatorname{rank}(\mathbf{A})$ and $\operatorname{nullity}(\mathbf{B}) = p - \operatorname{rank}(\mathbf{B})$:

$$
\operatorname{rank}(\mathbf{A}\mathbf{B}) = p - \operatorname{nullity}(\mathbf{A}\mathbf{B}) \ge p - (p - \operatorname{rank}(\mathbf{B})) - (n - \operatorname{rank}(\mathbf{A}))
$$

which is the claim.

$\square$

If $\mathbf{A}\mathbf{B} = \mathbf{O}$, the inequality says $\operatorname{rank}(\mathbf{A}) + \operatorname{rank}(\mathbf{B}) \le n$: when two matrices multiply to zero, their ranks must share the $n$ dimensions of the middle space.

### 7.3.3 Rank of a Sum

**Theorem 7.11 (Rank of a sum).** For $\mathbf{A}$ and $\mathbf{B}$ of the same size, $\operatorname{rank}(\mathbf{A} + \mathbf{B}) \le \operatorname{rank}(\mathbf{A}) + \operatorname{rank}(\mathbf{B})$ and $\operatorname{rank}(\mathbf{A} + \mathbf{B}) \ge \lvert\operatorname{rank}(\mathbf{A}) - \operatorname{rank}(\mathbf{B})\rvert$.

*Proof.* Column $j$ of $\mathbf{A} + \mathbf{B}$ is $\mathbf{a}_{\ast j} + \mathbf{b}_{\ast j}$, which lies in the sum of subspaces $\mathcal{C}(\mathbf{A}) + \mathcal{C}(\mathbf{B})$ (Chapter 5). So $\mathcal{C}(\mathbf{A} + \mathbf{B}) \subseteq \mathcal{C}(\mathbf{A}) + \mathcal{C}(\mathbf{B})$. If bases of $\mathcal{C}(\mathbf{A})$ and $\mathcal{C}(\mathbf{B})$ have sizes $a$ and $b$, together the $a + b$ vectors span $\mathcal{C}(\mathbf{A}) + \mathcal{C}(\mathbf{B})$, so its dimension is at most $a + b$. This proves the first inequality. For the second, apply the first to $\mathbf{A} = (\mathbf{A} + \mathbf{B}) + (-\mathbf{B})$: $\operatorname{rank}(\mathbf{A}) \le \operatorname{rank}(\mathbf{A} + \mathbf{B}) + \operatorname{rank}(-\mathbf{B})$, and $\operatorname{rank}(-\mathbf{B}) = \operatorname{rank}(\mathbf{B})$. So $\operatorname{rank}(\mathbf{A}) - \operatorname{rank}(\mathbf{B}) \le \operatorname{rank}(\mathbf{A} + \mathbf{B})$. Swapping the roles of $\mathbf{A}$ and $\mathbf{B}$ gives the other order.

$\square$

Both bounds can be strict. With $\mathbf{A} = \mathbf{I}_2$ and $\mathbf{B} = -\mathbf{I}_2$ the sum is $\mathbf{O}$, of rank 0, while $\operatorname{rank}(\mathbf{A}) + \operatorname{rank}(\mathbf{B}) = 4$ and the lower bound is 0. In particular, adding a matrix of rank 1 changes the rank by at most 1.

### 7.3.4 The Rank of $\mathbf{X}'\mathbf{X}$

The next theorem is the one that explains Example 7.7. It is stated for a generic matrix $\mathbf{A}$ and is used in Chapter 10 for the design matrix $\mathbf{X}$.

**Theorem 7.12 (Rank of $\mathbf{A}'\mathbf{A}$).** For every real $m \times n$ matrix $\mathbf{A}$, $\mathcal{N}(\mathbf{A}'\mathbf{A}) = \mathcal{N}(\mathbf{A})$, and so $\operatorname{rank}(\mathbf{A}'\mathbf{A}) = \operatorname{rank}(\mathbf{A}) = \operatorname{rank}(\mathbf{A}\mathbf{A}')$.

*Proof.* If $\mathbf{A}\mathbf{x} = \mathbf{0}$ then $\mathbf{A}'\mathbf{A}\mathbf{x} = \mathbf{0}$, so $\mathcal{N}(\mathbf{A}) \subseteq \mathcal{N}(\mathbf{A}'\mathbf{A})$. Conversely, if $\mathbf{A}'\mathbf{A}\mathbf{x} = \mathbf{0}$ then

$$
0 = \mathbf{x}'\mathbf{A}'\mathbf{A}\mathbf{x} = (\mathbf{A}\mathbf{x})'(\mathbf{A}\mathbf{x}) = \lVert\mathbf{A}\mathbf{x}\rVert^2
$$

and a vector of length zero is the zero vector (Chapter 1), so $\mathbf{A}\mathbf{x} = \mathbf{0}$. The two null spaces are equal. Both $\mathbf{A}$ and $\mathbf{A}'\mathbf{A}$ have $n$ columns, so by Theorem 7.3 they have the same rank. Applying this to $\mathbf{A}'$ in place of $\mathbf{A}$ and using $\operatorname{rank}(\mathbf{A}') = \operatorname{rank}(\mathbf{A})$ gives the last equality.

$\square$

The proof uses real entries: a sum of squares vanishes only when every term does. Now Theorem 7.8 applies to the square matrix $\mathbf{X}'\mathbf{X}$.

**Corollary.** For an $n \times p$ matrix $\mathbf{X}$, the $p \times p$ matrix $\mathbf{X}'\mathbf{X}$ is invertible if and only if $\mathbf{X}$ has full column rank, that is, if and only if no column of $\mathbf{X}$ is an exact linear combination of the others.

In Example 7.7 the column of minutes is $60$ times the column of hours, so $\mathbf{X}$ has rank 2, and $\mathbf{X}'\mathbf{X}$ (a $3 \times 3$ matrix) has rank 2 and is singular. The same thing happens when $p > n$: with more predictors than subjects, $\operatorname{rank}(\mathbf{X}) \le n < p$, so $\mathbf{X}'\mathbf{X}$ is never invertible (Exercise 7.20). Chapter 10 builds least squares on this corollary, and Chapter 13 shows what to do when it fails.

---

## 7.4 Rank Factorization and the Rank-Normal Form

A matrix of rank $r$ has only $r$ independent columns, so all of its columns are built from $r$ of them. Writing that statement as a matrix product gives a factorization into two thin matrices.

**Theorem 7.13 (Rank factorization).** Let $\mathbf{A}$ be an $m \times n$ matrix of rank $r \ge 1$. Then $\mathbf{A} = \mathbf{F}\mathbf{G}$, where $\mathbf{F}$ is $m \times r$, $\mathbf{G}$ is $r \times n$, and both have rank $r$. One choice takes $\mathbf{F}$ to be the pivot columns of $\mathbf{A}$ and $\mathbf{G}$ to be the nonzero rows of $\operatorname{rref}(\mathbf{A})$.

Conversely, if $\mathbf{A} = \mathbf{F}\mathbf{G}$ with $\mathbf{F}$ of size $m \times k$ and $\mathbf{G}$ of size $k \times n$, then $\operatorname{rank}(\mathbf{A}) \le k$.

*Proof.* In the proof of Theorem 7.5, Part 1, we showed that column $j$ of $\mathbf{A}$ is $c_1\mathbf{a}_{\ast p_1} + \cdots + c_r\mathbf{a}_{\ast p_r}$, where $c_1, \dots, c_r$ are the first $r$ entries of column $j$ of $\operatorname{rref}(\mathbf{A})$. That is, column $j$ of $\mathbf{A}$ equals $\mathbf{F}$ times column $j$ of $\mathbf{G}$, where $\mathbf{F}$ holds the pivot columns and $\mathbf{G}$ the first $r$ rows of $\operatorname{rref}(\mathbf{A})$. Since this holds for every column, $\mathbf{A} = \mathbf{F}\mathbf{G}$. The matrix $\mathbf{F}$ has independent columns, so rank $r$, and $\mathbf{G}$ has independent rows (Theorem 7.5, Part 2), so $\operatorname{rank}(\mathbf{G}) = \operatorname{rank}(\mathbf{G}') = r$. For the converse, $\operatorname{rank}(\mathbf{F}\mathbf{G}) \le \operatorname{rank}(\mathbf{F}) \le k$ by Theorem 7.9, since $\mathbf{F}$ has only $k$ columns.

$\square$

So the rank is the smallest $k$ for which $\mathbf{A}$ can be written as a product of an $m \times k$ and a $k \times n$ matrix.

**Example 7.14.** For the matrix $\mathbf{A}$ of Example 7.2, the pivot columns are 1 and 3, and the nonzero rows of $\operatorname{rref}(\mathbf{A})$ come from Example 7.6:

$$
\begin{bmatrix} 1 & 2 & 1 & 0 \\ 2 & 4 & 0 & -2 \\ 3 & 6 & 1 & -2 \end{bmatrix}
= \begin{bmatrix} 1 & 1 \\ 2 & 0 \\ 3 & 1 \end{bmatrix}
\begin{bmatrix} 1 & 2 & 0 & -1 \\ 0 & 0 & 1 & 1 \end{bmatrix}
$$

Row 3 of the product is $3(1, 2, 0, -1) + 1(0, 0, 1, 1) = (3, 6, 1, -2)$, as it should be. The matrix is now displayed as combinations of two row vectors.

Reading $\mathbf{F}\mathbf{G}$ column by row, a matrix of rank $r$ is a sum of $r$ outer products: if $\mathbf{f}_1, \dots, \mathbf{f}_r$ are the columns of $\mathbf{F}$ and $\mathbf{g}_1', \dots, \mathbf{g}_r'$ are the rows of $\mathbf{G}$, then $\mathbf{A} = \mathbf{f}_1\mathbf{g}_1' + \cdots + \mathbf{f}_r\mathbf{g}_r'$. The factorization is not unique: for any invertible $r \times r$ matrix $\mathbf{M}$, $(\mathbf{F}\mathbf{M})(\mathbf{M}^{-1}\mathbf{G})$ is another one.

The statistics link is the covariance and PCA thread. Imagine five students with two hidden abilities, a quantitative one and a verbal one, and four subject scores (math, physics, reading, writing). If each score is an exact weighted sum of the two abilities, the $5 \times 4$ table of scores equals the $5 \times 2$ table of abilities times the $2 \times 4$ table of weights, so it has rank at most 2. Here is a made-up example: abilities $(2,0), (0,2), (1,1), (2,1), (1,3)$ and weights $(3, 2, 0, 1)$ for the quantitative ability and $(0, 1, 3, 2)$ for the verbal ability, with no noise. The code multiplies them out and recovers a factorization from the pivots alone.

```python
F_true = np.array([[2, 0], [0, 2], [1, 1], [2, 1], [1, 3]], dtype=float)
G_true = np.array([[3, 2, 0, 1], [0, 1, 3, 2]], dtype=float)
T = F_true @ G_true                  # scores: math, physics, reading, writing
print(T)
R_T, piv_T, E_T = rref(T)
F = T[:, piv_T]                      # pivot columns: math and physics
G = R_T[:len(piv_T)]
print(piv_T, np.linalg.matrix_rank(T))
print(G + 0.0)
print(np.allclose(F @ G, T))
```

The table has rank 2, and the pivots are the math and physics columns. The pivot factorization describes each student by the math and physics scores and the other two subjects as combinations of those: the reading column is $-2$ times math plus $3$ times physics (the third column of $\mathbf{G}$ is $(-2, 3)'$), and writing is $-1$ times math plus $2$ times physics. It differs from the abilities-and-weights factorization by the invertible matrix $\mathbf{M}$ made of the first two columns of the weight table. Which of the many factorizations is most useful is what principal components answer in Chapters 16 and 18.

Row operations give $\mathbf{E}\mathbf{A} = \operatorname{rref}(\mathbf{A})$. Column operations, which multiply on the right by invertible matrices, can finish the job of simplifying $\mathbf{A}$.

**Theorem 7.15 (Rank-normal form).** Let $\mathbf{A}$ be an $m \times n$ matrix of rank $r$. There are invertible matrices $\mathbf{W}$ ($m \times m$) and $\mathbf{Z}$ ($n \times n$) such that

$$
\mathbf{W}\mathbf{A}\mathbf{Z} = \begin{bmatrix} \mathbf{I}_r & \mathbf{O} \\ \mathbf{O} & \mathbf{O} \end{bmatrix}
$$

*Proof.* Take $\mathbf{W} = \mathbf{E}$, so $\mathbf{W}\mathbf{A} = \operatorname{rref}(\mathbf{A})$. Let $\boldsymbol{\Pi}$ be the permutation matrix that moves the pivot columns of $\operatorname{rref}(\mathbf{A})$ to the front, so that

$$
\operatorname{rref}(\mathbf{A})\boldsymbol{\Pi} = \begin{bmatrix} \mathbf{I}_r & \mathbf{B} \\ \mathbf{O} & \mathbf{O} \end{bmatrix}
$$

for some $r \times (n - r)$ matrix $\mathbf{B}$ (the pivot columns are $\mathbf{e}_1, \dots, \mathbf{e}_r$, and the zero rows stay at the bottom). Multiplying on the right by the invertible matrix $\mathbf{K} = \begin{bmatrix} \mathbf{I}_r & -\mathbf{B} \\ \mathbf{O} & \mathbf{I}_{n-r} \end{bmatrix}$ gives

$$
\begin{bmatrix} \mathbf{I}_r & \mathbf{B} \\ \mathbf{O} & \mathbf{O} \end{bmatrix}
\begin{bmatrix} \mathbf{I}_r & -\mathbf{B} \\ \mathbf{O} & \mathbf{I}_{n-r} \end{bmatrix}
= \begin{bmatrix} \mathbf{I}_r & -\mathbf{B} + \mathbf{B} \\ \mathbf{O} & \mathbf{O} \end{bmatrix}
= \begin{bmatrix} \mathbf{I}_r & \mathbf{O} \\ \mathbf{O} & \mathbf{O} \end{bmatrix}
$$

So $\mathbf{Z} = \boldsymbol{\Pi}\mathbf{K}$ works. It is invertible as a product of invertible matrices.

$\square$

Two $m \times n$ matrices are called *equivalent* if one is $\mathbf{P}\mathbf{A}\mathbf{Q}$ for the other with invertible $\mathbf{P}$ and $\mathbf{Q}$. Theorem 7.15 and the invariance of rank under invertible factors (Section 7.3.2) show that two $m \times n$ matrices are equivalent exactly when they have the same rank: equivalent matrices have equal rank, and two matrices of equal rank are each equivalent to the same normal form, hence to each other. Rank is the only thing that survives arbitrary changes of coordinates on both sides. Transposing the normal form also gives a second proof that $\operatorname{rank}(\mathbf{A}') = \operatorname{rank}(\mathbf{A})$.

**Example 7.16.** For the $3 \times 4$ matrix $\mathbf{A}$, the pivot columns are 1 and 3 and the free columns are 2 and 4, so $\boldsymbol{\Pi}$ reorders the columns as $(1, 3, 2, 4)$. Then

$$
\operatorname{rref}(\mathbf{A})\boldsymbol{\Pi} = \begin{bmatrix} 1 & 0 & 2 & -1 \\ 0 & 1 & 0 & 1 \\ 0 & 0 & 0 & 0 \end{bmatrix},
\qquad
\mathbf{B} = \begin{bmatrix} 2 & -1 \\ 0 & 1 \end{bmatrix},
\qquad
\mathbf{Z} = \boldsymbol{\Pi}\mathbf{K} = \begin{bmatrix} 1 & 0 & -2 & 1 \\ 0 & 0 & 1 & 0 \\ 0 & 1 & 0 & -1 \\ 0 & 0 & 0 & 1 \end{bmatrix}
$$

and $\mathbf{E}\mathbf{A}\mathbf{Z}$ has $\mathbf{I}_2$ in the top left and zeros elsewhere. The code below confirms it.

```python
Pi = np.eye(4)[:, [0, 2, 1, 3]]           # columns reordered as (1, 3, 2, 4)
B = (R @ Pi)[:2, 2:]
K = np.block([[np.eye(2), -B], [np.zeros((2, 2)), np.eye(2)]])
Z = Pi @ K
print(Z + 0.0)
print(E @ A @ Z + 0.0)
```

---

## 7.5 The Rank of a Partitioned Matrix

Big matrices in statistics come in blocks: a design matrix $[\mathbf{X}_1 \;\; \mathbf{X}_2]$ with two groups of predictors, or a covariance matrix split by variable type. What can we say about the rank of a block matrix from the ranks of its blocks? Sometimes everything, sometimes only bounds.

**Theorem 7.17 (Rank of a partitioned matrix).**

(a) For any matrices $\mathbf{A}$ and $\mathbf{B}$, $\operatorname{rank}\begin{bmatrix} \mathbf{A} & \mathbf{O} \\ \mathbf{O} & \mathbf{B} \end{bmatrix} = \operatorname{rank}(\mathbf{A}) + \operatorname{rank}(\mathbf{B})$.

(b) For $\mathbf{A}$ and $\mathbf{B}$ with the same number of rows,

$$
\max\{\operatorname{rank}(\mathbf{A}), \operatorname{rank}(\mathbf{B})\} \le \operatorname{rank}\begin{bmatrix} \mathbf{A} & \mathbf{B} \end{bmatrix} \le \operatorname{rank}(\mathbf{A}) + \operatorname{rank}(\mathbf{B})
$$

and $\operatorname{rank}\begin{bmatrix} \mathbf{A} & \mathbf{B} \end{bmatrix} = \operatorname{rank}(\mathbf{A})$ if and only if $\mathbf{B} = \mathbf{A}\mathbf{K}$ for some matrix $\mathbf{K}$. The same bounds hold for the matrix with $\mathbf{A}$ stacked on top of $\mathbf{B}$.

(c) For $\mathbf{A}$ of size $m_1 \times n_1$, $\mathbf{B}$ of size $m_1 \times n_2$, and $\mathbf{C}$ of size $m_2 \times n_2$,

$$
\operatorname{rank}\begin{bmatrix} \mathbf{A} & \mathbf{B} \\ \mathbf{O} & \mathbf{C} \end{bmatrix} \ge \operatorname{rank}(\mathbf{A}) + \operatorname{rank}(\mathbf{C})
$$

and the inequality can be strict.

*Proof.* *(a)* A stacked vector $(\mathbf{x}_1; \mathbf{x}_2)$ (the vector $\mathbf{x}_1$ on top of $\mathbf{x}_2$) is in the null space of the block diagonal matrix exactly when $\mathbf{A}\mathbf{x}_1 = \mathbf{0}$ and $\mathbf{B}\mathbf{x}_2 = \mathbf{0}$. If $\mathbf{u}_1, \dots, \mathbf{u}_a$ and $\mathbf{v}_1, \dots, \mathbf{v}_b$ are bases of $\mathcal{N}(\mathbf{A})$ and $\mathcal{N}(\mathbf{B})$, then the stacked vectors $(\mathbf{u}_i; \mathbf{0})$ and $(\mathbf{0}; \mathbf{v}_j)$ span the null space and are independent, so its nullity is $a + b$. The number of columns is $n_1 + n_2$, so by Theorem 7.3 the rank is $n_1 + n_2 - a - b = \operatorname{rank}(\mathbf{A}) + \operatorname{rank}(\mathbf{B})$.

*(b)* The columns of $[\mathbf{A} \;\; \mathbf{B}]$ are the columns of $\mathbf{A}$ followed by those of $\mathbf{B}$, so its column space is $\mathcal{C}(\mathbf{A}) + \mathcal{C}(\mathbf{B})$. This space contains $\mathcal{C}(\mathbf{A})$ and $\mathcal{C}(\mathbf{B})$, which gives the lower bound, and its dimension is at most the sum of the two dimensions, as in the proof of Theorem 7.11. If the rank of $[\mathbf{A} \;\; \mathbf{B}]$ equals $\operatorname{rank}(\mathbf{A})$, then $\mathcal{C}(\mathbf{A}) \subseteq \mathcal{C}(\mathbf{A}) + \mathcal{C}(\mathbf{B})$ have equal dimension, so they are equal and $\mathcal{C}(\mathbf{B}) \subseteq \mathcal{C}(\mathbf{A})$. Then each column of $\mathbf{B}$ is $\mathbf{A}\mathbf{k}_j$ for some $\mathbf{k}_j$, and $\mathbf{K} = [\mathbf{k}_1 \;\; \cdots \;\; \mathbf{k}_p]$ gives $\mathbf{B} = \mathbf{A}\mathbf{K}$. Conversely, if $\mathbf{B} = \mathbf{A}\mathbf{K}$ then $\mathcal{C}(\mathbf{B}) \subseteq \mathcal{C}(\mathbf{A})$, so the sum is $\mathcal{C}(\mathbf{A})$. The stacked case follows by transposing, since transposing preserves rank.

*(c)* Choose $r_A = \operatorname{rank}(\mathbf{A})$ independent columns $\mathbf{a}_j$ of $\mathbf{A}$, and $r_C = \operatorname{rank}(\mathbf{C})$ independent columns $\mathbf{c}_k$ of $\mathbf{C}$, with $\mathbf{b}_k$ the column of $\mathbf{B}$ above $\mathbf{c}_k$. The corresponding columns of the block matrix are $(\mathbf{a}_j; \mathbf{0})$ and $(\mathbf{b}_k; \mathbf{c}_k)$. Suppose $\sum_j \alpha_j(\mathbf{a}_j; \mathbf{0}) + \sum_k \gamma_k(\mathbf{b}_k; \mathbf{c}_k) = \mathbf{0}$. The bottom half says $\sum_k \gamma_k\mathbf{c}_k = \mathbf{0}$, so every $\gamma_k = 0$. The top half then says $\sum_j \alpha_j\mathbf{a}_j = \mathbf{0}$, so every $\alpha_j = 0$. These $r_A + r_C$ columns are independent, which proves the bound. For strictness take $\mathbf{A} = [0]$, $\mathbf{B} = [1]$, $\mathbf{C} = [0]$: the matrix $\begin{bmatrix} 0 & 1 \\ 0 & 0 \end{bmatrix}$ has rank 1 but $\operatorname{rank}(\mathbf{A}) + \operatorname{rank}(\mathbf{C}) = 0$.

$\square$

Part (b) has a statistical reading. Appending a column $\mathbf{z}$ to a design matrix $\mathbf{X}$ raises the rank by 1 if $\mathbf{z}$ is not in $\mathcal{C}(\mathbf{X})$, and leaves it unchanged if $\mathbf{z} \in \mathcal{C}(\mathbf{X})$. A new predictor adds information exactly when it is not an exact combination of the old ones. Part (b) also decides consistency: $\mathbf{A}\mathbf{x} = \mathbf{b}$ has a solution exactly when $\operatorname{rank}[\mathbf{A} \;\; \mathbf{b}] = \operatorname{rank}(\mathbf{A})$. Chapter 13 develops this fully.

Part (c) cannot be an equality in general, but for a different shape of block matrix there is an exact formula. Recall from Section 4.5 that if $\mathbf{A}_{11}$ is invertible, the *Schur complement* of $\mathbf{A}_{11}$ in the block matrix

$$
\mathbf{A} = \begin{bmatrix} \mathbf{A}_{11} & \mathbf{A}_{12} \\ \mathbf{A}_{21} & \mathbf{A}_{22} \end{bmatrix}
$$

is $\mathbf{A}/\mathbf{A}_{11} = \mathbf{A}_{22} - \mathbf{A}_{21}\mathbf{A}_{11}^{-1}\mathbf{A}_{12}$. It is the entry left in the lower right corner after block elimination.

**Theorem 7.18 (Rank and the Schur complement).** If $\mathbf{A}_{11}$ is invertible, then

$$
\operatorname{rank}(\mathbf{A}) = \operatorname{rank}(\mathbf{A}_{11}) + \operatorname{rank}(\mathbf{A}/\mathbf{A}_{11})
$$

*Proof.* Block elimination multiplies on the left by an invertible matrix, and a block column operation multiplies on the right by another:

$$
\begin{bmatrix} \mathbf{I} & \mathbf{O} \\ -\mathbf{A}_{21}\mathbf{A}_{11}^{-1} & \mathbf{I} \end{bmatrix}
\begin{bmatrix} \mathbf{A}_{11} & \mathbf{A}_{12} \\ \mathbf{A}_{21} & \mathbf{A}_{22} \end{bmatrix}
\begin{bmatrix} \mathbf{I} & -\mathbf{A}_{11}^{-1}\mathbf{A}_{12} \\ \mathbf{O} & \mathbf{I} \end{bmatrix}
= \begin{bmatrix} \mathbf{A}_{11} & \mathbf{O} \\ \mathbf{O} & \mathbf{A}/\mathbf{A}_{11} \end{bmatrix}
$$

(The left product gives $\begin{bmatrix} \mathbf{A}_{11} & \mathbf{A}_{12} \\ \mathbf{O} & \mathbf{A}/\mathbf{A}_{11} \end{bmatrix}$; the right factor then replaces the upper right block by $-\mathbf{A}_{11}\mathbf{A}_{11}^{-1}\mathbf{A}_{12} + \mathbf{A}_{12} = \mathbf{O}$.) The two outer matrices are invertible, so by Section 7.3.2 the block matrix has the same rank as the block diagonal one, which is $\operatorname{rank}(\mathbf{A}_{11}) + \operatorname{rank}(\mathbf{A}/\mathbf{A}_{11})$ by Theorem 7.17(a).

$\square$

In words, the Schur complement counts the rank that the lower block rows add beyond the rank already supplied by the leading block. In particular, a matrix with an invertible leading block is invertible exactly when its Schur complement is invertible.

**Example 7.19.** Let $\mathbf{A}$ be the $3 \times 3$ matrix with rows $(2, 1, 3)$, $(1, 1, 2)$, $(3, 2, 5)$ (the third row is the sum of the first two). Take $\mathbf{A}_{11} = \begin{bmatrix} 2 & 1 \\ 1 & 1 \end{bmatrix}$, which has inverse $\begin{bmatrix} 1 & -1 \\ -1 & 2 \end{bmatrix}$ (multiply to check), $\mathbf{A}_{12} = (3, 2)'$, $\mathbf{A}_{21} = (3, 2)$, and $\mathbf{A}_{22} = 5$. Then $\mathbf{A}_{11}^{-1}\mathbf{A}_{12} = (1, 1)'$, $\mathbf{A}_{21}\mathbf{A}_{11}^{-1}\mathbf{A}_{12} = 3 + 2 = 5$, and the Schur complement is $5 - 5 = 0$. By Theorem 7.18, $\operatorname{rank}(\mathbf{A}) = 2 + 0 = 2$.

```python
M = np.array([[2, 1, 3], [1, 1, 2], [3, 2, 5]], dtype=float)
A11, A12, A21, A22 = M[:2, :2], M[:2, 2:], M[2:, :2], M[2:, 2:]
print(np.linalg.inv(A11))
schur = A22 - A21 @ np.linalg.solve(A11, A12)
print(schur, np.linalg.matrix_rank(M))
```

The output reproduces the inverse, a Schur complement of 0, and rank 2.

---

## 7.6 Rank in Practice: What `np.linalg.matrix_rank` Does, Previewing the SVD of Chapter 18

Everything so far is exact arithmetic. In floating point, the entries of a matrix come with rounding error of size about $10^{-16}$ times their magnitude, and the rank, which counts pivots or independent columns, is a discontinuous function: a tiny change can lift a rank 2 matrix to rank 3. Elimination with a rule "a pivot smaller than `tol` counts as zero" is one answer, and it works on the small examples of this chapter, but the size of a pivot depends on the order of the arithmetic and can mislead on a large table. The routine `np.linalg.matrix_rank` uses a more dependable quantity, the singular values of a matrix.

Chapter 18 defines the singular values properly. For now, the following description is enough. An $m \times n$ matrix has $\min(m, n)$ singular values, nonnegative numbers listed from the largest to the smallest. The rank equals the number of nonzero singular values, and the smallest one measures how close the matrix is to a matrix of lower rank: it is small exactly when some combination of the columns is nearly zero. Chapter 18 makes the last sentence precise. The function `np.linalg.svd(A, compute_uv=False)` returns the list, and `np.linalg.matrix_rank` counts the entries above a tolerance, by default the largest singular value times $\max(m, n)$ times the machine epsilon, which is about $2.2 \times 10^{-16}$.

We test this on a simulated table with known truth. Take 200 simulated students with hours studied drawn between 1 and 10, a second unrelated predictor (a simulated grade average), and four columns: a column of ones, the hours, the minutes, and the grade average. When the minutes are an exact copy, $60\,\mathbf{h}$, the true rank is 3. Now add noise of size $s$ to the minutes column and watch the computed rank.

```python
rng = np.random.default_rng(7)
n_s = 200
hours_s = rng.uniform(1, 10, size=n_s)  # simulated hours studied
gpa = rng.normal(3.0, 0.4, size=n_s)    # an unrelated second predictor
z = rng.normal(size=n_s)                # a fixed noise direction


def design(s):
    minutes = 60 * hours_s + s * z      # s = 0 is an exact copy
    return np.column_stack([np.ones(n_s), hours_s, minutes, gpa])


eps = np.finfo(float).eps
for s in [0.0, 1e-9, 1e-6, 1e-3]:
    Xs = design(s)
    sv = np.linalg.svd(Xs, compute_uv=False)
    tol = sv[0] * max(Xs.shape) * eps
    count = int(np.sum(sv > tol))
    print(f"s={s:6.0e}  smallest {sv[-1]:9.2e}  tol {tol:8.2e}  "
          f"count {count}  matrix_rank {np.linalg.matrix_rank(Xs)}")
sv0 = np.linalg.svd(design(0.0), compute_uv=False)
print(" ".join(f"{v:.3e}" for v in sv0))
```

The exact copy has singular values of order $5 \times 10^3$, $20$, and $1.7$, then a fourth of order $10^{-14}$, far below the tolerance of about $2.3 \times 10^{-10}$, so both our own count and `matrix_rank` give 3. With noise of size $10^{-9}$ the smallest singular value is $2.2 \times 10^{-10}$, still just under the tolerance, and the reported rank is 3. At $10^{-6}$ it is $2.2 \times 10^{-7}$, above the tolerance, and the reported rank is 4. At $10^{-3}$ the smallest singular value is $2.2 \times 10^{-4}$, and the rank is still reported as 4, yet the minutes column is a copy of the hours column to within a rounding error of about a thousandth of a minute. Figure 7.2 shows the whole picture.

![Figure 7.2. Left: the four singular values of the design matrix when the minutes are an exact copy of $60$ times the hours (orange) and when noise of size 0.001 is added (blue). The dashed line is the tolerance used by `np.linalg.matrix_rank`. Right: the smallest singular value as the noise grows. The computed rank is 3 until the smallest singular value crosses the tolerance, and 4 afterward.](../figures/ch07/fig_7_2_numerical_rank.png)

The left panel shows that the first three singular values do not move, and that the exact copy has a fourth many orders of magnitude below them. The right panel shows that the smallest singular value grows in proportion to the noise, and that the computed rank jumps from 3 to 4 where the dots cross the dashed line, between noise sizes $10^{-9}$ and $10^{-8}$.

Three lessons follow. First, numerical rank is a decision about a tolerance, and `matrix_rank` makes it with a default that suits rounding error. Data with measurement error much larger than rounding error, such as minutes rounded to the nearest whole number, are reported as full rank even though one predictor is almost redundant, so the rank alone does not warn you. The ratio of the largest to the smallest singular value does, and Chapter 21 develops that ratio as the condition number. Second, singular values depend on the units of the columns, so compare them after putting the columns on comparable scales. Third, when the truth is an exact copy, as in Example 7.7, the singular values show a clean gap, and that gap is how software decides to treat the table as rank deficient.

---

## 7.7 Python Lab: Bases for the Four Subspaces, and a Collinear Design Matrix

This lab has three parts: a collinear regression with known truth, a numerical check of the rank rules on random matrices, and the code for the two figures.

### 7.7.1 A Collinear Design Matrix

Simulate 200 students with true model score $= 2 + 3\,\text{hours} + \text{noise}$, and fit it twice with `np.linalg.lstsq`, which Chapter 10 explains: once on the sensible design $[\mathbf{1}, \mathbf{h}]$ and once on the collinear design $[\mathbf{1}, \mathbf{h}, 60\,\mathbf{h}]$.

```python
rng = np.random.default_rng(3)
n = 200
h = rng.uniform(1, 10, size=n)                # simulated hours
y = 2 + 3 * h + rng.normal(0, 2, size=n)      # simulated scores, known truth
X2 = np.column_stack([np.ones(n), h])
X3 = np.column_stack([np.ones(n), h, 60 * h])
b2 = np.linalg.lstsq(X2, y, rcond=None)[0]
b3 = np.linalg.lstsq(X3, y, rcond=None)[0]
print(b2, b3)
print(np.linalg.matrix_rank(X3), np.linalg.matrix_rank(X3.T @ X3))
print(np.allclose(X2 @ b2, X3 @ b3))
c = np.array([0.0, 60.0, -1.0])               # the null vector of X3
print(np.allclose(X3 @ (b3 + 5 * c), X3 @ b3))
print(b3[1] + 60 * b3[2])
```

The two-column fit gives an intercept of 2.24 and a slope of 2.97, near the truth of 2 and 3. The three-column design has rank 2, so $\mathbf{X}_3'\mathbf{X}_3$ is singular. The routine still returns coefficients, but the hours and minutes coefficients are $0.001$ and $0.049$ separately and have no meaning on their own. What is determined is the combination $b_1 + 60\,b_2 = 2.97$, the effective slope per hour, and the fitted values, which agree with the two-column fit. Adding any multiple of the null vector $\mathbf{c}$ leaves the fitted values unchanged, so the data cannot choose among the coefficient vectors $\mathbf{b}_3 + t\,\mathbf{c}$. Chapter 13 explains why `lstsq` returns this particular one, the shortest.

### 7.7.2 Checking the Rank Rules

A theorem is proved once, and a numerical check catches typing slips in code and builds trust. We generate random matrices of known rank as products of two thin factors, and test every rule of this chapter. Ranks come from `np.linalg.matrix_rank`, and the bases of the four subspaces from the from-scratch functions of Section 7.2. One extra line counts pivots from the from-scratch elimination for the rank of $\mathbf{A}'\mathbf{A}$, to show what a fixed tolerance can do.

```python
rng = np.random.default_rng(2024)


def random_matrix(m, n, r):
    """A random m by n matrix of rank r (a product of two thin factors)."""
    return rng.normal(size=(m, r)) @ rng.normal(size=(r, n))


def rk(M):
    return np.linalg.matrix_rank(M)


def rk_elim(M):
    return len(rref(M)[1])


checks = {"rank-nullity": [], "four dimensions": [], "product": [],
          "Sylvester": [], "sum": [], "A'A": [], "Schur": [],
          "A'A by pivots": []}
for _ in range(300):
    m, n, p = rng.integers(2, 8, size=3)
    ra = rng.integers(1, min(m, n) + 1)
    rb = rng.integers(1, min(n, p) + 1)
    A_ = random_matrix(m, n, ra)
    B_ = random_matrix(n, p, rb)
    col, row, null, left = four_subspaces(A_)
    checks["rank-nullity"].append(rk(A_) + null.shape[1] == n)
    dims = (col.shape[1], row.shape[1], null.shape[1], left.shape[1])
    checks["four dimensions"].append(
        dims == (ra, ra, n - ra, m - ra)
        and np.allclose(A_ @ null, 0) and np.allclose(left.T @ A_, 0))
    rab = rk(A_ @ B_)
    checks["product"].append(rab <= min(ra, rb))
    checks["Sylvester"].append(rab >= ra + rb - n)
    C_ = random_matrix(m, n, rng.integers(1, min(m, n) + 1))
    rc = rk(C_)
    checks["sum"].append(abs(ra - rc) <= rk(A_ + C_) <= ra + rc)
    checks["A'A"].append(rk(A_.T @ A_) == ra == rk(A_ @ A_.T))
    checks["A'A by pivots"].append(
        rk_elim(A_.T @ A_) == ra == rk_elim(A_ @ A_.T))
    S_ = random_matrix(6, 6, 3)                # rank 3, leading block ok
    schur_ = S_[2:, 2:] - S_[2:, :2] @ np.linalg.solve(S_[:2, :2],
                                                       S_[:2, 2:])
    checks["Schur"].append(
        rk(S_) == 2 + np.linalg.matrix_rank(schur_, tol=1e-8))
for name, flags in checks.items():
    print(f"{name:16s} {sum(flags)} of {len(flags)}")
```

Every rule holds in all 300 trials (the Schur check uses the looser tolerance $10^{-8}$, because the computed Schur complement carries rounding error from the linear solve). The one exception is the last line, which is a lesson and not a failure of a theorem: counting pivots with the absolute tolerance $10^{-10}$ miscounts the rank of $\mathbf{A}'\mathbf{A}$ or $\mathbf{A}\mathbf{A}'$ in 2 of the 300 trials, because the rounding error left in a pivot can exceed the tolerance after several elimination steps. The singular-value routine of Section 7.6 agrees with the theorem every time. The `rref` of Section 7.2 is meant for hand-sized examples where we can see the pivots, and `matrix_rank` is the routine to trust on a random or messy matrix.

### 7.7.3 Drawing the Figures

The two figures of the chapter come from the code below. Figure 7.1 is drawn from rectangles and lines, and Figure 7.2 reuses `design` from Section 7.6.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from pathlib import Path

Path("figures/ch07").mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GRAY = "#1f77b4", "#d95f02", "#666666"

# Figure 7.1: schematic of the four fundamental subspaces
fig, ax = plt.subplots(figsize=(10, 4.6))
ax.set_xlim(0, 10)
ax.set_ylim(0, 4.6)
ax.axis("off")
for x0, name in [(0.3, r"$\mathbb{R}^n$ (inputs $\mathbf{x}$)"),
                 (6.0, r"$\mathbb{R}^m$ (outputs $\mathbf{A}\mathbf{x}$)")]:
    ax.add_patch(Rectangle((x0, 0.4), 3.7, 3.7, fill=False, ec=GRAY, lw=1.5))
    ax.text(x0 + 0.1, 3.8, name, fontsize=11)
    cx, cy = x0 + 1.85, 2.25
    ax.plot([cx - 1.4, cx + 1.4], [cy, cy], color=BLUE, lw=5, alpha=0.8)
    ax.plot([cx, cx], [cy - 1.3, cy + 1.2], color=ORANGE, lw=5, alpha=0.8)
    ax.plot([cx + 0.18, cx + 0.18, cx], [cy, cy + 0.18, cy + 0.18],
            color="black", lw=1)
    ax.plot([cx], [cy], "o", color="black")
ax.text(0.8, 2.45, r"$\mathcal{C}(\mathbf{A}')$" "\n" r"dim $r$",
        color=BLUE, fontsize=11)
ax.text(2.25, 0.65, r"$\mathcal{N}(\mathbf{A})$" "\n" r"dim $n-r$",
        color=ORANGE, fontsize=11)
ax.text(6.5, 2.45, r"$\mathcal{C}(\mathbf{A})$" "\n" r"dim $r$",
        color=BLUE, fontsize=11)
ax.text(7.95, 0.65, r"$\mathcal{N}(\mathbf{A}')$" "\n" r"dim $m-r$",
        color=ORANGE, fontsize=11)
ax.add_patch(FancyArrowPatch((4.1, 2.25), (5.9, 2.25), arrowstyle="-|>",
                             mutation_scale=18, color="black", lw=1.5))
ax.text(4.3, 2.45, r"$\mathbf{x}\mapsto\mathbf{A}\mathbf{x}$", fontsize=11)
ax.text(4.1, 1.4, r"$\mathbf{A}\mathbf{x}=\mathbf{0}$ for" "\n"
        r"$\mathbf{x}$ in $\mathcal{N}(\mathbf{A})$", color=ORANGE,
        fontsize=10)
fig.tight_layout()
fig.savefig("figures/ch07/fig_7_1_four_subspaces.png", dpi=150)
plt.close(fig)

# Figure 7.2: numerical rank of the nearly redundant design
scales = 10.0 ** np.arange(-14, 1, 0.5)
smallest, ranks, tols = [], [], []
for s in scales:
    Xs = design(s)
    sv = np.linalg.svd(Xs, compute_uv=False)
    smallest.append(sv[-1])
    tols.append(sv[0] * max(Xs.shape) * eps)
    ranks.append(np.linalg.matrix_rank(Xs))
smallest, ranks = np.array(smallest), np.array(ranks)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
sv0 = np.linalg.svd(design(0.0), compute_uv=False)
sv3 = np.linalg.svd(design(1e-3), compute_uv=False)
idx = np.arange(1, 5)
axes[0].semilogy(idx, sv0, "o-", color=ORANGE, label="exact copy")
axes[0].semilogy(idx, sv3, "s-", color=BLUE, label="noise sd 0.001")
axes[0].axhline(tols[0], color=GRAY, ls="--", lw=1)
axes[0].text(1.05, tols[0] * 2.5, "tolerance", color=GRAY)
axes[0].set_xticks(idx)
axes[0].set_xlabel("position in the sorted list")
axes[0].set_ylabel("singular value")
axes[0].set_title("Four singular values of the design", fontsize=11)
axes[0].legend(loc="upper right")
axes[0].grid(alpha=0.3)
for rk_, col_, lab in [(3, ORANGE, "numerical rank 3"),
                       (4, BLUE, "numerical rank 4")]:
    sel = ranks == rk_
    axes[1].loglog(scales[sel], smallest[sel], "o", color=col_, label=lab)
axes[1].loglog(scales, tols, "--", color=GRAY, lw=1, label="tolerance")
axes[1].set_xlabel("size of the noise added to the minutes column")
axes[1].set_ylabel("smallest singular value")
axes[1].set_title("Where the numerical rank jumps", fontsize=11)
axes[1].legend()
axes[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figures/ch07/fig_7_2_numerical_rank.png", dpi=150)
plt.close(fig)
print(scales[ranks == 4][0])
```

Open the two PNG files in `figures/ch07/` and compare them with the claims in the text: the dimensions in Figure 7.1, and in Figure 7.2 the gap between the third and fourth singular values and the crossing of the tolerance line.

---

## Exercises

### Math Exercises

#### Warm-Up

**7.1.** Let $\mathbf{B} = \begin{bmatrix} 1 & 2 & 1 \\ 2 & 4 & 3 \\ 3 & 6 & 4 \end{bmatrix}$. Find its reduced row echelon form, its rank and nullity, and a basis for each of $\mathcal{C}(\mathbf{B})$, $\mathcal{C}(\mathbf{B}')$, $\mathcal{N}(\mathbf{B})$, and $\mathcal{N}(\mathbf{B}')$.

**7.2.** A $5 \times 8$ matrix has rank 3. Give the dimensions of its four fundamental subspaces. Can a $4 \times 7$ matrix have nullity 2? Explain.

**7.3.** Write $\mathbf{A} = \begin{bmatrix} 2 & 4 & 6 \\ 1 & 2 & 3 \\ 3 & 6 & 9 \end{bmatrix}$ as $\mathbf{u}\mathbf{v}'$ for two vectors, and state its rank, nullity, and a basis of its column space and row space.

**7.4.** A regression of exam score on a constant, $x$, and $x^2$ is run with $x = (1, 1, 2, 2)'$ (four students, two distinct values of $x$). Build $\mathbf{X}$, find $\operatorname{rank}(\mathbf{X})$, find a nonzero vector in $\mathcal{N}(\mathbf{X})$, and say whether $\mathbf{X}'\mathbf{X}$ is invertible.

**7.5.** Six students are in group A (three of them) or group B (three of them). The design matrix has a column of ones, a column $\mathbf{d}_A$ with 1 for group A and 0 otherwise, and a column $\mathbf{d}_B$ with 1 for group B and 0 otherwise. Find the rank of $\mathbf{X} = [\mathbf{1} \;\; \mathbf{d}_A \;\; \mathbf{d}_B]$, a null vector of $\mathbf{X}$, and say whether $\mathbf{X}'\mathbf{X}$ is invertible.

**7.6.** Let $\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 2 & 4 \end{bmatrix}$, $\mathbf{b}_1 = (3, 6)'$, and $\mathbf{b}_2 = (1, 0)'$. For each $\mathbf{b}$, compare $\operatorname{rank}[\mathbf{A} \;\; \mathbf{b}]$ with $\operatorname{rank}(\mathbf{A})$ and decide whether $\mathbf{A}\mathbf{x} = \mathbf{b}$ has a solution. Then find $\operatorname{rank}\begin{bmatrix} \mathbf{A} & \mathbf{O} \\ \mathbf{O} & \mathbf{I}_2 \end{bmatrix}$.

#### Core

**7.7.** Prove that $\operatorname{rank}(\mathbf{A}) + \operatorname{nullity}(\mathbf{A}') = m$ for an $m \times n$ matrix $\mathbf{A}$, and conclude that the four fundamental subspaces have dimensions $r$, $n - r$, $r$, $m - r$.

**7.8.** Let $\mathbf{A}$ be $m \times n$ with full column rank ($\operatorname{rank}(\mathbf{A}) = n$) and let $\mathbf{B}$ be $n \times p$. Show that $\mathcal{N}(\mathbf{A}\mathbf{B}) = \mathcal{N}(\mathbf{B})$ and $\operatorname{rank}(\mathbf{A}\mathbf{B}) = \operatorname{rank}(\mathbf{B})$. State and prove the analogous statement for a matrix with full row rank multiplying on the other side.

**7.9.** Show that $\mathcal{C}(\mathbf{A}'\mathbf{A}) = \mathcal{C}(\mathbf{A}')$ for every real matrix $\mathbf{A}$. Deduce that the normal equations $\mathbf{A}'\mathbf{A}\mathbf{x} = \mathbf{A}'\mathbf{b}$ have a solution for every $\mathbf{b} \in \mathbb{R}^m$, whether or not $\mathbf{A}'\mathbf{A}$ is invertible.

**7.10.** Let $\mathbf{A}$ be $n \times n$ with $\mathbf{A}^2 = \mathbf{O}$. Show that $\operatorname{rank}(\mathbf{A}) \le n/2$. Give a $4 \times 4$ example with rank 2.

**7.11.** Let $\mathbf{A}$ be $3 \times 4$ and $\mathbf{B}$ be $4 \times 3$ with $\mathbf{A}\mathbf{B} = \mathbf{I}_3$. Show that $\operatorname{rank}(\mathbf{A}) = \operatorname{rank}(\mathbf{B}) = 3$ and that $\mathbf{B}\mathbf{A} \ne \mathbf{I}_4$.

**7.12.** Let $\mathbf{A}$ be $n \times n$ with $\mathbf{A}^2 = \mathbf{A}$. Show that $\operatorname{rank}(\mathbf{A}) + \operatorname{rank}(\mathbf{I} - \mathbf{A}) = n$.

**7.13.** Find a rank factorization $\mathbf{A} = \mathbf{F}\mathbf{G}$ of $\mathbf{A} = \begin{bmatrix} 1 & 0 & 2 \\ 2 & 1 & 5 \\ 3 & 1 & 7 \end{bmatrix}$ from its pivots, and write $\mathbf{A}$ as a sum of two outer products.

**7.14.** Prove that an $m \times n$ matrix has rank 1 if and only if $\mathbf{A} = \mathbf{u}\mathbf{v}'$ for some nonzero $\mathbf{u} \in \mathbb{R}^m$ and $\mathbf{v} \in \mathbb{R}^n$.

**7.15.** Show that $\operatorname{rank}[\mathbf{A} \;\; \mathbf{B}] = \operatorname{rank}(\mathbf{A})$ if and only if every column of $\mathbf{B}$ lies in $\mathcal{C}(\mathbf{A})$. Use this to show that if $\mathbf{X}$ is $n \times p$ with full column rank and $\mathbf{z} \in \mathbb{R}^n$, then $[\mathbf{X} \;\; \mathbf{z}]$ has full column rank if and only if $\mathbf{z} \notin \mathcal{C}(\mathbf{X})$.

**7.16.** Show that for any $m \times n$ matrix $\mathbf{A}$ and nonzero vectors $\mathbf{u} \in \mathbb{R}^m$, $\mathbf{v} \in \mathbb{R}^n$, $\lvert\operatorname{rank}(\mathbf{A} + \mathbf{u}\mathbf{v}') - \operatorname{rank}(\mathbf{A})\rvert \le 1$. Give $2 \times 2$ examples in which the rank goes up, stays the same, and goes down.

#### Stretch

**7.17.** Show that $\operatorname{rank}(\mathbf{A}\mathbf{B}) = \operatorname{rank}(\mathbf{B}) - \dim\bigl(\mathcal{N}(\mathbf{A}) \cap \mathcal{C}(\mathbf{B})\bigr)$ for $\mathbf{A}$ of size $m \times n$ and $\mathbf{B}$ of size $n \times p$. Use it to say exactly when $\operatorname{rank}(\mathbf{A}\mathbf{B}) = \operatorname{rank}(\mathbf{B})$, and recover the first claim of Exercise 7.8.

**7.18.** Let $\mathbf{X} = [\mathbf{x}_1 \;\; \mathbf{x}_2]$ be an $n \times 2$ matrix with $\mathbf{x}_1 \ne \mathbf{0}$. Take the Schur complement of the $1 \times 1$ block $\mathbf{x}_1'\mathbf{x}_1$ in $\mathbf{X}'\mathbf{X}$ and show that it equals $\lVert\mathbf{x}_2\rVert^2 - (\mathbf{x}_1'\mathbf{x}_2)^2/\lVert\mathbf{x}_1\rVert^2$. Use Theorem 7.18 and Theorem 7.12 to show that $\mathbf{X}$ has rank 2 if and only if this number is positive, and connect this with the equality case of the Cauchy-Schwarz inequality of Chapter 1.

**7.19.** Show that every $m \times n$ matrix of rank $r \ge 1$ has an $r \times r$ submatrix that is invertible, formed by $r$ rows and the $r$ pivot columns. (Hint: apply row rank equals column rank to the matrix of pivot columns.)

**7.20.** Let $\mathbf{X}$ be an $n \times p$ matrix with $p > n$. Show that $\mathbf{X}'\mathbf{X}$ is singular, and describe in words what this says about fitting more coefficients than there are observations.

### Coding Exercises

**7.C1.** Generate 500 random matrices with sizes between 2 and 9 in each dimension and random ranks, using `rng = np.random.default_rng(10)` and the factor construction of Section 7.7.2. For each one, compute bases for the four subspaces with the functions of Section 7.2 and verify, in code, that the four dimensions are $r$, $r$, $n - r$, $m - r$, that $\mathbf{A}$ annihilates the null-space basis, that the left null-space basis annihilates $\mathbf{A}$ from the left, and that every row-space basis vector is orthogonal to every null-space basis vector. Print how many of the 500 trials pass each check.

**7.C2.** Reproduce Example 7.7 at scale. Simulate $n = 100$ students with `rng = np.random.default_rng(5)`, hours uniform on $[1, 10]$, and score $= 40 + 5\,\text{hours} + $ standard normal noise times 3. Build the design $[\mathbf{1}, \text{hours}, \text{minutes}]$ with minutes $= 60 \times$ hours. Print the rank of $\mathbf{X}$ and $\mathbf{X}'\mathbf{X}$, fit by `np.linalg.lstsq`, and show that the fitted values equal those of the design $[\mathbf{1}, \text{hours}]$. Then add 50 different multiples of the null vector $(0, 60, -1)'$ to the fitted coefficient vector and show that the fitted values never change.

**7.C3.** For a $50 \times 5$ matrix of rank 3 built as a product of random factors (seed 21), add noise of size $s$ for $s = 10^{-15}, 10^{-14}, \dots, 10^{-1}$ and record `np.linalg.matrix_rank` and the third and fourth singular values. State where the computed rank jumps from 3 to 5 and how the jump relates to the tolerance used by the library, which is $\max(m, n)$ times the machine epsilon times the largest singular value.

**7.C4.** Test the rank rules on random matrices whose ranks you control, using seed 33: (a) $\operatorname{rank}(\mathbf{A}\mathbf{B}) \le \min$ and Sylvester's lower bound, over 1,000 trials, and report in how many trials Sylvester's bound holds with equality; (b) the Schur complement identity of Theorem 7.18 for block matrices of rank 4 and size $8 \times 8$ with a leading $3 \times 3$ block; (c) the strict inequality in Theorem 7.17(c), by finding a block upper triangular matrix whose rank exceeds $\operatorname{rank}(\mathbf{A}) + \operatorname{rank}(\mathbf{C})$.

---

## What Comes Next

This chapter counted the independent directions in a matrix and organized the four subspaces that a matrix defines. Chapter 8 studies how subspaces fit together: the sum of two subspaces and its dimension formula, direct sums and complements, and projectors, the matrices that split a vector into a piece in one subspace and a piece in another. In Chapter 9 we add the geometry of angles and lengths from Chapter 1 to the picture. The right angles in Figure 7.1 become the orthogonal complements and the Fundamental Theorem of Linear Algebra, and Chapter 10 puts the rank results of this chapter to work in regression, where $\operatorname{rank}(\mathbf{X}'\mathbf{X}) = \operatorname{rank}(\mathbf{X})$ decides when the normal equations have a unique solution.
