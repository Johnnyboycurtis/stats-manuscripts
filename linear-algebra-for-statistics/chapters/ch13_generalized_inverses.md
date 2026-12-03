# Chapter 13: Generalized Inverses and the General Solution of Linear Systems

A regression program is given a table with a column of ones and one indicator column for each of three tutoring sections. The three indicators add up to the column of ones, so one column is redundant. The program does not crash, and it reports a coefficient for every column, but the numbers depend on the software. Another program, run on the same data, reports different coefficients and exactly the same fitted values. Both are correct: the data determine the fitted values and leave the coefficients undetermined up to a family of equally good vectors. Which member of the family should be reported?

This chapter answers that question for every linear system, not only those from regression. A system $\mathbf{A}\mathbf{x} = \mathbf{b}$ may have no solution, one solution, or infinitely many, and we must say when each happens and what all the solutions look like. For an invertible matrix, $\mathbf{A}^{-1}\mathbf{b}$ settles everything. For a matrix that is not square, or not invertible, we need a replacement. We build two. The first, a generalized inverse, exists for every matrix and gives every solution of every consistent system, but it is far from unique. The second, the Moore-Penrose inverse, is unique, and it picks the shortest vector from the family of solutions.

By the end you will be able to write the general solution of a consistent system, decide consistency from ranks, construct a generalized inverse from the reduced echelon form, and compute the Moore-Penrose inverse from a rank factorization. You will also know why `np.linalg.lstsq` and `np.linalg.pinv` return the coefficient vector they do when a design matrix has a redundant column.

> **Chapter at a Glance**
>
> - **General solution (§13.1):** Every solution of a consistent system is a particular solution plus a vector of the null space.
> - **Consistency (§13.2):** $\mathbf{A}\mathbf{x} = \mathbf{b}$ is solvable exactly when $\operatorname{rank}[\mathbf{A} \mid \mathbf{b}] = \operatorname{rank}(\mathbf{A})$, and the normal equations are always solvable.
> - **Generalized inverse (§13.3):** A matrix $\mathbf{A}^{-}$ with $\mathbf{A}\mathbf{A}^{-}\mathbf{A} = \mathbf{A}$ exists for every $\mathbf{A}$, and is unique only when $\mathbf{A}$ is invertible.
> - **Solving with $\mathbf{A}^{-}$ (§13.4):** The system is consistent exactly when $\mathbf{A}\mathbf{A}^{-}\mathbf{b} = \mathbf{b}$, and then $\mathbf{A}^{-}\mathbf{b} + (\mathbf{I} - \mathbf{A}^{-}\mathbf{A})\mathbf{w}$ gives every solution.
> - **Moore-Penrose inverse (§13.5):** The unique $\mathbf{A}^{+}$ with four conditions, the formula $\mathbf{G}'(\mathbf{G}\mathbf{G}')^{-1}(\mathbf{F}'\mathbf{F})^{-1}\mathbf{F}'$ for a rank factorization $\mathbf{A} = \mathbf{F}\mathbf{G}$, and $\mathbf{A}^{+}\mathbf{b}$ as the minimum-norm least squares solution.
> - **Lab (§13.6):** Generalized inverses from scratch, `np.linalg.pinv`, and a regression with a redundant predictor.

The chapter uses these earlier results, each restated where needed. From Chapters 5 to 8: the column space, null space, row space, and left null space, the rank-nullity theorem, rank factorization, the rank of $\mathbf{A}'\mathbf{A}$, and projectors. From Chapter 9: the orthogonal complement $\mathcal{S}^{\perp}$ and orthogonal projection $\mathbf{P}_{\mathcal{S}}$. From Chapter 10: least squares and the normal equations.

---

## 13.1 Null Spaces and the General Solution of $\mathbf{A}\mathbf{x} = \mathbf{b}$: One Particular Solution Plus the Null Space

Start with one equation in two unknowns, $x_1 + 2x_2 = 5$, the system $\mathbf{A}\mathbf{x} = b$ with $\mathbf{A} = \begin{bmatrix} 1 & 2 \end{bmatrix}$. In the plane the solutions form a line. The points $(5, 0)'$, $(1, 2)'$, and $(-1, 3)'$ are on it. Differences of solutions, such as $(5, 0)' - (1, 2)' = (4, -2)'$, satisfy $x_1 + 2x_2 = 0$, so they lie on the null space of $\mathbf{A}$, the line through the origin in the direction $(-2, 1)'$. The line of solutions is the null space line slid over to pass through one solution (Figure 13.1).

![Figure 13.1. The solutions of $x_1 + 2x_2 = 5$ form a line. It is the null space line of $\begin{bmatrix} 1 & 2 \end{bmatrix}$ moved to pass through the particular solution $(5, 0)'$. Adding a multiple of the null vector $(-2, 1)'$ moves from one solution to another.](../figures/ch13/fig_13_1_general_solution.png)

> **Recall.** The null space $\mathcal{N}(\mathbf{A})$ is the set of vectors $\mathbf{z}$ with $\mathbf{A}\mathbf{z} = \mathbf{0}$. Chapter 3 found a particular solution by setting the free variables to zero in the reduced echelon form, and Chapter 5 spanned $\mathcal{N}(\mathbf{A})$ by the special solutions.

**Theorem 13.1 (General solution).** Let $\mathbf{A}$ be $m \times n$ and $\mathbf{b} \in \mathbb{R}^m$. If $\mathbf{x}_p$ is one solution of $\mathbf{A}\mathbf{x} = \mathbf{b}$, then the set of all solutions is $\{\mathbf{x}_p + \mathbf{z} : \mathbf{z} \in \mathcal{N}(\mathbf{A})\}$.

*Proof.* If $\mathbf{z} \in \mathcal{N}(\mathbf{A})$, then $\mathbf{A}(\mathbf{x}_p + \mathbf{z}) = \mathbf{b} + \mathbf{0} = \mathbf{b}$. Conversely, if $\mathbf{A}\mathbf{x} = \mathbf{b}$, put $\mathbf{z} = \mathbf{x} - \mathbf{x}_p$. Then $\mathbf{A}\mathbf{z} = \mathbf{b} - \mathbf{b} = \mathbf{0}$, so $\mathbf{z} \in \mathcal{N}(\mathbf{A})$ and $\mathbf{x} = \mathbf{x}_p + \mathbf{z}$.

$\square$

So any solution can play the role of $\mathbf{x}_p$. A consistent system has exactly one solution when $\mathcal{N}(\mathbf{A}) = \{\mathbf{0}\}$ and infinitely many otherwise. If $\mathbf{z}_1, \dots, \mathbf{z}_k$ is a basis of $\mathcal{N}(\mathbf{A})$, every solution is $\mathbf{x}_p + t_1\mathbf{z}_1 + \cdots + t_k\mathbf{z}_k$, with $k = n - \operatorname{rank}(\mathbf{A})$ free parameters by rank-nullity. For $\mathbf{b} \ne \mathbf{0}$ the solution set is not a subspace, since it lacks $\mathbf{0}$. It is the null space translated by $\mathbf{x}_p$.

**Example 13.2 (A $3 \times 4$ system).** Let

$$
\mathbf{A} = \begin{bmatrix} 1 & 1 & 0 & 2 \\ 0 & 1 & 1 & 1 \\ 1 & 2 & 1 & 3 \end{bmatrix},
\qquad
\mathbf{b} = \begin{bmatrix} 4 \\ 3 \\ 7 \end{bmatrix}
$$

Row 3 of $\mathbf{A}$ is the sum of rows 1 and 2, and so is $b_3 = b_1 + b_2$. Subtracting row 2 from row 1 gives the reduced echelon form of $[\mathbf{A} \mid \mathbf{b}]$:

$$
\left[\begin{array}{cccc|c} 1 & 0 & -1 & 1 & 1 \\ 0 & 1 & 1 & 1 & 3 \\ 0 & 0 & 0 & 0 & 0 \end{array}\right]
$$

The pivots are in columns 1 and 2, so $\operatorname{rank}(\mathbf{A}) = 2$ and $x_3, x_4$ are free. The equations read $x_1 = 1 + x_3 - x_4$ and $x_2 = 3 - x_3 - x_4$. With the free variables zero, $\mathbf{x}_p = (1, 3, 0, 0)'$. The special solutions are $\mathbf{z}_1 = (1, -1, 1, 0)'$ and $\mathbf{z}_2 = (-1, -1, 0, 1)'$, so by Theorem 13.1 the solutions are

$$
\mathbf{x} = \begin{bmatrix} 1 \\ 3 \\ 0 \\ 0 \end{bmatrix}
+ s\begin{bmatrix} 1 \\ -1 \\ 1 \\ 0 \end{bmatrix}
+ t\begin{bmatrix} -1 \\ -1 \\ 0 \\ 1 \end{bmatrix}
= \begin{bmatrix} 1 + s - t \\ 3 - s - t \\ s \\ t \end{bmatrix}
$$

for any real $s$ and $t$. This system returns in Sections 13.2 to 13.5.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)
rank = np.linalg.matrix_rank

A = np.array([[1, 1, 0, 2],
              [0, 1, 1, 1],
              [1, 2, 1, 3]], dtype=float)
b = np.array([4.0, 3.0, 7.0])
x_p = np.array([1.0, 3.0, 0.0, 0.0])
z1 = np.array([1.0, -1.0, 1.0, 0.0])
z2 = np.array([-1.0, -1.0, 0.0, 1.0])
print(A @ x_p, A @ z1, A @ z2)

rng = np.random.default_rng(13)
s, t = rng.normal(size=2)
print(np.allclose(A @ (x_p + s * z1 + t * z2), b))
```

The particular solution reproduces $\mathbf{b}$, both special solutions go to zero, and a random choice of $(s, t)$ gives a solution.

The statistics link is the opening question. If a design matrix $\mathbf{X}$ has a null vector $\mathbf{z} \ne \mathbf{0}$, then $\boldsymbol{\beta}$ and $\boldsymbol{\beta} + t\,\mathbf{z}$ give the same fitted values $\mathbf{X}\boldsymbol{\beta}$ for every $t$. The coefficient vectors that fit equally well form a set $\boldsymbol{\beta}_p + \mathcal{N}(\mathbf{X})$, as Theorem 13.1 describes. Section 13.5 picks one point of it.

---

## 13.2 Rank and the Consistency of Linear Systems

Theorem 13.1 assumed that a solution exists. By the solvability theorem of Chapter 5, $\mathbf{A}\mathbf{x} = \mathbf{b}$ has a solution exactly when $\mathbf{b} \in \mathcal{C}(\mathbf{A})$, since $\mathbf{A}\mathbf{x}$ is a combination of the columns of $\mathbf{A}$. Rank turns this into a count.

**Theorem 13.3 (Consistency criterion).** The system $\mathbf{A}\mathbf{x} = \mathbf{b}$ has a solution if and only if $\operatorname{rank}[\mathbf{A} \mid \mathbf{b}] = \operatorname{rank}(\mathbf{A})$.

*Proof.* Every column of $\mathbf{A}$ is a column of $[\mathbf{A} \mid \mathbf{b}]$, so $\mathcal{C}(\mathbf{A}) \subseteq \mathcal{C}([\mathbf{A} \mid \mathbf{b}])$. If a solution exists, then $\mathbf{b} \in \mathcal{C}(\mathbf{A})$, every column of $[\mathbf{A} \mid \mathbf{b}]$ lies in $\mathcal{C}(\mathbf{A})$, and the two spaces are equal, with equal dimension. Conversely, if the ranks are equal, then $\mathcal{C}(\mathbf{A})$ is a subspace of $\mathcal{C}([\mathbf{A} \mid \mathbf{b}])$ of the same dimension, so it is the whole space (Chapter 6). Then $\mathbf{b} \in \mathcal{C}(\mathbf{A})$, and the system is consistent.

$\square$

In words, adding $\mathbf{b}$ as a column either leaves the rank alone (consistent) or raises it by one (inconsistent). The rank of $\mathbf{A}$ alone also says what can happen across all right-hand sides: the system is consistent for every $\mathbf{b}$ exactly when $\operatorname{rank}(\mathbf{A}) = m$, because then $\mathcal{C}(\mathbf{A}) = \mathbb{R}^m$, and it has at most one solution exactly when $\operatorname{rank}(\mathbf{A}) = n$, by Theorem 13.1 and rank-nullity (Exercise 13.6). Regression designs are tall, so some responses are out of reach of the columns, and the trouble in this chapter comes from $\operatorname{rank} < n$, a null vector.

**Example 13.4 (Two right-hand sides).** The matrix $\mathbf{A}$ of Example 13.2 has rank 2. With $\mathbf{b} = (4, 3, 7)'$ the augmented matrix still has rank 2. With $\mathbf{b}^{\ast} = (4, 3, 8)'$ its third row is $(1, 2, 1, 3 \mid 8)$ while rows 1 plus 2 give $(1, 2, 1, 3 \mid 7)$, so the rows are independent and the rank is 3. The second system has no solution: its reduced echelon form contains the row $(0, 0, 0, 0 \mid 1)$, the equation $0 = 1$. The obstruction can be named. The vector $\mathbf{y} = (1, 1, -1)'$ satisfies $\mathbf{y}'\mathbf{A} = \mathbf{0}'$, so any solution has $\mathbf{y}'\mathbf{b} = 0$. Here $\mathbf{y}'\mathbf{b} = 0$ but $\mathbf{y}'\mathbf{b}^{\ast} = -1$. Exercise 13.7 shows that such a test with the left null space is also sufficient.

The statistics link is a fact that Chapter 10 builds on. For a design matrix $\mathbf{X}$ and response $\mathbf{y}$, the normal equations are $\mathbf{X}'\mathbf{X}\boldsymbol{\beta} = \mathbf{X}'\mathbf{y}$.

**Theorem 13.5 (The normal equations are always consistent).** For every $n \times p$ matrix $\mathbf{X}$, $\mathcal{C}(\mathbf{X}'\mathbf{X}) = \mathcal{C}(\mathbf{X}')$, so $\mathbf{X}'\mathbf{X}\boldsymbol{\beta} = \mathbf{X}'\mathbf{y}$ has a solution for every $\mathbf{y} \in \mathbb{R}^n$.

*Proof.* The column space of a product lies in the column space of its first factor (Chapter 5), so $\mathcal{C}(\mathbf{X}'\mathbf{X}) \subseteq \mathcal{C}(\mathbf{X}')$. By the rank of $\mathbf{A}'\mathbf{A}$ in Chapter 7, $\operatorname{rank}(\mathbf{X}'\mathbf{X}) = \operatorname{rank}(\mathbf{X}) = \operatorname{rank}(\mathbf{X}')$, so the spaces have equal dimension and are equal. Since $\mathbf{X}'\mathbf{y} \in \mathcal{C}(\mathbf{X}')$, it lies in $\mathcal{C}(\mathbf{X}'\mathbf{X})$.

$\square$

Even when $\mathbf{X}'\mathbf{X}$ cannot be inverted, the normal equations have solutions. They form the set $\boldsymbol{\beta}_p + \mathcal{N}(\mathbf{X}'\mathbf{X})$, and $\mathcal{N}(\mathbf{X}'\mathbf{X}) = \mathcal{N}(\mathbf{X})$ by Chapter 7.

```python
b_bad = np.array([4.0, 3.0, 8.0])
print(rank(A), rank(np.column_stack([A, b])),
      rank(np.column_stack([A, b_bad])))

hours = np.array([2, 3, 5, 6, 9], dtype=float)
score = np.array([60, 55, 72, 66, 87], dtype=float)
X = np.column_stack([np.ones(5), hours, 60 * hours])
gram = X.T @ X
print(rank(gram), rank(np.column_stack([gram, X.T @ score])))
```

The first line prints the ranks 2, 2, 3. For the five students with hours and minutes as two columns (the redundant design of Chapter 7), $\mathbf{X}'\mathbf{X}$ and $[\mathbf{X}'\mathbf{X} \mid \mathbf{X}'\mathbf{y}]$ both have rank 2, so the normal equations are consistent, with a line of solutions.

---

## 13.3 The Generalized Inverse

For an invertible matrix the only property of $\mathbf{A}^{-1}$ that solves $\mathbf{A}\mathbf{x} = \mathbf{b}$ is $\mathbf{A}\mathbf{A}^{-1}\mathbf{A} = \mathbf{A}$. Suppose a matrix $\mathbf{G}$ has $\mathbf{A}\mathbf{G}\mathbf{A} = \mathbf{A}$ and $\mathbf{A}\mathbf{x} = \mathbf{b}$ is consistent. Then $\mathbf{A}\mathbf{G}\mathbf{b} = \mathbf{A}\mathbf{G}\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{x} = \mathbf{b}$, so $\mathbf{G}\mathbf{b}$ is a solution. This suggests a definition.

**Definition 13.6 (Generalized inverse).** Let $\mathbf{A}$ be an $m \times n$ matrix. An $n \times m$ matrix, written $\mathbf{A}^{-}$, is a *generalized inverse* of $\mathbf{A}$ if $\mathbf{A}\mathbf{A}^{-}\mathbf{A} = \mathbf{A}$.

If $\mathbf{A}$ is invertible, $\mathbf{A}^{-1}$ is one. The symbol $\mathbf{A}^{-}$ stands for any matrix with the property, so a statement about $\mathbf{A}^{-}$ holds for every choice. Why introduce non-unique generalized inverses when Section 13.5 gives a unique one? First, proofs that hold for every $\mathbf{A}^{-}$ cover all valid parameterizations at once; second, dropping redundant predictors or imposing baseline constraints (as regression software does) corresponds to choosing a sparse $\mathbf{A}^{-}$ rather than the minimum-norm inverse $\mathbf{A}^{+}$.

**Example 13.7 (Many generalized inverses).** Let $\mathbf{A} = \mathbf{1}\mathbf{1}' = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}$. For any $2 \times 2$ matrix $\mathbf{G}$, $\mathbf{A}\mathbf{G}\mathbf{A} = \mathbf{1}(\mathbf{1}'\mathbf{G}\mathbf{1})\mathbf{1}' = (\mathbf{1}'\mathbf{G}\mathbf{1})\,\mathbf{A}$, and $\mathbf{1}'\mathbf{G}\mathbf{1}$ is the sum of the entries of $\mathbf{G}$. So $\mathbf{G}$ is a generalized inverse exactly when its entries add to 1. The matrices $\begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}$, $\begin{bmatrix} 0 & 0 \\ 0 & 1 \end{bmatrix}$, and $\tfrac14\begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}$ qualify, and $\begin{bmatrix} 1 & 1 \\ 0 & 0 \end{bmatrix}$ does not. With $\mathbf{b} = (2, 2)'$ they give the solutions $(2, 0)'$, $(0, 2)'$, and $(1, 1)'$ of $x_1 + x_2 = 2$: all solve it, and they differ.

Does every matrix have one? We construct it from a rank factorization (Chapter 7): a matrix of rank $r \ge 1$ is $\mathbf{A} = \mathbf{F}\mathbf{G}$ with $\mathbf{F}$ of size $m \times r$ and $\mathbf{G}$ of size $r \times n$, both of rank $r$. One choice takes the pivot columns of $\mathbf{A}$ as $\mathbf{F}$ and the nonzero rows of the reduced echelon form as $\mathbf{G}$.

**Lemma 13.8 (One-sided inverses of full-rank factors).** If $\mathbf{F}$ is $m \times r$ and $\mathbf{G}$ is $r \times n$, both of rank $r$, then $\mathbf{F}'\mathbf{F}$ and $\mathbf{G}\mathbf{G}'$ are invertible, and $\bigl[(\mathbf{F}'\mathbf{F})^{-1}\mathbf{F}'\bigr]\mathbf{F} = \mathbf{I}_r$ and $\mathbf{G}\bigl[\mathbf{G}'(\mathbf{G}\mathbf{G}')^{-1}\bigr] = \mathbf{I}_r$.

*Proof.* By the rank of $\mathbf{A}'\mathbf{A}$ in Chapter 7, $\operatorname{rank}(\mathbf{F}'\mathbf{F}) = \operatorname{rank}(\mathbf{G}\mathbf{G}') = r$, and a full-rank square matrix is invertible. The two products are $(\mathbf{F}'\mathbf{F})^{-1}(\mathbf{F}'\mathbf{F}) = \mathbf{I}_r$ and $(\mathbf{G}\mathbf{G}')(\mathbf{G}\mathbf{G}')^{-1} = \mathbf{I}_r$.

$\square$

**Theorem 13.9 (Existence).** Every matrix has a generalized inverse.

*Proof.* For the zero matrix, the zero matrix of the transposed size works. Otherwise let $\mathbf{A} = \mathbf{F}\mathbf{G}$ be a rank factorization of rank $r \ge 1$. Choose $\mathbf{L}$ with $\mathbf{L}\mathbf{F} = \mathbf{I}_r$ and $\mathbf{M}$ with $\mathbf{G}\mathbf{M} = \mathbf{I}_r$ (Lemma 13.8 gives one of each), and put $\mathbf{A}^{-} = \mathbf{M}\mathbf{L}$. Then

$$
\mathbf{A}\mathbf{A}^{-}\mathbf{A} = \mathbf{F}\,(\mathbf{G}\mathbf{M})\,(\mathbf{L}\mathbf{F})\,\mathbf{G} = \mathbf{F}\,\mathbf{I}_r\,\mathbf{I}_r\,\mathbf{G} = \mathbf{A}
$$

$\square$

The reduced echelon form supplies $\mathbf{L}$ and $\mathbf{M}$ with no inverse. Let $\mathbf{E}\mathbf{A} = \mathbf{R}$ with $\mathbf{E}$ invertible and $\mathbf{R}$ in reduced echelon form with pivot columns $p_1, \dots, p_r$. The pivot columns of $\mathbf{R}$ are $\mathbf{e}_1, \dots, \mathbf{e}_r$, so the pivot columns $\mathbf{F}$ of $\mathbf{A}$ satisfy $\mathbf{E}\mathbf{F} = \begin{bmatrix} \mathbf{I}_r \\ \mathbf{O} \end{bmatrix}$. The first $r$ rows of $\mathbf{E}$ form an $\mathbf{L}$ with $\mathbf{L}\mathbf{F} = \mathbf{I}_r$. The $n \times r$ matrix $\mathbf{M}$ with columns $\mathbf{e}_{p_1}, \dots, \mathbf{e}_{p_r}$ has $\mathbf{G}\mathbf{M} = \mathbf{I}_r$. So $\mathbf{M}\mathbf{L}$ has row $p_i$ equal to row $i$ of $\mathbf{E}$ for $i \le r$, and zero rows elsewhere.

**Example 13.10 (A generalized inverse by hand).** For $\mathbf{A}$ of Example 13.2, subtracting row 2 from row 1 and clearing row 3 gives

$$
\mathbf{E} = \begin{bmatrix} 1 & -1 & 0 \\ 0 & 1 & 0 \\ -1 & -1 & 1 \end{bmatrix},
\qquad
\mathbf{E}\mathbf{A} = \begin{bmatrix} 1 & 0 & -1 & 1 \\ 0 & 1 & 1 & 1 \\ 0 & 0 & 0 & 0 \end{bmatrix},
\qquad
\mathbf{A}^{-} = \begin{bmatrix} 1 & -1 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 0 \\ 0 & 0 & 0 \end{bmatrix}
$$

The pivot columns are 1 and 2, so rows 1 and 2 of $\mathbf{A}^{-}$ are rows 1 and 2 of $\mathbf{E}$, and rows 3 and 4 are zero. Check: $\mathbf{A}\mathbf{A}^{-}$ has columns $(1, 0, 1)'$, $(0, 1, 1)'$, and $\mathbf{0}$, so $\mathbf{A}\mathbf{A}^{-}\mathbf{A}$ has rows $\mathbf{a}_{1\ast}'$, $\mathbf{a}_{2\ast}'$, and their sum, which is $\mathbf{A}$.

**Theorem 13.11 (Properties).** Let $\mathbf{A}^{-}$ be a generalized inverse of $\mathbf{A}$, with $r = \operatorname{rank}(\mathbf{A})$. Then $\mathbf{A}\mathbf{A}^{-}$ and $\mathbf{A}^{-}\mathbf{A}$ are idempotent, $\mathcal{C}(\mathbf{A}\mathbf{A}^{-}) = \mathcal{C}(\mathbf{A})$, $\mathcal{N}(\mathbf{A}^{-}\mathbf{A}) = \mathcal{N}(\mathbf{A})$, and $\operatorname{rank}(\mathbf{A}\mathbf{A}^{-}) = \operatorname{rank}(\mathbf{A}^{-}\mathbf{A}) = r \le \operatorname{rank}(\mathbf{A}^{-})$.

*Proof.* $(\mathbf{A}\mathbf{A}^{-})^2 = (\mathbf{A}\mathbf{A}^{-}\mathbf{A})\mathbf{A}^{-} = \mathbf{A}\mathbf{A}^{-}$, and likewise for $\mathbf{A}^{-}\mathbf{A}$. Always $\mathcal{C}(\mathbf{A}\mathbf{A}^{-}) \subseteq \mathcal{C}(\mathbf{A})$, and $\mathbf{A} = (\mathbf{A}\mathbf{A}^{-})\mathbf{A}$ gives the reverse. If $\mathbf{A}\mathbf{x} = \mathbf{0}$ then $\mathbf{A}^{-}\mathbf{A}\mathbf{x} = \mathbf{0}$, and if $\mathbf{A}^{-}\mathbf{A}\mathbf{x} = \mathbf{0}$ then $\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{A}^{-}\mathbf{A}\mathbf{x} = \mathbf{0}$. The ranks follow from the column space, rank-nullity, and $r = \operatorname{rank}(\mathbf{A}\mathbf{A}^{-}\mathbf{A}) \le \operatorname{rank}(\mathbf{A}^{-})$.

$\square$

By Chapter 8, an idempotent matrix projects onto its column space along its null space, so $\mathbf{A}\mathbf{A}^{-}$ and $\mathbf{A}^{-}\mathbf{A}$ are projectors, usually slanted, whose complements depend on the choice of $\mathbf{A}^{-}$.

**Theorem 13.12 (The family of generalized inverses).** If $\mathbf{A}^{-}$ is one generalized inverse of $\mathbf{A}$, then for all $n \times m$ matrices $\mathbf{U}$ and $\mathbf{V}$,

$$
\mathbf{A}^{-} + (\mathbf{I}_n - \mathbf{A}^{-}\mathbf{A})\mathbf{U} + \mathbf{V}(\mathbf{I}_m - \mathbf{A}\mathbf{A}^{-})
$$

is also a generalized inverse of $\mathbf{A}$.

*Proof.* $\mathbf{A}(\mathbf{I}_n - \mathbf{A}^{-}\mathbf{A}) = \mathbf{A} - \mathbf{A}\mathbf{A}^{-}\mathbf{A} = \mathbf{O}$ and $(\mathbf{I}_m - \mathbf{A}\mathbf{A}^{-})\mathbf{A} = \mathbf{O}$, so multiplying the matrix by $\mathbf{A}$ on both sides leaves $\mathbf{A}\mathbf{A}^{-}\mathbf{A} = \mathbf{A}$.

$\square$

Exercise 13.9 shows that a matrix has exactly one generalized inverse only when it is square and invertible. Section 13.4 shows that for consistent systems the choice does not change the set of solutions.

---

## 13.4 Generalized Inverses and Solving Linear Systems

**Theorem 13.13 (Solving with a generalized inverse).** Let $\mathbf{A}^{-}$ be a generalized inverse of the $m \times n$ matrix $\mathbf{A}$ and $\mathbf{b} \in \mathbb{R}^m$.

1. $\mathbf{A}\mathbf{x} = \mathbf{b}$ is consistent if and only if $\mathbf{A}\mathbf{A}^{-}\mathbf{b} = \mathbf{b}$, and then $\mathbf{A}^{-}\mathbf{b}$ is a solution.
2. $\mathcal{N}(\mathbf{A}) = \mathcal{C}(\mathbf{I}_n - \mathbf{A}^{-}\mathbf{A})$.
3. When consistent, the solutions are exactly $\mathbf{A}^{-}\mathbf{b} + (\mathbf{I}_n - \mathbf{A}^{-}\mathbf{A})\mathbf{w}$ for $\mathbf{w} \in \mathbb{R}^n$ arbitrary.

*Proof.* (1) If $\mathbf{A}\mathbf{x} = \mathbf{b}$, then $\mathbf{A}\mathbf{A}^{-}\mathbf{b} = \mathbf{A}\mathbf{A}^{-}\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{x} = \mathbf{b}$. Conversely, if $\mathbf{A}\mathbf{A}^{-}\mathbf{b} = \mathbf{b}$, then $\mathbf{A}^{-}\mathbf{b}$ solves the system. (2) $\mathbf{A}(\mathbf{I}_n - \mathbf{A}^{-}\mathbf{A}) = \mathbf{O}$, so the columns of $\mathbf{I}_n - \mathbf{A}^{-}\mathbf{A}$ lie in $\mathcal{N}(\mathbf{A})$. If $\mathbf{A}\mathbf{z} = \mathbf{0}$, then $\mathbf{z} = \mathbf{z} - \mathbf{A}^{-}\mathbf{A}\mathbf{z} = (\mathbf{I}_n - \mathbf{A}^{-}\mathbf{A})\mathbf{z}$. (3) Apply Theorem 13.1 with $\mathbf{x}_p = \mathbf{A}^{-}\mathbf{b}$ and use (2).

$\square$

The vector $\mathbf{A}^{-}\mathbf{b}$ depends on the choice of $\mathbf{A}^{-}$, and the solution set does not.

**Example 13.14 (The $3 \times 4$ system again).** With $\mathbf{A}^{-}$ from Example 13.10 and $\mathbf{b} = (4, 3, 7)'$,

$$
\mathbf{A}^{-}\mathbf{b} = \begin{bmatrix} 4 - 3 \\ 3 \\ 0 \\ 0 \end{bmatrix} = \begin{bmatrix} 1 \\ 3 \\ 0 \\ 0 \end{bmatrix},
\qquad
\mathbf{A}\mathbf{A}^{-}\mathbf{b} = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 1 & 1 & 0 \end{bmatrix}\begin{bmatrix} 4 \\ 3 \\ 7 \end{bmatrix} = \begin{bmatrix} 4 \\ 3 \\ 7 \end{bmatrix}
$$

The system is consistent, and $\mathbf{A}^{-}\mathbf{b}$ is the $\mathbf{x}_p$ of Example 13.2. For $\mathbf{b}^{\ast} = (4, 3, 8)'$, $\mathbf{A}\mathbf{A}^{-}\mathbf{b}^{\ast} = (4, 3, 7)' \ne \mathbf{b}^{\ast}$, so that system is inconsistent.

The code builds $\mathbf{A}^{-}$ from the reduced echelon form as in Section 13.3, and a second generalized inverse from Theorem 13.12.

```python
def rref_with_E(M, tol=1e-10):
    """Reduced row echelon form R = E M, the pivot columns, and E."""
    M = np.array(M, dtype=float)
    m, n = M.shape
    W = np.column_stack([M, np.eye(m)])
    piv = []
    row = 0
    for col in range(n):
        if row == m:
            break
        k = row + np.argmax(np.abs(W[row:, col]))
        if abs(W[k, col]) < tol:
            continue
        W[[row, k]] = W[[k, row]]
        W[row] = W[row] / W[row, col]
        for i in range(m):
            if i != row:
                W[i] = W[i] - W[i, col] * W[row]
        piv.append(col)
        row += 1
    return W[:, :n], piv, W[:, n:]


def g_inverse(M):
    """A generalized inverse: row p_i of the result is row i of E."""
    R, piv, E = rref_with_E(M)
    m, n = np.shape(M)
    H = np.zeros((n, m))
    H[piv, :] = E[:len(piv), :]
    return H


R, piv, E = rref_with_E(A)
A_minus = g_inverse(A)
print(piv)
print(A_minus)
print(np.allclose(A @ A_minus @ A, A))
print(A_minus @ b, A @ A_minus @ b, A @ A_minus @ b_bad)

U = rng.normal(size=(4, 3))
A_minus2 = A_minus + (np.eye(4) - A_minus @ A) @ U
print(np.allclose(A @ A_minus2 @ A, A))
print(A_minus2 @ b, np.allclose(A @ (A_minus2 @ b), b))
print(rank(np.eye(4) - A_minus @ A))
```

The pivot columns print as $0, 1$ (Python counts from zero) and $\mathbf{A}^{-}$ is the matrix of Example 13.10. The second generalized inverse gives a different vector that still solves the system.

A caution: for an inconsistent system, $\mathbf{A}\mathbf{A}^{-}\mathbf{b}$ depends on $\mathbf{A}^{-}$ and is generally not the closest point of $\mathcal{C}(\mathbf{A})$ to $\mathbf{b}$. Section 13.5 adds what a generalized inverse lacks.

---

## 13.5 The Moore-Penrose Inverse: Definition, Uniqueness, and Formulas

Among the solutions of $x_1 + 2x_2 = 5$, one is closest to the origin: the foot of the perpendicular from the origin to the line, at $(1, 2)'$. It carries no more coefficient size than the data force, and it lies on the row space of $\mathbf{A}$ (Figure 13.2). We build a matrix that always returns this solution.

![Figure 13.2. The solution of smallest norm is the foot of the perpendicular from the origin to the line of solutions, here $(1, 2)'$. It lies on the row space of $\begin{bmatrix} 1 & 2 \end{bmatrix}$, which is perpendicular to the null space. The dashed circle through it touches the line at that single point.](../figures/ch13/fig_13_2_minimum_norm.png)

**Definition 13.15 (Moore-Penrose inverse).** An $n \times m$ matrix $\mathbf{A}^{+}$ is a *Moore-Penrose inverse* of the $m \times n$ matrix $\mathbf{A}$ if

1. $\mathbf{A}\mathbf{A}^{+}\mathbf{A} = \mathbf{A}$,
2. $\mathbf{A}^{+}\mathbf{A}\mathbf{A}^{+} = \mathbf{A}^{+}$,
3. $(\mathbf{A}\mathbf{A}^{+})' = \mathbf{A}\mathbf{A}^{+}$,
4. $(\mathbf{A}^{+}\mathbf{A})' = \mathbf{A}^{+}\mathbf{A}$.

Condition 1 says $\mathbf{A}^{+}$ is a generalized inverse, 2 says $\mathbf{A}$ is one for $\mathbf{A}^{+}$, and 3 and 4 say the two products are symmetric.

To guess a formula, start from a rank factorization $\mathbf{A} = \mathbf{F}\mathbf{G}$. If $\mathbf{B}$ satisfies the four conditions, $\mathbf{A}\mathbf{B}$ is symmetric and idempotent with column space $\mathcal{C}(\mathbf{F})$, so it should be the orthogonal projector $\mathbf{F}(\mathbf{F}'\mathbf{F})^{-1}\mathbf{F}'$ of Chapter 9, and $\mathbf{B}\mathbf{A}$ should be the orthogonal projector $\mathbf{G}'(\mathbf{G}\mathbf{G}')^{-1}\mathbf{G}$ onto the row space. Cancelling $\mathbf{F}$ on the left of $\mathbf{F}(\mathbf{G}\mathbf{B}) = \mathbf{F}(\mathbf{F}'\mathbf{F})^{-1}\mathbf{F}'$ gives $\mathbf{G}\mathbf{B} = (\mathbf{F}'\mathbf{F})^{-1}\mathbf{F}'$, and likewise $\mathbf{B}\mathbf{F} = \mathbf{G}'(\mathbf{G}\mathbf{G}')^{-1}$. With condition 2, $\mathbf{B} = (\mathbf{B}\mathbf{F})(\mathbf{G}\mathbf{B})$, the candidate in the theorem.

**Theorem 13.16 (Existence and uniqueness).** Every matrix $\mathbf{A}$ has exactly one Moore-Penrose inverse. For a zero matrix it is the zero matrix of the transposed size. If $\mathbf{A} = \mathbf{F}\mathbf{G}$ is a rank factorization of a matrix of rank $r \ge 1$, then

$$
\mathbf{A}^{+} = \mathbf{G}'(\mathbf{G}\mathbf{G}')^{-1}(\mathbf{F}'\mathbf{F})^{-1}\mathbf{F}'
$$

*Proof.* *Existence.* The zero case is immediate. For $r \ge 1$, let $\mathbf{B}$ be the displayed matrix. Using Lemma 13.8,

$$
\mathbf{A}\mathbf{B} = \mathbf{F}(\mathbf{F}'\mathbf{F})^{-1}\mathbf{F}',
\qquad
\mathbf{B}\mathbf{A} = \mathbf{G}'(\mathbf{G}\mathbf{G}')^{-1}\mathbf{G}
$$

Both are symmetric, since the inverse of a symmetric matrix is symmetric, which gives conditions 3 and 4. Then $\mathbf{A}\mathbf{B}\mathbf{A} = \mathbf{F}(\mathbf{F}'\mathbf{F})^{-1}\mathbf{F}'\mathbf{F}\mathbf{G} = \mathbf{A}$, and $\mathbf{B}\mathbf{A}\mathbf{B} = \mathbf{G}'(\mathbf{G}\mathbf{G}')^{-1}\bigl[\mathbf{G}\mathbf{G}'(\mathbf{G}\mathbf{G}')^{-1}\bigr](\mathbf{F}'\mathbf{F})^{-1}\mathbf{F}' = \mathbf{B}$.

*Uniqueness.* Let $\mathbf{B}$ and $\mathbf{C}$ both satisfy the four conditions. Using conditions 1 and 3,

$$
\mathbf{A}\mathbf{B} = (\mathbf{A}\mathbf{C}\mathbf{A})\mathbf{B} = (\mathbf{A}\mathbf{C})'(\mathbf{A}\mathbf{B})' = (\mathbf{A}\mathbf{B}\mathbf{A}\mathbf{C})' = (\mathbf{A}\mathbf{C})' = \mathbf{A}\mathbf{C}
$$

and in the same way, with conditions 1 and 4, $\mathbf{B}\mathbf{A} = \mathbf{C}\mathbf{A}$. Then by condition 2,

$$
\mathbf{B} = \mathbf{B}\mathbf{A}\mathbf{B} = \mathbf{B}(\mathbf{A}\mathbf{C}) = (\mathbf{B}\mathbf{A})\mathbf{C} = (\mathbf{C}\mathbf{A})\mathbf{C} = \mathbf{C}
$$

$\square$

Since $\mathbf{A}^{+}$ is unique, the formula gives the same matrix for every rank factorization, though $\mathbf{F}$ and $\mathbf{G}$ are not unique.

**Example 13.17 ($\mathbf{A}^{+}$ for the $3 \times 4$ matrix).** For $\mathbf{A}$ of Example 13.2 take the pivot columns and nonzero rows of the reduced echelon form:

$$
\mathbf{F} = \begin{bmatrix} 1 & 1 \\ 0 & 1 \\ 1 & 2 \end{bmatrix},
\qquad
\mathbf{G} = \begin{bmatrix} 1 & 0 & -1 & 1 \\ 0 & 1 & 1 & 1 \end{bmatrix},
\qquad
\mathbf{G}\mathbf{G}' = 3\mathbf{I}_2,
\qquad
(\mathbf{F}'\mathbf{F})^{-1} = \frac{1}{3}\begin{bmatrix} 6 & -3 \\ -3 & 2 \end{bmatrix}
$$

Here $\mathbf{F}'\mathbf{F} = \begin{bmatrix} 2 & 3 \\ 3 & 6 \end{bmatrix}$ has determinant $12 - 9 = 3$. Since $\begin{bmatrix} 6 & -3 \\ -3 & 2 \end{bmatrix}\mathbf{F}' = \begin{bmatrix} 3 & -3 & 0 \\ -1 & 2 & 1 \end{bmatrix}$, multiplying by $\mathbf{G}'$ on the left and by $\tfrac13\cdot\tfrac13$ gives

$$
\mathbf{A}^{+} = \frac{1}{9}\begin{bmatrix} 3 & -3 & 0 \\ -1 & 2 & 1 \\ -4 & 5 & 1 \\ 2 & -1 & 1 \end{bmatrix}
$$

For $\mathbf{b} = (4, 3, 7)'$, $\mathbf{A}^{+}\mathbf{b} = \tfrac19(3, 9, 6, 12)' = (\tfrac13, 1, \tfrac23, \tfrac43)'$. In Example 13.2 this is $s = \tfrac23$, $t = \tfrac43$, and indeed $1 + s - t = \tfrac13$ and $3 - s - t = 1$. Its squared norm is $\tfrac{30}{9} \approx 3.33$, against $10$ for $\mathbf{x}_p$. Also $\mathbf{A}\mathbf{A}^{+} = \mathbf{F}(\mathbf{F}'\mathbf{F})^{-1}\mathbf{F}' = \tfrac13\begin{bmatrix} 2 & -1 & 1 \\ -1 & 2 & 1 \\ 1 & 1 & 2 \end{bmatrix}$, symmetric with trace 2, the rank of $\mathbf{A}$.

Conditions 3 and 4 make the two projections orthogonal.

> **Recall.** For a subspace $\mathcal{S}$ of $\mathbb{R}^n$, every $\mathbf{y}$ splits uniquely as $\mathbf{p} + \mathbf{r}$ with $\mathbf{p} \in \mathcal{S}$ and $\mathbf{r} \in \mathcal{S}^{\perp}$, and $\mathbf{p} = \mathbf{P}_{\mathcal{S}}\mathbf{y}$ is the point of $\mathcal{S}$ closest to $\mathbf{y}$ (Chapter 9).

**Theorem 13.18 (Geometry of $\mathbf{A}^{+}$).** For every $m \times n$ matrix $\mathbf{A}$: $\mathbf{A}\mathbf{A}^{+} = \mathbf{P}_{\mathcal{C}(\mathbf{A})}$, $\mathbf{A}^{+}\mathbf{A} = \mathbf{P}_{\mathcal{C}(\mathbf{A}')}$, and $\mathbf{I}_n - \mathbf{A}^{+}\mathbf{A} = \mathbf{P}_{\mathcal{N}(\mathbf{A})}$.

*Proof.* First, a symmetric idempotent matrix $\mathbf{P}$ is the orthogonal projector onto $\mathcal{S} = \mathcal{C}(\mathbf{P})$. Indeed $\mathbf{y} = \mathbf{P}\mathbf{y} + (\mathbf{y} - \mathbf{P}\mathbf{y})$ with $\mathbf{P}\mathbf{y} \in \mathcal{S}$, and for any $\mathbf{P}\mathbf{w} \in \mathcal{S}$, $(\mathbf{P}\mathbf{w})'(\mathbf{y} - \mathbf{P}\mathbf{y}) = \mathbf{w}'(\mathbf{P}\mathbf{y} - \mathbf{P}^2\mathbf{y}) = 0$, so $\mathbf{y} - \mathbf{P}\mathbf{y} \in \mathcal{S}^{\perp}$, and uniqueness of the split gives $\mathbf{P}\mathbf{y} = \mathbf{P}_{\mathcal{S}}\mathbf{y}$. Now $\mathbf{A}\mathbf{A}^{+}$ is symmetric (condition 3), idempotent, and has column space $\mathcal{C}(\mathbf{A})$ (Theorem 13.11). The matrix $\mathbf{A}^{+}\mathbf{A}$ is symmetric (condition 4) and idempotent. Because it is symmetric, its column space equals its row space, which lies in $\mathcal{C}(\mathbf{A}')$ since $\mathbf{A}^{+}\mathbf{A} = \mathbf{A}'(\mathbf{A}^{+})'$. Its rank is $\operatorname{rank}(\mathbf{A})$ by Theorem 13.11, the dimension of $\mathcal{C}(\mathbf{A}')$, so the spaces are equal. Finally $\mathbf{I}_n - \mathbf{A}^{+}\mathbf{A}$ is symmetric and idempotent with column space $\mathcal{N}(\mathbf{A})$ by Theorem 13.13.

$\square$

So $\mathbf{A}\mathbf{A}^{+}\mathbf{b}$ is the point of the column space closest to $\mathbf{b}$, which a generalized inverse alone could not promise. We call $\mathbf{x}$ a *least squares solution* of $\mathbf{A}\mathbf{x} = \mathbf{b}$ if it minimizes $\lVert\mathbf{b} - \mathbf{A}\mathbf{x}\rVert$.

**Theorem 13.19 (Minimum-norm least squares solution).** For every $\mathbf{A}$ and $\mathbf{b}$, the vector $\mathbf{x}^{+} = \mathbf{A}^{+}\mathbf{b}$ is a least squares solution, and $\lVert\mathbf{x}^{+}\rVert < \lVert\mathbf{x}\rVert$ for every other least squares solution $\mathbf{x}$. If the system is consistent, $\mathbf{x}^{+}$ is its solution of smallest norm.

*Proof.* The vectors $\mathbf{A}\mathbf{x}$ fill $\mathcal{C}(\mathbf{A})$, and the closest point of $\mathcal{C}(\mathbf{A})$ to $\mathbf{b}$ is $\mathbf{P}_{\mathcal{C}(\mathbf{A})}\mathbf{b}$ alone. So $\mathbf{x}$ is a least squares solution exactly when $\mathbf{A}\mathbf{x} = \mathbf{P}_{\mathcal{C}(\mathbf{A})}\mathbf{b}$. (This is also the normal equations: $\mathbf{b} - \mathbf{A}\mathbf{x} \in \mathcal{C}(\mathbf{A})^{\perp} = \mathcal{N}(\mathbf{A}')$ means $\mathbf{A}'(\mathbf{b} - \mathbf{A}\mathbf{x}) = \mathbf{0}$.) By Theorem 13.18, $\mathbf{A}\mathbf{x}^{+} = \mathbf{A}\mathbf{A}^{+}\mathbf{b} = \mathbf{P}_{\mathcal{C}(\mathbf{A})}\mathbf{b}$, so $\mathbf{x}^{+}$ is one, and by Theorem 13.1 all of them are $\mathbf{x}^{+} + \mathbf{z}$ with $\mathbf{z} \in \mathcal{N}(\mathbf{A})$. By condition 2, $\mathbf{x}^{+} = (\mathbf{A}^{+}\mathbf{A})(\mathbf{A}^{+}\mathbf{b}) \in \mathcal{C}(\mathbf{A}')$, and every vector of $\mathcal{N}(\mathbf{A})$ is orthogonal to every row of $\mathbf{A}$, hence to $\mathcal{C}(\mathbf{A}')$. So $(\mathbf{x}^{+})'\mathbf{z} = 0$ and

$$
\lVert\mathbf{x}^{+} + \mathbf{z}\rVert^2 = \lVert\mathbf{x}^{+}\rVert^2 + 2(\mathbf{x}^{+})'\mathbf{z} + \lVert\mathbf{z}\rVert^2 = \lVert\mathbf{x}^{+}\rVert^2 + \lVert\mathbf{z}\rVert^2
$$

which exceeds $\lVert\mathbf{x}^{+}\rVert^2$ unless $\mathbf{z} = \mathbf{0}$. For a consistent system the solutions are the least squares solutions with zero residual.

$\square$

This is the Pythagorean theorem of Chapter 1 at work, as in Figure 13.2. Special cases of Theorem 13.16: for full column rank take $\mathbf{F} = \mathbf{A}$ and $\mathbf{G} = \mathbf{I}_n$ to get $\mathbf{A}^{+} = (\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'$, the least squares formula of Chapter 10; for full row rank, $\mathbf{A}^{+} = \mathbf{A}'(\mathbf{A}\mathbf{A}')^{-1}$; for an invertible matrix, $\mathbf{A}^{+} = \mathbf{A}^{-1}$; for a rank-one matrix $\mathbf{f}\mathbf{g}'$, $\mathbf{A}^{+} = \mathbf{g}\mathbf{f}'/\bigl((\mathbf{f}'\mathbf{f})(\mathbf{g}'\mathbf{g})\bigr)$. Exercise 13.10 shows $(\mathbf{A}^{+})^{+} = \mathbf{A}$ and $(\mathbf{A}')^{+} = (\mathbf{A}^{+})'$. Chapter 18 gives a second formula from the singular value decomposition, which is what `np.linalg.pinv` uses.

**Example 13.20 (The dummy-variable trap).** A made-up class of nine students sits in three tutoring sections with scores $(70, 74, 78)'$, $(60, 64, 68)'$, and $(84, 87, 90)'$, so the section means are $74$, $64$, $87$. The design matrix $\mathbf{X}$ has a column of ones and one indicator column per section. It is $9 \times 4$ with rank 3, and $\mathbf{z} = (1, -1, -1, -1)'$ spans its null space: raising the overall level $\mu$ by 1 and lowering each effect $\alpha_j$ by 1 changes no fitted value. Every least squares solution has fitted values equal to the section means, and the least squares solutions form a line $\boldsymbol{\theta} + t\,\mathbf{z}$. The minimum-norm one lies in the row space, so it is orthogonal to $\mathbf{z}$, which says $\mu = \alpha_1 + \alpha_2 + \alpha_3$. With $\mu + \alpha_j = \bar{y}_j$ for $j = 1, 2, 3$, summing the three equations gives $3\mu + (\alpha_1 + \alpha_2 + \alpha_3) = 4\mu = 74 + 64 + 87 = 225$. So $\mu = 56.25$ and $\alpha_j = \bar{y}_j - 56.25$, which are $17.75$, $7.75$, and $30.75$. This is the vector $\mathbf{X}^{+}\mathbf{y}$ that the code below returns.

```python
g = np.repeat(np.eye(3), 3, axis=0)
Xs = np.column_stack([np.ones(9), g])
ys = np.array([70, 74, 78, 60, 64, 68, 84, 87, 90], dtype=float)
theta_mn = np.linalg.pinv(Xs) @ ys
print(rank(Xs), theta_mn, Xs @ theta_mn)
for th in ([75, -1, -11, 12], [74, 0, -10, 13]):
    th = np.array(th, dtype=float)
    print(np.allclose(Xs @ th, Xs @ theta_mn), np.linalg.norm(th))
print(np.linalg.norm(theta_mn))
```

The minimum-norm solution is $(56.25, 17.75, 7.75, 30.75)'$, its fitted values are the section means, and the two other parameterizations (effects adding to zero, and section 1 as baseline) fit identically but have longer coefficient vectors. Notice the statistical lesson: a linear combination $\mathbf{c}'\boldsymbol{\theta}$ takes the same value for every least squares solution $\boldsymbol{\theta}_p + \mathcal{N}(\mathbf{X})$ exactly when $\mathbf{c} \perp \mathcal{N}(\mathbf{X})$, that is, $\mathbf{c} \in \mathcal{C}(\mathbf{X}')$ by the Fundamental Theorem (Chapter 9). Such combinations are called *estimable*. Here individual $\mu$ and $\alpha_j$ are not estimable (so $\mu = 56.25$ from $\mathbf{X}^{+}$ has no substantive meaning on its own), whereas the section means $\mu + \alpha_j$ and contrasts $\alpha_j - \alpha_k$ are estimable and agree under every generalized inverse. The minimum-norm choice is natural but depends on the units of the columns: Exercise 13.15 shows that rescaling a predictor changes how it splits the slope between redundant copies. Chapter 7 mentioned that `lstsq` returns the shortest solution, and this is the reason.

---

## 13.6 Python Lab: `np.linalg.pinv`, Minimum-Norm Solutions, and a Rank-Deficient Regression

### 13.6.1 Moore-Penrose From a Rank Factorization, Checked on Random Matrices

The function below implements Theorem 13.16 using the pivot columns and the reduced echelon form from Section 13.4. We test it, and the generalized inverse of Section 13.4, on random matrices of known rank, and compare with `np.linalg.pinv`.

```python
def mp_inverse(M):
    """Moore-Penrose inverse from a rank factorization (Theorem 13.16)."""
    M = np.array(M, dtype=float)
    R, piv, E = rref_with_E(M)
    r = len(piv)
    if r == 0:
        return np.zeros(M.T.shape)
    F = M[:, piv]
    G = R[:r, :]
    return G.T @ np.linalg.inv(G @ G.T) @ np.linalg.inv(F.T @ F) @ F.T


def four_conditions(M, B):
    """Truth values of the four Moore-Penrose conditions."""
    return [np.allclose(M @ B @ M, M), np.allclose(B @ M @ B, B),
            np.allclose((M @ B).T, M @ B), np.allclose((B @ M).T, B @ M)]


print(mp_inverse(A) * 9)
print(four_conditions(A, mp_inverse(A)))

shapes = [(5, 3, 2), (4, 6, 3), (6, 6, 4), (3, 7, 1), (8, 5, 5), (5, 8, 5)]
checks = []
for m, n, r in shapes:
    for _ in range(40):
        M = rng.normal(size=(m, r)) @ rng.normal(size=(r, n))
        B = mp_inverse(M)
        checks.append([np.allclose(M @ g_inverse(M) @ M, M)]
                      + four_conditions(M, B)
                      + [np.allclose(B, np.linalg.pinv(M))])
print(np.all(checks, axis=0), len(checks))
```

The first line reproduces $9\mathbf{A}^{+}$ of Example 13.17, and the four conditions hold. Over 240 random matrices of known rank (tall, wide, and rank deficient), the generalized inverse from the reduced echelon form satisfies $\mathbf{A}\mathbf{A}^{-}\mathbf{A} = \mathbf{A}$, the four conditions hold for `mp_inverse`, and it agrees with `np.linalg.pinv`, so all six columns print `True`.

### 13.6.2 A Rank-Deficient Regression With Known Truth

Simulate 200 students in four sections of 50, with true section means $70$, $62$, $80$, $75$ and noise of standard deviation 6 (simulated data). The design has a column of ones and four indicators, so its rank is 4 although it has 5 columns.

```python
rng = np.random.default_rng(2024)
sec = np.repeat(np.arange(4), 50)
true_means = np.array([70.0, 62.0, 80.0, 75.0])
y = true_means[sec] + rng.normal(0, 6, size=200)
X4 = np.column_stack([np.ones(200), np.eye(4)[sec]])
print(X4.shape, rank(X4))

ybar = np.array([y[sec == j].mean() for j in range(4)])
beta_mn = np.linalg.pinv(X4) @ y
print(ybar, beta_mn)
print(ybar.sum() / 5, ybar - ybar.sum() / 5)

beta_ls = np.linalg.lstsq(X4, y, rcond=None)[0]
G4 = X4.T @ X4
beta_gi = g_inverse(G4) @ X4.T @ y
Xb = X4[:, [0, 2, 3, 4]]
beta_base = np.linalg.lstsq(Xb, y, rcond=None)[0]
print(np.allclose(beta_ls, beta_mn))
print(np.allclose(X4 @ beta_gi, X4 @ beta_mn),
      np.allclose(Xb @ beta_base, X4 @ beta_mn))
print(beta_gi, beta_base)
print(np.linalg.norm(beta_mn), np.linalg.norm(beta_gi))
```

The section means of the simulated scores are $70.07$, $62.88$, $78.61$, and $74.67$, near the truth. The minimum-norm coefficients are $(57.24, 12.82, 5.63, 21.36, 17.42)$. By Exercise 13.14 they equal $\mu = \sum_j \bar{y}_j/5 = 57.24$ and $\alpha_j = \bar{y}_j - \mu$, and the third print shows this. `np.linalg.lstsq` returns the same vector, so it returns the minimum-norm solution. A solution of the normal equations built from any generalized inverse $(\mathbf{X}'\mathbf{X})^{-}$ of $\mathbf{X}'\mathbf{X}$ (Theorem 13.13 with $\mathbf{X}'\mathbf{X}$ in place of $\mathbf{A}$) gives $\hat{\boldsymbol{\beta}} = (\mathbf{X}'\mathbf{X})^{-}\mathbf{X}'\mathbf{y}$ and the invariant fitted values $\mathbf{X}(\mathbf{X}'\mathbf{X})^{-}\mathbf{X}'\mathbf{y} = \mathbf{P}_{\mathcal{C}(\mathbf{X})}\mathbf{y}$ (Exercise 13.16); here it returns $(74.67, -4.60, -11.79, 3.94, 0)$, which sets the last section's effect to zero, and the full-rank baseline fit gives $(70.07, -7.19, 8.54, 4.60)$. All three have the same fitted values. Only the minimum-norm vector is the shortest: its norm is $65.06$, against $75.83$ for the generalized-inverse solution.

### 13.6.3 The Figures

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

Path("figures/ch13").mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GRAY = "#1f77b4", "#d95f02", "#666666"
xs = np.array([-3.0, 7.0])
line_y = (5 - xs) / 2
zn = np.array([-2.0, 1.0])
xp2 = np.array([5.0, 0.0])
xmn = np.linalg.pinv(np.array([[1.0, 2.0]])) @ np.array([5.0])


def base_axes(title):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.set_xlim(-3, 7)
    ax.set_ylim(-2, 6)
    ax.set_aspect("equal")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.grid(alpha=0.3)
    ax.plot(xs, line_y, color=BLUE, lw=2, label="solutions")
    ax.set_xlabel("first entry")
    ax.set_ylabel("second entry")
    ax.set_title(title, fontsize=11)
    return fig, ax


fig, ax = base_axes("Particular solution plus null space")
ax.plot(xs * 0.0 + np.array([-3.5, 3.5]) * zn[0],
        np.array([-3.5, 3.5]) * zn[1], color=GRAY, ls="--",
        label="null space")
for tt in (-1, 0, 1, 2):
    pt = xp2 + tt * zn
    ax.scatter(*pt, color=ORANGE if tt == 0 else BLUE, zorder=3)
ax.annotate("x_p", xp2, xytext=(5.2, 0.3), color=ORANGE)
ax.annotate("", xy=xp2 + zn, xytext=xp2, arrowprops=dict(
    arrowstyle="-|>", color="black", lw=1.5))
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig("figures/ch13/fig_13_1_general_solution.png", dpi=150)
plt.close(fig)

fig, ax = base_axes("The solution of smallest norm")
ax.plot([-1.5, 3.5], [-3.0, 7.0], color=GRAY, ls="--", label="row space")
ax.add_patch(plt.Circle((0, 0), np.linalg.norm(xmn), fill=False,
                        color=ORANGE, ls=":"))
ax.scatter(*xmn, color=ORANGE, zorder=3)
ax.annotate("x+ = (1, 2)", xmn, xytext=(1.3, 2.3), color=ORANGE)
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig("figures/ch13/fig_13_2_minimum_norm.png", dpi=150)
plt.close(fig)
print(xmn, np.linalg.norm(xmn), np.linalg.norm(xp2))
```

The last line prints the minimum-norm point $(1, 2)'$, its norm $\sqrt{5} \approx 2.236$, and the norm 5 of the particular solution $(5, 0)'$. Open the two PNG files in `figures/ch13/` and check that the dashed null space line is parallel to the line of solutions in Figure 13.1, and that the circle in Figure 13.2 touches the line at the labeled point.

---

## Exercises

### Math Exercises

#### Warm-Up

**13.1.** Find a particular solution and the general solution of $\mathbf{A}\mathbf{x} = \mathbf{b}$ for $\mathbf{A} = \begin{bmatrix} 1 & 2 & 3 \\ 2 & 4 & 6 \end{bmatrix}$ and $\mathbf{b} = (3, 6)'$. State the nullity.

**13.2.** For $\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 2 & 4 \\ 3 & 6 \end{bmatrix}$, use Theorem 13.3 to decide which of $\mathbf{b} = (1, 2, 3)'$ and $\mathbf{b}^{\ast} = (1, 2, 4)'$ gives a consistent system.

**13.3.** Let $\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 2 & 4 \end{bmatrix}$. For $\mathbf{f} = (1, 2)'$ show $\mathbf{A}\mathbf{G}\mathbf{A} = (\mathbf{f}'\mathbf{G}\mathbf{f})\mathbf{A}$ for every $2 \times 2$ matrix $\mathbf{G}$, and decide which of $\begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}$, $\begin{bmatrix} 0 & 0 \\ 0 & 1 \end{bmatrix}$, $\begin{bmatrix} 0 & 1 \\ 0 & 0 \end{bmatrix}$, $\begin{bmatrix} 3 & -1 \\ 0 & 0 \end{bmatrix}$ are generalized inverses of $\mathbf{A}$.

**13.4.** Find $\mathbf{A}^{+}$ for the matrix $\mathbf{A}$ of Exercise 13.3, and the minimum-norm solution of $\mathbf{A}\mathbf{x} = (3, 6)'$.

**13.5.** Find $\mathbf{D}^{+}$ for $\mathbf{D} = \operatorname{diag}(2, 0, -3)$ and verify the four conditions.

#### Core

**13.6.** Let $\mathbf{A}$ be $m \times n$. Prove that $\mathbf{A}\mathbf{x} = \mathbf{b}$ is consistent for every $\mathbf{b}$ if and only if $\operatorname{rank}(\mathbf{A}) = m$, and that it has at most one solution for every $\mathbf{b}$ if and only if $\operatorname{rank}(\mathbf{A}) = n$.

**13.7.** Prove that $\mathbf{A}\mathbf{x} = \mathbf{b}$ is consistent if and only if $\mathbf{y}'\mathbf{b} = 0$ for every $\mathbf{y}$ with $\mathbf{y}'\mathbf{A} = \mathbf{0}'$. (Use $\mathcal{N}(\mathbf{A}') = \mathcal{C}(\mathbf{A})^{\perp}$ and the fact from Chapter 9 that $(\mathcal{S}^{\perp})^{\perp} = \mathcal{S}$.)

**13.8.** Let $\mathbf{A}^{-}$ be a generalized inverse of $\mathbf{A}$. Show that $(\mathbf{A}^{-})'$ is a generalized inverse of $\mathbf{A}'$, and that $\mathbf{A}^{-}\mathbf{A}\mathbf{A}^{-}$ is a generalized inverse of $\mathbf{A}$ satisfying condition 2 of Definition 13.15.

**13.9.** Show that if $\mathbf{A}$ is invertible, its only generalized inverse is $\mathbf{A}^{-1}$. Show that if $\mathbf{A}$ is not invertible (and not empty), it has at least two. (Use Theorem 13.12 and the ranks in Theorem 13.11.)

**13.10.** Prove $(\mathbf{A}^{+})^{+} = \mathbf{A}$ and $(\mathbf{A}')^{+} = (\mathbf{A}^{+})'$ using uniqueness.

**13.11.** Verify the four conditions directly for $\mathbf{A}^{+} = (\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'$ when $\mathbf{A}$ has full column rank. Deduce that $\mathbf{Q}^{+} = \mathbf{Q}'$ when $\mathbf{Q}'\mathbf{Q} = \mathbf{I}$.

#### Stretch

**13.12.** Show that $\mathbf{A}^{+}\mathbf{b}$ is the only solution of the normal equations $\mathbf{A}'\mathbf{A}\mathbf{x} = \mathbf{A}'\mathbf{b}$ that lies in $\mathcal{C}(\mathbf{A}')$, and that $\mathbf{A}^{+}\mathbf{b} = \mathbf{A}^{+}\mathbf{A}\mathbf{x}$ for every solution $\mathbf{x}$ of a consistent system.

**13.13.** Let $\mathbf{G}$ be a generalized inverse of $\mathbf{A}$ with $(\mathbf{A}\mathbf{G})' = \mathbf{A}\mathbf{G}$. Show that $\mathbf{G}\mathbf{b}$ is a least squares solution of $\mathbf{A}\mathbf{x} = \mathbf{b}$ for every $\mathbf{b}$.

**13.14.** (The dummy-variable trap, $k$ groups) A design has a column of ones and $k$ group indicator columns, with every group nonempty, and the fitted values for group $j$ equal $\bar{y}_j$. Show that the minimum-norm coefficients are $\mu = (\bar{y}_1 + \cdots + \bar{y}_k)/(k + 1)$ and $\alpha_j = \bar{y}_j - \mu$. Check against Example 13.20.

**13.15.** A design has two columns $\mathbf{h}$ and $c\,\mathbf{h}$ with $\mathbf{h} \ne \mathbf{0}$ and $c > 0$, and no other column. Show that every least squares coefficient pair $(b_1, b_2)$ has the same value of $s = b_1 + c\,b_2$, and that the minimum-norm pair is $\bigl(s/(1 + c^2),\ c\,s/(1 + c^2)\bigr)$. Explain why this depends on the units.

**13.16.** Let $\mathbf{X}$ be $n \times p$, and let $(\mathbf{X}'\mathbf{X})^{-}$ be any generalized inverse of $\mathbf{X}'\mathbf{X}$. Show that $\boldsymbol{\beta} = (\mathbf{X}'\mathbf{X})^{-}\mathbf{X}'\mathbf{y}$ solves the normal equations and that $\mathbf{X}(\mathbf{X}'\mathbf{X})^{-}\mathbf{X}'\mathbf{y}$ is the same vector for every choice of $(\mathbf{X}'\mathbf{X})^{-}$.

### Coding Exercises

**13.C1.** With seed 5, build a random $6 \times 5$ matrix of rank 3 as a product of two random factors. Construct a generalized inverse from the pivot columns and the reduced echelon form (reuse the code of Section 13.4), form a second one by Theorem 13.12 with random $\mathbf{U}$ and $\mathbf{V}$, and verify $\mathbf{A}\mathbf{A}^{-}\mathbf{A} = \mathbf{A}$ for both. Then check that the two give different values of $\mathbf{A}^{-}\mathbf{b}$ and the same $\mathbf{A}\mathbf{A}^{-}\mathbf{b}$ for a consistent $\mathbf{b}$, and different values of $\mathbf{A}\mathbf{A}^{-}\mathbf{b}$ for a random $\mathbf{b}$ outside $\mathcal{C}(\mathbf{A})$. Print the results.

**13.C2.** With seed 9, take a random $3 \times 6$ matrix $\mathbf{A}$ and a random $\mathbf{b}$. Compute $\mathbf{A}^{+}\mathbf{b}$ with `np.linalg.pinv`, and draw 2,000 other solutions by adding random null space vectors (build a null space basis from the generalized inverse, Theorem 13.13). Print the norm of $\mathbf{A}^{+}\mathbf{b}$ and the smallest norm among the others, and the dot product of $\mathbf{A}^{+}\mathbf{b}$ with the null space basis. What do you see, and which theorem explains it?

**13.C3.** With seed 21, simulate 120 subjects in 3 groups of 40 with true group means $10$, $14$, $9$ and noise standard deviation 2, and build the design with a column of ones and three indicators. Compute the minimum-norm coefficients with `np.linalg.pinv`, and compare with the formula of Exercise 13.14. Then compute the fitted values from three different coefficient vectors (minimum norm, baseline-first-group, effects adding to zero) and show that they agree.

---

## What Comes Next

This chapter finished the study of linear systems: Chapter 3 found solutions by elimination, and now we can say when they exist, describe all of them, and single one out. Chapter 14 turns to determinants, a number attached to a square matrix that detects whether it is invertible and measures how it changes volume. In Chapter 18 the singular value decomposition returns to the Moore-Penrose inverse with a formula that inverts the nonzero singular values and ignores the zero ones, and it explains how software decides which singular values count as zero.
