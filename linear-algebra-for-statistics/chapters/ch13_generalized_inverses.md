# Chapter 13: Generalized Inverses and the General Solution of Linear Systems

A regression program is given a table with a column of ones and one indicator column for each of three tutoring sections. The three indicators add up to the column of ones, so one column is redundant. The program does not crash, and it reports a coefficient for every column, but the numbers depend on the software. Another program, run on the same data, reports different coefficients and exactly the same fitted values. Both are correct. The data determine the fitted values, and they leave the coefficients undetermined up to a family of equally good vectors. Which member of the family should be reported?

This chapter answers that question for every linear system, not only the ones that come from regression. A system $\mathbf{A}\mathbf{x} = \mathbf{b}$ may have no solution, one solution, or infinitely many, and we have to say when each happens and what all the solutions look like. When $\mathbf{A}$ is invertible, $\mathbf{A}^{-1}\mathbf{b}$ settles everything. For a matrix that is not square, or not invertible, we need a replacement for the inverse. We build two. The first, a generalized inverse, exists for every matrix and gives every solution of every consistent system, but it is far from unique. The second, the Moore-Penrose inverse, is unique, and it picks the shortest vector from the family of solutions.

By the end of the chapter you will be able to write the general solution of a consistent system as one particular solution plus the null space, decide consistency from ranks, construct a generalized inverse from the reduced echelon form, and compute the Moore-Penrose inverse from a rank factorization. You will also know why `np.linalg.lstsq` and `np.linalg.pinv` return the coefficient vector they do when a design matrix has a redundant column.

> **Chapter at a Glance**
>
> - **General solution (§13.1):** Every solution of a consistent system is a particular solution plus a vector of the null space.
> - **Consistency (§13.2):** $\mathbf{A}\mathbf{x} = \mathbf{b}$ is solvable exactly when $\operatorname{rank}[\mathbf{A} \mid \mathbf{b}] = \operatorname{rank}(\mathbf{A})$, and the normal equations are always solvable.
> - **Generalized inverse (§13.3):** A matrix $\mathbf{A}^{-}$ with $\mathbf{A}\mathbf{A}^{-}\mathbf{A} = \mathbf{A}$ exists for every $\mathbf{A}$, and it is unique only when $\mathbf{A}$ is invertible.
> - **Solving with $\mathbf{A}^{-}$ (§13.4):** The system is consistent exactly when $\mathbf{A}\mathbf{A}^{-}\mathbf{b} = \mathbf{b}$, and then $\mathbf{x} = \mathbf{A}^{-}\mathbf{b} + (\mathbf{I} - \mathbf{A}^{-}\mathbf{A})\mathbf{w}$ gives every solution.
> - **Moore-Penrose inverse (§13.5):** The unique $\mathbf{A}^{+}$ with four conditions, the formula $\mathbf{A}^{+} = \mathbf{G}'(\mathbf{G}\mathbf{G}')^{-1}(\mathbf{F}'\mathbf{F})^{-1}\mathbf{F}'$ for a rank factorization $\mathbf{A} = \mathbf{F}\mathbf{G}$, and $\mathbf{A}^{+}\mathbf{b}$ as the minimum-norm least squares solution.
> - **Lab (§13.6):** Generalized inverses from scratch, `np.linalg.pinv`, and a regression with a redundant predictor.

The chapter builds on the following results, each stated again where it is used. From Chapters 5 to 8: the column space $\mathcal{C}(\mathbf{A})$ and null space $\mathcal{N}(\mathbf{A})$, the rank-nullity theorem, the row space $\mathcal{C}(\mathbf{A}')$ and left null space $\mathcal{N}(\mathbf{A}')$, rank factorization, the rank of $\mathbf{A}'\mathbf{A}$, and the idea of a projector. From Chapter 9: the orthogonal complement $\mathcal{S}^{\perp}$ and the orthogonal projection onto a subspace. From Chapter 10: least squares and the normal equations. Where a short fact from Chapters 9 and 10 is needed we prove it again in a few lines.

---

## 13.1 Null Spaces and the General Solution of $\mathbf{A}\mathbf{x} = \mathbf{b}$: One Particular Solution Plus the Null Space

Start with one equation in two unknowns, $x_1 + 2x_2 = 5$, which is the system $\mathbf{A}\mathbf{x} = b$ with $\mathbf{A} = \begin{bmatrix} 1 & 2 \end{bmatrix}$ and $b = 5$. In the plane the solutions form a line. The point $(5, 0)'$ is on it, and so are $(1, 2)'$ and $(-1, 3)'$. The differences between solutions, such as $(5, 0)' - (1, 2)' = (4, -2)'$, satisfy $x_1 + 2x_2 = 0$, so they lie on the null space of $\mathbf{A}$, the line through the origin in the direction $(-2, 1)'$. The line of solutions is the null space line, slid over so that it passes through one solution. Figure 13.1 shows this.

![Figure 13.1. The solutions of $x_1 + 2x_2 = 5$ form a line. It is the null space line of $\begin{bmatrix} 1 & 2 \end{bmatrix}$ moved to pass through the particular solution $(5, 0)'$. Adding a multiple of the null vector $(-2, 1)'$ moves from one solution to another.](../figures/ch13/fig_13_1_general_solution.png)

The picture is a theorem in every dimension.

> **Recall.** The null space $\mathcal{N}(\mathbf{A})$ is the set of vectors $\mathbf{z}$ with $\mathbf{A}\mathbf{z} = \mathbf{0}$. Chapter 3 found a particular solution by setting the free variables to zero in the reduced echelon form, and Chapter 5 found a spanning set for $\mathcal{N}(\mathbf{A})$ from the special solutions.

**Theorem 13.1 (General solution).** Let $\mathbf{A}$ be an $m \times n$ matrix and $\mathbf{b} \in \mathbb{R}^m$. Suppose $\mathbf{x}_p$ is one solution of $\mathbf{A}\mathbf{x} = \mathbf{b}$. Then the set of all solutions is

$$
\{\mathbf{x}_p + \mathbf{z} : \mathbf{z} \in \mathcal{N}(\mathbf{A})\}
$$

*Proof.* If $\mathbf{z} \in \mathcal{N}(\mathbf{A})$, then $\mathbf{A}(\mathbf{x}_p + \mathbf{z}) = \mathbf{b} + \mathbf{0} = \mathbf{b}$, so $\mathbf{x}_p + \mathbf{z}$ is a solution. Conversely, let $\mathbf{x}$ be any solution and put $\mathbf{z} = \mathbf{x} - \mathbf{x}_p$. Then $\mathbf{A}\mathbf{z} = \mathbf{b} - \mathbf{b} = \mathbf{0}$, so $\mathbf{z} \in \mathcal{N}(\mathbf{A})$ and $\mathbf{x} = \mathbf{x}_p + \mathbf{z}$.

$\square$

Three consequences follow at once. First, the choice of particular solution does not matter: any solution can play the role of $\mathbf{x}_p$. Second, a consistent system (one with at least one solution) has exactly one solution when $\mathcal{N}(\mathbf{A}) = \{\mathbf{0}\}$, and infinitely many otherwise. Third, if $\mathbf{z}_1, \dots, \mathbf{z}_k$ is a basis of $\mathcal{N}(\mathbf{A})$, then every solution is

$$
\mathbf{x} = \mathbf{x}_p + t_1\mathbf{z}_1 + \cdots + t_k\mathbf{z}_k
$$

with $k = n - \operatorname{rank}(\mathbf{A})$ by the rank-nullity theorem. So $n - \operatorname{rank}(\mathbf{A})$ is the number of free parameters. For $\mathbf{b} \ne \mathbf{0}$ the solution set is not a subspace, because it does not contain $\mathbf{0}$. It is the null space translated by $\mathbf{x}_p$.

**Example 13.2 (A $3 \times 4$ system).** Let

$$
\mathbf{A} = \begin{bmatrix} 1 & 1 & 0 & 2 \\ 0 & 1 & 1 & 1 \\ 1 & 2 & 1 & 3 \end{bmatrix},
\qquad
\mathbf{b} = \begin{bmatrix} 4 \\ 3 \\ 7 \end{bmatrix}
$$

The third row is the sum of the first two, and so is $b_3 = b_1 + b_2$. Subtract row 2 from row 1 to get the reduced echelon form of $[\mathbf{A} \mid \mathbf{b}]$:

$$
\left[\begin{array}{cccc|c} 1 & 0 & -1 & 1 & 1 \\ 0 & 1 & 1 & 1 & 3 \\ 0 & 0 & 0 & 0 & 0 \end{array}\right]
$$

The pivots are in columns 1 and 2, so $\operatorname{rank}(\mathbf{A}) = 2$, and $x_3$ and $x_4$ are free. The equations read $x_1 = 1 + x_3 - x_4$ and $x_2 = 3 - x_3 - x_4$. Setting the free variables to zero gives the particular solution $\mathbf{x}_p = (1, 3, 0, 0)'$. The special solutions are $\mathbf{z}_1 = (1, -1, 1, 0)'$ and $\mathbf{z}_2 = (-1, -1, 0, 1)'$, and by Theorem 13.1 the solutions are

$$
\mathbf{x} = \begin{bmatrix} 1 \\ 3 \\ 0 \\ 0 \end{bmatrix}
+ s\begin{bmatrix} 1 \\ -1 \\ 1 \\ 0 \end{bmatrix}
+ t\begin{bmatrix} -1 \\ -1 \\ 0 \\ 1 \end{bmatrix}
= \begin{bmatrix} 1 + s - t \\ 3 - s - t \\ s \\ t \end{bmatrix}
$$

with $s$ and $t$ any real numbers. Check the first equation: $(1 + s - t) + (3 - s - t) + 0 + 2t = 4$. This matrix and right-hand side return in Sections 13.2 to 13.5.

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
for _ in range(3):
    s, t = rng.normal(size=2)
    x = x_p + s * z1 + t * z2
    print(np.allclose(A @ x, b))
```

The particular solution reproduces $\mathbf{b}$, both special solutions go to zero, and three random choices of $(s, t)$ all give solutions.

The statistics link is the opening question of the chapter. If a design matrix $\mathbf{X}$ has a nonzero null vector $\mathbf{z}$, then for any coefficient vector $\boldsymbol{\beta}$ the vectors $\boldsymbol{\beta}$ and $\boldsymbol{\beta} + t\,\mathbf{z}$ give the same fitted values $\mathbf{X}\boldsymbol{\beta}$. The coefficients that fit best, if any exist, form a set $\boldsymbol{\beta}_p + \mathcal{N}(\mathbf{X})$. Theorem 13.1 says that the set has this shape. Section 13.5 chooses one point of it.

---

## 13.2 Rank and the Consistency of Linear Systems

Theorem 13.1 assumed that a solution exists. When does one? The solvability theorem of Chapter 5 says that $\mathbf{A}\mathbf{x} = \mathbf{b}$ has a solution exactly when $\mathbf{b} \in \mathcal{C}(\mathbf{A})$, because $\mathbf{A}\mathbf{x}$ is a linear combination of the columns of $\mathbf{A}$. Rank turns that into a count. Write $[\mathbf{A} \mid \mathbf{b}]$ for the *augmented matrix*, the matrix $\mathbf{A}$ with $\mathbf{b}$ added as an extra column.

**Theorem 13.3 (Consistency criterion).** The system $\mathbf{A}\mathbf{x} = \mathbf{b}$ has a solution if and only if

$$
\operatorname{rank}[\mathbf{A} \mid \mathbf{b}] = \operatorname{rank}(\mathbf{A})
$$

*Proof.* Every column of $\mathbf{A}$ is a column of $[\mathbf{A} \mid \mathbf{b}]$, so $\mathcal{C}(\mathbf{A}) \subseteq \mathcal{C}([\mathbf{A} \mid \mathbf{b}])$. Suppose a solution exists. Then $\mathbf{b} \in \mathcal{C}(\mathbf{A})$, so every column of $[\mathbf{A} \mid \mathbf{b}]$ lies in $\mathcal{C}(\mathbf{A})$, which gives $\mathcal{C}([\mathbf{A} \mid \mathbf{b}]) \subseteq \mathcal{C}(\mathbf{A})$. The two spaces are equal and so have equal dimension. Conversely, suppose the ranks are equal. Then $\mathcal{C}(\mathbf{A})$ is a subspace of $\mathcal{C}([\mathbf{A} \mid \mathbf{b}])$ with the same dimension, and a subspace of a space of the same dimension is the whole space (Chapter 6). So $\mathbf{b} \in \mathcal{C}([\mathbf{A} \mid \mathbf{b}]) = \mathcal{C}(\mathbf{A})$, and the system is consistent by the solvability theorem.

$\square$

In words, adding $\mathbf{b}$ as a column either leaves the rank alone (consistent) or raises it by exactly one (inconsistent).

**Example 13.4 (Two right-hand sides).** For the matrix $\mathbf{A}$ of Example 13.2 the rank is 2. With $\mathbf{b} = (4, 3, 7)'$ the augmented matrix still has rank 2, because the third row is still the sum of the first two. With $\mathbf{b}^{\ast} = (4, 3, 8)'$ the third row of $[\mathbf{A} \mid \mathbf{b}^{\ast}]$ is $(1, 2, 1, 3 \mid 8)$ and the sum of the first two rows is $(1, 2, 1, 3 \mid 7)$, so the rows are independent and the rank is 3. The second system has no solution. The reduced echelon form shows it as the row $(0, 0, 0, 0 \mid 1)$, the equation $0 = 1$.

There is a second test that needs no augmented matrix and names the obstruction. If $\mathbf{y}'\mathbf{A} = \mathbf{0}'$, then $\mathbf{y}'\mathbf{A}\mathbf{x} = 0$ for every $\mathbf{x}$, so any solution must satisfy $\mathbf{y}'\mathbf{b} = 0$. The vectors $\mathbf{y}$ with $\mathbf{y}'\mathbf{A} = \mathbf{0}'$ are the members of the left null space $\mathcal{N}(\mathbf{A}')$. The next theorem says that this necessary condition is also sufficient.

**Theorem 13.5 (Consistency and the left null space).** The system $\mathbf{A}\mathbf{x} = \mathbf{b}$ has a solution if and only if $\mathbf{y}'\mathbf{b} = 0$ for every $\mathbf{y} \in \mathcal{N}(\mathbf{A}')$.

*Proof.* A vector $\mathbf{y}$ lies in $\mathcal{N}(\mathbf{A}')$ exactly when $\mathbf{y}'\mathbf{a}_{\ast j} = 0$ for every column $\mathbf{a}_{\ast j}$ of $\mathbf{A}$, that is, when $\mathbf{y}$ is orthogonal to every vector in $\mathcal{C}(\mathbf{A})$. So $\mathcal{N}(\mathbf{A}') = \mathcal{C}(\mathbf{A})^{\perp}$. The condition of the theorem says $\mathbf{b} \in (\mathcal{C}(\mathbf{A})^{\perp})^{\perp}$. By Chapter 9 the orthogonal complement of the orthogonal complement of a subspace is the subspace itself, so the condition says $\mathbf{b} \in \mathcal{C}(\mathbf{A})$, which is consistency.

$\square$

In Example 13.4 the vector $\mathbf{y} = (1, 1, -1)'$ satisfies $\mathbf{y}'\mathbf{A} = \mathbf{0}'$, because row 1 plus row 2 minus row 3 is zero. It gives $\mathbf{y}'\mathbf{b} = 4 + 3 - 7 = 0$, as it must, and $\mathbf{y}'\mathbf{b}^{\ast} = 4 + 3 - 8 = -1 \ne 0$, which proves that the second system is inconsistent and shows why: the equations demand that row 3 of the right-hand side equal the sum of rows 1 and 2.

The rank of $\mathbf{A}$ alone says what can happen for the whole family of right-hand sides.

**Theorem 13.6 (What the rank says).** Let $\mathbf{A}$ be $m \times n$ with rank $r$.

1. $\mathbf{A}\mathbf{x} = \mathbf{b}$ is consistent for every $\mathbf{b} \in \mathbb{R}^m$ if and only if $r = m$.
2. $\mathbf{A}\mathbf{x} = \mathbf{b}$ has at most one solution for every $\mathbf{b}$ if and only if $r = n$.
3. So the system has exactly one solution for every $\mathbf{b}$ if and only if $r = m = n$, that is, if and only if $\mathbf{A}$ is square and invertible.

*Proof.* (1) The system is consistent for every $\mathbf{b}$ exactly when $\mathcal{C}(\mathbf{A}) = \mathbb{R}^m$, which holds exactly when $\dim\mathcal{C}(\mathbf{A}) = r = m$. (2) By Theorem 13.1, a consistent system has at most one solution exactly when $\mathcal{N}(\mathbf{A}) = \{\mathbf{0}\}$. By rank-nullity this holds exactly when $r = n$. (3) combines the two, and a square matrix of full rank is invertible by Chapter 7.

$\square$

So a tall matrix ($m > n$) has $r \le n < m$ and some right-hand sides are out of reach. A wide matrix ($m < n$) has $r \le m < n$ and, when a solution exists, it comes with free parameters. Regression designs are tall, and the trouble comes from the other inequality: a design with $r < n$ has a null vector.

The statistics link is a fact that Chapter 10 builds on. For a design matrix $\mathbf{X}$ and a response $\mathbf{y}$, the normal equations are $\mathbf{X}'\mathbf{X}\boldsymbol{\beta} = \mathbf{X}'\mathbf{y}$.

**Theorem 13.7 (The normal equations are always consistent).** For every $n \times p$ matrix $\mathbf{X}$, $\mathcal{C}(\mathbf{X}'\mathbf{X}) = \mathcal{C}(\mathbf{X}')$. Consequently $\mathbf{X}'\mathbf{X}\boldsymbol{\beta} = \mathbf{X}'\mathbf{y}$ has a solution for every $\mathbf{y} \in \mathbb{R}^n$.

*Proof.* The column space of a product is contained in the column space of its first factor (Chapter 5), so $\mathcal{C}(\mathbf{X}'\mathbf{X}) \subseteq \mathcal{C}(\mathbf{X}')$. By the rank of $\mathbf{A}'\mathbf{A}$ in Chapter 7, $\operatorname{rank}(\mathbf{X}'\mathbf{X}) = \operatorname{rank}(\mathbf{X}) = \operatorname{rank}(\mathbf{X}')$, so the two spaces have equal dimension and are equal. The vector $\mathbf{X}'\mathbf{y}$ is in $\mathcal{C}(\mathbf{X}')$, so it is in $\mathcal{C}(\mathbf{X}'\mathbf{X})$, which says that the system is consistent.

$\square$

Even when $\mathbf{X}'\mathbf{X}$ cannot be inverted, the normal equations have solutions. By Theorem 13.1 they form the set $\boldsymbol{\beta}_p + \mathcal{N}(\mathbf{X}'\mathbf{X})$, and $\mathcal{N}(\mathbf{X}'\mathbf{X}) = \mathcal{N}(\mathbf{X})$ by Chapter 7. The solution is unique exactly when $\mathbf{X}$ has full column rank.

```python
b_bad = np.array([4.0, 3.0, 8.0])
Ab = np.column_stack([A, b])
Ab_bad = np.column_stack([A, b_bad])
print(rank(A), rank(Ab), rank(Ab_bad))
y_left = np.array([1.0, 1.0, -1.0])
print(y_left @ A, y_left @ b, y_left @ b_bad)

hours = np.array([2, 3, 5, 6, 9], dtype=float)
score = np.array([60, 55, 72, 66, 87], dtype=float)
X = np.column_stack([np.ones(5), hours, 60 * hours])
gram = X.T @ X
print(rank(gram), rank(np.column_stack([gram, X.T @ score])))
```

The first line prints the ranks 2, 2, 3 of $\mathbf{A}$, $[\mathbf{A} \mid \mathbf{b}]$, and $[\mathbf{A} \mid \mathbf{b}^{\ast}]$. The second shows $\mathbf{y}'\mathbf{A} = \mathbf{0}'$ and the two values $0$ and $-1$. For the five students with hours and minutes as two columns (the redundant design of Chapter 7), the matrix $\mathbf{X}'\mathbf{X}$ and the augmented matrix $[\mathbf{X}'\mathbf{X} \mid \mathbf{X}'\mathbf{y}]$ both have rank 2, so the normal equations are consistent, as Theorem 13.7 promises, with a solution set that is a line.

---

## 13.3 The Generalized Inverse

For an invertible matrix the solution of $\mathbf{A}\mathbf{x} = \mathbf{b}$ is $\mathbf{A}^{-1}\mathbf{b}$, and the only property of $\mathbf{A}^{-1}$ that we use is $\mathbf{A}\mathbf{A}^{-1}\mathbf{b} = \mathbf{b}$. A matrix that is not invertible has no inverse, but we can ask for the weaker property alone. Multiply a consistent system $\mathbf{A}\mathbf{x} = \mathbf{b}$ on the left by $\mathbf{A}\mathbf{G}$ for some matrix $\mathbf{G}$ and suppose $\mathbf{A}\mathbf{G}\mathbf{A} = \mathbf{A}$. Then $\mathbf{A}\mathbf{G}\mathbf{b} = \mathbf{A}\mathbf{G}\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{x} = \mathbf{b}$, so $\mathbf{G}\mathbf{b}$ is a solution. This suggests the definition.

**Definition 13.8 (Generalized inverse).** Let $\mathbf{A}$ be an $m \times n$ matrix. An $n \times m$ matrix, written $\mathbf{A}^{-}$, is a *generalized inverse* of $\mathbf{A}$ if

$$
\mathbf{A}\mathbf{A}^{-}\mathbf{A} = \mathbf{A}
$$

The name generalized inverse is used for any matrix satisfying this one equation. Some books call it a g-inverse or a conditional inverse. If $\mathbf{A}$ is invertible, then $\mathbf{A}^{-1}$ is a generalized inverse, since $\mathbf{A}\mathbf{A}^{-1}\mathbf{A} = \mathbf{A}$. The symbol $\mathbf{A}^{-}$ stands for any matrix with the property, so a statement about $\mathbf{A}^{-}$ holds for every choice.

**Example 13.9 (A matrix with many generalized inverses).** Let $\mathbf{A} = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix} = \mathbf{1}\mathbf{1}'$. For any $2 \times 2$ matrix $\mathbf{G}$,

$$
\mathbf{A}\mathbf{G}\mathbf{A} = \mathbf{1}(\mathbf{1}'\mathbf{G}\mathbf{1})\mathbf{1}' = (\mathbf{1}'\mathbf{G}\mathbf{1})\,\mathbf{A}
$$

and $\mathbf{1}'\mathbf{G}\mathbf{1}$ is the sum of all four entries of $\mathbf{G}$. So $\mathbf{G}$ is a generalized inverse of $\mathbf{A}$ exactly when its entries add up to 1. The matrices

$$
\begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix},\qquad
\begin{bmatrix} 0 & 0 \\ 0 & 1 \end{bmatrix},\qquad
\frac{1}{4}\begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}
$$

are all generalized inverses of $\mathbf{A}$, and $\begin{bmatrix} 1 & 1 \\ 0 & 0 \end{bmatrix}$, with entries adding to 2, is not. With $\mathbf{b} = (2, 2)'$ the three generalized inverses give the solutions $\mathbf{G}\mathbf{b} = (2, 0)'$, $(0, 2)'$, and $(1, 1)'$ of $x_1 + x_2 = 2$. All three are solutions and they differ, as Theorem 13.1 predicts.

Does every matrix have a generalized inverse? We construct one. The construction uses the rank factorization of Chapter 7: every $m \times n$ matrix of rank $r \ge 1$ can be written $\mathbf{A} = \mathbf{F}\mathbf{G}$ with $\mathbf{F}$ of size $m \times r$ and $\mathbf{G}$ of size $r \times n$, both of rank $r$. One choice takes the pivot columns of $\mathbf{A}$ as $\mathbf{F}$ and the nonzero rows of the reduced echelon form as $\mathbf{G}$. We also need one fact about the two factors.

> **Recall.** A matrix with independent columns has a left inverse, and a matrix with independent rows has a right inverse. Section 13.3 proves the version we use, with formulas.

**Lemma 13.10 (Full-rank factors have one-sided inverses).** Let $\mathbf{F}$ be $m \times r$ with rank $r$ and $\mathbf{G}$ be $r \times n$ with rank $r$. Then $\mathbf{F}'\mathbf{F}$ and $\mathbf{G}\mathbf{G}'$ are invertible $r \times r$ matrices, and

$$
\bigl[(\mathbf{F}'\mathbf{F})^{-1}\mathbf{F}'\bigr]\mathbf{F} = \mathbf{I}_r,
\qquad
\mathbf{G}\bigl[\mathbf{G}'(\mathbf{G}\mathbf{G}')^{-1}\bigr] = \mathbf{I}_r
$$

*Proof.* By the rank of $\mathbf{A}'\mathbf{A}$ in Chapter 7, $\operatorname{rank}(\mathbf{F}'\mathbf{F}) = \operatorname{rank}(\mathbf{F}) = r$ and $\operatorname{rank}(\mathbf{G}\mathbf{G}') = \operatorname{rank}(\mathbf{G}') = r$. A square matrix of full rank is invertible. The two displayed products then follow from $(\mathbf{F}'\mathbf{F})^{-1}(\mathbf{F}'\mathbf{F}) = \mathbf{I}_r$ and $(\mathbf{G}\mathbf{G}')(\mathbf{G}\mathbf{G}')^{-1} = \mathbf{I}_r$.

$\square$

**Theorem 13.11 (Existence).** Every matrix has a generalized inverse.

*Proof.* If $\mathbf{A}$ is the $m \times n$ zero matrix, the $n \times m$ zero matrix is a generalized inverse, since $\mathbf{O}\,\mathbf{O}\,\mathbf{O} = \mathbf{O}$. Otherwise let $\mathbf{A} = \mathbf{F}\mathbf{G}$ be a rank factorization with rank $r \ge 1$. Let $\mathbf{L}$ be any matrix with $\mathbf{L}\mathbf{F} = \mathbf{I}_r$ and $\mathbf{M}$ any matrix with $\mathbf{G}\mathbf{M} = \mathbf{I}_r$, for instance $\mathbf{L} = (\mathbf{F}'\mathbf{F})^{-1}\mathbf{F}'$ and $\mathbf{M} = \mathbf{G}'(\mathbf{G}\mathbf{G}')^{-1}$ from Lemma 13.10. Put $\mathbf{A}^{-} = \mathbf{M}\mathbf{L}$, which is $n \times m$. Then

$$
\mathbf{A}\mathbf{A}^{-}\mathbf{A}
= \mathbf{F}\mathbf{G}\,\mathbf{M}\mathbf{L}\,\mathbf{F}\mathbf{G}
= \mathbf{F}\,(\mathbf{G}\mathbf{M})\,(\mathbf{L}\mathbf{F})\,\mathbf{G}
= \mathbf{F}\,\mathbf{I}_r\,\mathbf{I}_r\,\mathbf{G}
= \mathbf{A}
$$

$\square$

The reduced echelon form gives such an $\mathbf{L}$ and $\mathbf{M}$ without any inverse. Let $\mathbf{E}$ be the invertible matrix of row operations with $\mathbf{E}\mathbf{A} = \mathbf{R}$, the reduced echelon form, with pivot columns $p_1, \dots, p_r$. The pivot columns of $\mathbf{R}$ are the first $r$ standard basis vectors $\mathbf{e}_1, \dots, \mathbf{e}_r$ of $\mathbb{R}^m$. Hence the pivot columns $\mathbf{F}$ of $\mathbf{A}$ satisfy $\mathbf{E}\mathbf{F} = \begin{bmatrix} \mathbf{I}_r \\ \mathbf{O} \end{bmatrix}$, and the first $r$ rows of $\mathbf{E}$ form a matrix $\mathbf{L}$ with $\mathbf{L}\mathbf{F} = \mathbf{I}_r$. The matrix $\mathbf{G}$ of nonzero rows of $\mathbf{R}$ has the identity in its pivot columns, so the $n \times r$ matrix $\mathbf{M}$ with columns $\mathbf{e}_{p_1}, \dots, \mathbf{e}_{p_r}$ (in $\mathbb{R}^n$) satisfies $\mathbf{G}\mathbf{M} = \mathbf{I}_r$. The product $\mathbf{M}\mathbf{L}$ is the $n \times m$ matrix whose row $p_i$ is row $i$ of $\mathbf{E}$ for $i \le r$, and whose other rows are zero.

**Example 13.12 (A generalized inverse by hand).** For the matrix $\mathbf{A}$ of Example 13.2, subtracting row 2 from row 1, then clearing row 3 with row 1 and row 2, gives

$$
\mathbf{E} = \begin{bmatrix} 1 & -1 & 0 \\ 0 & 1 & 0 \\ -1 & -1 & 1 \end{bmatrix},
\qquad
\mathbf{E}\mathbf{A} = \begin{bmatrix} 1 & 0 & -1 & 1 \\ 0 & 1 & 1 & 1 \\ 0 & 0 & 0 & 0 \end{bmatrix}
$$

The pivot columns are 1 and 2, so row 1 of $\mathbf{E}$ becomes row 1 of $\mathbf{A}^{-}$, row 2 of $\mathbf{E}$ becomes row 2 of $\mathbf{A}^{-}$, and rows 3 and 4 are zero:

$$
\mathbf{A}^{-} = \begin{bmatrix} 1 & -1 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 0 \\ 0 & 0 & 0 \end{bmatrix}
$$

To check $\mathbf{A}\mathbf{A}^{-}\mathbf{A} = \mathbf{A}$, compute $\mathbf{A}\mathbf{A}^{-}$ column by column: column 1 is $\mathbf{a}_{\ast 1} = (1, 0, 1)'$, column 2 is $-\mathbf{a}_{\ast 1} + \mathbf{a}_{\ast 2} = (0, 1, 1)'$, and column 3 is zero. So

$$
\mathbf{A}\mathbf{A}^{-} = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 1 & 1 & 0 \end{bmatrix},
\qquad
\mathbf{A}\mathbf{A}^{-}\mathbf{A}
= \begin{bmatrix} \text{row 1 of } \mathbf{A} \\ \text{row 2 of } \mathbf{A} \\ \text{row 1} + \text{row 2} \end{bmatrix} = \mathbf{A}
$$

The last row of $\mathbf{A}$ is indeed the sum of its first two rows.

We now collect what a generalized inverse does. The matrices $\mathbf{A}\mathbf{A}^{-}$ and $\mathbf{A}^{-}\mathbf{A}$ are projectors in the sense of Chapter 8, matrices with $\mathbf{P}^2 = \mathbf{P}$, and they are the reason $\mathbf{A}^{-}$ solves systems.

**Theorem 13.13 (Properties of a generalized inverse).** Let $\mathbf{A}^{-}$ be any generalized inverse of the $m \times n$ matrix $\mathbf{A}$, and let $r = \operatorname{rank}(\mathbf{A})$.

1. $\mathbf{A}\mathbf{A}^{-}$ and $\mathbf{A}^{-}\mathbf{A}$ are idempotent.
2. $\mathcal{C}(\mathbf{A}\mathbf{A}^{-}) = \mathcal{C}(\mathbf{A})$ and $\mathcal{N}(\mathbf{A}^{-}\mathbf{A}) = \mathcal{N}(\mathbf{A})$.
3. $\operatorname{rank}(\mathbf{A}\mathbf{A}^{-}) = \operatorname{rank}(\mathbf{A}^{-}\mathbf{A}) = r \le \operatorname{rank}(\mathbf{A}^{-})$.

*Proof.* (1) $(\mathbf{A}\mathbf{A}^{-})(\mathbf{A}\mathbf{A}^{-}) = (\mathbf{A}\mathbf{A}^{-}\mathbf{A})\mathbf{A}^{-} = \mathbf{A}\mathbf{A}^{-}$, and the same step works for $\mathbf{A}^{-}\mathbf{A}$. (2) Always $\mathcal{C}(\mathbf{A}\mathbf{A}^{-}) \subseteq \mathcal{C}(\mathbf{A})$. Since $\mathbf{A} = (\mathbf{A}\mathbf{A}^{-})\mathbf{A}$, we also have $\mathcal{C}(\mathbf{A}) \subseteq \mathcal{C}(\mathbf{A}\mathbf{A}^{-})$. For the null spaces, $\mathbf{A}\mathbf{x} = \mathbf{0}$ gives $\mathbf{A}^{-}\mathbf{A}\mathbf{x} = \mathbf{0}$. In the other direction, if $\mathbf{A}^{-}\mathbf{A}\mathbf{x} = \mathbf{0}$, then $\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{A}^{-}\mathbf{A}\mathbf{x} = \mathbf{0}$. (3) The first equality in (2) gives $\operatorname{rank}(\mathbf{A}\mathbf{A}^{-}) = r$. The second gives nullity $n - r$ for $\mathbf{A}^{-}\mathbf{A}$, hence rank $r$ by rank-nullity. Finally $r = \operatorname{rank}(\mathbf{A}\mathbf{A}^{-}\mathbf{A}) \le \operatorname{rank}(\mathbf{A}^{-})$ by the rank of a product in Chapter 7.

$\square$

By Chapter 8, an idempotent matrix is the projection onto its column space along its null space. So $\mathbf{A}\mathbf{A}^{-}$ projects $\mathbb{R}^m$ onto $\mathcal{C}(\mathbf{A})$ along some complement, and $\mathbf{A}^{-}\mathbf{A}$ projects $\mathbb{R}^n$ along $\mathcal{N}(\mathbf{A})$ onto some complement of it. Which complements depends on the choice of $\mathbf{A}^{-}$, and the projections are slanted (oblique) in general. Section 13.5 fixes the complements to be the orthogonal ones.

We also want to know how many generalized inverses a matrix has.

**Theorem 13.14 (The family of generalized inverses).** Let $\mathbf{A}^{-}$ be one generalized inverse of the $m \times n$ matrix $\mathbf{A}$. For every $n \times m$ matrix $\mathbf{U}$ and every $n \times m$ matrix $\mathbf{V}$,

$$
\mathbf{A}^{-} + (\mathbf{I}_n - \mathbf{A}^{-}\mathbf{A})\mathbf{U} + \mathbf{V}(\mathbf{I}_m - \mathbf{A}\mathbf{A}^{-})
$$

is also a generalized inverse of $\mathbf{A}$. A matrix has exactly one generalized inverse if and only if it is square and invertible, and then the generalized inverse is $\mathbf{A}^{-1}$.

*Proof.* Since $\mathbf{A}(\mathbf{I}_n - \mathbf{A}^{-}\mathbf{A}) = \mathbf{A} - \mathbf{A}\mathbf{A}^{-}\mathbf{A} = \mathbf{O}$ and $(\mathbf{I}_m - \mathbf{A}\mathbf{A}^{-})\mathbf{A} = \mathbf{O}$, multiplying the matrix above by $\mathbf{A}$ on both sides leaves $\mathbf{A}\mathbf{A}^{-}\mathbf{A} = \mathbf{A}$. If $\mathbf{A}$ is invertible and $\mathbf{A}\mathbf{G}\mathbf{A} = \mathbf{A}$, multiplying by $\mathbf{A}^{-1}$ on the left and on the right gives $\mathbf{G} = \mathbf{A}^{-1}$. Now suppose $\mathbf{A}$ is not invertible. Then $r < n$ or $r < m$ (if $r = n = m$ it would be invertible). If $r < n$, then $\mathbf{A}^{-}\mathbf{A}$ has rank $r$ by Theorem 13.13 and cannot equal $\mathbf{I}_n$, so $\mathbf{I}_n - \mathbf{A}^{-}\mathbf{A}$ has a nonzero column $\mathbf{c}$, in position $j$ say. Taking $\mathbf{U} = \mathbf{e}_j\mathbf{e}_1'$ (with $\mathbf{e}_j \in \mathbb{R}^n$ and $\mathbf{e}_1 \in \mathbb{R}^m$) gives $(\mathbf{I}_n - \mathbf{A}^{-}\mathbf{A})\mathbf{U} = \mathbf{c}\,\mathbf{e}_1' \ne \mathbf{O}$, and the formula with $\mathbf{V} = \mathbf{O}$ produces a second generalized inverse. If $r < m$, the same argument with a nonzero row of $\mathbf{I}_m - \mathbf{A}\mathbf{A}^{-}$ and the matrix $\mathbf{V}$ produces a second one.

$\square$

So uniqueness is a property of invertible matrices only. For every other matrix the family of generalized inverses is infinite, and the question of which one to use is real. Section 13.4 shows that for solving consistent systems the choice does not matter.

---

## 13.4 Generalized Inverses and Solving Linear Systems

With a generalized inverse in hand, we can decide consistency by a computation and write every solution by a formula.

**Theorem 13.15 (Solving with a generalized inverse).** Let $\mathbf{A}^{-}$ be a generalized inverse of the $m \times n$ matrix $\mathbf{A}$ and let $\mathbf{b} \in \mathbb{R}^m$.

1. The system $\mathbf{A}\mathbf{x} = \mathbf{b}$ is consistent if and only if $\mathbf{A}\mathbf{A}^{-}\mathbf{b} = \mathbf{b}$.
2. When it is consistent, $\mathbf{x} = \mathbf{A}^{-}\mathbf{b}$ is a solution.
3. When it is consistent, the solutions are exactly $\mathbf{x} = \mathbf{A}^{-}\mathbf{b} + (\mathbf{I}_n - \mathbf{A}^{-}\mathbf{A})\mathbf{w}$, for $\mathbf{w} \in \mathbb{R}^n$ arbitrary. In particular, $\mathcal{N}(\mathbf{A}) = \mathcal{C}(\mathbf{I}_n - \mathbf{A}^{-}\mathbf{A})$.

*Proof.* (1) If $\mathbf{A}\mathbf{x} = \mathbf{b}$, then $\mathbf{A}\mathbf{A}^{-}\mathbf{b} = \mathbf{A}\mathbf{A}^{-}\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{x} = \mathbf{b}$. Conversely, if $\mathbf{A}\mathbf{A}^{-}\mathbf{b} = \mathbf{b}$, then $\mathbf{x} = \mathbf{A}^{-}\mathbf{b}$ solves the system, and this also proves (2). (3) For the last claim we first show that $\mathcal{N}(\mathbf{A}) = \mathcal{C}(\mathbf{I}_n - \mathbf{A}^{-}\mathbf{A})$. We have $\mathbf{A}(\mathbf{I}_n - \mathbf{A}^{-}\mathbf{A}) = \mathbf{O}$, so every column of $\mathbf{I}_n - \mathbf{A}^{-}\mathbf{A}$ is in $\mathcal{N}(\mathbf{A})$. Conversely, if $\mathbf{A}\mathbf{z} = \mathbf{0}$, then $\mathbf{z} = \mathbf{z} - \mathbf{A}^{-}\mathbf{A}\mathbf{z} = (\mathbf{I}_n - \mathbf{A}^{-}\mathbf{A})\mathbf{z}$, which is in the column space. Now Theorem 13.1 with $\mathbf{x}_p = \mathbf{A}^{-}\mathbf{b}$ says that the solutions are $\mathbf{A}^{-}\mathbf{b} + \mathbf{z}$ with $\mathbf{z} \in \mathcal{N}(\mathbf{A})$, and these are the vectors of the stated form.

$\square$

In words: the generalized inverse supplies one solution and one description of the null space, and Theorem 13.1 does the rest. The vector $\mathbf{A}^{-}\mathbf{b}$ itself depends on which generalized inverse we picked, but the set of solutions does not.

**Example 13.16 (The $3 \times 4$ system again).** With $\mathbf{A}^{-}$ from Example 13.12 and $\mathbf{b} = (4, 3, 7)'$,

$$
\mathbf{A}^{-}\mathbf{b} = \begin{bmatrix} 4 - 3 \\ 3 \\ 0 \\ 0 \end{bmatrix} = \begin{bmatrix} 1 \\ 3 \\ 0 \\ 0 \end{bmatrix},
\qquad
\mathbf{A}\mathbf{A}^{-}\mathbf{b} = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 1 & 1 & 0 \end{bmatrix}\begin{bmatrix} 4 \\ 3 \\ 7 \end{bmatrix} = \begin{bmatrix} 4 \\ 3 \\ 7 \end{bmatrix}
$$

So the system is consistent, and $\mathbf{A}^{-}\mathbf{b}$ is the particular solution $\mathbf{x}_p$ of Example 13.2. For $\mathbf{b}^{\ast} = (4, 3, 8)'$ the same matrix gives $\mathbf{A}\mathbf{A}^{-}\mathbf{b}^{\ast} = (4, 3, 7)' \ne \mathbf{b}^{\ast}$, so the system is inconsistent. The matrix $\mathbf{I}_4 - \mathbf{A}^{-}\mathbf{A}$ has rank 2, equal to the nullity of $\mathbf{A}$, and its columns span the same plane as $\mathbf{z}_1$ and $\mathbf{z}_2$.

The next block constructs a generalized inverse from the reduced echelon form, as in Section 13.3, on the example above and on a second generalized inverse obtained from Theorem 13.14.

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
    """A generalized inverse of M: row p_i of the result is row i of E."""
    R, piv, E = rref_with_E(M)
    m, n = np.shape(M)
    H = np.zeros((n, m))
    H[piv, :] = E[:len(piv), :]
    return H


R, piv, E = rref_with_E(A)
A_minus = g_inverse(A)
print(piv)
print(E)
print(A_minus)
print(np.allclose(A @ A_minus @ A, A))
print(A_minus @ b, A @ A_minus @ b, A @ A_minus @ b_bad)

U = rng.normal(size=(4, 3))
A_minus2 = A_minus + (np.eye(4) - A_minus @ A) @ U
print(np.allclose(A @ A_minus2 @ A, A))
print(A_minus2 @ b, np.allclose(A @ (A_minus2 @ b), b))
print(rank(np.eye(4) - A_minus @ A))
```

The function `rref_with_E` reduces $[\mathbf{A} \mid \mathbf{I}]$, so the right block ends as $\mathbf{E}$. The output reproduces the pivot columns $0, 1$ (the code counts from zero), $\mathbf{E}$, and $\mathbf{A}^{-}$ of Example 13.12, and confirms $\mathbf{A}\mathbf{A}^{-}\mathbf{A} = \mathbf{A}$. The second generalized inverse gives a different solution vector $\mathbf{A}^{-}\mathbf{b}$ that still satisfies the system, and $\mathbf{A}\mathbf{A}^{-}\mathbf{b}^{\ast} \ne \mathbf{b}^{\ast}$ flags the inconsistent right-hand side.

A last caution. For an inconsistent system $\mathbf{A}\mathbf{A}^{-}\mathbf{b}$ is a vector of $\mathcal{C}(\mathbf{A})$ that depends on the chosen $\mathbf{A}^{-}$, and it is generally not the closest point of $\mathcal{C}(\mathbf{A})$ to $\mathbf{b}$. A generalized inverse as defined so far knows nothing about least squares, and Section 13.5 adds what it lacks.

---

## 13.5 The Moore-Penrose Inverse: Definition, Uniqueness, and Formulas

Theorem 13.15 gives every solution, and a regression user wants one. In Figure 13.1 the solutions of $x_1 + 2x_2 = 5$ lie along a line, and some point on it is the closest to the origin. That point has a good claim to be the natural answer: it is the solution of smallest norm, the one that carries no more coefficient size than the data force. In the figure it is where the perpendicular from the origin meets the line of solutions, and it lies on the row space of $\mathbf{A}$, which is the line through $(1, 2)'$.

![Figure 13.2. The same line of solutions. The solution of smallest norm is the foot of the perpendicular from the origin, here $(1, 2)'$. It lies on the row space of $\begin{bmatrix} 1 & 2 \end{bmatrix}$, which is perpendicular to the null space, and the dashed circle through it touches the line of solutions at that single point.](../figures/ch13/fig_13_2_minimum_norm.png)

We build the matrix that always returns this solution. Its definition has four conditions, one more than the single condition of Section 13.3 and each with a job.

**Definition 13.17 (Moore-Penrose inverse).** Let $\mathbf{A}$ be an $m \times n$ matrix. An $n \times m$ matrix $\mathbf{A}^{+}$ is a *Moore-Penrose inverse* of $\mathbf{A}$ if it satisfies

1. $\mathbf{A}\mathbf{A}^{+}\mathbf{A} = \mathbf{A}$,
2. $\mathbf{A}^{+}\mathbf{A}\mathbf{A}^{+} = \mathbf{A}^{+}$,
3. $(\mathbf{A}\mathbf{A}^{+})' = \mathbf{A}\mathbf{A}^{+}$,
4. $(\mathbf{A}^{+}\mathbf{A})' = \mathbf{A}^{+}\mathbf{A}$.

Condition 1 says $\mathbf{A}^{+}$ is a generalized inverse. Conditions 3 and 4 say that the two products are symmetric. Condition 2 says that $\mathbf{A}$ is also a generalized inverse of $\mathbf{A}^{+}$. We will see that "the" Moore-Penrose inverse is the right phrase, because there is exactly one.

### 13.5.1 Existence, Uniqueness, and a Formula

To guess a formula, start from a rank factorization $\mathbf{A} = \mathbf{F}\mathbf{G}$. If a matrix $\mathbf{B}$ is going to satisfy the four conditions, then $\mathbf{A}\mathbf{B}$ is symmetric and idempotent with column space $\mathcal{C}(\mathbf{A}) = \mathcal{C}(\mathbf{F})$, so it should be the orthogonal projector onto $\mathcal{C}(\mathbf{F})$. By Chapter 9 that projector is $\mathbf{F}(\mathbf{F}'\mathbf{F})^{-1}\mathbf{F}'$, the projector onto the column space of a matrix with independent columns. Similarly $\mathbf{B}\mathbf{A}$ should be the orthogonal projector onto the row space, $\mathbf{G}'(\mathbf{G}\mathbf{G}')^{-1}\mathbf{G}$. Now write these requirements out:

$$
\mathbf{F}(\mathbf{G}\mathbf{B}) = \mathbf{F}(\mathbf{F}'\mathbf{F})^{-1}\mathbf{F}',
\qquad
(\mathbf{B}\mathbf{F})\mathbf{G} = \mathbf{G}'(\mathbf{G}\mathbf{G}')^{-1}\mathbf{G}
$$

Multiplying the first on the left by $(\mathbf{F}'\mathbf{F})^{-1}\mathbf{F}'$ gives $\mathbf{G}\mathbf{B} = (\mathbf{F}'\mathbf{F})^{-1}\mathbf{F}'$. Multiplying the second on the right by $\mathbf{G}'(\mathbf{G}\mathbf{G}')^{-1}$ gives $\mathbf{B}\mathbf{F} = \mathbf{G}'(\mathbf{G}\mathbf{G}')^{-1}$. If also $\mathbf{B} = \mathbf{B}\mathbf{A}\mathbf{B}$ (condition 2), then $\mathbf{B} = (\mathbf{B}\mathbf{F})(\mathbf{G}\mathbf{B}) = \mathbf{G}'(\mathbf{G}\mathbf{G}')^{-1}(\mathbf{F}'\mathbf{F})^{-1}\mathbf{F}'$. That is the candidate, and the theorem says it works.

**Theorem 13.18 (Existence and uniqueness).** Every matrix $\mathbf{A}$ has exactly one Moore-Penrose inverse. If $\mathbf{A}$ is the $m \times n$ zero matrix, then $\mathbf{A}^{+}$ is the $n \times m$ zero matrix. If $\mathbf{A} = \mathbf{F}\mathbf{G}$ is a rank factorization of a matrix of rank $r \ge 1$, then

$$
\mathbf{A}^{+} = \mathbf{G}'(\mathbf{G}\mathbf{G}')^{-1}(\mathbf{F}'\mathbf{F})^{-1}\mathbf{F}'
$$

*Proof.* *Existence.* For the zero matrix, all four conditions hold for the zero matrix of the transposed size. For $r \ge 1$, let $\mathbf{B}$ be the matrix in the displayed formula; it exists by Lemma 13.10. Then

$$
\mathbf{A}\mathbf{B} = \mathbf{F}\bigl[\mathbf{G}\mathbf{G}'(\mathbf{G}\mathbf{G}')^{-1}\bigr](\mathbf{F}'\mathbf{F})^{-1}\mathbf{F}' = \mathbf{F}(\mathbf{F}'\mathbf{F})^{-1}\mathbf{F}',
\qquad
\mathbf{B}\mathbf{A} = \mathbf{G}'(\mathbf{G}\mathbf{G}')^{-1}\bigl[(\mathbf{F}'\mathbf{F})^{-1}\mathbf{F}'\mathbf{F}\bigr]\mathbf{G} = \mathbf{G}'(\mathbf{G}\mathbf{G}')^{-1}\mathbf{G}
$$

Both are symmetric, because the inverse of a symmetric matrix is symmetric. That is conditions 3 and 4. Next, $\mathbf{A}\mathbf{B}\mathbf{A} = \mathbf{F}(\mathbf{F}'\mathbf{F})^{-1}\mathbf{F}'\mathbf{F}\mathbf{G} = \mathbf{F}\mathbf{G} = \mathbf{A}$, which is condition 1. For condition 2, use $\mathbf{B}\mathbf{A}$ computed above:

$$
\mathbf{B}\mathbf{A}\mathbf{B} = \mathbf{G}'(\mathbf{G}\mathbf{G}')^{-1}\bigl[\mathbf{G}\mathbf{G}'(\mathbf{G}\mathbf{G}')^{-1}\bigr](\mathbf{F}'\mathbf{F})^{-1}\mathbf{F}' = \mathbf{B}
$$

*Uniqueness.* Let $\mathbf{B}$ and $\mathbf{C}$ both satisfy the four conditions for $\mathbf{A}$. First, $\mathbf{A}\mathbf{B} = \mathbf{A}\mathbf{C}$:

$$
\begin{aligned}
\mathbf{A}\mathbf{B} &= (\mathbf{A}\mathbf{C}\mathbf{A})\mathbf{B} = (\mathbf{A}\mathbf{C})(\mathbf{A}\mathbf{B}) = (\mathbf{A}\mathbf{C})'(\mathbf{A}\mathbf{B})' \\
&= (\mathbf{A}\mathbf{B}\mathbf{A}\mathbf{C})' = (\mathbf{A}\mathbf{C})' = \mathbf{A}\mathbf{C}
\end{aligned}
$$

using condition 1 for $\mathbf{C}$, then condition 3 for both, then condition 1 for $\mathbf{B}$, then condition 3 again. By the same argument with conditions 1 and 4, $\mathbf{B}\mathbf{A} = \mathbf{C}\mathbf{A}$:

$$
\begin{aligned}
\mathbf{B}\mathbf{A} &= \mathbf{B}(\mathbf{A}\mathbf{C}\mathbf{A}) = (\mathbf{B}\mathbf{A})(\mathbf{C}\mathbf{A}) = (\mathbf{B}\mathbf{A})'(\mathbf{C}\mathbf{A})' \\
&= (\mathbf{C}\mathbf{A}\mathbf{B}\mathbf{A})' = (\mathbf{C}\mathbf{A})' = \mathbf{C}\mathbf{A}
\end{aligned}
$$

Then, with condition 2 at the first and last step,

$$
\mathbf{B} = \mathbf{B}\mathbf{A}\mathbf{B} = \mathbf{B}(\mathbf{A}\mathbf{B}) = \mathbf{B}(\mathbf{A}\mathbf{C}) = (\mathbf{B}\mathbf{A})\mathbf{C} = (\mathbf{C}\mathbf{A})\mathbf{C} = \mathbf{C}\mathbf{A}\mathbf{C} = \mathbf{C}
$$

$\square$

Because the Moore-Penrose inverse is unique, the formula gives the same matrix for every rank factorization of $\mathbf{A}$, even though $\mathbf{F}$ and $\mathbf{G}$ themselves are not unique.

**Example 13.19 (The Moore-Penrose inverse of the $3 \times 4$ matrix).** For $\mathbf{A}$ of Example 13.2, take $\mathbf{F}$ to be the pivot columns and $\mathbf{G}$ the nonzero rows of the reduced echelon form:

$$
\mathbf{F} = \begin{bmatrix} 1 & 1 \\ 0 & 1 \\ 1 & 2 \end{bmatrix},
\qquad
\mathbf{G} = \begin{bmatrix} 1 & 0 & -1 & 1 \\ 0 & 1 & 1 & 1 \end{bmatrix}
$$

The two rows of $\mathbf{G}$ have squared length 3 and dot product $0 + 0 - 1 + 1 = 0$, so $\mathbf{G}\mathbf{G}' = 3\mathbf{I}_2$. For $\mathbf{F}$,

$$
\mathbf{F}'\mathbf{F} = \begin{bmatrix} 2 & 3 \\ 3 & 6 \end{bmatrix},
\qquad
(\mathbf{F}'\mathbf{F})^{-1} = \frac{1}{3}\begin{bmatrix} 6 & -3 \\ -3 & 2 \end{bmatrix}
$$

since the determinant is $12 - 9 = 3$. Multiply the pieces from the right: $\begin{bmatrix} 6 & -3 \\ -3 & 2 \end{bmatrix}\mathbf{F}' = \begin{bmatrix} 3 & -3 & 0 \\ -1 & 2 & 1 \end{bmatrix}$, and $\mathbf{G}'$ times this matrix has rows $(3, -3, 0)$, $(-1, 2, 1)$, $(-4, 5, 1)$, and $(2, -1, 1)$. With the factor $\tfrac{1}{3}\cdot\tfrac{1}{3}$,

$$
\mathbf{A}^{+} = \frac{1}{9}\begin{bmatrix} 3 & -3 & 0 \\ -1 & 2 & 1 \\ -4 & 5 & 1 \\ 2 & -1 & 1 \end{bmatrix}
$$

For $\mathbf{b} = (4, 3, 7)'$ we get $\mathbf{A}^{+}\mathbf{b} = \tfrac{1}{9}(3, 9, 6, 12)' = (\tfrac13, 1, \tfrac23, \tfrac43)'$. In the family of Example 13.2 this is $s = x_3 = \tfrac23$ and $t = x_4 = \tfrac43$, and the first two entries $1 + s - t = \tfrac13$ and $3 - s - t = 1$ agree. Its squared norm is $\tfrac19 + 1 + \tfrac49 + \tfrac{16}{9} = \tfrac{30}{9}$, against $10$ for $\mathbf{x}_p = (1, 3, 0, 0)'$. The product $\mathbf{A}\mathbf{A}^{+} = \mathbf{F}(\mathbf{F}'\mathbf{F})^{-1}\mathbf{F}'$ equals

$$
\mathbf{A}\mathbf{A}^{+} = \frac{1}{3}\begin{bmatrix} 2 & -1 & 1 \\ -1 & 2 & 1 \\ 1 & 1 & 2 \end{bmatrix}
$$

which is symmetric and has trace 2, the rank of $\mathbf{A}$.

### 13.5.2 What the Moore-Penrose Inverse Does

Conditions 3 and 4 make the two projections orthogonal. We need one fact about symmetric idempotent matrices, which Chapter 9 proves for projection matrices; here is the short version.

> **Recall.** For a subspace $\mathcal{S}$ of $\mathbb{R}^n$, every $\mathbf{y}$ splits uniquely as $\mathbf{y} = \mathbf{p} + \mathbf{r}$ with $\mathbf{p} \in \mathcal{S}$ and $\mathbf{r} \in \mathcal{S}^{\perp}$. The vector $\mathbf{p} = \mathbf{P}_{\mathcal{S}}\mathbf{y}$ is the point of $\mathcal{S}$ closest to $\mathbf{y}$ (Chapter 9).

**Lemma 13.20 (Symmetric idempotent matrices project orthogonally).** If $\mathbf{P}$ is symmetric with $\mathbf{P}^2 = \mathbf{P}$, then $\mathbf{P} = \mathbf{P}_{\mathcal{S}}$ for $\mathcal{S} = \mathcal{C}(\mathbf{P})$.

*Proof.* Write $\mathbf{y} = \mathbf{P}\mathbf{y} + (\mathbf{y} - \mathbf{P}\mathbf{y})$ with $\mathbf{P}\mathbf{y} \in \mathcal{S}$. Every vector of $\mathcal{S}$ has the form $\mathbf{P}\mathbf{w}$, and
$(\mathbf{P}\mathbf{w})'(\mathbf{y} - \mathbf{P}\mathbf{y}) = \mathbf{w}'(\mathbf{P}\mathbf{y} - \mathbf{P}^2\mathbf{y}) = 0$, using $\mathbf{P}' = \mathbf{P}$. So $\mathbf{y} - \mathbf{P}\mathbf{y} \in \mathcal{S}^{\perp}$. By uniqueness of the split, $\mathbf{P}\mathbf{y} = \mathbf{P}_{\mathcal{S}}\mathbf{y}$.

$\square$

**Theorem 13.21 (Geometry of $\mathbf{A}^{+}$).** For every $m \times n$ matrix $\mathbf{A}$:

1. $\mathbf{A}\mathbf{A}^{+} = \mathbf{P}_{\mathcal{C}(\mathbf{A})}$, the orthogonal projector onto the column space of $\mathbf{A}$.
2. $\mathbf{A}^{+}\mathbf{A} = \mathbf{P}_{\mathcal{C}(\mathbf{A}')}$, the orthogonal projector onto the row space of $\mathbf{A}$.
3. $\mathbf{I}_n - \mathbf{A}^{+}\mathbf{A} = \mathbf{P}_{\mathcal{N}(\mathbf{A})}$.

*Proof.* (1) By conditions 1 and 3, $\mathbf{A}\mathbf{A}^{+}$ is idempotent (Theorem 13.13) and symmetric, and $\mathcal{C}(\mathbf{A}\mathbf{A}^{+}) = \mathcal{C}(\mathbf{A})$ by Theorem 13.13. Apply Lemma 13.20. (2) The matrix $\mathbf{A}^{+}\mathbf{A}$ is idempotent and symmetric by conditions 1 and 4. Being symmetric, its column space equals its row space, which is contained in $\mathcal{C}(\mathbf{A}')$ because $\mathbf{A}^{+}\mathbf{A} = (\mathbf{A}^{+}\mathbf{A})' = \mathbf{A}'(\mathbf{A}^{+})'$. Its rank is $\operatorname{rank}(\mathbf{A})$ by Theorem 13.13, and $\dim\mathcal{C}(\mathbf{A}') = \operatorname{rank}(\mathbf{A})$, so the two spaces are equal. Apply Lemma 13.20. (3) The matrix $\mathbf{I}_n - \mathbf{A}^{+}\mathbf{A}$ is symmetric and idempotent, and by Theorem 13.15 applied with the generalized inverse $\mathbf{A}^{+}$, its column space is $\mathcal{N}(\mathbf{A})$. Apply Lemma 13.20.

$\square$

So $\mathbf{A}\mathbf{A}^{+}\mathbf{b}$ is the point of the column space closest to $\mathbf{b}$, which is exactly what a generalized inverse alone could not promise. This gives the main result. We call a vector $\mathbf{x}$ a *least squares solution* of $\mathbf{A}\mathbf{x} = \mathbf{b}$ if it minimizes $\lVert\mathbf{b} - \mathbf{A}\mathbf{x}\rVert$ over all $\mathbf{x} \in \mathbb{R}^n$.

**Lemma 13.22 (Least squares solutions).** A vector $\mathbf{x}$ is a least squares solution of $\mathbf{A}\mathbf{x} = \mathbf{b}$ if and only if $\mathbf{A}\mathbf{x} = \mathbf{P}_{\mathcal{C}(\mathbf{A})}\mathbf{b}$, if and only if $\mathbf{x}$ solves the normal equations $\mathbf{A}'\mathbf{A}\mathbf{x} = \mathbf{A}'\mathbf{b}$.

*Proof.* The vectors $\mathbf{A}\mathbf{x}$ fill $\mathcal{C}(\mathbf{A})$, and the closest point of $\mathcal{C}(\mathbf{A})$ to $\mathbf{b}$ is $\mathbf{P}_{\mathcal{C}(\mathbf{A})}\mathbf{b}$ and no other point (Chapter 9). So $\mathbf{x}$ minimizes the distance exactly when $\mathbf{A}\mathbf{x} = \mathbf{P}_{\mathcal{C}(\mathbf{A})}\mathbf{b}$. If $\mathbf{A}\mathbf{x} = \mathbf{P}_{\mathcal{C}(\mathbf{A})}\mathbf{b}$, then $\mathbf{b} - \mathbf{A}\mathbf{x} \in \mathcal{C}(\mathbf{A})^{\perp} = \mathcal{N}(\mathbf{A}')$, so $\mathbf{A}'(\mathbf{b} - \mathbf{A}\mathbf{x}) = \mathbf{0}$. Conversely, if $\mathbf{A}'(\mathbf{b} - \mathbf{A}\mathbf{x}) = \mathbf{0}$, then $\mathbf{b} = \mathbf{A}\mathbf{x} + (\mathbf{b} - \mathbf{A}\mathbf{x})$ splits $\mathbf{b}$ into a piece in $\mathcal{C}(\mathbf{A})$ and a piece in $\mathcal{C}(\mathbf{A})^{\perp}$, and by uniqueness of the split $\mathbf{A}\mathbf{x} = \mathbf{P}_{\mathcal{C}(\mathbf{A})}\mathbf{b}$.

$\square$

**Theorem 13.23 (Minimum-norm least squares solution).** For every $m \times n$ matrix $\mathbf{A}$ and every $\mathbf{b} \in \mathbb{R}^m$, the vector $\mathbf{x}^{+} = \mathbf{A}^{+}\mathbf{b}$ is a least squares solution of $\mathbf{A}\mathbf{x} = \mathbf{b}$, and $\lVert\mathbf{x}^{+}\rVert < \lVert\mathbf{x}\rVert$ for every other least squares solution $\mathbf{x}$. If $\mathbf{A}\mathbf{x} = \mathbf{b}$ is consistent, then $\mathbf{x}^{+}$ is the solution of smallest norm.

*Proof.* By Theorem 13.21, $\mathbf{A}\mathbf{x}^{+} = \mathbf{A}\mathbf{A}^{+}\mathbf{b} = \mathbf{P}_{\mathcal{C}(\mathbf{A})}\mathbf{b}$, so $\mathbf{x}^{+}$ is a least squares solution by Lemma 13.22. By the same lemma, the least squares solutions are the solutions of $\mathbf{A}\mathbf{x} = \mathbf{P}_{\mathcal{C}(\mathbf{A})}\mathbf{b}$, and by Theorem 13.1 they are $\mathbf{x}^{+} + \mathbf{z}$ with $\mathbf{z} \in \mathcal{N}(\mathbf{A})$. Condition 2 gives $\mathbf{x}^{+} = \mathbf{A}^{+}\mathbf{A}\mathbf{A}^{+}\mathbf{b} = (\mathbf{A}^{+}\mathbf{A})(\mathbf{A}^{+}\mathbf{b})$, so $\mathbf{x}^{+} \in \mathcal{C}(\mathbf{A}^{+}\mathbf{A}) = \mathcal{C}(\mathbf{A}')$, which is orthogonal to $\mathcal{N}(\mathbf{A})$. (A vector $\mathbf{z}$ with $\mathbf{A}\mathbf{z} = \mathbf{0}$ is orthogonal to every row of $\mathbf{A}$, hence to every vector of the row space.) So $(\mathbf{x}^{+})'\mathbf{z} = 0$ and

$$
\lVert\mathbf{x}^{+} + \mathbf{z}\rVert^2 = \lVert\mathbf{x}^{+}\rVert^2 + 2(\mathbf{x}^{+})'\mathbf{z} + \lVert\mathbf{z}\rVert^2 = \lVert\mathbf{x}^{+}\rVert^2 + \lVert\mathbf{z}\rVert^2
$$

which exceeds $\lVert\mathbf{x}^{+}\rVert^2$ unless $\mathbf{z} = \mathbf{0}$. If the system is consistent, its solutions are exactly the least squares solutions with zero residual, so the last claim follows.

$\square$

This is the Pythagorean theorem of Chapter 1 at work: the solutions form $\mathbf{x}^{+}$ plus a null space vector at a right angle to it, as in Figure 13.2. The minimum-norm solution is the only solution that lies in the row space.

The formula of Theorem 13.18 simplifies in the common cases, and the four conditions give two rules of calculation.

**Theorem 13.24 (Special cases and rules).** Let $\mathbf{A}$ be an $m \times n$ matrix.

1. If $\mathbf{A}$ has full column rank, $\mathbf{A}^{+} = (\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'$.
2. If $\mathbf{A}$ has full row rank, $\mathbf{A}^{+} = \mathbf{A}'(\mathbf{A}\mathbf{A}')^{-1}$.
3. If $\mathbf{A}$ is invertible, $\mathbf{A}^{+} = \mathbf{A}^{-1}$. If $\mathbf{A}'\mathbf{A} = \mathbf{I}$, then $\mathbf{A}^{+} = \mathbf{A}'$.
4. If $\mathbf{A} = \mathbf{f}\mathbf{g}'$ has rank 1, with $\mathbf{f}\in\mathbb{R}^m$ and $\mathbf{g}\in\mathbb{R}^n$ nonzero, then $\mathbf{A}^{+} = \mathbf{g}\mathbf{f}'/\bigl((\mathbf{f}'\mathbf{f})(\mathbf{g}'\mathbf{g})\bigr)$.
5. $(\mathbf{A}^{+})^{+} = \mathbf{A}$ and $(\mathbf{A}')^{+} = (\mathbf{A}^{+})'$.

*Proof.* Items 1, 2, and 4 are the rank factorizations $\mathbf{A} = \mathbf{A}\,\mathbf{I}_n$, $\mathbf{A} = \mathbf{I}_m\mathbf{A}$, and $\mathbf{A} = \mathbf{f}\,\mathbf{g}'$ in the formula of Theorem 13.18. For the first, $\mathbf{F} = \mathbf{A}$ and $\mathbf{G} = \mathbf{I}_n$ give $\mathbf{I}(\mathbf{I})^{-1}(\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'$. Item 3 is the case where both 1 and 2 apply, and $\mathbf{A}'\mathbf{A} = \mathbf{I}$ in item 1 gives $\mathbf{A}^{+} = \mathbf{A}'$. For item 5, swapping the roles of $\mathbf{A}$ and $\mathbf{B} = \mathbf{A}^{+}$ swaps conditions 1 and 2 and swaps conditions 3 and 4. So $\mathbf{A}$ satisfies the four conditions for $\mathbf{B}$, and by uniqueness $\mathbf{A} = \mathbf{B}^{+}$. Transposing the four conditions for the pair $(\mathbf{A}, \mathbf{A}^{+})$ shows that $(\mathbf{A}^{+})'$ satisfies them for $\mathbf{A}'$, since $(\mathbf{A}'(\mathbf{A}^{+})'\mathbf{A}') = (\mathbf{A}\mathbf{A}^{+}\mathbf{A})'$ and $(\mathbf{A}'(\mathbf{A}^{+})')' = \mathbf{A}^{+}\mathbf{A}$, which is symmetric; the other two are similar. Uniqueness gives the claim.

$\square$

Item 1 is the formula for $\hat{\boldsymbol{\beta}}$ from Chapter 10 with $\mathbf{X}$ in place of $\mathbf{A}$, so for a design matrix of full column rank, the Moore-Penrose inverse delivers the usual least squares coefficients. Item 2 is the minimum-norm solution of an underdetermined system with independent rows. The Moore-Penrose inverse is the common extension of both.

### 13.5.3 The Redundant Predictor: Many Answers, One Natural Choice

We return to the opening question with a made-up class of nine students in three tutoring sections, with scores $(70, 74, 78)'$, $(60, 64, 68)'$, and $(84, 87, 90)'$. The design matrix has a column of ones and one indicator column for each section, so $\mathbf{X}$ is $9 \times 4$ with rank 3, since the three indicators add up to the column of ones. The coefficient vector $\boldsymbol{\theta} = (\mu, \alpha_1, \alpha_2, \alpha_3)'$ is an overall level and three section effects. The vector $\mathbf{z} = (1, -1, -1, -1)'$ is in the null space of $\mathbf{X}$: raising $\mu$ by 1 and lowering every effect by 1 changes no fitted value.

**Example 13.25 (The dummy-variable trap).** The section means are $74$, $64$, and $87$, and the fitted values of any least squares solution are those means, repeated three times each. The minimum-norm solution is $\mathbf{X}^{+}\mathbf{y}$, and it lies in the row space of $\mathbf{X}$, which is perpendicular to $\mathbf{z}$. The condition $\mathbf{z}'\boldsymbol{\theta} = 0$ reads $\mu = \alpha_1 + \alpha_2 + \alpha_3$. With the fitted values $\mu + \alpha_j = \bar{y}_j$ for the three sections, adding the three equations gives $\mu + (\alpha_1 + \alpha_2 + \alpha_3) = 2\mu = $ hmm

PLACEHOLDER
