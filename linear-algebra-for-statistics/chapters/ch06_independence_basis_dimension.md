# Chapter 6: Independence, Basis, and Dimension

A gradebook has a column for homework, a column for the exam, and a column for the total of the two. The third column carries no news: add up the first two and you have it. If you hand all three columns to a regression, the method cannot decide how to share credit among them, because many different sets of weights describe the same fitted values. This is the problem of redundant columns, and it is one of the most common ways a statistical computation goes wrong. A column that can be built from the others adds a column to the table and nothing to the information.

Chapter 5 gave us the language for what a set of columns can reach: the span, the column space, the null space. This chapter asks how much of a list is needed to reach it. The answer has three parts. Linear independence says that no vector in a list is redundant. A basis is a list that is independent and still reaches a whole subspace, so it is a minimal description of the subspace. Dimension is the length of a basis, and the main theorem of the chapter says that this length does not depend on which basis you pick. That makes dimension a number you can attach to a subspace, and it is the number that statisticians call the degrees of freedom of a model.

A basis also gives coordinates: every vector in the subspace becomes a short list of weights, one per basis vector. The same vector has different coordinates in different bases, and the last section studies how the two descriptions are related. This leads to similar matrices, which are the same transformation described in two coordinate systems.

> **Chapter at a Glance**
>
> - **Independence (§6.1):** A list is independent when only the zero weights give the zero vector. Four tests: the null space, the pivots, redundancy, and the Gram matrix $\mathbf{A}'\mathbf{A}$.
> - **Basis and coordinates (§6.2):** An independent list that spans a subspace gives every vector exactly one set of weights, written $[\mathbf{x}]_{\mathcal{B}}$.
> - **Dimension (§6.3):** Every basis of a subspace has the same number of vectors, so $\dim(\mathcal{S})$ is well defined.
> - **Change of basis (§6.4):** The same vector or transformation in two coordinate systems, and similar matrices $\mathbf{B} = \mathbf{S}^{-1}\mathbf{A}\mathbf{S}$.
> - **Lab (§6.5):** The four tests in code, what rounding does to them, and the figures.

What we use from earlier chapters, stated once here and again where it enters. From Chapter 2: the product $\mathbf{A}\mathbf{c}$ is the combination $c_1\mathbf{a}_{\ast 1} + \cdots + c_n\mathbf{a}_{\ast n}$ of the columns of $\mathbf{A}$, and the trace satisfies $\operatorname{tr}(\mathbf{A}\mathbf{B}) = \operatorname{tr}(\mathbf{B}\mathbf{A})$. From Chapter 3: row operations do not change the solutions of $\mathbf{A}\mathbf{x} = \mathbf{0}$, a column without a pivot corresponds to a free variable, and a square matrix is invertible exactly when $\mathbf{A}\mathbf{x} = \mathbf{0}$ has only the solution $\mathbf{x} = \mathbf{0}$. From Chapter 5: a subspace is a set of vectors closed under addition and scaling, $\operatorname{span}$, $\mathcal{C}(\mathbf{A})$, and $\mathcal{N}(\mathbf{A})$.

---

## 6.1 Linear Independence

Here is the gradebook, with made-up points for four students. Write $\mathbf{g}_1$ for the homework column, $\mathbf{g}_2$ for the exam column, and $\mathbf{g}_3 = \mathbf{g}_1 + \mathbf{g}_2$ for the total:

| Student | 1 | 2 | 3 | 4 |
| :--- | ---: | ---: | ---: | ---: |
| Homework $\mathbf{g}_1$ | 2 | 4 | 6 | 2 |
| Exam $\mathbf{g}_2$ | 3 | 7 | 8 | 5 |
| Total $\mathbf{g}_3$ | 5 | 11 | 14 | 7 |

The relation $\mathbf{g}_1 + \mathbf{g}_2 - \mathbf{g}_3 = \mathbf{0}$ holds. Every combination of the three columns collapses to a combination of the first two:

$$
c_1\mathbf{g}_1 + c_2\mathbf{g}_2 + c_3\mathbf{g}_3 = (c_1 + c_3)\,\mathbf{g}_1 + (c_2 + c_3)\,\mathbf{g}_2
$$

So the three columns reach no more than the first two do, and the weights are not pinned down. The combination $2\mathbf{g}_1 + 3\mathbf{g}_2 + \mathbf{g}_3$ and the combination $3\mathbf{g}_1 + 4\mathbf{g}_2 + 0\,\mathbf{g}_3$ are the same vector, $(18, 40, 50, 26)'$. We can always add a multiple of the relation without changing the result. A list with such a relation is the thing we want to name.

**Definition 6.1 (Linear independence).** The vectors $\mathbf{v}_1, \dots, \mathbf{v}_k$ in $\mathbb{R}^n$ are *linearly independent* if the only weights $c_1, \dots, c_k$ with
$$
c_1\mathbf{v}_1 + \cdots + c_k\mathbf{v}_k = \mathbf{0}
$$
are $c_1 = \cdots = c_k = 0$. Otherwise they are *linearly dependent*: some weights, not all zero, give the zero vector. Such weights are a *dependence relation*.

The zero weights always work, so independence says that nothing else does. The empty list is independent, and a single vector is independent exactly when it is not $\mathbf{0}$. A list that contains $\mathbf{0}$, or contains the same vector twice, is dependent: for the repeat, take weight $1$ on one copy and $-1$ on the other.

Figure 6.1 shows the idea in the plane. Two vectors in different directions are independent. Add a third vector and there is always a relation, because the third lies in the plane that the first two already fill.

![Figure 6.1. Left: $\mathbf{a} = (2, 1)'$ and $\mathbf{b} = (1, 3)'$ point in different directions, so they are independent. Right: a third vector $\mathbf{c} = (4, 7)'$ in the same plane is reached by walking one step along $\mathbf{a}$ and two along $\mathbf{b}$, so $\mathbf{a} + 2\mathbf{b} - \mathbf{c} = \mathbf{0}$ and the three are dependent.](../figures/ch06/fig_6_1_independence.png)

> **Recall.** Put the vectors into the columns of a matrix $\mathbf{A} = [\mathbf{v}_1 \ \cdots \ \mathbf{v}_k]$. Then $\mathbf{A}\mathbf{c} = c_1\mathbf{v}_1 + \cdots + c_k\mathbf{v}_k$, and the null space $\mathcal{N}(\mathbf{A})$ is the set of all $\mathbf{c}$ with $\mathbf{A}\mathbf{c} = \mathbf{0}$.

Because $\mathbf{A}\mathbf{c}$ is the combination of the columns with weights $\mathbf{c}$, the vectors are independent exactly when $\mathbf{A}\mathbf{c} = \mathbf{0}$ forces $\mathbf{c} = \mathbf{0}$. This turns a question about lists into a question about a matrix, and it gives several ways to answer it.

### 6.1.1 Four Tests

**Theorem 6.2 (Four tests for independence).** Let $\mathbf{A}$ be an $n \times k$ matrix with columns $\mathbf{a}_{\ast 1}, \dots, \mathbf{a}_{\ast k}$. The following statements are equivalent, and each says that the columns are linearly independent.

1. **Null space test.** $\mathcal{N}(\mathbf{A}) = \{\mathbf{0}\}$.
2. **Elimination test.** Forward elimination on $\mathbf{A}$ produces a pivot in every column.
3. **Redundancy test.** No column is a linear combination of the other columns.
4. **Gram test.** The $k \times k$ matrix $\mathbf{A}'\mathbf{A}$ is invertible.

*Proof.* The columns are independent exactly when $\mathbf{A}\mathbf{c} = \mathbf{0}$ forces $\mathbf{c} = \mathbf{0}$, which is test 1. We show that each other test is equivalent to test 1.

*Test 2.* Row operations do not change the solutions of $\mathbf{A}\mathbf{c} = \mathbf{0}$, so we may study $\mathbf{U}\mathbf{c} = \mathbf{0}$, where $\mathbf{U}$ is the echelon form from forward elimination. Suppose every column has a pivot. The last pivot row has its pivot in column $k$ and no entries to the right, so $c_k = 0$. The row above it gives $c_{k-1} = 0$, and back substitution up the rows gives $\mathbf{c} = \mathbf{0}$. Now suppose some column $j$ has no pivot. Then $c_j$ is a free variable. Set $c_j = 1$ and the other free variables to $0$, and solve for the pivot variables by back substitution. The result is a nonzero solution of $\mathbf{U}\mathbf{c} = \mathbf{0}$, so $\mathcal{N}(\mathbf{A}) \ne \{\mathbf{0}\}$.

*Test 3.* Suppose $\mathbf{A}\mathbf{c} = \mathbf{0}$ with some $c_j \ne 0$. Moving every other term to the right side and dividing by $c_j$ gives
$$
\mathbf{a}_{\ast j} = -\frac{1}{c_j}\sum_{i \ne j} c_i\,\mathbf{a}_{\ast i}
$$
so column $j$ is a combination of the others. Conversely, if $\mathbf{a}_{\ast j} = \sum_{i \ne j} d_i\,\mathbf{a}_{\ast i}$, then the weights $d_i$ on the other columns and $-1$ on column $j$ are not all zero and give $\mathbf{0}$. (When $k = 1$ the only combination of "the other columns" is the empty combination $\mathbf{0}$, and test 3 says $\mathbf{a}_{\ast 1} \ne \mathbf{0}$.)

*Test 4.* We show $\mathcal{N}(\mathbf{A}'\mathbf{A}) = \mathcal{N}(\mathbf{A})$. If $\mathbf{A}\mathbf{c} = \mathbf{0}$ then $\mathbf{A}'\mathbf{A}\mathbf{c} = \mathbf{0}$. If $\mathbf{A}'\mathbf{A}\mathbf{c} = \mathbf{0}$, multiply on the left by $\mathbf{c}'$:
$$
0 = \mathbf{c}'\mathbf{A}'\mathbf{A}\mathbf{c} = (\mathbf{A}\mathbf{c})'(\mathbf{A}\mathbf{c}) = \lVert\mathbf{A}\mathbf{c}\rVert^2
$$
and a vector of length zero is $\mathbf{0}$ (Chapter 1), so $\mathbf{A}\mathbf{c} = \mathbf{0}$. The two null spaces agree. Since $\mathbf{A}'\mathbf{A}$ is square, it is invertible exactly when its null space is $\{\mathbf{0}\}$ (Chapter 3), which is exactly when $\mathcal{N}(\mathbf{A}) = \{\mathbf{0}\}$.

$\square$

Each test has a use. The null space test is the definition. The elimination test is the one you run by hand. The redundancy test gives the meaning, since it says what a dependence costs you. The Gram test is the one that appears in statistics, because $\mathbf{X}'\mathbf{X}$ for a design matrix $\mathbf{X}$ is a Gram matrix: it can be inverted only when the columns of $\mathbf{X}$ are independent. Chapter 14 adds a fifth test for square matrices using the determinant.

**Example 6.3 (The gradebook, four ways).** Let $\mathbf{G} = [\mathbf{g}_1 \ \mathbf{g}_2 \ \mathbf{g}_3]$, the $4 \times 3$ matrix of the table.

*Null space.* $\mathbf{G}(1, 1, -1)' = \mathbf{g}_1 + \mathbf{g}_2 - \mathbf{g}_3 = \mathbf{0}$, so $\mathcal{N}(\mathbf{G})$ holds a nonzero vector and the columns are dependent.

*Elimination.* Subtract $2$ times row 1 from row 2, $3$ times row 1 from row 3, and row 1 from row 4:

$$
\begin{bmatrix} 2 & 3 & 5 \\ 4 & 7 & 11 \\ 6 & 8 & 14 \\ 2 & 5 & 7 \end{bmatrix}
\to
\begin{bmatrix} 2 & 3 & 5 \\ 0 & 1 & 1 \\ 0 & -1 & -1 \\ 0 & 2 & 2 \end{bmatrix}
\to
\begin{bmatrix} 2 & 3 & 5 \\ 0 & 1 & 1 \\ 0 & 0 & 0 \\ 0 & 0 & 0 \end{bmatrix}
$$

The second step adds row 2 to row 3 and subtracts twice row 2 from row 4. The pivots sit in columns 1 and 2, and column 3 has none. Column 3 is the free column, and the dependence it carries is the relation we found.

*Redundancy.* Column 3 equals column 1 plus column 2.

*Gram.* The matrix $\mathbf{G}'\mathbf{G}$ has the dot products of the columns as entries:

$$
\mathbf{G}'\mathbf{G} = \begin{bmatrix} 60 & 92 & 152 \\ 92 & 147 & 239 \\ 152 & 239 & 391 \end{bmatrix}
$$

Its third column is the sum of the first two, so $\mathbf{G}'\mathbf{G}(1, 1, -1)' = \mathbf{0}$ and it is not invertible. Drop the third column of $\mathbf{G}$, and the Gram matrix of $\mathbf{g}_1$ and $\mathbf{g}_2$ is $\begin{bmatrix} 60 & 92 \\ 92 & 147 \end{bmatrix}$. A $2 \times 2$ matrix with entries $a, b, c, d$ is invertible when $ad - bc \ne 0$, and here $60 \cdot 147 - 92^2 = 8820 - 8464 = 356$. So $\mathbf{g}_1$ and $\mathbf{g}_2$ are independent.

The code below repeats the elimination with a small routine. It is a compact version of the elimination of Chapter 3, written here so that the chapter stands alone. It returns the reduced row echelon form and the list of pivot columns, and it counts an entry as zero when it is smaller than a tolerance.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)


def rref(A, tol=1e-10):
    """Reduced row echelon form of A and the list of pivot columns."""
    R = A.astype(float).copy()
    m, n = R.shape
    pivots = []
    row = 0
    for col in range(n):
        if row == m:
            break
        k = row + np.argmax(np.abs(R[row:, col]))
        if abs(R[k, col]) < tol:
            continue
        R[[row, k]] = R[[k, row]]
        R[row] = R[row] / R[row, col]
        for i in range(m):
            if i != row:
                R[i] = R[i] - R[i, col] * R[row]
        pivots.append(col)
        row += 1
    return R, pivots


hw = np.array([2, 4, 6, 2])
exam = np.array([3, 7, 8, 5])
G = np.column_stack([hw, exam, hw + exam])
print(G @ np.array([1, 1, -1]))
print(2 * hw + 3 * exam + (hw + exam), 3 * hw + 4 * exam)

R, piv = rref(G)
print(R)
print("pivot columns:", piv)

print(G.T @ G)
H = G[:, :2]
print(H.T @ H, 60 * 147 - 92**2)
```

The pivot columns are columns 0 and 1 in `NumPy`'s numbering, which are $\mathbf{g}_1$ and $\mathbf{g}_2$.

### 6.1.2 More Vectors Than Entries

The elimination test has a consequence that the rest of the chapter uses repeatedly. A wide matrix cannot have independent columns.

**Lemma 6.4 (More unknowns than equations).** Let $\mathbf{A}$ be a $p \times q$ matrix with $q > p$. Then $\mathbf{A}\mathbf{c} = \mathbf{0}$ has a solution $\mathbf{c} \ne \mathbf{0}$. In particular, any $q > p$ vectors in $\mathbb{R}^p$ are linearly dependent.

*Proof.* Each pivot occupies its own row, so forward elimination on $\mathbf{A}$ finds at most $p$ pivots. There are $q > p$ columns, so some column has no pivot. By the elimination test, the columns of $\mathbf{A}$ are dependent, which means a nonzero $\mathbf{c}$ with $\mathbf{A}\mathbf{c} = \mathbf{0}$ exists. The second statement is the first with the vectors as the columns of $\mathbf{A}$.

$\square$

In the plane, this says that three vectors are always dependent (Figure 6.1, right), and in space, that four are.

Independence also holds automatically for vectors at right angles to each other, which links the new idea back to Chapter 1.

**Theorem 6.5 (Orthogonal vectors are independent).** If $\mathbf{q}_1, \dots, \mathbf{q}_k$ are nonzero vectors in $\mathbb{R}^n$ with $\mathbf{q}_i'\mathbf{q}_j = 0$ whenever $i \ne j$, then they are linearly independent.

*Proof.* Suppose $c_1\mathbf{q}_1 + \cdots + c_k\mathbf{q}_k = \mathbf{0}$. Take the dot product of both sides with $\mathbf{q}_j$. Every term with $i \ne j$ vanishes, and what is left is $c_j\,\mathbf{q}_j'\mathbf{q}_j = c_j\lVert\mathbf{q}_j\rVert^2 = 0$. Since $\mathbf{q}_j \ne \mathbf{0}$, its squared length is positive, so $c_j = 0$. This holds for each $j$.

$\square$

When the vectors are also unit vectors, the Gram matrix is the identity, which is the best case for the Gram test. Chapter 11 builds such lists on purpose.

### 6.1.3 Redundant Columns in Regression

The gradebook is a toy, but the same thing happens with real designs. Six subjects fall into three groups of two, and we code the groups with indicator columns: $\mathbf{d}_1$ has a 1 for each subject in group 1 and 0 elsewhere, and likewise $\mathbf{d}_2$ and $\mathbf{d}_3$. A regression with an intercept uses the ones vector $\mathbf{1}$ as well.

**Example 6.6 (The dummy-variable trap).** The design $[\mathbf{1} \ \mathbf{d}_1 \ \mathbf{d}_2 \ \mathbf{d}_3]$ has a dependence relation. Each subject belongs to exactly one group, so
$$
\mathbf{d}_1 + \mathbf{d}_2 + \mathbf{d}_3 = \mathbf{1}
$$
and the relation is $\mathbf{1} - \mathbf{d}_1 - \mathbf{d}_2 - \mathbf{d}_3 = \mathbf{0}$. The four columns are dependent, and any one of them can be removed without losing anything. Removing $\mathbf{d}_3$ leaves $[\mathbf{1} \ \mathbf{d}_1 \ \mathbf{d}_2]$, which is independent: the three columns have pivots in each position, as the code shows.

```python
group = np.array([1, 1, 2, 2, 3, 3])
ind = np.column_stack([(group == g).astype(int) for g in (1, 2, 3)])
X1 = np.column_stack([np.ones(6, dtype=int), ind])
print(X1)
print("pivots with all four columns:", rref(X1)[1])
print("pivots after dropping g3:", rref(X1[:, :3])[1])
```

With all four columns, the fourth has no pivot, so it is redundant. Chapter 10 returns to this design and shows what least squares does with it, and Chapter 13 shows how to choose one answer from the many.

---

## 6.2 Basis and Coordinates

Independence says a list has no waste. Spanning says it reaches everything we care about. A list that does both is the right size for describing a subspace.

**Definition 6.7 (Basis).** A *basis* of a subspace $\mathcal{S}$ of $\mathbb{R}^n$ is a list of vectors $\mathbf{b}_1, \dots, \mathbf{b}_k$ in $\mathcal{S}$ that is linearly independent and spans $\mathcal{S}$.

Some bases you know already.

- The standard basis $\mathbf{e}_1, \dots, \mathbf{e}_n$ is a basis of $\mathbb{R}^n$. The vector $\mathbf{x}$ is the combination $x_1\mathbf{e}_1 + \cdots + x_n\mathbf{e}_n$, and the only combination giving $\mathbf{0}$ has all weights zero.
- The columns of an invertible $n \times n$ matrix form a basis of $\mathbb{R}^n$. Independence is the null space test, since an invertible matrix has $\mathcal{N}(\mathbf{A}) = \{\mathbf{0}\}$. Spanning holds because $\mathbf{A}\mathbf{c} = \mathbf{x}$ has the solution $\mathbf{c} = \mathbf{A}^{-1}\mathbf{x}$ for every $\mathbf{x}$.
- The subspace $\{\mathbf{0}\}$ has the empty list as its basis.
- A nonzero vector is a basis of the line it spans, and two independent vectors are a basis of the plane they span.

A subspace has many bases. In the plane, $(1, 0)'$ and $(0, 1)'$ are a basis, and so are $(2, 1)'$ and $(1, 3)'$. What does not change, we will see, is how many vectors a basis has.

### 6.2.1 Unique Weights

The point of a basis is that every vector gets exactly one set of weights.

**Theorem 6.8 (Unique weights).** The vectors $\mathbf{b}_1, \dots, \mathbf{b}_k$ are independent if and only if every vector in their span can be written as a linear combination of them in exactly one way. In particular, if $\mathbf{b}_1, \dots, \mathbf{b}_k$ is a basis of $\mathcal{S}$, then every $\mathbf{x}$ in $\mathcal{S}$ has exactly one list of weights $c_1, \dots, c_k$ with $\mathbf{x} = c_1\mathbf{b}_1 + \cdots + c_k\mathbf{b}_k$.

*Proof.* Suppose the vectors are independent and $\mathbf{x} = \sum c_i\mathbf{b}_i = \sum d_i\mathbf{b}_i$. Subtracting, $\sum (c_i - d_i)\mathbf{b}_i = \mathbf{0}$, so $c_i = d_i$ for every $i$ by independence. Conversely, suppose representations are unique. The zero vector has the representation with all weights zero, and uniqueness says there is no other, which is independence. The last statement follows because a basis spans $\mathcal{S}$ and is independent.

$\square$

**Definition 6.9 (Coordinates).** Let $\mathcal{B} = (\mathbf{b}_1, \dots, \mathbf{b}_k)$ be a basis of $\mathcal{S}$, listed in a fixed order. The *coordinates* of $\mathbf{x}$ in $\mathcal{S}$ relative to $\mathcal{B}$ are the weights of Theorem 6.8, collected into a vector in $\mathbb{R}^k$:
$$
[\mathbf{x}]_{\mathcal{B}} = \begin{bmatrix} c_1 \\ \vdots \\ c_k \end{bmatrix}
\quad \text{where} \quad
\mathbf{x} = c_1\mathbf{b}_1 + \cdots + c_k\mathbf{b}_k
$$

Order matters: swapping two basis vectors swaps the two coordinates. If $\mathbf{A}$ is the $n \times k$ matrix whose columns are $\mathbf{b}_1, \dots, \mathbf{b}_k$, the definition says
$$
\mathbf{x} = \mathbf{A}\,[\mathbf{x}]_{\mathcal{B}}
$$
In words, the coordinate vector holds the instructions for building $\mathbf{x}$ out of the basis.

**Example 6.10 (Weights for a target in the plane).** In Chapter 1 we found that $(4, 7)' = \mathbf{a} + 2\mathbf{b}$ for $\mathbf{a} = (2, 1)'$ and $\mathbf{b} = (1, 3)'$. These two vectors are independent (Figure 6.1, left), so they are a basis of $\mathbb{R}^2$, and the coordinates of $\mathbf{x} = (4, 7)'$ relative to $\mathcal{B} = (\mathbf{a}, \mathbf{b})$ are $[\mathbf{x}]_{\mathcal{B}} = (1, 2)'$. In the standard basis the same vector has coordinates $(4, 7)'$. The numbers differ because the yardsticks differ. Section 6.4 compares the two descriptions.

How do we find coordinates when $\mathcal{S}$ is a proper subspace of $\mathbb{R}^n$ and $\mathbf{A}$ is not square? We solve $\mathbf{A}\mathbf{c} = \mathbf{x}$, which has exactly one solution when $\mathbf{x}$ is in $\mathcal{S}$. The Gram test gives a formula.

**Theorem 6.11 (Coordinates by the Gram matrix).** Let $\mathbf{A}$ be an $n \times k$ matrix with independent columns, let $\mathcal{B}$ be the basis of $\mathcal{S} = \mathcal{C}(\mathbf{A})$ formed by its columns, and let $\mathbf{x}$ be in $\mathcal{S}$. Then
$$
[\mathbf{x}]_{\mathcal{B}} = (\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'\mathbf{x}
$$

*Proof.* The matrix $\mathbf{A}'\mathbf{A}$ is invertible by the Gram test. Since $\mathbf{x}$ is in $\mathcal{S}$, we have $\mathbf{x} = \mathbf{A}\mathbf{c}$ for $\mathbf{c} = [\mathbf{x}]_{\mathcal{B}}$. Multiplying by $\mathbf{A}'$ gives $\mathbf{A}'\mathbf{x} = \mathbf{A}'\mathbf{A}\mathbf{c}$, and multiplying by $(\mathbf{A}'\mathbf{A})^{-1}$ gives $\mathbf{c}$.

$\square$

The formula is also what regression does. If $\mathbf{x}$ is not in $\mathcal{S}$, the right side still produces a vector of weights, namely the weights of the closest point in $\mathcal{S}$ to $\mathbf{x}$ (the orthogonal projection onto $\mathcal{S}$). That is least squares, and it is the subject of Chapters 9 and 10. For now we use the formula only for vectors that are in $\mathcal{S}$, and Section 6.5.2 warns why forming $\mathbf{A}'\mathbf{A}$ can lose numerical accuracy when columns are nearly dependent.

**Example 6.12.** Let $\mathbf{b}_1 = (1, 0, 1)'$ and $\mathbf{b}_2 = (0, 1, 1)'$, which span a plane in $\mathbb{R}^3$, and let $\mathbf{x} = (2, 3, 5)'$. Then
$$
\mathbf{A}'\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix},
\qquad
\mathbf{A}'\mathbf{x} = \begin{bmatrix} 7 \\ 8 \end{bmatrix},
\qquad
(\mathbf{A}'\mathbf{A})^{-1} = \frac{1}{3}\begin{bmatrix} 2 & -1 \\ -1 & 2 \end{bmatrix}
$$
so $[\mathbf{x}]_{\mathcal{B}} = \tfrac{1}{3}(14 - 8, \, -7 + 16)' = (2, 3)'$. Check: $2\mathbf{b}_1 + 3\mathbf{b}_2 = (2, 3, 5)'$.

Two more facts show that coordinates behave well. They respect linear combinations, and they carry independence from the subspace into $\mathbb{R}^k$.

**Theorem 6.13 (Coordinates are linear).** Let $\mathcal{B}$ be a basis of $\mathcal{S}$ with $k$ vectors. For $\mathbf{x}, \mathbf{y}$ in $\mathcal{S}$ and scalars $\alpha, \beta$,
$$
[\alpha\mathbf{x} + \beta\mathbf{y}]_{\mathcal{B}} = \alpha[\mathbf{x}]_{\mathcal{B}} + \beta[\mathbf{y}]_{\mathcal{B}}
$$
Moreover, vectors $\mathbf{y}_1, \dots, \mathbf{y}_m$ in $\mathcal{S}$ are independent if and only if the coordinate vectors $[\mathbf{y}_1]_{\mathcal{B}}, \dots, [\mathbf{y}_m]_{\mathcal{B}}$ in $\mathbb{R}^k$ are independent.

*Proof.* Let $\mathbf{A}$ hold the basis vectors as columns. Then $\mathbf{A}(\alpha[\mathbf{x}]_{\mathcal{B}} + \beta[\mathbf{y}]_{\mathcal{B}}) = \alpha\mathbf{x} + \beta\mathbf{y}$, so by uniqueness of weights the combination of coordinate vectors is the coordinate vector of $\alpha\mathbf{x} + \beta\mathbf{y}$. For the second claim, $\sum_j \gamma_j\mathbf{y}_j = \mathbf{A}\sum_j \gamma_j[\mathbf{y}_j]_{\mathcal{B}}$. Because the columns of $\mathbf{A}$ are independent, this is $\mathbf{0}$ exactly when $\sum_j \gamma_j[\mathbf{y}_j]_{\mathcal{B}} = \mathbf{0}$. So a relation among the $\mathbf{y}_j$ is the same thing as a relation among their coordinate vectors.

$\square$

Coordinates therefore turn any $k$-dimensional subspace into $\mathbb{R}^k$ without changing which combinations are possible. Questions about $\mathcal{S}$ can be asked about lists of $k$ numbers.

### 6.2.2 Finding a Basis From a Spanning List

How do we find a basis for the column space of a matrix? Eliminate, and keep the columns that carry pivots.

**Theorem 6.14 (Pivot columns are a basis of the column space).** Let $\mathbf{A}$ be an $m \times n$ matrix, and let $\operatorname{rref}(\mathbf{A})$ be its reduced row echelon form, with pivots in columns $j_1 < \cdots < j_r$ and entry $[\operatorname{rref}(\mathbf{A})]_{ij}$ in row $i$ and column $j$. Then the columns $j_1, \dots, j_r$ of $\mathbf{A}$ itself form a basis of $\mathcal{C}(\mathbf{A})$. Each other column $j$ is the combination $\mathbf{a}_{\ast j} = \sum_{i=1}^r [\operatorname{rref}(\mathbf{A})]_{ij}\,\mathbf{a}_{\ast j_i}$, whose weights are the entries of column $j$ of $\operatorname{rref}(\mathbf{A})$.

*Proof.* Row operations do not change the solutions of $\mathbf{A}\mathbf{w} = \mathbf{0}$, so $\mathbf{A}\mathbf{w} = \mathbf{0}$ if and only if $\operatorname{rref}(\mathbf{A})\mathbf{w} = \mathbf{0}$. Every relation among the columns of $\mathbf{A}$ is therefore a relation among the columns of $\operatorname{rref}(\mathbf{A})$, and the reverse holds too. In $\operatorname{rref}(\mathbf{A})$, the pivot columns are $\mathbf{e}_1, \dots, \mathbf{e}_r$, since each pivot is a $1$ with zeros above and below it. Any other column $j$ has zeros below row $r$, so it equals $\sum_{i=1}^r [\operatorname{rref}(\mathbf{A})]_{ij}\mathbf{e}_i$.

*Independent.* If $\sum_i c_i\,\mathbf{a}_{\ast j_i} = \mathbf{0}$, let $\mathbf{w}$ have $c_i$ in position $j_i$ and zeros elsewhere. Then $\mathbf{A}\mathbf{w} = \mathbf{0}$, so $\operatorname{rref}(\mathbf{A})\mathbf{w} = \sum_i c_i\mathbf{e}_i = \mathbf{0}$, and every $c_i = 0$.

*Spanning.* Fix a non-pivot column $j$, and let $\mathbf{w}$ have $-1$ in position $j$, $[\operatorname{rref}(\mathbf{A})]_{ij}$ in position $j_i$, and zeros elsewhere. Then $\operatorname{rref}(\mathbf{A})\mathbf{w} = -[\operatorname{rref}(\mathbf{A})]_{\ast j} + \sum_i [\operatorname{rref}(\mathbf{A})]_{ij}\mathbf{e}_i = \mathbf{0}$, so $\mathbf{A}\mathbf{w} = \mathbf{0}$, which says $\mathbf{a}_{\ast j} = \sum_i [\operatorname{rref}(\mathbf{A})]_{ij}\mathbf{a}_{\ast j_i}$. Every column of $\mathbf{A}$ is a combination of the pivot columns, so the pivot columns span $\mathcal{C}(\mathbf{A})$.

$\square$

The theorem uses the columns of $\mathbf{A}$, not the columns of $\operatorname{rref}(\mathbf{A})$. Elimination preserves the relations among columns but not the columns themselves, so the columns of $\operatorname{rref}(\mathbf{A})$ generally span a different space.

**Example 6.15 (The gradebook again).** For $\mathbf{G}$ the pivot columns are the first two, so $\mathbf{g}_1$ and $\mathbf{g}_2$ are a basis of $\mathcal{C}(\mathbf{G})$, a plane in $\mathbb{R}^4$. The redundant column has coordinates
$$
[\mathbf{g}_3]_{\mathcal{B}} = (1, 1)' \quad \text{in the basis } \mathcal{B} = (\mathbf{g}_1, \mathbf{g}_2)
$$
These are the entries of the reduced column $(1, 1, 0, 0)'$ in the output above. The vector $(18, 40, 50, 26)' = 2\mathbf{g}_1 + 3\mathbf{g}_2 + \mathbf{g}_3$ has coordinates $(3, 4)'$ in this basis, found by dropping the redundant column and adding its weights to the others: $(2 + 1, 3 + 1)$.

### 6.2.3 Coordinates in the Hidden-Ability Table

The covariance and principal components thread has four subject scores for each student, driven by two hidden abilities. Suppose the table has no noise at all. Let $\mathbf{q}$ (quantitative ability) and $\mathbf{v}$ (verbal ability) be two vectors of 200 simulated values, and let each subject column be a fixed combination of them:

$$
\begin{aligned}
\text{math} &= 0.9\,\mathbf{q} + 0.3\,\mathbf{v}, &\qquad \text{physics} &= 0.8\,\mathbf{q} + 0.2\,\mathbf{v}, \\
\text{reading} &= 0.2\,\mathbf{q} + 0.9\,\mathbf{v}, &\qquad \text{writing} &= 0.3\,\mathbf{q} + 0.8\,\mathbf{v}
\end{aligned}
$$

The four columns live in $\mathbb{R}^{200}$, but each is a combination of just two vectors. Relative to the basis $\mathcal{B} = (\mathbf{q}, \mathbf{v})$ of the space they span, the coordinates of each subject column are its loadings. In a real data set nobody hands us $\mathbf{q}$ and $\mathbf{v}$, and finding a good basis from the table alone is the work of Chapters 16 and 18. Here the truth is known, so we can check that Theorem 6.11 returns it.

```python
rng = np.random.default_rng(6)
n = 200
quant = rng.normal(size=n)
verbal = rng.normal(size=n)
Abil = np.column_stack([quant, verbal])
loadings = np.array([[0.9, 0.3], [0.8, 0.2], [0.2, 0.9], [0.3, 0.8]])
X = Abil @ loadings.T
print(X.shape)

coords = np.linalg.solve(Abil.T @ Abil, Abil.T @ X)
print(coords.T)
```

The printed rows are the four loading pairs, recovered to rounding error. The table has four columns but only two directions of information, a fact that Section 6.3 turns into a number.

---

## 6.3 Dimension

Is the number of vectors in a basis a property of the subspace, or of the basis? The plane has bases $\{\mathbf{e}_1, \mathbf{e}_2\}$ and $\{(2, 1)', (1, 3)'\}$, both of size 2. Could some third basis of the plane have three vectors, or one? The answer is no, and the proof rests on one comparison: an independent list can never be longer than a spanning list.

We need one small lemma first. It says that you can always keep adding vectors to an independent list until it spans.

**Lemma 6.16 (Extending an independent list).** If $\mathbf{v}_1, \dots, \mathbf{v}_j$ are independent and $\mathbf{v}$ is not in $\operatorname{span}\{\mathbf{v}_1, \dots, \mathbf{v}_j\}$, then $\mathbf{v}_1, \dots, \mathbf{v}_j, \mathbf{v}$ are independent.

*Proof.* Suppose $c_0\mathbf{v} + c_1\mathbf{v}_1 + \cdots + c_j\mathbf{v}_j = \mathbf{0}$. If $c_0 \ne 0$, then $\mathbf{v} = -\tfrac{1}{c_0}(c_1\mathbf{v}_1 + \cdots + c_j\mathbf{v}_j)$ lies in the span, contrary to the assumption. So $c_0 = 0$, and then $c_1\mathbf{v}_1 + \cdots + c_j\mathbf{v}_j = \mathbf{0}$ gives $c_1 = \cdots = c_j = 0$ by independence.

$\square$

### 6.3.1 The Exchange Theorem

**Theorem 6.17 (Independent lists are no longer than spanning lists).** Suppose $\mathbf{w}_1, \dots, \mathbf{w}_k$ span a subspace $\mathcal{S}$, and $\mathbf{v}_1, \dots, \mathbf{v}_m$ are independent vectors in $\mathcal{S}$. Then $m \le k$.

*Proof.* Each $\mathbf{v}_j$ is in $\mathcal{S}$, so it is a combination of the spanning vectors: $\mathbf{v}_j = t_{1j}\mathbf{w}_1 + \cdots + t_{kj}\mathbf{w}_k$ for some weights $t_{ij}$. Let $\mathbf{W}$ be the $n \times k$ matrix with columns $\mathbf{w}_i$, let $\mathbf{A}$ be the $n \times m$ matrix with columns $\mathbf{v}_j$, and let $\mathbf{T}$ be the $k \times m$ matrix of the weights $t_{ij}$. Column $j$ of $\mathbf{W}\mathbf{T}$ is $\mathbf{W}$ times column $j$ of $\mathbf{T}$, which is $\mathbf{v}_j$. So
$$
\mathbf{A} = \mathbf{W}\mathbf{T}
$$
Suppose $m > k$. Then $\mathbf{T}$ has more columns than rows, and by Lemma 6.4 there is a vector $\mathbf{c} \ne \mathbf{0}$ with $\mathbf{T}\mathbf{c} = \mathbf{0}$. Then $\mathbf{A}\mathbf{c} = \mathbf{W}\mathbf{T}\mathbf{c} = \mathbf{W}\mathbf{0} = \mathbf{0}$, a nonzero combination of the $\mathbf{v}_j$ giving $\mathbf{0}$. That contradicts independence. So $m \le k$.

$\square$

This is the exchange lemma of linear algebra in matrix form. The classical proof swaps the vectors $\mathbf{v}_1, \mathbf{v}_2, \dots$ into the spanning list one at a time, each time pushing out one $\mathbf{w}$, and the list never runs out of $\mathbf{w}$'s to push out unless $m \le k$. The matrix proof reaches the same inequality in one step, and it shows where the inequality comes from: a $k \times m$ system with $m > k$ has a free variable.

**Theorem 6.18 (Every basis has the same size).** If $\mathbf{b}_1, \dots, \mathbf{b}_k$ and $\mathbf{c}_1, \dots, \mathbf{c}_l$ are both bases of the same subspace $\mathcal{S}$, then $k = l$.

*Proof.* The $\mathbf{b}$'s are independent and the $\mathbf{c}$'s span $\mathcal{S}$, so $k \le l$ by Theorem 6.17. The $\mathbf{c}$'s are independent and the $\mathbf{b}$'s span $\mathcal{S}$, so $l \le k$. Hence $k = l$.

$\square$

**Definition 6.19 (Dimension).** The *dimension* of a subspace $\mathcal{S}$, written $\dim(\mathcal{S})$, is the number of vectors in any basis of $\mathcal{S}$. The dimension of $\{\mathbf{0}\}$ is $0$.

So $\mathbb{R}^n$ has dimension $n$ (the standard basis), a line through the origin has dimension 1, and a plane through the origin has dimension 2. The well-definedness is exactly Theorem 6.18. We still owe an existence statement: does every subspace have a basis at all?

**Theorem 6.20 (Existence of bases).** Every subspace $\mathcal{S}$ of $\mathbb{R}^n$ has a basis, and $\dim(\mathcal{S}) \le n$. Moreover, every independent list in $\mathcal{S}$ can be extended to a basis of $\mathcal{S}$.

*Proof.* Start with any independent list in $\mathcal{S}$ (the empty list, if you have nothing else). If it spans $\mathcal{S}$, it is a basis. If not, some $\mathbf{v}$ in $\mathcal{S}$ is outside its span, and adding $\mathbf{v}$ gives a longer independent list (Lemma 6.16). Repeat. An independent list in $\mathbb{R}^n$ has at most $n$ vectors (Lemma 6.4), so the process stops after at most $n$ steps, and it stops only when the list spans $\mathcal{S}$. The final list is a basis with at most $n$ vectors.

$\square$

### 6.3.2 What a Known Dimension Buys

Once $\dim(\mathcal{S}) = k$ is known, the number $k$ is a test.

**Theorem 6.21 (Working with a known dimension).** Let $\dim(\mathcal{S}) = k$.

1. Any independent list in $\mathcal{S}$ has at most $k$ vectors.
2. Any list that spans $\mathcal{S}$ has at least $k$ vectors.
3. Any $k$ independent vectors in $\mathcal{S}$ form a basis of $\mathcal{S}$.
4. Any $k$ vectors that span $\mathcal{S}$ form a basis of $\mathcal{S}$.

*Proof.* Parts 1 and 2 are Theorem 6.17 applied with a basis of $\mathcal{S}$ as the spanning list, and as the independent list. For part 3, extend the $k$ independent vectors to a basis (Theorem 6.20). A basis has $k$ vectors (Theorem 6.18), so nothing was added, and the $k$ vectors already span. For part 4, suppose the $k$ spanning vectors were dependent. By the redundancy test, one of them is a combination of the others, and removing it leaves $k - 1$ vectors with the same span, contradicting part 2. So they are independent.

$\square$

Part 3 and part 4 save work. To check that $n$ vectors form a basis of $\mathbb{R}^n$, check only independence, or only spanning, and the other half comes free. Exercise 6.13 turns this into the statement that a square matrix has independent columns exactly when it is invertible.

**Example 6.22 (Four columns, two directions).** In the noise-free ability table of Section 6.2.3, the four subject columns are all combinations of $\mathbf{q}$ and $\mathbf{v}$, so they lie in $\operatorname{span}\{\mathbf{q}, \mathbf{v}\}$. Theorem 6.17 says that no independent list inside that span has more than 2 vectors. So the four columns have at most two independent among them, whatever the loadings are. Elimination finds exactly two pivots:

```python
Rx, pivx = rref(X)
print("pivot columns of the 200 x 4 table:", pivx)
print("library check:", np.linalg.matrix_rank(X))
```

The pivot columns are math and physics, so those two columns are a basis of the space spanned by all four, and $\dim(\mathcal{C}(\mathbf{X})) = 2$. The function `np.linalg.matrix_rank` returns 2 as well. Chapter 7 names this number the rank and explains how the library finds it. If the table had noise in every entry, the four columns would be independent and the dimension would be 4, but two of the four directions would be small, and Chapters 16 and 18 show how to see that.

**Example 6.23 (Centered vectors and the divisor $n - 1$).** Let $\mathcal{Z}$ be the set of vectors in $\mathbb{R}^n$ whose entries sum to zero. It is a subspace (a sum of two such vectors, and a scalar multiple of one, still sum to zero), and every centered vector lies in it by Chapter 1. We claim that $\dim(\mathcal{Z}) = n - 1$. The $n - 1$ vectors
$$
\mathbf{e}_1 - \mathbf{e}_n,\ \mathbf{e}_2 - \mathbf{e}_n,\ \dots,\ \mathbf{e}_{n-1} - \mathbf{e}_n
$$
are in $\mathcal{Z}$. They are independent: a combination $\sum_{i<n} c_i(\mathbf{e}_i - \mathbf{e}_n)$ has $i$th entry $c_i$ for $i < n$, so it is $\mathbf{0}$ only if every $c_i = 0$. They span $\mathcal{Z}$: for $\mathbf{z}$ in $\mathcal{Z}$ the last entry is $z_n = -(z_1 + \cdots + z_{n-1})$, so
$$
\sum_{i<n} z_i(\mathbf{e}_i - \mathbf{e}_n) = (z_1, \dots, z_{n-1}, -(z_1 + \cdots + z_{n-1}))' = \mathbf{z}
$$
The same equation shows that the coordinates of $\mathbf{z}$ in this basis are its first $n - 1$ entries.

This is the geometry behind the divisor in the sample variance. A centered column has $n$ entries, but they must sum to zero, so only $n - 1$ of them are free. Statisticians call the number $n - 1$ the degrees of freedom of the deviations, and here it is a dimension. A consequence: any $n$ centered vectors in $\mathbb{R}^n$ lie in a space of dimension $n - 1$, so they are dependent (Theorem 6.17).

```python
y = np.array([60.0, 55.0, 72.0, 66.0, 87.0])
yc = y - y.mean()
print(yc)

E = np.eye(5)
Zbasis = np.column_stack([E[:, i] - E[:, 4] for i in range(4)])
print(Zbasis.sum(axis=0), rref(Zbasis)[1])
print(np.linalg.solve(Zbasis.T @ Zbasis, Zbasis.T @ yc))
```

The coordinates of the centered scores, found with Theorem 6.11, are the first four entries of $\mathbf{y}_c$, and the fifth entry is forced.

---

## 6.4 Change of Basis and Similar Matrices

The same arrow in the plane can be described by different numbers, depending on which yardsticks we hold up against it. Figure 6.2 shows one vector, $\mathbf{x} = (4, 7)'$, against three coordinate systems: the standard one, the basis $\mathcal{B}_1 = ((2, 1)', (1, 3)')$ of Example 6.10, and the basis $\mathcal{B}_2 = ((1, 1)', (1, -1)')$. The arrow does not move. Only its description changes: $(4, 7)'$ in the first, $(1, 2)'$ in the second, and $(5.5, -1.5)'$ in the third.

![Figure 6.2. The same vector $\mathbf{x} = (4, 7)'$ in three coordinate systems. In each panel the black arrow is the same, and the blue and orange solid arrows are that panel's basis vectors. The grid lines are parallel to the basis vectors, and the dashed path reaches $\mathbf{x}$ by walking along the first basis vector and then along the second. Left: standard coordinates $(4, 7)'$. Middle: coordinates $(1, 2)'$ relative to $((2, 1)', (1, 3)')$. Right: coordinates $(5.5, -1.5)'$ relative to $((1, 1)', (1, -1)')$.](../figures/ch06/fig_6_2_coordinates.png)

### 6.4.1 Moving Between Coordinate Systems

Let $\mathcal{B} = (\mathbf{b}_1, \dots, \mathbf{b}_n)$ be a basis of all of $\mathbb{R}^n$, and put the basis vectors into the columns of a square matrix $\mathbf{S} = [\mathbf{b}_1 \ \cdots \ \mathbf{b}_n]$. A basis of $\mathbb{R}^n$ has $n$ vectors (Theorem 6.18, since the standard basis has $n$), so $\mathbf{S}$ is square. Its columns are independent, so $\mathcal{N}(\mathbf{S}) = \{\mathbf{0}\}$ and $\mathbf{S}$ is invertible (Chapter 3). Conversely, the columns of any invertible matrix are a basis (Section 6.2).

> **Recall.** An $n \times n$ matrix with independent columns is invertible, and $(\mathbf{A}\mathbf{B})^{-1} = \mathbf{B}^{-1}\mathbf{A}^{-1}$ when both factors are invertible. For a $2 \times 2$ matrix, $\begin{bmatrix} a & b \\ c & d \end{bmatrix}^{-1} = \frac{1}{ad - bc}\begin{bmatrix} d & -b \\ -c & a \end{bmatrix}$.

The relation $\mathbf{x} = \mathbf{S}[\mathbf{x}]_{\mathcal{B}}$ of Section 6.2 now has a square invertible matrix in it, so we can solve for the coordinates.

**Theorem 6.24 (Change of coordinates).** Let $\mathcal{B}$ be a basis of $\mathbb{R}^n$ with basis matrix $\mathbf{S}$. Then
$$
\mathbf{x} = \mathbf{S}\,[\mathbf{x}]_{\mathcal{B}}
\qquad \text{and} \qquad
[\mathbf{x}]_{\mathcal{B}} = \mathbf{S}^{-1}\mathbf{x}
$$
If $\mathcal{B}_1$ and $\mathcal{B}_2$ are two bases of $\mathbb{R}^n$ with basis matrices $\mathbf{S}_1$ and $\mathbf{S}_2$, then
$$
[\mathbf{x}]_{\mathcal{B}_2} = \mathbf{S}_{1 \to 2}\,[\mathbf{x}]_{\mathcal{B}_1}, \qquad \mathbf{S}_{1 \to 2} = \mathbf{S}_2^{-1}\mathbf{S}_1
$$
and $\mathbf{S}_{1 \to 2}$ is invertible with $\mathbf{S}_{1 \to 2}^{-1} = \mathbf{S}_1^{-1}\mathbf{S}_2$.

*Proof.* The first equation is the definition of coordinates, and the second follows by multiplying by $\mathbf{S}^{-1}$. For the third, $[\mathbf{x}]_{\mathcal{B}_2} = \mathbf{S}_2^{-1}\mathbf{x} = \mathbf{S}_2^{-1}\mathbf{S}_1[\mathbf{x}]_{\mathcal{B}_1}$. The inverse of $\mathbf{S}_{1 \to 2}$ is $\mathbf{S}_1^{-1}\mathbf{S}_2$ because $\mathbf{S}_2^{-1}\mathbf{S}_1\mathbf{S}_1^{-1}\mathbf{S}_2 = \mathbf{I}$.

$\square$

The matrix $\mathbf{S}_{1 \to 2}$ is the change-of-basis matrix from $\mathcal{B}_1$ to $\mathcal{B}_2$, and $\mathbf{S}_1$ and $\mathbf{S}_2$ are basis matrices in the sense of $\mathbf{S}$. The arrow is only a reminder of the direction, and the name is local to this section and its exercises.

**Example 6.25 (The three descriptions of $(4, 7)'$).** With $\mathbf{S}_1 = \begin{bmatrix} 2 & 1 \\ 1 & 3 \end{bmatrix}$ we have $\mathbf{S}_1^{-1} = \frac{1}{5}\begin{bmatrix} 3 & -1 \\ -1 & 2 \end{bmatrix}$, and
$$
[\mathbf{x}]_{\mathcal{B}_1} = \tfrac{1}{5}\begin{bmatrix} 3 & -1 \\ -1 & 2 \end{bmatrix}\begin{bmatrix} 4 \\ 7 \end{bmatrix} = \tfrac{1}{5}\begin{bmatrix} 5 \\ 10 \end{bmatrix} = \begin{bmatrix} 1 \\ 2 \end{bmatrix}
$$
With $\mathbf{S}_2 = \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}$ we have $\mathbf{S}_2^{-1} = \frac{1}{2}\begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}$, and $[\mathbf{x}]_{\mathcal{B}_2} = \tfrac{1}{2}(4 + 7, \, 4 - 7)' = (5.5, -1.5)'$. The change-of-basis matrix from $\mathcal{B}_1$ to $\mathcal{B}_2$ is
$$
\mathbf{S}_{1 \to 2} = \mathbf{S}_2^{-1}\mathbf{S}_1 = \frac{1}{2}\begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}\begin{bmatrix} 2 & 1 \\ 1 & 3 \end{bmatrix} = \frac{1}{2}\begin{bmatrix} 3 & 4 \\ 1 & -2 \end{bmatrix}
$$
and $\mathbf{S}_{1 \to 2}(1, 2)' = \tfrac{1}{2}(3 + 8, \, 1 - 4)' = (5.5, -1.5)'$, as it should be.

```python
x = np.array([4.0, 7.0])
S1 = np.array([[2.0, 1.0], [1.0, 3.0]])
S2 = np.array([[1.0, 1.0], [1.0, -1.0]])
c1 = np.linalg.solve(S1, x)
c2 = np.linalg.solve(S2, x)
P = np.linalg.solve(S2, S1)
print(c1, c2)
print(P, P @ c1)
```

We solve the systems with `np.linalg.solve` and do not form the inverses, as the style of the book prescribes. The matrix `P` printed is $\mathbf{S}_2^{-1}\mathbf{S}_1$.

**The statistics link: new predictors from old.** A regression analyst often replaces predictors by combinations of them: hours in minutes, the sum and difference of two scores, a column centered at its mean. If $\mathbf{X}$ is $n \times p$ with independent columns and $\mathbf{T}$ is an invertible $p \times p$ matrix, then $\tilde{\mathbf{X}} = \mathbf{X}\mathbf{T}$ is another basis of the same space $\mathcal{C}(\mathbf{X})$ (Exercise 6.12), and any vector $\mathbf{y} = \mathbf{X}\mathbf{c} = \tilde{\mathbf{X}}(\mathbf{T}^{-1}\mathbf{c})$ has its coordinates transformed by $\mathbf{T}^{-1}$ (Exercise 6.18). Chapter 10 shows that least squares fits depend only on this space, so the fitted values are unchanged, and only the coordinates, the regression coefficients, are relabeled. A small case: for the hours vector $\mathbf{x} = (2, 3, 5, 6, 9)'$ of the five students, with mean $5$ and centered version $\mathbf{x}_c = \mathbf{x} - 5\cdot\mathbf{1}$, we have
$$
[\mathbf{1} \ \ \mathbf{x}_c] = [\mathbf{1} \ \ \mathbf{x}]\begin{bmatrix} 1 & -5 \\ 0 & 1 \end{bmatrix}
$$
The matrix on the right is invertible, so $(\mathbf{1}, \mathbf{x}_c)$ is a basis of the same plane as $(\mathbf{1}, \mathbf{x})$. The vector $\mathbf{x}$ itself has coordinates $(0, 1)'$ in the first basis and $(5, 1)'$ in the new one, since $\mathbf{x} = 5\cdot\mathbf{1} + 1\cdot\mathbf{x}_c$. The vector is the same, and the coordinates changed because the second basis vector was shifted by the mean.

### 6.4.2 The Matrix of a Transformation in a New Basis

A square matrix $\mathbf{A}$ turns vectors into vectors: $\mathbf{y} = \mathbf{A}\mathbf{x}$. Both $\mathbf{x}$ and $\mathbf{y}$ are described in standard coordinates. What does the same action look like if we describe both in the basis $\mathcal{B}$?

**Theorem 6.26 (The matrix in a new basis).** Let $\mathbf{A}$ be $n \times n$, let $\mathcal{B}$ be a basis of $\mathbb{R}^n$ with basis matrix $\mathbf{S}$, and put $\mathbf{B} = \mathbf{S}^{-1}\mathbf{A}\mathbf{S}$. If $\mathbf{y} = \mathbf{A}\mathbf{x}$, then
$$
[\mathbf{y}]_{\mathcal{B}} = \mathbf{B}\,[\mathbf{x}]_{\mathcal{B}}
$$

*Proof.* By Theorem 6.24,
$$
[\mathbf{y}]_{\mathcal{B}} = \mathbf{S}^{-1}\mathbf{y} = \mathbf{S}^{-1}\mathbf{A}\mathbf{x} = \mathbf{S}^{-1}\mathbf{A}\mathbf{S}\,\mathbf{S}^{-1}\mathbf{x} = \mathbf{B}\,[\mathbf{x}]_{\mathcal{B}}
$$

$\square$

The matrix $\mathbf{B}$ does to coordinates what $\mathbf{A}$ does to vectors. Read the product $\mathbf{S}^{-1}\mathbf{A}\mathbf{S}$ from the right: $\mathbf{S}$ turns $\mathcal{B}$-coordinates into standard coordinates, $\mathbf{A}$ acts, and $\mathbf{S}^{-1}$ turns the answer back into $\mathcal{B}$-coordinates.

**Definition 6.27 (Similar matrices).** Two $n \times n$ matrices $\mathbf{A}$ and $\mathbf{B}$ are *similar* if $\mathbf{B} = \mathbf{S}^{-1}\mathbf{A}\mathbf{S}$ for some invertible matrix $\mathbf{S}$.

Similar matrices are one transformation seen in two coordinate systems.

**Example 6.28 (A matrix that becomes diagonal).** Let $\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$, and take $\mathcal{B}_2 = ((1, 1)', (1, -1)')$ with $\mathbf{S} = \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}$. Then
$$
\mathbf{A}\mathbf{S} = \begin{bmatrix} 3 & 1 \\ 3 & -1 \end{bmatrix},
\qquad
\mathbf{S}^{-1}\mathbf{A}\mathbf{S} = \frac{1}{2}\begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}\begin{bmatrix} 3 & 1 \\ 3 & -1 \end{bmatrix} = \frac{1}{2}\begin{bmatrix} 6 & 0 \\ 0 & 2 \end{bmatrix} = \begin{bmatrix} 3 & 0 \\ 0 & 1 \end{bmatrix}
$$
In the new basis the transformation is a diagonal matrix: it multiplies the first coordinate by 3 and leaves the second alone. The reason is visible in the columns of $\mathbf{A}\mathbf{S}$: $\mathbf{A}(1, 1)' = 3\,(1, 1)'$ and $\mathbf{A}(1, -1)' = 1\cdot(1, -1)'$, so $\mathbf{A}$ only stretches each basis vector. For a check, take $\mathbf{x} = (5, 3)'$, so $\mathbf{A}\mathbf{x} = (13, 11)'$. In the new basis, $[\mathbf{x}]_{\mathcal{B}_2} = (4, 1)'$ and $[\mathbf{A}\mathbf{x}]_{\mathcal{B}_2} = (12, 1)' = \mathbf{B}(4, 1)'$ with $\mathbf{B} = \operatorname{diag}(3, 1)$.

If $\mathbf{A}$ were the covariance table of two scores that rise and fall together, the directions $(1, 1)'$ and $(1, -1)'$ would be the "sum" and "difference" of the two scores. Finding a basis that makes a matrix diagonal is the idea behind eigenvectors (Chapter 15), and for symmetric matrices it is the idea behind principal components (Chapter 16). A basis for which $\mathbf{S}^{-1}\mathbf{A}\mathbf{S}$ is diagonal will not always exist, and Chapter 19 handles what happens then.

### 6.4.3 What Similar Matrices Share

A description of a transformation in different coordinates changes the entries of the matrix and keeps what is intrinsic to the transformation.

**Theorem 6.29 (Properties shared by similar matrices).** Let $\mathbf{B} = \mathbf{S}^{-1}\mathbf{A}\mathbf{S}$ with $\mathbf{S}$ invertible.

1. $\mathbf{B}^k = \mathbf{S}^{-1}\mathbf{A}^k\mathbf{S}$ for every $k \ge 1$.
2. $\operatorname{tr}(\mathbf{B}) = \operatorname{tr}(\mathbf{A})$.
3. $\mathbf{B}$ is invertible if and only if $\mathbf{A}$ is.
4. $\dim(\mathcal{N}(\mathbf{B})) = \dim(\mathcal{N}(\mathbf{A}))$.

*Proof.* (1) Write the product out; the inner factors cancel:
$$
\mathbf{B}^k = (\mathbf{S}^{-1}\mathbf{A}\mathbf{S})(\mathbf{S}^{-1}\mathbf{A}\mathbf{S})\cdots(\mathbf{S}^{-1}\mathbf{A}\mathbf{S}) = \mathbf{S}^{-1}\mathbf{A}(\mathbf{S}\mathbf{S}^{-1})\mathbf{A}(\mathbf{S}\mathbf{S}^{-1})\cdots\mathbf{A}\mathbf{S} = \mathbf{S}^{-1}\mathbf{A}^k\mathbf{S}
$$
(2) By the cyclic property of the trace, $\operatorname{tr}(\mathbf{S}^{-1}(\mathbf{A}\mathbf{S})) = \operatorname{tr}((\mathbf{A}\mathbf{S})\mathbf{S}^{-1}) = \operatorname{tr}(\mathbf{A})$.

(3) If $\mathbf{A}$ is invertible, $\mathbf{B}$ is a product of three invertible matrices, with inverse $\mathbf{S}^{-1}\mathbf{A}^{-1}\mathbf{S}$. The converse follows because $\mathbf{A} = \mathbf{S}\mathbf{B}\mathbf{S}^{-1}$ is also a similarity.

(4) A vector $\mathbf{x}$ is in $\mathcal{N}(\mathbf{B})$ exactly when $\mathbf{S}^{-1}\mathbf{A}\mathbf{S}\mathbf{x} = \mathbf{0}$, which (multiplying by $\mathbf{S}$) holds exactly when $\mathbf{A}(\mathbf{S}\mathbf{x}) = \mathbf{0}$. So $\mathbf{x} \in \mathcal{N}(\mathbf{B})$ if and only if $\mathbf{S}\mathbf{x} \in \mathcal{N}(\mathbf{A})$. Let $\mathbf{x}_1, \dots, \mathbf{x}_d$ be a basis of $\mathcal{N}(\mathbf{B})$. The vectors $\mathbf{S}\mathbf{x}_i$ lie in $\mathcal{N}(\mathbf{A})$. They are independent: $\sum c_i\mathbf{S}\mathbf{x}_i = \mathbf{S}\sum c_i\mathbf{x}_i = \mathbf{0}$ gives $\sum c_i\mathbf{x}_i = \mathbf{0}$ because $\mathbf{S}$ is invertible, and then every $c_i = 0$. They span: if $\mathbf{z}$ is in $\mathcal{N}(\mathbf{A})$, then $\mathbf{S}^{-1}\mathbf{z}$ is in $\mathcal{N}(\mathbf{B})$, so $\mathbf{S}^{-1}\mathbf{z} = \sum c_i\mathbf{x}_i$ and $\mathbf{z} = \sum c_i\mathbf{S}\mathbf{x}_i$. So $\mathbf{S}\mathbf{x}_1, \dots, \mathbf{S}\mathbf{x}_d$ is a basis of $\mathcal{N}(\mathbf{A})$, and both null spaces have dimension $d$.

$\square$

Part 1 is why similarity matters computationally: to raise $\mathbf{A}$ to a high power, find a basis in which $\mathbf{B}$ is diagonal, raise the diagonal entries to the power, and change back. Chapter 15 does this for Fibonacci numbers and a weather chain. Chapter 15 also shows that similar matrices share their eigenvalues and Chapter 14 shows that they share their determinant. The properties listed here do not determine similarity, as Exercise 6.20 shows.

```python
A = np.array([[2.0, 1.0], [1.0, 2.0]])
B = np.linalg.solve(S2, A @ S2)
print(B)
print(np.trace(A), np.trace(B))

xx = np.array([5.0, 3.0])
print(A @ xx, np.linalg.solve(S2, A @ xx), B @ np.linalg.solve(S2, xx))

A5 = np.linalg.matrix_power(A, 5)
B5 = np.linalg.matrix_power(B, 5)
print(A5)
print(S2 @ B5 @ np.linalg.inv(S2))
```

The last line uses an explicit inverse because the inverse itself is the point: it shows that $\mathbf{A}^5 = \mathbf{S}\mathbf{B}^5\mathbf{S}^{-1}$, with $\mathbf{B}^5 = \operatorname{diag}(243, 1)$.

---

## 6.5 Python Lab

This lab has three parts: the four tests for independence as one function, a look at what rounding does to them, and the code for the two figures.

### 6.5.1 Four Tests in Code

The function `null_basis` collects one solution of $\mathbf{A}\mathbf{c} = \mathbf{0}$ for each free column of the reduced echelon form. Each free column $j$ gives the vector with $1$ in position $j$, the negatives of the entries of column $j$ of $\operatorname{rref}(\mathbf{A})$ in the pivot positions, and zeros elsewhere. This is the construction in the proof of Theorem 6.14. The function `four_tests` then answers the question of Theorem 6.2 in four independent ways. It uses `np.linalg.lstsq` for the redundancy test: if a column is a combination of the others, the least squares fit of the column on the others has residual zero.

```python
def null_basis(A, tol=1e-10):
    """Special solutions of Ac = 0, one per free column, as columns."""
    R, piv = rref(A, tol)
    free = [j for j in range(A.shape[1]) if j not in piv]
    N = np.zeros((A.shape[1], len(free)))
    for col, j in enumerate(free):
        N[j, col] = 1.0
        for i, p in enumerate(piv):
            N[p, col] = -R[i, j]
    return N


def four_tests(A, tol=1e-10):
    """Independence of the columns of A by the four tests of Theorem 6.2."""
    k = A.shape[1]
    N = null_basis(A, tol)
    t1 = N.shape[1] == 0 and np.allclose(A @ N, 0)
    t2 = len(rref(A, tol)[1]) == k
    t3 = True
    for j in range(k):
        rest = np.delete(A, j, axis=1)
        if rest.shape[1] == 0:
            t3 = t3 and np.linalg.norm(A[:, j]) > tol
            continue
        c = np.linalg.lstsq(rest, A[:, j], rcond=None)[0]
        if np.linalg.norm(rest @ c - A[:, j]) < tol:
            t3 = False
    t4 = len(rref(A.T @ A, tol)[1]) == k
    return t1, t2, t3, t4


print(null_basis(G).T)
print(four_tests(G), four_tests(G[:, :2]))
```

The null space of the gradebook matrix has the single basis vector $(-1, -1, 1)'$, which is the relation we found, with the opposite sign. All four tests say "dependent" for $\mathbf{G}$ and "independent" for the pair $(\mathbf{g}_1, \mathbf{g}_2)$. To see them agree more widely, build 500 random matrices, half of them with a column that is a combination of the others.

```python
rng = np.random.default_rng(21)
agree = 0
dependent = 0
for trial in range(500):
    n = int(rng.integers(3, 7))
    k = int(rng.integers(2, n + 1))
    A = rng.normal(size=(n, k))
    if trial % 2 == 0:
        A[:, -1] = A[:, :-1] @ rng.normal(size=k - 1)
    answers = four_tests(A)
    agree += len(set(answers)) == 1
    dependent += not answers[0]
print(agree, dependent)
```

All 500 trials agree, and 250 of them are dependent, as built.

### 6.5.2 Independence Is Exact, Computation Is Not

The theorems of this chapter are exact: a list is independent or it is not. A computer works with rounded numbers, and a list that is independent on paper can look dependent after rounding. Take the gradebook and perturb the total column by a small amount $\varepsilon$ in the direction $(1, -1, 1, -1)'$. For every $\varepsilon \ne 0$ the three columns are independent, since the perturbed total is no longer $\mathbf{g}_1 + \mathbf{g}_2$ (it differs from it by a vector outside $\operatorname{span}\{\mathbf{g}_1, \mathbf{g}_2\}$). The library routine and the Gram test disagree about how small $\varepsilon$ can be before the dependence is invisible.

```python
z = np.array([1.0, -1.0, 1.0, -1.0])
print("   eps   rank(A)  rank(A'A)")
for k in (2, 6, 10, 14, 17):
    eps = 10.0**-k
    A = np.column_stack([hw, exam, hw + exam + eps * z])
    print(f"1e-{k:02d}   {np.linalg.matrix_rank(A)}        "
          f"{np.linalg.matrix_rank(A.T @ A)}")
```

At $\varepsilon = 10^{-2}$ both report 3. At $10^{-6}$ the routine still sees three independent columns, but the Gram matrix looks singular: forming $\mathbf{A}'\mathbf{A}$ squares the sensitivity of the columns, and the small direction is lost to rounding. By $10^{-14}$ the routine itself reports 2, and at $10^{-17}$ the perturbation is below the resolution of the numbers. Practical rank decisions therefore use a tolerance, and Section 7.6 explains how `np.linalg.matrix_rank` chooses it. The lesson for regression is that the Gram matrix $\mathbf{X}'\mathbf{X}$ of nearly redundant columns is the first thing to fail, which is one reason Chapter 11 solves least squares problems without forming it.

### 6.5.3 Drawing the Figures

The code draws Figures 6.1 and 6.2. The helper `arrow` is the same as in Chapter 1, and `skew_grid` draws the grid lines parallel to two basis vectors.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

Path("figures/ch06").mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GRAY = "#1f77b4", "#d95f02", "#666666"


def arrow(ax, v, start=(0.0, 0.0), color=BLUE, label=None, ls="-",
          off=(0.15, 0.15)):
    tip = (start[0] + v[0], start[1] + v[1])
    ax.annotate("", xy=tip, xytext=start, arrowprops=dict(
        arrowstyle="-|>", color=color, lw=2, ls=ls, shrinkA=0, shrinkB=0))
    if label:
        ax.text(tip[0] + off[0], tip[1] + off[1], label, color=color,
                fontsize=12)


def setup(ax, xlim, ylim, title):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.grid(alpha=0.3)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("first entry")
    ax.set_ylabel("second entry")


# Figure 6.1: independent pair, and a dependent triple in the plane
a = np.array([2.0, 1.0])
b = np.array([1.0, 3.0])
c = a + 2 * b
fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
setup(axes[0], (-1, 6), (-1, 8), "Independent: a and b")
arrow(axes[0], a, label="a")
arrow(axes[0], b, label="b", color=ORANGE)
setup(axes[1], (-1, 6), (-1, 8), "Dependent: c = a + 2b")
arrow(axes[1], a, label="a")
arrow(axes[1], b, label="b", color=ORANGE)
arrow(axes[1], c, label="c", color="black")
arrow(axes[1], b, start=tuple(a), color=ORANGE, ls="--")
arrow(axes[1], b, start=tuple(a + b), color=ORANGE, ls="--")
fig.tight_layout()
fig.savefig("figures/ch06/fig_6_1_independence.png", dpi=150)
plt.close(fig)


def skew_grid(ax, b1, b2, lim=9):
    """Grid lines parallel to b1 and b2 through integer multiples."""
    t = np.array([-lim, lim])
    for s in range(-lim, lim + 1):
        for u, w in ((b1, b2), (b2, b1)):
            p = s * w
            ax.plot(p[0] + t * u[0], p[1] + t * u[1], color=GRAY,
                    lw=0.5, alpha=0.5)


# Figure 6.2: one vector in three coordinate systems
x = np.array([4.0, 7.0])
systems = [(np.array([1.0, 0.0]), np.array([0.0, 1.0]), "Standard basis"),
           (np.array([2.0, 1.0]), np.array([1.0, 3.0]), "Basis B1"),
           (np.array([1.0, 1.0]), np.array([1.0, -1.0]), "Basis B2")]
fig, axes = plt.subplots(1, 3, figsize=(14, 5.2))
for ax, (u1, u2, name) in zip(axes, systems):
    cc = np.linalg.solve(np.column_stack([u1, u2]), x)
    setup(ax, (-2, 9), (-3, 9), f"{name}: coordinates ({cc[0]:g}, {cc[1]:g})")
    skew_grid(ax, u1, u2)
    ax.set_xlim(-2, 9)
    ax.set_ylim(-3, 9)
    arrow(ax, u1, color=BLUE, label="b1", off=(0.1, -0.5))
    arrow(ax, u2, color=ORANGE, label="b2", off=(0.1, 0.1))
    arrow(ax, cc[0] * u1, color=BLUE, ls="--")
    arrow(ax, cc[1] * u2, start=tuple(cc[0] * u1), color=ORANGE, ls="--")
    arrow(ax, x, color="black", label="x", off=(0.2, 0.1))
fig.tight_layout()
fig.savefig("figures/ch06/fig_6_2_coordinates.png", dpi=150)
plt.close(fig)
```

Open the two PNG files in `figures/ch06/` and compare them with the text: three vectors with a relation in Figure 6.1, and in Figure 6.2 one arrow with three pairs of coordinates.

---

## Exercises

### Math Exercises

#### Warm-Up

**6.1.** Decide whether each list is independent, and justify with one of the four tests. If it is dependent, give a dependence relation. (a) $(1, 2)'$ and $(2, 4)'$. (b) $(1, 0, 1)'$, $(0, 1, 1)'$, $(1, 1, 0)'$. (c) $(1, 2, 3)'$, $(4, 5, 6)'$, $(7, 8, 9)'$.

**6.2.** Find the coordinates of $\mathbf{x} = (7, 2)'$ relative to (a) $\mathcal{B}_2 = ((1, 1)', (1, -1)')$ and (b) $\mathcal{B}_1 = ((2, 1)', (1, 3)')$. Check each answer by rebuilding $\mathbf{x}$.

**6.3.** Which of these are bases of $\mathbb{R}^3$? (a) $(1, 0, 0)'$, $(1, 1, 0)'$, $(1, 1, 1)'$. (b) $(1, 0, 0)'$, $(0, 1, 0)'$, $(1, 1, 0)'$. (c) $(1, 0, 0)'$, $(0, 1, 0)'$, $(0, 0, 1)'$, $(1, 1, 1)'$. Explain each answer in a sentence, using Theorem 6.21 where it helps.

**6.4.** Find a basis and the dimension of each subspace. (a) $\{\mathbf{x} \in \mathbb{R}^3 : x_1 + x_2 + x_3 = 0\}$. (b) $\{\mathbf{x} \in \mathbb{R}^4 : x_1 = x_2 \text{ and } x_3 = x_4\}$. Prove that your list spans in each case.

**6.5.** Let
$$
\mathbf{A} = \begin{bmatrix} 1 & 2 & 0 & 3 \\ 2 & 4 & 1 & 7 \\ 3 & 6 & 1 & 10 \end{bmatrix}
$$
Reduce $\mathbf{A}$ to reduced row echelon form, find the pivot columns, and give a basis of $\mathcal{C}(\mathbf{A})$ together with its dimension. Express each non-pivot column of $\mathbf{A}$ in terms of the pivot columns.

**6.6.** Let $\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 0 & 3 \end{bmatrix}$ and $\mathbf{S} = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}$. Compute $\mathbf{B} = \mathbf{S}^{-1}\mathbf{A}\mathbf{S}$. Verify that $\operatorname{tr}(\mathbf{B}) = \operatorname{tr}(\mathbf{A})$, and find $\mathbf{A}^{4}$ using Theorem 6.29.

#### Core

**6.7.** (a) Show that any sublist of an independent list is independent. (b) Show that any list that contains a dependent sublist is dependent. (c) Show that a list containing $\mathbf{0}$ is dependent.

**6.8.** (Simple regression design) Let $\mathbf{x}$ be a vector in $\mathbb{R}^n$ with $n \ge 2$. Show that the columns $\mathbf{1}$ and $\mathbf{x}$ are independent exactly when $\mathbf{x}$ has at least two different entries. For the five students of Chapter 1, what does this say about the hours column? What goes wrong if all five students had studied for the same number of hours?

**6.9.** (Two factors) Six subjects have sex coded by indicator columns $\mathbf{f} = (1, 1, 1, 0, 0, 0)'$ and $\mathbf{m} = (0, 0, 0, 1, 1, 1)'$, and site coded by $\mathbf{s}_1 = (1, 0, 0, 1, 0, 0)'$, $\mathbf{s}_2 = (0, 1, 0, 0, 1, 0)'$, $\mathbf{s}_3 = (0, 0, 1, 0, 0, 1)'$. (a) Find two independent dependence relations among the six columns $\mathbf{1}, \mathbf{f}, \mathbf{m}, \mathbf{s}_1, \mathbf{s}_2, \mathbf{s}_3$. (b) Show that $\mathbf{1}, \mathbf{f}, \mathbf{s}_1, \mathbf{s}_2$ are independent. (c) Deduce the dimension of the space spanned by all six columns.

**6.10.** (Orthonormal bases) Suppose $\mathbf{q}_1, \dots, \mathbf{q}_k$ are orthonormal: $\lVert\mathbf{q}_i\rVert = 1$ and $\mathbf{q}_i'\mathbf{q}_j = 0$ for $i \ne j$. Show that for any $\mathbf{x}$ in their span, $[\mathbf{x}]_{\mathcal{B}} = (\mathbf{q}_1'\mathbf{x}, \dots, \mathbf{q}_k'\mathbf{x})'$. Apply this with $\mathbf{q}_1 = (1, 1, 0)'/\sqrt{2}$ and $\mathbf{q}_2 = (1, -1, 0)'/\sqrt{2}$ and $\mathbf{x} = (4, 2, 0)'$.

**6.11.** Suppose $\mathbf{v}_1, \mathbf{v}_2, \mathbf{v}_3$ are independent. Decide, with proof, whether each list is independent: (a) $\mathbf{v}_1 + \mathbf{v}_2$, $\mathbf{v}_2 + \mathbf{v}_3$, $\mathbf{v}_1 + \mathbf{v}_3$; (b) $\mathbf{v}_1 - \mathbf{v}_2$, $\mathbf{v}_2 - \mathbf{v}_3$, $\mathbf{v}_3 - \mathbf{v}_1$.

**6.12.** (Rescaling predictors) Let $\mathbf{X}$ be $n \times p$ with independent columns and let $\mathbf{T}$ be an invertible $p \times p$ matrix. Show that the columns of $\mathbf{X}\mathbf{T}$ are independent and that $\mathcal{C}(\mathbf{X}\mathbf{T}) = \mathcal{C}(\mathbf{X})$. Apply it to the matrix $\mathbf{X} = [\mathbf{1} \ \mathbf{x}]$ with $\mathbf{x}$ the hours in the five-student table, and the matrix $\mathbf{T} = \operatorname{diag}(1, 60)$ that converts hours to minutes.

**6.13.** (The square case) Let $\mathbf{A}$ be $n \times n$. Show that the following are equivalent: (a) the columns of $\mathbf{A}$ are independent; (b) the columns of $\mathbf{A}$ span $\mathbb{R}^n$; (c) $\mathbf{A}$ is invertible.

**6.14.** (Left inverses) Let $\mathbf{A}$ be $n \times k$. Show that the columns of $\mathbf{A}$ are independent if and only if there is a $k \times n$ matrix $\mathbf{K}$ with $\mathbf{K}\mathbf{A} = \mathbf{I}_k$. (Hint: for one direction use the Gram test, for the other use $\mathbf{A}\mathbf{c} = \mathbf{0}$.) What is $\mathbf{K}$ for a regression design $\mathbf{X}$ with independent columns?

**6.15.** Let $\mathcal{B}_1 = ((1, 0)', (1, 1)')$ and $\mathcal{B}_2 = ((1, 2)', (0, 1)')$. Find the change-of-basis matrix $\mathbf{S}_{1 \to 2}$ with $[\mathbf{x}]_{\mathcal{B}_2} = \mathbf{S}_{1 \to 2}[\mathbf{x}]_{\mathcal{B}_1}$. Check it on the vector whose $\mathcal{B}_1$ coordinates are $(2, 1)'$.

**6.16.** (Similarity is an equivalence relation) Prove: (a) every square $\mathbf{A}$ is similar to itself; (b) if $\mathbf{A}$ is similar to $\mathbf{B}$, then $\mathbf{B}$ is similar to $\mathbf{A}$; (c) if $\mathbf{A}$ is similar to $\mathbf{B}$ and $\mathbf{B}$ is similar to $\mathbf{C}$, then $\mathbf{A}$ is similar to $\mathbf{C}$. Then find the matrix of $\mathbf{A} = \begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}$ (the matrix that swaps two entries) in the basis $((1, 1)', (1, -1)')$, and describe in words what $\mathbf{A}$ does to each basis vector.

#### Stretch

**6.17.** (Polynomial regression) Let $t_1, t_2, t_3$ be three distinct numbers and let $\mathbf{X}$ be the $3 \times 3$ matrix with rows $(1, t_i, t_i^2)$. Show that the columns of $\mathbf{X}$ are independent. (Hint: a nonzero polynomial of degree at most 2 has at most 2 roots.) Explain why the same argument shows that $1, t, \dots, t^{p-1}$ evaluated at $n \ge p$ distinct points give independent columns.

**6.18.** (Two bases of one subspace) Let $\mathbf{A}$ and $\tilde{\mathbf{A}}$ be $n \times k$ matrices whose columns are bases of the same subspace $\mathcal{S}$. Show that $\tilde{\mathbf{A}} = \mathbf{A}\mathbf{T}$ for a unique invertible $k \times k$ matrix $\mathbf{T}$.

**6.19.** (Dimensions add) Let $\mathcal{S}$ and $\mathcal{T}$ be subspaces of $\mathbb{R}^n$ with $\mathcal{S} \cap \mathcal{T} = \{\mathbf{0}\}$. If $\mathbf{b}_1, \dots, \mathbf{b}_k$ is a basis of $\mathcal{S}$ and $\mathbf{c}_1, \dots, \mathbf{c}_l$ is a basis of $\mathcal{T}$, show that $\mathbf{b}_1, \dots, \mathbf{b}_k, \mathbf{c}_1, \dots, \mathbf{c}_l$ is a basis of $\mathcal{S} + \mathcal{T}$, and conclude that $\dim(\mathcal{S} + \mathcal{T}) = \dim(\mathcal{S}) + \dim(\mathcal{T})$.

**6.20.** (What similarity does not determine) (a) Show that the only matrix similar to $\mathbf{I}_2$ is $\mathbf{I}_2$ itself. (b) Show that $\mathbf{A} = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}$ has the same trace and the same $\dim(\mathcal{N}(\cdot))$ as $\mathbf{I}_2$, and the same invertibility, yet is not similar to $\mathbf{I}_2$. What does this say about the list of Theorem 6.29?

### Coding Exercises

**6.C1.** Write a function `is_independent(A)` that uses the Gram test with a tolerance, and a second function that uses elimination. Run both on 1,000 random matrices of random shapes (seed 31), half of which have a column built as a combination of the others. Print how many pairs of answers agree. Then take a random $20 \times 3$ matrix, make its third column a combination of the first two plus noise of size $10^{-k}$ for $k = 2, 4, \dots, 14$, and print for each $k$ both answers. Where do they begin to disagree, and why?

**6.C2.** Reproduce the demonstration of Section 6.5.2 with the matrix whose columns are $\mathbf{g}_1$, $\mathbf{g}_2$, and $\mathbf{g}_1 + \mathbf{g}_2 + \varepsilon\mathbf{z}$, and (previewing the condition number of Chapter 21, which measures how sensitive a system is to rounding) print `np.linalg.cond(A)` and `np.linalg.cond(A.T @ A)` for $\varepsilon = 10^{-1}, 10^{-3}, \dots, 10^{-9}$. State how the second compares with the first and connect your answer to what you saw about the Gram test.

**6.C3.** Draw a random $4 \times 4$ matrix $\mathbf{S}$ with `rng.normal` (seed 5) and a random $4 \times 4$ matrix $\mathbf{A}$, and a random vector $\mathbf{x}$. Compute $\mathbf{B} = \mathbf{S}^{-1}\mathbf{A}\mathbf{S}$ without an explicit inverse. Verify with `np.allclose` that (a) $[\mathbf{A}\mathbf{x}]_{\mathcal{B}} = \mathbf{B}[\mathbf{x}]_{\mathcal{B}}$, (b) $\operatorname{tr}(\mathbf{B}) = \operatorname{tr}(\mathbf{A})$, and (c) $\mathbf{B}^3 = \mathbf{S}^{-1}\mathbf{A}^3\mathbf{S}$. Then draw a second basis matrix and check that the matrix $\mathbf{S}_{1 \to 2}$ of Theorem 6.24 maps coordinates correctly.

**6.C4.** Simulate the exact-ability table of Section 6.2.3 with $n = 50$ students and 8 subjects built from three hidden abilities (seed 8; loadings drawn from `rng.normal`). Find the number of pivot columns and compare it with `np.linalg.matrix_rank`. Then add independent noise with standard deviation $0.01$ to every entry, and report the pivot count and the matrix rank again. Explain in a sentence why the dimension jumped, and say what a "dimension of about 3" would mean in practice.

---

## What Comes Next

This chapter named the pieces: independence, basis, coordinates, and dimension. Chapter 7 puts a number on them. The rank of a matrix is the dimension of its column space, the nullity is the dimension of its null space, and the rank-nullity theorem says that these two dimensions add up to the number of columns. In the gradebook, $2 + 1 = 3$. Chapter 7 also finds bases for all four fundamental subspaces from the echelon form, and it explains what `np.linalg.matrix_rank` is doing when a table is nearly redundant. The theme of Section 6.4, the same transformation in different coordinates, returns in Chapter 15, where we search for the basis that makes a matrix diagonal.
