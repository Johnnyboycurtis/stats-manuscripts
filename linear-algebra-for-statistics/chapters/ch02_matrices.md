# Chapter 2: Matrices: Tables That Act

Data rarely arrive as one column. Five students give us hours studied and exam score, a clinic records blood pressure, weight, and age for each patient, and a survey stores a dozen answers per respondent. A table of this kind is a matrix, and the name carries a promise: once the table is a matrix, it can be added, scaled, multiplied, and fed vectors, by short rules that work at any size.

A matrix wears three faces. It is a table of numbers, with rows for subjects and columns for variables. It is a list of columns, each a vector in the sense of Chapter 1. And it is a function that takes a vector and returns another vector, which is how matrices appear in almost every application. Matrix multiplication, the main topic, is easiest to understand once you can switch between these faces. We will read a product $\mathbf{A}\mathbf{B}$ in four ways and meet the matrix $\mathbf{X}'\mathbf{X}$ built from a regression design, which returns throughout the book.

From Chapter 1 we use vectors and their entries, addition and scaling, linear combinations, the standard basis vectors $\mathbf{e}_j$, the ones vector $\mathbf{1}$, the dot product $\mathbf{x}'\mathbf{y}$, and the norm $\lVert\mathbf{x}\rVert$.

> **Chapter at a Glance**
>
> - **Matrices (§2.1, §2.2):** A table, a list of columns, and a function; sums, transposes, and symmetric matrices.
> - **Products (§2.3, §2.4):** $\mathbf{A}\mathbf{x}$ as a combination of columns and a list of dot products; four views of $\mathbf{A}\mathbf{B}$; the Gram matrix $\mathbf{X}'\mathbf{X}$.
> - **Blocks and trace (§2.5, §2.6):** Multiplying by blocks, and the cyclic property $\operatorname{tr}(\mathbf{A}\mathbf{B}) = \operatorname{tr}(\mathbf{B}\mathbf{A})$.
> - **Special matrices (§2.7):** Diagonal, triangular, permutation, banded, sparse, and Hessenberg matrices.
> - **Lab (§2.8):** Shapes, `@`, broadcasting pitfalls, and sparse storage with `scipy.sparse`.

---

## 2.1 What a Matrix Is

Four students sit three tests: a quiz, a midterm, and a final. The scores are made up for this example.

| Student | Quiz | Midterm | Final |
| :--- | ---: | ---: | ---: |
| 1 | 80 | 70 | 90 |
| 2 | 60 | 85 | 75 |
| 3 | 90 | 95 | 80 |
| 4 | 50 | 60 | 70 |

Cover the labels and what remains is a rectangular array of twelve numbers. That array is a matrix.

**Definition 2.1 (Matrix).** An $m \times n$ *matrix* $\mathbf{A}$ is a rectangular array of real numbers with $m$ rows and $n$ columns. The number $a_{ij}$ in row $i$ and column $j$ is an *entry*, and $m \times n$ is the *size* of $\mathbf{A}$ (rows first):

$$
\mathbf{A} = \begin{bmatrix}
a_{11} & a_{12} & \cdots & a_{1n} \\
a_{21} & a_{22} & \cdots & a_{2n} \\
\vdots & \vdots & & \vdots \\
a_{m1} & a_{m2} & \cdots & a_{mn}
\end{bmatrix}
$$

Two matrices are equal when they have the same size and the same entries. A matrix with $m = n$ is *square*. Column $j$ of $\mathbf{A}$ is the vector $\mathbf{a}_{\ast j}$ in $\mathbb{R}^m$, and row $i$, written as a column, is the vector $\mathbf{a}_{i\ast}$ in $\mathbb{R}^n$, so the row itself is $\mathbf{a}_{i\ast}'$.

A vector in $\mathbb{R}^n$ is an $n \times 1$ matrix, and $\mathbf{x}'$ is a $1 \times n$ matrix. In statistics a table with $n$ rows (subjects) and $p$ columns (variables) is a *data matrix*, called $\mathbf{X}$, with entries $x_{ij}$, columns $\mathbf{x}_{\ast j}$, and rows $\mathbf{x}_{i\ast}'$.

**Example 2.2 (Test scores).** The table above is a $4 \times 3$ data matrix:

$$
\mathbf{X} = \begin{bmatrix} 80 & 70 & 90 \\ 60 & 85 & 75 \\ 90 & 95 & 80 \\ 50 & 60 & 70 \end{bmatrix}
$$

The entry $x_{32} = 95$ is student 3's midterm. Column 2 is $\mathbf{x}_{\ast 2} = (70, 85, 95, 60)'$, the midterm variable as a vector in $\mathbb{R}^4$, and row 3 is $\mathbf{x}_{3\ast}' = \begin{bmatrix} 90 & 95 & 80 \end{bmatrix}$, everything we know about student 3.

The three faces are already visible. As a *table*, rows are subjects and columns are variables. As a *list of columns*, $\mathbf{X} = \begin{bmatrix} \mathbf{x}_{\ast 1} & \mathbf{x}_{\ast 2} & \mathbf{x}_{\ast 3} \end{bmatrix}$ places three vectors of $\mathbb{R}^4$ side by side. As a *function*, $\mathbf{X}$ turns weights into grades: if the course grade is $0.2$ times the quiz plus $0.3$ times the midterm plus $0.5$ times the final, the grades are the linear combination $0.2\,\mathbf{x}_{\ast 1} + 0.3\,\mathbf{x}_{\ast 2} + 0.5\,\mathbf{x}_{\ast 3} = (82, 75, 86.5, 63)'$. The matrix takes the weight vector $(0.2, 0.3, 0.5)'$ in $\mathbb{R}^3$ to the grade vector in $\mathbb{R}^4$. Section 2.3 writes this as a product.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)

X = np.array([[80, 70, 90],
              [60, 85, 75],
              [90, 95, 80],
              [50, 60, 70]])
print(X.shape, X[:, 1], X[2, :], X[2, 1])
```

`NumPy` counts from 0, so the midterm column is `X[:, 1]`, student 3 is `X[2, :]`, and $x_{32}$ is `X[2, 1]`. The colon means "every index".

---

## 2.2 Addition, Scalar Multiplication, and the Transpose

Addition and scaling of matrices act entry by entry, as for vectors in Chapter 1.

**Definition 2.3 (Sum, scalar multiple, zero matrix).** For $m \times n$ matrices $\mathbf{A}$ and $\mathbf{B}$ and a scalar $c$, the matrices $\mathbf{A} + \mathbf{B}$ and $c\,\mathbf{A}$ have entries $a_{ij} + b_{ij}$ and $c\,a_{ij}$. The *zero matrix* $\mathbf{O}$ has every entry equal to 0. Matrices of different sizes cannot be added.

**Definition 2.4 (Transpose).** The *transpose* of an $m \times n$ matrix $\mathbf{A}$ is the $n \times m$ matrix $\mathbf{A}'$ whose entry in row $i$ and column $j$ is $a_{ji}$.

The transpose turns rows into columns, which is why row $i$ of $\mathbf{A}$ is written $\mathbf{a}_{i\ast}'$. For example,

$$
\begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix}' = \begin{bmatrix} 1 & 4 \\ 2 & 5 \\ 3 & 6 \end{bmatrix}
$$

**Theorem 2.5 (Rules for sums and transposes).** For matrices of the same size and scalars $c, d$:

1. $\mathbf{A} + \mathbf{B} = \mathbf{B} + \mathbf{A}$, $(\mathbf{A} + \mathbf{B}) + \mathbf{C} = \mathbf{A} + (\mathbf{B} + \mathbf{C})$, $\mathbf{A} + \mathbf{O} = \mathbf{A}$, and $\mathbf{A} + (-1)\mathbf{A} = \mathbf{O}$.
2. $c(\mathbf{A} + \mathbf{B}) = c\mathbf{A} + c\mathbf{B}$, $(c + d)\mathbf{A} = c\mathbf{A} + d\mathbf{A}$, and $(cd)\mathbf{A} = c(d\mathbf{A})$.
3. $(\mathbf{A}')' = \mathbf{A}$, $(\mathbf{A} + \mathbf{B})' = \mathbf{A}' + \mathbf{B}'$, and $(c\mathbf{A})' = c\mathbf{A}'$.

*Proof.* Rules 1 and 2 compare entries, and each reduces to the same rule for real numbers, as in the rules of vector arithmetic of Chapter 1. For rule 3, the $(i, j)$ entry of $(\mathbf{A}')'$ is the $(j, i)$ entry of $\mathbf{A}'$, which is $a_{ij}$, and the other two parts compare the $(i, j)$ entries $a_{ji} + b_{ji}$ and $c\,a_{ji}$ on both sides.

$\square$

**Definition 2.6 (Symmetric and skew-symmetric).** A square matrix $\mathbf{A}$ is *symmetric* if $\mathbf{A}' = \mathbf{A}$, that is, $a_{ij} = a_{ji}$ for all $i, j$. It is *skew-symmetric* if $\mathbf{A}' = -\mathbf{A}$, that is, $a_{ij} = -a_{ji}$ for all $i, j$.

A symmetric matrix is a mirror image across its diagonal. In a skew-symmetric matrix, $i = j$ gives $a_{ii} = -a_{ii}$, so every diagonal entry is 0. Symmetric matrices matter most in statistics: covariance matrices and the matrix $\mathbf{X}'\mathbf{X}$ of Section 2.4 are symmetric. A square matrix need not be either kind, but it is always a sum of one of each.

**Theorem 2.7 (Symmetric plus skew-symmetric).** Every square matrix $\mathbf{A}$ can be written in exactly one way as $\mathbf{A} = \mathbf{B} + \mathbf{C}$ with $\mathbf{B}$ symmetric and $\mathbf{C}$ skew-symmetric, namely $\mathbf{B} = \tfrac{1}{2}(\mathbf{A} + \mathbf{A}')$ and $\mathbf{C} = \tfrac{1}{2}(\mathbf{A} - \mathbf{A}')$.

*Proof.* The two given matrices add to $\mathbf{A}$. By Theorem 2.5, $\mathbf{B}' = \tfrac{1}{2}(\mathbf{A}' + \mathbf{A}) = \mathbf{B}$ and $\mathbf{C}' = \tfrac{1}{2}(\mathbf{A}' - \mathbf{A}) = -\mathbf{C}$. For uniqueness, suppose $\mathbf{A} = \mathbf{B}_2 + \mathbf{C}_2$ with $\mathbf{B}_2$ symmetric and $\mathbf{C}_2$ skew-symmetric. Transposing gives $\mathbf{A}' = \mathbf{B}_2 - \mathbf{C}_2$. Adding and subtracting the two equations gives $\mathbf{B}_2 = \tfrac{1}{2}(\mathbf{A} + \mathbf{A}') = \mathbf{B}$ and $\mathbf{C}_2 = \tfrac{1}{2}(\mathbf{A} - \mathbf{A}') = \mathbf{C}$.

$\square$

**Example 2.8.** For $\mathbf{A} = \begin{bmatrix} 1 & 4 \\ 2 & 3 \end{bmatrix}$ we have $\mathbf{A}' = \begin{bmatrix} 1 & 2 \\ 4 & 3 \end{bmatrix}$, so

$$
\mathbf{B} = \tfrac{1}{2}\begin{bmatrix} 2 & 6 \\ 6 & 6 \end{bmatrix} = \begin{bmatrix} 1 & 3 \\ 3 & 3 \end{bmatrix},
\qquad
\mathbf{C} = \tfrac{1}{2}\begin{bmatrix} 0 & 2 \\ -2 & 0 \end{bmatrix} = \begin{bmatrix} 0 & 1 \\ -1 & 0 \end{bmatrix}
$$

and $\mathbf{B} + \mathbf{C} = \mathbf{A}$.

```python
M = np.array([[1, 4], [2, 3]])
sym, skew = (M + M.T) / 2, (M - M.T) / 2
print(sym, skew, np.allclose(sym + skew, M), sep="\n")
```

---

## 2.3 The Matrix-Vector Product

Let $\mathbf{A}$ be an $m \times n$ matrix and $\mathbf{x}$ a vector in $\mathbb{R}^n$. The product $\mathbf{A}\mathbf{x}$ can be defined in two ways that look different and agree. We take the first as the definition because it shows the meaning.

> **Recall.** In a first course, $\mathbf{A}\mathbf{x}$ was usually taught as "row times column": each entry of the answer is a row of $\mathbf{A}$ multiplied against $\mathbf{x}$ and added up. That is the second view below. The first view, a combination of columns, is the one that explains what the product means.

**Definition 2.9 (Matrix-vector product).** For an $m \times n$ matrix $\mathbf{A}$ and $\mathbf{x} \in \mathbb{R}^n$, the *product* $\mathbf{A}\mathbf{x}$ is the linear combination of the columns of $\mathbf{A}$ with the entries of $\mathbf{x}$ as weights:

$$
\mathbf{A}\mathbf{x} = x_1\,\mathbf{a}_{\ast 1} + x_2\,\mathbf{a}_{\ast 2} + \cdots + x_n\,\mathbf{a}_{\ast n}
$$

It is defined only when the number of columns of $\mathbf{A}$ equals the number of entries of $\mathbf{x}$, and it lies in $\mathbb{R}^m$.

**Theorem 2.10 (Two views of $\mathbf{A}\mathbf{x}$).** The $i$th entry of $\mathbf{A}\mathbf{x}$ is the dot product of row $i$ of $\mathbf{A}$ with $\mathbf{x}$:

$$
(\mathbf{A}\mathbf{x})_i = \mathbf{a}_{i\ast}'\mathbf{x} = a_{i1}x_1 + a_{i2}x_2 + \cdots + a_{in}x_n
$$

*Proof.* The $i$th entry of $x_1\,\mathbf{a}_{\ast 1} + \cdots + x_n\,\mathbf{a}_{\ast n}$ is $x_1a_{i1} + \cdots + x_na_{in}$, because the $i$th entry of $\mathbf{a}_{\ast j}$ is $a_{ij}$. This is $\mathbf{a}_{i\ast}'\mathbf{x}$.

$\square$

So a matrix-vector product is a combination of columns (use it to see what the product means) and a list of dot products with rows (use it to compute one entry at a time).

**Example 2.11.** Let $\mathbf{A} = \begin{bmatrix} 1 & 2 & 0 \\ 0 & 1 & 3 \\ 2 & 0 & 1 \end{bmatrix}$ and $\mathbf{x} = (2, -1, 3)'$. As a combination of columns,

$$
\mathbf{A}\mathbf{x} = 2\begin{bmatrix} 1 \\ 0 \\ 2 \end{bmatrix} - 1\begin{bmatrix} 2 \\ 1 \\ 0 \end{bmatrix} + 3\begin{bmatrix} 0 \\ 3 \\ 1 \end{bmatrix}
= \begin{bmatrix} 2 \\ 0 \\ 4 \end{bmatrix} + \begin{bmatrix} -2 \\ -1 \\ 0 \end{bmatrix} + \begin{bmatrix} 0 \\ 9 \\ 3 \end{bmatrix}
= \begin{bmatrix} 0 \\ 8 \\ 7 \end{bmatrix}
$$

As dot products with the rows, $(1)(2) + (2)(-1) + (0)(3) = 0$, $(0)(2) + (1)(-1) + (3)(3) = 8$, and $(2)(2) + (0)(-1) + (1)(3) = 7$. The two computations agree.

The product respects the two operations of Chapter 1, and it sends the standard basis vectors to the columns.

**Theorem 2.12 (Linearity of $\mathbf{A}\mathbf{x}$).** For an $m \times n$ matrix $\mathbf{A}$, vectors $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$, and scalars $c, d$:

1. $\mathbf{A}(c\mathbf{x} + d\mathbf{y}) = c\,\mathbf{A}\mathbf{x} + d\,\mathbf{A}\mathbf{y}$.
2. $\mathbf{A}\mathbf{e}_j = \mathbf{a}_{\ast j}$.
3. If $\mathbf{A}\mathbf{x} = \mathbf{B}\mathbf{x}$ for every $\mathbf{x} \in \mathbb{R}^n$, then $\mathbf{A} = \mathbf{B}$.

*Proof.* For rule 1, the $i$th entry of the left side is $\mathbf{a}_{i\ast}'(c\mathbf{x} + d\mathbf{y})$ by Theorem 2.10, which equals $c\,\mathbf{a}_{i\ast}'\mathbf{x} + d\,\mathbf{a}_{i\ast}'\mathbf{y}$ by the linearity of the dot product (Section 1.4.1). This is the $i$th entry of the right side. For rule 2, the vector $\mathbf{e}_j$ puts weight 1 on column $j$ and weight 0 on every other column in Definition 2.9. For rule 3, taking $\mathbf{x} = \mathbf{e}_j$ and using rule 2 shows that column $j$ of $\mathbf{A}$ equals column $j$ of $\mathbf{B}$, for every $j$.

$\square$

Rule 1 is what "linear" means for a function. A function $f$ from $\mathbb{R}^n$ to $\mathbb{R}^m$ is *linear* if $f(c\mathbf{x} + d\mathbf{y}) = c\,f(\mathbf{x}) + d\,f(\mathbf{y})$ for all vectors and scalars. Every matrix gives a linear function, and the converse holds.

**Theorem 2.13 (Linear functions are matrices).** Let $f$ be a linear function from $\mathbb{R}^n$ to $\mathbb{R}^m$, and let $\mathbf{A}$ be the $m \times n$ matrix whose column $j$ is $f(\mathbf{e}_j)$. Then $f(\mathbf{x}) = \mathbf{A}\mathbf{x}$ for every $\mathbf{x}$, and no other matrix does this.

*Proof.* Write $\mathbf{x} = x_1\mathbf{e}_1 + \cdots + x_n\mathbf{e}_n$. Applying the linearity rule repeatedly to this sum gives $f(\mathbf{x}) = x_1 f(\mathbf{e}_1) + \cdots + x_n f(\mathbf{e}_n) = x_1\mathbf{a}_{\ast 1} + \cdots + x_n\mathbf{a}_{\ast n} = \mathbf{A}\mathbf{x}$. Uniqueness is rule 3 of Theorem 2.12.

$\square$

To find the matrix of a linear function, feed it the standard basis vectors and record what comes out as columns. Figure 2.1 shows this for a $2 \times 2$ matrix.

**Example 2.14 (A map of the plane).** Let $\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 0 & 1 \end{bmatrix}$. Its columns are $(2, 0)'$ and $(1, 1)'$, so $\mathbf{A}$ sends $\mathbf{e}_1$ to $(2, 0)'$ and $\mathbf{e}_2$ to $(1, 1)'$, and it sends the unit square to the parallelogram built on these two columns. The vector $\mathbf{x} = (1.5, 1)'$ goes to $1.5\,(2, 0)' + 1\,(1, 1)' = (4, 1)'$: walk $1.5$ steps along the first column, then one step along the second.

![Figure 2.1. A matrix as a function. Left: the unit square, the basis vectors, and $\mathbf{x} = (1.5, 1)'$. Right: their images. The images of $\mathbf{e}_1$ and $\mathbf{e}_2$ are the columns of $\mathbf{A}$, and $\mathbf{A}\mathbf{x}$ is reached by the dashed walk along the columns.](../figures/ch02/fig_2_1_map_of_plane.png)

The product also settles a question left open in Chapter 1: a vector $\mathbf{b}$ is a linear combination of the columns of $\mathbf{A}$ exactly when $\mathbf{A}\mathbf{x} = \mathbf{b}$ has a solution. Chapter 3 solves such systems.

**Example 2.15 (The design matrix of five students).** Take the five students of Chapter 1, with hours $\mathbf{x} = (2, 3, 5, 6, 9)'$ and scores $\mathbf{y} = (60, 55, 72, 66, 87)'$. To describe the scores by a line, "score $= c_1 + c_2 \times$ hours", we place a column of ones next to the hours:

$$
\mathbf{X} = \begin{bmatrix} \mathbf{1} & \mathbf{x} \end{bmatrix} = \begin{bmatrix} 1 & 2 \\ 1 & 3 \\ 1 & 5 \\ 1 & 6 \\ 1 & 9 \end{bmatrix}
$$

This is a *design matrix*: a data matrix of predictors with a leading column of ones. (It replaces the $\mathbf{X}$ of Example 2.2 from here on.) For a weight vector $\mathbf{c} = (c_1, c_2)'$, the product $\mathbf{X}\mathbf{c} = c_1\mathbf{1} + c_2\mathbf{x}$ is the vector of predicted scores, with entries $c_1 + c_2 x_i$. Try $\mathbf{c} = (50, 4)'$:

$$
\mathbf{X}\mathbf{c} = 50\begin{bmatrix} 1 \\ 1 \\ 1 \\ 1 \\ 1 \end{bmatrix} + 4\begin{bmatrix} 2 \\ 3 \\ 5 \\ 6 \\ 9 \end{bmatrix} = \begin{bmatrix} 58 \\ 62 \\ 70 \\ 74 \\ 86 \end{bmatrix}
$$

The errors $\mathbf{y} - \mathbf{X}\mathbf{c} = (2, -7, 2, -8, 1)'$ have squared length $4 + 49 + 4 + 64 + 1 = 122$. Choosing $\mathbf{c}$ to make this squared length as small as possible is the least squares problem of Chapter 10.

```python
w = np.array([0.2, 0.3, 0.5])
print(X @ w)

A3 = np.array([[1, 2, 0], [0, 1, 3], [2, 0, 1]])
x3 = np.array([2, -1, 3])
by_cols = sum(x3[j] * A3[:, j] for j in range(3))
by_rows = np.array([A3[i, :] @ x3 for i in range(3)])
print(by_cols, by_rows, A3 @ x3)

hours = np.array([2.0, 3.0, 5.0, 6.0, 9.0])
score = np.array([60.0, 55.0, 72.0, 66.0, 87.0])
Xd = np.column_stack([np.ones(5), hours])
c = np.array([50.0, 4.0])
fit = Xd @ c
print(fit, score - fit, np.sum((score - fit) ** 2))
```

The code reproduces the grades of Section 2.1, Example 2.11 both ways, and Example 2.15, with the design matrix stored in `Xd`.

---

## 2.4 Matrix Multiplication

Suppose $\mathbf{B}$ has columns $\mathbf{b}_{\ast 1}, \dots, \mathbf{b}_{\ast p}$. Why is matrix multiplication not entry-by-entry? Because we want $\mathbf{A}\mathbf{B}$ to represent applying the function $\mathbf{B}$ followed by $\mathbf{A}$: sending $\mathbf{x}$ to $\mathbf{A}(\mathbf{B}\mathbf{x})$ forces $\mathbf{A}\mathbf{B}$ to apply $\mathbf{A}$ to each column of $\mathbf{B}$, which gives the row-times-column rule below.

**Definition 2.16 (Matrix product).** Let $\mathbf{A}$ be $m \times n$ and $\mathbf{B}$ be $n \times p$. The *product* $\mathbf{A}\mathbf{B}$ is the $m \times p$ matrix with entries

$$
(\mathbf{A}\mathbf{B})_{ij} = a_{i1}b_{1j} + a_{i2}b_{2j} + \cdots + a_{in}b_{nj} = \sum_{k=1}^n a_{ik}b_{kj}
$$

It is defined only when the number of columns of $\mathbf{A}$ equals the number of rows of $\mathbf{B}$. The sizes follow the pattern $(m \times n)(n \times p) = (m \times p)$: the inner numbers must match and disappear.

For $p = 1$ this is the product of Definition 2.9, by Theorem 2.10. For $m = p = 1$ it is the dot product $\mathbf{x}'\mathbf{y}$ of Chapter 1: a $1 \times n$ matrix times an $n \times 1$ matrix is a $1 \times 1$ matrix, which we identify with a number. For vectors $\mathbf{u} \in \mathbb{R}^m$ and $\mathbf{v} \in \mathbb{R}^n$, the product $\mathbf{u}\mathbf{v}'$ is an $m \times n$ matrix with entries $u_iv_j$, called the *outer product*. Every column of $\mathbf{u}\mathbf{v}'$ is a multiple of $\mathbf{u}$, and every row is a multiple of $\mathbf{v}'$.

**Theorem 2.17 (Four views of $\mathbf{A}\mathbf{B}$).** Let $\mathbf{A}$ be $m \times n$ and $\mathbf{B}$ be $n \times p$.

1. *Entries.* The $(i, j)$ entry of $\mathbf{A}\mathbf{B}$ is the dot product $\mathbf{a}_{i\ast}'\mathbf{b}_{\ast j}$.
2. *Columns.* Column $j$ of $\mathbf{A}\mathbf{B}$ is $\mathbf{A}\mathbf{b}_{\ast j}$, a combination of the columns of $\mathbf{A}$ with weights from column $j$ of $\mathbf{B}$.
3. *Rows.* Row $i$ of $\mathbf{A}\mathbf{B}$ is $\mathbf{a}_{i\ast}'\mathbf{B} = a_{i1}\mathbf{b}_{1\ast}' + \cdots + a_{in}\mathbf{b}_{n\ast}'$, a combination of the rows of $\mathbf{B}$ with weights from row $i$ of $\mathbf{A}$.
4. *Outer products.* $\mathbf{A}\mathbf{B} = \mathbf{a}_{\ast 1}\mathbf{b}_{1\ast}' + \cdots + \mathbf{a}_{\ast n}\mathbf{b}_{n\ast}'$, a sum of $n$ outer products.

*Proof.* All four statements compare entries with Definition 2.16. For view 1, $\sum_k a_{ik}b_{kj}$ is the dot product of row $i$ of $\mathbf{A}$ with column $j$ of $\mathbf{B}$. For view 2, the $i$th entry of $\mathbf{A}\mathbf{b}_{\ast j}$ is $\sum_k a_{ik}b_{kj}$ by Theorem 2.10. For view 3, the $j$th entry of $a_{i1}\mathbf{b}_{1\ast}' + \cdots + a_{in}\mathbf{b}_{n\ast}'$ is $\sum_k a_{ik}b_{kj}$, since the $j$th entry of $\mathbf{b}_{k\ast}'$ is $b_{kj}$. For view 4, the $(i, j)$ entry of $\mathbf{a}_{\ast k}\mathbf{b}_{k\ast}'$ is $a_{ik}b_{kj}$, and summing over $k$ gives $\sum_k a_{ik}b_{kj}$.

$\square$

View 2 says that $\mathbf{A}$ acts on the columns of $\mathbf{B}$ one at a time. View 3 says that the rows of $\mathbf{A}\mathbf{B}$ are built from the rows of $\mathbf{B}$, which is how row operations in Chapter 3 become matrices. View 4 builds the product from $n$ layers and is the view behind sums over observations in statistics.

**Example 2.18 (All four views, $2 \times 2$).** Let $\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 0 & 3 \end{bmatrix}$ and $\mathbf{B} = \begin{bmatrix} 1 & 4 \\ 2 & -1 \end{bmatrix}$.

- *Entries:* $(2)(1) + (1)(2) = 4$, $(2)(4) + (1)(-1) = 7$, $(0)(1) + (3)(2) = 6$, $(0)(4) + (3)(-1) = -3$.
- *Columns:* column 1 is $1\begin{bmatrix} 2 \\ 0 \end{bmatrix} + 2\begin{bmatrix} 1 \\ 3 \end{bmatrix} = \begin{bmatrix} 4 \\ 6 \end{bmatrix}$ and column 2 is $4\begin{bmatrix} 2 \\ 0 \end{bmatrix} - 1\begin{bmatrix} 1 \\ 3 \end{bmatrix} = \begin{bmatrix} 7 \\ -3 \end{bmatrix}$.
- *Rows:* row 1 is $2\begin{bmatrix} 1 & 4 \end{bmatrix} + 1\begin{bmatrix} 2 & -1 \end{bmatrix} = \begin{bmatrix} 4 & 7 \end{bmatrix}$ and row 2 is $0\begin{bmatrix} 1 & 4 \end{bmatrix} + 3\begin{bmatrix} 2 & -1 \end{bmatrix} = \begin{bmatrix} 6 & -3 \end{bmatrix}$.
- *Outer products:*

$$
\mathbf{A}\mathbf{B} = \begin{bmatrix} 2 \\ 0 \end{bmatrix}\begin{bmatrix} 1 & 4 \end{bmatrix} + \begin{bmatrix} 1 \\ 3 \end{bmatrix}\begin{bmatrix} 2 & -1 \end{bmatrix}
= \begin{bmatrix} 2 & 8 \\ 0 & 0 \end{bmatrix} + \begin{bmatrix} 2 & -1 \\ 6 & -3 \end{bmatrix}
= \begin{bmatrix} 4 & 7 \\ 6 & -3 \end{bmatrix}
$$

**Example 2.19 (A $3 \times 3$ product).** Let $\mathbf{A} = \begin{bmatrix} 1 & 0 & 2 \\ 0 & 1 & 1 \\ 3 & 1 & 0 \end{bmatrix}$ and $\mathbf{B} = \begin{bmatrix} 2 & 1 & 0 \\ 1 & 0 & 1 \\ 0 & 3 & 1 \end{bmatrix}$. By view 4, $\mathbf{A}\mathbf{B}$ is the sum of three outer products, each a column of $\mathbf{A}$ against the matching row of $\mathbf{B}$:

$$
\begin{bmatrix} 2 & 1 & 0 \\ 0 & 0 & 0 \\ 6 & 3 & 0 \end{bmatrix}
+ \begin{bmatrix} 0 & 0 & 0 \\ 1 & 0 & 1 \\ 1 & 0 & 1 \end{bmatrix}
+ \begin{bmatrix} 0 & 6 & 2 \\ 0 & 3 & 1 \\ 0 & 0 & 0 \end{bmatrix}
= \begin{bmatrix} 2 & 7 & 2 \\ 1 & 3 & 2 \\ 7 & 3 & 1 \end{bmatrix}
$$

Check one entry by view 1: $(\mathbf{A}\mathbf{B})_{31} = (3)(2) + (1)(1) + (0)(0) = 7$. The first layer, for instance, is $(1, 0, 3)'(2, 1, 0)$.

```python
A = np.array([[2, 1], [0, 3]])
B = np.array([[1, 4], [2, -1]])
print(A @ B)
print(B @ A)


def view_entry(A, B):
    return np.array([[A[i, :] @ B[:, j] for j in range(B.shape[1])]
                     for i in range(A.shape[0])])


def view_columns(A, B):
    return np.column_stack([A @ B[:, j] for j in range(B.shape[1])])


def view_rows(A, B):
    return np.vstack([A[i, :] @ B for i in range(A.shape[0])])


def view_outer(A, B):
    return sum(np.outer(A[:, k], B[k, :]) for k in range(A.shape[1]))


rng = np.random.default_rng(2)
P = rng.integers(-3, 4, size=(4, 3))
Q = rng.integers(-3, 4, size=(3, 5))
R = rng.integers(-3, 4, size=(5, 2))
views = (view_entry, view_columns, view_rows, view_outer)
print([np.array_equal(f(P, Q), P @ Q) for f in views])
print(np.array_equal((P @ Q) @ R, P @ (Q @ R)))
print(np.array_equal((P @ Q).T, Q.T @ P.T))

A33 = np.array([[1, 0, 2], [0, 1, 1], [3, 1, 0]])
B33 = np.array([[2, 1, 0], [1, 0, 1], [0, 3, 1]])
print(A33 @ B33)
```

The four functions are Theorem 2.17 in code, and the check on random integer matrices ($4 \times 3$ times $3 \times 5$) confirms that all agree with `@`. The last four lines preview Theorem 2.20 below and reproduce Example 2.19. Integers keep the comparisons exact.

### 2.4.1 Why Order Matters

The code printed $\mathbf{A}\mathbf{B} = \begin{bmatrix} 4 & 7 \\ 6 & -3 \end{bmatrix}$ and $\mathbf{B}\mathbf{A} = \begin{bmatrix} 2 & 13 \\ 4 & -1 \end{bmatrix}$, so multiplication of matrices is not commutative. Sometimes only one order is defined: a $2 \times 3$ matrix times a $3 \times 4$ matrix exists, and the reverse does not. When both exist they can have different sizes, as in $(2 \times 3)(3 \times 2)$ against $(3 \times 2)(2 \times 3)$, and even for square matrices of one size they usually differ.

The reason is that a product is a composition of functions. By view 2, the matrix $\mathbf{A}\mathbf{B}$ sends $\mathbf{x}$ to $\mathbf{A}(\mathbf{B}\mathbf{x})$: first $\mathbf{B}$ acts, then $\mathbf{A}$, and doing two things in the other order usually gives a different result.

Two more habits of ordinary arithmetic fail. The product of two nonzero matrices can be the zero matrix: with $\mathbf{A} = \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}$ and $\mathbf{B} = \begin{bmatrix} 0 & 0 \\ 0 & 1 \end{bmatrix}$, every dot product of a row of $\mathbf{A}$ with a column of $\mathbf{B}$ is zero, so $\mathbf{A}\mathbf{B} = \mathbf{O}$. Consequently $\mathbf{A}\mathbf{B} = \mathbf{A}\mathbf{C}$ does not let us cancel $\mathbf{A}$ and conclude $\mathbf{B} = \mathbf{C}$. Chapter 3 shows when cancellation is allowed.

### 2.4.2 The Rules That Do Hold

What survives is enough to compute with.

**Theorem 2.20 (Rules for matrix products).** Whenever the sizes make the products defined, and $c$ is a scalar:

1. $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$ (associativity).
2. $\mathbf{A}(\mathbf{B} + \mathbf{C}) = \mathbf{A}\mathbf{B} + \mathbf{A}\mathbf{C}$ and $(\mathbf{A} + \mathbf{B})\mathbf{C} = \mathbf{A}\mathbf{C} + \mathbf{B}\mathbf{C}$.
3. $c(\mathbf{A}\mathbf{B}) = (c\mathbf{A})\mathbf{B} = \mathbf{A}(c\mathbf{B})$.
4. $(\mathbf{A}\mathbf{B})' = \mathbf{B}'\mathbf{A}'$.

*Proof.* Let $\mathbf{A}$ be $m \times n$, $\mathbf{B}$ be $n \times p$, and $\mathbf{C}$ be $p \times q$. For rule 1, the $(i, l)$ entries of the two sides are

$$
\begin{aligned}
((\mathbf{A}\mathbf{B})\mathbf{C})_{il} &= \sum_{j=1}^p \Bigl(\sum_{k=1}^n a_{ik}b_{kj}\Bigr)c_{jl} = \sum_{j=1}^p\sum_{k=1}^n a_{ik}b_{kj}c_{jl} \\
(\mathbf{A}(\mathbf{B}\mathbf{C}))_{il} &= \sum_{k=1}^n a_{ik}\Bigl(\sum_{j=1}^p b_{kj}c_{jl}\Bigr) = \sum_{k=1}^n\sum_{j=1}^p a_{ik}b_{kj}c_{jl}
\end{aligned}
$$

and the two double sums are equal because a finite sum can be added in either order. Rules 2 and 3 compare entries in the same way, using $\sum_k a_{ik}(b_{kj} + c_{kj}) = \sum_k a_{ik}b_{kj} + \sum_k a_{ik}c_{kj}$ for rule 2. For rule 4, the $(i, j)$ entry of $(\mathbf{A}\mathbf{B})'$ is $\sum_k a_{jk}b_{ki}$, which is the $(i, j)$ entry of $\mathbf{B}'\mathbf{A}'$.

$\square$

Associativity makes $\mathbf{A}\mathbf{B}\mathbf{C}$ unambiguous, and it is why composing functions and multiplying matrices agree: $(\mathbf{A}\mathbf{B})\mathbf{x} = \mathbf{A}(\mathbf{B}\mathbf{x})$ for every vector $\mathbf{x}$. Rule 4 reverses the order and extends to longer products (Exercise 2.8). For a square matrix $\mathbf{A}$ we write $\mathbf{A}^2 = \mathbf{A}\mathbf{A}$ and $\mathbf{A}^k$ for the product of $k$ copies.

**Definition 2.21 (Identity matrix).** The *identity matrix* $\mathbf{I}_n$ is the $n \times n$ matrix with 1 in every diagonal position and 0 elsewhere. Its columns are $\mathbf{e}_1, \dots, \mathbf{e}_n$. The subscript is dropped when the size is clear.

For any $m \times n$ matrix $\mathbf{A}$ we have $\mathbf{A}\mathbf{I}_n = \mathbf{A}$ and $\mathbf{I}_m\mathbf{A} = \mathbf{A}$. The first holds because column $j$ of $\mathbf{A}\mathbf{I}_n$ is $\mathbf{A}\mathbf{e}_j = \mathbf{a}_{\ast j}$ by Theorem 2.12, and the second follows by transposing the first, since $\mathbf{I}' = \mathbf{I}$. The identity does for matrices what the number 1 does for numbers.

### 2.4.3 The Gram Matrix of a Design

Now the statistics link. For a matrix $\mathbf{X}$ with columns $\mathbf{x}_{\ast 1}, \dots, \mathbf{x}_{\ast p}$, the product $\mathbf{X}'\mathbf{X}$ multiplies the rows $\mathbf{x}_{\ast i}'$ of $\mathbf{X}'$ against the columns $\mathbf{x}_{\ast j}$ of $\mathbf{X}$, so by view 1 its $(i, j)$ entry is the dot product $\mathbf{x}_{\ast i}'\mathbf{x}_{\ast j}$. It collects the dot products of all pairs of columns, and it is called the *Gram matrix* of the columns.

**Theorem 2.22 (The Gram matrix).** For any $n \times p$ matrix $\mathbf{X}$, the matrix $\mathbf{X}'\mathbf{X}$ is $p \times p$ and symmetric, its $(i, j)$ entry is $\mathbf{x}_{\ast i}'\mathbf{x}_{\ast j}$, its diagonal entries are the squared lengths $\lVert\mathbf{x}_{\ast j}\rVert^2$, and

$$
\mathbf{X}'\mathbf{X} = \sum_{i=1}^n \mathbf{x}_{i\ast}\mathbf{x}_{i\ast}'
$$

is the sum over the $n$ subjects of the outer products of their rows. The matrix $\mathbf{X}\mathbf{X}'$ is $n \times n$ and symmetric, with $(i, j)$ entry $\mathbf{x}_{i\ast}'\mathbf{x}_{j\ast}$.

*Proof.* The size and the $(i, j)$ entry come from view 1, and the diagonal entry is $\mathbf{x}_{\ast j}'\mathbf{x}_{\ast j} = \lVert\mathbf{x}_{\ast j}\rVert^2$. Symmetry follows from rule 4 of Theorem 2.20: $(\mathbf{X}'\mathbf{X})' = \mathbf{X}'(\mathbf{X}')' = \mathbf{X}'\mathbf{X}$. For the sum, apply view 4 to $\mathbf{X}'\mathbf{X}$: the columns of $\mathbf{X}'$ are the vectors $\mathbf{x}_{i\ast}$ and the rows of $\mathbf{X}$ are $\mathbf{x}_{i\ast}'$, so the product is $\sum_i \mathbf{x}_{i\ast}\mathbf{x}_{i\ast}'$. The statements about $\mathbf{X}\mathbf{X}'$ follow with $\mathbf{X}'$ in place of $\mathbf{X}$.

$\square$

**Example 2.23 (The Gram matrix of the five-student design).** For the design matrix of Example 2.15 the columns are $\mathbf{1}$ and $\mathbf{x}$, and the dot products are $\mathbf{1}'\mathbf{1} = 5$, $\mathbf{1}'\mathbf{x} = 2 + 3 + 5 + 6 + 9 = 25$, and $\mathbf{x}'\mathbf{x} = 4 + 9 + 25 + 36 + 81 = 155$. So $\mathbf{X}'\mathbf{X} = \begin{bmatrix} 5 & 25 \\ 25 & 155 \end{bmatrix}$. The same matrix is the sum over students of the outer products of the rows $(1, h)'$:

$$
\begin{bmatrix} 1 & 2 \\ 2 & 4 \end{bmatrix}
+ \begin{bmatrix} 1 & 3 \\ 3 & 9 \end{bmatrix}
+ \begin{bmatrix} 1 & 5 \\ 5 & 25 \end{bmatrix}
+ \begin{bmatrix} 1 & 6 \\ 6 & 36 \end{bmatrix}
+ \begin{bmatrix} 1 & 9 \\ 9 & 81 \end{bmatrix}
= \begin{bmatrix} 5 & 25 \\ 25 & 155 \end{bmatrix}
$$

Its entries are the number of students, the total hours, and the total squared hours. The scores enter through $\mathbf{X}'\mathbf{y} = (\mathbf{1}'\mathbf{y}, \mathbf{x}'\mathbf{y})' = (340, 1824)'$, where $\mathbf{x}'\mathbf{y} = 120 + 165 + 360 + 396 + 783 = 1824$.

In Section 1.5 the best multiple of one vector $\mathbf{x}$ used the weight $\mathbf{x}'\mathbf{y}/\mathbf{x}'\mathbf{x}$, a ratio of two dot products. With several columns, $\mathbf{X}'\mathbf{X}$ takes the place of $\mathbf{x}'\mathbf{x}$ and $\mathbf{X}'\mathbf{y}$ takes the place of $\mathbf{x}'\mathbf{y}$. Chapter 10 shows that the best weights solve $\mathbf{X}'\mathbf{X}\,\mathbf{c} = \mathbf{X}'\mathbf{y}$, and Chapter 3 teaches how to solve such systems. The library answer is $\mathbf{c} = (47.333, 4.133)'$, and the slope $4.133 = 124/30$ is the number found by projection in Section 1.5.

```python
y = score
G = Xd.T @ Xd
print(G, Xd.T @ y, sep="\n")
rows_sum = sum(np.outer(r, r) for r in Xd)
print(np.allclose(rows_sum, G), np.allclose(G, G.T))
print(np.linalg.solve(G, Xd.T @ y))
print(Xd @ Xd.T)
```

The last line prints the $5 \times 5$ matrix $\mathbf{X}\mathbf{X}'$, whose $(i, j)$ entry is $1 + h_ih_j$, the dot product of the rows of students $i$ and $j$.

---

## 2.5 Partitioned Matrices

A design matrix is a column of ones followed by predictor columns. Cutting a matrix into such blocks and multiplying the blocks as if they were entries saves work and exposes structure.

A *partition* of a matrix cuts the rows into groups of consecutive rows and the columns into groups of consecutive columns. The pieces are *blocks*, and $\mathbf{A}_{ij}$ denotes the block in block-row $i$ and block-column $j$:

$$
\mathbf{A} = \begin{bmatrix} \mathbf{A}_{11} & \mathbf{A}_{12} \\ \mathbf{A}_{21} & \mathbf{A}_{22} \end{bmatrix}
$$

Cutting into single columns gives $\begin{bmatrix} \mathbf{a}_{\ast 1} & \cdots & \mathbf{a}_{\ast n} \end{bmatrix}$, and cutting into single rows gives a stack of the $\mathbf{a}_{i\ast}'$. Two partitioned matrices are *conformable for multiplication* if the groups of columns of the first have the same sizes as the groups of rows of the second.

**Theorem 2.24 (Block multiplication).** Let $\mathbf{A}$ and $\mathbf{B}$ be partitioned so that they are conformable for multiplication, with blocks $\mathbf{A}_{ij}$ and $\mathbf{B}_{jk}$. Then the blocks of $\mathbf{A}\mathbf{B}$ are

$$
(\mathbf{A}\mathbf{B})_{ik} = \sum_j \mathbf{A}_{ij}\mathbf{B}_{jk}
$$

that is, blocks multiply by the rule for entries, with block products in place of products of numbers.

*Proof.* Take the entry of $\mathbf{A}\mathbf{B}$ in a row $r$ of block-row $i$ and a column $s$ of block-column $k$. By Definition 2.16 it is $\sum_l a_{rl}b_{ls}$. Split the index $l$ into the groups of columns of $\mathbf{A}$, which are also the groups of rows of $\mathbf{B}$:

$$
\sum_l a_{rl}b_{ls} = \sum_j \Bigl(\sum_{l \text{ in group } j} a_{rl}b_{ls}\Bigr)
$$

The inner sum is the entry of $\mathbf{A}_{ij}\mathbf{B}_{jk}$ in the position that row $r$ and column $s$ occupy within block $(i, k)$, because it is the dot product of the part of row $r$ lying in $\mathbf{A}_{ij}$ with the part of column $s$ lying in $\mathbf{B}_{jk}$. Summing over $j$ gives the matching entry of $\sum_j \mathbf{A}_{ij}\mathbf{B}_{jk}$.

$\square$

The four views of Section 2.4 are the extreme cases: cutting $\mathbf{A}$ into columns and $\mathbf{B}$ into rows gives view 4, cutting $\mathbf{B}$ into columns gives view 2, and cutting $\mathbf{A}$ into rows gives view 3.

**Example 2.25 (A $4 \times 4$ product by blocks).** Partition into $2 \times 2$ blocks

$$
\mathbf{A} = \begin{bmatrix}
1 & 0 & 2 & 1 \\ 0 & 1 & 0 & 3 \\ 0 & 0 & 1 & 1 \\ 0 & 0 & 0 & 2
\end{bmatrix}
= \begin{bmatrix} \mathbf{I} & \mathbf{A}_{12} \\ \mathbf{O} & \mathbf{A}_{22} \end{bmatrix},
\qquad
\mathbf{B} = \begin{bmatrix}
2 & 1 & 0 & 0 \\ 1 & 0 & 0 & 0 \\ 0 & 0 & 1 & 2 \\ 0 & 0 & 3 & 1
\end{bmatrix}
= \begin{bmatrix} \mathbf{B}_{11} & \mathbf{O} \\ \mathbf{O} & \mathbf{B}_{22} \end{bmatrix}
$$

with $\mathbf{A}_{12} = \begin{bmatrix} 2 & 1 \\ 0 & 3 \end{bmatrix}$, $\mathbf{A}_{22} = \begin{bmatrix} 1 & 1 \\ 0 & 2 \end{bmatrix}$, $\mathbf{B}_{11} = \begin{bmatrix} 2 & 1 \\ 1 & 0 \end{bmatrix}$, and $\mathbf{B}_{22} = \begin{bmatrix} 1 & 2 \\ 3 & 1 \end{bmatrix}$. By Theorem 2.24, $\mathbf{A}\mathbf{B}$ has blocks $\mathbf{B}_{11}$, $\mathbf{A}_{12}\mathbf{B}_{22}$, $\mathbf{O}$, and $\mathbf{A}_{22}\mathbf{B}_{22}$, because the products with $\mathbf{I}$ and $\mathbf{O}$ collapse. Only two small products remain: $\mathbf{A}_{12}\mathbf{B}_{22} = \begin{bmatrix} 5 & 5 \\ 9 & 3 \end{bmatrix}$ and $\mathbf{A}_{22}\mathbf{B}_{22} = \begin{bmatrix} 4 & 3 \\ 6 & 2 \end{bmatrix}$. Therefore

$$
\mathbf{A}\mathbf{B} = \begin{bmatrix} 2 & 1 & 5 & 5 \\ 1 & 0 & 9 & 3 \\ 0 & 0 & 4 & 3 \\ 0 & 0 & 6 & 2 \end{bmatrix}
$$

Zero and identity blocks turn a $4 \times 4$ product into two $2 \times 2$ products. In the same way, the product of two block diagonal matrices is block diagonal, with the diagonal blocks multiplied separately. Chapter 4 uses blocks to eliminate variables a group at a time.

**Example 2.26 (The Gram matrix by blocks).** Write a design matrix as $\mathbf{X} = \begin{bmatrix} \mathbf{1} & \mathbf{X}_2 \end{bmatrix}$, a column of ones followed by an $n \times (p - 1)$ block of predictors. Then $\mathbf{X}' = \begin{bmatrix} \mathbf{1}' \\ \mathbf{X}_2' \end{bmatrix}$ and, by Theorem 2.24,

$$
\mathbf{X}'\mathbf{X} = \begin{bmatrix} \mathbf{1}'\mathbf{1} & \mathbf{1}'\mathbf{X}_2 \\ \mathbf{X}_2'\mathbf{1} & \mathbf{X}_2'\mathbf{X}_2 \end{bmatrix}
= \begin{bmatrix} n & \mathbf{1}'\mathbf{X}_2 \\ \mathbf{X}_2'\mathbf{1} & \mathbf{X}_2'\mathbf{X}_2 \end{bmatrix}
$$

The top-left entry is the number of subjects, and the rest of the first row holds the column sums of the predictors, as in Example 2.23. If we center the hours first, replacing $\mathbf{x}$ by $\mathbf{x}_c = (-3, -2, 0, 1, 4)'$, the column sum vanishes and the matrix becomes block diagonal:

$$
\begin{bmatrix} \mathbf{1} & \mathbf{x}_c \end{bmatrix}'\begin{bmatrix} \mathbf{1} & \mathbf{x}_c \end{bmatrix} = \begin{bmatrix} 5 & 0 \\ 0 & 30 \end{bmatrix}
$$

The entry 30 is $\lVert\mathbf{x}_c\rVert^2$, computed in Section 1.4.3. Centering makes the column of ones orthogonal to the predictor, and Chapter 10 uses this to separate the intercept from the slope.

```python
A1 = np.array([[1, 0, 2, 1], [0, 1, 0, 3], [0, 0, 1, 1], [0, 0, 0, 2]])
B1 = np.array([[2, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 2], [0, 0, 3, 1]])
A12, A22 = A1[:2, 2:], A1[2:, 2:]
B11, B22 = B1[:2, :2], B1[2:, 2:]
top = np.hstack([B11, A12 @ B22])
bottom = np.hstack([np.zeros((2, 2), dtype=int), A22 @ B22])
blocks = np.vstack([top, bottom])
print(blocks)
print(np.array_equal(blocks, A1 @ B1))

xc = hours - hours.mean()
Xc = np.column_stack([np.ones(5), xc])
print(Xc.T @ Xc)
```

Slicing, as in `A1[:2, 2:]`, picks out a block. The code assembles $\mathbf{A}\mathbf{B}$ from the block formulas.

---

## 2.6 The Trace of a Square Matrix

The diagonal entries of a square matrix are easy to read, and their sum has a name. In statistics, the trace measures total variance (summing the variances along the diagonal of a covariance matrix), equals the sum of the eigenvalues (Chapter 15), and powers the "trace trick" for expectations of quadratic forms (Chapter 23).

**Definition 2.27 (Trace).** The *trace* of an $n \times n$ matrix $\mathbf{A}$ is the sum of its diagonal entries,

$$
\operatorname{tr}(\mathbf{A}) = a_{11} + a_{22} + \cdots + a_{nn} = \sum_{i=1}^n a_{ii}
$$

The trace is defined for square matrices only. For $\mathbf{A} = \begin{bmatrix} 2 & 5 \\ -1 & 4 \end{bmatrix}$ it is $2 + 4 = 6$, and $\operatorname{tr}(\mathbf{I}_n) = n$. Although the trace looks at only $n$ of the $n^2$ entries, it lets us swap the factors of a product, even when the two products have different sizes.

**Theorem 2.28 (Properties of the trace).** Let $c$ be a scalar.

1. For square matrices $\mathbf{A}$ and $\mathbf{B}$ of the same size, $\operatorname{tr}(\mathbf{A} + \mathbf{B}) = \operatorname{tr}(\mathbf{A}) + \operatorname{tr}(\mathbf{B})$ and $\operatorname{tr}(c\mathbf{A}) = c\operatorname{tr}(\mathbf{A})$.
2. For a square matrix $\mathbf{A}$, $\operatorname{tr}(\mathbf{A}') = \operatorname{tr}(\mathbf{A})$.
3. (Cyclic property) If $\mathbf{A}$ is $m \times n$ and $\mathbf{B}$ is $n \times m$, then $\operatorname{tr}(\mathbf{A}\mathbf{B}) = \operatorname{tr}(\mathbf{B}\mathbf{A})$.
4. If $\mathbf{A}\mathbf{B}\mathbf{C}$ is a square matrix, then $\operatorname{tr}(\mathbf{A}\mathbf{B}\mathbf{C}) = \operatorname{tr}(\mathbf{B}\mathbf{C}\mathbf{A}) = \operatorname{tr}(\mathbf{C}\mathbf{A}\mathbf{B})$.

*Proof.* Rules 1 and 2 follow from the definition: the diagonal of $\mathbf{A} + \mathbf{B}$ has entries $a_{ii} + b_{ii}$, the diagonal of $c\mathbf{A}$ has entries $c\,a_{ii}$, and $\mathbf{A}'$ has the same diagonal as $\mathbf{A}$. For rule 3, the matrix $\mathbf{A}\mathbf{B}$ is $m \times m$ with diagonal entries $(\mathbf{A}\mathbf{B})_{ii} = \sum_{k=1}^n a_{ik}b_{ki}$, and $\mathbf{B}\mathbf{A}$ is $n \times n$ with diagonal entries $(\mathbf{B}\mathbf{A})_{kk} = \sum_{i=1}^m b_{ki}a_{ik}$. Then

$$
\begin{aligned}
\operatorname{tr}(\mathbf{A}\mathbf{B}) &= \sum_{i=1}^m \sum_{k=1}^n a_{ik}b_{ki} \\
&= \sum_{k=1}^n \sum_{i=1}^m b_{ki}a_{ik} \\
&= \sum_{k=1}^n (\mathbf{B}\mathbf{A})_{kk} = \operatorname{tr}(\mathbf{B}\mathbf{A})
\end{aligned}
$$

where the second line reorders a finite double sum and uses $a_{ik}b_{ki} = b_{ki}a_{ik}$. For rule 4, apply rule 3 to the factors $\mathbf{A}$ and $\mathbf{B}\mathbf{C}$ to get $\operatorname{tr}(\mathbf{A}(\mathbf{B}\mathbf{C})) = \operatorname{tr}((\mathbf{B}\mathbf{C})\mathbf{A})$, the first equality. Apply rule 3 to the factors $\mathbf{B}$ and $\mathbf{C}\mathbf{A}$ to get $\operatorname{tr}(\mathbf{B}(\mathbf{C}\mathbf{A})) = \operatorname{tr}((\mathbf{C}\mathbf{A})\mathbf{B})$, the second.

$\square$

The word "cyclic" says what rule 4 allows: moving the first factor to the back, which rotates the product. It does not allow arbitrary reordering, and Exercise 2.11 gives a case where $\operatorname{tr}(\mathbf{A}\mathbf{B}\mathbf{C}) \ne \operatorname{tr}(\mathbf{A}\mathbf{C}\mathbf{B})$. Rule 3 also gives, for $\mathbf{u}, \mathbf{v} \in \mathbb{R}^n$, the identity $\operatorname{tr}(\mathbf{u}\mathbf{v}') = \operatorname{tr}(\mathbf{v}'\mathbf{u}) = \mathbf{v}'\mathbf{u}$, since the trace of a $1 \times 1$ matrix is its single entry.

**Example 2.29 (Two ways to total the squares).** For any $n \times p$ matrix $\mathbf{X}$, the diagonal entries of $\mathbf{X}'\mathbf{X}$ are $\lVert\mathbf{x}_{\ast j}\rVert^2$ (Theorem 2.22), so $\operatorname{tr}(\mathbf{X}'\mathbf{X})$ is the sum of the squares of all the entries of $\mathbf{X}$, added column by column. The diagonal entries of $\mathbf{X}\mathbf{X}'$ are $\lVert\mathbf{x}_{i\ast}\rVert^2$, so $\operatorname{tr}(\mathbf{X}\mathbf{X}')$ adds the same squares row by row. The cyclic property says the two totals agree. For the five-student design, $\operatorname{tr}(\mathbf{X}'\mathbf{X}) = 5 + 155 = 160$, and the diagonal of $\mathbf{X}\mathbf{X}'$ is $(5, 10, 26, 37, 82)$, which also adds to 160.

When the columns of $\mathbf{X}$ have been centered, $\operatorname{tr}(\mathbf{X}'\mathbf{X})/(n - 1)$ is the sum of the sample variances of the columns, the *total variance* of the data. Chapter 16 shows that principal components divide this total into pieces, and the trace is the quantity that the division preserves.

```python
rng = np.random.default_rng(3)
P = rng.normal(size=(3, 5))
Q = rng.normal(size=(5, 3))
print(np.trace(P @ Q), np.trace(Q @ P))
Z = rng.normal(size=(3, 3))
print(np.isclose(np.trace(P @ Q @ Z), np.trace(Q @ Z @ P)))
print(np.trace(Xd.T @ Xd), np.trace(Xd @ Xd.T), np.sum(Xd ** 2))
```

The code checks the cyclic property for a $3 \times 3$ and a $5 \times 5$ product, a three-factor shift, and Example 2.29.

---

## 2.7 Special Matrices

A handful of matrix shapes appear so often that they have names. Figure 2.2 shows the pattern of nonzero entries of six of them.

![Figure 2.2. Patterns of nonzero entries (dark squares) in six $8 \times 8$ matrices: diagonal, lower triangular, permutation, tridiagonal, upper Hessenberg, and a sparse matrix with a few scattered entries. Light squares are zeros.](../figures/ch02/fig_2_2_patterns.png)

### 2.7.1 Diagonal Matrices

**Definition 2.30 (Diagonal matrix).** A square matrix $\mathbf{D}$ is *diagonal* if $d_{ij} = 0$ whenever $i \ne j$. We write $\mathbf{D} = \operatorname{diag}(d_1, \dots, d_n)$ for the diagonal matrix with $d_1, \dots, d_n$ down the diagonal.

Diagonal matrices scale.

**Theorem 2.31 (Scaling by a diagonal matrix).** Let $\mathbf{D} = \operatorname{diag}(d_1, \dots, d_n)$, let $\mathbf{A}$ be $n \times p$, and let $\mathbf{B}$ be $m \times n$. Then $\mathbf{D}\mathbf{A}$ is $\mathbf{A}$ with row $i$ multiplied by $d_i$, and $\mathbf{B}\mathbf{D}$ is $\mathbf{B}$ with column $j$ multiplied by $d_j$. The product of two diagonal matrices of the same size is diagonal, with entries $d_if_i$ if the second has diagonal entries $f_i$, and the order does not matter.

*Proof.* By view 3 of Theorem 2.17, row $i$ of $\mathbf{D}\mathbf{A}$ is $d_i\,\mathbf{e}_i'\mathbf{A} = d_i\,\mathbf{a}_{i\ast}'$. By view 2, column $j$ of $\mathbf{B}\mathbf{D}$ is $\mathbf{B}(d_j\,\mathbf{e}_j) = d_j\,\mathbf{b}_{\ast j}$. For two diagonal matrices, scaling row $i$ of the second by $d_i$ gives entries $d_if_i$, an expression symmetric in $d_i$ and $f_i$.

$\square$

The statistics link is a change of units. If the columns of $\mathbf{X}$ are variables, then $\mathbf{X}\mathbf{D}$ rescales variable $j$ by $d_j$: for the five students, $\mathbf{X}\operatorname{diag}(1, 60)$ replaces hours by minutes. Multiplying on the left, $\mathbf{D}\mathbf{X}$ weights the subjects.

### 2.7.2 Triangular Matrices

**Definition 2.32 (Triangular matrix).** A square matrix is *lower triangular* if all entries above the diagonal are zero ($l_{ij} = 0$ for $i < j$), and *upper triangular* if all entries below the diagonal are zero ($u_{ij} = 0$ for $i > j$). We use $\mathbf{L}$ for a lower triangular and $\mathbf{U}$ for an upper triangular matrix.

The transpose of a lower triangular matrix is upper triangular, and the other way around. Triangular matrices are the output of elimination in Chapters 3 and 4.

**Theorem 2.33 (Products of triangular matrices).** The product of two lower triangular $n \times n$ matrices $\mathbf{L}_1$ and $\mathbf{L}_2$ is lower triangular, and its diagonal entries are the products of the diagonal entries. The same holds for upper triangular matrices.

*Proof.* The $(i, j)$ entry of $\mathbf{L}_1\mathbf{L}_2$ is $\sum_{k=1}^n (\mathbf{L}_1)_{ik}(\mathbf{L}_2)_{kj}$. A term can be nonzero only if $k \le i$ (so that $(\mathbf{L}_1)_{ik}$ is possibly nonzero) and $j \le k$ (so that $(\mathbf{L}_2)_{kj}$ is). For $i < j$ no $k$ satisfies $j \le k \le i$, so every term vanishes. For $i = j$ only $k = i$ survives, giving $(\mathbf{L}_1)_{ii}(\mathbf{L}_2)_{ii}$. For upper triangular matrices, $\mathbf{U}_1\mathbf{U}_2 = (\mathbf{U}_2'\mathbf{U}_1')'$ by Theorem 2.20, a transpose of a product of lower triangular matrices.

$\square$

### 2.7.3 Permutation Matrices

A *permutation* of $1, \dots, n$ is a rearrangement of these numbers, a one-to-one map $\tau$ from $\{1, \dots, n\}$ to itself.

**Definition 2.34 (Permutation matrix).** The *permutation matrix* $\boldsymbol{\Pi}$ of a permutation $\tau$ is the $n \times n$ matrix whose row $i$ is $\mathbf{e}_{\tau(i)}'$. Each row and each column of $\boldsymbol{\Pi}$ contains exactly one 1, and every other entry is 0.

For $\tau(1) = 2$, $\tau(2) = 3$, $\tau(3) = 1$, the matrix and its action on a vector are

$$
\boldsymbol{\Pi} = \begin{bmatrix} 0 & 1 & 0 \\ 0 & 0 & 1 \\ 1 & 0 & 0 \end{bmatrix},
\qquad
\boldsymbol{\Pi}\begin{bmatrix} x_1 \\ x_2 \\ x_3 \end{bmatrix} = \begin{bmatrix} x_2 \\ x_3 \\ x_1 \end{bmatrix}
$$

By view 3, row $i$ of $\boldsymbol{\Pi}\mathbf{A}$ is row $\tau(i)$ of $\mathbf{A}$, so $\boldsymbol{\Pi}\mathbf{A}$ rearranges the rows of $\mathbf{A}$. By view 2, $\mathbf{A}\boldsymbol{\Pi}$ rearranges the columns.

**Theorem 2.35 (Permutation matrices).** For a permutation matrix $\boldsymbol{\Pi}$ we have $\boldsymbol{\Pi}'\boldsymbol{\Pi} = \mathbf{I}$, and the product of two permutation matrices of the same size is a permutation matrix.

*Proof.* The $(j, k)$ entry of $\boldsymbol{\Pi}'\boldsymbol{\Pi}$ is the dot product of columns $j$ and $k$ of $\boldsymbol{\Pi}$, which is the number of rows with a 1 in both columns. For $j \ne k$ no row has a 1 in two columns, so the entry is 0. For $j = k$ the entry counts the 1s in column $j$, which is exactly one. For the second claim, row $i$ of $\boldsymbol{\Pi}_1\boldsymbol{\Pi}_2$ is $\mathbf{e}_{\tau_1(i)}'\boldsymbol{\Pi}_2$, which is row $\tau_1(i)$ of $\boldsymbol{\Pi}_2$, namely $\mathbf{e}_{\tau_2(\tau_1(i))}'$. So $\boldsymbol{\Pi}_1\boldsymbol{\Pi}_2$ is the permutation matrix of the composed rearrangement $i \mapsto \tau_2(\tau_1(i))$.

$\square$

So $\boldsymbol{\Pi}'$ undoes $\boldsymbol{\Pi}$. Permutations will reorder rows during elimination (Chapter 4). In statistics they reorder subjects, and the Gram matrix does not care: $(\boldsymbol{\Pi}\mathbf{X})'(\boldsymbol{\Pi}\mathbf{X}) = \mathbf{X}'\boldsymbol{\Pi}'\boldsymbol{\Pi}\mathbf{X} = \mathbf{X}'\mathbf{X}$, so shuffling the students leaves $\mathbf{X}'\mathbf{X}$ unchanged.

### 2.7.4 Banded, Sparse, and Hessenberg Matrices

The last three families are described by where the zeros are.

A matrix is *banded* with bandwidth $k$ if $a_{ij} = 0$ whenever $\lvert i - j \rvert > k$: all nonzero entries lie within $k$ steps of the diagonal. Bandwidth 0 is diagonal, and bandwidth 1 is *tridiagonal*. The grid thread of this book, a one-dimensional heat problem, produces a tridiagonal matrix with 2 on the diagonal and $-1$ beside it, because each point on a rod interacts only with its two neighbours. It returns in Chapters 3, 4, 20, and 21.

A matrix is *sparse* when most of its entries are zero, so that a computer can store only the nonzero entries and their positions and skip the zeros when multiplying. Section 2.8 shows the saving for a tridiagonal matrix.

A square matrix is *upper Hessenberg* if $a_{ij} = 0$ whenever $i > j + 1$: all entries below the first subdiagonal are zero. Every upper triangular matrix is upper Hessenberg. Hessenberg matrices are the first stop in computing eigenvalues: Chapter 12 shows how to reach this form with orthogonal matrices.

```python
D = np.diag([1.0, 60.0])
print(Xd @ D)

perm = [4, 1, 2, 3, 0]
Pi = np.eye(5)[perm]
print(Pi)
print(np.allclose(Pi.T @ Pi, np.eye(5)))
print(np.allclose((Pi @ Xd).T @ (Pi @ Xd), Xd.T @ Xd))

Ltri = np.tril(np.arange(1.0, 10.0).reshape(3, 3))
L2 = Ltri @ Ltri
print(np.allclose(L2, np.tril(L2)), np.diag(L2), np.diag(Ltri) ** 2)
```

The matrix `np.eye(5)[perm]` has the rows of the identity in the order `perm`, a permutation matrix. The last line checks Theorem 2.33 for a square.

---

## 2.8 Python Lab

This lab covers the habits that keep matrix code correct, sparse storage, and the code for the two figures.

### 2.8.1 Shapes, `@`, and Broadcasting Pitfalls

Three behaviors of `NumPy` cause most early mistakes. First, `@` is the matrix product and `*` is the entry-by-entry product, which does not follow the rules of this chapter. Second, a one-dimensional array is neither a row nor a column: its transpose is itself, and `u @ v` for two such arrays is the dot product. For an outer product use `np.outer`, or give the arrays two dimensions. Third, `NumPy` adds arrays of different shapes by stretching ("broadcasting"), which can silently build a matrix where you expected a vector.

```python
A = np.array([[1, 2], [3, 4]])
Bm = np.array([[0, 1], [1, 0]])
print(A @ Bm)
print(A * Bm)

u = np.array([1.0, 2.0, 3.0])
v = np.array([4.0, 5.0, 6.0])
print(u @ v, u.T @ v, u.T.shape)
print(np.outer(u, v))
print(u.reshape(-1, 1) @ v.reshape(1, -1))

col = u.reshape(-1, 1)
print((col + v).shape, (u + v).shape)

d = np.array([10.0, 100.0])
M2 = np.array([[1.0, 2.0], [3.0, 4.0]])
print(np.diag(d) @ M2)
print(d.reshape(-1, 1) * M2)
print(d * M2)
print(M2 @ np.diag(d))
```

The line `col + v` adds a column of shape $(3, 1)$ to a vector of shape $(3,)$ and returns a $3 \times 3$ matrix, where `u + v` returns a vector. In the scaling lines, `np.diag(d) @ M2` scales the rows by $d_i$, and `d.reshape(-1, 1) * M2` does the same without building the diagonal matrix. The line `d * M2` stretches `d` across the columns, so it scales the columns, matching `M2 @ np.diag(d)`.

### 2.8.2 Sparse Storage (an Exception to the Library Rule)

For this subsection only, we import `scipy.sparse`, one of the two libraries the book allows in a limited way. `NumPy` has no sparse matrix type, so `scipy.sparse` is the right tool when most entries are zero.

A $2000 \times 2000$ tridiagonal matrix with 2 on the diagonal and $-1$ beside it has four million entries, and a dense array stores all of them at 8 bytes each. The compressed sparse row (CSR) format stores three arrays: the nonzero values read row by row, the column index of each, and the position where each row starts.

```python
from scipy import sparse

n = 2000
main = 2.0 * np.ones(n)
off = -1.0 * np.ones(n - 1)
Ts = sparse.diags([off, main, off], [-1, 0, 1], format="csr")
Td = Ts.toarray()
print(Ts.nnz, Td.size)
sparse_bytes = Ts.data.nbytes + Ts.indices.nbytes + Ts.indptr.nbytes
print(sparse_bytes, Td.nbytes)
vv = rng.normal(size=n)
print(np.allclose(Ts @ vv, Td @ vv))
Ts2 = Ts @ Ts
print(Ts2.nnz, np.allclose(Ts2.toarray(), Td @ Td))
```

The sparse format stores 5,998 values against 4,000,000 for the dense array, and uses 79,980 bytes against 32,000,000, which is under one percent of the memory. The sparse matrix-vector product agrees with the dense one. The square of the tridiagonal matrix has 9,994 nonzeros, on five diagonals: it has bandwidth 2, the general rule of Exercise 2.16.

### 2.8.3 Drawing the Figures

The code below draws Figures 2.1 and 2.2 and saves them in `figures/ch02/`.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

Path("figures/ch02").mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GRAY = "#1f77b4", "#d95f02", "#666666"


def arrow(ax, v, start=(0.0, 0.0), color=BLUE, label=None, ls="-",
          off=(0.1, 0.1)):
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


# Figure 2.1: a matrix as a function
Am = np.array([[2.0, 1.0], [0.0, 1.0]])
sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float).T
xpt = np.array([1.5, 1.0])
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
setup(axes[0], (-0.6, 2.4), (-0.6, 2.2), "Input: unit square")
axes[0].fill(sq[0], sq[1], color=GRAY, alpha=0.2)
arrow(axes[0], [1, 0], label="e1", off=(0.05, -0.35))
arrow(axes[0], [0, 1], label="e2", color=ORANGE, off=(-0.4, 0.05))
arrow(axes[0], xpt, label="x", color="black")
img = Am @ sq
setup(axes[1], (-0.6, 4.6), (-0.6, 2.2), "Output: image under A")
axes[1].fill(img[0], img[1], color=GRAY, alpha=0.2)
arrow(axes[1], Am[:, 0], label="a1", off=(0.05, -0.35))
arrow(axes[1], Am[:, 1], label="a2", color=ORANGE, off=(-0.1, 0.1))
arrow(axes[1], Am @ xpt, label="Ax", color="black")
arrow(axes[1], 1.5 * Am[:, 0], color=BLUE, ls="--")
arrow(axes[1], Am[:, 1], start=(3.0, 0.0), color=ORANGE, ls="--")
fig.tight_layout()
fig.savefig("figures/ch02/fig_2_1_map_of_plane.png", dpi=150)
plt.close(fig)

# Figure 2.2: patterns of special matrices
rng = np.random.default_rng(6)
m8 = 8
sparse8 = (rng.random((m8, m8)) < 0.12).astype(float)
pats = [("Diagonal", np.eye(m8)),
        ("Lower triangular", np.tril(np.ones((m8, m8)))),
        ("Permutation", np.eye(m8)[rng.permutation(m8)]),
        ("Tridiagonal", np.triu(np.tril(np.ones((m8, m8)), 1), -1)),
        ("Upper Hessenberg", np.triu(np.ones((m8, m8)), -1)),
        ("Sparse", sparse8)]
fig, axes = plt.subplots(2, 3, figsize=(9, 6))
for ax, (title, Mx) in zip(axes.ravel(), pats):
    ax.imshow(Mx != 0, cmap="Blues", vmin=0, vmax=1.5)
    ax.set_title(title, fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()
fig.savefig("figures/ch02/fig_2_2_patterns.png", dpi=150)
plt.close(fig)
```

Open the two PNG files in `figures/ch02/` and compare them with the text.

---

## Exercises

### Math Exercises

#### Warm-Up

**2.1.** Let $\mathbf{A} = \begin{bmatrix} 3 & -1 & 0 & 2 \\ 1 & 4 & 5 & -2 \\ 0 & 6 & 7 & 1 \end{bmatrix}$. State the size of $\mathbf{A}$ and the entry $a_{23}$. Write down $\mathbf{a}_{\ast 2}$, $\mathbf{a}_{3\ast}'$, and $\mathbf{A}'$, and give the size of $\mathbf{A}'$.

**2.2.** Let $\mathbf{A} = \begin{bmatrix} 1 & 2 & 3 \\ 0 & -1 & 4 \end{bmatrix}$ and $\mathbf{B} = \begin{bmatrix} 2 & 0 & -1 \\ 3 & 1 & 1 \end{bmatrix}$. Compute $2\mathbf{A} - 3\mathbf{B}$ and $(\mathbf{A} + \mathbf{B})'$, and check that $(\mathbf{A} + \mathbf{B})' = \mathbf{A}' + \mathbf{B}'$.

**2.3.** For $\mathbf{A} = \begin{bmatrix} 2 & 0 & 1 \\ 1 & 3 & -1 \\ 0 & 2 & 4 \end{bmatrix}$ and $\mathbf{x} = (1, 2, -1)'$, compute $\mathbf{A}\mathbf{x}$ twice: as a combination of the columns of $\mathbf{A}$, and as three dot products with its rows.

**2.4.** Let $\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$ and $\mathbf{B} = \begin{bmatrix} 0 & 1 \\ 5 & -2 \end{bmatrix}$. Compute $\mathbf{A}\mathbf{B}$ and $\mathbf{B}\mathbf{A}$ and say whether they are equal.

**2.5.** Let $\mathbf{A} = \begin{bmatrix} 1 & 0 & 2 \\ -1 & 3 & 1 \end{bmatrix}$ and $\mathbf{B} = \begin{bmatrix} 2 & 1 \\ 0 & 1 \\ 1 & -1 \end{bmatrix}$. Compute $\mathbf{A}\mathbf{B}$ and $\mathbf{B}\mathbf{A}$, state their sizes, and compute both traces. What do you observe?

#### Core

**2.6.** Four of the five students of Example 2.15, those who studied 2, 3, 5, and 9 hours, scored $\mathbf{y} = (60, 55, 72, 87)'$. Write the design matrix $\mathbf{X}$ for these four students, with a column of ones first. Compute $\mathbf{X}'\mathbf{X}$ and $\mathbf{X}'\mathbf{y}$ by hand, and verify that $\mathbf{X}'\mathbf{X}$ equals the sum of the outer products of the rows.

**2.7.** For $\mathbf{A} = \begin{bmatrix} 1 & 2 & 0 \\ 0 & 1 & 3 \\ 2 & 1 & 1 \end{bmatrix}$ and $\mathbf{B} = \begin{bmatrix} 1 & 0 & 2 \\ 3 & 1 & 0 \\ 0 & 2 & 1 \end{bmatrix}$, compute $\mathbf{A}\mathbf{B}$ four times: by entries, by columns, by rows, and as a sum of three outer products. Confirm that all four agree.

**2.8.** Prove that $(\mathbf{A}\mathbf{B}\mathbf{C})' = \mathbf{C}'\mathbf{B}'\mathbf{A}'$. Use it to show that if $\mathbf{B}$ is symmetric, then $\mathbf{A}'\mathbf{B}\mathbf{A}$ is symmetric for every $\mathbf{A}$ of a compatible size.

**2.9.** Let $\mathbf{A}$ be any $m \times n$ matrix. (a) Show that the $j$th diagonal entry of $\mathbf{A}'\mathbf{A}$ is $\lVert\mathbf{a}_{\ast j}\rVert^2$. (b) Prove that $\mathbf{A}'\mathbf{A} = \mathbf{O}$ if and only if $\mathbf{A} = \mathbf{O}$.

**2.10.** Partition $\mathbf{A} = \begin{bmatrix} 1 & 2 & 0 & 0 \\ 3 & 4 & 0 & 0 \\ 1 & 0 & 2 & 1 \\ 0 & 1 & 0 & 3 \end{bmatrix}$ and $\mathbf{B} = \begin{bmatrix} 1 & 0 & 1 & 1 \\ 0 & 1 & 2 & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}$ into $2 \times 2$ blocks. Use block multiplication to compute $\mathbf{A}\mathbf{B}$, and list the small products you needed.

**2.11.** Prove that $\operatorname{tr}(\mathbf{A}\mathbf{B}\mathbf{C}) = \operatorname{tr}(\mathbf{C}\mathbf{A}\mathbf{B})$ when $\mathbf{A}$ is $m \times n$, $\mathbf{B}$ is $n \times p$, and $\mathbf{C}$ is $p \times m$. Then take $\mathbf{A} = \begin{bmatrix} 0 & 1 \\ 0 & 0 \end{bmatrix}$, $\mathbf{B} = \begin{bmatrix} 0 & 0 \\ 1 & 0 \end{bmatrix}$, $\mathbf{C} = \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}$ and show that $\operatorname{tr}(\mathbf{A}\mathbf{B}\mathbf{C}) \ne \operatorname{tr}(\mathbf{A}\mathbf{C}\mathbf{B})$.

**2.12.** Let $\boldsymbol{\Pi}$ be the $4 \times 4$ permutation matrix with rows $\mathbf{e}_2', \mathbf{e}_4', \mathbf{e}_1', \mathbf{e}_3'$. Write it out, compute $\boldsymbol{\Pi}\mathbf{x}$ for $\mathbf{x} = (a, b, c, d)'$, and verify $\boldsymbol{\Pi}'\boldsymbol{\Pi} = \mathbf{I}$ by computing the dot products of its columns.

#### Stretch

**2.13.** (a) Find $2 \times 2$ matrices $\mathbf{A} \ne \mathbf{O}$ and $\mathbf{B} \ne \mathbf{O}$ with $\mathbf{A}\mathbf{B} = \mathbf{O}$. (b) Find $\mathbf{A}$, $\mathbf{B}$, $\mathbf{C}$ with $\mathbf{A}\mathbf{B} = \mathbf{A}\mathbf{C}$ but $\mathbf{B} \ne \mathbf{C}$. (c) Show that $(\mathbf{A} + \mathbf{B})^2 = \mathbf{A}^2 + 2\mathbf{A}\mathbf{B} + \mathbf{B}^2$ holds if and only if $\mathbf{A}\mathbf{B} = \mathbf{B}\mathbf{A}$.

**2.14.** Prove that there are no $n \times n$ matrices $\mathbf{A}$ and $\mathbf{B}$ with $\mathbf{A}\mathbf{B} - \mathbf{B}\mathbf{A} = \mathbf{I}_n$.

**2.15.** For $m \times n$ matrices $\mathbf{A}$ and $\mathbf{B}$, prove that $\operatorname{tr}(\mathbf{A}'\mathbf{B}) = \sum_{i=1}^m\sum_{j=1}^n a_{ij}b_{ij}$, the sum of products of matching entries. Deduce that $\operatorname{tr}(\mathbf{A}'\mathbf{A}) = 0$ only for $\mathbf{A} = \mathbf{O}$.

**2.16.** Suppose $\mathbf{A}$ and $\mathbf{B}$ are $n \times n$ with $a_{ij} = 0$ whenever $\lvert i - j \rvert > r$ and $b_{ij} = 0$ whenever $\lvert i - j \rvert > s$. Prove that $(\mathbf{A}\mathbf{B})_{ij} = 0$ whenever $\lvert i - j \rvert > r + s$. In particular, the product of two tridiagonal matrices has bandwidth at most 2.

**2.17.** Let $\mathbf{X}$ be an $n \times p$ design matrix with first column $\mathbf{1}$. (a) Show that if every other column of $\mathbf{X}$ has entries summing to zero, then $\mathbf{X}'\mathbf{X}$ is block diagonal with top-left block $n$. (b) A new subject with row $\mathbf{z}'$ is appended to $\mathbf{X}$, giving a matrix $\mathbf{X}_{\mathrm{new}}$ with $n + 1$ rows. Show that $\mathbf{X}_{\mathrm{new}}'\mathbf{X}_{\mathrm{new}} = \mathbf{X}'\mathbf{X} + \mathbf{z}\mathbf{z}'$. (c) For the five students, find $\mathbf{X}_{\mathrm{new}}'\mathbf{X}_{\mathrm{new}}$ when a sixth student studied 4 hours.

### Coding Exercises

**2.C1.** Write a function `product_by_views(A, B, view)` that computes $\mathbf{A}\mathbf{B}$ by entries, by columns, by rows, or by outer products, using only loops and `np.outer` (no `@` inside the function). Test it against `A @ B` for 20 random integer matrices of random sizes, using seed 12, and print how many of the 80 comparisons succeed.

**2.C2.** Using `scipy.sparse` (say so in a comment, as an exception to the library rule), build a $3000 \times 3000$ tridiagonal matrix with 4 on the diagonal and $-1$ beside it. Print its number of nonzeros and the memory used in CSR format and as a dense array. Multiply it by a random vector (seed 8) both ways and print the largest difference. Then count the nonzeros of the cube of the sparse matrix and say what bandwidth you find.

**2.C3.** Simulate a design matrix with $n = 200$ rows and three columns: a column of ones and two predictors drawn with `rng.normal` (seed 21). Compute the Gram matrix `G = X.T @ X`. Verify by code that `G` is symmetric, that `G[0, 0]` equals 200, that `G` equals the sum of the 200 outer products of the rows, and that `np.trace(G)` equals `np.sum(X ** 2)`. Then center the two predictors and show that the off-diagonal entries of the first row of `G` become zero to rounding error.

---

## What Comes Next

Matrices are now tables, lists of columns, and functions, and you can multiply them in four ways and in blocks. Chapter 3 turns to the question that Section 2.3 raised: given $\mathbf{A}$ and $\mathbf{b}$, which $\mathbf{x}$ satisfies $\mathbf{A}\mathbf{x} = \mathbf{b}$? The answer comes from elimination, whose row operations are the multiplications by matrices that view 3 of this chapter describes, and whose output is the triangular matrices of Section 2.7. In Chapter 10 the Gram matrix $\mathbf{X}'\mathbf{X}$ of Section 2.4 returns as the heart of least squares.
