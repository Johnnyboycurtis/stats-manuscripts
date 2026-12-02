# Solutions to Chapter 2

Worked solutions to the exercises of Chapter 2, in the same order as the exercises. Try each exercise before you read its solution. The code blocks check the hand computations and run top to bottom as one script.

## Math Exercises

### Warm-Up

**2.1.** The matrix has 3 rows and 4 columns, so its size is $3 \times 4$. The entry in row 2 and column 3 is $a_{23} = 5$. Column 2 is $\mathbf{a}_{\ast 2} = (-1, 4, 6)'$ and row 3 is $\mathbf{a}_{3\ast}' = \begin{bmatrix} 0 & 6 & 7 & 1 \end{bmatrix}$. The transpose turns the rows into columns:

$$
\mathbf{A}' = \begin{bmatrix} 3 & 1 & 0 \\ -1 & 4 & 6 \\ 0 & 5 & 7 \\ 2 & -2 & 1 \end{bmatrix}
$$

and its size is $4 \times 3$.

**2.2.** Entry by entry,

$$
2\mathbf{A} - 3\mathbf{B} = \begin{bmatrix} 2 & 4 & 6 \\ 0 & -2 & 8 \end{bmatrix} - \begin{bmatrix} 6 & 0 & -3 \\ 9 & 3 & 3 \end{bmatrix} = \begin{bmatrix} -4 & 4 & 9 \\ -9 & -5 & 5 \end{bmatrix}
$$

The sum is $\mathbf{A} + \mathbf{B} = \begin{bmatrix} 3 & 2 & 2 \\ 3 & 0 & 5 \end{bmatrix}$, so $(\mathbf{A} + \mathbf{B})' = \begin{bmatrix} 3 & 3 \\ 2 & 0 \\ 2 & 5 \end{bmatrix}$. On the other side,

$$
\mathbf{A}' + \mathbf{B}' = \begin{bmatrix} 1 & 0 \\ 2 & -1 \\ 3 & 4 \end{bmatrix} + \begin{bmatrix} 2 & 3 \\ 0 & 1 \\ -1 & 1 \end{bmatrix} = \begin{bmatrix} 3 & 3 \\ 2 & 0 \\ 2 & 5 \end{bmatrix}
$$

and the two agree.

**2.3.** As a combination of the columns,

$$
\mathbf{A}\mathbf{x} = 1\begin{bmatrix} 2 \\ 1 \\ 0 \end{bmatrix} + 2\begin{bmatrix} 0 \\ 3 \\ 2 \end{bmatrix} - 1\begin{bmatrix} 1 \\ -1 \\ 4 \end{bmatrix}
= \begin{bmatrix} 2 \\ 1 \\ 0 \end{bmatrix} + \begin{bmatrix} 0 \\ 6 \\ 4 \end{bmatrix} + \begin{bmatrix} -1 \\ 1 \\ -4 \end{bmatrix}
= \begin{bmatrix} 1 \\ 8 \\ 0 \end{bmatrix}
$$

As dot products with the rows, $(2)(1) + (0)(2) + (1)(-1) = 1$, $(1)(1) + (3)(2) + (-1)(-1) = 8$, and $(0)(1) + (2)(2) + (4)(-1) = 0$. Both give $(1, 8, 0)'$.

**2.4.** With $\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$ and $\mathbf{B} = \begin{bmatrix} 0 & 1 \\ 5 & -2 \end{bmatrix}$,

$$
\mathbf{A}\mathbf{B} = \begin{bmatrix} (1)(0) + (2)(5) & (1)(1) + (2)(-2) \\ (3)(0) + (4)(5) & (3)(1) + (4)(-2) \end{bmatrix} = \begin{bmatrix} 10 & -3 \\ 20 & -5 \end{bmatrix}
$$

$$
\mathbf{B}\mathbf{A} = \begin{bmatrix} (0)(1) + (1)(3) & (0)(2) + (1)(4) \\ (5)(1) + (-2)(3) & (5)(2) + (-2)(4) \end{bmatrix} = \begin{bmatrix} 3 & 4 \\ -1 & 2 \end{bmatrix}
$$

They are not equal.

**2.5.** The product $\mathbf{A}\mathbf{B}$ is $(2 \times 3)(3 \times 2) = 2 \times 2$:

$$
\mathbf{A}\mathbf{B} = \begin{bmatrix} (1)(2) + (0)(0) + (2)(1) & (1)(1) + (0)(1) + (2)(-1) \\ (-1)(2) + (3)(0) + (1)(1) & (-1)(1) + (3)(1) + (1)(-1) \end{bmatrix} = \begin{bmatrix} 4 & -1 \\ -1 & 1 \end{bmatrix}
$$

The product $\mathbf{B}\mathbf{A}$ is $(3 \times 2)(2 \times 3) = 3 \times 3$. Its rows are the combinations $2\,\mathbf{a}_{1\ast}' + 1\,\mathbf{a}_{2\ast}'$, $0\,\mathbf{a}_{1\ast}' + 1\,\mathbf{a}_{2\ast}'$, and $1\,\mathbf{a}_{1\ast}' - 1\,\mathbf{a}_{2\ast}'$ of the rows of $\mathbf{A}$ (view 3):

$$
\mathbf{B}\mathbf{A} = \begin{bmatrix} 1 & 3 & 5 \\ -1 & 3 & 1 \\ 2 & -3 & 1 \end{bmatrix}
$$

The traces are $\operatorname{tr}(\mathbf{A}\mathbf{B}) = 4 + 1 = 5$ and $\operatorname{tr}(\mathbf{B}\mathbf{A}) = 1 + 3 + 1 = 5$. The products have different sizes and different entries, and the traces are equal, as the cyclic property of the trace (Theorem 2.28) says.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)

A = np.array([[1, 2, 3], [0, -1, 4]])
B = np.array([[2, 0, -1], [3, 1, 1]])
print(2 * A - 3 * B)
print((A + B).T, np.array_equal((A + B).T, A.T + B.T))

A3 = np.array([[2, 0, 1], [1, 3, -1], [0, 2, 4]])
print(A3 @ np.array([1, 2, -1]))

A2 = np.array([[1, 2], [3, 4]])
B2 = np.array([[0, 1], [5, -2]])
print(A2 @ B2, B2 @ A2, sep="\n")

A5 = np.array([[1, 0, 2], [-1, 3, 1]])
B5 = np.array([[2, 1], [0, 1], [1, -1]])
print(A5 @ B5, B5 @ A5, sep="\n")
print(np.trace(A5 @ B5), np.trace(B5 @ A5))
```

### Core

**2.6.** The design matrix has a column of ones and the column of hours:

$$
\mathbf{X} = \begin{bmatrix} 1 & 2 \\ 1 & 3 \\ 1 & 5 \\ 1 & 9 \end{bmatrix}
$$

The entries of $\mathbf{X}'\mathbf{X}$ are the dot products of the columns: $\mathbf{1}'\mathbf{1} = 4$, $\mathbf{1}'\mathbf{x} = 2 + 3 + 5 + 9 = 19$, and $\mathbf{x}'\mathbf{x} = 4 + 9 + 25 + 81 = 119$. So $\mathbf{X}'\mathbf{X} = \begin{bmatrix} 4 & 19 \\ 19 & 119 \end{bmatrix}$. For the right-hand side, $\mathbf{1}'\mathbf{y} = 60 + 55 + 72 + 87 = 274$ and $\mathbf{x}'\mathbf{y} = 120 + 165 + 360 + 783 = 1428$, so $\mathbf{X}'\mathbf{y} = (274, 1428)'$. The sum of the outer products of the rows $(1, 2)'$, $(1, 3)'$, $(1, 5)'$, $(1, 9)'$ is

$$
\begin{bmatrix} 1 & 2 \\ 2 & 4 \end{bmatrix}
+ \begin{bmatrix} 1 & 3 \\ 3 & 9 \end{bmatrix}
+ \begin{bmatrix} 1 & 5 \\ 5 & 25 \end{bmatrix}
+ \begin{bmatrix} 1 & 9 \\ 9 & 81 \end{bmatrix}
= \begin{bmatrix} 4 & 19 \\ 19 & 119 \end{bmatrix}
$$

which equals $\mathbf{X}'\mathbf{X}$, as Theorem 2.22 says.

**2.7.** *By entries.* $(\mathbf{A}\mathbf{B})_{ij}$ is the dot product of row $i$ of $\mathbf{A}$ and column $j$ of $\mathbf{B}$. Row 1 of $\mathbf{A}$ is $(1, 2, 0)$ and the columns of $\mathbf{B}$ are $(1, 3, 0)'$, $(0, 1, 2)'$, $(2, 0, 1)'$, which gives $1 + 6 + 0 = 7$, $0 + 2 + 0 = 2$, $2 + 0 + 0 = 2$. Row 2, $(0, 1, 3)$, gives $0 + 3 + 0 = 3$, $0 + 1 + 6 = 7$, $0 + 0 + 3 = 3$. Row 3, $(2, 1, 1)$, gives $2 + 3 + 0 = 5$, $0 + 1 + 2 = 3$, $4 + 0 + 1 = 5$.

*By columns.* Column $j$ of $\mathbf{A}\mathbf{B}$ is a combination of the columns $(1, 0, 2)'$, $(2, 1, 1)'$, $(0, 3, 1)'$ of $\mathbf{A}$ with weights from column $j$ of $\mathbf{B}$. Column 1 has weights $(1, 3, 0)$: $1(1, 0, 2)' + 3(2, 1, 1)' = (7, 3, 5)'$. Column 2 has weights $(0, 1, 2)$: $(2, 1, 1)' + 2(0, 3, 1)' = (2, 7, 3)'$. Column 3 has weights $(2, 0, 1)$: $2(1, 0, 2)' + (0, 3, 1)' = (2, 3, 5)'$.

*By rows.* Row $i$ of $\mathbf{A}\mathbf{B}$ is a combination of the rows $(1, 0, 2)$, $(3, 1, 0)$, $(0, 2, 1)$ of $\mathbf{B}$ with weights from row $i$ of $\mathbf{A}$. Row 1 has weights $(1, 2, 0)$: $(1, 0, 2) + 2(3, 1, 0) = (7, 2, 2)$. Row 2 has weights $(0, 1, 3)$: $(3, 1, 0) + 3(0, 2, 1) = (3, 7, 3)$. Row 3 has weights $(2, 1, 1)$: $2(1, 0, 2) + (3, 1, 0) + (0, 2, 1) = (5, 3, 5)$.

*By outer products.* Each column of $\mathbf{A}$ goes against the matching row of $\mathbf{B}$:

$$
\begin{bmatrix} 1 \\ 0 \\ 2 \end{bmatrix}\begin{bmatrix} 1 & 0 & 2 \end{bmatrix}
+ \begin{bmatrix} 2 \\ 1 \\ 1 \end{bmatrix}\begin{bmatrix} 3 & 1 & 0 \end{bmatrix}
+ \begin{bmatrix} 0 \\ 3 \\ 1 \end{bmatrix}\begin{bmatrix} 0 & 2 & 1 \end{bmatrix}
= \begin{bmatrix} 1 & 0 & 2 \\ 0 & 0 & 0 \\ 2 & 0 & 4 \end{bmatrix}
+ \begin{bmatrix} 6 & 2 & 0 \\ 3 & 1 & 0 \\ 3 & 1 & 0 \end{bmatrix}
+ \begin{bmatrix} 0 & 0 & 0 \\ 0 & 6 & 3 \\ 0 & 2 & 1 \end{bmatrix}
$$

and the sum is again

$$
\mathbf{A}\mathbf{B} = \begin{bmatrix} 7 & 2 & 2 \\ 3 & 7 & 3 \\ 5 & 3 & 5 \end{bmatrix}
$$

All four methods agree.

**2.8.** By rule 4 of Theorem 2.20 applied twice, $(\mathbf{A}\mathbf{B}\mathbf{C})' = ((\mathbf{A}\mathbf{B})\mathbf{C})' = \mathbf{C}'(\mathbf{A}\mathbf{B})' = \mathbf{C}'\mathbf{B}'\mathbf{A}'$. Now let $\mathbf{B}$ be symmetric, so $\mathbf{B}' = \mathbf{B}$, and let $\mathbf{A}$ have a size for which $\mathbf{A}'\mathbf{B}\mathbf{A}$ is defined. Using the three-factor rule with the factors $\mathbf{A}'$, $\mathbf{B}$, $\mathbf{A}$,

$$
(\mathbf{A}'\mathbf{B}\mathbf{A})' = \mathbf{A}'\mathbf{B}'(\mathbf{A}')' = \mathbf{A}'\mathbf{B}\mathbf{A}
$$

so $\mathbf{A}'\mathbf{B}\mathbf{A}$ equals its own transpose. This is why $\mathbf{X}'\mathbf{X}$ (take $\mathbf{B} = \mathbf{I}$) and, later in the book, products of the form $\mathbf{A}\boldsymbol{\Sigma}\mathbf{A}'$ are symmetric.

**2.9.** (a) By view 1 of Theorem 2.17, the $(j, j)$ entry of $\mathbf{A}'\mathbf{A}$ is the dot product of row $j$ of $\mathbf{A}'$ with column $j$ of $\mathbf{A}$. Row $j$ of $\mathbf{A}'$ is $\mathbf{a}_{\ast j}'$, so the entry is $\mathbf{a}_{\ast j}'\mathbf{a}_{\ast j} = \lVert\mathbf{a}_{\ast j}\rVert^2$.

(b) If $\mathbf{A} = \mathbf{O}$ then $\mathbf{A}'\mathbf{A} = \mathbf{O}$. Conversely, suppose $\mathbf{A}'\mathbf{A} = \mathbf{O}$. Then every diagonal entry is zero, so $\lVert\mathbf{a}_{\ast j}\rVert^2 = 0$ for every $j$ by part (a). A vector with zero length is the zero vector, so every column of $\mathbf{A}$ is $\mathbf{0}$, and $\mathbf{A} = \mathbf{O}$.

**2.10.** Cut the rows and columns after the second:

$$
\mathbf{A} = \begin{bmatrix} \mathbf{A}_{11} & \mathbf{O} \\ \mathbf{I} & \mathbf{A}_{22} \end{bmatrix},
\quad
\mathbf{A}_{11} = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix},
\ \mathbf{A}_{22} = \begin{bmatrix} 2 & 1 \\ 0 & 3 \end{bmatrix};
\qquad
\mathbf{B} = \begin{bmatrix} \mathbf{I} & \mathbf{B}_{12} \\ \mathbf{O} & \mathbf{I} \end{bmatrix},
\quad
\mathbf{B}_{12} = \begin{bmatrix} 1 & 1 \\ 2 & 0 \end{bmatrix}
$$

By Theorem 2.24,

$$
\mathbf{A}\mathbf{B} = \begin{bmatrix} \mathbf{A}_{11}\mathbf{I} + \mathbf{O}\mathbf{O} & \mathbf{A}_{11}\mathbf{B}_{12} + \mathbf{O}\mathbf{I} \\ \mathbf{I}\mathbf{I} + \mathbf{A}_{22}\mathbf{O} & \mathbf{I}\mathbf{B}_{12} + \mathbf{A}_{22}\mathbf{I} \end{bmatrix}
= \begin{bmatrix} \mathbf{A}_{11} & \mathbf{A}_{11}\mathbf{B}_{12} \\ \mathbf{I} & \mathbf{B}_{12} + \mathbf{A}_{22} \end{bmatrix}
$$

The only product that needs real work is $\mathbf{A}_{11}\mathbf{B}_{12} = \begin{bmatrix} 1 + 4 & 1 + 0 \\ 3 + 8 & 3 + 0 \end{bmatrix} = \begin{bmatrix} 5 & 1 \\ 11 & 3 \end{bmatrix}$, and the last block is $\mathbf{B}_{12} + \mathbf{A}_{22} = \begin{bmatrix} 3 & 2 \\ 2 & 3 \end{bmatrix}$. Therefore

$$
\mathbf{A}\mathbf{B} = \begin{bmatrix} 1 & 2 & 5 & 1 \\ 3 & 4 & 11 & 3 \\ 1 & 0 & 3 & 2 \\ 0 & 1 & 2 & 3 \end{bmatrix}
$$

**2.11.** Let $\mathbf{A}$ be $m \times n$, $\mathbf{B}$ be $n \times p$, and $\mathbf{C}$ be $p \times m$, so $\mathbf{A}\mathbf{B}\mathbf{C}$ is $m \times m$. Apply the cyclic property (rule 3 of Theorem 2.28) to the two factors $\mathbf{A}\mathbf{B}$ (of size $m \times p$) and $\mathbf{C}$ (of size $p \times m$): $\operatorname{tr}((\mathbf{A}\mathbf{B})\mathbf{C}) = \operatorname{tr}(\mathbf{C}(\mathbf{A}\mathbf{B})) = \operatorname{tr}(\mathbf{C}\mathbf{A}\mathbf{B})$.

For the example, $\mathbf{A}\mathbf{B} = \begin{bmatrix} 0 & 1 \\ 0 & 0 \end{bmatrix}\begin{bmatrix} 0 & 0 \\ 1 & 0 \end{bmatrix} = \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}$, so $\mathbf{A}\mathbf{B}\mathbf{C} = \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}\begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix} = \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}$ and $\operatorname{tr}(\mathbf{A}\mathbf{B}\mathbf{C}) = 1$. In the other order, $\mathbf{A}\mathbf{C} = \begin{bmatrix} 0 & 1 \\ 0 & 0 \end{bmatrix}\begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix} = \mathbf{O}$, so $\mathbf{A}\mathbf{C}\mathbf{B} = \mathbf{O}$ and $\operatorname{tr}(\mathbf{A}\mathbf{C}\mathbf{B}) = 0$. The two traces differ: a cyclic shift is allowed and a swap of two factors is not.

**2.12.** The rows are $\mathbf{e}_2'$, $\mathbf{e}_4'$, $\mathbf{e}_1'$, $\mathbf{e}_3'$, so

$$
\boldsymbol{\Pi} = \begin{bmatrix} 0 & 1 & 0 & 0 \\ 0 & 0 & 0 & 1 \\ 1 & 0 & 0 & 0 \\ 0 & 0 & 1 & 0 \end{bmatrix},
\qquad
\boldsymbol{\Pi}\begin{bmatrix} a \\ b \\ c \\ d \end{bmatrix} = \begin{bmatrix} b \\ d \\ a \\ c \end{bmatrix}
$$

The columns of $\boldsymbol{\Pi}$ are $\mathbf{e}_3$, $\mathbf{e}_1$, $\mathbf{e}_4$, $\mathbf{e}_2$. These are four different standard basis vectors, so the dot product of two different columns is $\mathbf{e}_i'\mathbf{e}_j = 0$, and the dot product of a column with itself is $1$. These dot products are the entries of $\boldsymbol{\Pi}'\boldsymbol{\Pi}$, which is therefore $\mathbf{I}$.

```python
X4 = np.column_stack([np.ones(4), [2, 3, 5, 9]])
y4 = np.array([60, 55, 72, 87])
print(X4.T @ X4, X4.T @ y4, sep="\n")

A7 = np.array([[1, 2, 0], [0, 1, 3], [2, 1, 1]])
B7 = np.array([[1, 0, 2], [3, 1, 0], [0, 2, 1]])
print(A7 @ B7)
outer = sum(np.outer(A7[:, k], B7[k, :]) for k in range(3))
print(np.array_equal(outer, A7 @ B7))

A10 = np.array([[1, 2, 0, 0], [3, 4, 0, 0], [1, 0, 2, 1], [0, 1, 0, 3]])
B10 = np.array([[1, 0, 1, 1], [0, 1, 2, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
print(A10 @ B10)

Pm = np.array([[0, 1, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 0, 1, 0]])
print(Pm @ np.array([1, 2, 3, 4]), np.array_equal(Pm.T @ Pm, np.eye(4)))

Ec = np.array([[0, 1], [0, 0]])
Fc = np.array([[0, 0], [1, 0]])
Gc = np.array([[1, 0], [0, 0]])
print(np.trace(Ec @ Fc @ Gc), np.trace(Ec @ Gc @ Fc))
```

The first block of output gives $\mathbf{X}'\mathbf{X}$ and $\mathbf{X}'\mathbf{y}$ of Exercise 2.6. The next lines confirm Exercises 2.7, 2.10, and 2.12 (with $\mathbf{x} = (1, 2, 3, 4)'$ giving $(2, 4, 1, 3)'$), and the last line gives the two traces $1$ and $0$ of Exercise 2.11.

### Stretch

**2.13.** (a) Take $\mathbf{A} = \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}$ and $\mathbf{B} = \begin{bmatrix} 0 & 0 \\ 0 & 1 \end{bmatrix}$. Row 1 of $\mathbf{A}$ is $(1, 0)$ and row 2 is $(0, 0)$; the columns of $\mathbf{B}$ are $(0, 0)'$ and $(0, 1)'$. Every dot product is zero, so $\mathbf{A}\mathbf{B} = \mathbf{O}$ with both factors nonzero.

(b) Keep the same $\mathbf{A}$ and take $\mathbf{B} = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$ and $\mathbf{C} = \begin{bmatrix} 1 & 2 \\ 5 & 6 \end{bmatrix}$. Multiplying by $\mathbf{A}$ keeps the first row and zeros the second (view 3), so $\mathbf{A}\mathbf{B} = \begin{bmatrix} 1 & 2 \\ 0 & 0 \end{bmatrix} = \mathbf{A}\mathbf{C}$, but $\mathbf{B} \ne \mathbf{C}$.

(c) By the distributive rules (Theorem 2.20),

$$
\begin{aligned}
(\mathbf{A} + \mathbf{B})^2 &= (\mathbf{A} + \mathbf{B})\mathbf{A} + (\mathbf{A} + \mathbf{B})\mathbf{B} \\
&= \mathbf{A}^2 + \mathbf{B}\mathbf{A} + \mathbf{A}\mathbf{B} + \mathbf{B}^2
\end{aligned}
$$

This equals $\mathbf{A}^2 + 2\mathbf{A}\mathbf{B} + \mathbf{B}^2$ exactly when $\mathbf{B}\mathbf{A} + \mathbf{A}\mathbf{B} = 2\mathbf{A}\mathbf{B}$, that is, when $\mathbf{B}\mathbf{A} = \mathbf{A}\mathbf{B}$.

**2.14.** Suppose $\mathbf{A}\mathbf{B} - \mathbf{B}\mathbf{A} = \mathbf{I}_n$. Take traces of both sides. By linearity of the trace and the cyclic property,

$$
\operatorname{tr}(\mathbf{A}\mathbf{B} - \mathbf{B}\mathbf{A}) = \operatorname{tr}(\mathbf{A}\mathbf{B}) - \operatorname{tr}(\mathbf{B}\mathbf{A}) = 0
$$

but $\operatorname{tr}(\mathbf{I}_n) = n \ge 1$. This is a contradiction, so no such matrices exist.

**2.15.** The $(j, j)$ entry of $\mathbf{A}'\mathbf{B}$ is the dot product of row $j$ of $\mathbf{A}'$, which is $(a_{1j}, \dots, a_{mj})$, with column $j$ of $\mathbf{B}$, so it equals $\sum_{i=1}^m a_{ij}b_{ij}$. Adding over the diagonal,

$$
\operatorname{tr}(\mathbf{A}'\mathbf{B}) = \sum_{j=1}^n \sum_{i=1}^m a_{ij}b_{ij}
$$

For $\mathbf{B} = \mathbf{A}$ this is $\sum_{i,j} a_{ij}^2$, a sum of squares of real numbers, which is zero only if every $a_{ij} = 0$. So $\operatorname{tr}(\mathbf{A}'\mathbf{A}) = 0$ only for $\mathbf{A} = \mathbf{O}$.

**2.16.** By Definition 2.16, $(\mathbf{A}\mathbf{B})_{ij} = \sum_{k=1}^n a_{ik}b_{kj}$. A term can be nonzero only if $a_{ik} \ne 0$, which needs $\lvert i - k \rvert \le r$, and $b_{kj} \ne 0$, which needs $\lvert k - j \rvert \le s$. For such a $k$, the triangle inequality for real numbers gives

$$
\lvert i - j \rvert = \lvert (i - k) + (k - j) \rvert \le \lvert i - k \rvert + \lvert k - j \rvert \le r + s
$$

So if $\lvert i - j \rvert > r + s$, every term of the sum is zero, and $(\mathbf{A}\mathbf{B})_{ij} = 0$. Two tridiagonal matrices have $r = s = 1$, so the product has bandwidth at most 2.

**2.17.** (a) Write $\mathbf{X} = \begin{bmatrix} \mathbf{1} & \mathbf{X}_2 \end{bmatrix}$. By block multiplication (Example 2.26),

$$
\mathbf{X}'\mathbf{X} = \begin{bmatrix} n & \mathbf{1}'\mathbf{X}_2 \\ \mathbf{X}_2'\mathbf{1} & \mathbf{X}_2'\mathbf{X}_2 \end{bmatrix}
$$

The entries of the row $\mathbf{1}'\mathbf{X}_2$ are the sums of the columns of $\mathbf{X}_2$, which are zero by assumption, and $\mathbf{X}_2'\mathbf{1}$ is the transpose of that row. So $\mathbf{X}'\mathbf{X} = \begin{bmatrix} n & \mathbf{0}' \\ \mathbf{0} & \mathbf{X}_2'\mathbf{X}_2 \end{bmatrix}$, which is block diagonal.

(b) Stacking the new row under $\mathbf{X}$ gives $\mathbf{X}_{\mathrm{new}} = \begin{bmatrix} \mathbf{X} \\ \mathbf{z}' \end{bmatrix}$, so $\mathbf{X}_{\mathrm{new}}' = \begin{bmatrix} \mathbf{X}' & \mathbf{z} \end{bmatrix}$. By block multiplication,

$$
\mathbf{X}_{\mathrm{new}}'\mathbf{X}_{\mathrm{new}} = \begin{bmatrix} \mathbf{X}' & \mathbf{z} \end{bmatrix}\begin{bmatrix} \mathbf{X} \\ \mathbf{z}' \end{bmatrix} = \mathbf{X}'\mathbf{X} + \mathbf{z}\mathbf{z}'
$$

(c) The new row is $\mathbf{z}' = (1, 4)$, so $\mathbf{z}\mathbf{z}' = \begin{bmatrix} 1 & 4 \\ 4 & 16 \end{bmatrix}$ and

$$
\mathbf{X}_{\mathrm{new}}'\mathbf{X}_{\mathrm{new}} = \begin{bmatrix} 5 & 25 \\ 25 & 155 \end{bmatrix} + \begin{bmatrix} 1 & 4 \\ 4 & 16 \end{bmatrix} = \begin{bmatrix} 6 & 29 \\ 29 & 171 \end{bmatrix}
$$

```python
E13 = np.array([[1, 0], [0, 0]])
B13 = np.array([[1, 2], [3, 4]])
C13 = np.array([[1, 2], [5, 6]])
print(E13 @ B13, E13 @ C13, sep="\n")

rng = np.random.default_rng(1)
A15 = rng.normal(size=(4, 3))
B15 = rng.normal(size=(4, 3))
print(np.isclose(np.trace(A15.T @ B15), np.sum(A15 * B15)))

hours = np.array([2.0, 3.0, 5.0, 6.0, 9.0])
X5 = np.column_stack([np.ones(5), hours])
Xnew = np.vstack([X5, [1.0, 4.0]])
print(X5.T @ X5, Xnew.T @ Xnew, sep="\n")
```

The output confirms the products of part (b) of Exercise 2.13, the entrywise formula for $\operatorname{tr}(\mathbf{A}'\mathbf{B})$ in Exercise 2.15 on random matrices, and the matrix $\begin{bmatrix} 6 & 29 \\ 29 & 171 \end{bmatrix}$ of Exercise 2.17(c).

## Coding Exercises

**2.C1.** The function uses a loop for each view and `np.outer` only in the outer-product view. It keeps integer entries, so the comparison with `A @ B` is exact.

```python
rng = np.random.default_rng(12)


def product_by_views(A, B, view):
    m, n = A.shape
    p = B.shape[1]
    C = np.zeros((m, p), dtype=A.dtype)
    if view == "entries":
        for i in range(m):
            for j in range(p):
                C[i, j] = sum(A[i, k] * B[k, j] for k in range(n))
    elif view == "columns":
        for j in range(p):
            for k in range(n):
                C[:, j] += B[k, j] * A[:, k]
    elif view == "rows":
        for i in range(m):
            for k in range(n):
                C[i, :] += A[i, k] * B[k, :]
    elif view == "outer":
        for k in range(n):
            C += np.outer(A[:, k], B[k, :])
    return C


hits = 0
for _ in range(20):
    m, n, p = rng.integers(1, 7, size=3)
    A = rng.integers(-5, 6, size=(m, n))
    B = rng.integers(-5, 6, size=(n, p))
    for view in ("entries", "columns", "rows", "outer"):
        hits += np.array_equal(product_by_views(A, B, view), A @ B)
print(hits, "of 80 comparisons succeed")
```

All 80 comparisons succeed, as Theorem 2.17 says they must: the four views are four orders of summing the same products $a_{ik}b_{kj}$.

**2.C2.** This uses `scipy.sparse`, an announced exception to the library rule, because `NumPy` has no sparse matrix type.

```python
from scipy import sparse  # exception to the library rule (Section 2.8)

n = 3000
rng = np.random.default_rng(8)
main = 4.0 * np.ones(n)
off = -1.0 * np.ones(n - 1)
T = sparse.diags([off, main, off], [-1, 0, 1], format="csr")
Td = T.toarray()
print(T.nnz, Td.size)
print(T.data.nbytes + T.indices.nbytes + T.indptr.nbytes, Td.nbytes)
v = rng.normal(size=n)
print(np.max(np.abs(T @ v - Td @ v)) < 1e-10)
T3 = T @ T @ T
rows, cols = T3.nonzero()
print(T3.nnz, np.max(np.abs(rows - cols)))
```

The matrix has $3n - 2 = 8998$ nonzeros against 9,000,000 stored entries in the dense array. In CSR format the three arrays use 119,980 bytes, against 72,000,000 bytes for the dense array. The two matrix-vector products agree to rounding error (the printed difference test is `True`). The cube has 20,988 nonzeros, and the largest value of $\lvert i - j \rvert$ among them is 3, so its bandwidth is 3. This matches Exercise 2.16, which gives bandwidth at most $1 + 1 + 1 = 3$ for the product of three tridiagonal matrices (apply it twice), and the count $n + 2(n - 1) + 2(n - 2) + 2(n - 3) = 7n - 12 = 20{,}988$ shows that all seven diagonals are filled.

**2.C3.** The design has a column of ones and two standard normal predictors.

```python
rng = np.random.default_rng(21)
n = 200
Xs = np.column_stack([np.ones(n), rng.normal(size=n), rng.normal(size=n)])
G = Xs.T @ Xs
print(np.allclose(G, G.T), G[0, 0] == n)
print(np.allclose(G, sum(np.outer(r, r) for r in Xs)))
print(np.isclose(np.trace(G), np.sum(Xs ** 2)))
print(G[0, 1:])

Xc = Xs.copy()
Xc[:, 1:] -= Xc[:, 1:].mean(axis=0)
Gc = Xc.T @ Xc
print(np.abs(Gc[0, 1:]).max() < 1e-10)
```

The Gram matrix is symmetric, its top-left entry is exactly 200 (the number of rows), it equals the sum of the 200 outer products of the rows, and its trace equals the sum of all squared entries. The off-diagonal entries of the first row are the column sums of the two predictors. For this seed they are $-8.382$ and $-1.824$, which are not zero because the sample means of random draws are not exactly zero. After centering the two predictors, the column sums vanish and the first row of the Gram matrix is $(200, 0, 0)$ up to rounding error (the test of size below $10^{-10}$ prints `True`), which is the block diagonal pattern of Example 2.26.
