# Solutions to Chapter 4

Worked solutions to the exercises of Chapter 4, in the same order as the exercises. Try each exercise before you read its solution.

## Math Exercises

### Warm-Up

**4.1.** Step 1 subtracts $2$ times row 1 from row 2 (multiplier $l_{21} = 4/2 = 2$) and $-1$ times row 1 from row 3 (multiplier $l_{31} = -2/2 = -1$, which adds row 1 to row 3):

$$
\begin{bmatrix} 2 & 1 & 1 \\ 4 & 5 & 4 \\ -2 & 8 & 9 \end{bmatrix}
\to
\begin{bmatrix} 2 & 1 & 1 \\ 0 & 3 & 2 \\ 0 & 9 & 10 \end{bmatrix}
$$

Step 2 subtracts $l_{32} = 9/3 = 3$ times row 2 from row 3, which leaves $(0, 0, 10 - 6) = (0, 0, 4)$. So

$$
\mathbf{L} = \begin{bmatrix} 1 & 0 & 0 \\ 2 & 1 & 0 \\ -1 & 3 & 1 \end{bmatrix},
\qquad
\mathbf{U} = \begin{bmatrix} 2 & 1 & 1 \\ 0 & 3 & 2 \\ 0 & 0 & 4 \end{bmatrix}
$$

Check: row 1 of $\mathbf{L}\mathbf{U}$ is $(2, 1, 1)$. Row 2 is $2(2, 1, 1) + (0, 3, 2) = (4, 5, 4)$. Row 3 is $-1(2, 1, 1) + 3(0, 3, 2) + (0, 0, 4) = (-2, 8, 9)$. These are the rows of $\mathbf{A}$.

**4.2.** For $\mathbf{b} = (3, 7, 8)'$, forward substitution on $\mathbf{L}\mathbf{y} = \mathbf{b}$ gives $y_1 = 3$, $y_2 = 7 - 2(3) = 1$, and $y_3 = 8 + 1(3) - 3(1) = 8$. Back substitution on $\mathbf{U}\mathbf{x} = \mathbf{y}$ gives

$$
x_3 = \tfrac{8}{4} = 2, \qquad x_2 = \tfrac{1 - 2(2)}{3} = -1, \qquad x_1 = \tfrac{3 - 1(-1) - 1(2)}{2} = 1
$$

so $\mathbf{x} = (1, -1, 2)'$. For $\mathbf{b} = (1, 0, 0)'$: $y_1 = 1$, $y_2 = 0 - 2(1) = -2$, $y_3 = 0 + 1(1) - 3(-2) = 7$. Then

$$
x_3 = \tfrac74, \qquad x_2 = \tfrac{-2 - 2(7/4)}{3} = -\tfrac{11}{6}, \qquad x_1 = \tfrac{1 - 1(-11/6) - 1(7/4)}{2} = \tfrac{13}{24}
$$

So $\mathbf{x} = (13/24, -11/6, 7/4)'$, which is the first column of $\mathbf{A}^{-1}$.

**4.3.** Suppose $\begin{bmatrix} 0 & 3 \\ 2 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 0 \\ l & 1 \end{bmatrix}\begin{bmatrix} u_{11} & u_{12} \\ 0 & u_{22} \end{bmatrix}$. The $(1,1)$ entries give $u_{11} = 0$. The $(2,1)$ entries give $l\,u_{11} = 2$, which is impossible with $u_{11} = 0$. So there is no LU factorization. Swapping the rows gives

$$
\boldsymbol{\Pi} = \begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix},
\qquad
\boldsymbol{\Pi}\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 0 & 3 \end{bmatrix}
= \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}\begin{bmatrix} 2 & 1 \\ 0 & 3 \end{bmatrix}
$$

so $\mathbf{L} = \mathbf{I}$ and $\mathbf{U} = \begin{bmatrix} 2 & 1 \\ 0 & 3 \end{bmatrix}$. The matrix is already upper triangular after the swap, so no multiplier is needed.

**4.4.** The multiplier is $l_{21} = 6/4 = 3/2$, and the second pivot is $10 - \tfrac32 \cdot 6 = 10 - 9 = 1$. So $\mathbf{D} = \operatorname{diag}(4, 1)$ and

$$
\mathbf{A} = \begin{bmatrix} 1 & 0 \\ \tfrac32 & 1 \end{bmatrix}\begin{bmatrix} 4 & 0 \\ 0 & 1 \end{bmatrix}\begin{bmatrix} 1 & \tfrac32 \\ 0 & 1 \end{bmatrix}
$$

The square roots of the pivots are $2$ and $1$, so the Cholesky factor is $\mathbf{L} = \begin{bmatrix} 1 & 0 \\ \tfrac32 & 1 \end{bmatrix}\begin{bmatrix} 2 & 0 \\ 0 & 1 \end{bmatrix} = \begin{bmatrix} 2 & 0 \\ 3 & 1 \end{bmatrix}$. Check: $\mathbf{L}\mathbf{L}' = \begin{bmatrix} 4 & 6 \\ 6 & 10 \end{bmatrix}$, because $2\cdot 2 = 4$, $2\cdot 3 = 6$, and $3\cdot 3 + 1\cdot 1 = 10$.

**4.5.** (a) The pivots are $1$ and $1 - 2\cdot 2 = -3$. A negative pivot has no real square root, so the Cholesky construction fails. (b) The pivots are $1$ and $4 - 2\cdot 2 = 0$. The second pivot is zero, so the pivots are not all positive and the construction fails. (c) The pivots are $2$ and $2 - \tfrac12 = \tfrac32$, both positive, so a Cholesky factorization exists, with $\mathbf{L} = \begin{bmatrix} \sqrt2 & 0 \\ -1/\sqrt2 & \sqrt{3/2} \end{bmatrix}$.

**4.6.** With $2 \times 2$ blocks, $\mathbf{A}_{11} = \mathbf{I}$, $\mathbf{A}_{12} = \begin{bmatrix} 2 & 1 \\ 1 & 3 \end{bmatrix}$, $\mathbf{A}_{21} = \begin{bmatrix} 2 & 1 \\ 1 & 3 \end{bmatrix}$, and $\mathbf{A}_{22} = \begin{bmatrix} 7 & 5 \\ 5 & 12 \end{bmatrix}$. Then $\mathbf{A}_{21}\mathbf{A}_{11}^{-1}\mathbf{A}_{12} = \begin{bmatrix} 2 & 1 \\ 1 & 3 \end{bmatrix}^2 = \begin{bmatrix} 5 & 5 \\ 5 & 10 \end{bmatrix}$, so

$$
\mathbf{A}/\mathbf{A}_{11} = \begin{bmatrix} 7 & 5 \\ 5 & 12 \end{bmatrix} - \begin{bmatrix} 5 & 5 \\ 5 & 10 \end{bmatrix} = \begin{bmatrix} 2 & 0 \\ 0 & 2 \end{bmatrix}
$$

### Core

**4.7.** The elimination matrices of $\mathbf{L}$ in Section 4.1 are

$$
\mathbf{G}_1 = \begin{bmatrix} 1 & 0 & 0 \\ -3 & 1 & 0 \\ -2 & 0 & 1 \end{bmatrix},
\qquad
\mathbf{G}_2 = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & -1 & 1 \end{bmatrix}
$$

and $\mathbf{L}^{-1} = \mathbf{G}_2\mathbf{G}_1$ because $\mathbf{L} = \mathbf{G}_1^{-1}\mathbf{G}_2^{-1}$. The product is

$$
\mathbf{G}_2\mathbf{G}_1 = \begin{bmatrix} 1 & 0 & 0 \\ -3 & 1 & 0 \\ -2 + 3 & -1 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 0 & 0 \\ -3 & 1 & 0 \\ 1 & -1 & 1 \end{bmatrix}
$$

The entries $-3$ and $-1$ are the negatives of the multipliers $l_{21} = 3$ and $l_{32} = 1$. The $(3,1)$ entry is $1$, not $-l_{31} = -2$. The reason is the cross term. Writing $\mathbf{G}_j = \mathbf{I} - \boldsymbol{\ell}_j\mathbf{e}_j'$, the product is $\mathbf{G}_2\mathbf{G}_1 = \mathbf{I} - \boldsymbol{\ell}_1\mathbf{e}_1' - \boldsymbol{\ell}_2\mathbf{e}_2' + \boldsymbol{\ell}_2(\mathbf{e}_2'\boldsymbol{\ell}_1)\mathbf{e}_1'$, and $\mathbf{e}_2'\boldsymbol{\ell}_1 = l_{21} = 3 \ne 0$, so the cross term adds $l_{32}l_{21} = 3$ to position $(3,1)$. For $\mathbf{L} = \mathbf{G}_1^{-1}\mathbf{G}_2^{-1}$ the cross term is $\boldsymbol{\ell}_1(\mathbf{e}_1'\boldsymbol{\ell}_2)\mathbf{e}_2'$ with $\mathbf{e}_1'\boldsymbol{\ell}_2 = 0$, so it vanishes and the multipliers stay in place.

**4.8.** (a) In forward substitution with a unit lower triangular matrix, $y_i = b_i - \sum_{k<i} l_{ik}y_k$ uses $i - 1$ multiplications and no division. The total is $\sum_{i=1}^{n}(i-1) = n(n-1)/2$. In back substitution, $x_i = (y_i - \sum_{k>i} u_{ik}x_k)/u_{ii}$ uses $n - i$ multiplications and one division, a total of $\sum_{i=1}^n (n - i) + n = n(n-1)/2 + n$. (b) Adding, one solve uses $n(n-1)/2 + n(n-1)/2 + n = n(n-1) + n = n^2$ multiplications and divisions.

**4.9.** Let $\mathbf{T}$ have $t_{ij} = 0$ when $\lvert i - j\rvert > 1$. We prove by induction on $j$ the statement $P(j)$: before step $j$ of elimination, rows $j+1, \dots, n$ are still the original rows of $\mathbf{T}$, and row $j$ has nonzero entries only in columns $j$ and $j + 1$. For $j = 1$ no step has happened, and row 1 of $\mathbf{T}$ has entries only in columns $1$ and $2$. Suppose $P(j)$ holds. Rows $i \ge j + 2$ are original rows with $t_{ij} = 0$ (since $i - j \ge 2$), so their multipliers are $l_{ij} = 0$ and step $j$ leaves them unchanged. Row $j + 1$ is original, with entries only in columns $j$, $j+1$, $j+2$. Step $j$ subtracts $l_{j+1,j}$ times row $j$ (entries only in columns $j$, $j+1$) from it, which clears column $j$ and leaves entries only in columns $j+1$ and $j+2$. So rows $j+2, \dots, n$ are still original and row $j+1$ has entries only in columns $j+1$ and $j+2$, which is $P(j+1)$. Two consequences follow. Every multiplier $l_{ij}$ with $i \ge j + 2$ is zero, so $\mathbf{L}$ is nonzero only on the diagonal and the first subdiagonal. Row $j$ of $\mathbf{U}$ is row $j$ at the moment of step $j$, with entries only in columns $j$ and $j + 1$, so $\mathbf{U}$ is nonzero only on the diagonal and the first superdiagonal.

**4.10.** Step 1 uses $l_{21} = 3/9 = 1/3$ and $l_{31} = -3/9 = -1/3$. Row 2 becomes $(3, 5, 1) - \tfrac13(9, 3, -3) = (0, 4, 2)$. Row 3 becomes $(-3, 1, 3) + \tfrac13(9, 3, -3) = (0, 2, 2)$. Step 2 uses $l_{32} = 2/4 = 1/2$, and row 3 becomes $(0, 2, 2) - \tfrac12(0, 4, 2) = (0, 0, 1)$. The pivots are $9, 4, 1$, all positive, so $\mathbf{D}^{1/2} = \operatorname{diag}(3, 2, 1)$ and

$$
\mathbf{L} = \begin{bmatrix} 1 & 0 & 0 \\ \tfrac13 & 1 & 0 \\ -\tfrac13 & \tfrac12 & 1 \end{bmatrix}\begin{bmatrix} 3 & 0 & 0 \\ 0 & 2 & 0 \\ 0 & 0 & 1 \end{bmatrix} = \begin{bmatrix} 3 & 0 & 0 \\ 1 & 2 & 0 \\ -1 & 1 & 1 \end{bmatrix}
$$

To solve $\mathbf{A}\mathbf{x} = (9, 9, 1)'$, first $\mathbf{L}\mathbf{y} = \mathbf{b}$: $y_1 = 9/3 = 3$, $y_2 = (9 - 1\cdot 3)/2 = 3$, $y_3 = 1 + 1\cdot 3 - 1\cdot 3 = 1$. Then $\mathbf{L}'\mathbf{x} = \mathbf{y}$ with $\mathbf{L}' = \begin{bmatrix} 3 & 1 & -1 \\ 0 & 2 & 1 \\ 0 & 0 & 1 \end{bmatrix}$: $x_3 = 1$, $x_2 = (3 - 1)/2 = 1$, $x_1 = (3 - 1\cdot 1 + 1\cdot 1)/3 = 1$. So $\mathbf{x} = (1, 1, 1)'$.

**4.11.** (a) The first pivot is $1$ and $l_{21} = \rho$. The second pivot is $1 - \rho\cdot\rho = 1 - \rho^2$, which is positive for $-1 < \rho < 1$. So $\mathbf{D}^{1/2} = \operatorname{diag}(1, \sqrt{1 - \rho^2})$ and

$$
\mathbf{L} = \begin{bmatrix} 1 & 0 \\ \rho & \sqrt{1 - \rho^2} \end{bmatrix}
$$

Check: $\mathbf{L}\mathbf{L}'$ has entries $1$, $\rho$, and $\rho^2 + (1 - \rho^2) = 1$. (b) Row $i$ of $\mathbf{Z}\mathbf{L}'$ is $(z_{i1},\; \rho z_{i1} + \sqrt{1 - \rho^2}\,z_{i2})$. With $\rho = 0.6$ we have $\sqrt{1 - 0.36} = 0.8$, so the second column is $0.6$ times the first plus $0.8$ times an independent column, which is the construction $\mathbf{y} = 0.6\,\mathbf{x} + 0.8\,\mathbf{z}$ with $\mathbf{x}$ the first column. By Theorem 4.13 the sample covariance matrix of the two columns is $\mathbf{L}\mathbf{S}_Z\mathbf{L}'$, close to $\mathbf{L}\mathbf{L}' = \begin{bmatrix} 1 & 0.6 \\ 0.6 & 1 \end{bmatrix}$ when $\mathbf{S}_Z$ is near $\mathbf{I}$. Both variances are near $1$ and the covariance is near $0.6$, so the sample correlation is near $0.6$.

**4.12.** If $\mathbf{A} = \mathbf{L}\mathbf{L}'$, then $c\mathbf{A} = (\sqrt{c}\,\mathbf{L})(\sqrt{c}\,\mathbf{L})'$, and $\sqrt{c}\,\mathbf{L}$ is lower triangular with positive diagonal. By the uniqueness in Theorem 4.11 it is the Cholesky factor of $c\mathbf{A}$. Similarly $\mathbf{D}\mathbf{A}\mathbf{D} = \mathbf{D}\mathbf{L}\mathbf{L}'\mathbf{D} = (\mathbf{D}\mathbf{L})(\mathbf{D}\mathbf{L})'$, using $\mathbf{D}' = \mathbf{D}$, and $\mathbf{D}\mathbf{L}$ is lower triangular (a diagonal matrix times a lower triangular one scales its rows) with positive diagonal $d_i l_{ii}$. By uniqueness it is the Cholesky factor of $\mathbf{D}\mathbf{A}\mathbf{D}$. A correlation matrix comes from a covariance matrix $\mathbf{A}$ by scaling with $\mathbf{D} = \operatorname{diag}(1/\sqrt{a_{11}}, \dots, 1/\sqrt{a_{nn}})$, the reciprocals of the standard deviations: $\mathbf{D}\mathbf{A}\mathbf{D}$ has ones on the diagonal and the correlations off it, and its Cholesky factor is $\mathbf{D}\mathbf{L}$.

**4.13.** Here $\mathbf{A}_{11} = \mathbf{I}$, $\mathbf{S}^{\ast} = (\mathbf{A}/\mathbf{A}_{11})^{-1} = \tfrac12\mathbf{I}$, and $\mathbf{A}_{12}\mathbf{A}_{21} = \begin{bmatrix} 5 & 5 \\ 5 & 10 \end{bmatrix}$. By Theorem 4.17:

$$
\begin{aligned}
\text{block } (1,1) &= \mathbf{I} + \mathbf{A}_{12}\,\tfrac12\,\mathbf{A}_{21} = \begin{bmatrix} 1 + 2.5 & 2.5 \\ 2.5 & 1 + 5 \end{bmatrix} = \begin{bmatrix} 3.5 & 2.5 \\ 2.5 & 6 \end{bmatrix} \\
\text{block } (1,2) &= -\tfrac12\mathbf{A}_{12} = \begin{bmatrix} -1 & -0.5 \\ -0.5 & -1.5 \end{bmatrix} \\
\text{block } (2,1) &= -\tfrac12\mathbf{A}_{21} = \begin{bmatrix} -1 & -0.5 \\ -0.5 & -1.5 \end{bmatrix} \\
\text{block } (2,2) &= \tfrac12\mathbf{I}
\end{aligned}
$$

So $\mathbf{A}^{-1} = \tfrac12\begin{bmatrix} 7 & 5 & -2 & -1 \\ 5 & 12 & -1 & -3 \\ -2 & -1 & 1 & 0 \\ -1 & -3 & 0 & 1 \end{bmatrix}$. The code block below checks this by multiplying.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)

A4 = np.array([[1, 0, 2, 1], [0, 1, 1, 3], [2, 1, 7, 5], [1, 3, 5, 12.0]])
A4inv = 0.5 * np.array([[7, 5, -2, -1], [5, 12, -1, -3],
                        [-2, -1, 1, 0], [-1, -3, 0, 1.0]])
print(np.allclose(A4 @ A4inv, np.eye(4)))
```

**4.14.** Let $\beta = 1 + \mathbf{v}'\mathbf{A}^{-1}\mathbf{u} \ne 0$. Multiplying,

$$
\begin{aligned}
(\mathbf{A} + \mathbf{u}\mathbf{v}')\Bigl(\mathbf{A}^{-1} - \frac{\mathbf{A}^{-1}\mathbf{u}\mathbf{v}'\mathbf{A}^{-1}}{\beta}\Bigr)
&= \mathbf{I} + \mathbf{u}\mathbf{v}'\mathbf{A}^{-1} - \frac{\mathbf{u}\mathbf{v}'\mathbf{A}^{-1}}{\beta} - \frac{\mathbf{u}(\mathbf{v}'\mathbf{A}^{-1}\mathbf{u})\mathbf{v}'\mathbf{A}^{-1}}{\beta} \\
&= \mathbf{I} + \mathbf{u}\mathbf{v}'\mathbf{A}^{-1}\Bigl(1 - \frac{1}{\beta} - \frac{\beta - 1}{\beta}\Bigr) = \mathbf{I}
\end{aligned}
$$

since $\mathbf{v}'\mathbf{A}^{-1}\mathbf{u} = \beta - 1$ is a number that can be moved freely, and $1 - \tfrac1\beta - \tfrac{\beta-1}{\beta} = 0$. For a square matrix a right inverse is the inverse. Now suppose $\beta = 0$. Then $\mathbf{u} \ne \mathbf{0}$, since $\mathbf{u} = \mathbf{0}$ would give $\beta = 1$. The vector $\mathbf{w} = \mathbf{A}^{-1}\mathbf{u}$ is nonzero, since $\mathbf{A}^{-1}$ is invertible. And $(\mathbf{A} + \mathbf{u}\mathbf{v}')\mathbf{w} = \mathbf{u} + \mathbf{u}(\mathbf{v}'\mathbf{A}^{-1}\mathbf{u}) = (1 + \mathbf{v}'\mathbf{A}^{-1}\mathbf{u})\mathbf{u} = \mathbf{0}$. If $\mathbf{A} + \mathbf{u}\mathbf{v}'$ had an inverse, multiplying $(\mathbf{A} + \mathbf{u}\mathbf{v}')\mathbf{w} = \mathbf{0}$ by it would give $\mathbf{w} = \mathbf{0}$, a contradiction. So the matrix is not invertible.

**4.15.** The new coefficients solve $(\mathbf{A} + \mathbf{u}\mathbf{u}')\mathbf{b}_{\text{new}} = \mathbf{X}'\mathbf{y} + y_0\mathbf{u}$. Write $\mathbf{g} = \mathbf{A}^{-1}\mathbf{u}$ and $h = 1 + \mathbf{u}'\mathbf{g}$. Sherman-Morrison with $\mathbf{v} = \mathbf{u}$ gives $(\mathbf{A} + \mathbf{u}\mathbf{u}')^{-1} = \mathbf{A}^{-1} - \mathbf{g}\mathbf{g}'/h$, using that $\mathbf{A}$ is symmetric so $\mathbf{u}'\mathbf{A}^{-1} = \mathbf{g}'$. Then

$$
\begin{aligned}
\mathbf{b}_{\text{new}}
&= \Bigl(\mathbf{A}^{-1} - \frac{\mathbf{g}\mathbf{g}'}{h}\Bigr)(\mathbf{X}'\mathbf{y} + y_0\mathbf{u}) \\
&= \mathbf{A}^{-1}\mathbf{X}'\mathbf{y} + y_0\mathbf{g} - \frac{\mathbf{g}\,(\mathbf{g}'\mathbf{X}'\mathbf{y})}{h} - \frac{\mathbf{g}\,(\mathbf{g}'\mathbf{u})\,y_0}{h}
\end{aligned}
$$

Here $\mathbf{A}^{-1}\mathbf{X}'\mathbf{y} = \mathbf{b}$, and $\mathbf{g}'\mathbf{X}'\mathbf{y} = \mathbf{u}'\mathbf{A}^{-1}\mathbf{X}'\mathbf{y} = \mathbf{u}'\mathbf{b}$, and $\mathbf{g}'\mathbf{u} = \mathbf{u}'\mathbf{g} = h - 1$. So

$$
\mathbf{b}_{\text{new}} = \mathbf{b} + \mathbf{g}\Bigl(y_0 - \frac{\mathbf{u}'\mathbf{b}}{h} - \frac{(h-1)\,y_0}{h}\Bigr)
= \mathbf{b} + \mathbf{g}\,\frac{h\,y_0 - \mathbf{u}'\mathbf{b} - (h - 1)y_0}{h}
= \mathbf{b} + \mathbf{g}\,\frac{y_0 - \mathbf{u}'\mathbf{b}}{h}
$$

### Stretch

**4.16.** Apply the Sherman-Morrison formula of Exercise 4.14 with $\mathbf{v} = -\mathbf{u}$, which requires $1 - \mathbf{u}'\mathbf{A}^{-1}\mathbf{u} \ne 0$:

$$
(\mathbf{A} - \mathbf{u}\mathbf{u}')^{-1} = \mathbf{A}^{-1} - \frac{\mathbf{A}^{-1}\mathbf{u}(-\mathbf{u}')\mathbf{A}^{-1}}{1 - \mathbf{u}'\mathbf{A}^{-1}\mathbf{u}} = \mathbf{A}^{-1} + \frac{\mathbf{A}^{-1}\mathbf{u}\mathbf{u}'\mathbf{A}^{-1}}{1 - \mathbf{u}'\mathbf{A}^{-1}\mathbf{u}}
$$

For the six students, $\mathbf{A}_6^{-1} = \tfrac{1}{185}\begin{bmatrix} 171 & -29 \\ -29 & 6 \end{bmatrix}$ and $\mathbf{u} = (1, 4)'$. Then $\mathbf{g} = \mathbf{A}_6^{-1}\mathbf{u} = \tfrac{1}{185}(171 - 116,\; -29 + 24)' = \tfrac{1}{185}(55, -5)' = (11/37, -1/37)'$, and $\mathbf{u}'\mathbf{g} = 11/37 - 4/37 = 7/37$, so $1 - \mathbf{u}'\mathbf{g} = 30/37$. Also $\mathbf{g}\mathbf{g}' = \tfrac{1}{1369}\begin{bmatrix} 121 & -11 \\ -11 & 1 \end{bmatrix}$, and dividing by $30/37$ gives $\tfrac{1}{1110}\begin{bmatrix} 121 & -11 \\ -11 & 1 \end{bmatrix}$, since $1369\cdot 30/37 = 37\cdot 30 = 1110$. Then

$$
\mathbf{A}_5^{-1} = \frac{1}{1110}\begin{bmatrix} 1026 + 121 & -174 - 11 \\ -174 - 11 & 36 + 1 \end{bmatrix}
= \frac{1}{1110}\begin{bmatrix} 1147 & -185 \\ -185 & 37 \end{bmatrix}
= \begin{bmatrix} \tfrac{31}{30} & -\tfrac16 \\[2pt] -\tfrac16 & \tfrac1{30} \end{bmatrix}
$$

using $185 \cdot 6 = 1110$, and $1147 = 31\cdot 37$, $185 = 5\cdot 37$, $1110 = 30\cdot 37$. This is the inverse of the five-student matrix $\begin{bmatrix} 5 & 25 \\ 25 & 155 \end{bmatrix}$.

**4.17.** Partition $\mathbf{L}$ and $\mathbf{U}$ conformably with $\mathbf{A}$, so $\mathbf{L}$ is block lower triangular with diagonal blocks $\mathbf{L}_{11}, \mathbf{L}_{22}$ and $\mathbf{U}$ is block upper triangular. Block multiplication of $\mathbf{A} = \mathbf{L}\mathbf{U}$ gives

$$
\mathbf{A}_{11} = \mathbf{L}_{11}\mathbf{U}_{11}, \quad
\mathbf{A}_{12} = \mathbf{L}_{11}\mathbf{U}_{12}, \quad
\mathbf{A}_{21} = \mathbf{L}_{21}\mathbf{U}_{11}, \quad
\mathbf{A}_{22} = \mathbf{L}_{21}\mathbf{U}_{12} + \mathbf{L}_{22}\mathbf{U}_{22}
$$

Since $\mathbf{A}_{11}$ is invertible and $\mathbf{L}_{11}$ is invertible (unit lower triangular), $\mathbf{U}_{11} = \mathbf{L}_{11}^{-1}\mathbf{A}_{11}$ is invertible, and $\mathbf{A}_{11}^{-1} = \mathbf{U}_{11}^{-1}\mathbf{L}_{11}^{-1}$. Then

$$
\mathbf{A}_{21}\mathbf{A}_{11}^{-1}\mathbf{A}_{12}
= \mathbf{L}_{21}\mathbf{U}_{11}\,\mathbf{U}_{11}^{-1}\mathbf{L}_{11}^{-1}\,\mathbf{L}_{11}\mathbf{U}_{12}
= \mathbf{L}_{21}\mathbf{U}_{12}
$$

and so $\mathbf{A}/\mathbf{A}_{11} = \mathbf{A}_{22} - \mathbf{L}_{21}\mathbf{U}_{12} = \mathbf{L}_{22}\mathbf{U}_{22}$. For the conclusion, say the first block has $k$ columns. The first $k$ steps of elimination use the multipliers in the first $k$ columns of $\mathbf{L}$ and leave a matrix whose first $k$ rows are those of $\mathbf{U}$ and whose lower right block we call $\mathbf{M}$. The remaining steps are elimination on $\mathbf{M}$ alone (the first $k$ rows are never used again), so by Theorem 4.2 applied to $\mathbf{M}$ we get $\mathbf{M} = \mathbf{L}_{22}\mathbf{U}_{22}$, using the uniqueness of Theorem 4.5. Hence $\mathbf{M} = \mathbf{L}_{22}\mathbf{U}_{22} = \mathbf{A}/\mathbf{A}_{11}$: the block that remains after the first block of columns is eliminated is the Schur complement.

**4.18.** Let $\boldsymbol{\Pi} = \begin{bmatrix} \mathbf{O} & \mathbf{I} \\ \mathbf{I} & \mathbf{O} \end{bmatrix}$ (identity blocks of the sizes of $\mathbf{A}_{22}$ and $\mathbf{A}_{11}$, so that the block product below is defined). Then $\boldsymbol{\Pi}\mathbf{A}\boldsymbol{\Pi}' = \begin{bmatrix} \mathbf{A}_{22} & \mathbf{A}_{21} \\ \mathbf{A}_{12} & \mathbf{A}_{11} \end{bmatrix}$, as block multiplication shows: $\boldsymbol{\Pi}\mathbf{A}$ swaps the block rows and then multiplying on the right by $\boldsymbol{\Pi}'$ swaps the block columns. Since $\boldsymbol{\Pi}\boldsymbol{\Pi}' = \mathbf{I}$, the inverse of this matrix is $\boldsymbol{\Pi}\mathbf{A}^{-1}\boldsymbol{\Pi}'$, which is $\mathbf{A}^{-1}$ with its block rows and block columns swapped. Apply Theorem 4.17 to the swapped matrix, whose leading block is $\mathbf{A}_{22}$ (invertible). Its Schur complement is $\mathbf{A}_{11} - \mathbf{A}_{12}\mathbf{A}_{22}^{-1}\mathbf{A}_{21} = \mathbf{A}/\mathbf{A}_{22}$, and the $(2,2)$ block of its inverse is the inverse of that Schur complement, $(\mathbf{A}/\mathbf{A}_{22})^{-1}$. The $(2,2)$ block of the swapped inverse is the $(1,1)$ block of $\mathbf{A}^{-1}$. So the $(1,1)$ block of $\mathbf{A}^{-1}$ is $(\mathbf{A}/\mathbf{A}_{22})^{-1}$.

**4.19.** Apply Theorem 4.19 with $\mathbf{A} = \mathbf{I}_n$, $\mathbf{C} = \mathbf{I}_k$, and $\mathbf{F} = \mathbf{B}'$. Then $\mathbf{C}^{-1} + \mathbf{F}\mathbf{A}^{-1}\mathbf{B} = \mathbf{I}_k + \mathbf{B}'\mathbf{B}$, so

$$
(\mathbf{I}_n + \mathbf{B}\mathbf{B}')^{-1} = \mathbf{I}_n - \mathbf{B}(\mathbf{I}_k + \mathbf{B}'\mathbf{B})^{-1}\mathbf{B}'
$$

provided $\mathbf{I}_k + \mathbf{B}'\mathbf{B}$ is invertible. For $n = 10{,}000$ and $k = 3$, form the $3 \times 3$ matrix $\mathbf{B}'\mathbf{B}$ (about $9n$ multiplications), add $\mathbf{I}_3$, and invert this $3 \times 3$ matrix. The formula uses the small inverse in two products with the tall matrix $\mathbf{B}$. The matrix $\mathbf{I}_{10000}$ is never inverted.

## Coding Exercises

**4.C1.** The Cholesky factor is $\mathbf{L} = \begin{bmatrix} 1 & 0 \\ 0.6 & 0.8 \end{bmatrix}$ (Exercise 4.11). For the second sample, rotate each row of $\mathbf{Z}$ by $30^\circ$ first, which is multiplying by $\mathbf{W}'$, and then apply $\mathbf{L}'$. The matrix that plays the role of $\mathbf{L}$ in Theorem 4.13 for the second sample is $\mathbf{L}\mathbf{W}$.

```python
rng = np.random.default_rng(12)
n = 100000
Z = rng.normal(size=(n, 2))
L = np.array([[1.0, 0.0], [0.6, 0.8]])
a = np.radians(30.0)
W = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

X1 = Z @ L.T
X2 = Z @ W.T @ L.T
print(np.cov(X1, rowvar=False))
print(np.cov(X2, rowvar=False))
print(np.abs(X1 - X2).max() > 0.1)
M = L @ W
print(np.allclose(M @ M.T, L @ L.T))
```

Both sample covariance matrices are within about $0.003$ of $\begin{bmatrix} 1 & 0.6 \\ 0.6 & 1 \end{bmatrix}$, and the sample correlations are near $0.6$. The two samples are different sets of numbers (the third printed line is `True`), but the matrix $\mathbf{M} = \mathbf{L}\mathbf{W}$ for the second one satisfies $\mathbf{M}\mathbf{M}' = \mathbf{L}\mathbf{L}'$, because $\mathbf{W}\mathbf{W}' = \mathbf{I}$. By Theorem 4.13 each sample covariance matrix is $\mathbf{L}\mathbf{S}_Z\mathbf{L}'$ or $\mathbf{M}\mathbf{S}_Z\mathbf{M}'$ and so is close to the same target when $\mathbf{S}_Z$ is near $\mathbf{I}$. The Cholesky factor is the one square root that is lower triangular with positive diagonal. Any rotation of it gives another.

**4.C2.** Keep $(\mathbf{X}'\mathbf{X})^{-1}$ and $\mathbf{X}'\mathbf{y}$ and update both as each student arrives. After each update the inverse is compared with a fresh `np.linalg.inv`.

```python
rng = np.random.default_rng(21)
hours = np.array([2.0, 3.0, 5.0, 6.0, 9.0])
score = np.array([60.0, 55.0, 72.0, 66.0, 87.0])
X = np.column_stack([np.ones(5), hours])
Ginv = np.linalg.inv(X.T @ X)
Xty = X.T @ score
b = Ginv @ Xty

new_hours = rng.uniform(1.0, 10.0, size=5)
new_score = 50.0 + 4.0 * new_hours + rng.normal(scale=5.0, size=5)
for step in range(5):
    u = np.array([1.0, new_hours[step]])
    g = Ginv @ u
    h = 1.0 + u @ g
    b = b + g * (new_score[step] - u @ b) / h
    Ginv = Ginv - np.outer(g, g) / h
    X = np.vstack([X, u])
    Xty = Xty + new_score[step] * u
    fresh = np.linalg.inv(X.T @ X)
    print(step + 1, np.abs(Ginv - fresh).max(), b[1])
print(np.allclose(b, np.linalg.solve(X.T @ X, Xty)))
```

The largest difference between the updated and the fresh inverse is at the level of rounding error (between $10^{-17}$ and $2 \times 10^{-15}$) at every step, so the updates stay accurate over five steps. The slope starts at $4.13$ for the five original students and then wanders between about $3.8$ and $4.0$ as the simulated students arrive, close to the true value $4$; with so few students the noise of standard deviation $5$ still moves it from step to step. The final line checks that the updated coefficients equal a full refit.

**4.C3.** Both solvers from the chapter are reproduced below, so that this file runs alone. The exact value of $x_1$ is $1/(1 - \varepsilon)$.

```python
def lu_nopivot(A):
    n = A.shape[0]
    U = A.astype(float).copy()
    L = np.eye(n)
    for j in range(n - 1):
        for i in range(j + 1, n):
            L[i, j] = U[i, j] / U[j, j]
            U[i, j + 1:] -= L[i, j] * U[j, j + 1:]
            U[i, j] = 0.0
    return L, U


def lu_pivot(A):
    n = A.shape[0]
    U = A.astype(float).copy()
    L = np.zeros((n, n))
    perm = np.arange(n)
    for j in range(n - 1):
        r = j + np.argmax(np.abs(U[j:, j]))
        if r != j:
            U[[j, r], :] = U[[r, j], :]
            L[[j, r], :j] = L[[r, j], :j]
            perm[[j, r]] = perm[[r, j]]
        for i in range(j + 1, n):
            L[i, j] = U[i, j] / U[j, j]
            U[i, j + 1:] -= L[i, j] * U[j, j + 1:]
            U[i, j] = 0.0
    return np.eye(n)[perm], L + np.eye(n), U


def forward_sub(L, b):
    y = np.zeros(len(b))
    for i in range(len(b)):
        y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]
    return y


def back_sub(U, y):
    x = np.zeros(len(y))
    for i in range(len(y) - 1, -1, -1):
        x[i] = (y[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


b2 = np.array([1.0, 2.0])
print("k   no pivot      pivot         np.linalg.solve")
for k in range(1, 18, 2):
    eps = 10.0 ** (-k)
    Ae = np.array([[eps, 1.0], [1.0, 1.0]])
    exact = 1.0 / (1.0 - eps)
    L0, U0 = lu_nopivot(Ae)
    x0 = back_sub(U0, forward_sub(L0, b2))[0]
    Pi, L1, U1 = lu_pivot(Ae)
    x1 = back_sub(U1, forward_sub(L1, Pi @ b2))[0]
    x2 = np.linalg.solve(Ae, b2)[0]
    print(f"{k:2d}  {abs(x0 - exact):.2e}  {abs(x1 - exact):.2e}  "
          f"{abs(x2 - exact):.2e}")
```

For $k = 1$ all three errors are at the level of rounding, and the pivoted and library errors stay at or below $2.2 \times 10^{-16}$ for every $k$. The unpivoted error grows steadily: about $2 \times 10^{-14}$ at $k = 3$, $3 \times 10^{-8}$ at $k = 9$, and $3 \times 10^{-4}$ at $k = 13$, and at $k = 17$ it is $1$, which means $x_1$ is returned as $0$. So the error is visible well before the pivot is lost completely, from about $k = 7$ onward if we ask for eight digits. The reason is the one in Section 4.2.1. Without a swap the second pivot is $1 - 1/\varepsilon$, and the computed $x_2$ carries a relative error of about $10^{-16}$ (the $1$ in the pivot is partly lost). Then $x_1 = (1 - x_2)/\varepsilon$ divides that error by $\varepsilon$, giving an error of about $10^{-16}/\varepsilon$ in $x_1$, which matches the table. With a swap the multiplier is $\varepsilon$, which is harmless.
