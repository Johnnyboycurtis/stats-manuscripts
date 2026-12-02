# Solutions to Chapter 6

Worked solutions to the exercises of Chapter 6, in the same order as the exercises. Try each exercise before you read its solution. The first code block of the file defines the elimination routine of Section 6.1 again, so that this file runs on its own, and a check block after the Core solutions confirms the numeric answers.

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
```

## Math Exercises

### Warm-Up

**6.1.** (a) The second vector is twice the first, so $2\,(1, 2)' - (2, 4)' = \mathbf{0}$. This is a dependence relation, and the vectors are dependent. By elimination, subtracting twice row 1 from row 2 of $\begin{bmatrix} 1 & 2 \\ 2 & 4 \end{bmatrix}$ gives a zero row, so column 2 has no pivot.

(b) Put the vectors in the columns of $\mathbf{A} = \begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \\ 1 & 1 & 0 \end{bmatrix}$. Subtract row 1 from row 3 to get row $(0, 1, -1)$, then subtract row 2 from it to get $(0, 0, -2)$:

$$
\begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \\ 1 & 1 & 0 \end{bmatrix}
\to
\begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \\ 0 & 1 & -1 \end{bmatrix}
\to
\begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \\ 0 & 0 & -2 \end{bmatrix}
$$

There is a pivot in every column, so the vectors are independent.

(c) Put the vectors in the columns of $\mathbf{A} = \begin{bmatrix} 1 & 4 & 7 \\ 2 & 5 & 8 \\ 3 & 6 & 9 \end{bmatrix}$. Subtract $2$ times row 1 from row 2 and $3$ times row 1 from row 3, and then subtract $2$ times the new row 2 from the new row 3:

$$
\begin{bmatrix} 1 & 4 & 7 \\ 2 & 5 & 8 \\ 3 & 6 & 9 \end{bmatrix}
\to
\begin{bmatrix} 1 & 4 & 7 \\ 0 & -3 & -6 \\ 0 & -6 & -12 \end{bmatrix}
\to
\begin{bmatrix} 1 & 4 & 7 \\ 0 & -3 & -6 \\ 0 & 0 & 0 \end{bmatrix}
$$

Column 3 has no pivot, so the vectors are dependent. For the relation, set the free variable $c_3 = 1$. The second row gives $-3c_2 - 6 = 0$, so $c_2 = -2$, and the first row gives $c_1 + 4(-2) + 7 = 0$, so $c_1 = 1$. The relation is $\mathbf{v}_1 - 2\mathbf{v}_2 + \mathbf{v}_3 = \mathbf{0}$. Check: $(1 - 8 + 7, \ 2 - 10 + 8, \ 3 - 12 + 9) = (0, 0, 0)$.

**6.2.** (a) We need $c_1(1, 1)' + c_2(1, -1)' = (7, 2)'$, so $c_1 + c_2 = 7$ and $c_1 - c_2 = 2$. Adding, $2c_1 = 9$, so $c_1 = 4.5$ and $c_2 = 2.5$. Check: $4.5(1, 1)' + 2.5(1, -1)' = (7, 2)'$. So $[\mathbf{x}]_{\mathcal{B}_2} = (4.5, 2.5)'$.

(b) With $\mathbf{S}_1 = \begin{bmatrix} 2 & 1 \\ 1 & 3 \end{bmatrix}$ and $\mathbf{S}_1^{-1} = \frac{1}{5}\begin{bmatrix} 3 & -1 \\ -1 & 2 \end{bmatrix}$,
$$
[\mathbf{x}]_{\mathcal{B}_1} = \mathbf{S}_1^{-1}\mathbf{x} = \tfrac{1}{5}\begin{bmatrix} 3\cdot 7 - 2 \\ -7 + 2\cdot 2 \end{bmatrix} = \tfrac{1}{5}\begin{bmatrix} 19 \\ -3 \end{bmatrix} = \begin{bmatrix} 3.8 \\ -0.6 \end{bmatrix}
$$
Check: $3.8(2, 1)' - 0.6(1, 3)' = (7.6 - 0.6, \ 3.8 - 1.8)' = (7, 2)'$.

**6.3.** (a) The matrix with these columns is upper triangular with nonzero diagonal entries, so it has a pivot in each column and the three vectors are independent. Three independent vectors in $\mathbb{R}^3$ are a basis (Theorem 6.21, part 3). Yes.

(b) The third vector equals the first plus the second, so the list is dependent. No. (The three vectors span only the plane $x_3 = 0$.)

(c) Four vectors in $\mathbb{R}^3$ are always dependent (Lemma 6.4). No.

**6.4.** (a) Take $\mathbf{b}_1 = (1, -1, 0)'$ and $\mathbf{b}_2 = (0, 1, -1)'$. Both lie in the subspace. They are independent: $c_1\mathbf{b}_1 + c_2\mathbf{b}_2 = (c_1, \ -c_1 + c_2, \ -c_2)'$ is $\mathbf{0}$ only when $c_1 = c_2 = 0$. They span: for $\mathbf{x}$ with $x_1 + x_2 + x_3 = 0$,
$$
x_1\mathbf{b}_1 + (x_1 + x_2)\mathbf{b}_2 = (x_1, \ -x_1 + x_1 + x_2, \ -(x_1 + x_2))' = (x_1, x_2, x_3)'
$$
using $x_3 = -(x_1 + x_2)$. The dimension is 2.

(b) Take $\mathbf{b}_1 = (1, 1, 0, 0)'$ and $\mathbf{b}_2 = (0, 0, 1, 1)'$. Then $c_1\mathbf{b}_1 + c_2\mathbf{b}_2 = (c_1, c_1, c_2, c_2)'$, which is $\mathbf{0}$ only for $c_1 = c_2 = 0$. A vector with $x_1 = x_2$ and $x_3 = x_4$ equals $x_1\mathbf{b}_1 + x_3\mathbf{b}_2$, so they span. The dimension is 2.

**6.5.** Subtract $2$ times row 1 from row 2 and $3$ times row 1 from row 3, then subtract row 2 from row 3:

$$
\begin{bmatrix} 1 & 2 & 0 & 3 \\ 2 & 4 & 1 & 7 \\ 3 & 6 & 1 & 10 \end{bmatrix}
\to
\begin{bmatrix} 1 & 2 & 0 & 3 \\ 0 & 0 & 1 & 1 \\ 0 & 0 & 1 & 1 \end{bmatrix}
\to
\begin{bmatrix} 1 & 2 & 0 & 3 \\ 0 & 0 & 1 & 1 \\ 0 & 0 & 0 & 0 \end{bmatrix}
$$

This is already reduced, since the pivot in column 3 has a zero above it. The pivot columns are 1 and 3, so a basis of $\mathcal{C}(\mathbf{A})$ is $(1, 2, 3)'$ and $(0, 1, 1)'$, and $\dim(\mathcal{C}(\mathbf{A})) = 2$. By Theorem 6.14 the weights are read from $\mathbf{U}$: column 2 of $\mathbf{U}$ is $(2, 0, 0)'$, so $\mathbf{a}_{\ast 2} = 2\,\mathbf{a}_{\ast 1}$, and column 4 is $(3, 1, 0)'$, so $\mathbf{a}_{\ast 4} = 3\,\mathbf{a}_{\ast 1} + \mathbf{a}_{\ast 3}$. Check: $3(1, 2, 3)' + (0, 1, 1)' = (3, 7, 10)'$, which is column 4.

**6.6.** We have $\mathbf{S}^{-1} = \begin{bmatrix} 1 & -1 \\ 0 & 1 \end{bmatrix}$ and
$$
\mathbf{A}\mathbf{S} = \begin{bmatrix} 1 & 2 \\ 0 & 3 \end{bmatrix}\begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 3 \\ 0 & 3 \end{bmatrix},
\qquad
\mathbf{B} = \mathbf{S}^{-1}\mathbf{A}\mathbf{S} = \begin{bmatrix} 1 & -1 \\ 0 & 1 \end{bmatrix}\begin{bmatrix} 1 & 3 \\ 0 & 3 \end{bmatrix} = \begin{bmatrix} 1 & 0 \\ 0 & 3 \end{bmatrix}
$$
Both traces are $4$. Since $\mathbf{B}$ is diagonal, $\mathbf{B}^4 = \operatorname{diag}(1, 81)$, and by Theorem 6.29, $\mathbf{A}^4 = \mathbf{S}\mathbf{B}^4\mathbf{S}^{-1}$:
$$
\mathbf{S}\mathbf{B}^4 = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}\begin{bmatrix} 1 & 0 \\ 0 & 81 \end{bmatrix} = \begin{bmatrix} 1 & 81 \\ 0 & 81 \end{bmatrix},
\qquad
\mathbf{A}^4 = \begin{bmatrix} 1 & 81 \\ 0 & 81 \end{bmatrix}\begin{bmatrix} 1 & -1 \\ 0 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 80 \\ 0 & 81 \end{bmatrix}
$$
Check by squaring twice: $\mathbf{A}^2 = \begin{bmatrix} 1 & 8 \\ 0 & 9 \end{bmatrix}$ and $\mathbf{A}^4 = \begin{bmatrix} 1 & 8 + 72 \\ 0 & 81 \end{bmatrix} = \begin{bmatrix} 1 & 80 \\ 0 & 81 \end{bmatrix}$.

### Core

**6.7.** (a) Let $\mathbf{v}_1, \dots, \mathbf{v}_k$ be independent, and take a sublist. Suppose a combination of the sublist equals $\mathbf{0}$. Give weight $0$ to every vector outside the sublist. This is a combination of the whole list that equals $\mathbf{0}$, so all its weights are $0$, in particular the weights on the sublist. So the sublist is independent.

(b) This is the contrapositive of (a): if a sublist is dependent, the list cannot be independent, since an independent list has only independent sublists.

(c) Give weight $1$ to $\mathbf{0}$ and weight $0$ to every other vector. Then the combination is $\mathbf{0}$ with a nonzero weight, so the list is dependent.

**6.8.** Suppose $c_1\mathbf{1} + c_2\mathbf{x} = \mathbf{0}$, so $c_1 + c_2x_i = 0$ for every $i$. If $x_i \ne x_j$ for some pair, subtract the two equations: $c_2(x_i - x_j) = 0$, so $c_2 = 0$, and then $c_1 = 0$. So the columns are independent. Conversely, if all entries of $\mathbf{x}$ equal $a$, then $\mathbf{x} = a\mathbf{1}$ and $a\mathbf{1} - \mathbf{x} = \mathbf{0}$ is a dependence relation (the weight on $\mathbf{x}$ is $-1 \ne 0$). So independence holds exactly when $\mathbf{x}$ has two different entries.

For the five students the hours are $2, 3, 5, 6, 9$, which are not all equal, so $[\mathbf{1} \ \mathbf{x}]$ has independent columns, and its Gram matrix is invertible, which is what lets us estimate an intercept and a slope. If every student had studied the same time, the hours column would be a multiple of $\mathbf{1}$, the Gram matrix would be singular, and the intercept and slope would not be separately determined: for any $t$, the pair (intercept $+\,at$, slope $-\,t$) gives the same fitted values as (intercept, slope).

**6.9.** (a) Each subject has exactly one sex and one site, so $\mathbf{f} + \mathbf{m} = \mathbf{1}$ and $\mathbf{s}_1 + \mathbf{s}_2 + \mathbf{s}_3 = \mathbf{1}$. The relations are
$$
\mathbf{1} - \mathbf{f} - \mathbf{m} = \mathbf{0}, \qquad \mathbf{1} - \mathbf{s}_1 - \mathbf{s}_2 - \mathbf{s}_3 = \mathbf{0}
$$
with weight vectors $(1, -1, -1, 0, 0, 0)'$ and $(1, 0, 0, -1, -1, -1)'$ on the order $(\mathbf{1}, \mathbf{f}, \mathbf{m}, \mathbf{s}_1, \mathbf{s}_2, \mathbf{s}_3)$. Neither is a multiple of the other, so they are two independent relations.

(b) Suppose $c_0\mathbf{1} + c_1\mathbf{f} + c_2\mathbf{s}_1 + c_3\mathbf{s}_2 = \mathbf{0}$. Read off the six entries, one per subject. Subject 6 (male, site 3) has $\mathbf{f}$, $\mathbf{s}_1$, $\mathbf{s}_2$ all zero, giving $c_0 = 0$. Subject 4 (male, site 1) gives $c_0 + c_2 = 0$, so $c_2 = 0$. Subject 5 (male, site 2) gives $c_0 + c_3 = 0$, so $c_3 = 0$. Subject 3 (female, site 3) gives $c_0 + c_1 = 0$, so $c_1 = 0$. All weights are zero, so the four columns are independent.

(c) The columns $\mathbf{m} = \mathbf{1} - \mathbf{f}$ and $\mathbf{s}_3 = \mathbf{1} - \mathbf{s}_1 - \mathbf{s}_2$ are combinations of the four columns in (b), so the span of all six equals the span of those four. The four are independent, so they are a basis, and the dimension is $4$. (Six columns, two independent relations, $6 - 2 = 4$.)

**6.10.** Write $\mathbf{x} = c_1\mathbf{q}_1 + \cdots + c_k\mathbf{q}_k$. The $\mathbf{q}_j$ are independent by Theorem 6.5, so they are a basis of their span and the $c_j$ are the coordinates. Take the dot product of both sides with $\mathbf{q}_i$:
$$
\mathbf{q}_i'\mathbf{x} = \sum_j c_j\,\mathbf{q}_i'\mathbf{q}_j = c_i\,\mathbf{q}_i'\mathbf{q}_i = c_i
$$
since $\mathbf{q}_i'\mathbf{q}_j = 0$ for $j \ne i$ and $\mathbf{q}_i'\mathbf{q}_i = 1$. So $c_i = \mathbf{q}_i'\mathbf{x}$.

In the example, $\mathbf{q}_1'\mathbf{x} = (4 + 2)/\sqrt{2} = 3\sqrt{2}$ and $\mathbf{q}_2'\mathbf{x} = (4 - 2)/\sqrt{2} = \sqrt{2}$. Check: $3\sqrt{2}\,\mathbf{q}_1 + \sqrt{2}\,\mathbf{q}_2 = 3(1, 1, 0)' + (1, -1, 0)' = (4, 2, 0)'$. (The vector $\mathbf{x}$ is in the span, since its third entry is zero and $\mathbf{q}_1$, $\mathbf{q}_2$ span the plane $x_3 = 0$.)

**6.11.** (a) Suppose $a(\mathbf{v}_1 + \mathbf{v}_2) + b(\mathbf{v}_2 + \mathbf{v}_3) + c(\mathbf{v}_1 + \mathbf{v}_3) = \mathbf{0}$. Collect terms: $(a + c)\mathbf{v}_1 + (a + b)\mathbf{v}_2 + (b + c)\mathbf{v}_3 = \mathbf{0}$. By independence of the $\mathbf{v}_i$, $a + c = 0$, $a + b = 0$, $b + c = 0$. Subtracting the second from the first gives $c = b$, and then the third gives $2b = 0$, so $b = c = 0$ and $a = 0$. The list is independent.

(b) The three vectors add up to $(\mathbf{v}_1 - \mathbf{v}_2) + (\mathbf{v}_2 - \mathbf{v}_3) + (\mathbf{v}_3 - \mathbf{v}_1) = \mathbf{0}$, a dependence relation with weights $(1, 1, 1)$. The list is dependent.

**6.12.** *Independence.* Suppose $\mathbf{X}\mathbf{T}\mathbf{c} = \mathbf{0}$. Then $\mathbf{X}(\mathbf{T}\mathbf{c}) = \mathbf{0}$, so $\mathbf{T}\mathbf{c} = \mathbf{0}$ because the columns of $\mathbf{X}$ are independent, and then $\mathbf{c} = \mathbf{T}^{-1}\mathbf{0} = \mathbf{0}$. *Same space.* A vector in $\mathcal{C}(\mathbf{X}\mathbf{T})$ is $\mathbf{X}\mathbf{T}\mathbf{c} = \mathbf{X}(\mathbf{T}\mathbf{c})$, which is in $\mathcal{C}(\mathbf{X})$. A vector in $\mathcal{C}(\mathbf{X})$ is $\mathbf{X}\mathbf{d} = \mathbf{X}\mathbf{T}(\mathbf{T}^{-1}\mathbf{d})$, which is in $\mathcal{C}(\mathbf{X}\mathbf{T})$. So the two column spaces are equal.

For $\mathbf{X} = [\mathbf{1} \ \mathbf{x}]$, with $\mathbf{x} = (2, 3, 5, 6, 9)'$, the columns are independent (Exercise 6.8). The matrix $\mathbf{T} = \operatorname{diag}(1, 60)$ is invertible, and $\mathbf{X}\mathbf{T} = [\mathbf{1} \ \ 60\,\mathbf{x}]$, whose second column is the hours in minutes, $(120, 180, 300, 360, 540)'$. These columns are independent and span the same plane as $\mathbf{1}$ and $\mathbf{x}$.

**6.13.** We show (a) implies (c) implies (b) implies (a).

(a) implies (c): independent columns mean $\mathcal{N}(\mathbf{A}) = \{\mathbf{0}\}$, and a square matrix with trivial null space is invertible (Chapter 3).

(c) implies (b): for any $\mathbf{b}$ in $\mathbb{R}^n$, $\mathbf{A}(\mathbf{A}^{-1}\mathbf{b}) = \mathbf{b}$ writes $\mathbf{b}$ as a combination of the columns.

(b) implies (a): the $n$ columns span $\mathbb{R}^n$, which has dimension $n$, so by Theorem 6.21 part 4 they are a basis, and in particular independent.

**6.14.** Suppose $\mathbf{K}\mathbf{A} = \mathbf{I}_k$ for some $\mathbf{K}$. If $\mathbf{A}\mathbf{c} = \mathbf{0}$, then $\mathbf{c} = \mathbf{I}_k\mathbf{c} = \mathbf{K}\mathbf{A}\mathbf{c} = \mathbf{K}\mathbf{0} = \mathbf{0}$, so the columns are independent. Conversely, suppose the columns are independent. By the Gram test $\mathbf{A}'\mathbf{A}$ is invertible, and $\mathbf{K} = (\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'$ satisfies $\mathbf{K}\mathbf{A} = (\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'\mathbf{A} = \mathbf{I}_k$.

For a regression design $\mathbf{X}$ with independent columns, $\mathbf{K} = (\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}'$. It is the matrix that Theorem 6.11 uses to find coordinates, and Chapter 10 shows it turns the response vector into the least squares coefficients. The identity $\mathbf{K}\mathbf{X} = \mathbf{I}$ says that when the response is exactly $\mathbf{X}\boldsymbol{\beta}$ for some $\boldsymbol{\beta}$, applying $\mathbf{K}$ returns that $\boldsymbol{\beta}$.

**6.15.** The basis matrices are $\mathbf{S}_1 = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}$ and $\mathbf{S}_2 = \begin{bmatrix} 1 & 0 \\ 2 & 1 \end{bmatrix}$. The inverse of $\mathbf{S}_2$ is $\begin{bmatrix} 1 & 0 \\ -2 & 1 \end{bmatrix}$ (check: $\begin{bmatrix} 1 & 0 \\ 2 & 1 \end{bmatrix}\begin{bmatrix} 1 & 0 \\ -2 & 1 \end{bmatrix} = \mathbf{I}$). Then
$$
\mathbf{S}_{1 \to 2} = \mathbf{S}_2^{-1}\mathbf{S}_1 = \begin{bmatrix} 1 & 0 \\ -2 & 1 \end{bmatrix}\begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 1 \\ -2 & -1 \end{bmatrix}
$$
For $[\mathbf{x}]_{\mathcal{B}_1} = (2, 1)'$ we get $\mathbf{x} = 2(1, 0)' + (1, 1)' = (3, 1)'$, and $\mathbf{S}_{1 \to 2}(2, 1)' = (3, -5)'$. Check: $3(1, 2)' - 5(0, 1)' = (3, 6 - 5)' = (3, 1)'$, the same vector.

**6.16.** (a) $\mathbf{A} = \mathbf{I}^{-1}\mathbf{A}\mathbf{I}$. (b) If $\mathbf{B} = \mathbf{S}^{-1}\mathbf{A}\mathbf{S}$, multiply on the left by $\mathbf{S}$ and on the right by $\mathbf{S}^{-1}$ to get $\mathbf{A} = \mathbf{S}\mathbf{B}\mathbf{S}^{-1} = (\mathbf{S}^{-1})^{-1}\mathbf{B}(\mathbf{S}^{-1})$, and $\mathbf{S}^{-1}$ is invertible. (c) If $\mathbf{B} = \mathbf{S}^{-1}\mathbf{A}\mathbf{S}$ and $\mathbf{C} = \mathbf{T}^{-1}\mathbf{B}\mathbf{T}$, then $\mathbf{C} = \mathbf{T}^{-1}\mathbf{S}^{-1}\mathbf{A}\mathbf{S}\mathbf{T} = (\mathbf{S}\mathbf{T})^{-1}\mathbf{A}(\mathbf{S}\mathbf{T})$, and $\mathbf{S}\mathbf{T}$ is invertible.

For the swap matrix and $\mathbf{S} = \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}$: $\mathbf{A}(1, 1)' = (1, 1)'$ and $\mathbf{A}(1, -1)' = (-1, 1)' = -(1, -1)'$, so $\mathbf{A}\mathbf{S} = \begin{bmatrix} 1 & -1 \\ 1 & 1 \end{bmatrix}$ and
$$
\mathbf{S}^{-1}\mathbf{A}\mathbf{S} = \tfrac{1}{2}\begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}\begin{bmatrix} 1 & -1 \\ 1 & 1 \end{bmatrix} = \tfrac{1}{2}\begin{bmatrix} 2 & 0 \\ 0 & -2 \end{bmatrix} = \begin{bmatrix} 1 & 0 \\ 0 & -1 \end{bmatrix}
$$
In words, the swap leaves the "sum" direction $(1, 1)'$ unchanged and reverses the "difference" direction $(1, -1)'$. It is the reflection across the line where the two entries are equal.

### Stretch

**6.17.** Suppose $\mathbf{X}\mathbf{c} = \mathbf{0}$ with $\mathbf{c} = (c_0, c_1, c_2)'$. Row $i$ of this equation says $p(t_i) = 0$ for the polynomial $p(t) = c_0 + c_1t + c_2t^2$. So $p$ has at least three distinct roots $t_1, t_2, t_3$. A nonzero polynomial of degree at most $2$ has at most $2$ roots, so $p$ is the zero polynomial, which means $c_0 = c_1 = c_2 = 0$. The columns are independent by the null space test. The same argument works for the columns $1, t, \dots, t^{p-1}$ evaluated at $n \ge p$ distinct points: a combination equal to $\mathbf{0}$ is a polynomial of degree at most $p - 1$ with $n \ge p$ distinct roots, so it is the zero polynomial. In regression terms, a polynomial of degree $p - 1$ can be fitted only if the predictor takes at least $p$ distinct values.

**6.18.** Each column $\tilde{\mathbf{a}}_{\ast j}$ of $\tilde{\mathbf{A}}$ lies in $\mathcal{S}$, which is spanned by the columns of $\mathbf{A}$, so by Theorem 6.8 there is exactly one vector $\mathbf{t}_j$ with $\tilde{\mathbf{a}}_{\ast j} = \mathbf{A}\mathbf{t}_j$. Let $\mathbf{T}$ have columns $\mathbf{t}_1, \dots, \mathbf{t}_k$. Then $\tilde{\mathbf{A}} = \mathbf{A}\mathbf{T}$. It is unique: if $\mathbf{A}\mathbf{T} = \mathbf{A}\mathbf{T}'$, each column of $\mathbf{T} - \mathbf{T}'$ is in $\mathcal{N}(\mathbf{A}) = \{\mathbf{0}\}$, so $\mathbf{T} = \mathbf{T}'$. It is invertible: if $\mathbf{T}\mathbf{c} = \mathbf{0}$ then $\tilde{\mathbf{A}}\mathbf{c} = \mathbf{A}\mathbf{T}\mathbf{c} = \mathbf{0}$, so $\mathbf{c} = \mathbf{0}$ because the columns of $\tilde{\mathbf{A}}$ are independent. A square matrix with trivial null space is invertible (Chapter 3). (Exercise 6.12 is the converse: every invertible $\mathbf{T}$ gives a new basis.)

**6.19.** *Spanning.* A vector in $\mathcal{S} + \mathcal{T}$ is $\mathbf{s} + \mathbf{t}$ with $\mathbf{s} \in \mathcal{S}$ and $\mathbf{t} \in \mathcal{T}$. Write $\mathbf{s} = \sum \alpha_i\mathbf{b}_i$ and $\mathbf{t} = \sum \beta_j\mathbf{c}_j$, so $\mathbf{s} + \mathbf{t}$ is a combination of the combined list. *Independence.* Suppose $\sum \alpha_i\mathbf{b}_i + \sum \beta_j\mathbf{c}_j = \mathbf{0}$. Then $\sum \alpha_i\mathbf{b}_i = -\sum \beta_j\mathbf{c}_j$. The left side is in $\mathcal{S}$ and the right side is in $\mathcal{T}$, so this vector is in $\mathcal{S} \cap \mathcal{T} = \{\mathbf{0}\}$. Hence $\sum \alpha_i\mathbf{b}_i = \mathbf{0}$, so every $\alpha_i = 0$ by independence of the $\mathbf{b}$'s, and likewise every $\beta_j = 0$. The combined list is a basis of $\mathcal{S} + \mathcal{T}$ with $k + l$ vectors, so $\dim(\mathcal{S} + \mathcal{T}) = k + l = \dim(\mathcal{S}) + \dim(\mathcal{T})$.

**6.20.** (a) For any invertible $\mathbf{S}$, $\mathbf{S}^{-1}\mathbf{I}_2\mathbf{S} = \mathbf{S}^{-1}\mathbf{S} = \mathbf{I}_2$. So every matrix similar to $\mathbf{I}_2$ is $\mathbf{I}_2$.

(b) The trace of $\mathbf{A}$ is $2$, the same as $\operatorname{tr}(\mathbf{I}_2) = 2$. The matrix $\mathbf{A}$ has pivots in both columns, so $\mathcal{N}(\mathbf{A}) = \{\mathbf{0}\}$ and $\mathbf{A}$ is invertible, as is $\mathbf{I}_2$; both null spaces have dimension $0$. But $\mathbf{A} \ne \mathbf{I}_2$, so by part (a) the two are not similar. The properties of Theorem 6.29 are necessary conditions for similarity and are not sufficient. Telling $\mathbf{A}$ from $\mathbf{I}_2$ takes more information, for example how many independent directions $\mathbf{A}$ only stretches, which is the subject of Chapter 15 and Chapter 19.

The block below checks the numeric answers of the Warm-Up and Core exercises.

```python
A61c = np.array([[1, 4, 7], [2, 5, 8], [3, 6, 9]])
print(A61c @ np.array([1, -2, 1]), rref(A61c)[1])
A61b = np.array([[1, 0, 1], [0, 1, 1], [1, 1, 0]])
print(rref(A61b)[1])

S1 = np.array([[2.0, 1.0], [1.0, 3.0]])
S2 = np.array([[1.0, 1.0], [1.0, -1.0]])
xv = np.array([7.0, 2.0])
print(np.linalg.solve(S2, xv), np.linalg.solve(S1, xv))

A65 = np.array([[1, 2, 0, 3], [2, 4, 1, 7], [3, 6, 1, 10]])
R65, piv65 = rref(A65)
print(R65, piv65)
print(3 * A65[:, 0] + A65[:, 2], A65[:, 3])

A66 = np.array([[1.0, 2.0], [0.0, 3.0]])
S66 = np.array([[1.0, 1.0], [0.0, 1.0]])
B66 = np.linalg.solve(S66, A66 @ S66)
print(B66, np.trace(B66))
print(np.linalg.matrix_power(A66, 4))

f = np.array([1, 1, 1, 0, 0, 0])
m = 1 - f
s1 = np.array([1, 0, 0, 1, 0, 0])
s2 = np.array([0, 1, 0, 0, 1, 0])
s3 = np.array([0, 0, 1, 0, 0, 1])
X69 = np.column_stack([np.ones(6), f, m, s1, s2, s3])
print(rref(X69)[1], rref(np.column_stack([np.ones(6), f, s1, s2]))[1])

q1 = np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
q2 = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
x610 = np.array([4.0, 2.0, 0.0])
print(q1 @ x610, q2 @ x610, 3 * np.sqrt(2), np.sqrt(2))

S1b = np.array([[1.0, 1.0], [0.0, 1.0]])
S2b = np.array([[1.0, 0.0], [2.0, 1.0]])
P = np.linalg.solve(S2b, S1b)
print(P, P @ np.array([2.0, 1.0]))

Aswap = np.array([[0.0, 1.0], [1.0, 0.0]])
print(np.linalg.solve(S2, Aswap @ S2))
```

The printed values match the hand answers: the relation $(1, -2, 1)'$ in 6.1(c), pivots in all three columns for 6.1(b), the coordinates $(4.5, 2.5)'$ and $(3.8, -0.6)'$ in 6.2, the reduced form and pivot columns $0$ and $2$ (in `NumPy` numbering) in 6.5, $\mathbf{B} = \operatorname{diag}(1, 3)$ and $\mathbf{A}^4 = \begin{bmatrix} 1 & 80 \\ 0 & 81 \end{bmatrix}$ in 6.6, four pivots for the six columns in 6.9, the coordinates $3\sqrt{2} \approx 4.243$ and $\sqrt{2} \approx 1.414$ in 6.10, the matrix $\mathbf{S}_{1 \to 2}$ of 6.15, and $\operatorname{diag}(1, -1)$ in 6.16.

## Coding Exercises

**6.C1.** The two functions below apply a tolerance of $10^{-10}$ to the pivots. The first runs elimination on $\mathbf{A}$, and the second runs it on $\mathbf{A}'\mathbf{A}$.

```python
def indep_elim(A, tol=1e-10):
    return len(rref(A, tol)[1]) == A.shape[1]


def indep_gram(A, tol=1e-10):
    return len(rref(A.T @ A, tol)[1]) == A.shape[1]


rng = np.random.default_rng(31)
agree = 0
dep = 0
for t in range(1000):
    n = int(rng.integers(3, 9))
    k = int(rng.integers(2, n + 1))
    A = rng.normal(size=(n, k))
    if t % 2 == 0:
        A[:, -1] = A[:, :-1] @ rng.normal(size=k - 1)
    ge, gg = indep_elim(A), indep_gram(A)
    agree += ge == gg
    dep += not ge
print(agree, dep)

base = rng.normal(size=(20, 2))
combo = base @ rng.normal(size=2)
noise = rng.normal(size=20)
print(" k  elim  gram  matrix_rank")
for k in range(2, 15, 2):
    A = np.column_stack([base, combo + 10.0**-k * noise])
    print(f"{k:2d}  {indep_elim(A)!s:5} {indep_gram(A)!s:5} "
          f"{np.linalg.matrix_rank(A)}")
```

On the first 1,000 matrices the two answers agree every time, and 500 matrices are dependent, as built. The second experiment has a third column that is the combination of the first two plus noise of size $10^{-k}$. For $k = 2$ and $4$ both tests say independent. For $k = 6, 8, 10$ the elimination test still says independent, but the Gram test says dependent. For $k = 12$ and $14$ both say dependent, and `np.linalg.matrix_rank` continues to report 3 until $k = 14$, where it reports 2. The reason for the early failure of the Gram test is that forming $\mathbf{A}'\mathbf{A}$ squares the size of the small direction: a pivot of size $10^{-k}$ in $\mathbf{A}$ becomes a pivot of size about $10^{-2k}$ in $\mathbf{A}'\mathbf{A}$, which falls below the tolerance sooner. The Gram test is exact on paper and fragile in floating point.

**6.C2.** The condition number is large when a matrix is nearly singular, a notion Chapter 21 develops. We print it for $\mathbf{A}$ and for $\mathbf{A}'\mathbf{A}$.

```python
hw = np.array([2, 4, 6, 2])
exam = np.array([3, 7, 8, 5])
z = np.array([1.0, -1.0, 1.0, -1.0])
print(" k   cond(A)      cond(A'A)    cond(A)^2")
for k in (1, 3, 5, 7, 9):
    eps = 10.0**-k
    A = np.column_stack([hw, exam, hw + exam + eps * z])
    c1 = np.linalg.cond(A)
    c2 = np.linalg.cond(A.T @ A)
    print(f"{k:2d}  {c1:.3e}  {c2:.3e}  {c1**2:.3e}")
```

The condition number of $\mathbf{A}$ grows by about a factor of $100$ each time $\varepsilon$ shrinks by that factor, from about $4 \times 10^{2}$ at $k = 1$ to $4 \times 10^{10}$ at $k = 9$. The condition number of $\mathbf{A}'\mathbf{A}$ matches the square of the condition number of $\mathbf{A}$ for small $k$ (at $k = 1$, $1.611 \times 10^5$ against $1.611 \times 10^5$), and at $k = 7$ and beyond it stops growing the way the square would, because the numbers are at the limit of double precision, around $10^{17}$. This is the same squaring we saw in Exercise 6.C1: the Gram matrix has the square of the sensitivity, so a Gram test with a fixed tolerance gives up sooner than elimination on $\mathbf{A}$.

**6.C3.** We compute $\mathbf{B}$ with `np.linalg.solve(S, A @ S)`, which solves $\mathbf{S}\mathbf{B} = \mathbf{A}\mathbf{S}$ and gives $\mathbf{S}^{-1}\mathbf{A}\mathbf{S}$ without forming an inverse. The coordinates in a basis are found the same way.

```python
rng = np.random.default_rng(5)
S = rng.normal(size=(4, 4))
A = rng.normal(size=(4, 4))
x = rng.normal(size=4)

B = np.linalg.solve(S, A @ S)
cx = np.linalg.solve(S, x)
cAx = np.linalg.solve(S, A @ x)
print(np.allclose(cAx, B @ cx))
print(np.isclose(np.trace(B), np.trace(A)))
A3 = np.linalg.matrix_power(A, 3)
print(np.allclose(np.linalg.matrix_power(B, 3), np.linalg.solve(S, A3 @ S)))

S2 = rng.normal(size=(4, 4))
P = np.linalg.solve(S2, S)
print(np.allclose(np.linalg.solve(S2, x), P @ cx))
```

All four checks print `True`. The first is Theorem 6.26, the second and third are parts 2 and 1 of Theorem 6.29, and the last is Theorem 6.24: the matrix $\mathbf{S}_{1 \to 2} = \mathbf{S}_2^{-1}\mathbf{S}_1$ (here `S` plays the role of $\mathbf{S}_1$ and `S2` of $\mathbf{S}_2$) turns the coordinates of $\mathbf{x}$ in the first basis into its coordinates in the second.

**6.C4.** The table is a $50 \times 3$ matrix of abilities times a $3 \times 8$ matrix of loadings, so every column is a combination of the three ability vectors.

```python
rng = np.random.default_rng(8)
n, p, r = 50, 8, 3
abil = rng.normal(size=(n, r))
load = rng.normal(size=(p, r))
Xe = abil @ load.T
print(len(rref(Xe)[1]), np.linalg.matrix_rank(Xe))

Xn = Xe + 0.01 * rng.normal(size=Xe.shape)
print(len(rref(Xn)[1]), np.linalg.matrix_rank(Xn))
print(np.linalg.matrix_rank(Xn, tol=1.0))
```

Without noise, the table has 3 pivot columns and `matrix_rank` returns 3, as Theorem 6.17 predicts: all eight columns lie in the span of three vectors, so at most three of them can be independent. With noise of standard deviation $0.01$ in every entry, both methods report 8. The dimension jumped because exact dependence is a knife-edge condition: any noise that is not confined to the three-dimensional span makes all eight columns independent. The extra five directions, though, are tiny compared with the first three. Asking `matrix_rank` to ignore directions below a size of $1.0$ (the argument `tol=1.0`, whose meaning Chapter 7 explains) returns 3 again. A "dimension of about 3" therefore means three directions that carry the signal and several that carry only noise, which Chapters 16 and 18 learn to separate.
