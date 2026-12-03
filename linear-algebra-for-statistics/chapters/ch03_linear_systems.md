# Chapter 3: Linear Systems and Elimination

Section 1.2.2 ended with a question: given some vectors and a target, which weights combine the vectors into the target? We answered it for two vectors in the plane by substituting one equation into the other. That is already a linear system, and it is the problem behind most of applied linear algebra. Fitting a line to data, balancing a heat flow along a rod, and finding the coefficients of a regression all reduce to solving a system of the form $\mathbf{A}\mathbf{x} = \mathbf{b}$, where the matrix $\mathbf{A}$ and the vector $\mathbf{b}$ are known and the vector $\mathbf{x}$ is wanted.

This chapter teaches the one algorithm that solves such systems, Gaussian elimination, and then uses it to learn what a system can and cannot do. Elimination is the method from school (subtract a multiple of one equation from another to remove an unknown) organized so that it works for any size and so that a computer can run it. Looking at what happens when it breaks down, at a zero where a pivot should be, tells us when a system has no solution and when it has many. Writing each step as a matrix product leads to the inverse of a matrix, and counting the steps tells us what a solution costs and why a computer solves a system without ever forming the inverse.

By the end you will be able to solve a system by hand, read the whole solution set from the reduced row echelon form, explain what a zero pivot means, write elimination as a product of matrices, decide when a square matrix has an inverse, and implement elimination in `NumPy` in about twenty lines. A running example, a three-point heat problem on a rod, appears at the end of the chapter and returns in later chapters on factorizations and iterative methods.

> **Chapter at a Glance**
>
> - **Three pictures (§3.1):** A system $\mathbf{A}\mathbf{x} = \mathbf{b}$ is a set of lines or planes (rows) and a question about combinations of columns, and it has no solution, one solution, or infinitely many.
> - **Elimination (§3.2):** Forward elimination turns a system into a triangular one, and back substitution finishes it. A zero pivot signals a row swap or a free direction.
> - **Reduced echelon form (§3.3):** Gauss-Jordan elimination ends in a unique form from which the whole solution set can be read.
> - **Elementary matrices (§3.4):** Every row operation is a multiplication on the left by a matrix $\mathbf{E}$.
> - **Free variables (§3.5):** When there are fewer pivots than unknowns, solutions come as one particular solution plus solutions of $\mathbf{A}\mathbf{x} = \mathbf{0}$.
> - **Inverse (§3.6):** $\mathbf{A}^{-1}$ exists exactly when there are as many pivots as unknowns, and it is rarely computed.
> - **Cost and round-off (§3.7):** Elimination costs about $n^3/3$ multiply-subtract steps, and the order of the rows decides whether round-off ruins the answer.
> - **Lab (§3.8):** Elimination from scratch, compared with `np.linalg.solve`, and exact arithmetic with `SymPy`.

---

## 3.1 Solving $\mathbf{A}\mathbf{x} = \mathbf{b}$: The Row Picture, the Column Picture, and Three Outcomes

We use four facts from earlier chapters, stated here so that nothing is assumed silently. A *linear combination* of vectors is a sum of scalar multiples of them (Chapter 1). For an $m \times n$ matrix $\mathbf{A}$ with columns $\mathbf{a}_{\ast 1}, \dots, \mathbf{a}_{\ast n}$ and a vector $\mathbf{x} \in \mathbb{R}^n$, the product $\mathbf{A}\mathbf{x}$ is the linear combination of the columns with the entries of $\mathbf{x}$ as weights (Section 2.3):

$$
\mathbf{A}\mathbf{x} = x_1\mathbf{a}_{\ast 1} + x_2\mathbf{a}_{\ast 2} + \cdots + x_n\mathbf{a}_{\ast n}
$$

The same product lists the dot products of the rows with $\mathbf{x}$: its $i$th entry is $\mathbf{a}_{i\ast}'\mathbf{x}$ (also Section 2.3). Because the dot product is linear in each argument (Section 1.4), the product is linear in $\mathbf{x}$: $\mathbf{A}(c\,\mathbf{x} + d\,\mathbf{z}) = c\,\mathbf{A}\mathbf{x} + d\,\mathbf{A}\mathbf{z}$. And the rows of a product are combinations of the rows of the second factor, with weights taken from the rows of the first factor (Section 2.4), which we use from Section 3.4 on.

> **Recall.** Two equations in two unknowns, such as $x + y = 3$ and $x + 3y = 7$, describe two lines in the plane. You solved them by subtracting one equation from the other to remove $x$, and then solved for $y$. Elimination is that move, made systematic.

**Example 3.1 (Fitting a line through two points).** Two measurements are made up for this example: at times $t = 1$ and $t = 3$ the readings are $y = 3$ and $y = 7$. We want the line $y = w_0 + w_1 t$ through both points, so we want the intercept $w_0$ and the slope $w_1$. Each point gives one equation:

$$
\begin{aligned}
w_0 + 1\,w_1 &= 3 \\
w_0 + 3\,w_1 &= 7
\end{aligned}
\qquad\text{that is,}\qquad
\begin{bmatrix} 1 & 1 \\ 1 & 3 \end{bmatrix}
\begin{bmatrix} w_0 \\ w_1 \end{bmatrix}
= \begin{bmatrix} 3 \\ 7 \end{bmatrix}
$$

Subtracting the first equation from the second gives $2w_1 = 4$, so $w_1 = 2$, and then $w_0 = 3 - 2 = 1$. The line is $y = 1 + 2t$.

**Definition 3.2 (Linear system).** A *linear system* of $m$ equations in $n$ unknowns is the problem of finding $\mathbf{x} \in \mathbb{R}^n$ with $\mathbf{A}\mathbf{x} = \mathbf{b}$, where $\mathbf{A}$ is an $m \times n$ matrix (the *coefficient matrix*) and $\mathbf{b} \in \mathbb{R}^m$. A vector $\mathbf{x}$ with $\mathbf{A}\mathbf{x} = \mathbf{b}$ is a *solution*. The system is *consistent* if it has at least one solution.

The system of Example 3.1 can be read in two ways, and the two readings give two pictures. Figure 3.1 draws both.

**The row picture.** Each equation is one line in the plane of the unknowns. The solution is the point that lies on every line. In Example 3.1 the first line is $w_0 + w_1 = 3$, the second is $w_0 + 3w_1 = 7$, and they cross at $(1, 2)$. With three unknowns each equation is a plane in space, and the solution is a point on all the planes.

**The column picture.** By the formula above, the system asks for weights with $w_0\,\mathbf{a}_{\ast 1} + w_1\,\mathbf{a}_{\ast 2} = \mathbf{b}$: how do we combine the columns to reach $\mathbf{b}$? This is the question of Section 1.2.2. In the example, $1\cdot(1, 1)' + 2\cdot(1, 3)' = (3, 7)'$, one step along the first column and two steps along the second.

![Figure 3.1. The system $w_0 + w_1 = 3$, $w_0 + 3w_1 = 7$ in two pictures. Left: the row picture, two lines that cross at the solution $(1, 2)$. Right: the column picture, where one copy of the first column followed by two copies of the second column reaches $\mathbf{b} = (3, 7)'$.](../figures/ch03/fig_3_1_row_column.png)

The column picture gives a plain restatement of consistency: $\mathbf{A}\mathbf{x} = \mathbf{b}$ has a solution exactly when $\mathbf{b}$ is a linear combination of the columns of $\mathbf{A}$. Whether a given $\mathbf{b}$ can be reached depends on how the columns sit relative to each other, as in Figure 1.2.

**Example 3.3 (Lines that are parallel or equal).** Keep the same shape of system but change the coefficients to $\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 2 & 4 \end{bmatrix}$. The second column is twice the first, so the columns lie on one line through the origin. Take two right-hand sides.

- With $\mathbf{b} = (3, 7)'$ the equations are $x_1 + 2x_2 = 3$ and $2x_1 + 4x_2 = 7$. Doubling the first gives $2x_1 + 4x_2 = 6$, which contradicts the second. The two lines are parallel and never meet, and the vector $(3, 7)'$ is not on the line of the columns. There is no solution.
- With $\mathbf{b} = (3, 6)'$ the second equation is twice the first, so both describe the same line. Every point of the line $x_1 + 2x_2 = 3$ is a solution, for instance $(3, 0)'$, $(1, 1)'$, and $(-1, 2)'$. There are infinitely many solutions, and $(3, 6)'$ is on the line of the columns.

![Figure 3.2. The same coefficient matrix with two right-hand sides. Top row: the row pictures, parallel lines (no solution) and one line drawn twice (infinitely many solutions). Bottom row: the column pictures, where both columns lie along one line, and the target is off that line in the first case and on it in the second.](../figures/ch03/fig_3_2_singular.png)

Every linear system falls into one of the three cases seen so far, and no others.

**Theorem 3.4 (Three outcomes).** A linear system $\mathbf{A}\mathbf{x} = \mathbf{b}$ has no solution, exactly one solution, or infinitely many solutions.

*Proof.* Suppose the system has two different solutions $\mathbf{x}$ and $\mathbf{z}$. We show that it has infinitely many. For any real number $t$, let $\mathbf{w}_t = \mathbf{x} + t(\mathbf{z} - \mathbf{x})$. By linearity of the product,

$$
\mathbf{A}\mathbf{w}_t = \mathbf{A}\mathbf{x} + t\bigl(\mathbf{A}\mathbf{z} - \mathbf{A}\mathbf{x}\bigr) = \mathbf{b} + t(\mathbf{b} - \mathbf{b}) = \mathbf{b}
$$

so every $\mathbf{w}_t$ is a solution. Because $\mathbf{z} \ne \mathbf{x}$, different values of $t$ give different vectors (the entries of $\mathbf{w}_t$ that differ between $\mathbf{x}$ and $\mathbf{z}$ change with $t$). So there are infinitely many solutions. Hence a system with at least two solutions has infinitely many, and the remaining possibilities are none or one.

$\square$

The geometric content is that solutions, if more than one, form a line, plane, or higher-dimensional flat set. Section 3.5 describes that set exactly.

The code below solves Example 3.1 with the library routine `np.linalg.solve`, and then hands it the matrix of Example 3.3. The first call returns the answer $(1, 2)'$. The second matrix has no inverse, and the routine raises an error rather than guess.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)

A = np.array([[1.0, 1.0], [1.0, 3.0]])
b = np.array([3.0, 7.0])
print(np.linalg.solve(A, b))

B = np.array([[1.0, 2.0], [2.0, 4.0]])
try:
    np.linalg.solve(B, np.array([3.0, 6.0]))
except np.linalg.LinAlgError as err:
    print("error:", err)
```

Even for $\mathbf{b} = (3, 6)'$, which does have solutions, the routine refuses: it is built for matrices with exactly one solution for every $\mathbf{b}$, and says so by failing. Sections 3.3 and 3.5 handle the other cases.

---

## 3.2 Gaussian Elimination

The method of Example 3.1 was to subtract a multiple of one equation from another so that an unknown disappears. Gaussian elimination repeats this until the system is easy to read.

**Definition 3.5 (Elementary row operations).** The three *elementary row operations* on a system (or on a matrix) are:

1. *Replace:* add a multiple of one row to another row.
2. *Interchange:* swap two rows.
3. *Scale:* multiply a row by a nonzero number.

When we apply them to a system, we apply them to the matrix $\mathbf{A}$ and the right-hand side $\mathbf{b}$ together. It is convenient to store both in one table, the *augmented matrix* $[\mathbf{A} \mid \mathbf{b}]$, whose last column is $\mathbf{b}$. We write $\text{row}_i \leftarrow \text{row}_i - m\,\text{row}_k$ for a replace operation.

The operations are safe because they do not change which vectors solve the system.

**Theorem 3.6 (Row operations preserve solutions).** If one system is obtained from another by a sequence of elementary row operations, the two systems have the same solutions.

*Proof.* It is enough to treat a single operation. Each operation can be undone by an operation of the same type: adding $c$ times row $k$ to row $i$ is undone by adding $-c$ times row $k$ to row $i$; a swap is undone by the same swap; scaling a row by $c \ne 0$ is undone by scaling by $1/c$. Now take a solution $\mathbf{x}$ of the original system. Every equation of the new system is either an original equation, or a nonzero multiple of one, or an original equation plus a multiple of another, so $\mathbf{x}$ satisfies it. Hence every solution of the original system solves the new one. The new system turns back into the original by the undoing operation, so by the same argument every solution of the new system solves the original.

$\square$

### 3.2.1 Forward Elimination and Back Substitution

**Example 3.7 (A 3 by 3 system).** Consider

$$
\begin{aligned}
2x_1 + x_2 + x_3 &= 3 \\
4x_1 + 3x_2 + 4x_3 &= 6 \\
6x_1 + 5x_2 + 9x_3 &= 7
\end{aligned}
$$

The augmented matrix is the table below. The entry 2 in the upper left corner is the first *pivot*: it is the number we use to clear the rest of its column. To clear the 4 we subtract $2$ times row 1 from row 2, and to clear the 6 we subtract $3$ times row 1 from row 3. The numbers 2 and 3 are the *multipliers*, each equal to the entry to be cleared divided by the pivot.

$$
\left[\begin{array}{ccc|c} 2 & 1 & 1 & 3 \\ 4 & 3 & 4 & 6 \\ 6 & 5 & 9 & 7 \end{array}\right]
\;\longrightarrow\;
\left[\begin{array}{ccc|c} 2 & 1 & 1 & 3 \\ 0 & 1 & 2 & 0 \\ 0 & 2 & 6 & -2 \end{array}\right]
$$

The next pivot is the 1 in the middle, and the multiplier is $2/1 = 2$. Subtracting $2$ times row 2 from row 3 leaves

$$
\left[\begin{array}{ccc|c} 2 & 1 & 1 & 3 \\ 0 & 1 & 2 & 0 \\ 0 & 0 & 2 & -2 \end{array}\right]
$$

The matrix on the left is upper triangular, and its pivots are $2$, $1$, $2$. This stage is called *forward elimination*. The last equation says $2x_3 = -2$, so $x_3 = -1$. The middle equation says $x_2 + 2x_3 = 0$, so $x_2 = 0 - 2(-1) = 2$. The first says $2x_1 + x_2 + x_3 = 3$, so $2x_1 = 3 - 2 + 1 = 2$ and $x_1 = 1$. Working up from the last equation is *back substitution*. The solution is $\mathbf{x} = (1, 2, -1)'$, and the check $\mathbf{A}\mathbf{x}$ gives $2 + 2 - 1 = 3$, $4 + 6 - 4 = 6$, $6 + 10 - 9 = 7$.

Back substitution always works when the diagonal of the triangular matrix has no zeros.

**Theorem 3.8 (Back substitution).** Let $\mathbf{U}$ be an $n \times n$ upper triangular matrix whose diagonal entries $u_{11}, \dots, u_{nn}$ are all nonzero. Then for every $\mathbf{c}$ the system $\mathbf{U}\mathbf{x} = \mathbf{c}$ has exactly one solution, given by

$$
x_i = \frac{1}{u_{ii}}\Bigl(c_i - \sum_{j=i+1}^{n} u_{ij}x_j\Bigr), \qquad i = n, n-1, \dots, 1
$$

*Proof.* Row $i$ of $\mathbf{U}\mathbf{x} = \mathbf{c}$ reads $u_{ii}x_i + \sum_{j > i} u_{ij}x_j = c_i$, because $\mathbf{U}$ is zero to the left of the diagonal. For $i = n$ the sum is empty and the equation forces $x_n = c_n/u_{nn}$. Suppose $x_{i+1}, \dots, x_n$ are already determined. Then row $i$ is an equation in $x_i$ alone with the nonzero coefficient $u_{ii}$, and it forces the value in the formula. So any solution must have these entries, which proves there is at most one. The entries computed this way satisfy every row by construction, so there is exactly one.

$\square$

The two stages fit in a few lines of `NumPy`. The function `forward_eliminate` works on a copy of the data, swaps rows when it meets a zero pivot (Section 3.2.2 explains why), skips a column that has no usable pivot, and counts multiply-subtract operations on the entries of the matrix, which Section 3.7 uses. The option `partial` is explained in Section 3.7 and is off for now. The function `solve_by_elimination` raises an error if a zero pivot remains. (Code counts from zero, so row 1 of the text is row 0 of an array.)

```python
def forward_eliminate(A, b, partial=False):
    """Reduce [A | b] to upper triangular form. Returns U, c, ops."""
    U = np.array(A, dtype=float)
    c = np.array(b, dtype=float)
    n = U.shape[0]
    ops = 0
    for k in range(n - 1):
        col = U[k:, k]
        if partial:
            p = k + np.argmax(np.abs(col))
        else:
            nonzero = np.nonzero(col)[0]
            p = k + (nonzero[0] if len(nonzero) else 0)
        if U[p, k] == 0:
            continue
        if p != k:
            U[[k, p]] = U[[p, k]]
            c[[k, p]] = c[[p, k]]
        for i in range(k + 1, n):
            m = U[i, k] / U[k, k]
            U[i, k] = 0.0
            U[i, k + 1:] -= m * U[k, k + 1:]
            c[i] -= m * c[k]
            ops += n - k - 1
    return U, c, ops


def back_substitute(U, c):
    """Solve U x = c for upper triangular U with nonzero diagonal."""
    n = len(c)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (c[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


def solve_by_elimination(A, b, partial=False):
    U, c, _ = forward_eliminate(A, b, partial)
    zero = np.nonzero(np.diag(U) == 0)[0]
    if len(zero) > 0:
        raise np.linalg.LinAlgError(f"zero pivot in row {zero[0]}")
    return back_substitute(U, c)


A = np.array([[2, 1, 1], [4, 3, 4], [6, 5, 9]])
b = np.array([3, 6, 7])
U, c, ops = forward_eliminate(A, b)
print(U)
print(c, ops)
print(solve_by_elimination(A, b), np.linalg.solve(A, b))
```

The printed $\mathbf{U}$ and $\mathbf{c}$ are the triangular system found by hand, and the solutions from our function and from the library agree. We compare the two routines on larger systems in Section 3.8.

### 3.2.2 What a Zero Pivot Means

Forward elimination divides by the pivot, so a pivot of zero needs attention. There are two different situations, and one example of each shows the difference.

**Example 3.9 (A zero pivot that a swap repairs).** Let $\mathbf{A} = \begin{bmatrix} 1 & 1 & 1 \\ 2 & 2 & 5 \\ 1 & 2 & 4 \end{bmatrix}$ and $\mathbf{b} = (2, 1, 0)'$. After clearing column 1 (subtract $2$ times row 1 from row 2 and $1$ times row 1 from row 3) we get

$$
\left[\begin{array}{ccc|c} 1 & 1 & 1 & 2 \\ 0 & 0 & 3 & -3 \\ 0 & 1 & 3 & -2 \end{array}\right]
$$

The second pivot position holds a zero, but the entry below it is 1. Swapping rows 2 and 3 puts a nonzero entry in the pivot position and leaves an upper triangular system with pivots $1$, $1$, $3$. Back substitution gives $x_3 = -1$, $x_2 = -2 + 3 = 1$, $x_1 = 2 - 1 + 1 = 2$. The system has the unique solution $(2, 1, -1)'$. A zero pivot with a nonzero entry below it is only a matter of row order.

**Example 3.10 (A zero pivot that no swap repairs).** Change the third row to $(3, 3, 6)$ and keep the first two rows: $\mathbf{A} = \begin{bmatrix} 1 & 1 & 1 \\ 2 & 2 & 5 \\ 3 & 3 & 6 \end{bmatrix}$. Clearing column 1 leaves, for a right-hand side $\mathbf{b} = (b_1, b_2, b_3)'$,

$$
\left[\begin{array}{ccc|c} 1 & 1 & 1 & b_1 \\ 0 & 0 & 3 & b_2 - 2b_1 \\ 0 & 0 & 3 & b_3 - 3b_1 \end{array}\right]
\;\longrightarrow\;
\left[\begin{array}{ccc|c} 1 & 1 & 1 & b_1 \\ 0 & 0 & 3 & b_2 - 2b_1 \\ 0 & 0 & 0 & b_3 - b_2 - b_1 \end{array}\right]
$$

where the second step subtracts row 2 from row 3. Now the second pivot position is zero and so is every entry below it, so no swap helps. The last row reads $0 = b_3 - b_2 - b_1$. If $\mathbf{b} = (2, 1, 4)'$ the right side is $4 - 1 - 2 = 1$, the last equation says $0 = 1$, and the system has no solution. If $\mathbf{b} = (2, 1, 3)'$ the right side is $0$, and the last equation says $0 = 0$. The surviving equations are $x_1 + x_2 + x_3 = 2$ and $3x_3 = -3$. They give $x_3 = -1$, $x_1 + x_2 = 3$, and $x_2$ is unconstrained: for each value $x_2 = t$ there is the solution $(3 - t, t, -1)'$. The system has infinitely many solutions.

So a zero pivot that cannot be repaired by a swap reports a fact about the matrix: it has dependent rows, meaning a row of $\mathbf{A}$ that is a combination of the others. Then the system has either no solution or infinitely many, and which one depends on whether the right-hand side obeys the same dependency. The unknown with no pivot in its column, $x_2$ here, is called a *free variable*, and Sections 3.3 and 3.5 organize this properly. The code confirms both examples. The routine swaps rows for the first and raises an error for the second, as designed.

```python
A1 = np.array([[1, 1, 1], [2, 2, 5], [1, 2, 4]])
print(solve_by_elimination(A1, np.array([2, 1, 0])))

A2 = np.array([[1, 1, 1], [2, 2, 5], [3, 3, 6]])
try:
    solve_by_elimination(A2, np.array([2, 1, 3]))
except np.linalg.LinAlgError as err:
    print("error:", err)
```

The error message reports the zero pivot (in row 1, counting from zero). Section 3.5 shows how to solve a system like this one, instead of giving up.

---

## 3.3 Gauss-Jordan Elimination and the Reduced Row Echelon Form

Forward elimination stops at an upper triangular shape. For matrices that are not square, or that have missing pivots, we need a general shape, and we then go one step further, clearing the entries above each pivot too.

**Definition 3.11 (Echelon forms).** A matrix is in *row echelon form* if every zero row is below every nonzero row, and the first nonzero entry of each nonzero row (its *leading entry*) lies in a column strictly to the right of the leading entry of the row above. The leading entries are the *pivots*, a column that contains a pivot is a *pivot column*, and any other column is a *free column*. A matrix is in *reduced row echelon form* (RREF) if, in addition, every pivot equals 1 and every pivot is the only nonzero entry in its column.

Forward elimination, extended to $m \times n$ matrices by skipping any column that has no usable pivot, produces a row echelon form. Gauss-Jordan elimination continues: scale each pivot row so the pivot is 1, and subtract multiples of it from the rows above to clear its column. We write $\operatorname{rref}(\mathbf{A})$ for the result.

**Example 3.12 (From $\mathbf{A}$ to its RREF).** Let

$$
\mathbf{A} = \begin{bmatrix} 1 & 2 & 1 & 0 & 3 \\ 2 & 4 & 3 & 2 & 5 \\ 1 & 2 & 2 & 2 & 2 \end{bmatrix}
$$

Clear column 1: subtract $2$ times row 1 from row 2, and $1$ times row 1 from row 3. This gives

$$
\begin{bmatrix} 1 & 2 & 1 & 0 & 3 \\ 0 & 0 & 1 & 2 & -1 \\ 0 & 0 & 1 & 2 & -1 \end{bmatrix}
$$

Column 2 has no nonzero entry below row 1, so it has no pivot, and we move to column 3. The pivot is the 1 in row 2. Subtract row 2 from row 3 to get a zero row, which finishes forward elimination:

$$
\begin{bmatrix} 1 & 2 & 1 & 0 & 3 \\ 0 & 0 & 1 & 2 & -1 \\ 0 & 0 & 0 & 0 & 0 \end{bmatrix}
$$

The pivots are the leading entries in columns 1 and 3. The pivots are already 1, so the remaining step is to clear the 1 above the pivot of column 3, by subtracting row 2 from row 1:

$$
\operatorname{rref}(\mathbf{A}) = \begin{bmatrix} 1 & 2 & 0 & -2 & 4 \\ 0 & 0 & 1 & 2 & -1 \\ 0 & 0 & 0 & 0 & 0 \end{bmatrix}
$$

The pivot columns are 1 and 3, and the free columns are 2, 4, and 5.

The row echelon form that forward elimination produces depends on the choices made along the way (Exercise 3.15 gives an example). The reduced form does not.

**Theorem 3.13 (Uniqueness of the RREF).** Every matrix can be reduced to a reduced row echelon form by elementary row operations, and the result does not depend on the sequence of operations used. Equivalently, if $\mathbf{F}_1$ and $\mathbf{F}_2$ are both in reduced row echelon form and both are obtained from $\mathbf{A}$ by row operations, then $\mathbf{F}_1 = \mathbf{F}_2$.

*Proof.* Existence is the algorithm just described: it clears one pivot column after another and stops after the last column. For uniqueness, we use only Theorem 3.6. Applying that theorem to the systems with zero right-hand side, the vectors $\mathbf{x}$ with $\mathbf{A}\mathbf{x} = \mathbf{0}$, the vectors with $\mathbf{F}_1\mathbf{x} = \mathbf{0}$, and the vectors with $\mathbf{F}_2\mathbf{x} = \mathbf{0}$ are the same set. By the column description of the product, a vector $\mathbf{x}$ in this set is a list of weights with $\sum_j x_j\,\mathbf{f}_{\ast j} = \mathbf{0}$, so the three matrices have the same relations among their columns. In particular, column $j$ of $\mathbf{F}_1$ is a combination of columns $1, \dots, j - 1$ if and only if column $j$ of $\mathbf{F}_2$ is, with the same weights (set $x_j = -1$ and $x_i = 0$ for $i > j$).

Look at the columns of a matrix $\mathbf{F}$ in reduced form (either $\mathbf{F}_1$ or $\mathbf{F}_2$, with columns written $\mathbf{f}_{\ast j}$). Suppose $j$ is a pivot column and its pivot is in row $k$, so it is the $k$th pivot. Rows $k, k+1, \dots$ have their leading entries in columns $j$ or later, so every column before $j$ is zero in rows $k$ and below. The columns before $j$ therefore have nonzero entries only in rows $1, \dots, k - 1$, and column $j$ is the standard basis vector $\mathbf{e}_k$ (the pivot is 1 and clears its column). So column $j$ is not a combination of the columns before it. Now suppose $j$ is a free column and exactly $k - 1$ pivots lie before it. Every row $k$ or later has its leading entry after column $j$ or is zero, so column $j$ is zero in those rows. Its nonzero entries sit in rows $1, \dots, k - 1$ and equal the weights in

$$
\mathbf{f}_{\ast j} = \sum_{i=1}^{k-1} f_{ij}\,\mathbf{e}_i
$$

and $\mathbf{e}_1, \dots, \mathbf{e}_{k-1}$ are the earlier pivot columns. So in a reduced matrix, the pivot columns are exactly the columns that are not combinations of earlier columns. Since $\mathbf{F}_1$ and $\mathbf{F}_2$ have the same column relations, they have the same pivot columns. For a free column $j$, the weights $f_{ij}$ with which $\mathbf{f}_{\ast j}$ is a combination of the earlier pivot columns $\mathbf{e}_1, \dots, \mathbf{e}_{k-1}$ must then also be the weights that express $\mathbf{f}^{(2)}_{\ast j}$ through the earlier pivot columns of $\mathbf{F}_2$, which are the same vectors $\mathbf{e}_1, \dots, \mathbf{e}_{k-1}$. Hence $f^{(2)}_{ij} = f_{ij}$ for $i < k$, and both columns are zero below. Every column of $\mathbf{F}_2$ agrees with that of $\mathbf{F}_1$.

$\square$

The proof shows more than was asked: which columns are pivot columns depends only on $\mathbf{A}$, even if the pivot values do not. Chapter 7 gives the number of pivot columns a name, the rank.

For a system, apply the same operations to $[\mathbf{A} \mid \mathbf{b}]$. When $\mathbf{A}$ is square with a pivot in every column, the reduced form is the identity matrix with the solution in the last column, so the answer can be read off without back substitution.

```python
def rref(A, tol=1e-12):
    """Gauss-Jordan elimination. Returns R and the pivot columns."""
    R = np.array(A, dtype=float)
    m, n = R.shape
    pivots = []
    row = 0
    for col in range(n):
        if row == m:
            break
        p = row + np.argmax(np.abs(R[row:, col]))
        if abs(R[p, col]) < tol:
            continue
        R[[row, p]] = R[[p, row]]
        R[row] /= R[row, col]
        for i in range(m):
            if i != row:
                R[i] -= R[i, col] * R[row]
        pivots.append(col)
        row += 1
    R[np.abs(R) < tol] = 0.0
    return R, pivots


M = np.array([[1, 2, 1, 0, 3], [2, 4, 3, 2, 5], [1, 2, 2, 2, 2]])
R, piv = rref(M)
print(R)
print(piv)
```

The output matches Example 3.12, with the pivot columns reported as 0 and 2 because `Python` counts from zero. The function picks the largest entry in the column as the pivot, which does not change the answer by Theorem 3.13 and is a good habit for round-off (Section 3.7).

---

## 3.4 Elementary Matrices

Every row operation can be written as a multiplication. This turns the whole of elimination into algebra with matrices, which is how the later factorizations are built.

**Definition 3.14 (Elementary matrix).** An *elementary matrix* is a matrix obtained by applying one elementary row operation to the identity matrix $\mathbf{I}$. We write $\mathbf{E}_{ij}(c)$ for the matrix of the operation $\text{row}_i \leftarrow \text{row}_i + c\,\text{row}_j$, $\boldsymbol{\Pi}_{ij}$ for the matrix that swaps rows $i$ and $j$ (a permutation matrix), and $\mathbf{E}_i(c)$ for the matrix that multiplies row $i$ by $c \ne 0$.

For a $3 \times 3$ system, the operation "subtract $2$ times row 1 from row 3" is $\text{row}_3 \leftarrow \text{row}_3 + (-2)\,\text{row}_1$, so

$$
\mathbf{E}_{31}(-2) = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ -2 & 0 & 1 \end{bmatrix},
\qquad
\boldsymbol{\Pi}_{23} = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 0 & 1 \\ 0 & 1 & 0 \end{bmatrix},
\qquad
\mathbf{E}_2(5) = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 5 & 0 \\ 0 & 0 & 1 \end{bmatrix}
$$

**Theorem 3.15 (Row operations are left multiplications).** Let $\mathbf{E}$ be the elementary matrix of a row operation, and let $\mathbf{A}$ be any matrix with $m$ rows. Then $\mathbf{E}\mathbf{A}$ is the matrix obtained by applying that same row operation to $\mathbf{A}$. Every elementary matrix is invertible in the following sense: the inverse operation has an elementary matrix $\mathbf{E}^{*}$ with $\mathbf{E}^{*}\mathbf{E} = \mathbf{E}\mathbf{E}^{*} = \mathbf{I}$.

*Proof.* Row $i$ of $\mathbf{E}\mathbf{A}$ is the combination of the rows of $\mathbf{A}$ whose weights are the entries of row $i$ of $\mathbf{E}$ (Section 2.4). Consider each type. For $\mathbf{E}_{ij}(c)$, row $i$ of $\mathbf{E}$ has a 1 in position $i$ and $c$ in position $j$, so row $i$ of $\mathbf{E}\mathbf{A}$ is $\mathbf{a}_{i\ast}' + c\,\mathbf{a}_{j\ast}'$, and every other row of $\mathbf{E}$ is a row of $\mathbf{I}$, which copies the corresponding row of $\mathbf{A}$. For $\boldsymbol{\Pi}_{ij}$, row $i$ of $\mathbf{E}$ is the $j$th row of $\mathbf{I}$ and vice versa, so rows $i$ and $j$ of $\mathbf{A}$ are exchanged. For $\mathbf{E}_i(c)$, row $i$ of $\mathbf{E}$ is $c$ times the $i$th row of $\mathbf{I}$, so row $i$ of $\mathbf{A}$ is multiplied by $c$. For the second statement, the inverse operations are $\mathbf{E}_{ij}(-c)$, $\boldsymbol{\Pi}_{ij}$ itself, and $\mathbf{E}_i(1/c)$ (as in the proof of Theorem 3.6). Applying an operation and then its inverse operation returns $\mathbf{A}$, so by the first statement $\mathbf{E}^{*}\mathbf{E}\mathbf{A} = \mathbf{A}$ for every $\mathbf{A}$. Taking $\mathbf{A} = \mathbf{I}$ gives $\mathbf{E}^{*}\mathbf{E} = \mathbf{I}$, and the other order is the same argument.

$\square$

For an augmented matrix, the product is $\mathbf{E}[\mathbf{A} \mid \mathbf{b}] = [\mathbf{E}\mathbf{A} \mid \mathbf{E}\mathbf{b}]$, since multiplying a partitioned matrix by $\mathbf{E}$ on the left multiplies each block (Section 2.5).

**Example 3.16 (Elimination of Example 3.7 as a product).** The three replace operations were $\text{row}_2 \leftarrow \text{row}_2 - 2\,\text{row}_1$, then $\text{row}_3 \leftarrow \text{row}_3 - 3\,\text{row}_1$, then $\text{row}_3 \leftarrow \text{row}_3 - 2\,\text{row}_2$. Each is applied to the result of the one before, so the order of the factors is reversed:

$$
\mathbf{E}_{32}(-2)\,\mathbf{E}_{31}(-3)\,\mathbf{E}_{21}(-2)\,\mathbf{A} = \mathbf{U}
$$

Multiply the three elementary matrices from the right end. First,

$$
\mathbf{E}_{31}(-3)\,\mathbf{E}_{21}(-2)
= \begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ -3 & 0 & 1 \end{bmatrix}
\begin{bmatrix} 1 & 0 & 0 \\ -2 & 1 & 0 \\ 0 & 0 & 1 \end{bmatrix}
= \begin{bmatrix} 1 & 0 & 0 \\ -2 & 1 & 0 \\ -3 & 0 & 1 \end{bmatrix}
$$

and then, since $\mathbf{E}_{32}(-2)$ subtracts $2$ times row 2 from row 3 (third row $(-3, 0, 1) - 2(-2, 1, 0) = (1, -2, 1)$),

$$
\mathbf{E} = \mathbf{E}_{32}(-2)\,\mathbf{E}_{31}(-3)\,\mathbf{E}_{21}(-2)
= \begin{bmatrix} 1 & 0 & 0 \\ -2 & 1 & 0 \\ 1 & -2 & 1 \end{bmatrix}
$$

Then $\mathbf{E}\mathbf{A}$ is the upper triangular $\mathbf{U}$ found before. The inverse matrix, which undoes the steps in reverse order, is lower triangular with the multipliers in the places they were used:

$$
\begin{bmatrix} 1 & 0 & 0 \\ 2 & 1 & 0 \\ 3 & 2 & 1 \end{bmatrix}
\begin{bmatrix} 1 & 0 & 0 \\ -2 & 1 & 0 \\ 1 & -2 & 1 \end{bmatrix} = \mathbf{I}
$$

Chapter 4 explains why this always happens, and builds the LU factorization on it.

```python
def E_replace(n, i, j, c):
    E = np.eye(n)
    E[i, j] = c
    return E


A = np.array([[2, 1, 1], [4, 3, 4], [6, 5, 9]], dtype=float)
E21 = E_replace(3, 1, 0, -2.0)
E31 = E_replace(3, 2, 0, -3.0)
E32 = E_replace(3, 2, 1, -2.0)
E = E32 @ E31 @ E21
print(E)
print(E @ A)
print(np.linalg.solve(E, np.eye(3)) + 0.0)
```

The last line solves $\mathbf{E}\mathbf{X} = \mathbf{I}$ column by column, which prints the inverse of $\mathbf{E}$ with the multipliers 2, 3, 2 below the diagonal.

---

## 3.5 Homogeneous Systems and Free Variables

A system with right-hand side $\mathbf{0}$ is called *homogeneous*. It always has the solution $\mathbf{x} = \mathbf{0}$, so the only question is whether it has others. The answer controls every system with the same coefficient matrix.

**Theorem 3.17 (Solutions of a homogeneous system).** If $\mathbf{x}$ and $\mathbf{z}$ solve $\mathbf{A}\mathbf{x} = \mathbf{0}$ and $c, d$ are scalars, then $c\,\mathbf{x} + d\,\mathbf{z}$ solves it too. If $\mathbf{A}$ has more columns than rows ($n > m$), the system $\mathbf{A}\mathbf{x} = \mathbf{0}$ has a nonzero solution.

*Proof.* By linearity, $\mathbf{A}(c\,\mathbf{x} + d\,\mathbf{z}) = c\,\mathbf{0} + d\,\mathbf{0} = \mathbf{0}$. For the second claim, reduce $\mathbf{A}$ to its RREF. Each pivot sits in a different row, so there are at most $m$ pivots, and at least $n - m \ge 1$ free columns. Choose one free column $j$, set $x_j = 1$ and the other free variables to $0$, and solve each pivot variable from its row of the RREF, which has the form (pivot variable) plus (a combination of the free variables) equals zero. By Theorem 3.6 this vector solves $\mathbf{A}\mathbf{x} = \mathbf{0}$, and it is nonzero because $x_j = 1$.

$\square$

The idea behind the second statement is that more unknowns than equations leaves room to move. In Example 3.12 the system $\mathbf{A}\mathbf{x} = \mathbf{0}$ has $5$ unknowns and $3$ equations, and the RREF has two pivots, so three variables are free: $x_2$, $x_4$, and $x_5$. The two nonzero rows of the RREF say

$$
x_1 = -2x_2 + 2x_4 - 4x_5, \qquad x_3 = -2x_4 + x_5
$$

Setting one free variable to 1 and the other two to 0 gives three *special solutions*:

$$
\mathbf{s}_2 = \begin{bmatrix} -2 \\ 1 \\ 0 \\ 0 \\ 0 \end{bmatrix},\quad
\mathbf{s}_4 = \begin{bmatrix} 2 \\ 0 \\ -2 \\ 1 \\ 0 \end{bmatrix},\quad
\mathbf{s}_5 = \begin{bmatrix} -4 \\ 0 \\ 1 \\ 0 \\ 1 \end{bmatrix}
$$

and every solution of $\mathbf{A}\mathbf{x} = \mathbf{0}$ is $x_2\mathbf{s}_2 + x_4\mathbf{s}_4 + x_5\mathbf{s}_5$, a combination with the free variables as weights. (Check $\mathbf{A}\mathbf{s}_2$: $-2 + 2 = 0$, $-4 + 4 = 0$, $-2 + 2 = 0$.) This is the description of the solutions as a combination of fixed vectors that Section 3.1 promised.

Solutions of a general system are built from solutions of the homogeneous one.

**Theorem 3.18 (General solution).** Suppose $\mathbf{x}_p$ is one solution of $\mathbf{A}\mathbf{x} = \mathbf{b}$. Then the solutions of $\mathbf{A}\mathbf{x} = \mathbf{b}$ are exactly the vectors $\mathbf{x}_p + \mathbf{z}$ where $\mathbf{z}$ ranges over the solutions of $\mathbf{A}\mathbf{z} = \mathbf{0}$.

*Proof.* If $\mathbf{A}\mathbf{z} = \mathbf{0}$ then $\mathbf{A}(\mathbf{x}_p + \mathbf{z}) = \mathbf{b} + \mathbf{0} = \mathbf{b}$. Conversely, if $\mathbf{A}\mathbf{x} = \mathbf{b}$, put $\mathbf{z} = \mathbf{x} - \mathbf{x}_p$. Then $\mathbf{A}\mathbf{z} = \mathbf{b} - \mathbf{b} = \mathbf{0}$ and $\mathbf{x} = \mathbf{x}_p + \mathbf{z}$.

$\square$

So a consistent system has exactly as many solutions as the homogeneous system has: one when the only solution of $\mathbf{A}\mathbf{z} = \mathbf{0}$ is $\mathbf{0}$, and infinitely many otherwise. The RREF of the augmented matrix delivers all of this at once.

**Theorem 3.19 (Reading the solution set from the RREF).** Let $[\mathbf{F} \mid \mathbf{d}]$ be the RREF of $[\mathbf{A} \mid \mathbf{b}]$. The system is inconsistent exactly when the last column is a pivot column (a row of the form $0 \cdots 0 \mid 1$). Otherwise a particular solution has each free variable set to $0$ and each pivot variable equal to the entry of $\mathbf{d}$ in its row, and the system has one solution when there are no free columns among the first $n$ columns, and infinitely many when there is at least one.

*Proof.* A row $(0, \dots, 0 \mid 1)$ is the equation $0 = 1$, which no vector satisfies, and by Theorem 3.6 the original system then has no solution. If the last column is not a pivot column, each nonzero row of $[\mathbf{F} \mid \mathbf{d}]$ contains a pivot among the first $n$ columns and reads (pivot variable) plus (a combination of free variables) equals its entry of $\mathbf{d}$, and zero rows read $0 = 0$. Setting the free variables to zero satisfies every row, which gives the particular solution. By Theorem 3.18, the solution is unique exactly when $\mathbf{A}\mathbf{z} = \mathbf{0}$ has only $\mathbf{z} = \mathbf{0}$, which happens exactly when there are no free columns: with a free column, setting that free variable to 1 and the others to 0 (as in the proof of Theorem 3.17) gives a nonzero solution, and without one every variable is a pivot variable, equal to a combination of no free variables, hence zero.

$\square$

**The statistics link: a redundant design.** Four made-up subjects fall into two groups, A and B, with the first two in group A. A regression with an intercept and one indicator column per group uses the matrix $\mathbf{X}$ with columns $\mathbf{1}$, the A indicator, and the B indicator:

$$
\mathbf{X} = \begin{bmatrix} 1 & 1 & 0 \\ 1 & 1 & 0 \\ 1 & 0 & 1 \\ 1 & 0 & 1 \end{bmatrix}
$$

Its RREF has pivots in columns 1 and 2 only, so the third column is free, and the special solution of $\mathbf{X}\mathbf{w} = \mathbf{0}$ is $\mathbf{w} = (-1, 1, 1)'$: the intercept column equals the sum of the two indicator columns. By Theorem 3.18, if some weights $\mathbf{w}_0$ reproduce a set of fitted values, then so does $\mathbf{w}_0 + t\,(-1, 1, 1)'$ for every $t$. The fitted values are determined, but the three coefficients are not. This is the situation of a regression with an exactly redundant predictor, and Chapters 10 and 13 return to it.

The function below packages Theorem 3.19. It returns `None` for an inconsistent system, and otherwise a particular solution and a matrix whose columns are the special solutions.

```python
def solve_general(A, b):
    """Particular solution and special solutions of A x = b."""
    A = np.array(A, dtype=float)
    m, n = A.shape
    R, piv = rref(np.column_stack([A, b]))
    if n in piv:
        return None
    free = [j for j in range(n) if j not in piv]
    x_p = np.zeros(n)
    special = np.zeros((n, len(free)))
    for row, pc in enumerate(piv):
        x_p[pc] = R[row, n]
        for k, f in enumerate(free):
            special[pc, k] = -R[row, f]
    for k, f in enumerate(free):
        special[f, k] = 1.0
    return x_p, special


x_p, special = solve_general(M, M @ np.array([1, 0, 1, 0, 0]))
print(x_p)
print(special + 0.0)
print(np.allclose(M @ special, 0))

X = np.array([[1, 1, 0], [1, 1, 0], [1, 0, 1], [1, 0, 1]])
print(rref(X)[1], solve_general(X, np.zeros(4))[1].ravel())
print(solve_general(A2, [2, 1, 4]), solve_general(A2, [2, 1, 3])[0])
```

For the $3 \times 5$ matrix of Example 3.12 and a right-hand side built from a known $\mathbf{x}$, the routine returns the particular solution $(1, 0, 1, 0, 0)'$ and the three special solutions found by hand. For the design matrix it finds the pivot columns 0 and 1 and the vector $(-1, 1, 1)'$, and for the matrix of Example 3.10 it prints `None` for the inconsistent right-hand side and the particular solution $(3, 0, -1)'$ for the consistent one (the free variable $x_2$ is set to zero).

---

## 3.6 The Inverse of a Matrix

For a single equation $ax = b$ with $a \ne 0$ we divide: $x = b/a = a^{-1}b$. For a system with a square matrix we would like a matrix that plays the role of $1/a$.

**Definition 3.20 (Inverse).** An $n \times n$ matrix $\mathbf{A}$ is *invertible* if there is an $n \times n$ matrix $\mathbf{C}$ with $\mathbf{C}\mathbf{A} = \mathbf{I}$ and $\mathbf{A}\mathbf{C} = \mathbf{I}$. The matrix $\mathbf{C}$ is called the *inverse* of $\mathbf{A}$ and written $\mathbf{A}^{-1}$.

The inverse, when it exists, is unique. If $\mathbf{B}$ and $\mathbf{C}$ both work, then $\mathbf{C} = \mathbf{C}\mathbf{I} = \mathbf{C}(\mathbf{A}\mathbf{B}) = (\mathbf{C}\mathbf{A})\mathbf{B} = \mathbf{I}\mathbf{B} = \mathbf{B}$. The next theorem says exactly which square matrices have an inverse, and ties together everything in this chapter.

**Theorem 3.21 (Invertibility test).** For an $n \times n$ matrix $\mathbf{A}$, the following statements are equivalent.

1. $\mathbf{A}$ has $n$ pivots, that is, $\operatorname{rref}(\mathbf{A}) = \mathbf{I}$.
2. The system $\mathbf{A}\mathbf{x} = \mathbf{b}$ has a solution for every $\mathbf{b} \in \mathbb{R}^n$.
3. The only solution of $\mathbf{A}\mathbf{x} = \mathbf{0}$ is $\mathbf{x} = \mathbf{0}$.
4. $\mathbf{A}$ is invertible.

*Proof.* We prove (1) implies (4), (4) implies (3), (3) implies (1), and then bring in (2). (1) implies (4): if $\operatorname{rref}(\mathbf{A}) = \mathbf{I}$, there are elementary matrices with $\mathbf{E}_k\cdots\mathbf{E}_1\mathbf{A} = \mathbf{I}$ (Theorem 3.15). Put $\mathbf{E} = \mathbf{E}_k\cdots\mathbf{E}_1$. Each factor has an inverse, and the product $\mathbf{E}_1^{*}\cdots\mathbf{E}_k^{*}$ is an inverse of $\mathbf{E}$, so from $\mathbf{E}\mathbf{A} = \mathbf{I}$ we get $\mathbf{A} = \mathbf{E}^{-1}$ and $\mathbf{A}\mathbf{E} = \mathbf{E}^{-1}\mathbf{E} = \mathbf{I}$. So $\mathbf{E}$ is the inverse of $\mathbf{A}$. (4) implies (3): if $\mathbf{A}\mathbf{x} = \mathbf{0}$ then $\mathbf{x} = \mathbf{A}^{-1}\mathbf{A}\mathbf{x} = \mathbf{A}^{-1}\mathbf{0} = \mathbf{0}$. (3) implies (1): if $\mathbf{A}$ had fewer than $n$ pivots, some column would be free, and setting that free variable to 1 and the others to 0 (as in the proof of Theorem 3.17) would give a nonzero solution of $\mathbf{A}\mathbf{x} = \mathbf{0}$. So there are $n$ pivots, and a reduced matrix with $n$ pivots in $n$ columns is $\mathbf{I}$. For (2): (4) implies (2) by taking $\mathbf{x} = \mathbf{A}^{-1}\mathbf{b}$. Conversely, suppose (1) fails, so that the RREF $\mathbf{F} = \mathbf{E}\mathbf{A}$ has a zero last row. Choose $\mathbf{b} = \mathbf{E}^{-1}\mathbf{e}_n$. A solution of $\mathbf{A}\mathbf{x} = \mathbf{b}$ would satisfy $\mathbf{F}\mathbf{x} = \mathbf{E}\mathbf{b} = \mathbf{e}_n$, whose last row says $0 = 1$. So (2) fails, and hence (2) implies (1).

$\square$

In words, a square system has a solution for every right-hand side exactly when elimination produces $n$ pivots, and then the solution is unique. A useful consequence is that for a square matrix, a one-sided inverse is already the two-sided inverse: if $\mathbf{A}\mathbf{C} = \mathbf{I}$, then $\mathbf{A}\mathbf{x} = \mathbf{b}$ is solved by $\mathbf{x} = \mathbf{C}\mathbf{b}$ for every $\mathbf{b} \in \mathbb{R}^n$, so $\mathbf{A}$ is invertible by (2) $\Rightarrow$ (4), and multiplying $\mathbf{A}\mathbf{C} = \mathbf{I}$ on the left by $\mathbf{A}^{-1}$ gives $\mathbf{C} = \mathbf{A}^{-1}$ (similarly, $\mathbf{C}\mathbf{A} = \mathbf{I}$ forces $\mathbf{A}\mathbf{x} = \mathbf{0} \Rightarrow \mathbf{x} = \mathbf{C}\mathbf{A}\mathbf{x} = \mathbf{0}$, so $\mathbf{C} = \mathbf{A}^{-1}$ by (3) $\Rightarrow$ (4)). Later chapters add more equivalent statements to the list: in terms of rank (Chapter 7) and of the determinant (Chapter 14).

### 3.6.1 Computing the Inverse and Its Properties

The proof contains the method. If $\mathbf{E}\mathbf{A} = \mathbf{I}$ then $\mathbf{E} = \mathbf{A}^{-1}$, and the matrix $\mathbf{E}$ is what we get by applying to $\mathbf{I}$ the same row operations that reduced $\mathbf{A}$. So we reduce the augmented table $[\mathbf{A} \mid \mathbf{I}]$ to $[\mathbf{I} \mid \mathbf{A}^{-1}]$.

**Example 3.22 (Gauss-Jordan on $[\mathbf{A} \mid \mathbf{I}]$).** Let $\mathbf{A} = \begin{bmatrix} 1 & 1 & 0 \\ 1 & 2 & 1 \\ 0 & 1 & 2 \end{bmatrix}$. Subtract row 1 from row 2, then subtract the new row 2 from row 3:

$$
\left[\begin{array}{ccc|ccc} 1 & 1 & 0 & 1 & 0 & 0 \\ 1 & 2 & 1 & 0 & 1 & 0 \\ 0 & 1 & 2 & 0 & 0 & 1 \end{array}\right]
\to
\left[\begin{array}{ccc|ccc} 1 & 1 & 0 & 1 & 0 & 0 \\ 0 & 1 & 1 & -1 & 1 & 0 \\ 0 & 0 & 1 & 1 & -1 & 1 \end{array}\right]
$$

All pivots equal 1. Now clear above the pivots: subtract row 3 from row 2, then row 2 from row 1:

$$
\left[\begin{array}{ccc|ccc} 1 & 1 & 0 & 1 & 0 & 0 \\ 0 & 1 & 0 & -2 & 2 & -1 \\ 0 & 0 & 1 & 1 & -1 & 1 \end{array}\right]
\to
\left[\begin{array}{ccc|ccc} 1 & 0 & 0 & 3 & -2 & 1 \\ 0 & 1 & 0 & -2 & 2 & -1 \\ 0 & 0 & 1 & 1 & -1 & 1 \end{array}\right]
$$

So $\mathbf{A}^{-1} = \begin{bmatrix} 3 & -2 & 1 \\ -2 & 2 & -1 \\ 1 & -1 & 1 \end{bmatrix}$. As a check, row 2 of $\mathbf{A}$ times column 1 of $\mathbf{A}^{-1}$ is $3 - 4 + 1 = 0$, and times column 2 is $-2 + 4 - 1 = 1$.

The inverse behaves well under products and transposes. For two invertible matrices of the same size, $(\mathbf{A}\mathbf{B})^{-1} = \mathbf{B}^{-1}\mathbf{A}^{-1}$: the factors come back in reverse order, like taking off shoes and socks. To prove it, $(\mathbf{A}\mathbf{B})(\mathbf{B}^{-1}\mathbf{A}^{-1}) = \mathbf{A}(\mathbf{B}\mathbf{B}^{-1})\mathbf{A}^{-1} = \mathbf{A}\mathbf{A}^{-1} = \mathbf{I}$, and the product in the other order collapses in the same way. For the transpose, taking the transpose of $\mathbf{A}\mathbf{A}^{-1} = \mathbf{I}$ and using $(\mathbf{A}\mathbf{B})' = \mathbf{B}'\mathbf{A}'$ (Section 2.4) gives $(\mathbf{A}^{-1})'\mathbf{A}' = \mathbf{I}$, and the same for $\mathbf{A}^{-1}\mathbf{A} = \mathbf{I}$, so $(\mathbf{A}')^{-1} = (\mathbf{A}^{-1})'$.

> **Recall.** A $2 \times 2$ matrix $\begin{bmatrix} a & b \\ c & d \end{bmatrix}$ with $ad - bc \ne 0$ has inverse $\dfrac{1}{ad - bc}\begin{bmatrix} d & -b \\ -c & a \end{bmatrix}$, which you can check by multiplying. The number $ad - bc$ is the determinant of Chapter 14.

**The statistics link: normal equations for the five students.** In Section 1.5.1 the best line through the five points (hours, score) had slope $124/30 \approx 4.133$. The two weights of the line $y = w_0 + w_1 t$ (intercept and slope) also solve a $2 \times 2$ system built from the design matrix $\mathbf{X}$ with columns $\mathbf{1}$ and $\mathbf{x}$, the hours. Chapter 10 derives this system, the *normal equations* $\mathbf{X}'\mathbf{X}\,\mathbf{w} = \mathbf{X}'\mathbf{y}$, and here we use it only as a linear system to solve. With hours $(2, 3, 5, 6, 9)'$ and scores $(60, 55, 72, 66, 87)'$ we have $\mathbf{1}'\mathbf{1} = 5$, $\mathbf{1}'\mathbf{x} = 25$, $\mathbf{x}'\mathbf{x} = 155$, $\mathbf{1}'\mathbf{y} = 340$, and $\mathbf{x}'\mathbf{y} = 1824$, so

$$
\begin{bmatrix} 5 & 25 \\ 25 & 155 \end{bmatrix}
\begin{bmatrix} w_0 \\ w_1 \end{bmatrix}
= \begin{bmatrix} 340 \\ 1824 \end{bmatrix}
$$

The determinant is $5\cdot 155 - 25\cdot 25 = 150$, and by the $2 \times 2$ formula

$$
\begin{bmatrix} w_0 \\ w_1 \end{bmatrix}
= \frac{1}{150}\begin{bmatrix} 155 & -25 \\ -25 & 5 \end{bmatrix}
\begin{bmatrix} 340 \\ 1824 \end{bmatrix}
= \frac{1}{150}\begin{bmatrix} 52700 - 45600 \\ -8500 + 9120 \end{bmatrix}
= \begin{bmatrix} 47.333 \\ 4.133 \end{bmatrix}
$$

The slope matches Section 1.5.1. Each additional hour of study goes with about 4.13 more points, from a starting level near 47.3 at zero hours.

The code builds the inverse by Gauss-Jordan on $[\mathbf{A} \mid \mathbf{I}]$ with the function `rref`, compares it with `np.linalg.inv`, and solves the normal equations the way software does, with `np.linalg.solve`.

```python
def inverse_gauss_jordan(A):
    n = A.shape[0]
    R, piv = rref(np.column_stack([A, np.eye(n)]))
    if piv[:n] != list(range(n)):
        raise np.linalg.LinAlgError("matrix is not invertible")
    return R[:, n:]


A3 = np.array([[1, 1, 0], [1, 2, 1], [0, 1, 2]], dtype=float)
A3inv = inverse_gauss_jordan(A3)
print(A3inv)
print(np.allclose(A3inv, np.linalg.inv(A3)))
print(np.allclose(A3 @ A3inv, np.eye(3)))

hours = np.array([2.0, 3.0, 5.0, 6.0, 9.0])
score = np.array([60.0, 55.0, 72.0, 66.0, 87.0])
Xd = np.column_stack([np.ones(5), hours])
print(Xd.T @ Xd, Xd.T @ score)
print(np.linalg.solve(Xd.T @ Xd, Xd.T @ score))
```

We solve the normal equations instead of multiplying by the inverse. The reasons are in the next section.

---

## 3.7 What Elimination Costs, and Why the Order of the Rows Matters for Round-off

**The grid thread.** A thin rod of length 1 is held at temperature 0 at both ends and heated along its length by a steady source. The temperature $u(x)$ at position $x$ satisfies $-u''(x) = f(x)$, where $f$ is the heating rate. (The model and the numbers are made up for illustration, and the units are arbitrary.) We cannot find $u$ at every point on a computer, so we look at the temperature at a few equally spaced points. Let $h = 1/4$ and let $u_1, u_2, u_3$ be the temperatures at $x = 1/4, 1/2, 3/4$, with $u_0 = u_4 = 0$ at the ends. From calculus, the second derivative at a point is approximated by $(u(x + h) - 2u(x) + u(x - h))/h^2$, and we accept this approximation. The equation at each interior point becomes $-u_{i-1} + 2u_i - u_{i+1} = h^2 f_i$. Take a constant source $f = 16$, so that $h^2 f_i = 1$:

$$
\begin{bmatrix} 2 & -1 & 0 \\ -1 & 2 & -1 \\ 0 & -1 & 2 \end{bmatrix}
\begin{bmatrix} u_1 \\ u_2 \\ u_3 \end{bmatrix}
= \begin{bmatrix} 1 \\ 1 \\ 1 \end{bmatrix}
$$

Call this matrix $\mathbf{T}$ for now (the letter is local to this section, and returns in Chapters 20 and 21). It is tridiagonal: nonzero entries only on the diagonal and the two neighbors. Forward elimination has one entry to clear per column. The first pivot is 2 and the multiplier is $-1/2$, so we add $\tfrac12$ times row 1 to row 2. The new row 2 is $(0,\ \tfrac32,\ -1 \mid \tfrac32)$. The second pivot is $\tfrac32$, the multiplier is $-1/(3/2) = -\tfrac23$, and adding $\tfrac23$ times row 2 to row 3 gives the row $(0,\ 0,\ \tfrac43 \mid 2)$:

$$
\left[\begin{array}{ccc|c} 2 & -1 & 0 & 1 \\ 0 & \tfrac32 & -1 & \tfrac32 \\ 0 & 0 & \tfrac43 & 2 \end{array}\right]
$$

The pivots are $2$, $\tfrac32$, $\tfrac43$. Back substitution: $u_3 = 2/(4/3) = \tfrac32$, then $\tfrac32 u_2 = \tfrac32 + u_3 = 3$ gives $u_2 = 2$, then $2u_1 = 1 + u_2 = 3$ gives $u_1 = \tfrac32$. So $\mathbf{u} = (1.5, 2, 1.5)'$. The exact solution of $-u'' = 16$ with zero ends is $u(x) = 8x(1 - x)$, which equals $1.5$, $2$, $1.5$ at the three points. The discrete answer is exact here because the difference formula is exact for quadratics. Figure 3.3 (drawn in the lab) shows the three values on the curve.

The pivots $2, \tfrac32, \tfrac43$ follow a pattern, $\tfrac21, \tfrac32, \tfrac43$, and the pattern holds for a rod with any number of points.

**Theorem 3.23 (Pivots of the heat matrix).** Let $\mathbf{T}_n$ be the $n \times n$ tridiagonal matrix with $2$ on the diagonal and $-1$ on the two neighboring diagonals. Forward elimination without row swaps never meets a zero pivot, and the $k$th pivot is $(k + 1)/k$.

*Proof.* We use induction on $k$. The first pivot is $2 = 2/1$. Suppose the $k$th pivot is $p_k = (k + 1)/k$, so that row $k$ of the reduced matrix has $p_k$ in column $k$, $-1$ in column $k + 1$, and zeros elsewhere to the right. Row $k + 1$ of the matrix has $-1$ in column $k$, $2$ in column $k + 1$, and $-1$ in column $k + 2$, and earlier steps have not touched it. The only entry to clear below the pivot is the $-1$ in column $k$, so the multiplier is $-1/p_k$, and we add $1/p_k$ times row $k$ to row $k + 1$. Column $k$ of row $k + 1$ becomes $-1 + (1/p_k)\,p_k = 0$. Column $k + 1$ becomes $2 + (1/p_k)(-1) = 2 - 1/p_k$, and column $k + 2$ keeps its $-1$. So the next pivot is $p_{k+1} = 2 - 1/p_k = 2 - k/(k+1) = (k + 2)/(k + 1)$. Every pivot is positive, so none is zero, and no swap is needed.

$\square$

The product of the $n$ pivots is $\tfrac21\cdot\tfrac32\cdots\tfrac{n+1}{n} = n + 1$, a number that Chapter 14 identifies with the determinant. For $n = 3$ the product is $2\cdot\tfrac32\cdot\tfrac43 = 4$.

### 3.7.1 Counting the Work

To compare methods we count the arithmetic. A *multiply-subtract* is one multiplication and one subtraction, such as updating a single entry in $\text{row}_i \leftarrow \text{row}_i - m\,\text{row}_k$.

**Theorem 3.24 (Cost of forward elimination).** Forward elimination on an $n \times n$ matrix, with no row swaps, uses

$$
\sum_{k=1}^{n-1}(n-k)^2 = \frac{(n-1)\,n\,(2n-1)}{6}
$$

multiply-subtract operations on the entries of the matrix, which is about $n^3/3$ for large $n$. In addition it uses $n(n-1)/2$ divisions to form the multipliers and $n(n-1)/2$ multiply-subtracts on the right-hand side. Back substitution uses $n(n-1)/2$ multiply-subtracts and $n$ divisions.

*Proof.* At step $k$ there are $n - k$ rows below the pivot. For each, one division gives the multiplier. The row update changes the entries in columns $k + 1, \dots, n$, that is $n - k$ entries (the entry in column $k$ is set to zero by design and costs nothing), and one more entry of the right-hand side. So the matrix updates in step $k$ cost $(n - k)\cdot(n - k)$ multiply-subtracts. Summing over $k = 1, \dots, n - 1$ gives the sum of squares $1^2 + 2^2 + \cdots + (n-1)^2$, and the stated closed form is the standard formula for it (Exercise 3.12 asks for an induction proof). The divisions and right-hand side updates add up to $\sum_{k=1}^{n-1}(n - k) = n(n-1)/2$ each. In back substitution, row $i$ needs $n - i$ multiply-subtracts and one division, and $\sum_{i=1}^{n}(n - i) = n(n-1)/2$.

$\square$

Doubling $n$ multiplies the cost by about 8. A system with $n = 1000$ needs $999\cdot1000\cdot1999/6 = 332{,}833{,}500$ multiply-subtracts, which a computer does in a moment, and a system with $n = 10^5$ needs about $3.3\times 10^{14}$, which it does not. The counter in `forward_eliminate` confirms the formula, and the same counter run on the tridiagonal matrix $\mathbf{T}_n$ shows the code ignoring its structure. A tridiagonal elimination in which the zeros are not touched needs only about $3n$ operations (Exercise 3.17), and Chapter 4 and Chapter 21 return to structure.

**Why we rarely compute the inverse.** To find $\mathbf{A}^{-1}$ by Gauss-Jordan on $[\mathbf{A} \mid \mathbf{I}]$ costs on the order of $n^3$ operations, several times the $n^3/3$ of one solve by elimination. And the inverse destroys structure. The inverse of the tridiagonal $\mathbf{T}_3$ is

$$
\mathbf{T}_3^{-1} = \frac14\begin{bmatrix} 3 & 2 & 1 \\ 2 & 4 & 2 \\ 1 & 2 & 3 \end{bmatrix}
$$

which has no zeros, so storing it for a large grid is far more expensive than storing the matrix. Finally, the inverse is no more accurate than elimination, and often less. So $\mathbf{x} = \mathbf{A}^{-1}\mathbf{b}$ is a way of writing the answer and `np.linalg.solve(A, b)` is the way of computing it.

### 3.7.2 Round-off and the Order of the Rows

A computer stores each number to about 16 significant digits. Each arithmetic operation can lose a small amount, and the worry is that an operation loses a lot. Elimination divides by pivots, so a very small pivot produces a huge multiplier, and a huge multiplier can wipe out the other numbers in a row.

Here is a $2 \times 2$ system whose solution is very close to $(1, 1)'$:

$$
\begin{bmatrix} 10^{-18} & 2 \\ 1 & 3 \end{bmatrix}
\begin{bmatrix} x_1 \\ x_2 \end{bmatrix}
= \begin{bmatrix} 2 \\ 4 \end{bmatrix}
$$

If we use the first row as it stands, the pivot is $10^{-18}$ and the multiplier is $10^{18}$. The second row becomes $(0,\ 3 - 2\cdot 10^{18} \mid 4 - 2\cdot 10^{18})$. In 16-digit arithmetic, $2\cdot 10^{18}$ plus 3 is stored as $2\cdot 10^{18}$, because the 3 lies beyond the last digit that is kept, and the same happens to the 4. The computed system says $-2\cdot 10^{18}\,x_2 = -2\cdot 10^{18}$, so $x_2 = 1$, which is right. Back substitution then gives $x_1 = (2 - 2\cdot 1)/10^{-18} = 0$, which is badly wrong. If instead we swap the two rows first, the pivot is 1, the multiplier is $10^{-18}$, and the numbers stay small. The rule that follows is called partial pivoting.

**Definition 3.25 (Partial pivoting).** *Partial pivoting* chooses, at step $k$ of forward elimination, the row $p \ge k$ whose entry in column $k$ is largest in absolute value, and swaps it into row $k$ before eliminating.

With partial pivoting every multiplier has absolute value at most 1, since each entry being cleared is no larger in absolute value than the pivot. That keeps the new rows from growing, which is the source of the damage in the example. It adds no operations to speak of, only comparisons and swaps. Partial pivoting is the strategy of the routine behind `np.linalg.solve`. It is not a guarantee in every imaginable case, but it is the standard choice and works well in practice. The `partial` option of `forward_eliminate` implements it.

```python
eps = 1e-18
B2 = np.array([[eps, 2.0], [1.0, 3.0]])
rhs = np.array([2.0, 4.0])
print(solve_by_elimination(B2, rhs))
print(solve_by_elimination(B2, rhs, partial=True))
print(np.linalg.solve(B2, rhs))

n = 3
K = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
U, c, ops = forward_eliminate(K, np.ones(n))
print(np.diag(U), ops, (n - 1) * n * (2 * n - 1) // 6)
print(back_substitute(U, c), np.linalg.inv(K) * 4)
```

Without pivoting the answer is $(0, 1)'$. With partial pivoting it is $(1, 1)'$, the same as the library routine. The second block reproduces the pivots $2, 1.5, 1.333$ of the heat problem, the solution $(1.5, 2, 1.5)'$, and the operation count of 5 for $n = 3$ (the formula gives $2\cdot3\cdot5/6 = 5$). The last matrix printed is $4\mathbf{T}_3^{-1}$, which has no zeros.

There is a second source of error that no row order can repair. Some systems are so sensitive that a tiny change in $\mathbf{b}$ or $\mathbf{A}$ changes the solution a great deal, even when the arithmetic is exact. Two nearly parallel lines meet at a point that moves a long way when one line is nudged (Exercise 3.18). A number that measures this sensitivity, the condition number, is the subject of Chapter 21. The lab shows an example whose error comes from the matrix and not from the algorithm.

---

## 3.8 Python Lab

This lab runs elimination on the heat problem with many points, compares the from-scratch routines with the library, uses exact arithmetic to separate round-off from sensitivity, and draws the three figures of the chapter.

### 3.8.1 From Scratch Against the Library

For a random system of size 100 the solution by our routines and by `np.linalg.solve` should agree to many digits, and the residual $\lVert\mathbf{A}\mathbf{x} - \mathbf{b}\rVert$ should be close to zero.

```python
rng = np.random.default_rng(3)
n = 100
A_rand = rng.normal(size=(n, n))
b_rand = rng.normal(size=n)
x_ours = solve_by_elimination(A_rand, b_rand, partial=True)
x_lib = np.linalg.solve(A_rand, b_rand)
print(np.max(np.abs(x_ours - x_lib)))
print(np.linalg.norm(A_rand @ x_ours - b_rand))
print(np.linalg.norm(A_rand @ x_lib - b_rand))
```

The largest difference between the two solutions is about $4\times 10^{-13}$, and both residuals are about $5\times 10^{-13}$. The two routines do the same arithmetic in a different order, so they disagree only in the last digits, and either answer solves the system to the accuracy of the arithmetic.

### 3.8.2 The Heat Problem With Fifty Points

For $n$ interior points, $h = 1/(n + 1)$, the matrix is $\mathbf{T}_n$ and the right-hand side is $h^2 f$ with $f = 16$. The exact temperature is $8x(1 - x)$, and since the difference formula is exact for quadratics, the computed values should match it to round-off.

```python
n = 50
K = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
h = 1.0 / (n + 1)
grid = h * np.arange(1, n + 1)
rhs = np.full(n, 16.0 * h * h)
u = solve_by_elimination(K, rhs)
exact = 8 * grid * (1 - grid)
print(np.max(np.abs(u - exact)))
print(np.max(np.abs(u - np.linalg.solve(K, rhs))))

U, c, ops = forward_eliminate(K, rhs)
print(np.diag(U)[:4], [(k + 2) / (k + 1) for k in range(4)])
print(ops, (n - 1) * n * (2 * n - 1) // 6)
```

The error against the exact curve is about $10^{-14}$, round-off only, and our routine and the library agree to about $10^{-16}$. The first pivots match Theorem 3.23. The operation count is 40,425, which is the formula for $n = 50$.

### 3.8.3 Exact Arithmetic With `SymPy`

`SymPy` is an exception to the rule that this book uses only `NumPy` and `matplotlib`, and we announce it here: it computes with exact fractions, which `NumPy` cannot. We use it to check the hand computations of this chapter, and to see how much of an error is the algorithm's fault. The Hilbert matrix with entries $1/(i + j - 1)$ is a standard example of a matrix that is extremely sensitive. We build the $10 \times 10$ one, call it $\mathbf{A}$, take $\mathbf{x} = \mathbf{1}$, and compute $\mathbf{b} = \mathbf{A}\mathbf{x}$ exactly. Then we solve in exact arithmetic and in floating point.

```python
import sympy as sp

M_sp = sp.Matrix([[1, 2, 1, 0, 3], [2, 4, 3, 2, 5], [1, 2, 2, 2, 2]])
print(M_sp.rref())

H = sp.Matrix(10, 10, lambda i, j: sp.Rational(1, i + j + 1))
b_exact = H * sp.ones(10, 1)
print(H.LUsolve(b_exact).T)

H_float = np.array(H.tolist(), dtype=float)
b_float = H_float @ np.ones(10)
err_ours = np.max(np.abs(solve_by_elimination(H_float, b_float, True) - 1))
err_lib = np.max(np.abs(np.linalg.solve(H_float, b_float) - 1))
print(err_ours, err_lib)
```

The first print confirms $\operatorname{rref}(\mathbf{A})$ from Example 3.12, with exact integers and the pivot columns 0 and 2. The exact solution is the vector of ones. In floating point, our elimination makes an error of about $5.5\times 10^{-4}$ in some entry and the library routine one of about $4.6\times 10^{-4}$, even though both use partial pivoting. The two routines are fine here, and the matrix is the problem: tiny rounding errors in the entries of $\mathbf{A}$ are magnified. Chapter 21 explains the amount of magnification.

### 3.8.4 The Figures

The code below draws Figures 3.1, 3.2, and 3.3.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

Path("figures/ch03").mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GRAY = "#1f77b4", "#d95f02", "#666666"


def arrow(ax, v, start=(0.0, 0.0), color=BLUE, label=None, ls="-",
          off=(0.1, 0.1)):
    tip = (start[0] + v[0], start[1] + v[1])
    ax.annotate("", xy=tip, xytext=start, arrowprops=dict(
        arrowstyle="-|>", color=color, lw=2, ls=ls, shrinkA=0, shrinkB=0))
    if label:
        ax.text(tip[0] + off[0], tip[1] + off[1], label, color=color,
                fontsize=12)


def setup(ax, xlim, ylim, title, xlabel, ylabel):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.grid(alpha=0.3)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


# Figure 3.1: row picture and column picture of Example 3.1
w0 = np.linspace(-1, 5, 50)
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
setup(axes[0], (-1, 5), (-1, 5), "Row picture: two lines", "w0", "w1")
axes[0].plot(w0, 3 - w0, color=BLUE, lw=2, label="w0 + w1 = 3")
axes[0].plot(w0, (7 - w0) / 3, color=ORANGE, lw=2, label="w0 + 3 w1 = 7")
axes[0].scatter([1], [2], s=60, color="black", zorder=3)
axes[0].text(1.15, 2.15, "(1, 2)", fontsize=11)
axes[0].legend(loc="upper right", fontsize=9)
setup(axes[1], (-1, 5), (-1, 8), "Column picture: reach b", "first entry",
      "second entry")
a1, a2 = np.array([1.0, 1.0]), np.array([1.0, 3.0])
arrow(axes[1], a1, label="1 x column 1", color=BLUE, off=(0.1, -0.6))
arrow(axes[1], 2 * a2, start=tuple(a1), color=ORANGE, ls="--")
axes[1].text(2.3, 4.0, "2 x column 2", color=ORANGE, fontsize=11)
arrow(axes[1], a1 + 2 * a2, label="b = (3, 7)", color="black")
fig.tight_layout()
fig.savefig("figures/ch03/fig_3_1_row_column.png", dpi=150)
plt.close(fig)

# Figure 3.2: the singular matrix with two right-hand sides
x1 = np.linspace(-2, 7, 50)
cases = [("No solution: b = (3, 7)", 7.0, 7.0),
         ("Infinitely many: b = (3, 6)", 6.0, 6.0)]
fig, axes = plt.subplots(2, 2, figsize=(10, 9))
for col, (title, b2, _) in enumerate(cases):
    ax = axes[0, col]
    setup(ax, (-2, 7), (-2, 4), "Row picture, " + title, "x1", "x2")
    ax.plot(x1, (3 - x1) / 2, color=BLUE, lw=2, label="x1 + 2 x2 = 3")
    ax.plot(x1, (b2 - 2 * x1) / 4, color=ORANGE, lw=2,
            ls="-" if col == 0 else "--", label=f"2 x1 + 4 x2 = {b2:g}")
    ax.legend(loc="upper right", fontsize=9)
    ax = axes[1, col]
    setup(ax, (-1, 5), (-1, 8), "Column picture, " + title, "first entry",
          "second entry")
    ax.plot([-0.5, 4], [-1, 8], color=GRAY, lw=6, alpha=0.25)
    arrow(ax, np.array([1.0, 2.0]), label="col 1", off=(0.1, -0.5))
    arrow(ax, np.array([2.0, 4.0]), label="col 2", color=BLUE,
          off=(0.1, -0.5))
    ax.scatter([3], [b2], s=70, color=ORANGE, zorder=3)
    ax.text(3.3, b2 - 0.2, f"b = (3, {b2:g})", color=ORANGE, fontsize=11)
fig.tight_layout()
fig.savefig("figures/ch03/fig_3_2_singular.png", dpi=150)
plt.close(fig)

# Figure 3.3: the heat problem, three points and fifty points
xs = np.linspace(0, 1, 200)
u3 = np.array([1.5, 2.0, 1.5])
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(xs, 8 * xs * (1 - xs), color=GRAY, lw=2, label="exact 8x(1 - x)")
ax.scatter(grid, u, s=12, color=BLUE, label="50 interior points", zorder=3)
ax.scatter([0.25, 0.5, 0.75], u3, s=70, color=ORANGE, label="3 interior "
           "points", zorder=4)
ax.set_xlabel("position x along the rod")
ax.set_ylabel("temperature u")
ax.grid(alpha=0.3)
ax.legend(loc="lower center", fontsize=9)
fig.tight_layout()
fig.savefig("figures/ch03/fig_3_3_heat.png", dpi=150)
plt.close(fig)
```

Open the three PNG files in `figures/ch03/` and compare them with the text: the crossing at $(1, 2)$ in Figure 3.1, the parallel lines and the double line in Figure 3.2, and the points on the parabola in Figure 3.3.

![Figure 3.3. The heat problem. The curve is the exact temperature $8x(1 - x)$. The large dots are the three-point solution $(1.5, 2, 1.5)'$ of Section 3.7, and the small dots are the fifty-point solution of Section 3.8.2. Both lie on the curve.](../figures/ch03/fig_3_3_heat.png)

---

## Exercises

### Math Exercises

#### Warm-Up

**3.1.** Solve the system below by forward elimination and back substitution. List the multipliers and the pivots, and check your answer in the original equations.

$$
\begin{aligned}
x_1 + x_2 + 2x_3 &= 4 \\
2x_1 + 3x_2 + x_3 &= 1 \\
x_1 - x_2 - x_3 &= 0
\end{aligned}
$$

**3.2.** For each system, draw the row picture, describe the column picture in words, and say whether there is no solution, one solution, or infinitely many. (a) $2x_1 + x_2 = 3$, $x_1 - x_2 = 0$. (b) $x_1 - 2x_2 = 1$, $-3x_1 + 6x_2 = 2$. (c) $2x_1 - 4x_2 = 6$, $-x_1 + 2x_2 = -3$.

**3.3.** Reduce $\begin{bmatrix} 1 & 2 & 1 & 1 \\ 2 & 4 & 3 & 4 \\ 1 & 2 & 0 & -1 \end{bmatrix}$ to reduced row echelon form. Name the pivot columns and the free columns.

**3.4.** For $\mathbf{A} = \begin{bmatrix} 1 & 2 & 0 \\ 3 & 7 & 1 \\ 2 & 4 & 5 \end{bmatrix}$, write the elementary matrices that (a) subtract $3$ times row 1 from row 2, (b) swap rows 2 and 3, and (c) multiply row 3 by $\tfrac15$. Compute $\mathbf{E}\mathbf{A}$ for (a) and verify that it equals the row operation applied directly. Write the inverse of each of the three.

**3.5.** Find the inverse of $\begin{bmatrix} 3 & 5 \\ 1 & 2 \end{bmatrix}$ with the $2 \times 2$ formula, and the inverse of $\begin{bmatrix} 2 & 1 & 0 \\ 1 & 1 & 0 \\ 0 & 1 & 1 \end{bmatrix}$ by Gauss-Jordan elimination on $[\mathbf{A} \mid \mathbf{I}]$. Check each by multiplication.

**3.6.** Find all solutions of $\mathbf{A}\mathbf{x} = \mathbf{b}$ for $\mathbf{A} = \begin{bmatrix} 1 & 1 & 0 & 2 \\ 0 & 1 & 1 & 1 \\ 1 & 2 & 1 & 3 \end{bmatrix}$ and $\mathbf{b} = (3, 2, 5)'$. Write the answer as one particular solution plus a combination of special solutions.

#### Core

**3.7.** Prove that if $\mathbf{A}$ is $m \times n$ with $m < n$, then the system $\mathbf{A}\mathbf{x} = \mathbf{b}$ has either no solution or infinitely many solutions, for every $\mathbf{b}$.

**3.8.** Prove that $(\mathbf{A}_1\mathbf{A}_2\mathbf{A}_3)^{-1} = \mathbf{A}_3^{-1}\mathbf{A}_2^{-1}\mathbf{A}_1^{-1}$ for invertible matrices of the same size, and that $(\mathbf{A}')^{-1} = (\mathbf{A}^{-1})'$.

**3.9.** Prove that every invertible matrix is a product of elementary matrices. Write $\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 3 & 7 \end{bmatrix}$ as a product of elementary matrices.

**3.10.** Let $\mathbf{A}$ and $\mathbf{B}$ be $n \times n$ matrices with $\mathbf{A}\mathbf{B}$ invertible. Prove that $\mathbf{A}$ and $\mathbf{B}$ are both invertible.

**3.11.** Let $\mathbf{U}$ be an $n \times n$ upper triangular matrix with nonzero diagonal entries. Prove that $\mathbf{U}$ is invertible and that $\mathbf{U}^{-1}$ is upper triangular. (Hint: solve $\mathbf{U}\mathbf{x} = \mathbf{e}_j$ by back substitution and look at which entries of $\mathbf{x}$ are forced to be zero.)

**3.12.** Prove by induction that $1^2 + 2^2 + \cdots + m^2 = m(m+1)(2m+1)/6$. Deduce the formula $(n-1)n(2n-1)/6$ of Theorem 3.24, and compute the exact number of multiply-subtracts on the matrix entries for $n = 10$.

**3.13.** Let $\mathbf{A}_n$ be the $n \times n$ tridiagonal matrix with $4$ on the diagonal and $-1$ on the two neighboring diagonals. Show that the pivots of forward elimination satisfy $p_1 = 4$ and $p_{k+1} = 4 - 1/p_k$, that every pivot is greater than $3$, and compute $p_1, \dots, p_4$ to three decimals. Why does elimination need no row swaps?

**3.14.** Four made-up measurements are $y = 1, 3, 4, 8$ at times $t = 0, 1, 2, 3$. With the design matrix $\mathbf{X}$ whose columns are $\mathbf{1}$ and the times, solve the normal equations $\mathbf{X}'\mathbf{X}\,\mathbf{w} = \mathbf{X}'\mathbf{y}$ by hand, as in Section 3.6, and give the line $y = w_0 + w_1 t$.

#### Stretch

**3.15.** Two people reduce $\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$ by forward elimination. The first uses the rows as they stand, and the second swaps the rows first. Find both upper triangular matrices and their pivots. Then reduce each to its RREF and confirm Theorem 3.13. What is the product of the pivots in each case?

**3.16.** Let $\mathbf{X}$ be an $n \times p$ matrix. Show that $\mathbf{X}'\mathbf{X}\,\mathbf{w} = \mathbf{0}$ holds exactly when $\mathbf{X}\mathbf{w} = \mathbf{0}$. (Hint: multiply on the left by $\mathbf{w}'$ and use Section 1.3.) Conclude, using Theorem 3.21, that $\mathbf{X}'\mathbf{X}$ is invertible exactly when $\mathbf{X}\mathbf{w} = \mathbf{0}$ forces $\mathbf{w} = \mathbf{0}$. For the design matrix of Section 3.5, show that $\mathbf{X}'\mathbf{X}$ is not invertible.

**3.17.** Count the work of forward elimination on an $n \times n$ tridiagonal matrix when the zeros are not touched and there are no row swaps: show it needs $n - 1$ divisions, $n - 1$ multiply-subtracts on the diagonal entries, and $n - 1$ on the right-hand side. For $n = 1000$ compare the total with the cost $332{,}833{,}500$ of Theorem 3.24.

**3.18.** For $\mathbf{A} = \begin{bmatrix} 1 & 1 \\ 1 & 1.0001 \end{bmatrix}$, solve $\mathbf{A}\mathbf{x} = (2, 2.0001)'$ and $\mathbf{A}\mathbf{x} = (2, 2.0002)'$ exactly. The right-hand sides differ by $0.0001$ in one entry. By how much do the solutions differ? Explain using the row picture.

**3.19.** Let $\mathbf{A}$ be $n \times n$. Prove that if $\mathbf{A}\mathbf{x} = \mathbf{b}$ has exactly one solution for some single $\mathbf{b}$, then $\mathbf{A}$ is invertible.

### Coding Exercises

**3.C1.** With seed 5, draw 200 random $6 \times 6$ matrices and right-hand sides with `rng.normal`. Solve each system with `solve_by_elimination(..., partial=True)` and with `np.linalg.solve`. Print the largest difference between the two answers and the largest residual $\lVert\mathbf{A}\mathbf{x} - \mathbf{b}\rVert$ of your routine. Then replace `partial=True` by `partial=False` and report what changes.

**3.C2.** Reproduce the experiment of Section 3.7.2 for $\varepsilon = 10^{-k}$ with $k = 2, 4, \dots, 20$. For each $\varepsilon$ solve $\begin{bmatrix} \varepsilon & 2 \\ 1 & 3 \end{bmatrix}\mathbf{x} = (2, 4)'$ with and without partial pivoting, and compare with `np.linalg.solve`. Print the error in $x_1$ for both and plot both on a log scale against $k$. State at what size of $\varepsilon$ the unpivoted method fails and why.

**3.C3.** Solve the heat problem with the source $f(x) = \sin(\pi x)$, whose exact solution is $u(x) = \sin(\pi x)/\pi^2$. For $n = 3, 7, 15, 31$ (so that $h = 1/4, 1/8, 1/16, 1/32$) build $\mathbf{T}_n$, use the right-hand side $h^2 f(x_i)$, solve with `np.linalg.solve`, and print the largest error at the grid points. Report the ratio of successive errors and say what it suggests about how the error depends on $h$.

**3.C4.** Count operations. For $n = 10, 20, 40, 80$ run `forward_eliminate` on a random matrix (seed 9) and print `ops` next to $(n-1)n(2n-1)/6$ and $n^3/3$, together with the ratio of `ops` at successive values of $n$. Then write a function `tridiagonal_solve(lower, diag, upper, rhs)` that stores only the three diagonals, eliminates without row swaps, and back-substitutes. Test it on $\mathbf{T}_{1000}$ of Section 3.8.2 with a right-hand side of ones, and print the largest difference from `np.linalg.solve`.

---

## What Comes Next

This chapter gave one algorithm and three views of it: as row operations on a table, as a product of elementary matrices, and as a count of arithmetic. Chapter 4 remembers the elimination steps as a factorization of the matrix into a lower triangular and an upper triangular factor, so that a second system with the same matrix and a new right-hand side costs only the back substitution. It also treats symmetric positive definite matrices like the heat matrix, where a factorization of half the cost exists. Chapters 5 to 7 return to the free variables and special solutions of Section 3.5 and give them their proper names: subspaces, dimension, and rank.
