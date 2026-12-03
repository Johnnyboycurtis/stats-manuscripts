# Appendix A: Python and NumPy for This Book

This appendix teaches the small part of Python that the book uses, for a reader who has never programmed in it. Every code block in the appendix runs top to bottom as one script, and the output quoted in the text is the output of that script.

---

## A.1 Installing and Running Python; a Script Versus a Notebook

### A.1.1 Installing

Python is free. Download an installer from the Python website, or use a package manager that your computer already has. Then check the installation by typing the following in a terminal:

```bash
python3 --version
```

The book uses two add-on packages: `numpy` for arrays and matrices, and `matplotlib` for figures. A few chapters also use `scipy` or `sympy`, and each chapter says so where it does. A clean way to install the packages is a virtual environment, a private folder of packages that does not disturb the rest of your computer:

```bash
python3 -m venv venv
source venv/bin/activate
pip install numpy matplotlib scipy sympy
```

On Windows the second line is `venv\Scripts\activate`. After activation the word `python` refers to the Python inside the folder `venv`, and `pip install` puts packages there (if you only plan to run the core `numpy`/`matplotlib` chapters, `scipy` and `sympy` can be omitted).

### A.1.2 Scripts and notebooks

There are two ways to run code. A *script* is a text file that ends in `.py`. You write it in any editor and run it from the terminal:

```bash
python3 my_script.py
```

Python reads the file from the top, runs each line in order, and stops at the end. A *notebook* is a document made of cells. You type code in a cell, run that cell, and see the output directly beneath it. Notebooks are popular for exploring data. One way to start one is to install `jupyter` with `pip install jupyter` and then run `jupyter notebook`.

The two styles differ in one way that matters for this book. In a script, the order of the lines is the order of execution. In a notebook you can run cells in any order, and the notebook remembers every name that any cell ever defined, so the screen can show code that no longer matches the state of the computer. If a notebook behaves strangely, restart it and run all cells from the top. The code blocks in each chapter are written to be read, and run, as one script from the first block to the last. Later blocks use names defined in earlier blocks of the same chapter and never a name from another chapter.

### A.1.3 The language in one page

The following block shows the pieces of the language that appear in the book: variables, a loop, a function, a list, and formatted output. Lines starting with `#` are comments, which Python ignores.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)

total = 0
for k in range(1, 5):          # k takes the values 1, 2, 3, 4
    total = total + k ** 2     # ** is the power operator
print(total)

def mean(values):
    """Average of a list of numbers."""
    return sum(values) / len(values)

scores = [60, 55, 72, 66, 87]  # a list: square brackets, commas
print(mean(scores))
print(f"The mean of {len(scores)} scores is {mean(scores):.1f}")
print(scores[0], scores[-1])   # first entry and last entry
```

Four facts about the language are enough to start. First, `range(1, 5)` produces 1, 2, 3, 4: it starts at the first number and stops before the second. Second, the lines inside a loop, conditional (`if` / `elif` / `else` with `==`, `!=`, `<`), or function are indented by four spaces, and the indentation is part of the syntax. Third, `def` defines a function, and `return` hands back its result; when a function returns several values (a tuple, like `Q, R = np.linalg.qr(A)`), comma-separated names unpack them, and `*_` discards trailing entries. Fourth, counting starts at 0, which the next section develops.

Three compact idioms also appear throughout the chapters: list comprehensions (`[k ** 2 for k in range(1, 5)]` builds `[1, 4, 9, 16]` in one line), `.append(x)` to grow a list, augmented assignment (`x += 1` or `row /= pivot`, though `/=` fails on integer arrays unless created with `dtype=float`), and `dict(...)` for key-value options in plotting. Chapters also use `axis=0` (down rows, one result per column) and `axis=1` (across columns, one result per row), plus boolean masks such as `R[np.abs(R) < 1e-12] = 0.0` and fancy row indexing such as `R[[i, p]] = R[[p, i]]` to swap rows.

The line `import numpy as np` loads the `numpy` package and gives it the short name `np`. The call to `np.set_printoptions` asks `numpy` to print at most three decimals and to show tiny numbers such as `1e-17` as 0, so that small matrices print readably. Both lines open the first code block of every chapter.

---

## A.2 Arrays: Shapes, Indexing, and the Difference Between a 1-D Array and a Column

### A.2.1 Creating arrays

The basic object of `numpy` is the *array*, a rectangular block of numbers. Its *shape* is the tuple of its sizes along each axis. A vector in this book is stored as an array with one axis, and a matrix is stored as an array with two axes.

```python
v = np.array([2, 3, 5, 6, 9])
A = np.array([[1, 2, 3],
              [4, 5, 6]])
print(v.shape, A.shape)
print(v.ndim, A.ndim)
print(A.size)
```

The matrix `A` has 2 rows and 3 columns, so its shape is `(2, 3)`. The outer square brackets hold the rows, and each inner pair of brackets is one row. Some other ways to build arrays:

```python
print(np.zeros((2, 3)))
print(np.ones(4))
print(np.eye(3))
print(np.arange(0, 10, 2))
print(np.linspace(0, 1, 5))
print(np.diag([1, 2, 3]))
```

The function `np.arange(0, 10, 2)` counts from 0 up to but not including 10 in steps of 2, and `np.linspace(0, 1, 5)` gives 5 equally spaced numbers from 0 to 1, endpoints included. The call `np.diag([1, 2, 3])` builds the diagonal matrix with those entries, and `np.diag(A)` applied to a matrix returns its diagonal as a vector.

### A.2.2 Indexing and slicing

Mathematics numbers entries from 1, and Python numbers them from 0. The entry $a_{ij}$ in the book is `A[i - 1, j - 1]` in code. A colon means "all", and `a:b` means positions `a` up to but not including `b`.

```python
print(A[0, 0], A[1, 2], A[-1, -1])
print(A[0, :])
print(A[:, 1])
print(A[:, 1:])
print(v[1:4])
print(v[::2])
```

The first line prints the top-left entry, the entry in row 2 and column 3 (which is `A[1, 2]` in code), and the last entry, since `-1` counts from the end. The expression `A[0, :]` is the first row, and `A[:, 1]` is the second column. In the book's notation these are $\mathbf{a}_{1\ast}'$ and $\mathbf{a}_{\ast 2}$. The slice `v[::2]` takes every second entry.

New arrays can be glued together from old ones. `np.column_stack` places vectors side by side as the columns of a matrix, which is how a design matrix $\mathbf{X}$ is built from a column of ones and a column of predictors.

```python
hours = np.array([2.0, 3.0, 5.0, 6.0, 9.0])
X = np.column_stack([np.ones(5), hours])
print(X)
print(np.vstack([A, A]).shape, np.hstack([A, A]).shape)
```

### A.2.3 A 1-D array is not a column

This is the point that causes the most confusion. The array `np.array([1.0, 2.0, 3.0])` has shape `(3,)`: one axis, three entries. It is neither a row nor a column. A column vector, in the sense of Chapter 1, is a matrix with 3 rows and 1 column, shape `(3, 1)`, and a row vector has shape `(1, 3)`. The method `reshape(-1, 1)` turns a 1-D array into a column, where the `-1` tells `numpy` to work out that size from the data.

```python
x = np.array([1.0, 2.0, 3.0])
col = x.reshape(-1, 1)
row = x.reshape(1, -1)
print(x.shape, col.shape, row.shape)
print(x.T.shape)
print(x @ x)
print(col.T @ col)
print(col @ col.T)
```

Taking `x.T` of a 1-D array changes nothing, because there is no second axis to swap. The product `x @ x` is the dot product $\mathbf{x}'\mathbf{x}$, a plain number. With explicit columns, `col.T @ col` is a $1 \times 1$ matrix holding that number, and `col @ col.T` is the $3 \times 3$ matrix $\mathbf{x}\mathbf{x}'$. The book uses 1-D arrays for vectors whenever that is enough, and says so with `reshape(-1, 1)` where a true column is needed. Matrices are always 2-D arrays.

---

## A.3 Matrix Operations in NumPy

The next table translates the notation of the book into code. Here `A` and `B` are 2-D arrays, `x` and `y` are 1-D arrays, `S` is a symmetric matrix, and `n` is an integer.

| Math | Code | Remark |
| :--- | :--- | :--- |
| $\mathbf{A}'$ | `A.T` | Swaps rows and columns |
| $\mathbf{A}\mathbf{B}$, $\mathbf{A}\mathbf{x}$ | `A @ B`, `A @ x` | Matrix product |
| $\mathbf{x}'\mathbf{y}$ | `x @ y` | Dot product of 1-D arrays |
| $\mathbf{A}^{-1}\mathbf{b}$ | `np.linalg.solve(A, b)` | Solves $\mathbf{A}\mathbf{z} = \mathbf{b}$ without forming the inverse |
| $\mathbf{A}^{-1}$ | `np.linalg.inv(A)` | Use only when the inverse itself is wanted |
| $\mathbf{A}^2$ | `np.linalg.matrix_power(A, 2)` | `A ** 2` squares each entry |
| $\lVert\mathbf{x}\rVert$ | `np.linalg.norm(x)` | Euclidean length |
| $\lVert\mathbf{A}\rVert_F$ | `np.linalg.norm(A)` | For a matrix, the default is the Frobenius norm |
| $\operatorname{tr}(\mathbf{A})$ | `np.trace(A)` | Sum of the diagonal |
| $\det(\mathbf{A})$ | `np.linalg.det(A)` | |
| $\operatorname{rank}(\mathbf{A})$ | `np.linalg.matrix_rank(A)` | Counts singular values above a tolerance |
| $\mathbf{I}_n$, $\mathbf{1}$ | `np.eye(n)`, `np.ones(n)` | |
| $\operatorname{diag}(d_1,\dots,d_n)$ | `np.diag(d)` | |
| $\mathbf{A}^{+}$ | `np.linalg.pinv(A)` | Moore-Penrose inverse |
| $\mathbf{A} \otimes \mathbf{B}$ | `np.kron(A, B)` | Kronecker product |
| $\mathbf{A} \odot \mathbf{B}$ | `A * B` | Entrywise product |
| $\mathbf{Q}\mathbf{R}$ | `Q, R = np.linalg.qr(A)` | |
| $\mathbf{L}\mathbf{L}'$ | `L = np.linalg.cholesky(S)` | Returns the lower triangular $\mathbf{L}$ |
| $\mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}'$ | `lam, Q = np.linalg.eigh(S)` | Symmetric $\mathbf{S}$; eigenvalues in increasing order; eigenvectors are columns `Q[:, j]` |
| $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$ | `lam, V = np.linalg.eig(A)` | General square $\mathbf{A}$; values may be complex; eigenvectors are columns `V[:, j]` |
| $\mathbf{U}\mathbf{D}\mathbf{V}'$ | `U, d, Vt = np.linalg.svd(A, full_matrices=False)` | `d` is a 1-D array of singular values; `Vt` is $\mathbf{V}'$; `full_matrices=False` keeps shapes compatible for `U @ np.diag(d) @ Vt` |
| $\hat{\boldsymbol{\beta}}$ | `np.linalg.lstsq(X, y, rcond=None)[0]` | Least squares solution |

The table rows are used in the following block, which builds two small matrices by hand and checks that several routines agree with the mathematics.

```python
A = np.array([[2.0, 1.0],
              [1.0, 3.0]])
B = np.array([[0.0, 1.0],
              [1.0, 0.0]])
b = np.array([3.0, 5.0])

print(A @ B)
print(A * B)
z = np.linalg.solve(A, b)
print(z, A @ z)
print(np.linalg.inv(A) @ A)
print(np.trace(A), np.linalg.det(A), np.linalg.matrix_rank(A))
print(np.linalg.norm(b), np.sqrt(b @ b))
```

The product `A @ B` swaps the two columns of `A`, while `A * B` multiplies entry by entry and gives a different matrix. The solution `z` satisfies `A @ z = b`, and `inv(A) @ A` prints as the identity up to rounding. The determinant is $2 \cdot 3 - 1 \cdot 1 = 5$, which the code reports as 5.000000000000001 because of rounding (Section A.6.4). The call `np.linalg.norm(b)` equals $\sqrt{\mathbf{b}'\mathbf{b}}$.

The factorizations of the table return pieces that can be multiplied back together. The next block checks that on a random symmetric positive definite matrix. Section A.4 explains the random number generator that supplies it.

```python
rng = np.random.default_rng(1)
M = rng.normal(size=(4, 3))
S = M.T @ M + np.eye(3)

Q, R = np.linalg.qr(M)
print(np.allclose(Q @ R, M), Q.shape, R.shape)

L = np.linalg.cholesky(S)
print(np.allclose(L @ L.T, S), np.allclose(L, np.tril(L)))

lam, Qs = np.linalg.eigh(S)
print(lam)
print(np.allclose(Qs @ np.diag(lam) @ Qs.T, S))

U, d, Vt = np.linalg.svd(M, full_matrices=False)
print(d)
print(np.allclose(U @ np.diag(d) @ Vt, M))
```

Each `np.allclose(P, Q)` returns `True` when two arrays agree to within a small tolerance. It is the right way to compare arrays that were computed by different routes, for a reason that Section A.6 explains. The option `full_matrices=False` asks the SVD for the compact form, in which $\mathbf{U}$ has as many columns as $\mathbf{M}$ does.

---

## A.4 Random Numbers with `default_rng`, and Reproducibility

Many examples in the book use simulated data, because simulated data come with a known truth: we choose the coefficients, generate the data, and see whether a method recovers them. Computers produce random numbers by a deterministic recipe that starts from a number called the *seed*. The same seed gives the same sequence, which makes a simulation reproducible. The book creates a generator once per example, with a seed, and passes it explicitly:

```python
rng = np.random.default_rng(2024)
print(rng.normal(size=3))
print(rng.uniform(size=2))
print(rng.integers(1, 7, size=5))
print(rng.permutation(5))
print(rng.choice(["a", "b", "c"], size=4))

rng1 = np.random.default_rng(7)
rng2 = np.random.default_rng(7)
print(np.array_equal(rng1.normal(size=4), rng2.normal(size=4)))
```

The calls produce standard normal numbers, uniform numbers between 0 and 1, whole numbers from 1 to 6 (the upper end of `integers` is excluded), a random reordering of 0 to 4, and random draws from a list. The last two lines show reproducibility: two generators with seed 7 produce identical numbers, so the comparison prints `True`. Change the seed and the numbers change. Because the generator object is passed to every function that needs randomness, there is never a hidden global state, and a result in this book can be reproduced by running the code shown.

As a short example with a known truth, generate a response from the model $y = 1 + 2x + \text{noise}$ and recover the coefficients with the least squares routine from the table of Section A.3. The data are simulated.

```python
rng = np.random.default_rng(10)
n = 50
x = rng.uniform(0, 5, size=n)
y = 1 + 2 * x + rng.normal(scale=0.5, size=n)
X = np.column_stack([np.ones(n), x])
beta_hat = np.linalg.lstsq(X, y, rcond=None)[0]
print(beta_hat)
```

The estimates land close to the true values 1 and 2 but are not equal to them, because of the noise. A different seed gives slightly different estimates.

---

## A.5 Plotting with `matplotlib`

The plotting library is `matplotlib`. Its interface has two objects: a *figure* (the whole picture) and *axes* (one panel inside it). The book always writes `matplotlib.use("Agg")` before importing the plotting module, which selects a backend that writes files and needs no screen. In a notebook you can leave that line out and the figures appear inline.

The first example draws a line plot with markers and, in a second panel, vectors as arrows. The method `annotate` with `arrowprops` draws an arrow from a start point to a tip, and `set_aspect("equal")` gives the two axes the same scale, which matters whenever lengths or angles are the point of the picture.

```python
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

Path("figures/appA").mkdir(parents=True, exist_ok=True)

t = np.linspace(0, 2, 9)
fig, axes = plt.subplots(1, 2, figsize=(9, 4))

ax = axes[0]
ax.plot(t, t ** 2, "-o", color="tab:blue", label="$y = t^2$")
ax.plot(t, 2 * t - 1, "--", color="tab:orange", label="$y = 2t - 1$")
ax.set_xlabel("t")
ax.set_ylabel("y")
ax.legend()

ax = axes[1]
a = np.array([3.0, 1.0])
c = np.array([1.0, 2.0])
for vec, name, col in [(a, "a", "tab:blue"), (c, "c", "tab:orange"),
                       (a + c, "a + c", "gray")]:
    ax.annotate("", xy=vec, xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=col, lw=2))
    ax.text(vec[0] + 0.1, vec[1] + 0.1, name)
ax.set_xlim(-0.5, 5)
ax.set_ylim(-0.5, 4)
ax.set_aspect("equal")
ax.grid(alpha=0.3)
ax.set_xlabel("first entry")
ax.set_ylabel("second entry")

fig.tight_layout()
fig.savefig("figures/appA/fig_A_1_lines_arrows.png", dpi=150)
plt.close(fig)
```

![Figure A.1. Left: two curves drawn with `plot`, one with markers and one dashed. Right: the vectors $\mathbf{a} = (3, 1)'$ and $\mathbf{c} = (1, 2)'$ and their sum, drawn as arrows from the origin with equal scales on both axes.](../figures/appA/fig_A_1_lines_arrows.png)

The second example shows a matrix as an image and a function of two variables as a surface in 3-D axes. The method `imshow` colors each entry of a matrix by its value, which is a good way to see the structure of a larger matrix, such as a correlation matrix. Because `np.cov` and `np.corrcoef` treat rows as variables by default, we always pass `rowvar=False` for this book's $n \times p$ data matrices (rows = subjects, columns = variables). A 3-D panel is created by passing `projection="3d"` when the panel is added to the figure.

```python
rng = np.random.default_rng(3)
Z = rng.normal(size=(60, 6))
Z[:, 1] = Z[:, 0] + 0.5 * Z[:, 1]
Z[:, 4] = -Z[:, 3] + 0.5 * Z[:, 4]
corr = np.corrcoef(Z, rowvar=False)

fig = plt.figure(figsize=(9, 4))
ax = fig.add_subplot(1, 2, 1)
im = ax.imshow(corr, cmap="viridis", vmin=-1, vmax=1)
fig.colorbar(im, ax=ax, shrink=0.8)
ax.set_xlabel("variable")
ax.set_ylabel("variable")

g = np.linspace(-1, 1, 25)
G1, G2 = np.meshgrid(g, g)
height = 2 * G1 ** 2 + 2 * G1 * G2 + 2 * G2 ** 2
ax3 = fig.add_subplot(1, 2, 2, projection="3d")
ax3.plot_surface(G1, G2, height, cmap="viridis")
ax3.set_xlabel("first entry")
ax3.set_ylabel("second entry")
ax3.set_zlabel("height")

fig.tight_layout()
fig.savefig("figures/appA/fig_A_2_image_3d.png", dpi=150,
            bbox_inches="tight")
plt.close(fig)
print(f"{corr[0, 1]:.3f} {corr[3, 4]:.3f}")
```

![Figure A.2. Left: the correlation matrix of six simulated variables drawn with `imshow`. The variables are numbered from 0. The bright diagonal is the correlation of each variable with itself, variables 0 and 1 are strongly positive, and variables 3 and 4 are strongly negative. Right: the surface $2x_1^2 + 2x_1x_2 + 2x_2^2$ over the square from $-1$ to $1$, drawn with 3-D axes.](../figures/appA/fig_A_2_image_3d.png)

The code prints the correlations behind the two highlighted pairs: 0.880 for variables 0 and 1 and $-0.900$ for variables 3 and 4. These are the values that the image encodes as bright yellow and dark purple.

---

## A.6 Common Mistakes: Integer Division, Aliasing, and Shape Errors

Every programmer meets the mistakes below. Knowing their names makes them quick to fix.

### A.6.1 Integer division and integer arrays

In Python 3, `/` always returns a decimal and `//` is whole-number division. The trouble comes from arrays that hold integers. An array made from whole numbers stores whole numbers, and assigning a decimal into it throws away the fractional part without a warning.

```python
print(7 / 2, 7 // 2, 7 % 2)
w = np.array([1, 2, 3])
print(w.dtype)
w[0] = 2.7
print(w)
w = np.array([1.0, 2.0, 3.0])
w[0] = 2.7
print(w)
```

The first line prints 3.5, 3, and the remainder 1. The array `w` of integers turns 2.7 into 2. Writing the entries as `1.0, 2.0, 3.0` gives an array of decimals, which is what you want for any numerical linear algebra. Throughout the book the arrays in numerical examples are written with decimal points.

### A.6.2 Aliasing: views and copies

Writing `b = a` does not copy an array. It gives the same array a second name. A slice is also a *view*: it shows part of the original array and shares its memory. Changing the view changes the original.

```python
a = np.array([1.0, 2.0, 3.0, 4.0])
b = a
b[0] = 99.0
print(a)

s = a[1:3]
s[:] = 0.0
print(a)

c = a.copy()
c[0] = -1.0
print(a, c)
```

After the first change, `a` shows 99.0 in its first entry. After the slice is overwritten, entries 2 and 3 of `a` are 0. The method `copy()` makes an independent array, so changing `c` leaves `a` alone. When you want to modify an array and keep the original, copy it first. The elimination algorithms of Chapters 3 and 4 do this: they begin with `U = A.copy()`.

### A.6.3 Shape errors, and `*` versus `@`

The matrix product needs the inner sizes to match, and `numpy` raises an error when they do not. The error is useful: it names the mismatch.

```python
P = np.ones((2, 3))
Q = np.ones((2, 3))
try:
    P @ Q
except ValueError as err:
    print("ValueError raised:", str(err)[:6])
print((P @ Q.T).shape)

x = np.array([1.0, 2.0, 3.0])
print((x - x.reshape(-1, 1)).shape)
```

A $2 \times 3$ matrix times a $2 \times 3$ matrix is not defined, and the product with `Q.T` (shape `(3, 2)`) is. The last line shows a quieter mistake. Subtracting a column from a 1-D array does not fail: `numpy` *broadcasts* the two shapes against each other and returns a $3 \times 3$ array of all pairwise differences. When a result has a shape you did not expect, print `.shape` of every ingredient.

The most frequent mistake of all is writing `*` where `@` is meant. The star multiplies entry by entry, and the `@` forms the matrix product. For two square matrices of the same size both lines run without an error and give different answers, so no error message warns you. The block of Section A.3 showed this for the matrices `A` and `B`.

### A.6.4 Floating-point equality

Computers store decimals with a fixed number of binary digits, so most decimals are stored approximately and small errors accumulate. Two quantities that are equal in mathematics may differ in the last digits in code.

```python
print(0.1 + 0.2 == 0.3)
print(abs(0.1 + 0.2 - 0.3))
print(np.isclose(0.1 + 0.2, 0.3))

rng = np.random.default_rng(5)
M = rng.normal(size=(3, 3))
print(np.array_equal(M @ np.linalg.inv(M), np.eye(3)))
print(np.allclose(M @ np.linalg.inv(M), np.eye(3)))
```

The comparison `0.1 + 0.2 == 0.3` prints `False`, because the left side differs from 0.3 by about $10^{-16}$. The function `np.isclose` and its array version `np.allclose` ask whether two numbers agree within a small tolerance, and that is the test to use whenever a theorem says that two computed matrices are equal. The same caution applies to rank, since a matrix whose rank is 2 in mathematics may have a third singular value near $10^{-16}$ in code. The routine `np.linalg.matrix_rank` handles this by comparing singular values with a tolerance, and Chapter 18 develops singular values, which this tolerance is compared with.

Two last habits save time. Read error messages from the bottom: the last line names the problem, and the lines above it say where. And when a result looks wrong, test the code on a matrix small enough to check by hand, as the examples in this book do.
