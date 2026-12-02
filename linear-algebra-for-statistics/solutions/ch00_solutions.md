# Solutions to Chapter 0

Worked solutions to the diagnostic of Section 0.5 and to the coding exercises of Chapter 0. The chapter in parentheses after each answer is where the topic is rebuilt in the book.

## Diagnostic Questions

**D1.** (Chapter 1) Add entry by entry, and scale every entry:

$$
\begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix} + \begin{bmatrix} 4 \\ -1 \\ 0 \end{bmatrix} = \begin{bmatrix} 5 \\ 1 \\ 3 \end{bmatrix},
\qquad
2\begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix} = \begin{bmatrix} 2 \\ 4 \\ 6 \end{bmatrix}
$$

**D2.** (Chapter 1) The dot product is $1\cdot 4 + 2\cdot(-1) + 3\cdot 0 = 4 - 2 + 0 = 2$. Perpendicular vectors have dot product zero, so these are not perpendicular. (The positive value says the angle between them is less than a right angle.)

**D3.** (Chapter 2) Each entry of the result is a row dotted with the vector:

$$
\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}\begin{bmatrix} 1 \\ 1 \end{bmatrix}
= \begin{bmatrix} 1 + 2 \\ 3 + 4 \end{bmatrix} = \begin{bmatrix} 3 \\ 7 \end{bmatrix}
$$

**D4.** (Chapter 2) Each entry of a product is a row of the left matrix dotted with a column of the right matrix:

$$
\mathbf{A}\mathbf{B} = \begin{bmatrix} 1 & 2 \\ 0 & 1 \end{bmatrix}\begin{bmatrix} 1 & 0 \\ 3 & 1 \end{bmatrix}
= \begin{bmatrix} 1 + 6 & 0 + 2 \\ 0 + 3 & 0 + 1 \end{bmatrix}
= \begin{bmatrix} 7 & 2 \\ 3 & 1 \end{bmatrix}
$$

$$
\mathbf{B}\mathbf{A} = \begin{bmatrix} 1 & 0 \\ 3 & 1 \end{bmatrix}\begin{bmatrix} 1 & 2 \\ 0 & 1 \end{bmatrix}
= \begin{bmatrix} 1 + 0 & 2 + 0 \\ 3 + 0 & 6 + 1 \end{bmatrix}
= \begin{bmatrix} 1 & 2 \\ 3 & 7 \end{bmatrix}
$$

The two products are different, so matrix multiplication is not commutative.

**D5.** (Chapter 3) Adding the two equations eliminates $y$: $3x = 6$, so $x = 2$. Then the second equation gives $y = x - 1 = 1$. Check in the first equation: $2\cdot 2 + 1 = 5$.

**D6.** (Chapter 3) For a $2 \times 2$ matrix with rows $(a, b)$ and $(c, d)$ and determinant $ad - bc \ne 0$, the inverse is $\frac{1}{ad - bc}$ times the matrix with rows $(d, -b)$ and $(-c, a)$. Here the determinant is $2\cdot 1 - 1\cdot 1 = 1$, so the inverse has rows $(1, -1)$ and $(-1, 2)$. Check:

$$
\begin{bmatrix} 2 & 1 \\ 1 & 1 \end{bmatrix}\begin{bmatrix} 1 & -1 \\ -1 & 2 \end{bmatrix}
= \begin{bmatrix} 2 - 1 & -2 + 2 \\ 1 - 1 & -1 + 2 \end{bmatrix}
= \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}
$$

**D7.** (Chapters 6 and 7) The third vector equals the sum of the first two: $(1, 0, 1)' + (0, 1, 1)' = (1, 1, 2)'$. So the three vectors are linearly dependent. The first two are not multiples of each other, so they are independent, and they span the same space as all three. The dimension of that space is 2: it is a plane through the origin in $\mathbb{R}^3$.

**D8.** (Chapter 14) The determinant is $3\cdot 4 - 1\cdot 2 = 10$. A nonzero determinant says that the matrix is invertible (its columns are independent, and the equation $\mathbf{A}\mathbf{x} = \mathbf{b}$ has exactly one solution for each $\mathbf{b}$). It also says that the matrix multiplies areas by 10 in absolute value.

**D9.** (Chapters 15 and 16) Look for $\lambda$ with $\det(\mathbf{A} - \lambda\mathbf{I}) = 0$:

$$
\det\begin{bmatrix} 2 - \lambda & 1 \\ 1 & 2 - \lambda \end{bmatrix} = (2 - \lambda)^2 - 1 = (\lambda - 1)(\lambda - 3)
$$

so the eigenvalues are 1 and 3. For $\lambda = 3$, the equation $(\mathbf{A} - 3\mathbf{I})\mathbf{v} = \mathbf{0}$ reads $-v_1 + v_2 = 0$, so $\mathbf{v} = (1, 1)'$ works. For $\lambda = 1$ it reads $v_1 + v_2 = 0$, so $\mathbf{v} = (1, -1)'$ works. Check the first: $\mathbf{A}(1, 1)' = (3, 3)' = 3(1, 1)'$.

**D10.** (Chapters 1 and 10) Let $f(c) = (1 - c)^2 + (2 - c)^2 + (6 - c)^2$. Then $f'(c) = -2[(1 - c) + (2 - c) + (6 - c)] = -2(9 - 3c)$, which is zero at $c = 3$, and $f''(c) = 6 > 0$ so this is a minimum. The value $c = 3$ is the mean of $1, 2, 6$. The sample mean is the single number closest to all the data in the sum-of-squares sense, a fact that Section 1.5 explains as a projection.

## Coding Exercises

**0.C1.** Run the version check, then build the array and compute its summaries.

```python
import sys
import numpy
import matplotlib

print(sys.version.split()[0])
print(numpy.__version__)
print(matplotlib.__version__)

a = numpy.arange(1, 6)
print(a.shape, a.sum(), (a ** 2).sum())
```

The version numbers depend on your machine (ours were Python 3.12.4, `NumPy` 1.26.4, and `matplotlib` 3.9.2). The array is $(1, 2, 3, 4, 5)$, with shape `(5,)`, sum $1 + 2 + 3 + 4 + 5 = 15$, and sum of squares $1 + 4 + 9 + 16 + 25 = 55$.

**0.C2.** Repeat the simulation of Section 0.2.2 with a different seed.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)

rng = np.random.default_rng(7)
n = 200
quant = rng.normal(size=n)
verbal = rng.normal(size=n)
noise = rng.normal(size=(n, 4))
scores = np.column_stack([
    70 + 9 * quant + 4 * noise[:, 0],
    70 + 8 * quant + 5 * noise[:, 1],
    70 + 6 * verbal + 4 * noise[:, 2],
    70 + 5 * verbal + 5 * noise[:, 3],
])
vals = np.linalg.eigvalsh(np.cov(scores, rowvar=False))[::-1]
print(vals)
print(vals[:2].sum() / vals.sum())
```

With seed 7 the eigenvalues are $141.9$, $75.5$, $20.8$, and $18.6$, and the first two carry $84.7\%$ of the total variance. With seed 2024 they were $152.0$, $76.0$, $25.7$, and $19.8$, with $83.4\%$. The values move by several points from seed to seed, because 200 students are a finite sample, but the pattern does not change: two large eigenvalues and two small ones, and the first two carry about 84% of the variance. The stable pattern reflects the two hidden abilities that we built into the simulation. (The exact values for the population are about $165$, $81$, $21$, and $21$ for this design, and the sample values scatter around them.)

**0.C3.** Compute the sum of squared residuals for the three lines.

```python
hours = np.array([2.0, 3.0, 5.0, 6.0, 9.0])
score = np.array([60.0, 55.0, 72.0, 66.0, 87.0])


def sse(b0, b1):
    return np.sum((score - (b0 + b1 * hours)) ** 2)


table = np.column_stack([np.ones(5), hours])
coef, *_ = np.linalg.lstsq(table, score, rcond=None)
print(coef, sse(coef[0], coef[1]))
print(sse(45.0, 4.0))
print(sse(50.0, 3.0))
```

The best line, $47.33 + 4.13\,\text{hours}$, has a sum of squared residuals of $101.47$. The line $45 + 4\,\text{hours}$ has residuals $7, -2, 7, -3, 6$ and sum of squares $49 + 4 + 49 + 9 + 36 = 147$. The line $50 + 3\,\text{hours}$ has residuals $4, -4, 7, -2, 10$ and sum of squares $16 + 16 + 49 + 4 + 100 = 185$. The least squares line has the smallest value, as its definition requires: no other line can do better, and both alternatives are worse by a wide margin.
