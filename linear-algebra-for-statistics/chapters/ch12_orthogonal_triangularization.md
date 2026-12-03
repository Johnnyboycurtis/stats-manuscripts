# Chapter 12: Orthogonal Triangularization (Optional)

*This chapter explains how software computes QR and prepares matrices for eigenvalue and SVD algorithms. Later chapters state what they need from it, so it can be skipped.*

Chapter 11 produced $\mathbf{A} = \mathbf{Q}\mathbf{R}$ by Gram-Schmidt: subtract shadows, normalize, and record the shadows in $\mathbf{R}$. That is a good way to understand QR and a poor way to compute it, because on nearly dependent columns the computed $\mathbf{Q}$ stops being orthogonal. Library routines work in the opposite direction. They multiply $\mathbf{A}$ on the left by simple orthogonal matrices, each clearing the entries below the diagonal in one column, until an upper triangular matrix is left. The product of those matrices is $\mathbf{Q}'$. Orthogonal matrices keep lengths, so no step amplifies an error, and $\mathbf{Q}$ stays orthogonal to machine precision however badly conditioned $\mathbf{A}$ is.

There are two kinds of simple orthogonal steps. A Householder reflector mirrors space across a hyperplane and clears a full column at once. A Givens rotation turns a single plane and clears a single entry. This chapter proves what each does, carries out QR both ways, and counts the arithmetic. It then uses the same tools to reduce a square matrix to Hessenberg form and a rectangular matrix to bidiagonal form, the first stages of the eigenvalue and singular value computations of Chapters 16 and 18. The stories are two pictures, a vector reflected across a mirror (Section 12.1) and a vector rotated onto an axis (Section 12.2), and the regression thread with simulated data (Sections 12.3 and 12.7).

> **Chapter at a Glance**
>
> - **Reflectors (§12.1):** $\mathbf{H}_{\mathbf{u}}$ is symmetric and orthogonal, and one reflector carries any vector onto a multiple of $\mathbf{e}_1$.
> - **Rotations (§12.2):** $\mathbf{G}_{ij}$ turns the $(i,j)$ coordinate plane and clears one entry.
> - **QR (§12.3):** $n$ reflectors triangularize an $m \times n$ matrix for about $2mn^2 - \tfrac{2}{3}n^3$ flops. Rotations cost more but exploit zeros.
> - **Hessenberg form (§12.4):** An orthogonal similarity clears everything below the first subdiagonal (tridiagonal if the input is symmetric).
> - **Bidiagonal form (§12.5):** Orthogonal steps on both sides leave two nonzero diagonals and the same singular values.
> - **Reading (§12.6):** A short pointer to sources on statistical linear models.
> - **Lab (§12.7):** Householder QR in about thirty lines, checked against `np.linalg.qr`.

---

## 12.1 Householder Reflectors

Stand a mirror through the origin in the plane and look at a vector $\mathbf{x}$. Its image lies on the other side of the mirror, at the same distance, and the segment joining the two is perpendicular to the mirror. Writing $\mathbf{u}$ for a vector perpendicular to the mirror, the image is $\mathbf{x}$ with twice its shadow on $\mathbf{u}$ subtracted. Chapter 1 gave the shadow as $\bigl(\mathbf{u}'\mathbf{x}/\mathbf{u}'\mathbf{u}\bigr)\mathbf{u}$, so the image is

$$
\mathbf{x} - 2\,\frac{\mathbf{u}'\mathbf{x}}{\mathbf{u}'\mathbf{u}}\,\mathbf{u} = \left(\mathbf{I} - \frac{2\,\mathbf{u}\mathbf{u}'}{\mathbf{u}'\mathbf{u}}\right)\mathbf{x}
$$

In $\mathbb{R}^n$ the mirror is the hyperplane of all vectors orthogonal to $\mathbf{u}$.

**Definition 12.1 (Householder reflector).** For a nonzero $\mathbf{u}$ in $\mathbb{R}^n$, the *Householder reflector* is the $n \times n$ matrix

$$
\mathbf{H}_{\mathbf{u}} = \mathbf{I}_n - \frac{2}{\mathbf{u}'\mathbf{u}}\,\mathbf{u}\mathbf{u}'
$$

The symbol $\mathbf{H}_{\mathbf{u}}$ is used only in this chapter, and so is $\mathbf{G}_{ij}$ below.

**Theorem 12.2 (Properties of a reflector).** For nonzero $\mathbf{u}$: (a) $\mathbf{H}_{\mathbf{u}}$ is symmetric; (b) $\mathbf{H}_{\mathbf{u}}$ is orthogonal, and $\mathbf{H}_{\mathbf{u}}^{-1} = \mathbf{H}_{\mathbf{u}}$; (c) $\mathbf{H}_{\mathbf{u}}\mathbf{u} = -\mathbf{u}$, and $\mathbf{H}_{\mathbf{u}}\mathbf{v} = \mathbf{v}$ whenever $\mathbf{u}'\mathbf{v} = 0$.

*Proof.* (a) The matrix $\mathbf{u}\mathbf{u}'$ is symmetric, because $(\mathbf{u}\mathbf{u}')' = \mathbf{u}''\mathbf{u}' = \mathbf{u}\mathbf{u}'$, and the identity is symmetric. A combination of symmetric matrices is symmetric.

(b) Write $\beta = 2/\mathbf{u}'\mathbf{u}$, so $\mathbf{H}_{\mathbf{u}} = \mathbf{I} - \beta\mathbf{u}\mathbf{u}'$. Using symmetry from (a),

$$
\begin{aligned}
\mathbf{H}_{\mathbf{u}}'\mathbf{H}_{\mathbf{u}} = \mathbf{H}_{\mathbf{u}}^2 &= \mathbf{I} - 2\beta\,\mathbf{u}\mathbf{u}' + \beta^2\,\mathbf{u}(\mathbf{u}'\mathbf{u})\mathbf{u}' \\
&= \mathbf{I} - 2\beta\,\mathbf{u}\mathbf{u}' + \beta\,(\beta\,\mathbf{u}'\mathbf{u})\,\mathbf{u}\mathbf{u}' \\
&= \mathbf{I} - 2\beta\,\mathbf{u}\mathbf{u}' + 2\beta\,\mathbf{u}\mathbf{u}' = \mathbf{I}
\end{aligned}
$$

since $\beta\,\mathbf{u}'\mathbf{u} = 2$. So $\mathbf{H}_{\mathbf{u}}$ is orthogonal, and squaring to $\mathbf{I}$ says it is its own inverse.

(c) $\mathbf{H}_{\mathbf{u}}\mathbf{u} = \mathbf{u} - \beta\,\mathbf{u}(\mathbf{u}'\mathbf{u}) = \mathbf{u} - 2\mathbf{u} = -\mathbf{u}$. If $\mathbf{u}'\mathbf{v} = 0$ then $\mathbf{H}_{\mathbf{u}}\mathbf{v} = \mathbf{v} - \beta\,\mathbf{u}(\mathbf{u}'\mathbf{v}) = \mathbf{v}$. $\square$

So the mirror is fixed pointwise and the normal direction is flipped. Lengths are preserved, as for every orthogonal matrix (Chapter 11).

The use we need is to choose the mirror so that a given vector lands on the first axis.

**Lemma 12.3 (A reflector maps $\mathbf{x}$ to $\mathbf{y}$).** If $\mathbf{x} \ne \mathbf{y}$ and $\lVert\mathbf{x}\rVert = \lVert\mathbf{y}\rVert$, then $\mathbf{H}_{\mathbf{u}}\mathbf{x} = \mathbf{y}$ for $\mathbf{u} = \mathbf{x} - \mathbf{y}$.

*Proof.* Expand with $\mathbf{x}'\mathbf{x} = \mathbf{y}'\mathbf{y}$:

$$
\begin{aligned}
\mathbf{u}'\mathbf{u} &= \mathbf{x}'\mathbf{x} - 2\,\mathbf{x}'\mathbf{y} + \mathbf{y}'\mathbf{y} = 2\,(\mathbf{x}'\mathbf{x} - \mathbf{x}'\mathbf{y}) \\
\mathbf{u}'\mathbf{x} &= \mathbf{x}'\mathbf{x} - \mathbf{y}'\mathbf{x}
\end{aligned}
$$

So $2\,\mathbf{u}'\mathbf{x}/\mathbf{u}'\mathbf{u} = 1$, and $\mathbf{H}_{\mathbf{u}}\mathbf{x} = \mathbf{x} - \mathbf{u} = \mathbf{y}$. $\square$

**Theorem 12.4 (A reflector onto the first axis).** Let $\mathbf{x} \ne \mathbf{0}$ in $\mathbb{R}^n$. Put $\sigma = +1$ if $x_1 \ge 0$ and $\sigma = -1$ otherwise, and

$$
\mathbf{u} = \mathbf{x} + \sigma\lVert\mathbf{x}\rVert\,\mathbf{e}_1
$$

Then $\mathbf{u} \ne \mathbf{0}$ and $\mathbf{H}_{\mathbf{u}}\mathbf{x} = -\sigma\lVert\mathbf{x}\rVert\,\mathbf{e}_1$.

*Proof.* Let $\mathbf{y} = -\sigma\lVert\mathbf{x}\rVert\,\mathbf{e}_1$, which has the same length as $\mathbf{x}$. Then $\mathbf{u} = \mathbf{x} - \mathbf{y}$. The first entry of $\mathbf{u}$ is $x_1 + \sigma\lVert\mathbf{x}\rVert$, which has absolute value $\lvert x_1\rvert + \lVert\mathbf{x}\rVert > 0$ because $x_1$ and $\sigma$ have the same sign. So $\mathbf{x} \ne \mathbf{y}$, and Lemma 12.3 applies. $\square$

The sign $\sigma$ makes the first entry of $\mathbf{u}$ a sum of two numbers of the same sign. The other choice works on paper, but subtracts nearly equal numbers when $\mathbf{x}$ is almost a multiple of $\mathbf{e}_1$ (Exercise 12.7).

**Example 12.5.** Take $\mathbf{x} = (2, 1, 2)'$, so $\lVert\mathbf{x}\rVert = 3$ and $\sigma = 1$. Then $\mathbf{u} = (5, 1, 2)'$, $\mathbf{u}'\mathbf{u} = 30$, and

$$
\mathbf{H}_{\mathbf{u}} = \mathbf{I} - \tfrac{1}{15}\begin{bmatrix} 25 & 5 & 10 \\ 5 & 1 & 2 \\ 10 & 2 & 4 \end{bmatrix} = \begin{bmatrix} -\tfrac{2}{3} & -\tfrac{1}{3} & -\tfrac{2}{3} \\[2pt] -\tfrac{1}{3} & \tfrac{14}{15} & -\tfrac{2}{15} \\[2pt] -\tfrac{2}{3} & -\tfrac{2}{15} & \tfrac{11}{15} \end{bmatrix}
$$

and $\mathbf{H}_{\mathbf{u}}\mathbf{x} = (-3, 0, 0)'$.

In practice $\mathbf{H}_{\mathbf{u}}$ is never formed. To apply it to an $m \times n$ matrix $\mathbf{B}$, compute the row vector $\mathbf{w}' = (2/\mathbf{u}'\mathbf{u})\,\mathbf{u}'\mathbf{B}$ and subtract the outer product $\mathbf{u}\mathbf{w}'$ from $\mathbf{B}$. A *flop* is one addition, subtraction, multiplication, or division. Computing $\mathbf{w}'$ and the update take about $2mn$ flops each, so a reflector costs about $4mn$ flops, against $2m^2n$ for a multiplication by the explicit matrix.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)

def house(x):
    """Reflector vector u with H_u x = -sigma ||x|| e_1 (Theorem 12.4)."""
    u = np.array(x, dtype=float)
    sigma = 1.0 if u[0] >= 0 else -1.0
    u[0] += sigma * np.linalg.norm(x)
    return u

def reflect(u, B):
    """H_u B without forming H_u: B - u (2 u'B / u'u)."""
    return B - np.outer(u, 2 * (u @ B) / (u @ u))

x = np.array([2.0, 1.0, 2.0])
u = house(x)
Hx = reflect(u, x.reshape(-1, 1))
H = np.eye(3) - 2 * np.outer(u, u) / (u @ u)
print(u, Hx.ravel())
print(np.allclose(H, H.T), np.allclose(H @ H, np.eye(3)))
```

---

## 12.2 Givens Rotations

A reflector clears a whole column. Sometimes only one entry needs to go. Turning the plane clockwise through the angle $\theta$ with $\cos\theta = 3/5$ and $\sin\theta = 4/5$ lands the point $(3, 4)'$ on the horizontal axis at $(5, 0)'$. In $\mathbb{R}^n$ the same turn is made in the coordinate plane of two chosen positions $i < j$, and every other coordinate is left alone.

**Definition 12.6 (Givens rotation).** Let $c$ and $s$ be numbers with $c^2 + s^2 = 1$, and let $i < j$. The *Givens rotation* $\mathbf{G}_{ij}$ is the identity matrix of size $n$ with four entries changed: $g_{ii} = g_{jj} = c$, $g_{ij} = s$, $g_{ji} = -s$.

Acting on a vector, it changes only entries $i$ and $j$: $(\mathbf{G}_{ij}\mathbf{x})_i = c\,x_i + s\,x_j$ and $(\mathbf{G}_{ij}\mathbf{x})_j = -s\,x_i + c\,x_j$. For $n = 2$ and $c = \cos\theta$, $s = \sin\theta$, the matrix is $\begin{bmatrix} c & s \\ -s & c \end{bmatrix}$, a clockwise turn through $\theta$.

**Theorem 12.7 (A rotation clears one entry).** (a) $\mathbf{G}_{ij}$ is orthogonal. (b) If $(x_i, x_j) \ne (0, 0)$, put $r = \sqrt{x_i^2 + x_j^2}$, $c = x_i/r$, $s = x_j/r$. Then $(\mathbf{G}_{ij}\mathbf{x})_i = r$ and $(\mathbf{G}_{ij}\mathbf{x})_j = 0$.

*Proof.* (a) The product $\mathbf{G}_{ij}'\mathbf{G}_{ij}$ is the identity outside positions $i$ and $j$, and on them it is

$$
\begin{bmatrix} c & -s \\ s & c \end{bmatrix}\begin{bmatrix} c & s \\ -s & c \end{bmatrix} = \begin{bmatrix} c^2 + s^2 & cs - sc \\ sc - cs & s^2 + c^2 \end{bmatrix} = \mathbf{I}_2
$$

(b) $(\mathbf{G}_{ij}\mathbf{x})_i = (x_i^2 + x_j^2)/r = r$ and $(\mathbf{G}_{ij}\mathbf{x})_j = (-x_j x_i + x_i x_j)/r = 0$. Also $c^2 + s^2 = (x_i^2 + x_j^2)/r^2 = 1$, so the choice is allowed. $\square$

For $\mathbf{x} = (3, 4)'$ this gives $r = 5$, $c = 3/5$, $s = 4/5$, and $\mathbf{G}_{12}\mathbf{x} = (5, 0)'$. For $\mathbf{x} = (1, 2, 2)'$, two rotations ($\mathbf{G}_{12}$ then $\mathbf{G}_{13}$) reach $(3, 0, 0)'$, where one reflector would do. Figure 12.1 draws both devices on $(3, 4)'$. The reflector has $\mathbf{u} = (8, 4)'$ and gives $(-5, 0)'$; the rotation gives $(5, 0)'$.

![Figure 12.1. Left: the reflector $\mathbf{H}_{\mathbf{u}}$ with $\mathbf{u} = (8, 4)'$ sends $\mathbf{x} = (3, 4)'$ to $(-5, 0)'$ across the mirror, the line perpendicular to $\mathbf{u}$. The dashed segment joining the two points is parallel to $\mathbf{u}$ (the arrow $\mathbf{u}/2$ is drawn). Right: the rotation $\mathbf{G}_{12}$ with $c = 3/5$, $s = 4/5$ turns $\mathbf{x}$ clockwise through about $53^\circ$ (the arc) onto $(5, 0)'$.](../figures/ch12/fig_12_1_reflect_rotate.png)

```python
def givens(a, b):
    """c, s with c*a + s*b = r and -s*a + c*b = 0 (Theorem 12.7)."""
    r = np.hypot(a, b)
    return (1.0, 0.0) if r == 0 else (a / r, b / r)

def rotate(A, i, j, c, s):
    """Apply G_ij to the rows of A in place; only rows i, j change."""
    Ai, Aj = A[i].copy(), A[j].copy()
    A[i], A[j] = c * Ai + s * Aj, -s * Ai + c * Aj

v = np.array([[3.0], [4.0]])
c, s = givens(v[0, 0], v[1, 0])
rotate(v, 0, 1, c, s)
print(c, s, v.ravel())
```


---

## 12.3 QR by Reflectors and by Rotations, the Rectangular Case, and the Cost

Take $\mathbf{A} = \begin{bmatrix} 2 & 2 \\ 1 & 3 \\ 2 & 4 \end{bmatrix}$. Its first column is the vector of Example 12.5, so $\mathbf{H}_1 = \mathbf{H}_{\mathbf{u}}$ from there turns it into $(-3, 0, 0)'$. Applying $\mathbf{H}_1$ to the second column $(2, 3, 4)'$ gives $(-5, \tfrac{8}{5}, \tfrac{6}{5})'$. The matrix is now

$$
\mathbf{H}_1\mathbf{A} = \begin{bmatrix} -3 & -5 \\ 0 & \tfrac{8}{5} \\ 0 & \tfrac{6}{5} \end{bmatrix}
$$

The first row is final. What remains is the column $(\tfrac{8}{5}, \tfrac{6}{5})'$, of length 2, and a reflector acting on rows 2 and 3 only sends it to $(-2, 0)'$. As a $3 \times 3$ matrix, $\mathbf{H}_2$ has a 1 in the corner and a $2 \times 2$ reflector below. It does not touch row 1, and it keeps the zeros in column 1, because it mixes only rows 2 and 3. The result is

$$
\mathbf{H}_2\mathbf{H}_1\mathbf{A} = \begin{bmatrix} -3 & -5 \\ 0 & -2 \\ 0 & 0 \end{bmatrix} = \begin{bmatrix} \mathbf{R} \\ \mathbf{O} \end{bmatrix}
$$

This is the pattern of the general theorem.

**Theorem 12.8 (QR by Householder reflectors).** Let $\mathbf{A}$ be $m \times n$ with $m \ge n$. There are orthogonal, symmetric $m \times m$ matrices $\mathbf{H}_1, \dots, \mathbf{H}_n$, each a reflector or the identity, such that

$$
\mathbf{H}_n \cdots \mathbf{H}_1\mathbf{A} = \begin{bmatrix} \mathbf{R} \\ \mathbf{O} \end{bmatrix}
$$

with $\mathbf{R}$ upper triangular and $n \times n$. Hence $\mathbf{A} = \mathbf{Q}\begin{bmatrix} \mathbf{R} \\ \mathbf{O} \end{bmatrix}$ with $\mathbf{Q} = \mathbf{H}_1 \cdots \mathbf{H}_n$ orthogonal, and the first $n$ columns of $\mathbf{Q}$ form a matrix $\mathbf{Q}_1$ with $\mathbf{A} = \mathbf{Q}_1\mathbf{R}$. No assumption on the rank of $\mathbf{A}$ is needed.

*Proof.* Induct on $n$. Choose $\mathbf{H}_1$ by Theorem 12.4 (or the identity if the first column is zero) so that $\mathbf{H}_1\mathbf{a}_{\ast 1} = r_{11}\mathbf{e}_1$. For $n = 1$ we are done. For $n > 1$, the matrix $\mathbf{H}_1\mathbf{A}$ has first row $(r_{11}, r_{12}, \dots, r_{1n})$ and below it an $(m-1) \times (n-1)$ block $\mathbf{A}_2$ beside a zero column. By the induction hypothesis $n-1$ reflectors of size $m-1$ bring $\mathbf{A}_2$ to $\begin{bmatrix} \mathbf{R}_2 \\ \mathbf{O} \end{bmatrix}$. Place each in the lower right corner of an $m \times m$ identity to get $\mathbf{H}_2, \dots, \mathbf{H}_n$. They mix only rows $2, \dots, m$, so they leave row 1 alone and keep the zeros below $r_{11}$.

Each $\mathbf{H}_k$ is symmetric and orthogonal, so $\mathbf{H}_k^{-1} = \mathbf{H}_k$ and $\mathbf{A} = \mathbf{H}_1 \cdots \mathbf{H}_n\begin{bmatrix} \mathbf{R} \\ \mathbf{O} \end{bmatrix}$. A product of orthogonal matrices is orthogonal, because $(\mathbf{Q}_a\mathbf{Q}_b)'\mathbf{Q}_a\mathbf{Q}_b = \mathbf{Q}_b'\mathbf{Q}_a'\mathbf{Q}_a\mathbf{Q}_b = \mathbf{I}$. In the block product the zero block kills all but the first $n$ columns of $\mathbf{Q}$, which gives $\mathbf{A} = \mathbf{Q}_1\mathbf{R}$. $\square$

Here $\mathbf{R} = \begin{bmatrix} -3 & -5 \\ 0 & -2 \end{bmatrix}$ has a negative diagonal, whereas Chapter 11 normalized it to be positive. For independent columns the two factorizations differ only by signs: with $\mathbf{D}$ the diagonal matrix of the signs of $r_{ii}$, the matrices $\mathbf{Q}_1\mathbf{D}$ and $\mathbf{D}\mathbf{R}$ are the Chapter 11 factors (Exercise 12.10). Here $\mathbf{D}\mathbf{R} = \begin{bmatrix} 3 & 5 \\ 0 & 2 \end{bmatrix}$ and $\mathbf{Q}_1\mathbf{D}$ has columns $(2, 1, 2)'/3$ and $(-2, 2, 1)'/3$.

### 12.3.1 Rotations, the Cost, and Least Squares

To triangularize with rotations, clear the entries below the diagonal one at a time: in column $k$, for each row $i > k$, compute $c$ and $s$ from $a_{kk}$ and $a_{ik}$ by Theorem 12.7 and apply $\mathbf{G}_{ki}$ to rows $k$ and $i$. Each rotation sets one entry to zero, and the earlier zeros stay zero because both rows involved already hold zeros in the earlier columns. There are $\sum_{k=1}^{n}(m - k)$ rotations, three for the matrix above. The product of the transposed rotations is $\mathbf{Q}$.

*Reflectors.* Step $k$ applies a reflector to the trailing block of size $(m - k + 1) \times (n - k + 1)$, at about $4(m - k + 1)(n - k + 1)$ flops. Summing over $k$ and using $\sum_{j=1}^{n} j^2 \approx n^3/3$,

$$
\sum_{j=0}^{n-1} 4\,(m - j)(n - j) \approx 4\left(mn^2 - \frac{(m + n)\,n^2}{2} + \frac{n^3}{3}\right) = 2mn^2 - \frac{2}{3}n^3
$$

Forming $\mathbf{Q}_1$ costs about the same again, and is skipped when only $\mathbf{R}$ and $\mathbf{Q}_1'\mathbf{y}$ are needed.

*Rotations.* Each pair of entries costs 6 flops, and the count is $6\sum_k (m - k)(n - k) \approx 3mn^2 - n^3$, about one and a half times the reflector cost. Rotations win when most entries are already zero: an upper Hessenberg matrix (Section 12.4) needs only $n - 1$ rotations, about $3n^2$ flops in all.

| Method for $m \times n$, $m \ge n$ | Leading cost in flops |
| :--- | :--- |
| Normal equations: form $\mathbf{X}'\mathbf{X}$, then Cholesky | $mn^2 + \tfrac{1}{3}n^3$ |
| Householder QR | $2mn^2 - \tfrac{2}{3}n^3$ |
| Givens QR, dense | $3mn^2 - n^3$ |
| Modified Gram-Schmidt (Chapter 11) | $2mn^2$ |

For a tall matrix Householder costs about twice the normal equations and avoids squaring the sensitivity of the problem.

*Least squares.* Let $\mathbf{X}$ be $n \times p$ and $\mathbf{H} = \mathbf{H}_p \cdots \mathbf{H}_1$, so that $\mathbf{H}\mathbf{X} = \begin{bmatrix} \mathbf{R} \\ \mathbf{O} \end{bmatrix}$, and split $\mathbf{H}\mathbf{y} = (\mathbf{z}_1, \mathbf{z}_2)$ with $\mathbf{z}_1$ holding the first $p$ entries. Because $\mathbf{H}$ preserves lengths,

$$
\lVert\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\rVert^2 = \lVert\mathbf{H}\mathbf{y} - \mathbf{H}\mathbf{X}\boldsymbol{\beta}\rVert^2 = \lVert\mathbf{z}_1 - \mathbf{R}\boldsymbol{\beta}\rVert^2 + \lVert\mathbf{z}_2\rVert^2
$$

The second term does not depend on $\boldsymbol{\beta}$. With $\mathbf{R}$ invertible the minimum is at $\mathbf{R}\hat{\boldsymbol{\beta}} = \mathbf{z}_1$ (back substitution), which is the system of Chapter 11, and the smallest squared length of the residual is $\lVert\mathbf{z}_2\rVert^2$. Software applies the reflectors to $\mathbf{y}$ as it goes and never forms $\mathbf{Q}$.

---

## 12.4 Orthogonal Reduction to Hessenberg Form

Multiplying a square matrix by $\mathbf{H}$ on the left changes its eigenvalues. Eigenvalues (the scalars by which a matrix stretches some nonzero vector without turning it, defined in Chapter 15) survive only a similarity $\mathbf{S}^{-1}\mathbf{A}\mathbf{S}$ from Chapter 6. With an orthogonal $\mathbf{S} = \mathbf{Q}$ the inverse is $\mathbf{Q}'$, so $\mathbf{Q}'\mathbf{A}\mathbf{Q}$ is a similarity that keeps lengths. How much of $\mathbf{A}$ can it clear? Not everything below the diagonal: the diagonal of a triangular result would hold the eigenvalues, which are roots of a polynomial of degree $n$, and a classical theorem (taken from the literature) says no finite sequence of arithmetic and roots produces them in general. It can come close.

**Definition 12.9 (Upper Hessenberg and tridiagonal).** A square matrix $\mathbf{T}$ is *upper Hessenberg* when $t_{ij} = 0$ for $i > j + 1$: everything below the first subdiagonal is zero. It is *tridiagonal* when $t_{ij} = 0$ for $\lvert i - j\rvert > 1$.

**Theorem 12.10 (Orthogonal reduction to Hessenberg form).** Every $n \times n$ matrix $\mathbf{A}$ has an orthogonal $\mathbf{Q}$, a product of $n - 2$ reflectors, such that $\mathbf{T} = \mathbf{Q}'\mathbf{A}\mathbf{Q}$ is upper Hessenberg. If $\mathbf{A}$ is symmetric, $\mathbf{T}$ is symmetric and tridiagonal.

*Proof.* At step $k$ ($k = 1, \dots, n-2$), take the part of column $k$ in rows $k+1, \dots, n$ and pick a reflector $\mathbf{H}_k$ of Theorem 12.4 acting only on those rows, so that this part becomes a multiple of the first basis vector of the lower space. Replace $\mathbf{A}$ by $\mathbf{H}_k\mathbf{A}\mathbf{H}_k$. Multiplying on the left clears column $k$ below the subdiagonal and mixes only rows $k+1, \dots, n$, so earlier zeros stay zero. Multiplying on the right mixes only columns $k+1, \dots, n$, so columns $1, \dots, k$ are not touched. After step $n - 2$ the matrix is Hessenberg. Since $\mathbf{H}_k' = \mathbf{H}_k^{-1} = \mathbf{H}_k$, the final matrix is $\mathbf{Q}'\mathbf{A}\mathbf{Q}$ with $\mathbf{Q} = \mathbf{H}_1 \cdots \mathbf{H}_{n-2}$.

If $\mathbf{A} = \mathbf{A}'$, then $\mathbf{T}' = \mathbf{Q}'\mathbf{A}'\mathbf{Q} = \mathbf{T}$. A symmetric Hessenberg matrix has $t_{ij} = t_{ji} = 0$ when $i > j + 1$, so it is zero outside the three central diagonals. $\square$

**Example 12.11.** Let $\mathbf{A} = \begin{bmatrix} 2 & 3 & 4 \\ 3 & 1 & 2 \\ 4 & 2 & 3 \end{bmatrix}$. The part of column 1 below the diagonal is $(3, 4)'$, of length 5, and the reflector with $\mathbf{u} = (8, 4)'$ sends it to $(-5, 0)'$. It is $\tilde{\mathbf{H}} = \begin{bmatrix} -3/5 & -4/5 \\ -4/5 & 3/5 \end{bmatrix}$, so $\mathbf{H}_1 = \operatorname{diag}(1, \tilde{\mathbf{H}})$. The lower right block $\begin{bmatrix} 1 & 2 \\ 2 & 3 \end{bmatrix}$ becomes $\tilde{\mathbf{H}}\begin{bmatrix} 1 & 2 \\ 2 & 3 \end{bmatrix}\tilde{\mathbf{H}} = \begin{bmatrix} 21/5 & -2/5 \\ -2/5 & -1/5 \end{bmatrix}$ and the top row becomes $(2, -5, 0)$. So

$$
\mathbf{T} = \mathbf{H}_1\mathbf{A}\mathbf{H}_1 = \begin{bmatrix} 2 & -5 & 0 \\ -5 & \tfrac{21}{5} & -\tfrac{2}{5} \\ 0 & -\tfrac{2}{5} & -\tfrac{1}{5} \end{bmatrix}
$$

The trace is 6 for both matrices, as a similarity requires.

```python
def hessenberg(A):
    """Q, T with T = Q' A Q upper Hessenberg, by reflectors (Thm 12.10)."""
    n = A.shape[0]
    T, Q = A.astype(float).copy(), np.eye(n)
    for k in range(n - 2):
        x = T[k + 1:, k]
        if np.all(x[1:] == 0):
            continue
        u = house(x)
        beta = 2 / (u @ u)
        T[k + 1:, :] -= beta * np.outer(u, u @ T[k + 1:, :])
        T[:, k + 1:] -= beta * np.outer(T[:, k + 1:] @ u, u)
        Q[:, k + 1:] -= beta * np.outer(Q[:, k + 1:] @ u, u)
    return Q, T

A3 = np.array([[2.0, 3, 4], [3, 1, 2], [4, 2, 3]])
Q3, T3 = hessenberg(A3)
print(T3)
print(np.allclose(Q3.T @ A3 @ Q3, T3), np.allclose(Q3.T @ Q3, np.eye(3)))
```

**Why software does it first.** Eigenvalue algorithms repeat a QR step (factor, then multiply the factors in reverse order) until the matrix is nearly triangular. On a full $n \times n$ matrix each step costs a multiple of $n^3$ flops. On a Hessenberg matrix it needs only $n - 1$ rotations and costs a multiple of $n^2$, and on a tridiagonal matrix a multiple of $n$. The reduction costs about $\tfrac{10}{3}n^3$ flops once for a general matrix, and about $\tfrac{4}{3}n^3$ for a symmetric one, and then every later step is cheap. Because the reduction is an orthogonal similarity, nothing about the eigenvalues is lost. What Chapter 16 takes from this chapter is Theorem 12.10 for symmetric matrices: every symmetric matrix is orthogonally similar to a tridiagonal one, found in finitely many steps.

---

## 12.5 Orthogonal Reduction to Bidiagonal Form

For rectangular matrices, orthogonal matrices may act on both sides, and the aim is a matrix with two nonzero diagonals.

**Definition 12.12 (Upper bidiagonal).** An $n \times n$ matrix $\mathbf{B}$ is *upper bidiagonal* when $b_{ij} \ne 0$ only for $j = i$ or $j = i + 1$: it has a diagonal and the diagonal just above it.

**Theorem 12.13 (Orthogonal reduction to bidiagonal form).** Let $\mathbf{A}$ be $m \times n$ with $m \ge n$. There are orthogonal matrices $\mathbf{W}$ ($m \times m$) and $\mathbf{Z}$ ($n \times n$), products of reflectors, such that

$$
\mathbf{W}'\mathbf{A}\mathbf{Z} = \begin{bmatrix} \mathbf{B} \\ \mathbf{O} \end{bmatrix}
$$

with $\mathbf{B}$ upper bidiagonal. Moreover $\mathbf{B}'\mathbf{B} = \mathbf{Z}'(\mathbf{A}'\mathbf{A})\mathbf{Z}$.

*Proof.* The letters $\mathbf{W}$ and $\mathbf{Z}$ are used only in this chapter. For $k = 1, \dots, n$, do two things. First, apply a reflector on rows $k, \dots, m$ that clears column $k$ below the diagonal. Second, if $k \le n - 2$, apply a reflector from the right on columns $k+1, \dots, n$ that turns the part of row $k$ in those columns into a multiple of $\mathbf{e}_1$, which clears row $k$ right of the superdiagonal. The left reflector mixes only rows $k, \dots, m$, which already hold zeros in columns $1, \dots, k-1$. The right reflector mixes only columns $k+1, \dots, n$, so it leaves column $k$ alone, and rows $1, \dots, k-1$ already hold zeros in those columns. After step $n$ the matrix has the stated form, and $\mathbf{W}$ and $\mathbf{Z}$ are the products of the left and right reflectors. For the last claim, $\mathbf{B}'\mathbf{B} = \begin{bmatrix} \mathbf{B} \\ \mathbf{O} \end{bmatrix}'\begin{bmatrix} \mathbf{B} \\ \mathbf{O} \end{bmatrix} = \mathbf{Z}'\mathbf{A}'\mathbf{W}\mathbf{W}'\mathbf{A}\mathbf{Z} = \mathbf{Z}'\mathbf{A}'\mathbf{A}\mathbf{Z}$. $\square$

The right reflectors do as much work as the left ones, so the cost is about twice that of Householder QR: roughly $4mn^2 - \tfrac{4}{3}n^3$ flops.

**Why software does it first.** The singular values of $\mathbf{A}$ (Chapter 18) are the square roots of the eigenvalues of $\mathbf{A}'\mathbf{A}$. By the last statement of the theorem, $\mathbf{B}'\mathbf{B}$ is similar to $\mathbf{A}'\mathbf{A}$ through the orthogonal matrix $\mathbf{Z}$, so $\mathbf{B}$ has the same singular values as $\mathbf{A}$. The matrix $\mathbf{B}'\mathbf{B}$ is tridiagonal (Exercise 12.16), so bidiagonalizing $\mathbf{A}$ tridiagonalizes $\mathbf{A}'\mathbf{A}$ without forming that product, which would square the sensitivity of the problem. What Chapter 18 takes from here is that software computes the SVD in two stages: reduce $\mathbf{A}$ to $\mathbf{B}$ as here, then iterate on the sparse $\mathbf{B}$.

For principal components, the sample covariance matrix of a centered data matrix $\mathbf{X}$ is $\hat{\boldsymbol{\Sigma}} = \mathbf{X}'\mathbf{X}/(n-1)$, and its eigenvalues are the squared singular values of $\mathbf{X}$ divided by $n - 1$. Routines bidiagonalize $\mathbf{X}$ itself and never form $\hat{\boldsymbol{\Sigma}}$.

```python
def bidiagonalize(A):
    """B = W' A Z, upper bidiagonal in its first n rows (Thm 12.13)."""
    m, n = A.shape
    B = A.astype(float).copy()
    for k in range(n):
        u = house(B[k:, k])
        B[k:, k:] = reflect(u, B[k:, k:])
        if k < n - 2:
            v = house(B[k, k + 1:])
            B[k:, k + 1:] = reflect(v, B[k:, k + 1:].T).T
    return B

rng = np.random.default_rng(12)
A = rng.normal(size=(6, 4))
B = bidiagonalize(A)
mask = np.triu(np.ones((4, 4))) - np.triu(np.ones((4, 4)), 2)
print(np.allclose(B[:4], B[:4] * mask), np.allclose(B[4:], 0))
print(np.linalg.svd(A, compute_uv=False))
print(np.linalg.svd(B[:4], compute_uv=False))
```

Here `np.linalg.svd` computes the singular values, which Chapter 18 defines. The two lists agree.

---

## 12.6 Where to Read More on Statistical Linear Models

This book develops the linear algebra under linear models and not the statistics: sampling distributions of estimators, tests and confidence regions, designs and analysis of variance, generalized linear models, and correlated errors. Those need more probability than Chapter 23 introduces and fill books of their own. Four kinds of sources are worth knowing. Graduate texts on the theory of the linear model prove the results on which parameter combinations can be uniquely estimated (estimability, Chapter 13), why least squares has minimum variance (best linear unbiased estimation, Chapter 23), and distributions that rest on projections, generalized inverses, and quadratic forms. Matrix algebra handbooks for statisticians collect identities, and are best used for lookup. Applied regression texts show the same fits with data, diagnostics, and modeling judgment. Numerical linear algebra texts, and the documentation of the libraries behind `NumPy`, treat this chapter's algorithms with a rounding-error analysis that we only sketched. Appendix D lists next steps by topic.

---

## 12.7 Python Lab: A Householder QR in Thirty Lines

The routine below is Theorem 12.8 as code. It accumulates $\mathbf{Q}$ as it goes, counts flops, and reuses `house` from Section 12.1.

```python
def householder_qr(A):
    """Full QR: Q (m x m), R (m x n), flop count of the reflections."""
    m, n = A.shape
    R, Q, flops = A.astype(float).copy(), np.eye(m), 0
    for k in range(min(n, m - 1)):
        x = R[k:, k]
        if np.all(x[1:] == 0):
            continue                      # nothing to clear: H_k = I
        u = house(x)
        beta = 2 / (u @ u)
        R[k:, k:] -= beta * np.outer(u, u @ R[k:, k:])
        R[k + 1:, k] = 0.0                # exact zeros, as the theorem says
        Q[:, k:] -= beta * np.outer(Q[:, k:] @ u, u)
        flops += 4 * (m - k) * (n - k)
    return Q, R, flops

rng = np.random.default_rng(2024)
A = rng.normal(size=(8, 4))
Q, R, flops = householder_qr(A)
Qn, Rn = np.linalg.qr(A)
print(np.allclose(Q @ R, A), np.allclose(Q.T @ Q, np.eye(8)))
print(np.allclose(Q[:, :4], Qn), np.allclose(R[:4], Rn))
print(np.abs(R[:4] - Rn).max(), np.allclose(np.tril(R, -1), 0))
```

The checks say that $\mathbf{Q}\mathbf{R} = \mathbf{A}$, that $\mathbf{Q}$ is orthogonal, and that the thin factors match `np.linalg.qr`, signs included, because the library makes the same sign choice as Theorem 12.4. Next, the counted flops against the formula of Section 12.3.1.

```python
m, n = 200, 50
big = rng.normal(size=(m, n))
_, _, flops = householder_qr(big)
print(flops, round(2 * m * n**2 - 2 * n**3 / 3))
```

The exact count (936,700) is a little larger than the leading-order formula (916,667), which drops terms of order $mn$ and $n^2$.

Now the regression thread, with simulated data: an intercept of 2, slopes 1.5 and $-0.5$ on two predictors, and errors of standard deviation 0.5. Following Section 12.3.1, we reflect $\mathbf{y}$ and solve the triangular system.

```python
n, p = 100, 3
X = np.column_stack([np.ones(n), rng.normal(size=(n, 2))])
beta_true = np.array([2.0, 1.5, -0.5])
y = X @ beta_true + 0.5 * rng.normal(size=n)

Q, R, _ = householder_qr(X)
z = Q.T @ y                               # H y, first p entries are z_1
beta_hat = np.linalg.solve(R[:p], z[:p])  # R beta = z_1 (back substitution)
beta_ls = np.linalg.lstsq(X, y, rcond=None)[0]
rss = np.sum(z[p:] ** 2)                  # ||z_2||^2
print(beta_hat, np.allclose(beta_hat, beta_ls))
print(rss, np.sum((y - X @ beta_hat) ** 2))
```

The squared length of the last $n - p$ entries of $\mathbf{H}\mathbf{y}$ is the residual sum of squares, as derived. Finally, the figure.

```python
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GRAY = "#1f77b4", "#d95f02", "#666666"
os.makedirs("figures/ch12", exist_ok=True)
x = np.array([3.0, 4.0])
u = house(x)
hx = x - 2 * (u @ x) / (u @ u) * u
d = np.array([-u[1], u[0]]) / np.linalg.norm(u)      # direction of mirror

def arrow(ax, tip, color, lw=2, tail=(0, 0)):
    ax.annotate("", xy=tip, xytext=tail,
                arrowprops=dict(arrowstyle="->", color=color, lw=lw))

fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
for ax in axes:
    ax.axhline(0, color="#cccccc", lw=0.8)
    ax.axvline(0, color="#cccccc", lw=0.8)
    ax.set(aspect="equal", xlim=(-7, 7), ylim=(-3, 7),
           xlabel="first coordinate", ylabel="second coordinate")
    arrow(ax, x, BLUE)
    ax.text(3.2, 4.2, "x = (3, 4)", color=BLUE)
a0, a1 = axes
a0.plot(6 * d[0] * np.array([-1, 1]), 6 * d[1] * np.array([-1, 1]),
        color=GRAY, lw=2, label="mirror")
a0.plot([x[0], hx[0]], [x[1], hx[1]], "--", color=GRAY, lw=1)
arrow(a0, hx, ORANGE)
arrow(a0, u / 2, GRAY, 1.5)
a0.text(4.2, 2.1, "u/2", color=GRAY)
a0.text(-6.8, -0.9, "Hx = (-5, 0)", color=ORANGE)
a0.legend(loc="lower left")
a0.set_title("Reflection across a mirror")
ang = np.linspace(0, np.arctan2(4, 3), 40)
a1.plot(5 * np.cos(ang), 5 * np.sin(ang), color=GRAY, lw=1.2)
arrow(a1, (5, 0), ORANGE)
a1.text(5.1, -0.8, "Gx = (5, 0)", color=ORANGE)
a1.set_title("Rotation onto the axis")
fig.tight_layout()
fig.savefig("figures/ch12/fig_12_1_reflect_rotate.png", dpi=150)
```

---

## Exercises

### Math Exercises

#### Warm-Up

**12.1.** Let $\mathbf{u} = (1, 1)'$. Compute $\mathbf{H}_{\mathbf{u}}$, apply it to $(3, 1)'$, and verify that $\mathbf{H}_{\mathbf{u}}(1, -1)' = (1, -1)'$. Describe the mirror.

**12.2.** For $\mathbf{x} = (1, 2, 2)'$ find $\mathbf{u}$ from Theorem 12.4, write down $\mathbf{H}_{\mathbf{u}}$, and verify that $\mathbf{H}_{\mathbf{u}}\mathbf{x} = (-3, 0, 0)'$.

**12.3.** Find $c$ and $s$, and the matrix $\mathbf{G}_{12}$, that carry $(5, 12)'$ onto the first axis, and the same for $(0, 3)'$. In each case state the resulting vector.

**12.4.** For $n = 1000$ estimate the flops for $\mathbf{H}_{\mathbf{u}}\mathbf{x}$ (a) by multiplying by the explicit matrix and (b) by $\mathbf{x} - (2\mathbf{u}'\mathbf{x}/\mathbf{u}'\mathbf{u})\mathbf{u}$. What is the ratio?

**12.5.** True or false, with a reason or counterexample: (a) $\mathbf{H}_{c\mathbf{u}} = \mathbf{H}_{\mathbf{u}}$ for every $c \ne 0$; (b) the product of two reflectors is a reflector; (c) a Givens rotation is symmetric.

#### Core

**12.6.** Let $\mathbf{y} = \mathbf{H}_{\mathbf{u}}\mathbf{x}$. Show that $\mathbf{y} - \mathbf{x}$ is a multiple of $\mathbf{u}$ and that the midpoint $\tfrac{1}{2}(\mathbf{x} + \mathbf{y})$ is orthogonal to $\mathbf{u}$, so it lies in the mirror.

**12.7.** Let $x_1 > 0$ and $\mathbf{x} = (x_1, x_2, \dots, x_n)'$. Show that $x_1 - \lVert\mathbf{x}\rVert = -(x_2^2 + \cdots + x_n^2)/(x_1 + \lVert\mathbf{x}\rVert)$. What goes wrong in double precision when $\mathbf{x} = (1, 10^{-8})'$ and $\mathbf{u} = \mathbf{x} - \lVert\mathbf{x}\rVert\mathbf{e}_1$?

**12.8.** Find a Householder QR decomposition of $\mathbf{A} = \begin{bmatrix} 1 & 3 \\ 2 & 2 \\ 2 & 4 \end{bmatrix}$ by hand: $\mathbf{H}_1$, $\mathbf{H}_2$, $\mathbf{R}$, and $\mathbf{Q}_1$. Check that $\mathbf{R}'\mathbf{R} = \mathbf{A}'\mathbf{A}$. (In step 2, $\sigma = -1$.)

**12.9.** Triangularize $\mathbf{A} = \begin{bmatrix} 3 & 5 \\ 4 & 5 \end{bmatrix}$ by one Givens rotation. Give $c$, $s$, $\mathbf{R}$, $\mathbf{Q}$, and verify $\mathbf{Q}\mathbf{R} = \mathbf{A}$.

**12.10.** Let $\mathbf{A} = \mathbf{Q}_1\mathbf{R}$ with $\mathbf{Q}_1'\mathbf{Q}_1 = \mathbf{I}$ and $\mathbf{R}$ upper triangular and invertible, and let $\mathbf{D}$ be the diagonal matrix of the signs of the diagonal entries of $\mathbf{R}$. Show that $\mathbf{Q}_1\mathbf{D}$ has orthonormal columns, that $\mathbf{D}\mathbf{R}$ is upper triangular with positive diagonal, and that $\mathbf{A} = (\mathbf{Q}_1\mathbf{D})(\mathbf{D}\mathbf{R})$.

**12.11.** A regression has $n = 10{,}000$ observations and $p = 20$ predictors. Use the table of Section 12.3.1 to estimate the flops for the normal equations and for Householder QR (without forming $\mathbf{Q}$). What is the ratio?

**12.12.** Let $\mathbf{Q}$ be orthogonal. Show that $\mathbf{Q}'\mathbf{A}\mathbf{Q}$ has the same trace as $\mathbf{A}$ and the same sum of squares of all entries (use $\operatorname{tr}(\mathbf{A}'\mathbf{A})$). Check both for $\mathbf{A}$ and $\mathbf{T}$ of Example 12.11.

#### Stretch

**12.13.** In $\mathbb{R}^2$ let $\mathbf{u} = (-\sin\alpha, \cos\alpha)'$. Show that $\mathbf{H}_{\mathbf{u}} = \begin{bmatrix} \cos 2\alpha & \sin 2\alpha \\ \sin 2\alpha & -\cos 2\alpha \end{bmatrix}$ (the mirror is the line through the origin at angle $\alpha$). Then show that the product $\mathbf{H}_{\alpha}\mathbf{H}_{\beta}$ of two such reflectors, with angles $\alpha$ and $\beta$, is the counterclockwise rotation $\begin{bmatrix} \cos\varphi & -\sin\varphi \\ \sin\varphi & \cos\varphi \end{bmatrix}$ with $\varphi = 2(\alpha - \beta)$.

**12.14.** With $\mathbf{X}$ of full column rank and $\mathbf{H}$, $\mathbf{z}_1$, $\mathbf{z}_2$ as in Section 12.3.1, show that $\hat{\mathbf{y}} = \mathbf{H}'\begin{bmatrix} \mathbf{z}_1 \\ \mathbf{0} \end{bmatrix}$ and that the residual vector is $\mathbf{H}'\begin{bmatrix} \mathbf{0} \\ \mathbf{z}_2 \end{bmatrix}$. Deduce that the hat matrix of Chapter 10 equals $\mathbf{Q}_1\mathbf{Q}_1'$, where $\mathbf{Q}_1$ holds the first $p$ columns of $\mathbf{H}'$.

**12.15.** (Adding an observation) Let $\mathbf{X} = \mathbf{Q}_1\mathbf{R}$ be a thin QR decomposition ($n \times p$) and let a new row $\mathbf{x}_0'$ arrive. Show that $\begin{bmatrix} \mathbf{X} \\ \mathbf{x}_0' \end{bmatrix} = \begin{bmatrix} \mathbf{Q}_1 & \mathbf{0} \\ \mathbf{0}' & 1 \end{bmatrix}\begin{bmatrix} \mathbf{R} \\ \mathbf{x}_0' \end{bmatrix}$, and that $p$ Givens rotations (acting on row $k$ of $\mathbf{R}$ and the last row) restore an upper triangular matrix. Estimate the flops and compare with refactoring from scratch.

**12.16.** Let $\mathbf{B}$ be $n \times n$ upper bidiagonal. Show that $\mathbf{B}'\mathbf{B}$ is tridiagonal. Compute it for $\mathbf{B} = \begin{bmatrix} 2 & 1 & 0 \\ 0 & 3 & 1 \\ 0 & 0 & 4 \end{bmatrix}$.

### Coding Exercises

**12.C1.** Write a Givens QR with a double loop over columns $k$ and rows $i > k$, using `givens` and `rotate` of Section 12.2. Run it on a $7 \times 4$ matrix from `rng.normal` with seed 1. Print the number of rotations (compare with $\sum_k (m - k)$), whether $\mathbf{Q}\mathbf{R} = \mathbf{A}$, and the largest absolute difference between $\lvert\mathbf{R}\rvert$ and the Householder $\lvert\mathbf{R}\rvert$ of Section 12.7.

**12.C2.** Build the $30 \times 8$ matrix whose columns are the powers $t^0, t^1, \dots, t^7$ of 30 equally spaced points in $[0, 1]$. Compute QR with classical Gram-Schmidt (written from scratch), with `householder_qr`, and with `np.linalg.qr`. Print $\max\lvert\mathbf{Q}'\mathbf{Q} - \mathbf{I}\rvert$ for each, and say which can be trusted.

**12.C3.** Run `hessenberg` on a random $6 \times 6$ matrix (seed 3) and on a symmetric one $\mathbf{M} + \mathbf{M}'$. Check the zero patterns, that $\mathbf{Q}'\mathbf{A}\mathbf{Q} = \mathbf{T}$, and that `np.sort_complex(np.linalg.eigvals(.))` agrees for $\mathbf{A}$ and $\mathbf{T}$.

---

## What Comes Next

Chapter 13 returns to linear systems with no unique solution and builds generalized inverses, including the Moore-Penrose inverse. Reflectors and rotations come back in two roles: Chapter 16 tridiagonalizes a symmetric matrix as in Theorem 12.10 before computing its spectral decomposition, and Chapter 18 bidiagonalizes a rectangular matrix as in Theorem 12.13 before computing the singular value decomposition. Both state in words what they take from here.
