# Chapter 18: The Singular Value Decomposition

Every matrix, square or not, invertible or not, can be written as a rotation, then a stretch along the coordinate axes, then another rotation. This is the singular value decomposition, and it is the most informative factorization in the book. The eigenvalue decomposition of Chapter 15 needs a square matrix and can fail even then, but the singular value decomposition always exists. It reads off the rank, gives orthonormal bases for all four fundamental subspaces, builds the Moore-Penrose inverse of Chapter 13 in one line, and gives the best approximation of a matrix by a simpler one.

We build the decomposition from the eigendecomposition of $\mathbf{A}'\mathbf{A}$, relying on the spectral theorem of Chapter 16 (a symmetric matrix has an orthonormal basis of eigenvectors) and on the nonnegativity of the eigenvalues of $\mathbf{A}'\mathbf{A}$ (Chapter 17), which Section 18.2 reproves in one line. Two stories run through the chapter. In the compression thread, a 64 by 64 image is rebuilt from a few terms (Section 18.5). In the covariance and principal components thread of Chapter 0, we recover the two hidden abilities behind four simulated exam scores from the decomposition of the data (Section 18.6).

By the end you will be able to compute a small decomposition by hand, prove the Eckart-Young theorem on best low-rank approximation, run principal components from the data matrix, and explain why software never forms $\mathbf{A}'\mathbf{A}$.

> **Chapter at a Glance**
>
> - **The idea (§18.1):** A matrix sends the unit circle to an ellipse; the decomposition names its axes.
> - **Existence (§18.2):** $\mathbf{A} = \mathbf{U}\mathbf{D}\mathbf{V}'$ with orthogonal $\mathbf{U}$, $\mathbf{V}$ and singular values $\sigma_i$ on the diagonal of $\mathbf{D}$, built from $\mathbf{A}'\mathbf{A}$.
> - **Four subspaces (§18.3):** Columns of $\mathbf{U}$ and $\mathbf{V}$ are orthonormal bases of all four; the rank counts the nonzero $\sigma_i$.
> - **Pseudo-inverse (§18.4):** $\mathbf{A}^{+} = \mathbf{V}\mathbf{D}^{+}\mathbf{U}'$ is the Moore-Penrose inverse.
> - **Approximation (§18.5):** The truncation $\mathbf{A}_k$ is the closest rank-$k$ matrix (Eckart-Young), with image compression.
> - **Principal components (§18.6):** The SVD of the centered data gives the components directly.
> - **Computing (§18.7):** Bidiagonalize first; forming $\mathbf{A}'\mathbf{A}$ destroys small singular values.
> - **Lab (§18.8):** The two figures.

---

## 18.1 The Idea: Every Matrix Rotates, Stretches, and Rotates Again

Take $\mathbf{A} = \begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix}$ and apply it to every point on the unit circle. The image is an ellipse, drawn in the last panel of Figure 18.1. A linear map sends a circle to an ellipse (a segment or a point if the matrix is not invertible). An ellipse has a long axis and a short axis at right angles, so two questions arise. Which two perpendicular points of the circle land on the axes? And how long are the axes?

Call the two points $\mathbf{v}_1$ and $\mathbf{v}_2$, the unit vectors along the axes of the ellipse $\mathbf{u}_1$ and $\mathbf{u}_2$, and the semi-axis lengths $\sigma_1 \ge \sigma_2$. Then $\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$. Read in three steps, the map does this to a point $\mathbf{x}$: the matrix $\mathbf{V}'$ (with columns $\mathbf{v}_i$ in $\mathbf{V}$) turns $\mathbf{v}_1$ and $\mathbf{v}_2$ into the coordinate directions $\mathbf{e}_1$ and $\mathbf{e}_2$; the diagonal matrix $\mathbf{D} = \operatorname{diag}(\sigma_1, \sigma_2)$ stretches the two coordinate axes by $\sigma_1$ and $\sigma_2$; and the matrix $\mathbf{U}$ (columns $\mathbf{u}_i$) turns $\mathbf{e}_1$ and $\mathbf{e}_2$ onto the axes of the ellipse. Together,

$$
\mathbf{A}\mathbf{x} = \mathbf{U}\bigl(\mathbf{D}(\mathbf{V}'\mathbf{x})\bigr), \qquad \mathbf{A} = \mathbf{U}\mathbf{D}\mathbf{V}'
$$

The matrices $\mathbf{U}$ and $\mathbf{V}$ are orthogonal (Chapter 11): they move vectors rigidly, by a rotation or a reflection, and never change lengths or angles. All the stretching is in $\mathbf{D}$. Figure 18.1 shows the three steps for this matrix.

![Figure 18.1. The matrix $\mathbf{A} = \begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix}$ acting on the unit circle in three steps. The colors track points around the circle, and the arrows start as the right singular vectors $\mathbf{v}_1$ (solid) and $\mathbf{v}_2$ (dashed) and end on the axes of the ellipse, with lengths $\sigma_1$ and $\sigma_2$.](../figures/ch18/fig_18_1_rotate_stretch_rotate.png)

The numbers $\sigma_i$ are the *singular values*, the $\mathbf{v}_i$ the *right singular vectors*, and the $\mathbf{u}_i$ the *left singular vectors*. Section 18.2 proves that this form exists for every $m \times n$ matrix.

---

## 18.2 Definition and Existence, Built From $\mathbf{A}'\mathbf{A}$

If $\mathbf{A} = \mathbf{U}\mathbf{D}\mathbf{V}'$, then $\mathbf{A}'\mathbf{A} = \mathbf{V}\mathbf{D}'\mathbf{D}\mathbf{V}'$, so the $\mathbf{v}_i$ are eigenvectors of $\mathbf{A}'\mathbf{A}$ with eigenvalues $\sigma_i^2$. The matrix $\mathbf{A}'\mathbf{A}$ is symmetric, so the spectral theorem supplies such vectors. We turn this around and use it as the construction.

**Definition 18.1 (Singular value decomposition).** Let $\mathbf{A}$ be $m \times n$. A *singular value decomposition* of $\mathbf{A}$ is a factorization

$$
\mathbf{A} = \mathbf{U}\mathbf{D}\mathbf{V}'
$$

where $\mathbf{U}$ is an $m \times m$ orthogonal matrix, $\mathbf{V}$ is an $n \times n$ orthogonal matrix, and $\mathbf{D}$ is an $m \times n$ matrix whose only nonzero entries are $d_{ii} = \sigma_i$ for $i = 1, \dots, \min(m, n)$, with $\sigma_1 \ge \sigma_2 \ge \cdots \ge \sigma_{\min(m,n)} \ge 0$. The $\sigma_i$ are the *singular values*, and the columns of $\mathbf{U}$ and $\mathbf{V}$ are the *left* and *right singular vectors*.

Here $\mathbf{D}$ is called diagonal even though it is rectangular: $d_{ij} = 0$ when $i \ne j$.

**Theorem 18.2 (Existence).** Every real $m \times n$ matrix $\mathbf{A}$ has a singular value decomposition. Its singular values are the square roots of the $\min(m,n)$ largest eigenvalues of $\mathbf{A}'\mathbf{A}$, and the number $r$ of nonzero ones equals $\operatorname{rank}(\mathbf{A})$.

*Proof.* If $\mathbf{A} = \mathbf{O}$, take any orthogonal $\mathbf{U}$, $\mathbf{V}$ and $\mathbf{D} = \mathbf{O}$. Otherwise the argument has five steps.

*Step 1: eigenvectors.* The matrix $\mathbf{A}'\mathbf{A}$ is symmetric, so the spectral theorem gives an orthogonal $\mathbf{V} = [\mathbf{v}_1\ \cdots\ \mathbf{v}_n]$ with $\mathbf{A}'\mathbf{A}\mathbf{v}_j = \lambda_j\mathbf{v}_j$. Order the eigenvalues so that $\lambda_1 \ge \cdots \ge \lambda_n$.

*Step 2: nonnegative.* For each $j$, $\lambda_j = \lambda_j\mathbf{v}_j'\mathbf{v}_j = \mathbf{v}_j'\mathbf{A}'\mathbf{A}\mathbf{v}_j = \lVert\mathbf{A}\mathbf{v}_j\rVert^2 \ge 0$. Let $\sigma_j = \sqrt{\lambda_j}$, and let $r$ be the number of positive eigenvalues, so $\sigma_1 \ge \cdots \ge \sigma_r > 0 = \sigma_{r+1} = \cdots$ (if $n > r$). The same computation shows $\mathbf{A}\mathbf{v}_j = \mathbf{0}$ for $j > r$, since then $\lVert\mathbf{A}\mathbf{v}_j\rVert^2 = 0$.

*Step 3: left vectors.* For $i \le r$ put $\mathbf{u}_i = \mathbf{A}\mathbf{v}_i/\sigma_i$. These are orthonormal: for $i, j \le r$,

$$
\mathbf{u}_i'\mathbf{u}_j = \frac{\mathbf{v}_i'\mathbf{A}'\mathbf{A}\mathbf{v}_j}{\sigma_i\sigma_j} = \frac{\lambda_j\,\mathbf{v}_i'\mathbf{v}_j}{\sigma_i\sigma_j}
$$

which is $\lambda_i/\sigma_i^2 = 1$ when $i = j$ and $0$ when $i \ne j$.

*Step 4: complete.* Extend $\mathbf{u}_1, \dots, \mathbf{u}_r$ to an orthonormal basis $\mathbf{u}_1, \dots, \mathbf{u}_m$ of $\mathbb{R}^m$ (Gram-Schmidt on any extension to a basis, Chapter 11), and let $\mathbf{U} = [\mathbf{u}_1\ \cdots\ \mathbf{u}_m]$.

*Step 5: assemble.* Because $r = \operatorname{rank}(\mathbf{A}'\mathbf{A}) = \operatorname{rank}(\mathbf{A}) \le \min(m, n)$, every index $j \le r$ fits within both $m$ and $n$. Column $j$ of $\mathbf{A}\mathbf{V}$ is $\mathbf{A}\mathbf{v}_j$, which is $\sigma_j\mathbf{u}_j$ for $j \le r$ and $\mathbf{0}$ for $j > r$, and this is also column $j$ of $\mathbf{U}\mathbf{D}$. So $\mathbf{A}\mathbf{V} = \mathbf{U}\mathbf{D}$, and multiplying by $\mathbf{V}' = \mathbf{V}^{-1}$ on the right gives $\mathbf{A} = \mathbf{U}\mathbf{D}\mathbf{V}'$. Since $\mathbf{U}$ and $\mathbf{V}$ are invertible, $\operatorname{rank}(\mathbf{A}) = \operatorname{rank}(\mathbf{D}) = r$.

$\square$

The singular values are determined by $\mathbf{A}$, since the eigenvalues of $\mathbf{A}'\mathbf{A}$ are. The vectors are not: flipping the signs of $\mathbf{u}_i$ and $\mathbf{v}_i$ together gives another decomposition, and for distinct singular values signs are the only freedom.

Only the first $r$ columns of $\mathbf{U}$ and $\mathbf{V}$ meet nonzero singular values. With $\mathbf{U}_r$ and $\mathbf{V}_r$ the first $r$ columns of $\mathbf{U}$ and $\mathbf{V}$, and $\mathbf{D}_r = \operatorname{diag}(\sigma_1, \dots, \sigma_r)$ (names used in this chapter only),

$$
\mathbf{A} = \mathbf{U}_r\mathbf{D}_r\mathbf{V}_r' = \sigma_1\mathbf{u}_1\mathbf{v}_1' + \cdots + \sigma_r\mathbf{u}_r\mathbf{v}_r'
$$

This is the *compact* form: $\mathbf{A}$ as a sum of $r$ rank-one matrices, the biggest first.

**Example 18.3.** For $\mathbf{A} = \begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix}$ the Gram matrix is

$$
\mathbf{A}'\mathbf{A} = \begin{bmatrix} 3 & 4 \\ 0 & 5 \end{bmatrix}\begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix} = \begin{bmatrix} 25 & 20 \\ 20 & 25 \end{bmatrix}
$$

Its characteristic polynomial $(\lambda - 25)^2 - 400$ has roots $45$ and $5$, so $\sigma_1 = 3\sqrt{5}$ and $\sigma_2 = \sqrt{5}$, with eigenvectors $\mathbf{v}_1 = (1, 1)'/\sqrt{2}$ and $\mathbf{v}_2 = (1, -1)'/\sqrt{2}$. Then

$$
\mathbf{u}_1 = \frac{\mathbf{A}\mathbf{v}_1}{\sigma_1} = \frac{(3, 9)'/\sqrt{2}}{3\sqrt{5}} = \frac{1}{\sqrt{10}}\begin{bmatrix} 1 \\ 3 \end{bmatrix}, \qquad
\mathbf{u}_2 = \frac{\mathbf{A}\mathbf{v}_2}{\sigma_2} = \frac{(3, -1)'/\sqrt{2}}{\sqrt{5}} = \frac{1}{\sqrt{10}}\begin{bmatrix} 3 \\ -1 \end{bmatrix}
$$

and the two rank-one terms are

$$
\sigma_1\mathbf{u}_1\mathbf{v}_1' = \tfrac{3}{2}\begin{bmatrix} 1 & 1 \\ 3 & 3 \end{bmatrix}, \qquad
\sigma_2\mathbf{u}_2\mathbf{v}_2' = \tfrac{1}{2}\begin{bmatrix} 3 & -3 \\ -1 & 1 \end{bmatrix}
$$

whose sum is $\mathbf{A}$. In Figure 18.1 the long axis of the ellipse has length $3\sqrt{5} \approx 6.708$ along $\mathbf{u}_1$, and the short axis has length $\sqrt{5} \approx 2.236$.

The library routine returns the same factors up to the signs of matched pairs of columns. The code checks the example, then builds the compact decomposition from `eigh(A'A)` as in the proof and compares it with `np.linalg.svd` on a random matrix of rank 3.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)
sci = lambda x: np.array2string(x, formatter={"float": "{:.2e}".format})

A = np.array([[3.0, 0.0], [4.0, 5.0]])
U, s, Vt = np.linalg.svd(A)
print(s, 3 * np.sqrt(5), np.sqrt(5))
print(U * np.sqrt(10))
print(Vt.T * np.sqrt(2))
print(np.allclose(U @ np.diag(s) @ Vt, A))

def svd_from_gram(A, tol=1e-12):
    """Compact SVD from the eigendecomposition of A'A (Theorem 18.2)."""
    lam, V = np.linalg.eigh(A.T @ A)
    order = np.argsort(lam)[::-1]
    lam, V = lam[order], V[:, order]
    s = np.sqrt(np.clip(lam, 0, None))
    r = int(np.sum(s > tol * s[0]))
    Ur = A @ V[:, :r] / s[:r]
    return Ur, s[:r], V[:, :r]

rng = np.random.default_rng(18)
B = rng.normal(size=(6, 3)) @ rng.normal(size=(3, 4))    # 6 x 4, rank 3
Ur, sr, Vr = svd_from_gram(B)
print(sr, np.linalg.svd(B, compute_uv=False)[:3])
print(np.allclose(Ur * sr @ Vr.T, B), np.allclose(Ur.T @ Ur, np.eye(3)))
```

---

## 18.3 The SVD and the Four Fundamental Subspaces

The decomposition sorts every vector in $\mathbb{R}^n$ and $\mathbb{R}^m$ into the four fundamental subspaces of Chapter 7, with an orthonormal basis for each.

**Theorem 18.4 (Bases from the SVD).** Let $\mathbf{A} = \mathbf{U}\mathbf{D}\mathbf{V}'$ be a singular value decomposition with $r$ nonzero singular values. Then

| Subspace | Orthonormal basis | Dimension |
| :--- | :--- | :--- |
| $\mathcal{C}(\mathbf{A})$ | $\mathbf{u}_1, \dots, \mathbf{u}_r$ | $r$ |
| $\mathcal{N}(\mathbf{A}')$ | $\mathbf{u}_{r+1}, \dots, \mathbf{u}_m$ | $m - r$ |
| $\mathcal{C}(\mathbf{A}')$ | $\mathbf{v}_1, \dots, \mathbf{v}_r$ | $r$ |
| $\mathcal{N}(\mathbf{A})$ | $\mathbf{v}_{r+1}, \dots, \mathbf{v}_n$ | $n - r$ |

*Proof.* Every vector $\mathbf{x}$ has $\mathbf{V}'\mathbf{x} = (\mathbf{v}_1'\mathbf{x}, \dots, \mathbf{v}_n'\mathbf{x})'$, so

$$
\mathbf{A}\mathbf{x} = \sum_{i=1}^{r}\sigma_i(\mathbf{v}_i'\mathbf{x})\,\mathbf{u}_i
$$

This lies in $\operatorname{span}\{\mathbf{u}_1, \dots, \mathbf{u}_r\}$, so $\mathcal{C}(\mathbf{A})$ is contained in that span. Conversely $\mathbf{u}_i = \mathbf{A}(\mathbf{v}_i/\sigma_i)$ lies in $\mathcal{C}(\mathbf{A})$ for $i \le r$. So the two are equal, and the $\mathbf{u}_i$ are an orthonormal, hence independent, spanning set.

For the null space, $\mathbf{A}\mathbf{x} = \mathbf{0}$ holds exactly when every coefficient $\sigma_i(\mathbf{v}_i'\mathbf{x})$ with $i \le r$ is zero, because $\mathbf{u}_1, \dots, \mathbf{u}_r$ are independent. That says $\mathbf{x}$ is orthogonal to $\mathbf{v}_1, \dots, \mathbf{v}_r$. Since $\mathbf{x} = \sum_i (\mathbf{v}_i'\mathbf{x})\mathbf{v}_i$ for the orthonormal basis $\mathbf{v}_1, \dots, \mathbf{v}_n$, the vectors orthogonal to the first $r$ are exactly the combinations of $\mathbf{v}_{r+1}, \dots, \mathbf{v}_n$. So these span $\mathcal{N}(\mathbf{A})$.

The other two rows follow by applying the same argument to $\mathbf{A}' = \mathbf{V}\mathbf{D}'\mathbf{U}'$, a decomposition of $\mathbf{A}'$ with $\mathbf{U}$ and $\mathbf{V}$ exchanged.

$\square$

So $\mathbf{A}$ maps the row space onto the column space, sending $\mathbf{v}_i$ to $\sigma_i\mathbf{u}_i$, and collapses the null space to $\mathbf{0}$. The orthogonality of the fundamental theorem of Chapter 9 is visible: $\mathcal{C}(\mathbf{A}')$ and $\mathcal{N}(\mathbf{A})$ are spanned by different columns of one orthogonal matrix, and likewise for $\mathcal{C}(\mathbf{A})$ and $\mathcal{N}(\mathbf{A}')$.

**Example 18.5.** Let $\mathbf{A} = \begin{bmatrix} 1 & 1 \\ 1 & 1 \\ 0 & 0 \end{bmatrix}$. Then $\mathbf{A}'\mathbf{A} = \begin{bmatrix} 2 & 2 \\ 2 & 2 \end{bmatrix}$ has eigenvalues $4$ and $0$, so $\sigma_1 = 2$ and $r = 1$. The eigenvectors are $\mathbf{v}_1 = (1, 1)'/\sqrt{2}$ and $\mathbf{v}_2 = (1, -1)'/\sqrt{2}$, and $\mathbf{u}_1 = \mathbf{A}\mathbf{v}_1/2 = (1, 1, 0)'/\sqrt{2}$. Complete $\mathbf{U}$ with $\mathbf{u}_2 = (1, -1, 0)'/\sqrt{2}$ and $\mathbf{u}_3 = (0, 0, 1)'$. By Theorem 18.4, $\mathcal{C}(\mathbf{A}) = \operatorname{span}\{\mathbf{u}_1\}$, $\mathcal{N}(\mathbf{A}') = \operatorname{span}\{\mathbf{u}_2, \mathbf{u}_3\}$, $\mathcal{C}(\mathbf{A}') = \operatorname{span}\{\mathbf{v}_1\}$, and $\mathcal{N}(\mathbf{A}) = \operatorname{span}\{\mathbf{v}_2\}$, with dimensions $1, 2, 1, 1$.

In floating point, the rank is the count of singular values above a small tolerance, as in `np.linalg.matrix_rank` (Section 7.6). The code checks all four bases for the matrix `B` of Section 18.2.

```python
U, s, Vt = np.linalg.svd(B)           # full: U is 6 x 6, V is 4 x 4
V = Vt.T
r = int(np.sum(s > 1e-10 * s[0]))
print(r, np.linalg.matrix_rank(B), sci(s))
print(np.allclose(U[:, :r] @ (U[:, :r].T @ B), B))        # C(B)
print(np.allclose(B.T @ U[:, r:], 0), np.allclose(B @ V[:, r:], 0))
```

The first line prints $r = 3$ twice and a smallest singular value near $10^{-16}$, rounding error standing in for zero. All checks print `True`.

---

## 18.4 The SVD, the Pseudo-Inverse, and Least Squares

An invertible square matrix $\mathbf{A} = \mathbf{U}\mathbf{D}\mathbf{V}'$ has inverse $\mathbf{V}\mathbf{D}^{-1}\mathbf{U}'$: undo the last rotation, each stretch, then the first rotation. When some $\sigma_i$ are zero, those stretches cannot be undone. The fix is to invert the stretches that exist and leave the others at zero.

**Definition 18.6 (Pseudo-inverse from the SVD).** For $\mathbf{A} = \mathbf{U}\mathbf{D}\mathbf{V}'$ of size $m \times n$ with $r$ nonzero singular values, let $\mathbf{D}^{+}$ be the $n \times m$ matrix with entries $1/\sigma_i$ in positions $(i, i)$ for $i \le r$ and zeros elsewhere. Define

$$
\mathbf{A}^{+} = \mathbf{V}\mathbf{D}^{+}\mathbf{U}' = \sum_{i=1}^{r}\frac{1}{\sigma_i}\,\mathbf{v}_i\mathbf{u}_i'
$$

**Theorem 18.7 (Agreement with the Moore-Penrose inverse).** The matrix $\mathbf{V}\mathbf{D}^{+}\mathbf{U}'$ satisfies the four Penrose conditions of Chapter 13. By the uniqueness theorem of that chapter, it is the Moore-Penrose inverse $\mathbf{A}^{+}$, and it does not depend on which decomposition is used.

*Proof.* The products $\mathbf{D}\mathbf{D}^{+}$ ($m \times m$) and $\mathbf{D}^{+}\mathbf{D}$ ($n \times n$) both equal $\begin{bmatrix} \mathbf{I}_r & \mathbf{O} \\ \mathbf{O} & \mathbf{O} \end{bmatrix}$ in their sizes. They are symmetric, and $\mathbf{D}\mathbf{D}^{+}\mathbf{D} = \mathbf{D}$ and $\mathbf{D}^{+}\mathbf{D}\mathbf{D}^{+} = \mathbf{D}^{+}$. Using $\mathbf{U}'\mathbf{U} = \mathbf{I}$ and $\mathbf{V}'\mathbf{V} = \mathbf{I}$:

$$
\begin{aligned}
\mathbf{A}\mathbf{A}^{+}\mathbf{A} &= \mathbf{U}\mathbf{D}(\mathbf{V}'\mathbf{V})\mathbf{D}^{+}(\mathbf{U}'\mathbf{U})\mathbf{D}\mathbf{V}' = \mathbf{U}\mathbf{D}\mathbf{D}^{+}\mathbf{D}\mathbf{V}' = \mathbf{A} \\
\mathbf{A}^{+}\mathbf{A}\mathbf{A}^{+} &= \mathbf{V}\mathbf{D}^{+}\mathbf{D}\mathbf{D}^{+}\mathbf{U}' = \mathbf{A}^{+} \\
\mathbf{A}\mathbf{A}^{+} &= \mathbf{U}(\mathbf{D}\mathbf{D}^{+})\mathbf{U}', \qquad \mathbf{A}^{+}\mathbf{A} = \mathbf{V}(\mathbf{D}^{+}\mathbf{D})\mathbf{V}'
\end{aligned}
$$

The last two matrices are symmetric, since the middle factors are. So conditions 1 to 4 hold.

$\square$

The proof also shows $\mathbf{A}\mathbf{A}^{+} = \mathbf{U}_r\mathbf{U}_r'$ and $\mathbf{A}^{+}\mathbf{A} = \mathbf{V}_r\mathbf{V}_r'$, the orthogonal projectors (Chapter 9) onto $\mathcal{C}(\mathbf{A})$ and $\mathcal{C}(\mathbf{A}')$ by Theorem 18.4. For a design matrix $\mathbf{X}$, $\mathbf{X}\mathbf{X}^{+}$ is the hat matrix, whether or not $\mathbf{X}'\mathbf{X}$ is invertible. For the matrix of Example 18.5, $\mathbf{A}^{+} = \tfrac{1}{2}\mathbf{v}_1\mathbf{u}_1' = \tfrac{1}{4}\begin{bmatrix} 1 & 1 & 0 \\ 1 & 1 & 0 \end{bmatrix}$.

The SVD also shows why $\mathbf{A}^{+}\mathbf{b}$ solves the least squares problem of Chapter 10 in the best possible way.

**Theorem 18.8 (Minimum-norm least squares).** Among all vectors $\mathbf{x}$ that minimize $\lVert\mathbf{A}\mathbf{x} - \mathbf{b}\rVert$, the vector $\mathbf{A}^{+}\mathbf{b}$ has the smallest length, and it is the only one with that length.

*Proof.* Let $\mathbf{z} = \mathbf{V}'\mathbf{x}$ and $\mathbf{c} = \mathbf{U}'\mathbf{b}$. Orthogonal matrices preserve length, so

$$
\lVert\mathbf{A}\mathbf{x} - \mathbf{b}\rVert^2 = \lVert\mathbf{U}(\mathbf{D}\mathbf{z} - \mathbf{c})\rVert^2 = \lVert\mathbf{D}\mathbf{z} - \mathbf{c}\rVert^2 = \sum_{i=1}^{r}(\sigma_i z_i - c_i)^2 + \sum_{i=r+1}^{m}c_i^2
$$

The second sum does not depend on $\mathbf{x}$. The first is smallest, equal to zero, exactly when $z_i = c_i/\sigma_i$ for $i \le r$, and $z_{r+1}, \dots, z_n$ are free. Since $\lVert\mathbf{x}\rVert = \lVert\mathbf{z}\rVert$, the shortest choice sets the free entries to zero. This gives $\mathbf{z} = \mathbf{D}^{+}\mathbf{c}$, so $\mathbf{x} = \mathbf{V}\mathbf{D}^{+}\mathbf{U}'\mathbf{b} = \mathbf{A}^{+}\mathbf{b}$.

$\square$

This is the vector that `np.linalg.lstsq` returns for a rank-deficient design (Chapter 13). The statistics link is a warning. For a full-column-rank design matrix $\mathbf{X} = \mathbf{U}\mathbf{D}\mathbf{V}'$ we have $\mathbf{X}'\mathbf{X} = \mathbf{V}\mathbf{D}'\mathbf{D}\mathbf{V}'$, so

$$
(\mathbf{X}'\mathbf{X})^{-1} = \sum_{i=1}^{p}\frac{1}{\sigma_i^2}\,\mathbf{v}_i\mathbf{v}_i'
$$

The covariance matrix of the regression coefficients is a multiple of this matrix (Chapter 23), so a small $\sigma_p$ inflates the variance of $\mathbf{v}_p'\hat{\boldsymbol{\beta}}$ by $1/\sigma_p^2$: it flags a nearly redundant combination of predictors, and $\mathbf{v}_p$ says which.

The code forms $\mathbf{A}^{+}$ from the SVD with a rank tolerance, checks the Penrose conditions on `B`, and compares with `np.linalg.pinv` and `np.linalg.lstsq`.

```python
def pinv_svd(A, tol=1e-10):
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    r = int(np.sum(s > tol * s[0]))
    return (Vt[:r].T / s[:r]) @ U[:, :r].T

Bp = pinv_svd(B)
conds = [np.allclose(B @ Bp @ B, B), np.allclose(Bp @ B @ Bp, Bp),
         np.allclose((B @ Bp).T, B @ Bp), np.allclose((Bp @ B).T, Bp @ B)]
b = rng.normal(size=6)
print(conds, np.allclose(Bp, np.linalg.pinv(B)))
print(np.allclose(Bp @ b, np.linalg.lstsq(B, b, rcond=None)[0]))
```

All printed values are `True`.

---

## 18.5 Low-Rank Approximation and Data Compression, With the Eckart-Young Theorem

The compact form $\mathbf{A} = \sum_{i}\sigma_i\mathbf{u}_i\mathbf{v}_i'$ lists the rank-one pieces of $\mathbf{A}$ from largest to smallest. Keeping only the first $k$ gives a matrix of rank $k$.

**Definition 18.10 (Truncated SVD).** For $0 \le k \le r$, the matrix

$$
\mathbf{A}_k = \sum_{i=1}^{k}\sigma_i\mathbf{u}_i\mathbf{v}_i' = \mathbf{U}_k\mathbf{D}_k\mathbf{V}_k'
$$

keeps the $k$ largest singular values and their singular vectors ($\mathbf{A}_0 = \mathbf{O}$).

The matrix $\mathbf{A}_k$ has rank $k$ and stores $k(m + n + 1)$ numbers instead of $mn$: $k$ columns of length $m$, $k$ of length $n$, and $k$ singular values. To measure how close $\mathbf{A}_k$ is to $\mathbf{A}$ we need a size for a matrix. This chapter uses the *Frobenius norm* $\lVert\mathbf{A}\rVert_F$, the square root of the sum of the squares of all entries, which equals $\sqrt{\operatorname{tr}(\mathbf{A}'\mathbf{A})}$ (Chapter 21 treats matrix norms in general).

**Lemma 18.11 (Invariance).** If $\mathbf{Q}$ is orthogonal, then $\lVert\mathbf{Q}\mathbf{A}\rVert_F = \lVert\mathbf{A}\mathbf{Q}\rVert_F = \lVert\mathbf{A}\rVert_F$, and $\lVert\mathbf{A}\rVert_F^2 = \sigma_1^2 + \cdots + \sigma_r^2$.

*Proof.* By the cyclic property of the trace, $\operatorname{tr}\bigl((\mathbf{Q}\mathbf{A})'(\mathbf{Q}\mathbf{A})\bigr) = \operatorname{tr}(\mathbf{A}'\mathbf{A})$ and $\operatorname{tr}(\mathbf{Q}'\mathbf{A}'\mathbf{A}\mathbf{Q}) = \operatorname{tr}(\mathbf{A}'\mathbf{A}\mathbf{Q}\mathbf{Q}') = \operatorname{tr}(\mathbf{A}'\mathbf{A})$. Hence $\lVert\mathbf{A}\rVert_F = \lVert\mathbf{U}\mathbf{D}\mathbf{V}'\rVert_F = \lVert\mathbf{D}\rVert_F$, whose square is $\sum\sigma_i^2$.

$\square$

Since $\mathbf{A} - \mathbf{A}_k = \sum_{i>k}\sigma_i\mathbf{u}_i\mathbf{v}_i'$ is a decomposition with orthonormal vectors, the lemma gives the error of the truncation:

$$
\lVert\mathbf{A} - \mathbf{A}_k\rVert_F = \sqrt{\sigma_{k+1}^2 + \cdots + \sigma_r^2}
$$

The Eckart-Young theorem says that no rank-$k$ matrix does better.

**Theorem 18.12 (Eckart-Young).** Let $\mathbf{A}$ be $m \times n$ and $1 \le k \le \min(m, n)$. For every matrix $\mathbf{B}$ with $\operatorname{rank}(\mathbf{B}) \le k$,

$$
\lVert\mathbf{A} - \mathbf{B}\rVert_F \ge \lVert\mathbf{A} - \mathbf{A}_k\rVert_F
$$

*Proof.* Let $\sigma_i = 0$ for $r < i \le m$, so that $\sigma_1^2 \ge \cdots \ge \sigma_m^2$ are the eigenvalues of $\mathbf{A}\mathbf{A}' = \mathbf{U}\mathbf{D}\mathbf{D}'\mathbf{U}'$, with orthonormal eigenvectors $\mathbf{u}_1, \dots, \mathbf{u}_m$.

*Step 1: reduce to a projection.* The columns of $\mathbf{B}$ lie in a subspace $\mathcal{S}$ of dimension $k$ (enlarge $\mathcal{C}(\mathbf{B})$ if the rank is below $k$). Let $\mathbf{Q}$ be an $m \times k$ matrix whose columns are an orthonormal basis of $\mathcal{S}$, so $\mathbf{P}_{\mathcal{S}} = \mathbf{Q}\mathbf{Q}'$. The squared Frobenius norm is the sum of the squared column lengths, and the closest point of $\mathcal{S}$ to $\mathbf{a}_{\ast j}$ is its projection (Chapter 9), so

$$
\lVert\mathbf{A} - \mathbf{B}\rVert_F^2 = \sum_j\lVert\mathbf{a}_{\ast j} - \mathbf{b}_{\ast j}\rVert^2 \ge \sum_j\lVert\mathbf{a}_{\ast j} - \mathbf{P}_{\mathcal{S}}\mathbf{a}_{\ast j}\rVert^2 = \lVert\mathbf{A}\rVert_F^2 - \lVert\mathbf{Q}'\mathbf{A}\rVert_F^2
$$

The last equality is the Pythagorean identity for each column, and $\lVert\mathbf{P}_{\mathcal{S}}\mathbf{a}\rVert = \lVert\mathbf{Q}'\mathbf{a}\rVert$. We must therefore show $\lVert\mathbf{Q}'\mathbf{A}\rVert_F^2 \le \sigma_1^2 + \cdots + \sigma_k^2$.

*Step 2: a trace bound.* Expanding $\mathbf{A}\mathbf{A}' = \sum_i\sigma_i^2\mathbf{u}_i\mathbf{u}_i'$ gives $\lVert\mathbf{Q}'\mathbf{A}\rVert_F^2 = \operatorname{tr}(\mathbf{Q}'\mathbf{A}\mathbf{A}'\mathbf{Q}) = \sum_{i=1}^{m}\sigma_i^2\,w_i$ with $w_i = \lVert\mathbf{Q}'\mathbf{u}_i\rVert^2$. The weights satisfy $0 \le w_i \le 1$, since $w_i = \lVert\mathbf{P}_{\mathcal{S}}\mathbf{u}_i\rVert^2 \le \lVert\mathbf{u}_i\rVert^2 = 1$, and $\sum_i w_i = \sum_j\sum_i(\mathbf{u}_i'\mathbf{q}_j)^2 = \sum_j\lVert\mathbf{q}_j\rVert^2 = k$, because the $\mathbf{u}_i$ are an orthonormal basis and $\mathbf{q}_j$ is column $j$ of $\mathbf{Q}$. Compare with the target:

$$
\sum_{i=1}^{m}\sigma_i^2w_i - \sum_{i=1}^{k}\sigma_i^2 = \sum_{i\le k}\sigma_i^2(w_i - 1) + \sum_{i>k}\sigma_i^2w_i \le \sigma_k^2\Bigl[\sum_{i\le k}(w_i - 1) + \sum_{i>k}w_i\Bigr] = \sigma_k^2\,(k - k) = 0
$$

The inequality holds because $w_i - 1 \le 0$ and $\sigma_i^2 \ge \sigma_k^2$ for $i \le k$, while $w_i \ge 0$ and $\sigma_i^2 \le \sigma_k^2$ for $i > k$. Hence $\lVert\mathbf{A} - \mathbf{B}\rVert_F^2 \ge \lVert\mathbf{A}\rVert_F^2 - \sum_{i\le k}\sigma_i^2 = \sum_{i>k}\sigma_i^2$, which is $\lVert\mathbf{A} - \mathbf{A}_k\rVert_F^2$.

$\square$

So $\mathbf{A}_k$ is a best rank-$k$ approximation. When $\sigma_k = \sigma_{k+1}$ it need not be unique (Exercise 18.13). The same theorem holds for the largest-stretch (spectral) norm of Chapter 21, $\lVert\mathbf{M}\rVert_2 = \max_{\lVert\mathbf{x}\rVert=1}\lVert\mathbf{M}\mathbf{x}\rVert$, with error $\sigma_{k+1}$. To see why, let $\mathbf{B}$ have rank at most $k$, so $\dim\mathcal{N}(\mathbf{B}) \ge n - k$ by rank-nullity. Let $\mathcal{S} = \operatorname{span}\{\mathbf{v}_1, \dots, \mathbf{v}_{k+1}\}$, of dimension $k + 1$. Since $(n - k) + (k + 1) = n + 1 > n$, the subspaces $\mathcal{N}(\mathbf{B})$ and $\mathcal{S}$ share a unit vector $\mathbf{x} = \sum_{i=1}^{k+1} c_i\mathbf{v}_i$ with $\sum_{i=1}^{k+1} c_i^2 = 1$ and $\mathbf{B}\mathbf{x} = \mathbf{0}$. Then $\lVert(\mathbf{A} - \mathbf{B})\mathbf{x}\rVert^2 = \lVert\mathbf{A}\mathbf{x}\rVert^2 = \sum_{i=1}^{k+1}\sigma_i^2 c_i^2 \ge \sigma_{k+1}^2\sum_{i=1}^{k+1} c_i^2 = \sigma_{k+1}^2$, so $\lVert\mathbf{A} - \mathbf{B}\rVert_2 \ge \sigma_{k+1}$. Meanwhile, for any matrix $\mathbf{M}$ with singular values $\tilde{\sigma}_i$, $\lVert\mathbf{M}\mathbf{x}\rVert^2 = \sum_i \tilde{\sigma}_i^2 (\tilde{\mathbf{v}}_i'\mathbf{x})^2 \le \tilde{\sigma}_1^2 \lVert\mathbf{x}\rVert^2$ (attained at $\tilde{\mathbf{v}}_1$), so $\lVert\mathbf{M}\rVert_2 = \tilde{\sigma}_1$ (Exercise 18.9), and applying this to $\mathbf{A} - \mathbf{A}_k$ gives $\lVert\mathbf{A} - \mathbf{A}_k\rVert_2 = \sigma_{k+1}$. For the matrix of Example 18.3, $\mathbf{A} - \mathbf{A}_1 = \tfrac{1}{2}\begin{bmatrix} 3 & -3 \\ -1 & 1 \end{bmatrix}$, whose squared entries sum to $\tfrac{1}{4}(9 + 9 + 1 + 1) = 5 = \sigma_2^2$, as the formula says.

### 18.5.1 Compressing an Image

A grayscale image is a matrix of brightness values, so a low-rank approximation is a compression. We build a synthetic $64 \times 64$ image from a radial gradient (brightness grows with distance from the center), a checkerboard of $8 \times 8$ blocks, and a little seeded noise standing in for photographic grain.

```python
side = 64
i, j = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
radial = np.hypot(i - 31.5, j - 31.5) / 45.0
checker = ((i // 8 + j // 8) % 2).astype(float)
rng = np.random.default_rng(18)
img = 0.6 * radial + 0.3 * checker + 0.03 * rng.normal(size=(side, side))

U, s, Vt = np.linalg.svd(img)

def rank_k(U, s, Vt, k):
    return (U[:, :k] * s[:k]) @ Vt[:k]

print(sci(s[:6]), sci(s[6:9]))
print("k  stored  fraction  error  formula")
for k in [1, 2, 3, 5, 8, 16]:
    stored = k * (side + side + 1)
    err = np.linalg.norm(img - rank_k(U, s, Vt, k)) / np.linalg.norm(img)
    pred = np.sqrt(np.sum(s[k:]**2) / np.sum(s**2))
    print(k, stored, f"{stored / img.size:.3f}", f"{err:.4f}", f"{pred:.4f}")
```

The first three singular values are about $31.4$, $9.6$, and $2.3$, and from the fourth on they drop to about $0.4$, the level of the noise. The "error" column is the relative Frobenius error $\lVert\mathbf{A} - \mathbf{A}_k\rVert_F/\lVert\mathbf{A}\rVert_F$, and "formula" is the same quantity from the tail of the singular values, as predicted after Lemma 18.11. The two agree to four digits. Rank 1 stores 129 numbers (3.1% of 4096) with error $30.6\%$; rank 3 stores 387 (9.4%) with error $5.65\%$; rank 8 stores 1032 (25.2%) with error $4.81\%$.

After the third term the error shrinks slowly, because what remains is noise spread over all the other directions. Figure 18.2 shows the images.

![Figure 18.2. The synthetic image and its rank-$k$ rebuilds for $k = 1$, $3$, and $8$, with the singular values on a logarithmic scale. Rank 1 keeps only the dominant pattern. By rank 3 the gradient and checkerboard are recovered, and the singular values beyond the third are a flat noise floor.](../figures/ch18/fig_18_2_compression.png)

---

## 18.6 Principal Components Through the SVD

Chapter 0 simulated four exam scores for 200 students from two hidden abilities, a quantitative one behind math and physics and a verbal one behind reading and writing. The principal components are the eigenvectors of the sample covariance matrix $\hat{\boldsymbol{\Sigma}}$ of Chapter 10. The SVD gives the same components from the data matrix directly.

Let $\mathbf{X}$ be the $n \times p$ data matrix and $\mathbf{X}_c = \mathbf{C}_n\mathbf{X}$ the matrix with each column centered (a name used in this chapter only). Then $\hat{\boldsymbol{\Sigma}} = \mathbf{X}_c'\mathbf{X}_c/(n - 1)$, because $\mathbf{C}_n$ is symmetric and idempotent.

**Theorem 18.14 (Principal components from the SVD).** Let $\mathbf{X}_c = \mathbf{U}\mathbf{D}\mathbf{V}'$ be a singular value decomposition. Then the columns of $\mathbf{V}$ are orthonormal eigenvectors of $\hat{\boldsymbol{\Sigma}}$ with eigenvalues $\sigma_i^2/(n-1)$. The *principal component scores* $\mathbf{X}_c\mathbf{V} = \mathbf{U}\mathbf{D}$ have columns $\sigma_i\mathbf{u}_i$ that are uncorrelated, and column $i$ has sample variance $\sigma_i^2/(n-1)$.

*Proof.* Substituting, $\hat{\boldsymbol{\Sigma}} = \mathbf{V}\mathbf{D}'\mathbf{U}'\mathbf{U}\mathbf{D}\mathbf{V}'/(n-1) = \mathbf{V}\,[\mathbf{D}'\mathbf{D}/(n-1)]\,\mathbf{V}'$, which is a spectral decomposition with eigenvalues $\sigma_i^2/(n-1)$ down the diagonal. The scores satisfy $\mathbf{X}_c\mathbf{V} = \mathbf{U}\mathbf{D}\mathbf{V}'\mathbf{V} = \mathbf{U}\mathbf{D}$. Their columns have mean zero, and their sample covariance matrix is $(\mathbf{U}\mathbf{D})'(\mathbf{U}\mathbf{D})/(n-1) = \mathbf{D}'\mathbf{D}/(n-1)$, which is diagonal.

$\square$

The first component $\mathbf{v}_1$ is the unit direction of largest score variance (the Rayleigh quotient argument of Chapter 17), and Theorem 18.12 adds a second description: $\mathbf{U}_k\mathbf{D}_k\mathbf{V}_k'$ is the closest rank-$k$ matrix to the centered data. The components are the best $k$-dimensional summary of the data in the least squares sense.

We regenerate the table of Section 0.2.2 with exactly its code and seed, and run both routes. Directions are determined up to sign, so we fix each sign so that the entries of a direction sum to a positive number.

```python
rng = np.random.default_rng(2024)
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

Xc = scores - scores.mean(axis=0)               # centered data, 200 x 4
cov = Xc.T @ Xc / (n - 1)
print(np.allclose(cov, np.cov(scores, rowvar=False)))

vals, vecs = np.linalg.eigh(cov)                # route 1: covariance matrix
vals, vecs = vals[::-1], vecs[:, ::-1]
vecs = vecs * np.sign(vecs.sum(axis=0))

Ux, sx, Vtx = np.linalg.svd(Xc, full_matrices=False)  # route 2: data SVD
sign = np.sign(Vtx.T.sum(axis=0))
V = Vtx.T * sign
print(vals, sx**2 / (n - 1))
print(np.allclose(vals, sx**2 / (n - 1)), np.allclose(vecs, V))
print(V[:, :2])
print(vals[:2].sum() / vals.sum())

pcs = Xc @ V                                    # principal component scores
print(np.allclose(pcs, Ux * sx * sign))
print(np.allclose(np.cov(pcs, rowvar=False), np.diag(vals)))
```

Both routes give the eigenvalues $152.0$, $76.0$, $25.7$, and $19.8$, as in Chapter 0, and the same directions. The first two components carry $83.4\%$ of the variance. The first direction is about $(0.74, 0.67, -0.04, -0.04)'$, weighted on math and physics, and the second is about $(0.02, 0.06, 0.74, 0.67)'$, weighted on reading and writing. The component scores are uncorrelated, with variances equal to the eigenvalues.

Do the components recover the hidden abilities `quant` and `verbal`? We correlate each component score with each ability, and compare with the best any linear combination of the four scores can do, found by regressing each ability on the scores.

```python
corr = np.corrcoef(np.column_stack([pcs[:, :2], quant, verbal]),
                   rowvar=False)
print(corr[2:, :2])                  # rows: quant, verbal; columns: PC1, PC2
for truth in (quant, verbal):
    coef = np.linalg.lstsq(Xc, truth - truth.mean(), rcond=None)[0]
    print(np.corrcoef(Xc @ coef, truth)[0, 1])
```

The first component correlates $0.92$ with the quantitative ability and $-0.09$ with the verbal one. The second correlates $0.87$ with the verbal ability and $0.03$ with the quantitative one. The regression ceilings are $0.93$ and $0.89$. No method recovers an ability perfectly, because each score carries its own noise, and the first two components, found without knowing the abilities, come close to the best possible.

---

## 18.7 Computing the SVD

The proof of Theorem 18.2 suggests an algorithm: form $\mathbf{A}'\mathbf{A}$, find its eigenvectors, and read off the rest. It is a bad idea in general, for an arithmetic reason. The entries of $\mathbf{A}'\mathbf{A}$ carry rounding errors of order $10^{-16}$ times their size, which moves each eigenvalue by about $10^{-16}\sigma_1^2$. A singular value $\sigma_i = \sqrt{\lambda_i}$ then has an error of order $10^{-16}\sigma_1^2/\sigma_i$, which is large when $\sigma_i$ is small. In other words, forming $\mathbf{A}'\mathbf{A}$ squares the ratio of the largest to the smallest singular value (the condition number of Chapter 21), and a singular value below about $10^{-8}\sigma_1$ can vanish. Here is an example.

For a small $\delta$, let $\mathbf{L}$ be the $4 \times 3$ matrix with a row of ones on top and $\delta\,\mathbf{I}_3$ below. Then $\mathbf{L}'\mathbf{L} = \delta^2\mathbf{I}_3 + \mathbf{1}\mathbf{1}'$ has eigenvalues $3 + \delta^2$, $\delta^2$, and $\delta^2$, so the singular values of $\mathbf{L}$ are $\sqrt{3 + \delta^2}$, $\delta$, and $\delta$. Take $\delta = 10^{-8}$.

```python
delta = 1e-8
L = np.vstack([np.ones(3), delta * np.eye(3)])
gram = L.T @ L
print(np.array_equal(gram, np.ones((3, 3))))
print(sci(np.linalg.svd(L, compute_uv=False)))
lam = np.linalg.eigvalsh(gram)[::-1]
print(sci(np.sqrt(np.clip(lam, 0, None))))
```

In double precision $1 + 10^{-16}$ rounds to exactly 1, so the computed Gram matrix is the matrix of all ones and the information about $\delta$ is gone. The singular values from `svd(L)` are $1.73$, $10^{-8}$, and $10^{-8}$, correct to full precision. The Gram route returns $1.73$ and two zeros: it reports rank 1 for a matrix of rank 3.

Library routines avoid $\mathbf{A}'\mathbf{A}$. The standard method, named for Golub and Kahan, has two stages. The first is the bidiagonal reduction of Chapter 12: orthogonal Householder reflectors, applied on the left and the right, turn $\mathbf{A}$ into an upper bidiagonal matrix $\mathbf{B}$ with $\mathbf{W}'\mathbf{A}\mathbf{Z} = \mathbf{B}$ for orthogonal $\mathbf{W}$ and $\mathbf{Z}$. Orthogonal factors preserve singular values (Exercise 18.8), so $\mathbf{B}$ has the singular values of $\mathbf{A}$, and no square is formed. The second stage is a QR-type iteration that works on $\mathbf{B}$ in such a way that it has the effect of working on the tridiagonal matrix $\mathbf{B}'\mathbf{B}$ without forming it. It drives the superdiagonal to zero, the remaining diagonal holds the singular values, and accumulating the orthogonal steps gives $\mathbf{U}$ and $\mathbf{V}$. The cost is of order $mn^2$ for $m \ge n$. We do not implement the second stage, which needs careful rules for shifts and convergence.

---

## 18.8 Python Lab: Compressing an Image, and PCA With Known Truth

The experiments of this chapter sit in the sections above. This lab draws the two figures, reusing `img`, `U`, `s`, and `Vt` from Section 18.5.

```python
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figures/ch18", exist_ok=True)
blue, orange, gray = "#0072B2", "#E69F00", "#555555"

# Figure 18.1: rotate, stretch, rotate
A = np.array([[3.0, 0.0], [4.0, 5.0]])
U2, s2, Vt2 = np.linalg.svd(A)
t = np.linspace(0, 2 * np.pi, 200)
circle = np.vstack([np.cos(t), np.sin(t)])
maps = [np.eye(2), Vt2, np.diag(s2) @ Vt2, A]
titles = ["unit circle", "after V'", "after D V'", "after U D V'"]
fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
for ax, M, title in zip(axes, maps, titles):
    pts = M @ circle
    ax.scatter(pts[0], pts[1], c=t, cmap="viridis", s=6)
    for col, style, v in [(blue, "-", Vt2[0]), (orange, "--", Vt2[1])]:
        ax.annotate("", xy=M @ v, xytext=(0, 0), arrowprops=dict(
            arrowstyle="->", color=col, lw=2, linestyle=style))
    lim = 1.5 if title in titles[:2] else 7.5
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), title=title)
    ax.set_aspect("equal")
fig.tight_layout()
fig.savefig("figures/ch18/fig_18_1_rotate_stretch_rotate.png", dpi=130)
plt.close(fig)

# Figure 18.2: image and rank-k rebuilds, plus the singular values
fig = plt.figure(figsize=(10, 6.6))
panels = [("original", img)] + [
    (f"rank {k}", rank_k(U, s, Vt, k)) for k in (1, 3, 8)]
for idx, (title, M) in enumerate(panels, start=1):
    ax = fig.add_subplot(2, 3, idx)
    ax.imshow(M, cmap="gray", vmin=img.min(), vmax=img.max())
    ax.set_title(title)
    ax.axis("off")
ax = fig.add_subplot(2, 3, (5, 6))
ax.semilogy(np.arange(1, side + 1), s, "o-", color=blue, ms=3)
ax.set(xlabel="index $i$", ylabel="singular value", title="singular values")
fig.tight_layout()
fig.savefig("figures/ch18/fig_18_2_compression.png", dpi=130)
plt.close(fig)
print(sorted(os.listdir("figures/ch18")))
```

---

## Exercises

### Math Exercises

#### Warm-Up

**18.1.** Find the singular values of $\begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}$ from the eigenvalues of $\mathbf{A}'\mathbf{A}$. Check that their product is $\lvert\det\mathbf{A}\rvert$.

**18.2.** For the $3 \times 1$ matrix $\mathbf{a} = (1, 2, 2)'$, find a singular value decomposition (the matrix $\mathbf{V}$ is $1 \times 1$), and compute $\mathbf{a}^{+}$.

**18.3.** For $\mathbf{A} = \begin{bmatrix} 2 & 4 \\ 1 & 2 \end{bmatrix}$, find the singular values, a compact SVD, orthonormal bases of the four fundamental subspaces, and $\mathbf{A}^{+}$.

**18.4.** A symmetric $3 \times 3$ matrix has eigenvalues $4$, $-3$, and $0$. What are its singular values, and how does a decomposition $\mathbf{U}\mathbf{D}\mathbf{V}'$ come from its spectral decomposition $\mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}'$? Why does the matrix of Exercise 18.1 show that singular values differ from absolute values of eigenvalues in general?

**18.5.** A $5 \times 4$ matrix has singular values $6$, $3$, $2$, and $0$. Find its rank, its Frobenius norm, the Frobenius errors of its best rank-1 and rank-2 approximations, and the fraction of $\lVert\mathbf{A}\rVert_F^2$ that $\mathbf{A}_1$ captures.

**18.6.** A $1000 \times 500$ matrix is stored through $\mathbf{U}_k$, $\mathbf{D}_k$, $\mathbf{V}_k$. For which $k$ is this fewer numbers than the $500{,}000$ entries of the full matrix?

#### Core

**18.7.** Show that $\mathbf{A}$ and $\mathbf{A}'$ have the same nonzero singular values, and that $\mathbf{A}'\mathbf{A}$ and $\mathbf{A}\mathbf{A}'$ have the same nonzero eigenvalues, with the same multiplicities.

**18.8.** Let $\mathbf{Q}_1$ and $\mathbf{Q}_2$ be orthogonal matrices of the right sizes. Show that $\mathbf{Q}_1\mathbf{A}\mathbf{Q}_2$ has the same singular values as $\mathbf{A}$.

**18.9.** For square invertible $\mathbf{A}$, show that $\lvert\det\mathbf{A}\rvert = \sigma_1\cdots\sigma_n$, that $\mathbf{A}^{-1}$ has singular values $1/\sigma_n \ge \cdots \ge 1/\sigma_1$, and that $\sigma_n\lVert\mathbf{x}\rVert \le \lVert\mathbf{A}\mathbf{x}\rVert \le \sigma_1\lVert\mathbf{x}\rVert$.

**18.10.** (Polar decomposition) Let $\mathbf{A}$ be $n \times n$ with SVD $\mathbf{U}\mathbf{D}\mathbf{V}'$. Show that $\mathbf{A} = \mathbf{Q}\mathbf{P}$ with $\mathbf{Q} = \mathbf{U}\mathbf{V}'$ orthogonal and $\mathbf{P} = \mathbf{V}\mathbf{D}\mathbf{V}'$ symmetric with nonnegative eigenvalues. What is $\mathbf{P}^2$? Find $\mathbf{Q}$ and $\mathbf{P}$ for $\mathbf{A} = \begin{bmatrix} 0 & 2 \\ -3 & 0 \end{bmatrix}$.

**18.11.** Show that $\mathbf{A}\mathbf{A}^{+} = \mathbf{U}_r\mathbf{U}_r'$ is the orthogonal projector onto $\mathcal{C}(\mathbf{A})$. For a design matrix $\mathbf{X}$ of rank $r$, deduce $\operatorname{tr}(\mathbf{X}\mathbf{X}^{+}) = r$ and $\lVert\hat{\mathbf{y}}\rVert^2 = \sum_{i\le r}(\mathbf{u}_i'\mathbf{y})^2$ for the fitted values $\hat{\mathbf{y}} = \mathbf{X}\mathbf{X}^{+}\mathbf{y}$.

**18.12.** Show that $\mathbf{A}^{+} = (\mathbf{A}'\mathbf{A})^{+}\mathbf{A}'$, and that this is $(\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'$ for full column rank.

#### Stretch

**18.13.** Show that the best rank-1 approximation of the $2 \times 2$ identity is not unique, by exhibiting a family of matrices $\mathbf{u}\mathbf{u}'$ with the minimum Frobenius error.

**18.14.** In the setting of Theorem 18.14, show that $\operatorname{tr}(\hat{\boldsymbol{\Sigma}}) = \sum\sigma_i^2/(n-1)$, and that the fraction of total variance left unexplained by the first $k$ components is $\lVert\mathbf{X}_c - (\mathbf{X}_c)_k\rVert_F^2/\lVert\mathbf{X}_c\rVert_F^2$, where $(\mathbf{X}_c)_k$ is the truncated SVD of $\mathbf{X}_c$.

**18.15.** (Ridge regression) For $c > 0$, the minimizer of $\lVert\mathbf{y} - \mathbf{X}\mathbf{b}\rVert^2 + c\lVert\mathbf{b}\rVert^2$ satisfies $(\mathbf{X}'\mathbf{X} + c\mathbf{I})\mathbf{b} = \mathbf{X}'\mathbf{y}$. Show that $\mathbf{X}'\mathbf{X} + c\mathbf{I}$ is invertible for every $\mathbf{X}$, that the solution is $\mathbf{b}_c = \sum_{i\le r}\frac{\sigma_i}{\sigma_i^2 + c}(\mathbf{u}_i'\mathbf{y})\mathbf{v}_i$, and that $\mathbf{b}_c \to \mathbf{X}^{+}\mathbf{y}$ as $c \to 0^{+}$.

**18.16.** Let $\mathbf{A}$ be $n \times n$ and invertible. Show that the smallest Frobenius distance from $\mathbf{A}$ to a singular matrix is $\sigma_n$, attained by $\mathbf{A} - \sigma_n\mathbf{u}_n\mathbf{v}_n'$. Why does a tiny $\sigma_n$ warn of near collinearity?

### Coding Exercises

**18.C1.** (Eckart-Young by experiment) With seed 3, draw a random $8 \times 5$ matrix $\mathbf{M}$ and take $k = 2$. Draw 5000 random rank-2 matrices $\mathbf{B} = \mathbf{F}\mathbf{G}$ with Gaussian $\mathbf{F}$ ($8 \times 2$) and $\mathbf{G}$ ($2 \times 5$), rescale each by its best scalar multiple, and print the smallest of their Frobenius errors next to $\lVert\mathbf{M} - \mathbf{M}_2\rVert_F$. The truncated SVD should win every time.

**18.C2.** Build your own $64 \times 64$ image: two Gaussian bumps $\exp(-((i-a)^2 + (j-b)^2)/(2w^2))$, a vertical stripe pattern, and noise with seed 7. Print the relative Frobenius error for $k = 1, 2, 4, 8, 16$, and find the smallest $k$ with error below $5\%$ and its storage fraction.

**18.C3.** Let $x$ be 30 equally spaced points in $[0, 1]$, let $\mathbf{X}$ have columns $1, x, \dots, x^9$, and let $\mathbf{y} = \mathbf{X}\boldsymbol{\beta}$ exactly, with $\boldsymbol{\beta} = (1, 2, \dots, 10)'$, so that every error is rounding error. Print $\sigma_1/\sigma_{10}$. Estimate $\boldsymbol{\beta}$ by the normal equations, by $\mathbf{V}\mathbf{D}^{+}\mathbf{U}'\mathbf{y}$, and by `np.linalg.lstsq`, and print the maximum error of each. Which is least accurate, and does this match Section 18.7?

---

## What Comes Next

Chapter 19 treats matrices that cannot be diagonalized, with the Jordan canonical form; it is optional. Chapter 20 introduces the Kronecker product. Chapter 21 returns to matrix norms and the condition number: the largest singular value is the largest stretch of a matrix, and the ratio of the largest to the smallest is the condition number that Section 18.7 showed is squared by forming $\mathbf{A}'\mathbf{A}$. Chapter 23 puts distributions on the covariance matrix and the principal components of this chapter.
