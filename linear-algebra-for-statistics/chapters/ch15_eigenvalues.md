# Chapter 15: Eigenvalues and Eigenvectors

A matrix acts on every vector in the plane, and for most vectors the action is a mess: the vector turns and changes length at once. A few special directions behave better. Along them the matrix does nothing but stretch or shrink. Find those directions and the matrix becomes easy to understand and easy to raise to a high power. This chapter is about finding them.

The directions are the eigenvectors, and the stretch factors are the eigenvalues. They are roots of a polynomial built from a determinant, so they can be complex even for a real matrix, and we recall complex arithmetic along the way. We prove which matrices have enough eigenvectors to be diagonalized, use diagonalization to get a closed form for the Fibonacci numbers and to find the long-run behavior of a two-state weather chain, and then prove two theorems that hold for every square matrix: the Schur triangularization theorem and the Cayley-Hamilton theorem.

By the end you will be able to find eigenvalues and eigenvectors of small matrices by hand, say when a matrix can be diagonalized, compute $\mathbf{A}^k$ from a diagonalization, and check all of it with `np.linalg.eig`. 

> **Chapter at a Glance**
>
> - **Eigenvalue equation (§15.1):** $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ describes directions that $\mathbf{A}$ only stretches.
> - **Characteristic polynomial (§15.2):** The eigenvalues are the roots of $\det(\mathbf{A} - \lambda\mathbf{I})$, possibly complex.
> - **Eigenspaces (§15.3):** Eigenvectors for distinct eigenvalues are independent, and geometric multiplicity is at most algebraic multiplicity.
> - **Diagonalization (§15.4):** $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$ exists exactly when there are $n$ independent eigenvectors; Fibonacci numbers and a weather chain.
> - **Schur form (§15.5):** Every square matrix is unitarily similar to an upper triangular one.
> - **Cayley-Hamilton (§15.6):** Every matrix satisfies its own characteristic polynomial.
> - **Lab (§15.7):** `np.linalg.eig`, residual checks, and the action of a matrix on the unit circle.

---

## 15.1 The Eigenvalue Equation: Directions That a Matrix Only Stretches

Take the $2 \times 2$ matrix

$$
\mathbf{A} = \begin{bmatrix} 4 & 1 \\ 2 & 3 \end{bmatrix}
$$

and feed it two vectors. The vector $(1, 0)'$ goes to $(4, 2)'$, which points in a different direction. The vector $(1, 1)'$ goes to $(5, 5)' = 5\,(1, 1)'$, which points the same way and is five times as long. Figure 15.1 (drawn in Section 15.7) shows what $\mathbf{A}$ does to the whole unit circle: it becomes an ellipse, and two special directions are only stretched.

**Definition 15.1 (Eigenvalue and eigenvector).** Let $\mathbf{A}$ be an $n \times n$ matrix. A number $\lambda$ is an *eigenvalue* of $\mathbf{A}$ if there is a nonzero vector $\mathbf{v}$ with

$$
\mathbf{A}\mathbf{v} = \lambda\mathbf{v}
$$

Such a vector $\mathbf{v}$ is an *eigenvector* of $\mathbf{A}$ for $\lambda$.

The word nonzero matters, since $\mathbf{A}\mathbf{0} = \lambda\mathbf{0}$ for every $\lambda$. Every nonzero multiple of an eigenvector is again an eigenvector for the same $\lambda$, so an eigenvector is really a direction. The equation can be rewritten as $(\mathbf{A} - \lambda\mathbf{I})\mathbf{v} = \mathbf{0}$. A nonzero solution exists exactly when $\mathcal{N}(\mathbf{A} - \lambda\mathbf{I})$ contains more than the zero vector, that is, when $\mathbf{A} - \lambda\mathbf{I}$ is singular. In particular, $\lambda = 0$ is an eigenvalue exactly when $\mathbf{A}$ itself is singular.

**Example 15.2.** For the matrix above, $\mathbf{A}(1, 1)' = 5\,(1, 1)'$ and

$$
\mathbf{A}\begin{bmatrix} 1 \\ -2 \end{bmatrix} = \begin{bmatrix} 4 - 2 \\ 2 - 6 \end{bmatrix} = \begin{bmatrix} 2 \\ -4 \end{bmatrix} = 2\begin{bmatrix} 1 \\ -2 \end{bmatrix}
$$

So $5$ and $2$ are eigenvalues, with eigenvectors $(1, 1)'$ and $(1, -2)'$. Section 15.2 shows how to find them without guessing.

**Example 15.3 (A matrix with no real eigenvector).** Rotation by $90^\circ$ is $\mathbf{R} = \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix}$. It turns every nonzero vector in the plane, so no real vector keeps its direction. Its eigenvalues exist only over the complex numbers (Example 15.6).

Statistics link: in Chapter 16 the eigenvectors of a sample covariance matrix are the principal axes of the data cloud, and the eigenvalues are the variances along them.

---

## 15.2 The Characteristic Polynomial and Its Roots, Including Complex Roots

Section 15.1 turned the search for eigenvalues into the question of when $\mathbf{A} - \lambda\mathbf{I}$ is singular. Determinants answer it. From Chapter 14 we use three facts: a square matrix is singular exactly when its determinant is $0$; $\det(\mathbf{A}\mathbf{B}) = \det(\mathbf{A})\det(\mathbf{B})$; and the determinant of a triangular matrix is the product of its diagonal entries.

**Definition 15.4 (Characteristic polynomial).** For an $n \times n$ matrix $\mathbf{A}$, the *characteristic polynomial* is

$$
p_{\mathbf{A}}(\lambda) = \det(\mathbf{A} - \lambda\mathbf{I})
$$

Expanding the determinant shows that $p_{\mathbf{A}}$ is a polynomial of degree $n$ in $\lambda$, with leading coefficient $(-1)^n$ (the diagonal product contributes $(a_{11} - \lambda)\cdots(a_{nn} - \lambda)$, and every other term has lower degree).

**Theorem 15.5 (Eigenvalues are roots).** A number $\lambda$ is an eigenvalue of $\mathbf{A}$ if and only if $p_{\mathbf{A}}(\lambda) = 0$.

*Proof.* By Section 15.1, $\lambda$ is an eigenvalue if and only if $\mathbf{A} - \lambda\mathbf{I}$ is singular, and by Chapter 14 this holds if and only if $\det(\mathbf{A} - \lambda\mathbf{I}) = 0$.

$\square$

For $\mathbf{A} = \begin{bmatrix} 4 & 1 \\ 2 & 3 \end{bmatrix}$,

$$
p_{\mathbf{A}}(\lambda) = (4 - \lambda)(3 - \lambda) - 2 = \lambda^2 - 7\lambda + 10 = (\lambda - 5)(\lambda - 2)
$$

so the eigenvalues are $5$ and $2$. For each root, solve $(\mathbf{A} - \lambda\mathbf{I})\mathbf{v} = \mathbf{0}$ by elimination. With $\lambda = 5$ the matrix is $\begin{bmatrix} -1 & 1 \\ 2 & -2 \end{bmatrix}$, whose null space is spanned by $(1, 1)'$. With $\lambda = 2$ it is $\begin{bmatrix} 2 & 1 \\ 2 & 1 \end{bmatrix}$, with null space spanned by $(1, -2)'$. For small matrices the recipe is: find the roots of $p_{\mathbf{A}}$, then a null space for each.

### 15.2.1 A Short Recall of Complex Numbers

> **Recall.** A complex number is $z = a + bi$ with $a, b$ real and $i^2 = -1$. Its conjugate is $\bar z = a - bi$, and $z\bar z = a^2 + b^2 = \lvert z \rvert^2$ is the squared modulus. In polar form, $z = r(\cos\theta + i\sin\theta) = r e^{i\theta}$ with $r = \lvert z\rvert$. Appendix B (Sections B.3 and B.4) reviews complex arithmetic, polar form, and complex vectors in full.

Not every real polynomial has a real root: $\lambda^2 + 1$ has none. The fundamental theorem of algebra, which we cite without proof, says that every polynomial of degree $n$ with real or complex coefficients factors completely over $\mathbb{C}$ into $n$ linear factors, counting repeated roots. Applied to $p_{\mathbf{A}}$, it says every $n \times n$ matrix has $n$ eigenvalues in $\mathbb{C}$, counted with multiplicity: $p_{\mathbf{A}}(\lambda) = (\lambda_1 - \lambda)\cdots(\lambda_n - \lambda)$. The number of times a value $\lambda_0$ appears is its *algebraic multiplicity*.

Two more facts are used below. First, conjugation respects sums and products, so if a polynomial has real coefficients and $z$ is a root, then $\bar z$ is also a root. The non-real eigenvalues of a real matrix therefore come in conjugate pairs. Second, we allow vectors in $\mathbb{C}^n$ (columns of $n$ complex numbers). Spans, independence, bases, rank, and null spaces work with complex scalars exactly as in Chapters 5 to 7, and we use those results without comment. For a complex vector or matrix we write $\mathbf{A}^{\mathsf{H}}$ for the *conjugate transpose*: transpose, then conjugate every entry. When $\mathbf{A}$ is real, $\mathbf{A}^{\mathsf{H}} = \mathbf{A}'$. The rules $(\mathbf{A}\mathbf{B})^{\mathsf{H}} = \mathbf{B}^{\mathsf{H}}\mathbf{A}^{\mathsf{H}}$ and $(\mathbf{A}^{\mathsf{H}})^{\mathsf{H}} = \mathbf{A}$ hold.

**Example 15.6 (Rotation, revisited).** For $\mathbf{R}$ of Example 15.3, $p_{\mathbf{R}}(\lambda) = \lambda^2 + 1$, with roots $\pm i$. For $\lambda = i$, the matrix $\mathbf{R} - i\mathbf{I} = \begin{bmatrix} -i & -1 \\ 1 & -i \end{bmatrix}$ has the null vector $(1, -i)'$: the first row gives $-i - (-i) = 0$ and the second gives $1 + (-i)(-i) = 1 - 1 = 0$. The conjugate eigenvalue $-i$ has the conjugate eigenvector $(1, i)'$.

**Theorem 15.7 (Three facts about eigenvalues).**

1. The eigenvalues of a triangular matrix are its diagonal entries.
2. Similar matrices have the same characteristic polynomial, hence the same eigenvalues.
3. $\det(\mathbf{A}) = \lambda_1\lambda_2\cdots\lambda_n$.

*Proof.* (1) For triangular $\mathbf{A}$, the matrix $\mathbf{A} - \lambda\mathbf{I}$ is triangular with diagonal entries $a_{ii} - \lambda$, so $p_{\mathbf{A}}(\lambda) = \prod_i (a_{ii} - \lambda)$.

(2) If $\mathbf{B} = \mathbf{S}^{-1}\mathbf{A}\mathbf{S}$, then $\mathbf{B} - \lambda\mathbf{I} = \mathbf{S}^{-1}(\mathbf{A} - \lambda\mathbf{I})\mathbf{S}$. By the product rule, $\det(\mathbf{B} - \lambda\mathbf{I}) = \det(\mathbf{S}^{-1})\det(\mathbf{A} - \lambda\mathbf{I})\det(\mathbf{S})$, and $\det(\mathbf{S}^{-1})\det(\mathbf{S}) = \det(\mathbf{I}) = 1$.

(3) Put $\lambda = 0$ in $p_{\mathbf{A}}(\lambda) = (\lambda_1 - \lambda)\cdots(\lambda_n - \lambda)$. The left side becomes $\det(\mathbf{A})$ and the right side becomes $\lambda_1\cdots\lambda_n$.

$\square$

Part 3 says a matrix is invertible exactly when no eigenvalue is $0$. The sum of the eigenvalues equals $\operatorname{tr}(\mathbf{A})$ as well, which we prove in Section 15.5. For $\begin{bmatrix} 4 & 1 \\ 2 & 3 \end{bmatrix}$ the eigenvalues $5$ and $2$ have sum $7 = \operatorname{tr}(\mathbf{A})$ and product $10 = \det(\mathbf{A})$.

---

## 15.3 Eigenspaces and Multiplicities

**Definition 15.8 (Eigenspace and multiplicities).** For an eigenvalue $\lambda_0$ of $\mathbf{A}$, the *eigenspace* is the subspace $\mathcal{N}(\mathbf{A} - \lambda_0\mathbf{I})$: the eigenvectors for $\lambda_0$ together with $\mathbf{0}$. The *geometric multiplicity* of $\lambda_0$ is the dimension of its eigenspace. The *algebraic multiplicity* of $\lambda_0$ is its multiplicity as a root of $p_{\mathbf{A}}$.

Eigenvectors that belong to different eigenvalues cannot be dependent.

**Theorem 15.9 (Distinct eigenvalues give independent eigenvectors).** If $\mathbf{v}_1, \dots, \mathbf{v}_k$ are eigenvectors of $\mathbf{A}$ for distinct eigenvalues $\lambda_1, \dots, \lambda_k$, then $\mathbf{v}_1, \dots, \mathbf{v}_k$ are linearly independent.

*Proof.* Suppose not, and let $m$ be the smallest index such that $\mathbf{v}_1, \dots, \mathbf{v}_m$ are dependent. Since $\mathbf{v}_1 \ne \mathbf{0}$, $m \ge 2$, and $\mathbf{v}_1, \dots, \mathbf{v}_{m-1}$ are independent, so some combination gives $\mathbf{v}_m = c_1\mathbf{v}_1 + \dots + c_{m-1}\mathbf{v}_{m-1}$. Multiply by $\mathbf{A}$ on the left, and separately multiply by $\lambda_m$:

$$
\begin{aligned}
\lambda_m\mathbf{v}_m &= c_1\lambda_1\mathbf{v}_1 + \dots + c_{m-1}\lambda_{m-1}\mathbf{v}_{m-1} \\
\lambda_m\mathbf{v}_m &= c_1\lambda_m\mathbf{v}_1 + \dots + c_{m-1}\lambda_m\mathbf{v}_{m-1}
\end{aligned}
$$

Subtracting gives $\mathbf{0} = c_1(\lambda_1 - \lambda_m)\mathbf{v}_1 + \dots + c_{m-1}(\lambda_{m-1} - \lambda_m)\mathbf{v}_{m-1}$. By independence of $\mathbf{v}_1, \dots, \mathbf{v}_{m-1}$, each $c_i(\lambda_i - \lambda_m) = 0$, and since the eigenvalues are distinct, every $c_i = 0$. Then $\mathbf{v}_m = \mathbf{0}$, contradicting that it is an eigenvector.

$\square$

So an $n \times n$ matrix with $n$ distinct eigenvalues has $n$ independent eigenvectors. Repeated eigenvalues are where trouble can start, and the next theorem limits it.

**Theorem 15.10 (Geometric multiplicity is at most algebraic multiplicity).** For every eigenvalue $\lambda_0$ of $\mathbf{A}$, the geometric multiplicity of $\lambda_0$ is at most its algebraic multiplicity.

*Proof.* Let $g$ be the geometric multiplicity and let $\mathbf{v}_1, \dots, \mathbf{v}_g$ be a basis of the eigenspace. Extend it to a basis $\mathbf{v}_1, \dots, \mathbf{v}_n$ of $\mathbb{C}^n$ (Chapter 6) and let $\mathbf{S}$ have these columns, so $\mathbf{S}$ is invertible. For $j \le g$, $\mathbf{A}\mathbf{v}_j = \lambda_0\mathbf{v}_j$, so column $j$ of $\mathbf{S}^{-1}\mathbf{A}\mathbf{S}$ is $\mathbf{S}^{-1}\lambda_0\mathbf{v}_j = \lambda_0\mathbf{e}_j$. Hence

$$
\mathbf{S}^{-1}\mathbf{A}\mathbf{S} = \begin{bmatrix} \lambda_0\mathbf{I}_g & \mathbf{B} \\ \mathbf{O} & \mathbf{C} \end{bmatrix}
$$

for some blocks $\mathbf{B}$ and $\mathbf{C}$. The determinant of a block triangular matrix is the product of the determinants of its diagonal blocks (Chapter 14), so by Theorem 15.7, $p_{\mathbf{A}}(\lambda) = (\lambda_0 - \lambda)^g\det(\mathbf{C} - \lambda\mathbf{I})$. Thus $(\lambda - \lambda_0)^g$ divides $p_{\mathbf{A}}$, and the algebraic multiplicity is at least $g$.

$\square$

**Example 15.11 (A matrix that comes up short).** Let $\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 0 & 2 \end{bmatrix}$. Then $p_{\mathbf{A}}(\lambda) = (2 - \lambda)^2$, so $2$ has algebraic multiplicity $2$. But $\mathbf{A} - 2\mathbf{I} = \begin{bmatrix} 0 & 1 \\ 0 & 0 \end{bmatrix}$ has rank $1$, so the eigenspace has dimension $1$, spanned by $(1, 0)'$. The geometric multiplicity is $1 < 2$.

---

## 15.4 Diagonalization, and Powers of a Matrix

**Definition 15.12 (Diagonalizable).** A square matrix $\mathbf{A}$ is *diagonalizable* if it is similar to a diagonal matrix: $\mathbf{S}^{-1}\mathbf{A}\mathbf{S} = \mathbf{D}$ for some invertible $\mathbf{S}$ and diagonal $\mathbf{D}$.

**Theorem 15.13 (Diagonalization).** An $n \times n$ matrix $\mathbf{A}$ is diagonalizable if and only if it has $n$ linearly independent eigenvectors. In that case, if $\mathbf{V}$ has these eigenvectors as columns and $\boldsymbol{\Lambda} = \operatorname{diag}(\lambda_1, \dots, \lambda_n)$ holds the matching eigenvalues, then

$$
\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}
$$

*Proof.* Let $\mathbf{V} = [\mathbf{v}_1, \dots, \mathbf{v}_n]$ be any matrix with columns $\mathbf{v}_j$ and let $\boldsymbol{\Lambda} = \operatorname{diag}(\lambda_1, \dots, \lambda_n)$. Column $j$ of $\mathbf{A}\mathbf{V}$ is $\mathbf{A}\mathbf{v}_j$, and column $j$ of $\mathbf{V}\boldsymbol{\Lambda}$ is $\lambda_j\mathbf{v}_j$. So $\mathbf{A}\mathbf{V} = \mathbf{V}\boldsymbol{\Lambda}$ holds exactly when $\mathbf{A}\mathbf{v}_j = \lambda_j\mathbf{v}_j$ for every $j$.

If $\mathbf{A}$ has $n$ independent eigenvectors, take them as the columns of $\mathbf{V}$. Then $\mathbf{V}$ is invertible (independent columns of a square matrix), $\mathbf{A}\mathbf{V} = \mathbf{V}\boldsymbol{\Lambda}$, and so $\mathbf{V}^{-1}\mathbf{A}\mathbf{V} = \boldsymbol{\Lambda}$. Conversely, if $\mathbf{S}^{-1}\mathbf{A}\mathbf{S} = \mathbf{D}$ with $\mathbf{S}$ invertible and $\mathbf{D}$ diagonal, then $\mathbf{A}\mathbf{S} = \mathbf{S}\mathbf{D}$, and the display above says each column of $\mathbf{S}$ is an eigenvector (nonzero, because $\mathbf{S}$ is invertible) for the matching diagonal entry of $\mathbf{D}$. The columns of an invertible matrix are independent, so $\mathbf{A}$ has $n$ independent eigenvectors.

$\square$

By Theorem 15.9, a matrix with $n$ distinct eigenvalues is diagonalizable. The matrix of Example 15.11 is not diagonalizable, since it has only one independent eigenvector. Diagonalization is useful because powers become easy: $\mathbf{A}^2 = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1} = \mathbf{V}\boldsymbol{\Lambda}^2\mathbf{V}^{-1}$, and in general

$$
\mathbf{A}^k = \mathbf{V}\boldsymbol{\Lambda}^k\mathbf{V}^{-1}, \qquad \boldsymbol{\Lambda}^k = \operatorname{diag}(\lambda_1^k, \dots, \lambda_n^k)
$$

**Example 15.14 (Fibonacci numbers).** The Fibonacci numbers satisfy $F_0 = 0$, $F_1 = 1$, and $F_{k+1} = F_k + F_{k-1}$. Stack two consecutive terms as $\mathbf{x}_k = (F_{k+1}, F_k)'$. Then

$$
\mathbf{x}_{k+1} = \begin{bmatrix} F_{k+1} + F_k \\ F_{k+1} \end{bmatrix} = \begin{bmatrix} 1 & 1 \\ 1 & 0 \end{bmatrix}\mathbf{x}_k
$$

so $\mathbf{x}_k = \mathbf{A}^k\mathbf{x}_0$ with $\mathbf{A} = \begin{bmatrix} 1 & 1 \\ 1 & 0 \end{bmatrix}$ and $\mathbf{x}_0 = (1, 0)'$. The characteristic polynomial is $p_{\mathbf{A}}(\lambda) = \lambda^2 - \lambda - 1$, with roots $\varphi = (1 + \sqrt 5)/2$ and $\psi = (1 - \sqrt 5)/2$. They satisfy $\varphi + \psi = 1$ and $\varphi\psi = -1$. An eigenvector for either root $\lambda$ is $(\lambda, 1)'$, because $\mathbf{A}(\lambda, 1)' = (\lambda + 1, \lambda)' = \lambda(\lambda, 1)'$ uses $\lambda^2 = \lambda + 1$. With

$$
\mathbf{V} = \begin{bmatrix} \varphi & \psi \\ 1 & 1 \end{bmatrix}, \qquad
\mathbf{V}^{-1} = \frac{1}{\sqrt 5}\begin{bmatrix} 1 & -\psi \\ -1 & \varphi \end{bmatrix}
$$

we get $\mathbf{V}^{-1}\mathbf{x}_0 = \tfrac{1}{\sqrt 5}(1, -1)'$ and

$$
\mathbf{x}_k = \mathbf{V}\boldsymbol{\Lambda}^k\mathbf{V}^{-1}\mathbf{x}_0 = \frac{1}{\sqrt 5}\left(\varphi^k\begin{bmatrix} \varphi \\ 1 \end{bmatrix} - \psi^k\begin{bmatrix} \psi \\ 1 \end{bmatrix}\right)
$$

The second entry is the closed form $F_k = (\varphi^k - \psi^k)/\sqrt 5$. Since $\lvert\psi\rvert < 1$, $\psi^k \to 0$, and $F_k$ is the integer nearest to $\varphi^k/\sqrt 5$. The ratio $F_{k+1}/F_k$ tends to $\varphi \approx 1.618$, the dominant eigenvalue.

**Example 15.15 (A two-state weather chain).** Suppose a town's days are sunny or rainy. A sunny day is followed by a sunny day $80\%$ of the time, a rainy day by a sunny day $40\%$ of the time. (These numbers are made up.) Let $\mathbf{x}_k$ list the fraction of sunny and rainy days at step $k$, in a population of many towns. Then $\mathbf{x}_{k+1} = \mathbf{A}\mathbf{x}_k$ with

$$
\mathbf{A} = \begin{bmatrix} 0.8 & 0.4 \\ 0.2 & 0.6 \end{bmatrix}
$$

Each column sums to $1$. We use matrix powers only. The trace is $1.4$ and the determinant is $0.48 - 0.08 = 0.4$, so $p_{\mathbf{A}}(\lambda) = \lambda^2 - 1.4\lambda + 0.4 = (\lambda - 1)(\lambda - 0.4)$. For $\lambda = 1$, $\mathbf{A} - \mathbf{I} = \begin{bmatrix} -0.2 & 0.4 \\ 0.2 & -0.4 \end{bmatrix}$ has null vector $(2, 1)'$. For $\lambda = 0.4$, $\mathbf{A} - 0.4\mathbf{I} = \begin{bmatrix} 0.4 & 0.4 \\ 0.2 & 0.2 \end{bmatrix}$ has null vector $(1, -1)'$. Take $\mathbf{V} = \begin{bmatrix} 2 & 1 \\ 1 & -1 \end{bmatrix}$, with $\det(\mathbf{V}) = -3$ and $\mathbf{V}^{-1} = \tfrac{1}{3}\begin{bmatrix} 1 & 1 \\ 1 & -2 \end{bmatrix}$. Then

$$
\mathbf{A}^k = \mathbf{V}\begin{bmatrix} 1 & 0 \\ 0 & 0.4^k \end{bmatrix}\mathbf{V}^{-1} = \frac{1}{3}\begin{bmatrix} 2 + 0.4^k & 2 - 2\cdot 0.4^k \\ 1 - 0.4^k & 1 + 2\cdot 0.4^k \end{bmatrix}
$$

At $k = 1$ this returns $\mathbf{A}$, a check. As $k \to \infty$, $0.4^k \to 0$ and $\mathbf{A}^k \to \tfrac{1}{3}\begin{bmatrix} 2 & 2 \\ 1 & 1 \end{bmatrix}$. For any starting fractions $\mathbf{x}_0$ with entries summing to $1$, the limit is $\mathbf{x}_k \to (2/3, 1/3)'$: in the long run, two days in three are sunny, whatever the first day was. The eigenvector for eigenvalue $1$ is the long-run state, and the eigenvalue $0.4$ sets how fast the start is forgotten: the distance to the limit shrinks by a factor of $0.4$ per step.

The code below checks both examples with `np.linalg.eig`, which returns the eigenvalues and a matrix whose columns are unit eigenvectors.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)

F = np.array([[1.0, 1.0], [1.0, 0.0]])
lam, V = np.linalg.eig(F)
F10 = V @ np.diag(lam**10) @ np.linalg.inv(V)
print("Fibonacci eigenvalues:", lam)
print("F_10 from A^10:", F10[0, 1].round(6))

W = np.array([[0.8, 0.4], [0.2, 0.6]])
print("W^20:")
print(np.linalg.matrix_power(W, 20))
print("limit:", 2 / 3, 1 / 3)
```

The diagonalization of the Fibonacci matrix returns $F_{10} = 55$, and the weather matrix to the power $20$ already matches the limit to the printed precision.

---

## 15.5 Similarity With Triangular Matrices: The Schur Form

Not every matrix can be diagonalized, even over $\mathbb{C}$. Yet every matrix *can* be brought to upper triangular form by an orthonormal change of basis, which immediately gives $\operatorname{tr}(\mathbf{A}) = \sum \lambda_i$, $\det(\mathbf{A}) = \prod \lambda_i$, Cayley-Hamilton, and (in Chapters 16 and 21) the spectral theorem and convergence of $\mathbf{A}^k$. For complex vectors the dot product becomes $\mathbf{x}^{\mathsf{H}}\mathbf{y}$ and the length is $\lVert\mathbf{x}\rVert = \sqrt{\mathbf{x}^{\mathsf{H}}\mathbf{x}}$. A square matrix $\mathbf{Q}$ is *unitary* if $\mathbf{Q}^{\mathsf{H}}\mathbf{Q} = \mathbf{I}$, that is, if its columns are orthonormal in this sense. Then $\mathbf{Q}^{-1} = \mathbf{Q}^{\mathsf{H}}$, and for real $\mathbf{Q}$ this is an orthogonal matrix. Gram-Schmidt (Chapter 11) works unchanged with $\mathbf{x}^{\mathsf{H}}\mathbf{y}$, so any unit vector in $\mathbb{C}^n$ extends to an orthonormal basis. In this section $\mathbf{Q}$ is unitary and $\mathbf{R}$ is upper triangular, the same letters as in the QR factorization.

**Theorem 15.16 (Schur triangularization).** Every square complex matrix $\mathbf{A}$ can be written as

$$
\mathbf{A} = \mathbf{Q}\mathbf{R}\mathbf{Q}^{\mathsf{H}}
$$

with $\mathbf{Q}$ unitary and $\mathbf{R}$ upper triangular. The diagonal entries of $\mathbf{R}$ are the eigenvalues of $\mathbf{A}$.

*Proof.* We use induction on $n$. For $n = 1$, take $\mathbf{Q} = [1]$. Let $n \ge 2$ and assume the theorem for size $n - 1$. By the fundamental theorem of algebra, $p_{\mathbf{A}}$ has a root $\lambda_1 \in \mathbb{C}$, and by Theorem 15.5 there is an eigenvector, which we scale to a unit vector $\mathbf{q}_1$. Extend it to an orthonormal basis $\mathbf{q}_1, \dots, \mathbf{q}_n$ of $\mathbb{C}^n$, put $\mathbf{Q}_2 = [\mathbf{q}_2, \dots, \mathbf{q}_n]$ and $\mathbf{Q}_1 = [\mathbf{q}_1, \mathbf{Q}_2]$. The first column of $\mathbf{Q}_1^{\mathsf{H}}\mathbf{A}\mathbf{Q}_1$ is $\mathbf{Q}_1^{\mathsf{H}}\mathbf{A}\mathbf{q}_1 = \lambda_1\mathbf{Q}_1^{\mathsf{H}}\mathbf{q}_1 = \lambda_1\mathbf{e}_1$, because the columns of $\mathbf{Q}_1$ are orthonormal. Hence

$$
\mathbf{Q}_1^{\mathsf{H}}\mathbf{A}\mathbf{Q}_1 = \begin{bmatrix} \lambda_1 & \mathbf{b}^{\mathsf{H}} \\ \mathbf{0} & \mathbf{A}_2 \end{bmatrix}
$$

for some row $\mathbf{b}^{\mathsf{H}}$ and an $(n-1) \times (n-1)$ matrix $\mathbf{A}_2$. By the induction hypothesis, $\mathbf{A}_2 = \mathbf{Q}_3\mathbf{R}_2\mathbf{Q}_3^{\mathsf{H}}$ with $\mathbf{Q}_3$ unitary and $\mathbf{R}_2$ upper triangular. Let $\mathbf{Q} = \mathbf{Q}_1\begin{bmatrix} 1 & \mathbf{0}' \\ \mathbf{0} & \mathbf{Q}_3 \end{bmatrix}$, which is a product of unitary matrices and so unitary. Then

$$
\mathbf{Q}^{\mathsf{H}}\mathbf{A}\mathbf{Q} = \begin{bmatrix} 1 & \mathbf{0}' \\ \mathbf{0} & \mathbf{Q}_3^{\mathsf{H}} \end{bmatrix}\begin{bmatrix} \lambda_1 & \mathbf{b}^{\mathsf{H}} \\ \mathbf{0} & \mathbf{A}_2 \end{bmatrix}\begin{bmatrix} 1 & \mathbf{0}' \\ \mathbf{0} & \mathbf{Q}_3 \end{bmatrix} = \begin{bmatrix} \lambda_1 & \mathbf{b}^{\mathsf{H}}\mathbf{Q}_3 \\ \mathbf{0} & \mathbf{R}_2 \end{bmatrix}
$$

which is upper triangular. Call it $\mathbf{R}$. Since $\mathbf{A}$ and $\mathbf{R}$ are similar, they have the same eigenvalues (Theorem 15.7), and the eigenvalues of the triangular $\mathbf{R}$ are its diagonal entries.

$\square$

**Example 15.17.** Let $\mathbf{A} = \begin{bmatrix} 3 & -1 \\ 1 & 1 \end{bmatrix}$. Its trace is $4$ and its determinant is $4$, so $p_{\mathbf{A}}(\lambda) = \lambda^2 - 4\lambda + 4 = (\lambda - 2)^2$. The matrix $\mathbf{A} - 2\mathbf{I} = \begin{bmatrix} 1 & -1 \\ 1 & -1 \end{bmatrix}$ has rank $1$, so there is only one eigenvector direction and $\mathbf{A}$ is not diagonalizable. Take $\mathbf{q}_1 = (1, 1)'/\sqrt 2$ and complete it with $\mathbf{q}_2 = (1, -1)'/\sqrt 2$. Then $\mathbf{A}\mathbf{Q} = \tfrac{1}{\sqrt 2}\begin{bmatrix} 2 & 4 \\ 2 & 0 \end{bmatrix}$ and

$$
\mathbf{Q}'\mathbf{A}\mathbf{Q} = \frac{1}{2}\begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}\begin{bmatrix} 2 & 4 \\ 2 & 0 \end{bmatrix} = \begin{bmatrix} 2 & 2 \\ 0 & 2 \end{bmatrix} = \mathbf{R}
$$

The Schur form exists even where diagonalization fails; the price is the nonzero entry above the diagonal.

**Theorem 15.18 (Trace and determinant).** If $\lambda_1, \dots, \lambda_n$ are the eigenvalues of $\mathbf{A}$ (with algebraic multiplicity), then $\operatorname{tr}(\mathbf{A}) = \sum_i \lambda_i$ and $\det(\mathbf{A}) = \prod_i \lambda_i$.

*Proof.* Write $\mathbf{A} = \mathbf{Q}\mathbf{R}\mathbf{Q}^{\mathsf{H}}$. The trace satisfies $\operatorname{tr}(\mathbf{X}\mathbf{Y}) = \operatorname{tr}(\mathbf{Y}\mathbf{X})$ (Chapter 2), so $\operatorname{tr}(\mathbf{A}) = \operatorname{tr}(\mathbf{R}\mathbf{Q}^{\mathsf{H}}\mathbf{Q}) = \operatorname{tr}(\mathbf{R})$, which is the sum of the diagonal entries of $\mathbf{R}$. For the determinant, the product rule gives $\det(\mathbf{A}) = \det(\mathbf{Q})\det(\mathbf{R})\det(\mathbf{Q}^{\mathsf{H}}) = \det(\mathbf{R})\det(\mathbf{Q}\mathbf{Q}^{\mathsf{H}}) = \det(\mathbf{R})$, the product of the diagonal entries.

$\square$

Chapter 16 uses the Schur form to show that real symmetric matrices have orthonormal eigenvectors.

---

## 15.6 Matrix Polynomials and the Cayley-Hamilton Theorem

A polynomial $q(\lambda) = c_0 + c_1\lambda + \dots + c_d\lambda^d$ can be evaluated at a square matrix: $q(\mathbf{A}) = c_0\mathbf{I} + c_1\mathbf{A} + \dots + c_d\mathbf{A}^d$. Evaluation respects the identity $q(\mathbf{S}^{-1}\mathbf{A}\mathbf{S}) = \mathbf{S}^{-1}q(\mathbf{A})\mathbf{S}$, because $(\mathbf{S}^{-1}\mathbf{A}\mathbf{S})^j = \mathbf{S}^{-1}\mathbf{A}^j\mathbf{S}$ and $\mathbf{S}^{-1}\mathbf{I}\mathbf{S} = \mathbf{I}$. The characteristic polynomial is a polynomial in a number $\lambda$, and we can ask what happens when the number is replaced by the matrix.

**Theorem 15.19 (Cayley-Hamilton).** For every square matrix $\mathbf{A}$, $p_{\mathbf{A}}(\mathbf{A}) = \mathbf{O}$.

*Proof.* We prove it for complex $\mathbf{A}$, which includes real ones. By Theorem 15.16, $\mathbf{A} = \mathbf{Q}\mathbf{R}\mathbf{Q}^{\mathsf{H}}$, and by the identity above (with $\mathbf{S} = \mathbf{Q}^{\mathsf{H}}$) it is enough to show $p_{\mathbf{A}}(\mathbf{R}) = \mathbf{O}$, since then $p_{\mathbf{A}}(\mathbf{A}) = \mathbf{Q}\,p_{\mathbf{A}}(\mathbf{R})\,\mathbf{Q}^{\mathsf{H}} = \mathbf{O}$. Let $\mathbf{R}$ have diagonal entries $\lambda_1, \dots, \lambda_n$. Then $p_{\mathbf{A}}(\lambda) = (\lambda_1 - \lambda)\cdots(\lambda_n - \lambda)$, so

$$
p_{\mathbf{A}}(\mathbf{R}) = (\lambda_1\mathbf{I} - \mathbf{R})(\lambda_2\mathbf{I} - \mathbf{R})\cdots(\lambda_n\mathbf{I} - \mathbf{R})
$$

Put $\mathbf{M}_j = \lambda_j\mathbf{I} - \mathbf{R}$ and $\mathbf{N}_j = \mathbf{M}_1\cdots\mathbf{M}_j$. We show by induction on $j$ that $\mathbf{N}_j\mathbf{e}_k = \mathbf{0}$ for all $k \le j$. Since $\mathbf{M}_j$ is upper triangular, $\mathbf{M}_j\mathbf{e}_k$ lies in $\operatorname{span}\{\mathbf{e}_1, \dots, \mathbf{e}_k\}$ for every $k$, and for $k = j$ the $j$th entry of $\mathbf{M}_j\mathbf{e}_j$ is $\lambda_j - \lambda_j = 0$, so $\mathbf{M}_j\mathbf{e}_j$ lies in $\operatorname{span}\{\mathbf{e}_1, \dots, \mathbf{e}_{j-1}\}$. For $j = 1$ this says $\mathbf{M}_1\mathbf{e}_1 = \mathbf{0}$. For $j \ge 2$, $\mathbf{N}_j = \mathbf{N}_{j-1}\mathbf{M}_j$, and for every $k \le j$ the vector $\mathbf{M}_j\mathbf{e}_k$ lies in $\operatorname{span}\{\mathbf{e}_1, \dots, \mathbf{e}_{j-1}\}$, which $\mathbf{N}_{j-1}$ sends to $\mathbf{0}$ by the induction hypothesis. So $\mathbf{N}_j\mathbf{e}_k = \mathbf{0}$ for $k \le j$. At $j = n$, $\mathbf{N}_n = p_{\mathbf{A}}(\mathbf{R})$ kills every standard basis vector, hence is $\mathbf{O}$.

$\square$

The same argument shows that $q(\mathbf{A})$ has eigenvalues $q(\lambda_1), \dots, q(\lambda_n)$: $q(\mathbf{R})$ is upper triangular with diagonal entries $q(\lambda_i)$. Cayley-Hamilton also lets us trade a high power for a short polynomial and an inverse for a polynomial, as the next examples show.

**Example 15.20 (Checks in size 2 and 3).** For $\mathbf{A} = \begin{bmatrix} 4 & 1 \\ 2 & 3 \end{bmatrix}$, $p_{\mathbf{A}}(\lambda) = \lambda^2 - 7\lambda + 10$ and $\mathbf{A}^2 = \begin{bmatrix} 18 & 7 \\ 14 & 11 \end{bmatrix}$, so

$$
\mathbf{A}^2 - 7\mathbf{A} + 10\mathbf{I} = \begin{bmatrix} 18 - 28 + 10 & 7 - 7 \\ 14 - 14 & 11 - 21 + 10 \end{bmatrix} = \mathbf{O}
$$

Rewriting as $\mathbf{A}(7\mathbf{I} - \mathbf{A}) = 10\mathbf{I}$ gives $\mathbf{A}^{-1} = \tfrac{1}{10}(7\mathbf{I} - \mathbf{A}) = \tfrac{1}{10}\begin{bmatrix} 3 & -1 \\ -2 & 4 \end{bmatrix}$. For the $3 \times 3$ matrix $\mathbf{B} = \begin{bmatrix} 1 & 1 & 0 \\ 0 & 1 & 1 \\ 1 & 0 & 1 \end{bmatrix}$, with $\mu = 1 - \lambda$ the determinant expansion gives $p_{\mathbf{B}}(\lambda) = \mu^3 + 1 = -\lambda^3 + 3\lambda^2 - 3\lambda + 2$. The theorem says $\mathbf{B}^3 - 3\mathbf{B}^2 + 3\mathbf{B} - 2\mathbf{I} = \mathbf{O}$. With

$$
\mathbf{B}^2 = \begin{bmatrix} 1 & 2 & 1 \\ 1 & 1 & 2 \\ 2 & 1 & 1 \end{bmatrix}, \qquad
\mathbf{B}^3 = \begin{bmatrix} 2 & 3 & 3 \\ 3 & 2 & 3 \\ 3 & 3 & 2 \end{bmatrix}
$$

the $(1,1)$ entry of the combination is $2 - 3 + 3 - 2 = 0$, the $(1,2)$ entry is $3 - 6 + 3 = 0$, and the $(1,3)$ entry is $3 - 3 + 0 = 0$. The other rows are cyclic shifts of the first, so every entry vanishes. The lab confirms this in code.

---

## 15.7 Python Lab: `np.linalg.eig`, Checking $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$, and Plotting the Action of a Matrix

The routine `np.linalg.eig(A)` returns a vector of eigenvalues and a matrix whose columns are unit eigenvectors, in no guaranteed order. For a real matrix with complex eigenvalues it returns complex arrays. The first check is the defining equation. A residual $\lVert\mathbf{A}\mathbf{v} - \lambda\mathbf{v}\rVert$ near $10^{-16}$ means the pair is correct up to rounding. The second compares `eig` with the roots of the characteristic polynomial, and the third checks Theorems 15.18 and 15.19 on random matrices.

```python
rng = np.random.default_rng(15)
A = np.array([[4.0, 1.0], [2.0, 3.0]])
lam, V = np.linalg.eig(A)
print("eigenvalues:", lam)
for j in range(2):
    resid = np.linalg.norm(A @ V[:, j] - lam[j] * V[:, j])
    print("residual", j, resid < 1e-12)
print("A = V L V^-1:",
      np.allclose(A, V @ np.diag(lam) @ np.linalg.inv(V)))

R90 = np.array([[0.0, -1.0], [1.0, 0.0]])
print("rotation eigenvalues:", np.linalg.eigvals(R90))

B = rng.normal(size=(5, 5))
lamB = np.linalg.eigvals(B)
coef = np.poly(B)   # coefficients of det(lambda I - B), highest first
print("roots match eigenvalues:",
      np.allclose(np.sort_complex(np.roots(coef)), np.sort_complex(lamB)))
print("trace:", np.isclose(np.trace(B), lamB.sum().real))
print("det:", np.isclose(np.linalg.det(B), np.prod(lamB).real))

# Cayley-Hamilton: evaluate the polynomial at B by Horner's rule
P = np.zeros_like(B)
for c in coef:
    P = P @ B + c * np.eye(5)
print("p(B) = O:", np.allclose(P, 0, atol=1e-10))
```

The polynomial of `np.poly` differs from $p_{\mathbf{B}}$ only by the factor $(-1)^5$, so $P$ vanishes in either convention.

### 15.7.1 The Action of a Matrix on the Unit Circle

Applying $\mathbf{A}$ to every point of the unit circle turns it into an ellipse, and eigenvectors are the points of the circle that land on their own line through the origin. The code draws two figures. Figure 15.1 uses the matrix of Section 15.1, which has real eigenvalues. Figure 15.2 uses a matrix with complex eigenvalues $0.9\,e^{\pm i\theta}$, built as $\mathbf{S}(0.9\,\mathbf{R}_\theta)\mathbf{S}^{-1}$ for a rotation $\mathbf{R}_\theta$ by $25^\circ$ and an invertible $\mathbf{S}$, and shows the orbit of a starting vector under repeated multiplication.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

Path("figures/ch15").mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GRAY = "#1f77b4", "#d95f02", "#666666"

t = np.linspace(0, 2 * np.pi, 400)
circle = np.vstack([np.cos(t), np.sin(t)])
image = A @ circle

fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.plot(circle[0], circle[1], color=GRAY, lw=1.5, label="unit circle")
ax.plot(image[0], image[1], color=BLUE, lw=2, label="image under A")
order = np.argsort(-lam)
for col, k in zip([ORANGE, "#009e73"], order):
    v = V[:, k]
    ax.plot([-6 * v[0], 6 * v[0]], [-6 * v[1], 6 * v[1]], "--",
            color=col, lw=1.2)
    ax.annotate("", xy=v, xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=col, lw=2))
    ax.annotate("", xy=lam[k] * v, xytext=v,
                arrowprops=dict(arrowstyle="->", color=col, lw=2))
    ax.text(*(1.1 * lam[k] * v + 0.2), "eigenvalue %g" % lam[k],
            color=col)
ax.set_aspect("equal")
ax.set_xlim(-6, 6)
ax.set_ylim(-6, 6)
ax.axhline(0, color="k", lw=0.5)
ax.axvline(0, color="k", lw=0.5)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig("figures/ch15/fig_15_1_unit_circle.png", dpi=150,
            bbox_inches="tight")

th = np.deg2rad(25)
Rth = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
S = np.array([[2.0, 1.0], [0.0, 1.0]])
C = S @ (0.9 * Rth) @ np.linalg.inv(S)
print("complex eigenvalues:", np.linalg.eigvals(C))
print("modulus:", np.abs(np.linalg.eigvals(C)))
pts = [np.array([3.0, 1.0])]
for _ in range(30):
    pts.append(C @ pts[-1])
pts = np.array(pts)

fig, ax = plt.subplots(figsize=(5.5, 4.5))
ax.plot(pts[:, 0], pts[:, 1], "-o", color=BLUE, ms=4)
ax.plot(*pts[0], "o", color=ORANGE, ms=9)
ax.plot(0, 0, "k+", ms=10)
ax.set_aspect("equal")
ax.set_xlabel("first coordinate")
ax.set_ylabel("second coordinate")
fig.tight_layout()
fig.savefig("figures/ch15/fig_15_2_spiral.png", dpi=150,
            bbox_inches="tight")
```

![Figure 15.1. The unit circle (gray) and its image under $\mathbf{A} = \begin{bmatrix} 4 & 1 \\ 2 & 3 \end{bmatrix}$ (blue ellipse). The dashed lines are the two eigendirections. Along each, the unit eigenvector is stretched by its eigenvalue, 5 or 2.](../figures/ch15/fig_15_1_unit_circle.png)

![Figure 15.2. The orbit of the vector $(3, 1)'$ under repeated multiplication by a matrix with complex eigenvalues of modulus $0.9$. The orange point is the start. The path turns around the origin at every step and spirals inward, because the eigenvalues have modulus below 1.](../figures/ch15/fig_15_2_spiral.png)

---

## Exercises

### Math Exercises

#### Warm-Up

**15.1.** For $\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 3 & 2 \end{bmatrix}$, find the characteristic polynomial, the eigenvalues, and an eigenvector for each. Write $(3, 2)'$ as a combination of the eigenvectors and use it to compute $\mathbf{A}^3(3, 2)'$. Check by multiplying out.

**15.2.** Let $\mathbf{A} = \begin{bmatrix} 2 & 1 & 5 \\ 0 & 2 & 7 \\ 0 & 0 & -1 \end{bmatrix}$. Give the eigenvalues with their algebraic multiplicities, the geometric multiplicity of each, and say whether $\mathbf{A}$ is diagonalizable.

**15.3.** Find the eigenvalues and eigenvectors of $\begin{bmatrix} 1 & -2 \\ 2 & 1 \end{bmatrix}$ over $\mathbb{C}$. Verify that the eigenvalues are conjugates and that the eigenvectors are conjugates.

**15.4.** The matrix $\mathbf{A} = \begin{bmatrix} 4 & -2 \\ 1 & 1 \end{bmatrix}$ has trace $5$ and determinant $6$. Find its eigenvalues from these two numbers, then find $\mathbf{V}$ and $\boldsymbol{\Lambda}$ and a formula for $\mathbf{A}^k$. Check the formula at $k = 1$.

**15.5.** For $\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 3 & 2 \end{bmatrix}$ verify the Cayley-Hamilton theorem by computing $\mathbf{A}^2 - \operatorname{tr}(\mathbf{A})\mathbf{A} + \det(\mathbf{A})\mathbf{I}$, and use the result to find $\mathbf{A}^{-1}$.

#### Core

**15.6.** (a) Prove that $\mathbf{A}$ and $\mathbf{A}'$ have the same characteristic polynomial, hence the same eigenvalues. (b) Give a $2 \times 2$ example showing that $\mathbf{A}$ and $\mathbf{A}'$ can have different eigenvectors for the same eigenvalue.

**15.7.** Suppose $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ with $\mathbf{v} \ne \mathbf{0}$. (a) Show that $\mathbf{A}^k\mathbf{v} = \lambda^k\mathbf{v}$, and that for any polynomial $q$, $q(\mathbf{A})\mathbf{v} = q(\lambda)\mathbf{v}$. (b) If $\mathbf{A}$ is invertible, show $\lambda \ne 0$ and $\mathbf{A}^{-1}\mathbf{v} = \lambda^{-1}\mathbf{v}$. (c) If $\mathbf{A}^m = \mathbf{O}$ for some $m$, show that $0$ is the only eigenvalue of $\mathbf{A}$.

**15.8.** Let $\lambda_1 \ne \lambda_2$ be eigenvalues of $\mathbf{A}$, and let $\mathcal{B}_1$ and $\mathcal{B}_2$ be bases of the two eigenspaces. Prove that the combined list $\mathcal{B}_1 \cup \mathcal{B}_2$ is linearly independent.

**15.9.** (a) Show that $\begin{bmatrix} a & b \\ 0 & a \end{bmatrix}$ is diagonalizable if and only if $b = 0$. (b) Show that a $2 \times 2$ matrix with a repeated eigenvalue $\lambda$ is diagonalizable if and only if it equals $\lambda\mathbf{I}$.

**15.10.** The sequence $u_0 = 0$, $u_1 = 1$, $u_{k+2} = u_{k+1} + 2u_k$ can be written as $(u_{k+1}, u_k)' = \mathbf{A}(u_k, u_{k-1})'$. Find $\mathbf{A}$, diagonalize it, and derive a closed formula for $u_k$. Check it for $k = 2$ and $k = 3$.

**15.11.** A weather chain has $\mathbf{A} = \begin{bmatrix} 0.7 & 0.2 \\ 0.3 & 0.8 \end{bmatrix}$ acting on column vectors of fractions. Find the eigenvalues and eigenvectors, the limit of $\mathbf{x}_k$ for any start whose entries sum to $1$, and the smallest $k$ for which the first entry of $\mathbf{x}_k$ is within $0.001$ of its limit when $\mathbf{x}_0 = (1, 0)'$.

**15.12.** Find a Schur form $\mathbf{A} = \mathbf{Q}\mathbf{R}\mathbf{Q}'$ with real $\mathbf{Q}$ for $\mathbf{A} = \begin{bmatrix} 1 & 1 \\ -1 & 3 \end{bmatrix}$ by following the proof of Theorem 15.16, starting from the eigenvector $(1, 1)'/\sqrt 2$.

#### Stretch

**15.13.** (a) Prove the Cayley-Hamilton theorem for a diagonalizable matrix directly from $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$, without using Schur's theorem. (b) For $\mathbf{A} = \begin{bmatrix} a & b \\ c & d \end{bmatrix}$, verify by expanding that $\mathbf{A}^2 - (a + d)\mathbf{A} + (ad - bc)\mathbf{I} = \mathbf{O}$, and use it to derive the formula for $\mathbf{A}^{-1}$ when $ad - bc \ne 0$.

**15.14.** Prove that $\mathbf{A}$ is diagonalizable if and only if, for every eigenvalue, the geometric multiplicity equals the algebraic multiplicity. (Use Theorems 15.9, 15.10, and 15.13.)

**15.15.** Let $\mathbf{X}$ be $n \times p$. Prove that $\mathbf{X}'\mathbf{X}$ and $\mathbf{X}\mathbf{X}'$ have the same nonzero eigenvalues. Why does this help when $n$ is much larger than $p$?

**15.16.** Let $\mathbf{B} = \begin{bmatrix} a & b \\ b & d \end{bmatrix}$ be a real symmetric matrix, such as a $2 \times 2$ sample covariance matrix. (a) Show that both eigenvalues are real, and that they are equal only if $\mathbf{B}$ is a multiple of $\mathbf{I}$. (b) Show that eigenvectors for distinct eigenvalues are orthogonal.

### Coding Exercises

**15.C1.** With seed 3, draw 200 random $4 \times 4$ matrices from `rng.normal`. For each, compute `np.linalg.eigvals` and the largest of the quantities $\lvert\operatorname{tr}(\mathbf{A}) - \sum\lambda_i\rvert$ and $\lvert\det(\mathbf{A}) - \prod\lambda_i\rvert$. Print that largest value over all 200 matrices, and the fraction of matrices having at least one non-real eigenvalue.

**15.C2.** Compute $F_{n}$ for $n = 10, 40, 70, 80$ in three ways: the integer recursion, the closed form $(\varphi^n - \psi^n)/\sqrt 5$ in floating point, and `np.linalg.matrix_power` on the Fibonacci matrix (an integer array). Print all three and say where they disagree and why.

**15.C3.** For $\mathbf{A}_\varepsilon = \begin{bmatrix} 1 & 1 \\ 0 & 1 + \varepsilon \end{bmatrix}$ with $\varepsilon = 10^{-1}, 10^{-4}, 10^{-8}$, print `np.linalg.eig` eigenvalues, the angle in degrees between the two eigenvector columns, and `np.linalg.cond(V)`. Explain what happens to diagonalizability as $\varepsilon \to 0$.

---

## What Comes Next

Chapter 16 restricts to real symmetric matrices, the matrices of covariance and of least squares. For them the eigenvalues are real, the eigenvectors can be chosen orthonormal, and the Schur form of this chapter collapses to a diagonal matrix: the spectral theorem. That gives the principal axes of the four-subject data set, and a first algorithm for computing eigenvalues, the power method. Chapter 17 uses the eigenvalues to define positive definite matrices, and Chapter 19 returns to the matrices of this chapter that cannot be diagonalized and builds the Jordan form for them.
