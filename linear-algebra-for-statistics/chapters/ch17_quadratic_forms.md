# Chapter 17: Quadratic Forms and Definiteness

A variance is a sum of squares divided by $n - 1$, so it can never be negative. A covariance matrix holds many variances at once: the diagonal entries are variances of single columns, and every linear combination of the columns has a variance too. A symmetric matrix for which all of those variances come out nonnegative is called nonnegative definite. This chapter explains the property, the quadratic forms that define it, and four ways to test for it.

The same idea measures distance for correlated data. Two exam scores that rise and fall together make a tilted elliptical cloud, and a point 10 units from the center along the long axis is less surprising than one 10 units away across it. A quadratic form built from the sample covariance matrix measures distance in a way that respects the shape of the cloud. By the end of the chapter you will be able to read a quadratic form as a symmetric matrix, test definiteness four ways, bound a ratio of quadratic forms by eigenvalues, and diagonalize two symmetric matrices at once. All data are made up or simulated.

> **Chapter at a Glance**
>
> - **Quadratic forms (§17.1):** $\mathbf{x}'\mathbf{A}\mathbf{x}$ depends only on the symmetric part of $\mathbf{A}$.
> - **Definiteness (§17.2):** $\mathbf{A} \succ \mathbf{O}$ and $\mathbf{A} \succeq \mathbf{O}$ have four tests, and a sample covariance matrix is always $\succeq \mathbf{O}$.
> - **Inertia (§17.3):** Congruent symmetric matrices have the same signs of eigenvalues (Sylvester).
> - **Gram matrices (§17.4):** $\mathbf{A}'\mathbf{A} \succeq \mathbf{O}$, with strict positivity exactly when the columns are independent.
> - **Inequalities (§17.5):** The Rayleigh quotient $r_{\mathbf{A}}(\mathbf{x})$ lies between the extreme eigenvalues.
> - **Two matrices at once (§17.6):** When one of two symmetric matrices is $\succ \mathbf{O}$, both diagonalize together.
> - **Lab (§17.7):** Four tests, ellipses of equal distance, and the Rayleigh quotient in code.

The chapter relies on the spectral theorem of Chapter 16 (a real symmetric $\mathbf{A}$ has real eigenvalues and orthonormal eigenvectors, so $\mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}'$ with $\mathbf{Q}'\mathbf{Q} = \mathbf{I}$), on determinants (Chapter 14), and on $\det(\mathbf{A})$ being the product of the eigenvalues (Chapter 15).

---

## 17.1 Quadratic Forms and the Symmetric Matrix Behind Each One

A linear function of $\mathbf{x}$ is $\mathbf{b}'\mathbf{x}$. The next simplest function multiplies entries of $\mathbf{x}$ in pairs.

**Definition 17.1 (Quadratic form).** For an $n \times n$ real matrix $\mathbf{A}$, the *quadratic form* of $\mathbf{A}$ is the function $q(\mathbf{x}) = \mathbf{x}'\mathbf{A}\mathbf{x}$ on $\mathbb{R}^n$.

Multiplying out gives $\mathbf{x}'\mathbf{A}\mathbf{x} = \sum_{i}\sum_{j} a_{ij}x_ix_j$, a polynomial in which every term has degree two.

**Example 17.2 (From matrix to polynomial and back).** For $\mathbf{A} = \begin{bmatrix} 2 & 4 \\ 2 & 5 \end{bmatrix}$,

$$
\mathbf{x}'\mathbf{A}\mathbf{x} = 2x_1^2 + 4x_1x_2 + 2x_2x_1 + 5x_2^2 = 2x_1^2 + 6x_1x_2 + 5x_2^2
$$

Only the sum $a_{12} + a_{21} = 6$ matters, not how it is split. So $\begin{bmatrix} 2 & 3 \\ 3 & 5 \end{bmatrix}$ and $\begin{bmatrix} 2 & 6 \\ 0 & 5 \end{bmatrix}$ give the same function. Writing the polynomial with the cross term split evenly produces a symmetric matrix, and the next theorem shows that this is the only symmetric choice.

**Theorem 17.3 (The symmetric part).** For every square $\mathbf{A}$, $\mathbf{x}'\mathbf{A}\mathbf{x} = \mathbf{x}'\mathbf{B}\mathbf{x}$ for all $\mathbf{x}$, where $\mathbf{B} = \tfrac12(\mathbf{A} + \mathbf{A}')$. If $\mathbf{C}$ is symmetric and $\mathbf{x}'\mathbf{C}\mathbf{x} = \mathbf{x}'\mathbf{A}\mathbf{x}$ for all $\mathbf{x}$, then $\mathbf{C} = \mathbf{B}$.

*Proof.* The number $\mathbf{x}'\mathbf{A}\mathbf{x}$ is a $1 \times 1$ matrix, so it equals its transpose $\mathbf{x}'\mathbf{A}'\mathbf{x}$. Then $\mathbf{x}'\mathbf{B}\mathbf{x} = \tfrac12\mathbf{x}'\mathbf{A}\mathbf{x} + \tfrac12\mathbf{x}'\mathbf{A}'\mathbf{x} = \mathbf{x}'\mathbf{A}\mathbf{x}$. For uniqueness, let $\mathbf{K} = \mathbf{C} - \mathbf{B}$, which is symmetric with $\mathbf{x}'\mathbf{K}\mathbf{x} = 0$ for all $\mathbf{x}$. Taking $\mathbf{x} = \mathbf{e}_i$ gives $k_{ii} = 0$. Taking $\mathbf{x} = \mathbf{e}_i + \mathbf{e}_j$ gives $0 = k_{ii} + k_{ij} + k_{ji} + k_{jj} = 2k_{ij}$. So $\mathbf{K} = \mathbf{O}$.

$\square$

So each quadratic form has exactly one symmetric matrix behind it, and from now on a quadratic form means $\mathbf{x}'\mathbf{A}\mathbf{x}$ with $\mathbf{A}$ symmetric.

**Example 17.4 (Squared distance for correlated scores).** A made-up sample covariance matrix for two exam scores is $\hat{\boldsymbol{\Sigma}} = \begin{bmatrix} 4 & 2 \\ 2 & 3 \end{bmatrix}$, with determinant $8$ and inverse $\tfrac18\begin{bmatrix} 3 & -2 \\ -2 & 4 \end{bmatrix}$. For a student whose scores sit $u$ and $v$ points from the two means, the squared distance that accounts for correlation (the Mahalanobis distance, squared) is the quadratic form

$$
d^2 = \begin{bmatrix} u & v \end{bmatrix}\hat{\boldsymbol{\Sigma}}^{-1}\begin{bmatrix} u \\ v \end{bmatrix} = \frac{3u^2 - 4uv + 4v^2}{8}
$$

The deviations $(2, 0)$ and $(1, 1)$ give $d^2 = 12/8 = 1.5$ and $d^2 = 3/8 = 0.375$, although their ordinary distances are $2$ and $\sqrt{2}$. The scores are positively correlated, so a student 1 above on both is typical, and one 2 above on one and level on the other is not. Section 17.2 shows that the points with $d^2 = c^2$ form an ellipse, and Figure 17.2 draws it.

Figure 17.1 shows level curves of three forms. The form $2x_1^2 + 2x_1x_2 + 2x_2^2$ has ellipses and is positive away from the origin. The form $x_1^2 + 4x_1x_2 + x_2^2$ has hyperbolas and takes both signs. The form $(x_1 + x_2)^2$ has parallel lines and is zero along a whole line. Section 17.2 names these cases.

![Figure 17.1. Level curves of three quadratic forms. Left: positive definite, with closed ellipses. Middle: indefinite, with hyperbolas; solid curves are positive levels (orange region), dashed curves negative levels (blue region). Right: nonnegative definite but not positive definite, with parallel lines and a whole line (dashed) where the form is zero.](../figures/ch17/fig_17_1_level_curves.png)

---

## 17.2 Positive and Nonnegative Definite Matrices, and Four Tests

**Definition 17.5 (Definiteness).** A symmetric matrix $\mathbf{A}$ is *positive definite*, written $\mathbf{A} \succ \mathbf{O}$, if $\mathbf{x}'\mathbf{A}\mathbf{x} > 0$ for every $\mathbf{x} \ne \mathbf{0}$. It is *nonnegative definite*, written $\mathbf{A} \succeq \mathbf{O}$, if $\mathbf{x}'\mathbf{A}\mathbf{x} \ge 0$ for every $\mathbf{x}$. It is *negative definite* if $-\mathbf{A} \succ \mathbf{O}$, and *indefinite* if the form takes both positive and negative values.

In Figure 17.1 the left matrix is positive definite, the middle one is indefinite, and the right one is nonnegative definite with a nonzero $\mathbf{x}$ at which the form is $0$.

### 17.2.1 Why a Variance Cannot Be Negative

Let $\mathbf{X}$ be an $n \times p$ data matrix with sample covariance matrix $\hat{\boldsymbol{\Sigma}} = \mathbf{X}_c'\mathbf{X}_c/(n-1)$, where $\mathbf{X}_c$ is $\mathbf{X}$ with each column centered (Chapter 10). Row $i$ of $\mathbf{X}_c$ is $(\mathbf{x}_i - \bar{\mathbf{x}})'$, subject $i$'s measurements minus the column means. For weights $\mathbf{z} \in \mathbb{R}^p$, $\mathbf{z}'\mathbf{x}_i$ is a score for subject $i$, such as a weighted total.

**Theorem 17.6 (A sample covariance matrix is nonnegative definite).** For every $\mathbf{z} \in \mathbb{R}^p$, $\mathbf{z}'\hat{\boldsymbol{\Sigma}}\mathbf{z}$ is the sample variance of the scores $\mathbf{z}'\mathbf{x}_1, \dots, \mathbf{z}'\mathbf{x}_n$. Hence $\hat{\boldsymbol{\Sigma}} \succeq \mathbf{O}$. It is positive definite exactly when the columns of $\mathbf{X}_c$ are independent.

*Proof.* The mean of the scores is $\mathbf{z}'\bar{\mathbf{x}}$, so the $i$th centered score is $\mathbf{z}'(\mathbf{x}_i - \bar{\mathbf{x}})$, which is the $i$th entry of $\mathbf{X}_c\mathbf{z}$. Then

$$
\mathbf{z}'\hat{\boldsymbol{\Sigma}}\mathbf{z} = \frac{\mathbf{z}'\mathbf{X}_c'\mathbf{X}_c\mathbf{z}}{n-1} = \frac{(\mathbf{X}_c\mathbf{z})'(\mathbf{X}_c\mathbf{z})}{n-1} = \frac{1}{n-1}\sum_{i=1}^{n}\bigl(\mathbf{z}'(\mathbf{x}_i - \bar{\mathbf{x}})\bigr)^2
$$

and this is the sample variance of the scores, a sum of squares over $n - 1$. So it is at least $0$. It equals $0$ for some $\mathbf{z} \ne \mathbf{0}$ exactly when $\mathbf{X}_c\mathbf{z} = \mathbf{0}$ for some $\mathbf{z} \ne \mathbf{0}$, which says that the columns of $\mathbf{X}_c$ are dependent.

$\square$

A zero variance means that some combination of the columns is constant across subjects.

### 17.2.2 Four Tests

Definition 17.5 asks for a check over all $\mathbf{x}$. The next theorem gives finite tests. Write $\mathbf{A}_{[k]}$ for the leading $k \times k$ block of $\mathbf{A}$ (its first $k$ rows and columns) and $\Delta_k = \det(\mathbf{A}_{[k]})$ for the $k$th *leading principal minor*. Elimination below always means forward elimination without row interchanges, as in Chapter 4.

**Lemma 17.7 (Pivots and leading minors).** Suppose elimination on a square matrix $\mathbf{A}$ has produced the nonzero pivots $d_1, \dots, d_{k-1}$ and arrives at step $k$. Let $u_{kk}$ be the entry in position $(k, k)$ at that moment. Then $\Delta_k = d_1\cdots d_{k-1}u_{kk}$. Consequently all $\Delta_k$ are nonzero exactly when elimination meets $n$ nonzero pivots, and then $d_k = \Delta_k/\Delta_{k-1}$ with $\Delta_0 = 1$.

*Proof.* The first $k - 1$ steps add multiples of rows $j < k$ to later rows. Restricted to the leading $k \times k$ block, they add multiples of earlier rows to later rows, which does not change the determinant (Chapter 14). After these steps the block has zeros below the diagonal in its first $k - 1$ columns, so it is upper triangular with diagonal $d_1, \dots, d_{k-1}, u_{kk}$, and its determinant is the product. For the second claim, if all $\Delta_k \ne 0$ then by induction $u_{kk} = \Delta_k/(d_1\cdots d_{k-1}) \ne 0$ at every step, so $d_k = u_{kk}$ is a pivot. Conversely, nonzero pivots give $\Delta_k = d_1\cdots d_k \ne 0$.

$\square$

**Theorem 17.8 (Four tests for positive definiteness).** For a symmetric $n \times n$ matrix $\mathbf{A}$ the following are equivalent.

1. $\mathbf{A} \succ \mathbf{O}$.
2. All eigenvalues of $\mathbf{A}$ are positive.
3. Elimination produces $n$ positive pivots (equivalently, $\mathbf{A} = \mathbf{L}_1\mathbf{D}\mathbf{L}_1'$ with $\mathbf{L}_1$ unit lower triangular and $\mathbf{D}$ a diagonal matrix with positive diagonal).
4. All leading principal minors $\Delta_1, \dots, \Delta_n$ are positive.
5. $\mathbf{A}$ has a Cholesky factorization $\mathbf{A} = \mathbf{L}\mathbf{L}'$ ($\mathbf{L}$ lower triangular with positive diagonal).

*Proof.* We prove $1 \Leftrightarrow 2$ and then the cycle $1 \Rightarrow 4 \Rightarrow 3 \Rightarrow 5 \Rightarrow 1$.

$1 \Leftrightarrow 2$. Write $\mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}'$ (spectral theorem) and put $\mathbf{y} = \mathbf{Q}'\mathbf{x}$, so that $\mathbf{x}'\mathbf{A}\mathbf{x} = \mathbf{y}'\boldsymbol{\Lambda}\mathbf{y} = \sum_i\lambda_iy_i^2$. Since $\mathbf{Q}$ is invertible, $\mathbf{x} \ne \mathbf{0}$ exactly when $\mathbf{y} \ne \mathbf{0}$. If all $\lambda_i > 0$, the sum is positive for $\mathbf{y} \ne \mathbf{0}$. If some $\lambda_i \le 0$, take $\mathbf{y} = \mathbf{e}_i$, which gives $\mathbf{x}'\mathbf{A}\mathbf{x} = \lambda_i \le 0$.

$1 \Rightarrow 4$. Take $\mathbf{x} = (\mathbf{x}_1', \mathbf{0}')'$ with $\mathbf{x}_1 \in \mathbb{R}^k$ nonzero. Then $\mathbf{x}'\mathbf{A}\mathbf{x} = \mathbf{x}_1'\mathbf{A}_{[k]}\mathbf{x}_1 > 0$, so $\mathbf{A}_{[k]} \succ \mathbf{O}$. By $1 \Rightarrow 2$ applied to $\mathbf{A}_{[k]}$, its eigenvalues are positive, and $\Delta_k$ is their product (Chapter 15), hence positive.

$4 \Rightarrow 3$. By Lemma 17.7, elimination meets nonzero pivots with $d_k = \Delta_k/\Delta_{k-1} > 0$. Then $\mathbf{A} = \mathbf{L}_1\mathbf{D}\mathbf{L}_1'$ by the LDL' theorem for symmetric matrices in Chapter 4.

$3 \Rightarrow 5$. This is the Cholesky theorem of Chapter 4, with $\mathbf{L} = \mathbf{L}_1\mathbf{D}^{1/2}$.

$5 \Rightarrow 1$. For $\mathbf{x} \ne \mathbf{0}$, $\mathbf{x}'\mathbf{L}\mathbf{L}'\mathbf{x} = \lVert\mathbf{L}'\mathbf{x}\rVert^2$. The matrix $\mathbf{L}'$ is invertible (positive diagonal), so $\mathbf{L}'\mathbf{x} \ne \mathbf{0}$ and the squared length is positive.

$\square$

A symmetric matrix with a zero or negative pivot has no Cholesky factorization (as Chapter 4 promised): a factorization would give $\mathbf{A} \succ \mathbf{O}$ by $5 \Rightarrow 1$, and then all pivots would be positive. A failed Cholesky attempt is therefore a valid test. Also, the identity $\mathbf{A} = \mathbf{L}_1\mathbf{D}\mathbf{L}_1'$ writes the form as a sum of squares: with $\mathbf{y} = \mathbf{L}_1'\mathbf{x}$, $\mathbf{x}'\mathbf{A}\mathbf{x} = \sum_i d_iy_i^2$. For Example 17.2 the pivots are $2$ and $\tfrac12$, and $2x_1^2 + 6x_1x_2 + 5x_2^2 = 2(x_1 + \tfrac32x_2)^2 + \tfrac12x_2^2$, which is "completing the square" done by elimination.

**Example 17.9 (The tests by hand).** Take $\mathbf{A} = \begin{bmatrix} 4 & 2 & 2 \\ 2 & 5 & 3 \\ 2 & 3 & 11 \end{bmatrix}$ from Chapter 4, with pivots $4, 4, 9$. The leading minors are $\Delta_1 = 4$, $\Delta_2 = 20 - 4 = 16$, $\Delta_3 = 144$, and indeed $16/4 = 4$ and $144/16 = 9$. The Cholesky factor has diagonal $\sqrt{4}, \sqrt{4}, \sqrt{9}$:

$$
\mathbf{L} = \begin{bmatrix} 2 & 0 & 0 \\ 1 & 2 & 0 \\ 1 & 1 & 3 \end{bmatrix}, \qquad
\mathbf{L}\mathbf{L}' = \begin{bmatrix} 4 & 2 & 2 \\ 2 & 5 & 3 \\ 2 & 3 & 11 \end{bmatrix}
$$

### 17.2.3 Ellipses of Equal Distance

**Theorem 17.10 (Level sets of a positive definite form).** Let $\mathbf{W} \succ \mathbf{O}$ be $2 \times 2$ (or $n \times n$) with $\mathbf{W} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}'$, let $\mathbf{m}$ be a point, and let $c > 0$. The set $\{\mathbf{x} : (\mathbf{x} - \mathbf{m})'\mathbf{W}^{-1}(\mathbf{x} - \mathbf{m}) = c^2\}$ is an ellipse (ellipsoid) centered at $\mathbf{m}$, with axes along the eigenvectors $\mathbf{q}_i$ and half-lengths $c\sqrt{\lambda_i}$.

*Proof.* From $\mathbf{W} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}'$ we get $\mathbf{W}^{-1} = \mathbf{Q}\boldsymbol{\Lambda}^{-1}\mathbf{Q}'$ (all $\lambda_i > 0$ by Theorem 17.8, and $\mathbf{Q}^{-1} = \mathbf{Q}'$). Put $\mathbf{y} = \mathbf{Q}'(\mathbf{x} - \mathbf{m})$, the coordinates of $\mathbf{x} - \mathbf{m}$ along the $\mathbf{q}_i$. The equation becomes $\sum_iy_i^2/\lambda_i = c^2$, which is an ellipse with half-length $c\sqrt{\lambda_i}$ along axis $i$. Because $\mathbf{Q}$ preserves lengths and angles, the same shape sits in the original coordinates.

$\square$

![Figure 17.2. Simulated exam scores with their sample mean (cross), and the sets where the distance $d$ of Example 17.4 equals 1 and 2 (ellipses). The circle and the square are both 9 points from the mean, the circle along the long axis and the square across it. Their values of $d$ are $0.78$ and $1.36$.](../figures/ch17/fig_17_2_ellipses.png)

---

## 17.3 Congruence and Sylvester's Law of Inertia

Changing variables by $\mathbf{x} = \mathbf{S}\mathbf{y}$ with $\mathbf{S}$ invertible turns $\mathbf{x}'\mathbf{A}\mathbf{x}$ into $\mathbf{y}'(\mathbf{S}'\mathbf{A}\mathbf{S})\mathbf{y}$. The same function has a new matrix, and one asks what survives.

**Definition 17.11 (Congruence and inertia).** Symmetric matrices $\mathbf{A}$ and $\mathbf{B}$ are *congruent* if $\mathbf{B} = \mathbf{S}'\mathbf{A}\mathbf{S}$ for an invertible $\mathbf{S}$. The *inertia* of a symmetric $\mathbf{A}$ is the triple $\operatorname{In}(\mathbf{A}) = (n_+, n_-, n_0)$, where $n_+$, $n_-$, and $n_0$ count its positive, negative, and zero eigenvalues (with multiplicity).

Congruence changes eigenvalues, but the signs survive.

**Theorem 17.12 (Sylvester's law of inertia).** If symmetric $\mathbf{A}$ and $\mathbf{B}$ are congruent, then $\operatorname{In}(\mathbf{A}) = \operatorname{In}(\mathbf{B})$.

*Proof.* We first show that $n_+(\mathbf{A})$ is the largest dimension of a subspace $\mathcal{W}$ on which $\mathbf{x}'\mathbf{A}\mathbf{x} > 0$ for every nonzero $\mathbf{x}$ in $\mathcal{W}$. Let $\mathbf{q}_1, \dots, \mathbf{q}_n$ be orthonormal eigenvectors with the positive eigenvalues first, $\lambda_1, \dots, \lambda_{p}$ ($p = n_+$). The span of $\mathbf{q}_1, \dots, \mathbf{q}_p$ has dimension $p$, and on it $\mathbf{x}'\mathbf{A}\mathbf{x} = \sum_{i \le p}\lambda_ic_i^2 > 0$ for $\mathbf{x} = \sum c_i\mathbf{q}_i \ne \mathbf{0}$. Now let $\mathcal{W}$ have dimension greater than $p$. The span $\mathcal{T}$ of $\mathbf{q}_{p+1}, \dots, \mathbf{q}_n$ has dimension $n - p$, and $\dim(\mathcal{W}) + \dim(\mathcal{T}) > n$, so by the dimension formula for a sum of subspaces $\mathcal{W} \cap \mathcal{T}$ contains a nonzero $\mathbf{x}$. For it, $\mathbf{x}'\mathbf{A}\mathbf{x} = \sum_{i > p}\lambda_ic_i^2 \le 0$, so $\mathcal{W}$ is not positive for $\mathbf{A}$.

Now let $\mathbf{B} = \mathbf{S}'\mathbf{A}\mathbf{S}$. If $\mathcal{W}$ is a subspace positive for $\mathbf{B}$, then $\mathbf{S}\mathcal{W}$ is a subspace of the same dimension ($\mathbf{S}$ is invertible) that is positive for $\mathbf{A}$, because $\mathbf{x}'\mathbf{B}\mathbf{x} = (\mathbf{S}\mathbf{x})'\mathbf{A}(\mathbf{S}\mathbf{x})$. So $n_+(\mathbf{B}) \le n_+(\mathbf{A})$. Since $\mathbf{A} = (\mathbf{S}^{-1})'\mathbf{B}\mathbf{S}^{-1}$, the reverse inequality holds too. Applying this to $-\mathbf{A}$ and $-\mathbf{B}$ gives $n_-(\mathbf{A}) = n_-(\mathbf{B})$, and $n_0 = n - n_+ - n_-$.

$\square$

If a symmetric $\mathbf{A}$ has an LDL' factorization $\mathbf{A} = \mathbf{L}_1\mathbf{D}\mathbf{L}_1'$ with nonzero pivots, then $\mathbf{A}$ is congruent to $\mathbf{D}$ (take $\mathbf{S} = \mathbf{L}_1'$), so $\operatorname{In}(\mathbf{A})$ counts the positive and negative pivots. The pivots are not the eigenvalues, but their signs match.

**Example 17.13.** Let $\mathbf{A} = \begin{bmatrix} 1 & 2 & 0 \\ 2 & 1 & 0 \\ 0 & 0 & -4 \end{bmatrix}$. Elimination gives pivots $1, -3, -4$, so $\operatorname{In}(\mathbf{A}) = (1, 2, 0)$. The eigenvalues are those of $\begin{bmatrix} 1 & 2 \\ 2 & 1 \end{bmatrix}$, namely $3$ and $-1$, together with $-4$: one positive and two negative, in agreement.

A symmetric matrix is positive definite exactly when $\operatorname{In}(\mathbf{A}) = (n, 0, 0)$, and nonnegative definite exactly when $n_- = 0$.

---

## 17.4 Nonnegative Definite Matrices, Minors, and Gram Matrices

Chapter 9 called $\mathbf{A}'\mathbf{A}$ the Gram matrix of the columns of $\mathbf{A}$ and showed that $\mathcal{N}(\mathbf{A}'\mathbf{A}) = \mathcal{N}(\mathbf{A})$. We now place it in the definiteness picture.

**Theorem 17.14 (Gram matrices).** Let $\mathbf{A}$ be a real $m \times n$ matrix. Then $\mathbf{A}'\mathbf{A} \succeq \mathbf{O}$, and $\mathbf{A}'\mathbf{A} \succ \mathbf{O}$ exactly when the columns of $\mathbf{A}$ are independent. Conversely, if $\mathbf{W} \succeq \mathbf{O}$ then $\mathbf{W} = \mathbf{B}'\mathbf{B}$ for some $\mathbf{B}$ (one choice is $\mathbf{B} = \mathbf{W}^{1/2}$, from Chapter 16). Finally, when $\mathbf{W} \succeq \mathbf{O}$, $\mathbf{x}'\mathbf{W}\mathbf{x} = 0$ implies $\mathbf{W}\mathbf{x} = \mathbf{0}$.

*Proof.* $\mathbf{x}'\mathbf{A}'\mathbf{A}\mathbf{x} = \lVert\mathbf{A}\mathbf{x}\rVert^2 \ge 0$, with equality exactly when $\mathbf{A}\mathbf{x} = \mathbf{0}$. So the form is positive for all nonzero $\mathbf{x}$ exactly when $\mathcal{N}(\mathbf{A}) = \{\mathbf{0}\}$, which is independence of the columns. For the converse, if $\mathbf{W} \succeq \mathbf{O}$ then its eigenvalues are nonnegative (as in the proof of $1 \Leftrightarrow 2$ above, with $\ge$ in place of $>$), and $\mathbf{W}^{1/2} = \mathbf{Q}\boldsymbol{\Lambda}^{1/2}\mathbf{Q}'$ is symmetric with $(\mathbf{W}^{1/2})'\mathbf{W}^{1/2} = \mathbf{W}$. Finally, with $\mathbf{W} = \mathbf{B}'\mathbf{B}$, $\mathbf{x}'\mathbf{W}\mathbf{x} = \lVert\mathbf{B}\mathbf{x}\rVert^2 = 0$ gives $\mathbf{B}\mathbf{x} = \mathbf{0}$ and hence $\mathbf{W}\mathbf{x} = \mathbf{B}'\mathbf{B}\mathbf{x} = \mathbf{0}$.

$\square$

So the nonnegative definite matrices are the Gram matrices, and the sample covariance matrix of Theorem 17.6 is the Gram matrix of the centered columns divided by $n - 1$. In regression, $\mathbf{X}'\mathbf{X}$ is positive definite exactly when the design has independent columns. If $\mathbf{X}\mathbf{b} = \mathbf{0}$, then $\mathbf{b}$ is an eigenvector of $\mathbf{X}'\mathbf{X}$ with eigenvalue $0$, and an eigenvalue near $0$ marks a nearly redundant combination of predictors, the instability met in Chapter 10.

**Principal minors.** A *principal minor* is the determinant of a submatrix with the same set of rows and columns kept.

**Theorem 17.15 (Minors for nonnegative definiteness).** A symmetric $\mathbf{A}$ satisfies $\mathbf{A} \succeq \mathbf{O}$ exactly when every principal minor (not only the leading ones) is nonnegative.

*Proof.* If $\mathbf{A} \succeq \mathbf{O}$, every principal submatrix $\mathbf{A}_T$ satisfies $\mathbf{x}'\mathbf{A}_T\mathbf{x} = \mathbf{y}'\mathbf{A}\mathbf{y} \ge 0$ (extend $\mathbf{x}$ by zeros to $\mathbf{y}$), so its eigenvalues are nonnegative and so is its determinant. Conversely, expand $\det(\mathbf{A} + t\mathbf{I})$ by multilinearity in the columns, where column $j$ is $\mathbf{a}_{\ast j} + t\mathbf{e}_j$. Choosing $t\mathbf{e}_j$ for the columns in a set $T$ and $\mathbf{a}_{\ast j}$ for the others, and expanding along the columns $\mathbf{e}_j$, gives $t^{\lvert T\rvert}$ times the principal minor outside $T$. So $\det(\mathbf{A} + t\mathbf{I}) = \sum_{k=0}^{n}t^{n-k}E_k$ with $E_k$ the sum of the $k \times k$ principal minors and $E_0 = 1$. If all principal minors are nonnegative then $\det(\mathbf{A} + t\mathbf{I}) \ge t^n > 0$ for every $t > 0$. If $\mathbf{A}$ had an eigenvalue $\lambda < 0$, then $t = -\lambda$ would give $\det(\mathbf{A} + t\mathbf{I}) = 0$. So all eigenvalues are nonnegative.

$\square$

**Example 17.16 (Leading minors are not enough).** For $\mathbf{A} = \begin{bmatrix} 0 & 0 \\ 0 & -1 \end{bmatrix}$ the leading minors are $0$ and $0$, but $\mathbf{e}_2'\mathbf{A}\mathbf{e}_2 = -1$, so $\mathbf{A}$ is not nonnegative definite. The principal minor $-1$ from the second row and column catches it. More generally, unlike Theorem 17.8 for $\succ \mathbf{O}$, naive pivots without row swaps fail for $\succeq \mathbf{O}$ (even $\begin{bmatrix} 0 & 0 \\ 0 & 1 \end{bmatrix}$ has a zero first pivot), and Cholesky $\mathbf{L}\mathbf{L}'$ exists only with $l_{ii} \ge 0$ allowed and is no longer unique; the reliable tests for $\succeq \mathbf{O}$ are eigenvalues $\ge 0$, all principal minors $\ge 0$, and $\mathbf{A} = \mathbf{B}'\mathbf{B}$.

Principal minors of size 1 and 2 have a familiar meaning. For $\mathbf{W} \succeq \mathbf{O}$, the $1 \times 1$ minors give $w_{ii} \ge 0$, so variances are nonnegative, and the $2 \times 2$ minors give $w_{ii}w_{jj} - w_{ij}^2 \ge 0$, that is, $\lvert w_{ij}\rvert \le \sqrt{w_{ii}w_{jj}}$. Applied to a sample covariance matrix, this is the statement that a sample correlation lies in $[-1, 1]$.

---

## 17.5 Inequalities: The Rayleigh Quotient, Cauchy-Schwarz, and Other Bounds

How large can $\mathbf{x}'\mathbf{A}\mathbf{x}$ be for vectors of a given length? Doubling $\mathbf{x}$ quadruples the form, so we divide by $\mathbf{x}'\mathbf{x}$.

**Definition 17.17 (Rayleigh quotient).** For a symmetric $\mathbf{A}$ and $\mathbf{x} \ne \mathbf{0}$, the *Rayleigh quotient* is $r_{\mathbf{A}}(\mathbf{x}) = \dfrac{\mathbf{x}'\mathbf{A}\mathbf{x}}{\mathbf{x}'\mathbf{x}}$.

It does not change when $\mathbf{x}$ is rescaled, so it is the value of the form on the unit vector in the direction of $\mathbf{x}$. At an eigenvector, $r_{\mathbf{A}}(\mathbf{v}) = \lambda\mathbf{v}'\mathbf{v}/\mathbf{v}'\mathbf{v} = \lambda$.

**Theorem 17.18 (Rayleigh bounds).** Let $\mathbf{A}$ be symmetric with eigenvalues $\lambda_{\min} = \lambda_n \le \cdots \le \lambda_1 = \lambda_{\max}$ and orthonormal eigenvectors $\mathbf{q}_1, \dots, \mathbf{q}_n$. For all $\mathbf{x} \ne \mathbf{0}$,

$$
\lambda_{\min} \le r_{\mathbf{A}}(\mathbf{x}) \le \lambda_{\max}
$$

and $r_{\mathbf{A}}(\mathbf{x}) = \lambda_{\max}$ exactly when $\mathbf{x}$ is an eigenvector for $\lambda_{\max}$ (similarly for $\lambda_{\min}$).

*Proof.* Write $\mathbf{x} = \sum_ic_i\mathbf{q}_i$ with $c_i = \mathbf{q}_i'\mathbf{x}$. By orthonormality, $\mathbf{x}'\mathbf{x} = \sum_ic_i^2$ and $\mathbf{x}'\mathbf{A}\mathbf{x} = \sum_i\lambda_ic_i^2$. Then

$$
r_{\mathbf{A}}(\mathbf{x}) = \sum_{i}\frac{c_i^2}{\sum_jc_j^2}\,\lambda_i
$$

a weighted average of the eigenvalues with weights that are nonnegative and add to $1$. A weighted average lies between the smallest and largest value. It equals $\lambda_{\max}$ only if all the weight sits on indices with $\lambda_i = \lambda_{\max}$, that is, $\mathbf{x}$ lies in that eigenspace.

$\square$

So the largest value of the form on unit vectors is $\lambda_{\max}$, attained at a top eigenvector. For a sample covariance matrix, $\mathbf{z}'\hat{\boldsymbol{\Sigma}}\mathbf{z}$ with $\lVert\mathbf{z}\rVert = 1$ is the sample variance of the scores $\mathbf{z}'\mathbf{x}_i$ (Theorem 17.6). So the direction of greatest sample variance is a top eigenvector, with variance $\lambda_{\max}$, which is why Chapter 16 could read principal axes off the eigenvectors.

**Theorem 17.19 (Cauchy-Schwarz for a nonnegative definite matrix).** If $\mathbf{A} \succeq \mathbf{O}$, then $(\mathbf{x}'\mathbf{A}\mathbf{y})^2 \le (\mathbf{x}'\mathbf{A}\mathbf{x})(\mathbf{y}'\mathbf{A}\mathbf{y})$. If also $\mathbf{A} \succ \mathbf{O}$, then $(\mathbf{x}'\mathbf{y})^2 \le (\mathbf{x}'\mathbf{A}\mathbf{x})(\mathbf{y}'\mathbf{A}^{-1}\mathbf{y})$.

*Proof.* For every real $t$, $0 \le (\mathbf{x} + t\mathbf{y})'\mathbf{A}(\mathbf{x} + t\mathbf{y}) = \mathbf{x}'\mathbf{A}\mathbf{x} + 2t\,\mathbf{x}'\mathbf{A}\mathbf{y} + t^2\mathbf{y}'\mathbf{A}\mathbf{y}$, using symmetry. A quadratic in $t$ that is never negative has discriminant at most $0$, so $4(\mathbf{x}'\mathbf{A}\mathbf{y})^2 - 4(\mathbf{x}'\mathbf{A}\mathbf{x})(\mathbf{y}'\mathbf{A}\mathbf{y}) \le 0$. (If $\mathbf{y}'\mathbf{A}\mathbf{y} = 0$, the expression is linear in $t$ and never negative, so its slope $\mathbf{x}'\mathbf{A}\mathbf{y}$ is $0$.) For the second claim, apply the first inequality with $\mathbf{A}$ replaced by $\mathbf{I}$ to the vectors $\mathbf{A}^{1/2}\mathbf{x}$ and $\mathbf{A}^{-1/2}\mathbf{y}$, whose dot product is $\mathbf{x}'\mathbf{y}$.

$\square$

The case $\mathbf{A} = \mathbf{I}$ is the Cauchy-Schwarz inequality of Chapter 1.

---

## 17.6 Simultaneous Diagonalization and the Generalized Eigenvalue Problem

A symmetric matrix can be diagonalized by an orthogonal change of coordinates. Two symmetric matrices usually cannot be diagonalized by the same orthogonal matrix, but a congruence by an invertible matrix can diagonalize both when one of them is positive definite.

**Definition 17.20 (Generalized eigenvalue problem).** For symmetric $\mathbf{A}$ and $\mathbf{B} \succ \mathbf{O}$, a number $\lambda$ and a vector $\mathbf{s} \ne \mathbf{0}$ solve the *generalized eigenvalue problem* if $\mathbf{A}\mathbf{s} = \lambda\mathbf{B}\mathbf{s}$.

The condition is $\det(\mathbf{A} - \lambda\mathbf{B}) = 0$. When $\mathbf{B} = \mathbf{I}$ it is the ordinary eigenvalue problem.

**Theorem 17.21 (Simultaneous diagonalization).** Let $\mathbf{A}$ be symmetric and $\mathbf{B} \succ \mathbf{O}$. There is an invertible $\mathbf{S}$ with

$$
\mathbf{S}'\mathbf{B}\mathbf{S} = \mathbf{I}, \qquad \mathbf{S}'\mathbf{A}\mathbf{S} = \boldsymbol{\Lambda} = \operatorname{diag}(\lambda_1, \dots, \lambda_n)
$$

The numbers $\lambda_i$ are real, and the columns $\mathbf{s}_i$ of $\mathbf{S}$ solve $\mathbf{A}\mathbf{s}_i = \lambda_i\mathbf{B}\mathbf{s}_i$. Moreover, for $\mathbf{x} \ne \mathbf{0}$, $\lambda_{\min} \le \mathbf{x}'\mathbf{A}\mathbf{x}/\mathbf{x}'\mathbf{B}\mathbf{x} \le \lambda_{\max}$.

*Proof.* Let $\mathbf{C} = \mathbf{B}^{-1/2}\mathbf{A}\mathbf{B}^{-1/2}$, which is symmetric (here $\mathbf{B}^{-1/2}$ is the inverse of the symmetric square root of Chapter 16). Write $\mathbf{C} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}'$ and put $\mathbf{S} = \mathbf{B}^{-1/2}\mathbf{Q}$. Then $\mathbf{S}'\mathbf{B}\mathbf{S} = \mathbf{Q}'\mathbf{B}^{-1/2}\mathbf{B}\mathbf{B}^{-1/2}\mathbf{Q} = \mathbf{Q}'\mathbf{Q} = \mathbf{I}$ and $\mathbf{S}'\mathbf{A}\mathbf{S} = \mathbf{Q}'\mathbf{C}\mathbf{Q} = \boldsymbol{\Lambda}$. From $\mathbf{S}'\mathbf{A}\mathbf{S} = \boldsymbol{\Lambda} = \boldsymbol{\Lambda}\mathbf{S}'\mathbf{B}\mathbf{S}$ and the invertibility of $\mathbf{S}'$ we get $\mathbf{A}\mathbf{S} = \mathbf{B}\mathbf{S}\boldsymbol{\Lambda}$, which is the column statement. For the bound, set $\mathbf{y} = \mathbf{S}^{-1}\mathbf{x}$. Then $\mathbf{x}'\mathbf{A}\mathbf{x} = \sum_i\lambda_iy_i^2$ and $\mathbf{x}'\mathbf{B}\mathbf{x} = \sum_iy_i^2$, and the ratio is a weighted average of the $\lambda_i$, as in Theorem 17.18.

$\square$

**Example 17.22.** Take $\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 1 & 1 \end{bmatrix}$ and $\mathbf{B} = \begin{bmatrix} 2 & 0 \\ 0 & 1 \end{bmatrix}$. Then $\det(\mathbf{A} - \lambda\mathbf{B}) = (2 - 2\lambda)(1 - \lambda) - 1 = 2(1 - \lambda)^2 - 1$, which vanishes at $\lambda = 1 \pm \tfrac{\sqrt2}{2}$. For $\lambda = 1 + \tfrac{\sqrt2}{2}$ the first row of $(\mathbf{A} - \lambda\mathbf{B})\mathbf{s} = \mathbf{0}$ gives $(2 - 2\lambda)s_1 + s_2 = 0$, so $\mathbf{s} \propto (1, \sqrt2)'$, and for the other eigenvalue $\mathbf{s} \propto (1, -\sqrt2)'$. Each has $\mathbf{s}'\mathbf{B}\mathbf{s} = 2 + 2 = 4$, so dividing by $2$ gives

$$
\mathbf{S} = \begin{bmatrix} \tfrac12 & \tfrac12 \\ \tfrac{\sqrt2}{2} & -\tfrac{\sqrt2}{2} \end{bmatrix}, \qquad \mathbf{S}'\mathbf{B}\mathbf{S} = \mathbf{I}
$$

and $\mathbf{S}'\mathbf{A}\mathbf{S}$ is diagonal with entries $1 \pm \tfrac{\sqrt2}{2}$. The lab checks these. Software usually replaces $\mathbf{B}^{1/2}$ by the Cholesky factor, with $\mathbf{C} = \mathbf{L}^{-1}\mathbf{A}(\mathbf{L}')^{-1}$ for $\mathbf{B} = \mathbf{L}\mathbf{L}'$.

**Statistics link.** To separate two groups with a weighted score $\mathbf{z}'\mathbf{x}$, one wants the spread of the group means (matrix $\mathbf{A}$) large relative to the spread within groups (matrix $\mathbf{B} \succ \mathbf{O}$). By Theorem 17.21 the ratio $\mathbf{z}'\mathbf{A}\mathbf{z}/\mathbf{z}'\mathbf{B}\mathbf{z}$ has maximum $\lambda_{\max}$, reached at $\mathbf{z} = \mathbf{s}_1$.

---

## 17.7 Python Lab: Testing Definiteness, Plotting Ellipses, and the Rayleigh Quotient

The first block builds the four tests of Theorem 17.8 and applies them to the matrix of Example 17.9, a singular Gram matrix, and the matrix of Example 17.13, then compares pivot signs with the inertia.

```python
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.set_printoptions(precision=3, suppress=True)
rng = np.random.default_rng(17)


def pivots(A):
    """Pivots by elimination without interchanges; None if one is 0."""
    U = A.astype(float).copy()
    d = []
    for j in range(len(U)):
        if abs(U[j, j]) < 1e-12:
            return None
        d.append(U[j, j])
        for i in range(j + 1, len(U)):
            U[i, :] -= (U[i, j] / U[j, j]) * U[j, :]
    return np.array(d)


def four_tests(A):
    eig = np.linalg.eigvalsh(A).min() > 1e-12
    d = pivots(A)
    piv = d is not None and bool(np.all(d > 0))
    minors = all(np.linalg.det(A[:k, :k]) > 1e-12
                 for k in range(1, len(A) + 1))
    try:
        np.linalg.cholesky(A)
        chol = True
    except np.linalg.LinAlgError:
        chol = False
    return eig, piv, minors, chol


A_pd = np.array([[4, 2, 2], [2, 5, 3], [2, 3, 11]])
B2 = np.array([[1., 2., 0.], [0., 1., 1.]])
A_semi = B2.T @ B2
A_ind = np.array([[1, 2, 0], [2, 1, 0], [0, 0, -4]])
for name, A in [("pd", A_pd), ("semi", A_semi), ("indef", A_ind)]:
    print(name, four_tests(A), np.linalg.eigvalsh(A))

d = pivots(A_ind)
ev = np.linalg.eigvalsh(A_ind)
print("pivots", d, "| positive/negative:", (d > 0).sum(), (d < 0).sum())
print("eigenvalue signs:", (ev > 0).sum(), (ev < 0).sum())
print("Cholesky factor of A_pd:\n", np.linalg.cholesky(A_pd))
```

All four tests pass for the first matrix and fail for the other two, and the pivots $1, -3, -4$ of the third match its eigenvalue signs (one positive, two negative).

The next block draws the figures. Figure 17.2 simulates 150 pairs of exam scores from a known covariance matrix (simulated data), computes the sample covariance matrix and the distance $d$ of Example 17.4, and draws the sets $d = 1$ and $d = 2$ from Theorem 17.10.

```python
x1, x2 = np.meshgrid(np.linspace(-2, 2, 200), np.linspace(-2, 2, 200))
forms = [("positive definite", np.array([[2, 1], [1, 2]])),
         ("indefinite", np.array([[1, 2], [2, 1]])),
         ("nonnegative definite", np.array([[1, 1], [1, 1]]))]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
for ax, (title, M) in zip(axes, forms):
    q = (M[0, 0] * x1**2 + 2 * M[0, 1] * x1 * x2 + M[1, 1] * x2**2)
    if title == "indefinite":
        ax.contourf(x1, x2, q, levels=[-99, 0, 99],
                    colors=["#cfe3f5", "#fbe0c3"])
    ax.contour(x1, x2, q, levels=[-3, -1, 1, 3, 6],
               colors=["#0072B2"])
    if title == "nonnegative definite":
        ax.plot([-2, 2], [2, -2], "--", color="gray")
    ax.set_title(title)
    ax.set_aspect("equal")
fig.tight_layout()
fig.savefig("figures/ch17/fig_17_1_level_curves.png", dpi=150)

L = np.array([[10.0, 0.0], [6.0, 8.0]])
scores = rng.standard_normal((150, 2)) @ L.T + np.array([70.0, 65.0])
m = scores.mean(axis=0)
S = np.cov(scores, rowvar=False)
lam, Q = np.linalg.eigh(S)
print("sample covariance:\n", S, "\neigenvalues", lam)


def dist(P):
    D = P - m
    # einsum evaluates (D @ inv(S) * D).sum(axis=1): d_i' S^{-1} d_i per row
    return np.sqrt(np.einsum("ij,jk,ik->i", D, np.linalg.inv(S), D))


t = np.linspace(0, 2 * np.pi, 200)
circle = np.vstack([np.cos(t), np.sin(t)])
fig, ax = plt.subplots(figsize=(5.2, 5))
ax.scatter(scores[:, 0], scores[:, 1], s=8, color="gray", alpha=0.6)
for c in (1, 2):
    E = m.reshape(-1, 1) + Q @ (c * np.sqrt(lam)[:, None] * circle)
    ax.plot(E[0], E[1], color="#0072B2")
ax.plot(*m, "k+", markersize=12)
along = m + 9 * Q[:, 1]
across = m + 9 * Q[:, 0]
ax.plot(*along, "o", color="#D55E00")
ax.plot(*across, "s", color="#D55E00")
print("distance d at the two points:", dist(np.vstack([along, across])))
ax.set_aspect("equal")
ax.set_xlabel("score 1")
ax.set_ylabel("score 2")
fig.tight_layout()
fig.savefig("figures/ch17/fig_17_2_ellipses.png", dpi=150)
```

The last block checks Theorem 17.18 (random vectors stay inside $[\lambda_{\min}, \lambda_{\max}]$, and iterating $\mathbf{x} \leftarrow \mathbf{A}\mathbf{x}$ finds the top) and Example 17.22.

```python
M = rng.standard_normal((5, 5))
M = (M + M.T) / 2
w = np.linalg.eigvalsh(M)
V = rng.standard_normal((5, 100000))
r = np.einsum("ij,ij->j", V, M @ V) / np.einsum("ij,ij->j", V, V)
print("eigenvalue range", w[0], w[-1])
print("Rayleigh range  ", r.min(), r.max())
P = M + 4 * np.eye(5)
x = rng.standard_normal(5)
for _ in range(100):
    x = P @ x
    x /= np.linalg.norm(x)
print("iteration r:", x @ M @ x, "vs lambda_max:", w[-1])

A = np.array([[2.0, 1.0], [1.0, 1.0]])
B = np.diag([2.0, 1.0])
s = np.array([[0.5, 0.5], [np.sqrt(2) / 2, -np.sqrt(2) / 2]])
print(s.T @ A @ s, 1 + np.sqrt(2) / 2, 1 - np.sqrt(2) / 2)
```

The random quotients stay inside the eigenvalue range, and the iteration reproduces $\lambda_{\max}$.

---

## Exercises

### Math Exercises

#### Warm-Up

**17.1.** Find the symmetric matrix of $q(\mathbf{x}) = 3x_1^2 - 4x_1x_2 + 5x_2^2 + 2x_2x_3 + x_3^2$, and an upper triangular matrix with the same quadratic form.

**17.2.** For $\mathbf{A} = \begin{bmatrix} 2 & -1 & 0 \\ -1 & 2 & -1 \\ 0 & -1 & 2 \end{bmatrix}$, find the pivots and the leading minors, and write $\mathbf{x}'\mathbf{A}\mathbf{x}$ as a sum of squares with positive weights.

**17.3.** Show that $\begin{bmatrix} 1 & 2 \\ 2 & 3 \end{bmatrix}$ is indefinite by finding its pivots, and find a vector $\mathbf{x}$ with $\mathbf{x}'\mathbf{A}\mathbf{x} < 0$.

**17.4.** For which values of $c$ is $\begin{bmatrix} 1 & c \\ c & 4 \end{bmatrix}$ positive definite? At the boundary values, find a nonzero $\mathbf{x}$ with $\mathbf{x}'\mathbf{A}\mathbf{x} = 0$.

**17.5.** For $\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$ compute $r_{\mathbf{A}}(\mathbf{x})$ at $(1, 0)'$, $(1, 1)'$, and $(1, -1)'$. How do the three values compare with the eigenvalues?

#### Core

**17.6.** Let $\mathbf{A} \succ \mathbf{O}$ and $\mathbf{B} \succeq \mathbf{O}$ be $n \times n$ and let $\mathbf{S}$ be $n \times n$ and invertible. Show that $\mathbf{A} + \mathbf{B} \succ \mathbf{O}$, that $\mathbf{S}'\mathbf{A}\mathbf{S} \succ \mathbf{O}$, and that $\mathbf{A}^{-1} \succ \mathbf{O}$.

**17.7.** Let $\mathbf{A} \succ \mathbf{O}$. Show that $a_{ii} > 0$ for every $i$ and that $\lvert a_{ij}\rvert < \sqrt{a_{ii}a_{jj}}$ for $i \ne j$. (Use $2 \times 2$ principal submatrices.)

**17.8.** Let $\mathbf{W} \succeq \mathbf{O}$ and suppose $w_{ii} = 0$. Show that row $i$ and column $i$ of $\mathbf{W}$ are zero. Interpret this for a covariance matrix.

**17.9.** Show that if $\mathbf{A} = \mathbf{L}\mathbf{L}'$ for any invertible $\mathbf{L}$, then $\mathbf{A} \succ \mathbf{O}$. Use this and Theorem 17.8 to show that $\begin{bmatrix} 1 & 2 \\ 2 & 1 \end{bmatrix}$ has no Cholesky factorization, and verify directly that the equations for the entries of $\mathbf{L}$ have no real solution.

**17.10.** Find the inertia of $\mathbf{A} = \begin{bmatrix} 1 & 2 & 1 \\ 2 & 3 & 0 \\ 1 & 0 & 3 \end{bmatrix}$ from its pivots, and check the signs against $\det(\mathbf{A})$.

**17.11.** Let $\mathbf{A} \succeq \mathbf{O}$ be $n \times n$ and $\mathbf{B}$ be $m \times n$. Show that $\mathbf{B}\mathbf{A}\mathbf{B}' \succeq \mathbf{O}$. Give an example with $\mathbf{A} \succ \mathbf{O}$ in which $\mathbf{B}\mathbf{A}\mathbf{B}'$ is not positive definite, and say which property of $\mathbf{B}$ makes it positive definite.

#### Stretch

**17.12.** Partition a symmetric $\mathbf{A}$ as $\begin{bmatrix} \mathbf{A}_{11} & \mathbf{A}_{12} \\ \mathbf{A}_{12}' & \mathbf{A}_{22} \end{bmatrix}$. Show that $\mathbf{A} \succ \mathbf{O}$ exactly when $\mathbf{A}_{11} \succ \mathbf{O}$ and the Schur complement $\mathbf{A}/\mathbf{A}_{11} \succ \mathbf{O}$. (Use the block factorization of Chapter 4 and congruence.)

**17.13.** A $3 \times 3$ correlation matrix has $r_{12} = r_{13} = 0.9$. Find all $r_{23}$ for which it is nonnegative definite (use Theorem 17.15). What does this say about two variables that are both strongly correlated with a third?

**17.14.** Let $\mathbf{A} \succ \mathbf{O}$ and $\mathbf{B}$ symmetric. Show that $\mathbf{A}\mathbf{B}$ has real eigenvalues and that the numbers of its positive, negative, and zero eigenvalues equal those of $\mathbf{B}$. (Show that $\mathbf{A}\mathbf{B}$ is similar to $\mathbf{A}^{1/2}\mathbf{B}\mathbf{A}^{1/2}$, and use Theorem 17.12.)

**17.15.** Let $\mathbf{A} \succeq \mathbf{O}$ and $\mathbf{B} \succeq \mathbf{O}$. Show that $\mathbf{A} + \mathbf{B} \succ \mathbf{O}$ exactly when $\mathcal{N}(\mathbf{A}) \cap \mathcal{N}(\mathbf{B}) = \{\mathbf{0}\}$. In a regression with design $[\mathbf{X}_1\ \ \mathbf{X}_2]$, what does this say about $\mathbf{X}_1'\mathbf{X}_1 + \mathbf{X}_2'\mathbf{X}_2$?

### Coding Exercises

**17.C1.** With seed 1, draw 2000 symmetrized standard normal $4 \times 4$ matrices and 2000 matrices $\mathbf{G}'\mathbf{G} + 0.1\mathbf{I}$ with $\mathbf{G}$ standard normal. Run the four tests of Section 17.7 on each. Print how many of each kind are positive definite, and confirm that the tests never disagree.

**17.C2.** With seed 2, build the positive definite matrix $\mathbf{G}'\mathbf{G} + 0.1\mathbf{I}$ with $\mathbf{G}$ a standard normal $6 \times 6$ matrix, and draw 50,000 random vectors. Print the smallest and largest Rayleigh quotients next to $\lambda_{\min}$ and $\lambda_{\max}$. Then run the iteration $\mathbf{x} \leftarrow \mathbf{A}\mathbf{x}/\lVert\mathbf{A}\mathbf{x}\rVert$ for 30 steps from a random start, printing $r_{\mathbf{A}}(\mathbf{x})$ at steps 1, 5, 10, and 30. The values should rise toward $\lambda_{\max}$.

**17.C3.** With seed 3, simulate 300 rows from three correlated variables (multiply standard normal draws by a lower triangular matrix of your choice), and compute the sample covariance matrix $\hat{\boldsymbol{\Sigma}}$ and its Cholesky factor $\mathbf{L}$. Compute the distance $d_i$ of Example 17.4 for each row in two ways: with `np.linalg.inv(S)`, and as the length of $\mathbf{L}^{-1}(\mathbf{x}_i - \bar{\mathbf{x}})$ using `np.linalg.solve`. Print the largest difference, and explain why the second formula holds.

---

## What Comes Next

Chapter 17 sorted symmetric matrices by the signs of their eigenvalues and read a positive definite matrix as an ellipse. Chapter 18 drops the symmetry requirement. Every matrix $\mathbf{A}$ gives the nonnegative definite matrices $\mathbf{A}'\mathbf{A}$ and $\mathbf{A}\mathbf{A}'$, and their eigenvalues and eigenvectors, through the spectral theorem and Theorem 17.14, become the singular values and singular vectors of $\mathbf{A}$. The Rayleigh bounds of Section 17.5 return as the statement that the largest singular value is the largest stretch.
