# Chapter 10: Least Squares and Regression

Five students record their hours of study and their exam scores, and we want a line that predicts the score from the hours. The five points do not lie on one line, so the system $\mathbf{X}\boldsymbol{\beta} = \mathbf{y}$ of Chapter 3 is inconsistent. Least squares asks which line comes closest. Chapter 9 supplied the geometry (the closest point of a subspace is found by dropping a perpendicular), and this chapter turns it into regression.

By the end you will be able to derive the normal equations, say when they have one solution and when they have many, and read the hat matrix, leverage, and $R^2$ as statements about right triangles in $\mathbb{R}^n$. You will also meet the sample covariance matrix and see why nearly duplicate predictors make coefficients unstable. The chapter uses means and sums of squares only; standard errors and tests wait for Chapter 23.

The five students of Chapter 1 allow hand checks, and a simulated class of 200 with a known truth shows the formulas at scale.

> **Chapter at a Glance**
>
> - **The problem (§10.1):** Least squares finds the point of $\mathcal{C}(\mathbf{X})$ closest to $\mathbf{y}$.
> - **Normal equations (§10.2):** $\mathbf{X}'\mathbf{X}\hat{\boldsymbol{\beta}} = \mathbf{X}'\mathbf{y}$, with one solution when the columns of $\mathbf{X}$ are independent.
> - **Hat matrix (§10.3):** $\mathbf{P}_{\mathbf{X}}$ is symmetric and idempotent, with trace equal to rank.
> - **Centering and $R^2$ (§10.4):** Slopes come from $\hat{\boldsymbol{\Sigma}}$, and $R^2$ is a squared cosine.
> - **Predictors (§10.5):** Collinearity and leverage.
> - **Sums of squares (§10.6) and lab (§10.7):** Orthogonal pieces add; three ways to fit.

---

## 10.1 The Least Squares Problem: The Closest Point in a Subspace

Let $\mathbf{x} = (2, 3, 5, 6, 9)'$ hold the hours and $\mathbf{y} = (60, 55, 72, 66, 87)'$ the scores. A line $\text{score} = \beta_0 + \beta_1\,\text{hours}$ asks for coefficients with $\beta_0 + \beta_1 x_i = y_i$ for all five students:

$$
\underbrace{\begin{bmatrix} 1 & 2 \\ 1 & 3 \\ 1 & 5 \\ 1 & 6 \\ 1 & 9 \end{bmatrix}}_{\mathbf{X}}
\underbrace{\begin{bmatrix} \beta_0 \\ \beta_1 \end{bmatrix}}_{\boldsymbol{\beta}}
= \begin{bmatrix} 60 \\ 55 \\ 72 \\ 66 \\ 87 \end{bmatrix}
$$

The first two students give slope $-5$ and the second and third give $8.5$, so no line passes through all five points. The vector $\mathbf{y}$ is not in $\mathcal{C}(\mathbf{X})$, a plane inside $\mathbb{R}^5$.

In general a *design matrix* $\mathbf{X}$ of size $n \times p$ holds $p$ predictor columns for $n$ subjects (usually with a column of ones for the intercept), and $\mathbf{y} \in \mathbb{R}^n$ is the *response vector*. For a trial $\boldsymbol{\beta} \in \mathbb{R}^p$, $\mathbf{X}\boldsymbol{\beta}$ holds the predictions and $\lVert\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\rVert^2$ is the sum of squared errors.

**Definition 10.1 (Least squares solution).** A vector $\hat{\boldsymbol{\beta}} \in \mathbb{R}^p$ is a *least squares solution* if $\lVert\mathbf{y} - \mathbf{X}\hat{\boldsymbol{\beta}}\rVert \le \lVert\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\rVert$ for every $\boldsymbol{\beta} \in \mathbb{R}^p$. The vector $\hat{\mathbf{y}} = \mathbf{X}\hat{\boldsymbol{\beta}}$ holds the *fitted values*, and $\mathbf{e} = \mathbf{y} - \hat{\mathbf{y}}$ is the *residual vector*.

> **Recall.** Chapter 9 showed that for a subspace $\mathcal{S}$ of $\mathbb{R}^n$, every $\mathbf{y}$ splits uniquely as $\mathbf{y} = \mathbf{p} + \mathbf{r}$ with $\mathbf{p} \in \mathcal{S}$ and $\mathbf{r} \in \mathcal{S}^{\perp}$. The vector $\mathbf{p}$ is the orthogonal projection of $\mathbf{y}$ onto $\mathcal{S}$.

**Theorem 10.2 (The closest point).** Let $\mathbf{X}$ be $n \times p$, $\mathbf{y} \in \mathbb{R}^n$, and let $\mathbf{p}$ be the orthogonal projection of $\mathbf{y}$ onto $\mathcal{C}(\mathbf{X})$.

1. $\mathbf{p}$ is the unique vector of $\mathcal{C}(\mathbf{X})$ closest to $\mathbf{y}$, and the only $\mathbf{z} \in \mathcal{C}(\mathbf{X})$ for which $\mathbf{y} - \mathbf{z}$ is orthogonal to $\mathcal{C}(\mathbf{X})$.
2. $\boldsymbol{\beta}$ is a least squares solution if and only if $\mathbf{X}\boldsymbol{\beta} = \mathbf{p}$.
3. A least squares solution always exists, and $\hat{\mathbf{y}} = \mathbf{p}$ and $\mathbf{e} = \mathbf{y} - \mathbf{p}$ are the same for every one.

*Proof.* Write $\mathbf{y} = \mathbf{p} + \mathbf{r}$ with $\mathbf{r} \perp \mathcal{C}(\mathbf{X})$. For $\mathbf{z} \in \mathcal{C}(\mathbf{X})$, $\mathbf{y} - \mathbf{z} = \mathbf{r} + (\mathbf{p} - \mathbf{z})$ with $\mathbf{p} - \mathbf{z} \in \mathcal{C}(\mathbf{X})$ orthogonal to $\mathbf{r}$. By Pythagoras,

$$
\lVert\mathbf{y} - \mathbf{z}\rVert^2 = \lVert\mathbf{r}\rVert^2 + \lVert\mathbf{p} - \mathbf{z}\rVert^2 \ge \lVert\mathbf{r}\rVert^2
$$

with equality exactly when $\mathbf{z} = \mathbf{p}$. If $\mathbf{z} \in \mathcal{C}(\mathbf{X})$ has $\mathbf{y} - \mathbf{z} \perp \mathcal{C}(\mathbf{X})$, then $\mathbf{y} = \mathbf{z} + (\mathbf{y} - \mathbf{z})$ is a splitting as in the Recall, so $\mathbf{z} = \mathbf{p}$ by uniqueness. This is part 1. For part 2, $\boldsymbol{\beta}$ is a solution exactly when $\mathbf{X}\boldsymbol{\beta} \in \mathcal{C}(\mathbf{X})$ is a closest vector, that is, equals $\mathbf{p}$. Part 3 follows, since $\mathbf{p} = \mathbf{X}\boldsymbol{\beta}$ for some $\boldsymbol{\beta}$.

$\square$

So the fit is unique even when the coefficients might not be: the fitted values are the projection, and the coefficients write it in terms of the columns of $\mathbf{X}$. In the 2D scatter plot the residuals are vertical gaps $y_i - \hat{y}_i$ (not perpendiculars to the line), because we are minimizing the sum of squared vertical prediction errors $\sum_{i=1}^n (y_i - \hat{y}_i)^2 = \lVert\mathbf{y} - \hat{\mathbf{y}}\rVert^2$; in $\mathbb{R}^n$, that squared sum is the squared length of the perpendicular side of a right triangle.

---

## 10.2 The Normal Equations, and When $\mathbf{X}'\mathbf{X}$ Is Invertible

By Theorem 10.2, $\hat{\boldsymbol{\beta}}$ is a least squares solution when $\mathbf{y} - \mathbf{X}\hat{\boldsymbol{\beta}}$ is orthogonal to $\mathcal{C}(\mathbf{X})$, and orthogonality to a span can be checked on the spanning columns.

**Theorem 10.3 (The normal equations).** A vector $\hat{\boldsymbol{\beta}}$ is a least squares solution if and only if $\mathbf{X}'\mathbf{X}\hat{\boldsymbol{\beta}} = \mathbf{X}'\mathbf{y}$.

*Proof.* By Theorem 10.2, $\hat{\boldsymbol{\beta}}$ is a solution exactly when $\mathbf{e} = \mathbf{y} - \mathbf{X}\hat{\boldsymbol{\beta}}$ is orthogonal to every column of $\mathbf{X}$. Those $p$ conditions say $\mathbf{X}'\mathbf{e} = \mathbf{0}$, that is, $\mathbf{X}'\mathbf{y} - \mathbf{X}'\mathbf{X}\hat{\boldsymbol{\beta}} = \mathbf{0}$.

$\square$

The equations are "normal" because the residual is normal (perpendicular) to the columns.

**Theorem 10.4 (When $\mathbf{X}'\mathbf{X}$ is invertible).** For every $n \times p$ matrix $\mathbf{X}$, $\mathcal{N}(\mathbf{X}'\mathbf{X}) = \mathcal{N}(\mathbf{X})$. Consequently $\mathbf{X}'\mathbf{X}$ is invertible if and only if the columns of $\mathbf{X}$ are independent, and then $\hat{\boldsymbol{\beta}} = (\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}'\mathbf{y}$ is the one and only least squares solution.

*Proof.* If $\mathbf{X}\mathbf{v} = \mathbf{0}$ then $\mathbf{X}'\mathbf{X}\mathbf{v} = \mathbf{0}$. Conversely, if $\mathbf{X}'\mathbf{X}\mathbf{v} = \mathbf{0}$ then $0 = \mathbf{v}'\mathbf{X}'\mathbf{X}\mathbf{v} = \lVert\mathbf{X}\mathbf{v}\rVert^2$, so $\mathbf{X}\mathbf{v} = \mathbf{0}$. A square matrix is invertible exactly when its null space is $\{\mathbf{0}\}$ (Chapter 7), so $\mathbf{X}'\mathbf{X}$ is invertible exactly when $\mathcal{N}(\mathbf{X}) = \{\mathbf{0}\}$, the statement that the columns of $\mathbf{X}$ are independent. Then multiplying the normal equations by $(\mathbf{X}'\mathbf{X})^{-1}$ gives the formula.

$\square$

Section 10.5 treats the case where a predictor is a combination of the others.

**Example 10.5 (The five students by hand).** With $\mathbf{X} = [\mathbf{1}\ \ \mathbf{x}]$,

$$
\mathbf{X}'\mathbf{X} = \begin{bmatrix} 5 & 25 \\ 25 & 155 \end{bmatrix}, \qquad
\mathbf{X}'\mathbf{y} = \begin{bmatrix} 340 \\ 1824 \end{bmatrix}, \qquad
\hat{\boldsymbol{\beta}} = \frac{1}{150}\begin{bmatrix} 155 & -25 \\ -25 & 5 \end{bmatrix}\begin{bmatrix} 340 \\ 1824 \end{bmatrix}
= \frac{1}{150}\begin{bmatrix} 7100 \\ 620 \end{bmatrix}
\approx \begin{bmatrix} 47.333 \\ 4.133 \end{bmatrix}
$$

using the $2 \times 2$ inverse formula with $5 \cdot 155 - 25^2 = 150$. The fitted values are $\hat{\mathbf{y}} = (55.6,\ 59.733,\ 68,\ 72.133,\ 84.533)'$ and the residuals are $\mathbf{e} = (4.4,\ -4.733,\ 4,\ -6.133,\ 2.467)'$. They add to zero, and $\mathbf{x}'\mathbf{e} = 8.8 - 14.2 + 20 - 36.8 + 22.2 = 0$, so $\mathbf{X}'\mathbf{e} = \mathbf{0}$.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)

hours = np.array([2.0, 3, 5, 6, 9])
score = np.array([60.0, 55, 72, 66, 87])
X = np.column_stack([np.ones(5), hours])
beta_hat = np.linalg.solve(X.T @ X, X.T @ score)
fit = X @ beta_hat
res = score - fit
print(beta_hat, fit, res, X.T @ res, sep="\n")
```

---

## 10.3 The Projection (Hat) Matrix and the Residual Maker

When $\mathbf{X}$ has independent columns, $\hat{\mathbf{y}} = \mathbf{X}\hat{\boldsymbol{\beta}} = \mathbf{X}(\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}'\mathbf{y}$, and the matrix multiplying $\mathbf{y}$ is the orthogonal projector of Chapter 9 onto $\mathcal{C}(\mathbf{X})$.

**Definition 10.6 (Hat matrix and residual maker).** For $\mathbf{X}$ with independent columns, the *hat matrix* is $\mathbf{P}_{\mathbf{X}} = \mathbf{X}(\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}'$, and $\mathbf{I}_n - \mathbf{P}_{\mathbf{X}}$ is the *residual maker*. For dependent columns, $\mathbf{P}_{\mathbf{X}}$ means the orthogonal projector onto $\mathcal{C}(\mathbf{X})$ (which can be computed by taking any independent subset of columns that spans $\mathcal{C}(\mathbf{X})$, or via the Moore-Penrose inverse of Chapter 13). Here $\operatorname{tr}(\mathbf{I}_n - \mathbf{P}_{\mathbf{X}}) = n - p$ is the dimension of the residual space, called the *degrees of freedom for error* in regression.

The properties we want hold for any symmetric idempotent matrix, so we prove that first.

**Lemma 10.7 (Symmetric idempotent matrices).** Let $\mathbf{P}$ be symmetric and idempotent. Then $\mathbf{P}\mathbf{y}$ is the vector of $\mathcal{C}(\mathbf{P})$ closest to $\mathbf{y}$, so $\mathbf{P}$ is the orthogonal projector onto $\mathcal{C}(\mathbf{P})$, and $\operatorname{tr}(\mathbf{P}) = \operatorname{rank}(\mathbf{P})$.

*Proof.* For any $\mathbf{z}$, $(\mathbf{P}\mathbf{z})'(\mathbf{y} - \mathbf{P}\mathbf{y}) = \mathbf{z}'(\mathbf{P}\mathbf{y} - \mathbf{P}^2\mathbf{y}) = 0$, so $\mathbf{y} - \mathbf{P}\mathbf{y}$ is orthogonal to $\mathcal{C}(\mathbf{P})$, and Theorem 10.2, part 1, applies. Let the columns of $\mathbf{B}$ be a basis of $\mathcal{C}(\mathbf{P})$, with $k = \operatorname{rank}(\mathbf{P})$ columns. The projector onto $\mathcal{C}(\mathbf{B})$ is unique, and Chapter 9 gives it as $\mathbf{B}(\mathbf{B}'\mathbf{B})^{-1}\mathbf{B}'$, so $\operatorname{tr}(\mathbf{P}) = \operatorname{tr}\big((\mathbf{B}'\mathbf{B})^{-1}\mathbf{B}'\mathbf{B}\big) = \operatorname{tr}(\mathbf{I}_k) = k$.

$\square$

**Theorem 10.8 (Properties of the hat matrix).** Let $\mathbf{X}$ be $n \times p$ with independent columns and $\mathbf{P} = \mathbf{P}_{\mathbf{X}}$.

1. $\hat{\mathbf{y}} = \mathbf{P}\mathbf{y}$ and $\mathbf{e} = (\mathbf{I} - \mathbf{P})\mathbf{y}$.
2. $\mathbf{P}' = \mathbf{P}$ and $\mathbf{P}^2 = \mathbf{P}$, and the same holds for $\mathbf{I} - \mathbf{P}$.
3. $\mathbf{P}\mathbf{X} = \mathbf{X}$, and $\operatorname{rank}(\mathbf{P}) = \operatorname{tr}(\mathbf{P}) = p$. Also $\operatorname{tr}(\mathbf{I} - \mathbf{P}) = n - p$.
4. $\hat{\mathbf{y}}'\mathbf{e} = 0$ and $\lVert\mathbf{y}\rVert^2 = \lVert\hat{\mathbf{y}}\rVert^2 + \lVert\mathbf{e}\rVert^2$.

*Proof.* Part 1 is Theorem 10.4 multiplied by $\mathbf{X}$. For part 2, $(\mathbf{X}'\mathbf{X})^{-1}$ is symmetric because $\mathbf{X}'\mathbf{X}$ is, so $\mathbf{P}' = \mathbf{P}$, and $\mathbf{P}^2 = \mathbf{X}(\mathbf{X}'\mathbf{X})^{-1}(\mathbf{X}'\mathbf{X})(\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}' = \mathbf{P}$. Then $(\mathbf{I} - \mathbf{P})^2 = \mathbf{I} - 2\mathbf{P} + \mathbf{P}^2 = \mathbf{I} - \mathbf{P}$. For part 3, $\mathbf{P}\mathbf{X} = \mathbf{X}$ gives $\mathcal{C}(\mathbf{X}) \subseteq \mathcal{C}(\mathbf{P})$, and every column of $\mathbf{P}$ is $\mathbf{X}$ times a vector, so $\mathcal{C}(\mathbf{P}) \subseteq \mathcal{C}(\mathbf{X})$, and $\operatorname{rank}(\mathbf{P}) = p$. By Lemma 10.7, $\operatorname{tr}(\mathbf{P}) = p$, and $\operatorname{tr}(\mathbf{I}_n - \mathbf{P}) = n - p$. For part 4, $\hat{\mathbf{y}}'\mathbf{e} = \mathbf{y}'\mathbf{P}'(\mathbf{I} - \mathbf{P})\mathbf{y} = \mathbf{y}'(\mathbf{P} - \mathbf{P}^2)\mathbf{y} = 0$, and the identity is Pythagoras for $\mathbf{y} = \hat{\mathbf{y}} + \mathbf{e}$.

$\square$

The fitted values live in $\mathcal{C}(\mathbf{X})$, of dimension $p$, and the residual in $\mathcal{N}(\mathbf{X}')$, of dimension $n - p$ (Chapter 9). The two traces count these dimensions.

**Example 10.9 (The hat matrix of the five students).** Entry $(i, j)$ of $\mathbf{P}_{\mathbf{X}}$ is $\big(155 - 25(x_i + x_j) + 5\,x_ix_j\big)/150$, so entry $(1,1)$ is $(155 - 100 + 20)/150 = 0.5$. All 25 entries give

$$
\mathbf{P}_{\mathbf{X}} \approx \begin{bmatrix}
0.5 & 0.4 & 0.2 & 0.1 & -0.2 \\
0.4 & 0.333 & 0.2 & 0.133 & -0.067 \\
0.2 & 0.2 & 0.2 & 0.2 & 0.2 \\
0.1 & 0.133 & 0.2 & 0.233 & 0.333 \\
-0.2 & -0.067 & 0.2 & 0.333 & 0.733
\end{bmatrix}
$$

The matrix is symmetric with trace $2$, and each row adds to 1 (Section 10.5 explains why). Row 1 gives $\hat{y}_1 = 0.5(60) + 0.4(55) + 0.2(72) + 0.1(66) - 0.2(87) = 55.6$. Row 3 is constant at $0.2$, so $\hat{y}_3$ is the mean score: student 3 studied the mean of 5 hours.

```python
def hat(X):
    return X @ np.linalg.solve(X.T @ X, X.T)

P = hat(X)
print(P)
print(np.allclose(P, P.T), np.allclose(P @ P, P), np.allclose(P @ score, fit))
print(np.trace(P), np.linalg.matrix_rank(P))
```

---

## 10.4 Centering, Simple Regression in Matrix Form, and $R^2$ as a Squared Cosine

Most regressions include an intercept, a column of ones in $\mathbf{X}$. Centering removes that column and leaves a statement about the sample covariance matrix.

> **Recall.** From Chapter 1: $\mathbf{x}_c = \mathbf{x} - \bar{x}\mathbf{1}$, the sample covariance is $s_{xy} = \mathbf{x}_c'\mathbf{y}_c/(n-1)$, and the sample correlation $r_{xy}$ is the cosine of the angle between $\mathbf{x}_c$ and $\mathbf{y}_c$.

### 10.4.1 The Centering Matrix

The hat matrix of the one-column design $\mathbf{1}$ is $\mathbf{1}(\mathbf{1}'\mathbf{1})^{-1}\mathbf{1}' = \tfrac{1}{n}\mathbf{1}\mathbf{1}'$, written $\mathbf{P}_{\mathbf{1}}$. Its residual maker has a name.

**Definition 10.10 (Centering matrix).** The *centering matrix* is $\mathbf{C}_n = \mathbf{I}_n - \tfrac{1}{n}\mathbf{1}\mathbf{1}'$.

**Theorem 10.11 (Properties of $\mathbf{C}_n$).** Let $\mathbf{C} = \mathbf{C}_n$.

1. $\mathbf{C}\mathbf{x} = \mathbf{x}_c$ for every $\mathbf{x}$, and $\mathbf{C}\mathbf{1} = \mathbf{0}$.
2. $\mathbf{C}$ is symmetric and idempotent, with $\operatorname{rank}(\mathbf{C}) = \operatorname{tr}(\mathbf{C}) = n - 1$.
3. $\mathbf{x}'\mathbf{C}\mathbf{y} = \mathbf{x}_c'\mathbf{y}_c = \mathbf{x}_c'\mathbf{y}$ for all $\mathbf{x}, \mathbf{y}$.

*Proof.* Part 1: $\mathbf{C}\mathbf{x} = \mathbf{x} - \tfrac{1}{n}\mathbf{1}(\mathbf{1}'\mathbf{x}) = \mathbf{x} - \bar{x}\mathbf{1}$. Part 2 is Theorem 10.8 for the design $\mathbf{1}$ with $p = 1$. Part 3: $\mathbf{x}'\mathbf{C}\mathbf{y} = \mathbf{x}'\mathbf{C}'\mathbf{C}\mathbf{y} = (\mathbf{C}\mathbf{x})'(\mathbf{C}\mathbf{y})$, and also $(\mathbf{C}\mathbf{x})'\mathbf{y} = \mathbf{x}'\mathbf{C}\mathbf{y}$.

$\square$

For an $n \times p$ matrix $\mathbf{X}$ we write $\mathbf{X}_c = \mathbf{C}_n\mathbf{X}$ (every column centered).

### 10.4.2 Simple Regression in Matrix Form

Take $\mathbf{X} = [\mathbf{1}\ \ \mathbf{x}]$ with $\mathbf{x}$ not constant. The vectors $\mathbf{1}$ and $\mathbf{x}_c$ span the same plane as $\mathbf{1}$ and $\mathbf{x}$, so $\mathbf{Z} = [\mathbf{1}\ \ \mathbf{x}_c]$ gives the same fitted values (Theorem 10.2). Since $\mathbf{1}'\mathbf{x}_c = 0$, its normal equations are diagonal:

$$
\begin{bmatrix} n & 0 \\ 0 & \mathbf{x}_c'\mathbf{x}_c \end{bmatrix}\begin{bmatrix} a \\ b \end{bmatrix} = \begin{bmatrix} n\bar{y} \\ \mathbf{x}_c'\mathbf{y} \end{bmatrix}
$$

So $a = \bar{y}$ and $b = \mathbf{x}_c'\mathbf{y}/\mathbf{x}_c'\mathbf{x}_c = s_{xy}/s_x^2$, by Theorem 10.11, part 3. Then $\hat{\mathbf{y}} = \bar{y}\mathbf{1} + b\,\mathbf{x}_c = (\bar{y} - b\bar{x})\mathbf{1} + b\,\mathbf{x}$, which gives the familiar formulas:

$$
\hat{\beta}_1 = \frac{s_{xy}}{s_x^2}, \qquad \hat{\beta}_0 = \bar{y} - \hat{\beta}_1\bar{x}
$$

The line passes through $(\bar{x}, \bar{y})$. For the five students, $\bar{x} = 5$, $\bar{y} = 68$, $\mathbf{x}_c = (-3, -2, 0, 1, 4)'$, $\mathbf{x}_c'\mathbf{x}_c = 30$, and $\mathbf{x}_c'\mathbf{y} = 24 + 26 + 0 - 2 + 76 = 124$. So $\hat{\beta}_1 = 124/30 = 4.133$ and $\hat{\beta}_0 = 68 - 4.133 \cdot 5 = 47.333$, as in Example 10.5, without an inverse.

### 10.4.3 The Sample Covariance Matrix

**Definition 10.12 (Sample covariance matrix).** For an $n \times p$ data matrix $\mathbf{X}$ with $n \ge 2$, the *sample covariance matrix* is $\hat{\boldsymbol{\Sigma}} = \dfrac{1}{n-1}\mathbf{X}'\mathbf{C}_n\mathbf{X}$.

**Theorem 10.13 (What $\hat{\boldsymbol{\Sigma}}$ contains).** Let $\mathbf{X}$ be $n \times p$ and $\mathbf{X}_c = \mathbf{C}_n\mathbf{X}$.

1. $\hat{\boldsymbol{\Sigma}} = \mathbf{X}_c'\mathbf{X}_c/(n-1)$ is symmetric. Entry $(j, k)$ is the sample covariance of columns $j$ and $k$, and the diagonal holds the sample variances.
2. For every $\mathbf{z} \in \mathbb{R}^p$, $\mathbf{z}'\hat{\boldsymbol{\Sigma}}\mathbf{z}$ is the sample variance of $\mathbf{X}\mathbf{z}$, so it is nonnegative.
3. $\hat{\boldsymbol{\Sigma}}$ is invertible exactly when the columns of $\mathbf{X}_c$ are independent, which needs $n \ge p + 1$.

*Proof.* By Theorem 10.11, $\mathbf{X}'\mathbf{C}_n\mathbf{X} = (\mathbf{C}_n\mathbf{X})'(\mathbf{C}_n\mathbf{X})$, and entry $(j, k)$ is the product of two centered columns divided by $n - 1$. For part 2, $\mathbf{z}'\mathbf{X}_c'\mathbf{X}_c\mathbf{z} = \lVert\mathbf{X}_c\mathbf{z}\rVert^2$ and $\mathbf{X}_c\mathbf{z} = (\mathbf{X}\mathbf{z})_c$. For part 3, $\mathcal{N}(\mathbf{X}_c'\mathbf{X}_c) = \mathcal{N}(\mathbf{X}_c)$ by Theorem 10.4, and $\operatorname{rank}(\mathbf{X}_c) \le \operatorname{rank}(\mathbf{C}_n) = n - 1$.

$\square$

**Theorem 10.14 (Slopes from the covariance matrix).** Let $\mathbf{X} = [\mathbf{1}\ \ \mathbf{X}_1]$ have independent columns, with $p - 1$ predictors in $\mathbf{X}_1$. Let $\hat{\boldsymbol{\Sigma}}$ be the sample covariance matrix of $\mathbf{X}_1$, and let $\mathbf{s}$ be the vector whose $j$th entry is the sample covariance of predictor $j$ with $\mathbf{y}$. Then the slopes $\mathbf{b} = (\hat{\beta}_1, \dots, \hat{\beta}_{p-1})'$ solve $\hat{\boldsymbol{\Sigma}}\mathbf{b} = \mathbf{s}$, and $\hat{\beta}_0 = \bar{y} - \sum_j \hat{\beta}_j\bar{x}_j$, where $\bar{x}_j$ is the mean of predictor $j$.

*Proof.* Let $\mathbf{X}_c = \mathbf{C}_n\mathbf{X}_1$ and $\mathbf{Z} = [\mathbf{1}\ \ \mathbf{X}_c]$. Each column of $\mathbf{X}_1$ is its centered version plus $\bar{x}_j\mathbf{1}$, so $\mathcal{C}(\mathbf{Z}) = \mathcal{C}(\mathbf{X})$, of dimension $p$. Hence $\mathbf{Z}$ has independent columns and the same fitted values. Since $\mathbf{1}'\mathbf{X}_c = \mathbf{0}'$, its normal equations are block diagonal:

$$
\begin{bmatrix} n & \mathbf{0}' \\ \mathbf{0} & \mathbf{X}_c'\mathbf{X}_c \end{bmatrix}\begin{bmatrix} a \\ \mathbf{b} \end{bmatrix} = \begin{bmatrix} n\bar{y} \\ \mathbf{X}_c'\mathbf{y} \end{bmatrix}
$$

so $a = \bar{y}$ and $\mathbf{X}_c'\mathbf{X}_c\mathbf{b} = \mathbf{X}_c'\mathbf{y}$. Since $\mathbf{X}_c'\mathbf{X}_c = (n-1)\hat{\boldsymbol{\Sigma}}$ and $\mathbf{X}_c'\mathbf{y} = (n-1)\mathbf{s}$ (Theorem 10.11), $\hat{\boldsymbol{\Sigma}}\mathbf{b} = \mathbf{s}$. Finally $\hat{\mathbf{y}} = \bar{y}\mathbf{1} + \mathbf{X}_c\mathbf{b} = (\bar{y} - \sum_j b_j\bar{x}_j)\mathbf{1} + \mathbf{X}_1\mathbf{b}$, and the coefficients of $\mathbf{X}$ are unique.

$\square$

**The simulated class.** Notice what $\hat{\boldsymbol{\Sigma}}\mathbf{b} = \mathbf{s}$ says: when predictors are uncorrelated, $\hat{\boldsymbol{\Sigma}}$ is diagonal and each multiple-regression slope equals its simple-regression slope; when predictors covary (off-diagonal entries of $\hat{\boldsymbol{\Sigma}}$ are nonzero), multiplying by $\hat{\boldsymbol{\Sigma}}^{-1}$ adjusts each slope for all other predictors. A class of $n = 200$ students has hours studied, a prior-course average, and an exam score, all simulated. The truth is $\text{score} = 20 + 4\,\text{hours} + 0.5\,\text{prior} + \text{noise}$, with noise of standard deviation 6. Students with high prior averages tend to study more.

```python
rng = np.random.default_rng(10)
n = 200
hrs = rng.normal(5, 2, n)
prior = 70 + 3 * (hrs - 5) + rng.normal(0, 6, n)
y = 20 + 4 * hrs + 0.5 * prior + rng.normal(0, 6, n)

C = np.eye(n) - np.ones((n, n)) / n
data = np.column_stack([hrs, prior, y])
Sigma_hat = data.T @ C @ data / (n - 1)
print(Sigma_hat)
print(np.allclose(Sigma_hat, np.cov(data.T)))

slopes = np.linalg.solve(Sigma_hat[:2, :2], Sigma_hat[:2, 2])
b0 = y.mean() - slopes @ data[:, :2].mean(axis=0)
Xc = np.column_stack([np.ones(n), hrs, prior])
beta_c = np.linalg.solve(Xc.T @ Xc, Xc.T @ y)
print(b0, slopes, beta_c)
```

The diagonal of $\hat{\boldsymbol{\Sigma}}$ is $3.727$, $74.928$, $162.53$ (the variances of hours, prior, and score), and it matches `np.cov`. Solving $\hat{\boldsymbol{\Sigma}}\mathbf{b} = \mathbf{s}$ gives slopes $3.501$ and $0.598$ and intercept $15.666$, identical to the normal equations. The truth is $(20, 4, 0.5)$, so the fit is near it but not on it.

### 10.4.4 $R^2$ as a Squared Cosine

How much of the variation in $\mathbf{y}$ does the fit capture? The *total sum of squares* is $\text{SST} = \lVert\mathbf{y}_c\rVert^2$. With $\hat{\mathbf{y}}_c = \hat{\mathbf{y}} - \bar{y}\mathbf{1}$, the *regression sum of squares* is $\text{SSR} = \lVert\hat{\mathbf{y}}_c\rVert^2$ and the *error sum of squares* is $\text{SSE} = \lVert\mathbf{e}\rVert^2$.

**Theorem 10.15 ($R^2$ is a squared cosine).** Suppose $\mathbf{1} \in \mathcal{C}(\mathbf{X})$ and $\mathbf{y}$ is not constant.

1. $\mathbf{1}'\mathbf{e} = 0$, and the fitted values have mean $\bar{y}$.
2. $\mathbf{y}_c = \hat{\mathbf{y}}_c + \mathbf{e}$ with $\hat{\mathbf{y}}_c \perp \mathbf{e}$, so $\text{SST} = \text{SSR} + \text{SSE}$.
3. The *coefficient of determination* is $R^2 = \text{SSR}/\text{SST} = 1 - \text{SSE}/\text{SST}$. If $\theta$ is the angle between $\mathbf{y}_c$ and $\hat{\mathbf{y}}_c$, then $R^2 = \cos^2\theta$, which is also the squared sample correlation of $\mathbf{y}$ and $\hat{\mathbf{y}}$.
4. In simple regression, $R^2 = r_{xy}^2$.

*Proof.* Part 1: $\mathbf{e} \perp \mathbf{1}$, so $\mathbf{1}'\hat{\mathbf{y}} = \mathbf{1}'\mathbf{y} - \mathbf{1}'\mathbf{e} = \mathbf{1}'\mathbf{y}$. Part 2: $\mathbf{y}_c = \hat{\mathbf{y}}_c + \mathbf{e}$, and $\hat{\mathbf{y}}_c \in \mathcal{C}(\mathbf{X})$ is orthogonal to $\mathbf{e}$, so Pythagoras applies. Part 3: $\hat{\mathbf{y}}_c'\mathbf{y}_c = \hat{\mathbf{y}}_c'(\hat{\mathbf{y}}_c + \mathbf{e}) = \lVert\hat{\mathbf{y}}_c\rVert^2$, so

$$
\cos\theta = \frac{\hat{\mathbf{y}}_c'\mathbf{y}_c}{\lVert\hat{\mathbf{y}}_c\rVert\,\lVert\mathbf{y}_c\rVert} = \frac{\lVert\hat{\mathbf{y}}_c\rVert}{\lVert\mathbf{y}_c\rVert}
$$

and $\cos^2\theta = \text{SSR}/\text{SST}$. By Chapter 1, $\cos\theta$ is the sample correlation of $\mathbf{y}$ and $\hat{\mathbf{y}}$. Part 4: in simple regression $\hat{\mathbf{y}}_c = \hat{\beta}_1\mathbf{x}_c$ points along $\mathbf{x}_c$ or opposite to it, so $\cos^2\theta = r_{xy}^2$.

$\square$

The picture is a right triangle in $\mathbb{R}^n$ with hypotenuse $\mathbf{y}_c$ and legs $\hat{\mathbf{y}}_c$ and $\mathbf{e}$, and $R^2$ is adjacent over hypotenuse, squared. If $\mathbf{e} = \mathbf{0}$ then $R^2 = 1$, and if $\hat{\mathbf{y}}_c = \mathbf{0}$ then $R^2 = 0$.

For the five students, $\text{SST} = 614$, $\text{SSR} = 4.133^2 \cdot 30 = 512.533$, $\text{SSE} = 101.467$, and $R^2 = 0.835 = r_{xy}^2$. For the class of 200, $R^2 = 0.766$.

```python
yc = y - y.mean()
e = y - Xc @ beta_c
print(yc @ yc, e @ e, 1 - (e @ e) / (yc @ yc))
sst, ssr = ((score - 68) ** 2).sum(), ((fit - 68) ** 2).sum()
print(sst, ssr, res @ res, ssr / sst, np.corrcoef(hours, score)[0, 1] ** 2)
```

---

## 10.5 Adding Predictors, Collinearity, and Leverage

### 10.5.1 A Coefficient Depends on the Rest of the Model

In the class of 200, regress score on hours alone and the slope is $5.495$. Regress on hours and prior together and the hours slope drops to $3.501$, nearer the truth of 4. They are related exactly. If $d_1$ is the slope of the line of prior on hours, the short slope equals $b_1 + b_2d_1$, where $b_1$ and $b_2$ are the hours and prior slopes of the long fit (Exercise 10.12). Here $d_1 = 3.334$ and $3.501 + 0.598 \cdot 3.334 = 5.495$: hours alone get credit for a prior-course effect that hours accompany.

```python
Xh = Xc[:, :2]
b_short = np.linalg.solve(Xh.T @ Xh, Xh.T @ y)
d = np.linalg.solve(Xh.T @ Xh, Xh.T @ prior)
print(b_short[1], d[1], beta_c[1] + beta_c[2] * d[1])
```

### 10.5.2 Collinearity and the Rank-Deficient Design

Suppose the data also hold study time in minutes, $60\,\mathbf{x}$. The design $[\mathbf{1}\ \ \mathbf{x}\ \ 60\mathbf{x}\ \ \mathbf{z}]$, with $\mathbf{z}$ the prior averages, has four columns and rank 3, so $\mathbf{X}'\mathbf{X}$ is singular by Theorem 10.4.

**Theorem 10.16 (Least squares with dependent columns).** Let $\mathbf{X}$ be $n \times p$ with rank $r$ and let $\boldsymbol{\beta}_0$ be one least squares solution. The set of all least squares solutions is $\{\boldsymbol{\beta}_0 + \mathbf{v} : \mathbf{v} \in \mathcal{N}(\mathbf{X})\}$. It has one element if $r = p$ and infinitely many if $r < p$, and all of them give the same fitted values.

*Proof.* By Theorem 10.2, $\boldsymbol{\beta}$ is a solution exactly when $\mathbf{X}\boldsymbol{\beta} = \hat{\mathbf{y}} = \mathbf{X}\boldsymbol{\beta}_0$, that is, when $\mathbf{X}(\boldsymbol{\beta} - \boldsymbol{\beta}_0) = \mathbf{0}$. The null space has dimension $p - r$.

$\square$

Here the null space is spanned by $\mathbf{v} = (0, 60, -1, 0)'$: raising the hours coefficient by 60 and lowering the minutes coefficient by 1 changes nothing. The data fix the effect of one hour, $\beta_{\text{hours}} + 60\beta_{\text{minutes}}$, and the fitted values, $\text{SSE}$, and $R^2$, but not the split. In linear models, combinations like $\beta_{\text{hours}} + 60\beta_{\text{minutes}}$ that take the same value for every least squares solution are called *estimable* (Chapter 13 characterizes them via the row space). `np.linalg.lstsq` returns the solution of smallest length, and Chapter 13 shows why.

```python
Xd = np.column_stack([np.ones(n), hrs, 60 * hrs, prior])
v = np.array([0.0, 60.0, -1.0, 0.0])
b_ls = np.linalg.lstsq(Xd, y, rcond=None)[0]
print(np.linalg.matrix_rank(Xd), np.allclose(Xd @ v, 0))
print(b_ls, b_ls[1] + 60 * b_ls[2])
print([np.linalg.norm(y - Xd @ (b_ls + t * v)) for t in (0.0, 5.0)])
```

The rank is 3, the combination $\beta_{\text{hours}} + 60\beta_{\text{minutes}}$ equals $3.501$, the hours slope of the full-rank fit, and shifting by $5\mathbf{v}$ leaves the residual length at $86.946$.

Near-duplicates are more common: hours from a phone app next to hours reported by the student. We build `app` as hours plus noise of standard deviation $0.1$, so the truth for $[\mathbf{1}\ \ \text{hours}\ \ \text{app}\ \ \text{prior}]$ is $(20, 4, 0, 0.5)$. We hold the design fixed, draw 300 new responses from the truth, and refit.

```python
app = hrs + rng.normal(0, 0.1, n)
XB = np.column_stack([np.ones(n), hrs, app, prior])
rng2 = np.random.default_rng(11)
bA, bB = np.zeros((300, 3)), np.zeros((300, 4))
for r in range(300):
    ynew = Xc @ np.array([20, 4, 0.5]) + rng2.normal(0, 6, n)
    bA[r] = np.linalg.solve(Xc.T @ Xc, Xc.T @ ynew)
    bB[r] = np.linalg.solve(XB.T @ XB, XB.T @ ynew)
print(np.corrcoef(hrs, app)[0, 1])
print(bA.mean(axis=0), bA.std(axis=0))
print(bB.mean(axis=0), bB.std(axis=0))
print(np.corrcoef(bB[:, 1], bB[:, 2])[0, 1], (bB[:, 1] + bB[:, 2]).std())
```

The two hours measures correlate $0.9987$. Without the app column the hours coefficient averages $4.027$ over the refits, with spread (standard deviation) $0.336$. With it, the hours coefficient averages $4.396$ with spread $4.6$, about fourteen times larger, and the app coefficient has spread $4.617$. The two move in opposite directions: their correlation across refits is $-0.997$, and their sum has spread $0.337$. Figure 10.1 shows this. The data pin down the sum, the effect of hours however measured, and leave the split almost free: the null vector of the exact case has become a direction in which the fit barely changes.

### 10.5.3 Leverage

**Theorem 10.17 (Leverage).** Let $\mathbf{X}$ have independent columns and $\mathbf{P} = \mathbf{P}_{\mathbf{X}}$ with entries $h_{ij}$. The *leverage* of observation $i$ is the diagonal entry $h_{ii}$.

1. $\hat{y}_i = \sum_j h_{ij}y_j$, so changing $y_i$ by $\delta$ changes $\hat{y}_i$ by $h_{ii}\delta$.
2. $0 \le h_{ii} \le 1$, and $\sum_i h_{ii} = p$.
3. If $\mathbf{1} \in \mathcal{C}(\mathbf{X})$, every row of $\mathbf{P}$ adds to 1. In simple regression, $h_{ii} = \dfrac{1}{n} + \dfrac{(x_i - \bar{x})^2}{\mathbf{x}_c'\mathbf{x}_c}$.

*Proof.* Part 1 is $\hat{\mathbf{y}} = \mathbf{P}\mathbf{y}$ one entry at a time. In part 2 the sum is $\operatorname{tr}(\mathbf{P}) = p$. From $\mathbf{P} = \mathbf{P}'\mathbf{P}$ and symmetry, $h_{ii} = \sum_j h_{ji}^2 = h_{ii}^2 + \sum_{j \ne i}h_{ij}^2 \ge h_{ii}^2$, which forces $0 \le h_{ii} \le 1$. For part 3, $\mathbf{P}\mathbf{1} = \mathbf{1}$ since $\mathbf{1} \in \mathcal{C}(\mathbf{X})$, which says each row adds to 1. In simple regression $\mathbf{Q} = [\mathbf{1}/\sqrt{n}\ \ \ \mathbf{x}_c/\lVert\mathbf{x}_c\rVert]$ has orthonormal columns and the column space of $\mathbf{X}$, so the projector is $\mathbf{Q}(\mathbf{Q}'\mathbf{Q})^{-1}\mathbf{Q}' = \mathbf{Q}\mathbf{Q}'$ (Chapter 9), with $(i, i)$ entry $\tfrac{1}{n} + x_{c,i}^2/\lVert\mathbf{x}_c\rVert^2$.

$\square$

A point with leverage near 1 has a fitted value that is almost entirely its own response. For the five students, $h_{ii} = 1/5 + (x_i - 5)^2/30$ gives $0.5,\ 0.333,\ 0.2,\ 0.233,\ 0.733$. Student 5 studied 9 hours, far from the mean, so a rise of 10 points in that score raises the fitted score by $7.33$, while the same change for student 3 raises it by $2$. Leverage depends on $\mathbf{X}$ alone. In the class of 200 it runs from $0.005$ to $0.066$, with average $3/200$.

```python
h5 = np.diag(P)
y2 = score + 10 * np.eye(5)[4]
print(h5, h5.sum(), (P @ y2 - fit)[4])
h = np.diag(hat(Xc))
print(h.min(), h.max(), h.sum())
```

---

## 10.6 Sums of Orthogonal Projectors, and the Sum-of-Squares Decomposition

Section 10.4 split $\mathbf{y}_c$ into a fit and a residual. The same idea splits $\mathbf{y}$ into any number of orthogonal pieces.

**Theorem 10.18 (Orthogonal pieces add).** Let $\mathcal{S}$ and $\mathcal{T}$ be subspaces of $\mathbb{R}^n$ with every vector of $\mathcal{S}$ orthogonal to every vector of $\mathcal{T}$, and let $\mathbf{P}_{\mathcal{S}}$ and $\mathbf{P}_{\mathcal{T}}$ be their orthogonal projectors. Then $\mathbf{P}_{\mathcal{S}}\mathbf{P}_{\mathcal{T}} = \mathbf{O}$, and $\mathbf{P}_{\mathcal{S}} + \mathbf{P}_{\mathcal{T}}$ is the orthogonal projector onto $\mathcal{S} + \mathcal{T}$. For every $\mathbf{y}$, $\lVert(\mathbf{P}_{\mathcal{S}} + \mathbf{P}_{\mathcal{T}})\mathbf{y}\rVert^2 = \lVert\mathbf{P}_{\mathcal{S}}\mathbf{y}\rVert^2 + \lVert\mathbf{P}_{\mathcal{T}}\mathbf{y}\rVert^2$.

*Proof.* $\mathbf{P}_{\mathcal{T}}\mathbf{y} \in \mathcal{T} \subseteq \mathcal{S}^{\perp}$, and $\mathbf{P}_{\mathcal{S}}$ sends $\mathcal{S}^{\perp}$ to $\mathbf{0}$ (Chapter 9), so $\mathbf{P}_{\mathcal{S}}\mathbf{P}_{\mathcal{T}} = \mathbf{O}$, and transposing gives $\mathbf{P}_{\mathcal{T}}\mathbf{P}_{\mathcal{S}} = \mathbf{O}$. Then $\mathbf{P} = \mathbf{P}_{\mathcal{S}} + \mathbf{P}_{\mathcal{T}}$ is symmetric with $\mathbf{P}^2 = \mathbf{P}_{\mathcal{S}}^2 + \mathbf{P}_{\mathcal{T}}^2 = \mathbf{P}$, so Lemma 10.7 makes it the orthogonal projector onto $\mathcal{C}(\mathbf{P})$. This range lies in $\mathcal{S} + \mathcal{T}$, and contains it because $\mathbf{P}\mathbf{z} = \mathbf{z}$ for $\mathbf{z}$ in $\mathcal{S}$ or in $\mathcal{T}$. The last claim is Pythagoras for the orthogonal vectors $\mathbf{P}_{\mathcal{S}}\mathbf{y}$ and $\mathbf{P}_{\mathcal{T}}\mathbf{y}$.

$\square$

Simple regression uses $\mathcal{S} = \mathcal{C}(\mathbf{1})$ and $\mathcal{T} = \mathcal{C}(\mathbf{x}_c)$, orthogonal with sum $\mathcal{C}(\mathbf{X})$. So $\mathbf{y}$ splits into three orthogonal pieces (with the residual) and $\lVert\mathbf{y}\rVert^2$ into three terms.

For the five students the three pieces are the mean (trace 1, squared length $5 \cdot 68^2 = 23120$), the slope part $\mathbf{x}_c\mathbf{x}_c'\mathbf{y}/\mathbf{x}_c'\mathbf{x}_c$ (trace 1, squared length $512.533$), and the residual (trace 3, squared length $101.467$). The traces add to $5$, the squared lengths add to $\lVert\mathbf{y}\rVert^2 = 23734$, and without the mean piece they give $\text{SST} = 614 = 512.533 + 101.467$.

**Theorem 10.19 (Nested models).** Let $\mathcal{C}(\mathbf{X}_1) \subseteq \mathcal{C}(\mathbf{X}_2)$, with hat matrices $\mathbf{P}_1$, $\mathbf{P}_2$ and residuals $\mathbf{e}_1$, $\mathbf{e}_2$ from fitting $\mathbf{y}$ on each. Then $\mathbf{P}_2 - \mathbf{P}_1$ is an orthogonal projector, and

$$
\lVert\mathbf{e}_1\rVert^2 = \lVert\mathbf{e}_2\rVert^2 + \lVert(\mathbf{P}_2 - \mathbf{P}_1)\mathbf{y}\rVert^2
$$

So adding predictors cannot raise $\text{SSE}$ or lower $R^2$.

*Proof.* $\mathbf{P}_1\mathbf{y} \in \mathcal{C}(\mathbf{X}_2)$ and $\mathbf{P}_2$ fixes that space, so $\mathbf{P}_2\mathbf{P}_1 = \mathbf{P}_1$, and transposing gives $\mathbf{P}_1\mathbf{P}_2 = \mathbf{P}_1$. Then $(\mathbf{P}_2 - \mathbf{P}_1)^2 = \mathbf{P}_2 - \mathbf{P}_1$, and the matrix is symmetric, so Lemma 10.7 gives the first claim. Next, $\mathbf{e}_1 = (\mathbf{I} - \mathbf{P}_2)\mathbf{y} + (\mathbf{P}_2 - \mathbf{P}_1)\mathbf{y}$, and the two terms are orthogonal because $(\mathbf{I} - \mathbf{P}_2)(\mathbf{P}_2 - \mathbf{P}_1) = \mathbf{O}$. Pythagoras gives the identity. SST does not depend on the model, so $R^2$ rises.

$\square$

We check this in the class, adding a column of pure noise.

```python
P1, P2 = hat(Xh), hat(Xc)
e1, e2, dd = y - P1 @ y, y - P2 @ y, (P2 - P1) @ y
print(e1 @ e1, e2 @ e2 + dd @ dd, np.trace(P2 - P1))
en = y - hat(np.column_stack([Xc, rng.normal(0, 1, n)])) @ y
print([f"{1 - ee @ ee / (yc @ yc):.6f}" for ee in (e1, e2, en)])
```

Hours alone give $R^2 = 0.693$ and adding prior gives $0.766$. Both sides of the identity equal $9945.18$. The noise column raises $R^2$ from $0.766272$ to $0.766273$: a tiny gain is still a gain, so $R^2$ alone cannot decide whether a predictor belongs.

---

## 10.7 Python Lab: Fitting by the Normal Equations, by `lstsq`, and by Projection

We fit the class of 200 three ways: the normal equations; `np.linalg.lstsq`, which uses an orthogonal factorization (Chapter 11) and never forms $\mathbf{X}'\mathbf{X}$; and projection, which forms $\hat{\mathbf{y}} = \mathbf{P}_{\mathbf{X}}\mathbf{y}$ and solves $\mathbf{X}\boldsymbol{\beta} = \hat{\mathbf{y}}$ on the first $p$ rows (consistent, since $\hat{\mathbf{y}} \in \mathcal{C}(\mathbf{X})$).

```python
b_ne = np.linalg.solve(Xc.T @ Xc, Xc.T @ y)
b_lstsq, _, rank, _ = np.linalg.lstsq(Xc, y, rcond=None)
y_hat = hat(Xc) @ y
b_proj = np.linalg.solve(Xc[:3], y_hat[:3])
print(b_ne, b_lstsq, b_proj)
print(np.abs(b_ne - b_lstsq).max(), np.abs(b_ne - b_proj).max(), rank)
print(np.linalg.cond(XB), np.linalg.cond(XB.T @ XB))
```

All three give $(15.666, 3.501, 0.598)$, differing by about $10^{-12}$, and `lstsq` reports rank 3. For the design with the app column, the condition number (`np.linalg.cond`, a measure of how much rounding or data errors can amplify in the solution; Chapter 21) of $\mathbf{X}$ is about $988$ and that of $\mathbf{X}'\mathbf{X}$ about $977{,}000$, roughly its square (Chapter 11 returns to why squaring it hurts accuracy).

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

os.makedirs("figures/ch10", exist_ok=True)
BLUE, ORANGE = "#0072B2", "#E69F00"

fig, ax = plt.subplots(1, 2, figsize=(9, 4))
for k, (b, c, truth) in enumerate([(bA, BLUE, 0.5), (bB, ORANGE, 0.0)]):
    ax[k].scatter(b[:, 1], b[:, 2], s=8, color=c)
    ax[k].plot([4], [truth], "k*", ms=12)
    ax[k].set(xlabel="hours coefficient", xlim=(-12, 20), ylim=(-14, 15))
    ax[k].set_ylabel(["prior", "app"][k] + " coefficient")
fig.tight_layout()
fig.savefig("figures/ch10/fig_10_1_collinearity.png", dpi=150)
```

![Figure 10.1. The hours coefficient against a second coefficient over 300 refits with new noise, on identical axis ranges; the star marks the truth. Left: hours with prior. Right: hours with a near-duplicate app column, where the cloud stretches along a line of slope $-1$.](../figures/ch10/fig_10_1_collinearity.png)

---

## Exercises

### Math Exercises

#### Warm-Up

**10.1.** Fit the least squares line to the points $(1, 1), (2, 3), (3, 2)$. Find $\hat{\boldsymbol{\beta}}$, $\hat{\mathbf{y}}$, $\mathbf{e}$, check $\mathbf{X}'\mathbf{e} = \mathbf{0}$, and compute $\lVert\mathbf{e}\rVert^2$.

**10.2.** For the one-column design $\mathbf{X} = \mathbf{1}$, show that $\hat{\boldsymbol{\beta}} = \bar{y}$, $\mathbf{P}_{\mathbf{X}} = \tfrac{1}{n}\mathbf{1}\mathbf{1}'$, and $\lVert\mathbf{e}\rVert^2 = \lVert\mathbf{y}_c\rVert^2$.

**10.3.** Let $\mathbf{X} = (1, 2, 2)'$ (one column) and $\mathbf{y} = (9, 0, 9)'$. Compute $\mathbf{P}_{\mathbf{X}}$, $\hat{\boldsymbol{\beta}}$, $\hat{\mathbf{y}}$, $\mathbf{e}$, and $\operatorname{tr}(\mathbf{P}_{\mathbf{X}})$.

**10.4.** For a design with an intercept, true or false, with a reason: (a) $\hat{\mathbf{y}}'\mathbf{y} = \lVert\hat{\mathbf{y}}\rVert^2$. (b) $\mathbf{e}'\mathbf{y} = 0$. (c) The residuals add to zero. (d) Adding a column to $\mathbf{X}$ cannot increase $\lVert\mathbf{e}\rVert^2$.

**10.5.** Write out $\mathbf{C}_3$. Compute $\mathbf{C}_3\mathbf{y}$ for $\mathbf{y} = (2, 5, 5)'$, and check $\mathbf{C}_3^2 = \mathbf{C}_3$ and $\operatorname{tr}(\mathbf{C}_3) = 2$.

**10.6.** Four students have hours $\mathbf{x} = (1, 2, 3, 4)'$ and scores $\mathbf{y} = (2, 1, 4, 3)'$. Compute $\hat{\boldsymbol{\Sigma}}$ for $[\mathbf{x}\ \ \mathbf{y}]$, the sample correlation, the least squares line, and $R^2$.

#### Core

**10.7.** Which of $\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 0 & 0 \end{bmatrix}$ and $\mathbf{B} = \tfrac{1}{2}\begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}$ is idempotent, and which is an orthogonal projector? Give the trace and rank of each, and describe $\mathcal{C}(\mathbf{B})$.

**10.8.** Let $\mathbf{X}$ be $n \times p$ with independent columns and $\mathbf{A}$ an invertible $p \times p$ matrix. Show that $\mathbf{X}\mathbf{A}$ has the same hat matrix as $\mathbf{X}$ and coefficients $\mathbf{A}^{-1}\hat{\boldsymbol{\beta}}$. What does this say about measuring hours in minutes?

**10.9.** Let $\mathbf{X} = \begin{bmatrix} 1 & 1 \\ 1 & -1 \\ 1 & 1 \\ 1 & -1 \end{bmatrix}$ and $\mathbf{y} = (3, 1, 5, 3)'$. Show $\mathbf{X}'\mathbf{X}$ is diagonal and find $\hat{\boldsymbol{\beta}}$, $\hat{\mathbf{y}}$, $\mathbf{e}$, and $R^2$. For any design with $\mathbf{X}'\mathbf{X}$ diagonal, show $\hat{\beta}_j = \mathbf{a}_{\ast j}'\mathbf{y}/\mathbf{a}_{\ast j}'\mathbf{a}_{\ast j}$.

**10.10.** Take the data of Exercise 10.6 with the redundant design $[\mathbf{1}\ \ \mathbf{x}\ \ 2\mathbf{x}]$. (a) Describe all least squares solutions. (b) Find the one of smallest length. (c) Show that all give the same $\hat{\mathbf{y}}$.

**10.11.** For simple regression with $\mathbf{x} = (1, 1, 1, 5)'$, compute the four leverages. Why does $h_{44} = 1$ force $\hat{y}_4 = y_4$ whatever $y_4$ is?

**10.12.** Prove the identity of Section 10.5.1: if $\hat{\mathbf{y}} = b_0\mathbf{1} + b_1\mathbf{x} + b_2\mathbf{z}$ is the least squares fit with independent columns $[\mathbf{1}\ \ \mathbf{x}\ \ \mathbf{z}]$ and $d_1$ is the slope of the line of $\mathbf{z}$ on $\mathbf{x}$, then the slope of the line of $\mathbf{y}$ on $\mathbf{x}$ is $b_1 + b_2d_1$. (Hint: expand $\mathbf{x}_c'\mathbf{y}$ using $\mathbf{y} = \hat{\mathbf{y}} + \mathbf{e}$.)

#### Stretch

**10.13.** For a design with an intercept, show that the residuals have sample covariance 0 with every column of $\mathbf{X}$ and with $\hat{\mathbf{y}}$, and that $h_{ii} \ge 1/n$. (Hint: apply Theorem 10.19 with $\mathbf{X}_1 = \mathbf{1}$.)

**10.14.** In the setting of Theorem 10.14, show that $R^2 = \mathbf{s}'\hat{\boldsymbol{\Sigma}}^{-1}\mathbf{s}/s_y^2$, where $s_y^2$ is the sample variance of $\mathbf{y}$.

**10.15.** Let $\mathbf{X}_c = [\mathbf{x}_1\ \ \mathbf{x}_2]$ have centered columns of unit length with $\mathbf{x}_1'\mathbf{x}_2 = r$, $\lvert r \rvert < 1$, and $\mathbf{X}_c'\mathbf{y} = (c_1, c_2)'$. Find the coefficients $b_1, b_2$, show that $b_1 + b_2 = (c_1 + c_2)/(1 + r)$ and $b_1 - b_2 = (c_1 - c_2)/(1 - r)$, and say what happens to each as $r \to 1$.

### Coding Exercises

**10.C1.** For five seeded random $20 \times 4$ matrices $\mathbf{X}$ and random $\mathbf{y}$, verify with `np.allclose` that $\mathbf{P}_{\mathbf{X}}$ is symmetric and idempotent, $\operatorname{tr}(\mathbf{P}_{\mathbf{X}}) = 4$, $\mathbf{X}'\mathbf{e} = \mathbf{0}$, and $\lVert\mathbf{y}\rVert^2 = \lVert\hat{\mathbf{y}}\rVert^2 + \lVert\mathbf{e}\rVert^2$. Then replace the last column by the sum of the first two and show with `lstsq` that the rank is 3 and the fitted values match those of the first three columns.

**10.C2.** Create 30 values of $x$ with one extreme value and plot the leverages against $x$. For the most extreme point add 10 to $y$ and confirm that the fitted value moves by exactly $10\,h_{ii}$. Repeat for the least extreme point.

**10.C3.** Using the class design $\mathbf{X}_c$, draw 1000 response vectors from the truth $(20, 4, 0.5)$ with noise standard deviation 6. Print the mean coefficient vector and the mean of $\lVert\mathbf{e}\rVert^2$ beside $36(n - p)$. Explain the second comparison using $\operatorname{tr}(\mathbf{I} - \mathbf{P}_{\mathbf{X}})$.

---

## What Comes Next

The formula $(\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}'\mathbf{y}$ squares the condition number of the problem. Chapter 11 solves least squares through the QR decomposition, never forming $\mathbf{X}'\mathbf{X}$. Chapter 13 shows that the smallest solution of Section 10.5 is the Moore-Penrose solution. The sample covariance matrix returns in Chapters 17 and 18 (nonnegative definiteness and principal components) and in Chapter 23, where the sums of squares get distributions.
