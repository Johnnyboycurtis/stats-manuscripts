# Solutions to Chapter 23

Worked solutions to the exercises of Chapter 23, in the same order as the exercises. Try each exercise before you read its solution.

## Math Exercises

### Warm-Up

**23.1.** The mean is $\boldsymbol{\mu} = \tfrac{1}{4}(1 + 3 + 5 + 3,\ 2 + 0 + 4 + 2)' = (3, 2)'$. The deviations are $(-2, 0)'$, $(0, -2)'$, $(2, 2)'$, $(0, 0)'$. Averaging the entries of the outer products, $\sigma_{11} = (4 + 0 + 4 + 0)/4 = 2$, $\sigma_{22} = (0 + 4 + 4 + 0)/4 = 2$, $\sigma_{12} = (0 + 0 + 4 + 0)/4 = 1$, so

$$
\boldsymbol{\Sigma} = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}
$$

With $\mathbf{a} = (1, -1)'$, Theorem 23.5 gives $\mathbf{a}'\boldsymbol{\Sigma}\mathbf{a} = 2 + 2 - 2(1) = 2$. Directly, $Y_1 - Y_2$ takes the values $-1, 3, 1, 1$ with mean $1$ and deviations $-2, 2, 0, 0$, so the variance is $(4 + 4)/4 = 2$.

**23.2.** By Theorem 23.5, the mean is $\mathbf{A}\boldsymbol{\mu} + \mathbf{b} = (1 + 2,\ 2 - 2)' + (3, 0)' = (6, 0)'$. For the covariance, $\mathbf{A}\boldsymbol{\Sigma} = \begin{bmatrix} 4 + 6 & 6 + 13 \\ 8 - 6 & 12 - 13 \end{bmatrix} = \begin{bmatrix} 10 & 19 \\ 2 & -1 \end{bmatrix}$, and

$$
\mathbf{A}\boldsymbol{\Sigma}\mathbf{A}' = \begin{bmatrix} 10 & 19 \\ 2 & -1 \end{bmatrix}\begin{bmatrix} 1 & 2 \\ 1 & -1 \end{bmatrix} = \begin{bmatrix} 29 & 1 \\ 1 & 5 \end{bmatrix}
$$

The constant $\mathbf{b}$ does not enter the covariance.

**23.3.** $\mathbf{A}\boldsymbol{\Sigma} = \begin{bmatrix} 2 + 2 & 1 + 6 \\ 3 & 9 \end{bmatrix} = \begin{bmatrix} 4 & 7 \\ 3 & 9 \end{bmatrix}$ has trace $13$. Also $\mathbf{A}\boldsymbol{\mu} = (5, 6)'$ and $\boldsymbol{\mu}'\mathbf{A}\boldsymbol{\mu} = 5 + 12 = 17$. By Theorem 23.7, $\operatorname{E}[\mathbf{Y}'\mathbf{A}\mathbf{Y}] = 13 + 17 = 30$.

**23.4.** From Example 23.11, $(\mathbf{X}'\mathbf{X})^{-1} = \tfrac{1}{150}\begin{bmatrix} 155 & -25 \\ -25 & 5 \end{bmatrix}$ and $s^2 = 101.467/3 = 33.822$. So

$$
s^2(\mathbf{X}'\mathbf{X})^{-1} = \frac{33.822}{150}\begin{bmatrix} 155 & -25 \\ -25 & 5 \end{bmatrix} \approx \begin{bmatrix} 34.95 & -5.64 \\ -5.64 & 1.13 \end{bmatrix}
$$

The standard error of the intercept is $\sqrt{34.95} \approx 5.912$. (The slope entry gives $\sqrt{1.127} = 1.062$, as in the text.)

**23.5.** Solving $\mathbf{L}\mathbf{L}' = \boldsymbol{\Sigma}$ with $\mathbf{L} = \begin{bmatrix} l_{11} & 0 \\ l_{21} & l_{22} \end{bmatrix}$: $l_{11}^2 = 4$ gives $l_{11} = 2$; $l_{11}l_{21} = 2$ gives $l_{21} = 1$; $l_{21}^2 + l_{22}^2 = 5$ gives $l_{22} = 2$. So $\mathbf{L} = \begin{bmatrix} 2 & 0 \\ 1 & 2 \end{bmatrix}$ and $\mathbf{L}^{-1} = \begin{bmatrix} 1/2 & 0 \\ -1/4 & 1/2 \end{bmatrix}$. Then $\mathbf{L}^{-1}\boldsymbol{\Sigma} = \begin{bmatrix} 2 & 1 \\ 0 & 2 \end{bmatrix}$ (row 1: $(4, 2)/2$; row 2: $(-1 + 1,\ -\tfrac{1}{2} + \tfrac{5}{2}) = (0, 2)$), and

$$
\begin{bmatrix} 2 & 1 \\ 0 & 2 \end{bmatrix}\begin{bmatrix} 1/2 & -1/4 \\ 0 & 1/2 \end{bmatrix} = \begin{bmatrix} 1 & -\tfrac{1}{2} + \tfrac{1}{2} \\ 0 & 1 \end{bmatrix} = \mathbf{I}
$$

**23.6.** A covariance matrix must be symmetric and nonnegative definite (Theorem 23.3), and every symmetric nonnegative definite matrix is a covariance matrix (for instance of $\mathbf{G}'\mathbf{Z}$ with $\operatorname{Var}(\mathbf{Z}) = \mathbf{I}$). (a) With $\mathbf{z} = (1, -1)'$, $\mathbf{z}'\boldsymbol{\Sigma}\mathbf{z} = 1 - 4 + 1 = -2 < 0$, so no. (b) The eigenvalues are $4$ and $0$, so it can be a covariance matrix, and $\mathbf{z} = (1, -1)'$ gives variance $2 - 4 + 2 = 0$: $Y_1 - Y_2$ is constant. (c) $\mathbf{z} = (0, 1)'$ gives $-1 < 0$, so no.

### Core

**23.7.** (a) Expand $(\mathbf{Y} - \boldsymbol{\mu})(\mathbf{Y} - \boldsymbol{\mu})' = \mathbf{Y}\mathbf{Y}' - \mathbf{Y}\boldsymbol{\mu}' - \boldsymbol{\mu}\mathbf{Y}' + \boldsymbol{\mu}\boldsymbol{\mu}'$ and take expectations with Lemma 23.2: $\operatorname{E}[\mathbf{Y}\mathbf{Y}'] - \boldsymbol{\mu}\boldsymbol{\mu}' - \boldsymbol{\mu}\boldsymbol{\mu}' + \boldsymbol{\mu}\boldsymbol{\mu}' = \operatorname{E}[\mathbf{Y}\mathbf{Y}'] - \boldsymbol{\mu}\boldsymbol{\mu}'$.

(b) If $\boldsymbol{\Sigma}\mathbf{z} = \mathbf{0}$ then $\mathbf{z}'\boldsymbol{\Sigma}\mathbf{z} = 0$. Conversely let $\boldsymbol{\Sigma} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}'$ with $\lambda_i \ge 0$ and $\mathbf{w} = \mathbf{Q}'\mathbf{z}$. Then $0 = \mathbf{z}'\boldsymbol{\Sigma}\mathbf{z} = \sum\lambda_iw_i^2$ forces $\lambda_iw_i = 0$ for every $i$, so $\boldsymbol{\Lambda}\mathbf{w} = \mathbf{0}$ and $\boldsymbol{\Sigma}\mathbf{z} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{w} = \mathbf{0}$. By Theorem 23.3, $\operatorname{Var}(\mathbf{z}'\mathbf{Y}) = 0$ for some $\mathbf{z} \ne \mathbf{0}$ exactly when some $\mathbf{z} \ne \mathbf{0}$ has $\boldsymbol{\Sigma}\mathbf{z} = \mathbf{0}$, that is, when $\boldsymbol{\Sigma}$ is singular.

**23.8.** By Theorem 23.10, $\operatorname{tr}\operatorname{Var}(\hat{\mathbf{Y}}) = \tau^2\operatorname{tr}(\mathbf{P}) = p\tau^2$, since $\operatorname{tr}(\mathbf{P}) = p$ (proof of Theorem 23.12), and $\operatorname{tr}\operatorname{Var}(\mathbf{e}) = \tau^2\operatorname{tr}(\mathbf{I} - \mathbf{P}) = (n - p)\tau^2$. The fitted vector lies in the $p$-dimensional space $\mathcal{C}(\mathbf{X})$ and the residual in the $(n - p)$-dimensional $\mathcal{C}(\mathbf{X})^{\perp}$. The noise has variance $\tau^2$ in each of the $n$ orthogonal directions of an orthonormal basis, and each space collects $\tau^2$ per dimension.

**23.9.** $\mathbf{C}_n$ is symmetric and idempotent with $\mathbf{C}_n\mathbf{1} = \mathbf{0}$ and $\operatorname{tr}(\mathbf{C}_n) = n - \tfrac{1}{n}\mathbf{1}'\mathbf{1} = n - 1$ (Chapter 10). Theorem 23.7 gives $\operatorname{E}[\mathbf{Y}'\mathbf{C}_n\mathbf{Y}] = \operatorname{tr}(\mathbf{C}_n\tau^2\mathbf{I}) + \mu^2\mathbf{1}'\mathbf{C}_n\mathbf{1} = (n - 1)\tau^2 + 0$. Since $\mathbf{Y}'\mathbf{C}_n\mathbf{Y} = \sum(Y_i - \bar{Y})^2$, dividing by $n - 1$ gives an unbiased estimate.

**23.10.** Here $\mathbf{X}'\mathbf{X} = \begin{bmatrix} n & n\bar{x} \\ n\bar{x} & \sum x_i^2 \end{bmatrix}$ with determinant $n\sum x_i^2 - n^2\bar{x}^2 = nS_{xx}$, using $\sum x_i^2 = S_{xx} + n\bar{x}^2$. So

$$
(\mathbf{X}'\mathbf{X})^{-1} = \frac{1}{nS_{xx}}\begin{bmatrix} S_{xx} + n\bar{x}^2 & -n\bar{x} \\ -n\bar{x} & n \end{bmatrix}
$$

and multiplying by $\tau^2$ gives $\operatorname{Var}(\hat{\beta}_0) = \tau^2(1/n + \bar{x}^2/S_{xx})$, $\operatorname{Var}(\hat{\beta}_1) = \tau^2/S_{xx}$, $\operatorname{Cov}(\hat{\beta}_0, \hat{\beta}_1) = -\tau^2\bar{x}/S_{xx}$. If $\mathbf{x}$ is centered, $\bar{x} = 0$ and the covariance is $0$: intercept and slope are uncorrelated, and $\operatorname{Var}(\hat{\beta}_0) = \tau^2/n$ is the variance of a mean.

**23.11.** Unbiasedness gives $\mathbf{A}\mathbf{X} = \mathbf{I}$, so $\mathbf{D}\mathbf{X} = \mathbf{A}\mathbf{X} - (\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}'\mathbf{X} = \mathbf{I} - \mathbf{I} = \mathbf{O}$. Write $\mathbf{A}_0 = (\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}'$, so $\mathbf{A} = \mathbf{A}_0 + \mathbf{D}$. Then

$$
\begin{aligned}
\operatorname{Var}(\mathbf{A}\mathbf{Y}) &= \tau^2(\mathbf{A}_0 + \mathbf{D})(\mathbf{A}_0 + \mathbf{D})' \\
&= \tau^2\bigl(\mathbf{A}_0\mathbf{A}_0' + \mathbf{A}_0\mathbf{D}' + \mathbf{D}\mathbf{A}_0' + \mathbf{D}\mathbf{D}'\bigr)
\end{aligned}
$$

The cross terms vanish: $\mathbf{D}\mathbf{A}_0' = \mathbf{D}\mathbf{X}(\mathbf{X}'\mathbf{X})^{-1} = \mathbf{O}$, and $\mathbf{A}_0\mathbf{D}'$ is its transpose. Since $\tau^2\mathbf{A}_0\mathbf{A}_0' = \tau^2(\mathbf{X}'\mathbf{X})^{-1} = \operatorname{Var}(\hat{\boldsymbol{\beta}})$, we get $\operatorname{Var}(\mathbf{A}\mathbf{Y}) = \operatorname{Var}(\hat{\boldsymbol{\beta}}) + \tau^2\mathbf{D}\mathbf{D}'$, and $\mathbf{D}\mathbf{D}' \succeq \mathbf{O}$ is a Gram matrix (Chapter 17).

**23.12.** By Theorem 23.5, $\operatorname{E}[\mathbf{Z}] = \boldsymbol{\Sigma}^{-1/2}(\boldsymbol{\mu} - \boldsymbol{\mu}) = \mathbf{0}$ and $\operatorname{Var}(\mathbf{Z}) = \boldsymbol{\Sigma}^{-1/2}\boldsymbol{\Sigma}\boldsymbol{\Sigma}^{-1/2} = \mathbf{I}$ (Theorem 23.15, part 2). For the second claim apply Theorem 23.7 to the random vector $\mathbf{Y} - \boldsymbol{\mu}$, which has mean $\mathbf{0}$ and covariance matrix $\boldsymbol{\Sigma}$, with $\mathbf{A} = \boldsymbol{\Sigma}^{-1}$: the expectation is $\operatorname{tr}(\boldsymbol{\Sigma}^{-1}\boldsymbol{\Sigma}) + 0 = \operatorname{tr}(\mathbf{I}_n) = n$.

### Stretch

**23.13.** With $\mathbf{Q}'\mathbf{Q} = \mathbf{I}$, the normal equations for the rotated data are $\tilde{\mathbf{X}}'\mathbf{Q}'\mathbf{Q}\tilde{\mathbf{X}}\mathbf{b} = \tilde{\mathbf{X}}'\mathbf{Q}'\mathbf{Q}\tilde{\mathbf{y}}$, which are the original normal equations, so the coefficients agree. The residual vector is rotated, $\mathbf{Q}(\tilde{\mathbf{y}} - \tilde{\mathbf{X}}\mathbf{b})$, with the same length. By Theorem 23.15, part 3, $\boldsymbol{\Sigma}^{-1/2} = \mathbf{Q}\mathbf{L}^{-1}$ with $\mathbf{Q} = \boldsymbol{\Sigma}^{-1/2}\mathbf{L}$ orthogonal, so the two whitened data sets differ by a rotation and give the same $\hat{\boldsymbol{\beta}}_{\text{GLS}}$. For diagonal $\boldsymbol{\Sigma}$, $\mathbf{L} = \operatorname{diag}(\sigma_1, \dots, \sigma_n)$, the whitened residual is $(y_i - \mathbf{x}_{i\ast}'\boldsymbol{\beta})/\sigma_i$ in entry $i$, and ordinary least squares minimizes the sum of squares of these entries, which is $\sum_i(y_i - \mathbf{x}_{i\ast}'\boldsymbol{\beta})^2/\sigma_i^2$.

**23.14.** The mean is $\boldsymbol{\mu} = \mathbf{X}\boldsymbol{\beta} + \mathbf{z}\gamma$. By Theorem 23.7 with $\mathbf{A} = \mathbf{I} - \mathbf{P}$ and $(\mathbf{I} - \mathbf{P})\mathbf{X} = \mathbf{O}$,

$$
\operatorname{E}[\mathbf{e}'\mathbf{e}] = \tau^2(n - p) + \gamma^2\mathbf{z}'(\mathbf{I} - \mathbf{P})\mathbf{z} = \tau^2(n - p) + \gamma^2\lVert(\mathbf{I} - \mathbf{P})\mathbf{z}\rVert^2
$$

because $\mathbf{I} - \mathbf{P}$ is symmetric and idempotent. Dividing by $n - p$ gives the first claim, and $\operatorname{E}[\hat{\boldsymbol{\beta}}] = (\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}'(\mathbf{X}\boldsymbol{\beta} + \mathbf{z}\gamma) = \boldsymbol{\beta} + \gamma(\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}'\mathbf{z}$ is the second. So an omitted predictor inflates $s^2$ and biases the coefficients by $\gamma$ times the coefficients of the regression of $\mathbf{z}$ on $\mathbf{X}$. In Chapter 10, leaving out the prior average pushes the hours slope up by $0.5$ times the slope of prior on hours, since hours and prior move together; the slope $5.495$ against $3.501$ is that effect.

**23.15.** The eigenvalues of $(\mathbf{X}'\mathbf{X})^{-1}$ are $1/\lambda_j$ (Chapter 15), and the trace is their sum, so $\operatorname{tr}\operatorname{Var}(\hat{\boldsymbol{\beta}}) = \tau^2\sum 1/\lambda_j$. For a unit eigenvector $\mathbf{u}$ of $\mathbf{X}'\mathbf{X}$ with eigenvalue $\lambda_{\min}$, $(\mathbf{X}'\mathbf{X})^{-1}\mathbf{u} = \mathbf{u}/\lambda_{\min}$, so $\operatorname{Var}(\mathbf{u}'\hat{\boldsymbol{\beta}}) = \tau^2\mathbf{u}'(\mathbf{X}'\mathbf{X})^{-1}\mathbf{u} = \tau^2/\lambda_{\min}$, and $\lVert\mathbf{X}\mathbf{u}\rVert^2 = \mathbf{u}'\mathbf{X}'\mathbf{X}\mathbf{u} = \lambda_{\min}$. With a near-duplicate column, some unit $\mathbf{u}$ (about $(0, 1, -1, 0)'$) makes $\mathbf{X}\mathbf{u}$ almost $\mathbf{0}$, so $\lambda_{\min}$ is tiny and the combination $\mathbf{u}'\hat{\boldsymbol{\beta}}$ has huge variance. The data barely distinguish the two coefficients, which is the long spread along the line of slope $-1$ in Figure 10.1.

**23.16.** Put $\mathbf{d}_k = \mathbf{Y}_k - \mathbf{X}\boldsymbol{\beta}_k$, so $\operatorname{E}[\mathbf{d}_k] = \mathbf{0}$, $\operatorname{E}[\mathbf{d}_2\mathbf{d}_1'] = \operatorname{Cov}(\mathbf{Y}_2, \mathbf{Y}_1) = \sigma_{12}\mathbf{I}$. Since $(\mathbf{I} - \mathbf{P})\mathbf{X} = \mathbf{O}$, $(\mathbf{I} - \mathbf{P})\mathbf{Y}_2 = (\mathbf{I} - \mathbf{P})\mathbf{d}_2$ and $\mathbf{Y}_1'(\mathbf{I} - \mathbf{P}) = \mathbf{d}_1'(\mathbf{I} - \mathbf{P})$. So $\mathbf{Y}_1'(\mathbf{I} - \mathbf{P})\mathbf{Y}_2 = \mathbf{d}_1'(\mathbf{I} - \mathbf{P})\mathbf{d}_2 = \operatorname{tr}((\mathbf{I} - \mathbf{P})\mathbf{d}_2\mathbf{d}_1')$, whose expectation is $\operatorname{tr}((\mathbf{I} - \mathbf{P})\sigma_{12}\mathbf{I}) = (n - p)\sigma_{12}$. Entry $(j, k)$ of $\mathbf{X}_e'\mathbf{X}_e$ is $\mathbf{e}_j'\mathbf{e}_k = \mathbf{Y}_j'(\mathbf{I} - \mathbf{P})\mathbf{Y}_k$ (using symmetry and idempotence of $\mathbf{I} - \mathbf{P}$), with expectation $(n - p)\sigma_{jk}$. So $\operatorname{E}[\mathbf{X}_e'\mathbf{X}_e] = (n - p)\boldsymbol{\Sigma}$.

### Numerical checks

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True)

pop = np.array([[1, 2], [3, 0], [5, 4], [3, 2]], dtype=float)   # 23.1
dev = pop - pop.mean(axis=0)
S1 = dev.T @ dev / 4
a = np.array([1.0, -1])
print(pop.mean(axis=0), S1, a @ S1 @ a, (pop @ a).var())

S = np.array([[4.0, 6], [6, 13]])                               # 23.2
A = np.array([[1.0, 1], [2, -1]])
print(A @ np.array([1.0, 2]) + [3, 0], A @ S @ A.T)

S3 = np.array([[2.0, 1], [1, 3]])                               # 23.3
A3 = np.array([[1.0, 2], [0, 3]])
m3 = np.array([1.0, 2])
print(np.trace(A3 @ S3), m3 @ A3 @ m3, np.trace(A3 @ S3) + m3 @ A3 @ m3)

h = np.array([2.0, 3, 5, 6, 9])                                 # 23.4
X5 = np.column_stack([np.ones(5), h])
y5 = np.array([60.0, 55, 72, 66, 87])
XtXi = np.linalg.inv(X5.T @ X5)
b = XtXi @ X5.T @ y5
s2 = ((y5 - X5 @ b) ** 2).sum() / 3
print(s2 * XtXi, np.sqrt(s2 * np.diag(XtXi)))

S5 = np.array([[4.0, 2], [2, 5]])                               # 23.5
L5 = np.linalg.cholesky(S5)
L5i = np.linalg.inv(L5)
print(L5, L5i, L5i @ S5 @ L5i.T, sep="\n")

for M in ([[1, 2], [2, 1]], [[2, 2], [2, 2]], [[1, 0], [0, -1]]):
    print(np.linalg.eigvalsh(np.array(M, dtype=float)))         # 23.6
```

The output agrees with the hand work: $\boldsymbol{\Sigma}$ and variance 2 in 23.1, mean $(6, 0)'$ and matrix $\begin{bmatrix} 29 & 1 \\ 1 & 5 \end{bmatrix}$ in 23.2, $13 + 17 = 30$ in 23.3, the standard errors $5.912$ and $1.062$ in 23.4, and eigenvalues with a negative entry for (a) and (c) and a zero for (b) in 23.6.

## Coding Exercises

**23.C1.** Theorem 23.5 predicts that the error is only Monte Carlo noise, shrinking like one over the square root of the number of draws, so with ten times fewer draws it should grow by a factor of order $\sqrt{10} \approx 3.2$. A single run is noisy: here it grows from $0.034$ to $0.262$.

```python
rng = np.random.default_rng(231)
G = rng.normal(size=(4, 4))
Sig = G @ G.T + np.eye(4)
A = rng.normal(size=(3, 4))
L = np.linalg.cholesky(Sig)
for N in (200000, 20000):
    Y = rng.normal(size=(N, 4)) @ L.T
    err = np.abs(np.cov((Y @ A.T).T) - A @ Sig @ A.T).max()
    print(N, err)
```

**23.C2.** The formula of Exercise 23.14 gives the expected values, which we compute and compare with the simulation. The truth is $(20, 4)'$ on $[\mathbf{1}\ \ \text{hours}]$ plus $0.5\,\text{prior}$.

```python
rng = np.random.default_rng(10)
n = 200
hrs = rng.normal(5, 2, n)
prior = 70 + 3 * (hrs - 5) + rng.normal(0, 6, n)
X = np.column_stack([np.ones(n), hrs])
tau, gam = 6.0, 0.5
XtXi = np.linalg.inv(X.T @ X)
P = X @ XtXi @ X.T
I = np.eye(n)

rng = np.random.default_rng(232)
R = 5000
Ys = X @ [20.0, 4] + gam * prior + rng.normal(0, tau, size=(R, n))
Bh = Ys @ X @ XtXi
Res = Ys - Ys @ P
print(Bh.mean(axis=0), (Res ** 2).sum(axis=1).mean() / (n - 2))
bias = gam * XtXi @ X.T @ prior
r = (I - P) @ prior
print(np.array([20.0, 4]) + bias, tau ** 2 + gam ** 2 * r @ r / (n - 2))
```

The simulated mean of the hours coefficient sits at the biased value (about $4 + 0.5 \times 3.3$), not at the truth $4$, and the mean of $s^2$ sits above $\tau^2 = 36$, as the formula says.

**23.C3.**

```python
rng = np.random.default_rng(233)
F = np.array([[9.0, 0], [8, 0], [0, 6], [0, 5]])
Sig = F @ F.T + np.diag([16.0, 25, 16, 25])
L = np.linalg.cholesky(Sig)
Li = np.linalg.inv(L)
vals, Q = np.linalg.eigh(Sig)
Sih = Q @ np.diag(vals ** -0.5) @ Q.T
Y = rng.normal(size=(10000, 4)) @ L.T
print(np.cov((Y @ Li.T).T))
print(np.cov((Y @ Sih.T).T))
O = Sih @ L
print(np.allclose(O @ O.T, np.eye(4)))
```

Both sample covariance matrices are close to $\mathbf{I}$, with entries within about $0.02$ of $0$ or $1$, and the check prints `True`.
