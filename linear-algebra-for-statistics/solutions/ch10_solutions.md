# Solutions to Chapter 10

Worked solutions to the exercises of Chapter 10, in the same order as the exercises. Try each exercise before you read its solution.

## Math Exercises

### Warm-Up

**10.1.** With $\mathbf{x} = (1, 2, 3)'$ and $\mathbf{y} = (1, 3, 2)'$,

$$
\mathbf{X}'\mathbf{X} = \begin{bmatrix} 3 & 6 \\ 6 & 14 \end{bmatrix}, \qquad
\mathbf{X}'\mathbf{y} = \begin{bmatrix} 6 \\ 13 \end{bmatrix}, \qquad
\hat{\boldsymbol{\beta}} = \frac{1}{6}\begin{bmatrix} 14 & -6 \\ -6 & 3 \end{bmatrix}\begin{bmatrix} 6 \\ 13 \end{bmatrix}
= \frac{1}{6}\begin{bmatrix} 84 - 78 \\ -36 + 39 \end{bmatrix} = \begin{bmatrix} 1 \\ 0.5 \end{bmatrix}
$$

since $\det(\mathbf{X}'\mathbf{X}) = 42 - 36 = 6$. Then $\hat{\mathbf{y}} = (1.5, 2, 2.5)'$ and $\mathbf{e} = (-0.5, 1, -0.5)'$. The residuals add to $0$ and $\mathbf{x}'\mathbf{e} = -0.5 + 2 - 1.5 = 0$, so $\mathbf{X}'\mathbf{e} = \mathbf{0}$. Finally $\lVert\mathbf{e}\rVert^2 = 0.25 + 1 + 0.25 = 1.5$.

**10.2.** For $\mathbf{X} = \mathbf{1}$ we have $\mathbf{X}'\mathbf{X} = \mathbf{1}'\mathbf{1} = n$ and $\mathbf{X}'\mathbf{y} = \sum_i y_i = n\bar{y}$, so $\hat{\boldsymbol{\beta}} = n\bar{y}/n = \bar{y}$. The hat matrix is $\mathbf{1}\,n^{-1}\mathbf{1}' = \tfrac{1}{n}\mathbf{1}\mathbf{1}'$. The fitted values are $\hat{\mathbf{y}} = \bar{y}\mathbf{1}$, so $\mathbf{e} = \mathbf{y} - \bar{y}\mathbf{1} = \mathbf{y}_c$ and $\lVert\mathbf{e}\rVert^2 = \lVert\mathbf{y}_c\rVert^2$.

**10.3.** Here $\mathbf{x}'\mathbf{x} = 1 + 4 + 4 = 9$ and

$$
\mathbf{P}_{\mathbf{X}} = \frac{\mathbf{x}\mathbf{x}'}{\mathbf{x}'\mathbf{x}} = \frac{1}{9}\begin{bmatrix} 1 & 2 & 2 \\ 2 & 4 & 4 \\ 2 & 4 & 4 \end{bmatrix}
$$

with trace $(1 + 4 + 4)/9 = 1$. Next $\mathbf{x}'\mathbf{y} = 9 + 0 + 18 = 27$, so $\hat{\boldsymbol{\beta}} = 27/9 = 3$, $\hat{\mathbf{y}} = 3\mathbf{x} = (3, 6, 6)'$, and $\mathbf{e} = (9, 0, 9)' - (3, 6, 6)' = (6, -6, 3)'$. Check: $\mathbf{x}'\mathbf{e} = 6 - 12 + 6 = 0$.

**10.4.** (a) True. $\hat{\mathbf{y}}'\mathbf{y} = \hat{\mathbf{y}}'(\hat{\mathbf{y}} + \mathbf{e}) = \lVert\hat{\mathbf{y}}\rVert^2$, because $\hat{\mathbf{y}}'\mathbf{e} = 0$. (b) False. $\mathbf{e}'\mathbf{y} = \mathbf{e}'(\hat{\mathbf{y}} + \mathbf{e}) = \lVert\mathbf{e}\rVert^2$, which is nonzero unless $\mathbf{e} = \mathbf{0}$ (in Exercise 10.1 it is $-0.5 + 3 - 1 = 1.5$). (c) True. The design has $\mathbf{1} \in \mathcal{C}(\mathbf{X})$ and $\mathbf{e}$ is orthogonal to $\mathcal{C}(\mathbf{X})$, so $\mathbf{1}'\mathbf{e} = 0$. (d) True. The new column space contains the old one, so Theorem 10.19 applies. Directly: any coefficient vector of the smaller model extends to the larger model by a zero coefficient with the same errors, so the minimum over the larger model is no bigger.

**10.5.** $\mathbf{C}_3 = \mathbf{I} - \tfrac{1}{3}\mathbf{1}\mathbf{1}' = \tfrac{1}{3}\begin{bmatrix} 2 & -1 & -1 \\ -1 & 2 & -1 \\ -1 & -1 & 2 \end{bmatrix}$. For $\mathbf{y} = (2, 5, 5)'$ the mean is $4$, and $\mathbf{C}_3\mathbf{y} = \tfrac{1}{3}(4 - 5 - 5,\ -2 + 10 - 5,\ -2 - 5 + 10)' = \tfrac{1}{3}(-6, 3, 3)' = (-2, 1, 1)'$, which is $\mathbf{y} - 4\cdot\mathbf{1}$. For the square, the $(1,1)$ entry of $\mathbf{C}_3^2$ is $\tfrac{1}{9}(4 + 1 + 1) = \tfrac{2}{3}$, and the $(1,2)$ entry is $\tfrac{1}{9}(-2 - 2 + 1) = -\tfrac{1}{3}$. The other entries follow by symmetry of the pattern, so $\mathbf{C}_3^2 = \mathbf{C}_3$. The trace is $\tfrac{2}{3} \cdot 3 = 2$.

**10.6.** The means are $\bar{x} = \bar{y} = 2.5$, so $\mathbf{x}_c = (-1.5, -0.5, 0.5, 1.5)'$ and $\mathbf{y}_c = (-0.5, -1.5, 1.5, 0.5)'$. Then $\mathbf{x}_c'\mathbf{x}_c = 2.25 + 0.25 + 0.25 + 2.25 = 5$, $\mathbf{y}_c'\mathbf{y}_c = 5$, and $\mathbf{x}_c'\mathbf{y}_c = 0.75 + 0.75 + 0.75 + 0.75 = 3$. So

$$
\hat{\boldsymbol{\Sigma}} = \frac{1}{3}\begin{bmatrix} 5 & 3 \\ 3 & 5 \end{bmatrix} = \begin{bmatrix} 5/3 & 1 \\ 1 & 5/3 \end{bmatrix}
$$

The correlation is $r = 3/\sqrt{5 \cdot 5} = 0.6$. The slope is $\hat{\beta}_1 = s_{xy}/s_x^2 = 1/(5/3) = 0.6$ and the intercept is $2.5 - 0.6 \cdot 2.5 = 1$, so the line is $\hat{y} = 1 + 0.6x$. By Theorem 10.15, $R^2 = r^2 = 0.36$.

### Core

**10.7.** $\mathbf{A}^2 = \begin{bmatrix} 1 \cdot 1 + 2 \cdot 0 & 1 \cdot 2 + 2 \cdot 0 \\ 0 & 0 \end{bmatrix} = \mathbf{A}$, so $\mathbf{A}$ is idempotent. It is not symmetric, so it is not an orthogonal projector (an orthogonal projector is symmetric by Chapter 9). Geometrically $\mathbf{A}$ projects onto $\mathcal{C}(\mathbf{A}) = \operatorname{span}\{(1, 0)'\}$ along $\mathcal{N}(\mathbf{A}) = \operatorname{span}\{(-2, 1)'\}$, and these two lines are not perpendicular. Its trace is $1$ and its rank is $1$. For $\mathbf{B}$, $\mathbf{B}^2 = \tfrac{1}{4}\begin{bmatrix} 2 & 2 \\ 2 & 2 \end{bmatrix} = \mathbf{B}$ and $\mathbf{B}' = \mathbf{B}$, so by Lemma 10.7 it is an orthogonal projector, with trace $\tfrac{1}{2} + \tfrac{1}{2} = 1$ and rank 1. Its column space is the line $\operatorname{span}\{(1, 1)'\}$, and $\mathbf{B}\mathbf{y}$ replaces both entries of $\mathbf{y} \in \mathbb{R}^2$ by their mean.

**10.8.** Since $\mathbf{A}$ is invertible, $\mathbf{X}\mathbf{A}\mathbf{v} = \mathbf{0}$ forces $\mathbf{A}\mathbf{v} = \mathbf{0}$ and then $\mathbf{v} = \mathbf{0}$, so $\mathbf{X}\mathbf{A}$ has independent columns. Then

$$
\begin{aligned}
\mathbf{P}_{\mathbf{X}\mathbf{A}} &= \mathbf{X}\mathbf{A}\big(\mathbf{A}'\mathbf{X}'\mathbf{X}\mathbf{A}\big)^{-1}\mathbf{A}'\mathbf{X}' \\
&= \mathbf{X}\mathbf{A}\,\mathbf{A}^{-1}(\mathbf{X}'\mathbf{X})^{-1}(\mathbf{A}')^{-1}\mathbf{A}'\mathbf{X}' = \mathbf{X}(\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}' = \mathbf{P}_{\mathbf{X}}
\end{aligned}
$$

The fitted values are the same, $\mathbf{X}\hat{\boldsymbol{\beta}} = (\mathbf{X}\mathbf{A})(\mathbf{A}^{-1}\hat{\boldsymbol{\beta}})$, and because the columns of $\mathbf{X}\mathbf{A}$ are independent its coefficient vector is unique, so it equals $\mathbf{A}^{-1}\hat{\boldsymbol{\beta}}$. Replacing hours by minutes means multiplying that column by $60$, that is, $\mathbf{A} = \operatorname{diag}(1, 60)$ for a design $[\mathbf{1}\ \ \mathbf{x}]$. The intercept is unchanged, the slope is divided by $60$ (points per minute instead of points per hour), and the fitted values, residuals, and $R^2$ are unchanged.

**10.9.** The columns $(1, 1, 1, 1)'$ and $(1, -1, 1, -1)'$ have dot product $1 - 1 + 1 - 1 = 0$ and squared lengths $4$ and $4$, so $\mathbf{X}'\mathbf{X} = 4\mathbf{I}_2$. Also $\mathbf{X}'\mathbf{y} = (12,\ 3 - 1 + 5 - 3)' = (12, 4)'$, so $\hat{\boldsymbol{\beta}} = (3, 1)'$. Then $\hat{\mathbf{y}} = 3\mathbf{1} + (1, -1, 1, -1)' = (4, 2, 4, 2)'$ and $\mathbf{e} = (-1, -1, 1, 1)'$, with $\lVert\mathbf{e}\rVert^2 = 4$. The mean of $\mathbf{y}$ is $3$, so $\mathbf{y}_c = (0, -2, 2, 0)'$ and $\text{SST} = 8$, giving $R^2 = 1 - 4/8 = 0.5$. In general, if $\mathbf{X}'\mathbf{X}$ is diagonal with entries $\mathbf{a}_{\ast j}'\mathbf{a}_{\ast j}$ (all positive, since the columns are nonzero), the normal equations read $(\mathbf{a}_{\ast j}'\mathbf{a}_{\ast j})\hat{\beta}_j = \mathbf{a}_{\ast j}'\mathbf{y}$ one equation at a time, which gives the formula.

**10.10.** The fitted values depend only on $\mathcal{C}(\mathbf{X}) = \operatorname{span}\{\mathbf{1}, \mathbf{x}\}$, so they are those of Exercise 10.6: $\hat{y} = 1 + 0.6x$, that is, $\hat{\mathbf{y}} = (1.6, 2.2, 2.8, 3.4)'$. (a) A coefficient vector $(\beta_0, \beta_1, \beta_2)'$ gives the fitted values $\beta_0\mathbf{1} + (\beta_1 + 2\beta_2)\mathbf{x}$. Because $\mathbf{1}$ and $\mathbf{x}$ are independent, this equals $\hat{\mathbf{y}}$ exactly when $\beta_0 = 1$ and $\beta_1 + 2\beta_2 = 0.6$. So the solutions are $(1,\ 0.6 - 2t,\ t)'$ for every real $t$, which is $(1, 0.6, 0)' + t\,(0, -2, 1)'$ with $\mathcal{N}(\mathbf{X})$ spanned by $(0, -2, 1)'$, as Theorem 10.16 says. (b) The squared length is $1 + (0.6 - 2t)^2 + t^2$. Its derivative is $-4(0.6 - 2t) + 2t = -2.4 + 10t$, which is zero at $t = 0.24$, and the second derivative $10$ is positive, so this is the minimum. The smallest solution is $(1, 0.12, 0.24)'$, with squared length $1 + 0.0144 + 0.0576 = 1.072$. (c) Every solution has $\mathbf{X}\boldsymbol{\beta} = \hat{\mathbf{y}}$ by the computation in (a), so all give the same fitted values.

**10.11.** Here $\bar{x} = 2$, $\mathbf{x}_c = (-1, -1, -1, 3)'$, and $\mathbf{x}_c'\mathbf{x}_c = 12$. By Theorem 10.17, $h_{ii} = \tfrac{1}{4} + x_{c,i}^2/12$, so $h_{11} = h_{22} = h_{33} = \tfrac{1}{4} + \tfrac{1}{12} = \tfrac{1}{3}$ and $h_{44} = \tfrac{1}{4} + \tfrac{9}{12} = 1$. The sum is $1 + 1 = 2 = p$. For the second part, the $\mathbf{P}$ of a design with an intercept satisfies $h_{44} = h_{44}^2 + \sum_{j \ne 4}h_{4j}^2$ (the proof of Theorem 10.17). With $h_{44} = 1$ this forces $h_{4j} = 0$ for $j \ne 4$, so $\hat{y}_4 = \sum_j h_{4j}y_j = y_4$ whatever $y_4$ is. The line must pass through the fourth point, since no other point can pull it: the three other students all have $x = 1$ and only fix the line's height at $x = 1$.

**10.12.** By Section 10.4.2 the short slope is $\mathbf{x}_c'\mathbf{y}/\mathbf{x}_c'\mathbf{x}_c$, and $d_1 = \mathbf{x}_c'\mathbf{z}/\mathbf{x}_c'\mathbf{x}_c$. Substitute $\mathbf{y} = b_0\mathbf{1} + b_1\mathbf{x} + b_2\mathbf{z} + \mathbf{e}$ into $\mathbf{x}_c'\mathbf{y}$ and evaluate the four terms. First, $\mathbf{x}_c'\mathbf{1} = \mathbf{x}'\mathbf{C}_n\mathbf{1} = 0$. Second, $\mathbf{x}_c'\mathbf{x} = \mathbf{x}_c'(\mathbf{x}_c + \bar{x}\mathbf{1}) = \mathbf{x}_c'\mathbf{x}_c$. Third, $\mathbf{x}_c'\mathbf{z} = d_1\,\mathbf{x}_c'\mathbf{x}_c$. Fourth, $\mathbf{x}_c'\mathbf{e} = \mathbf{x}'\mathbf{e} - \bar{x}\,\mathbf{1}'\mathbf{e} = 0$, because $\mathbf{e}$ is orthogonal to the columns $\mathbf{1}$ and $\mathbf{x}$ of $\mathbf{X}$. So $\mathbf{x}_c'\mathbf{y} = (b_1 + b_2d_1)\,\mathbf{x}_c'\mathbf{x}_c$, and dividing by $\mathbf{x}_c'\mathbf{x}_c$ gives the short slope $b_1 + b_2d_1$.

### Stretch

**10.13.** Since $\mathbf{1} \in \mathcal{C}(\mathbf{X})$, $\mathbf{1}'\mathbf{e} = 0$. The sample covariance of $\mathbf{e}$ with a vector $\mathbf{w}$ is proportional to $\mathbf{e}'\mathbf{C}_n\mathbf{w} = \mathbf{e}'\mathbf{w} - (\mathbf{1}'\mathbf{e})(\mathbf{1}'\mathbf{w})/n = \mathbf{e}'\mathbf{w}$. For $\mathbf{w}$ a column of $\mathbf{X}$, or $\mathbf{w} = \hat{\mathbf{y}} \in \mathcal{C}(\mathbf{X})$, we have $\mathbf{e}'\mathbf{w} = 0$. So all these covariances are zero. For leverage, $\mathcal{C}(\mathbf{1}) \subseteq \mathcal{C}(\mathbf{X})$, so by Theorem 10.19 the matrix $\mathbf{P}_{\mathbf{X}} - \mathbf{P}_{\mathbf{1}}$ is symmetric and idempotent. The proof of Theorem 10.17 used only these two properties to show that diagonal entries are nonnegative: $d_{ii} = \sum_j d_{ij}^2 \ge d_{ii}^2 \ge 0$. The $i$th diagonal entry of $\mathbf{P}_{\mathbf{X}} - \mathbf{P}_{\mathbf{1}}$ is $h_{ii} - 1/n$, so $h_{ii} \ge 1/n$.

**10.14.** The matrix $\mathbf{Z} = [\mathbf{1}\ \ \mathbf{X}_c]$ in the proof of Theorem 10.14 has independent columns, so $\mathbf{X}_c$ does, and $\hat{\boldsymbol{\Sigma}} = \mathbf{X}_c'\mathbf{X}_c/(n-1)$ is invertible by Theorem 10.4. The same proof shows $\hat{\mathbf{y}}_c = \hat{\mathbf{y}} - \bar{y}\mathbf{1} = \mathbf{X}_c\mathbf{b}$ with $\mathbf{b} = \hat{\boldsymbol{\Sigma}}^{-1}\mathbf{s}$. Therefore

$$
\text{SSR} = \lVert\mathbf{X}_c\mathbf{b}\rVert^2 = \mathbf{b}'\mathbf{X}_c'\mathbf{X}_c\mathbf{b} = (n-1)\,\mathbf{b}'\hat{\boldsymbol{\Sigma}}\mathbf{b} = (n-1)\,\mathbf{s}'\hat{\boldsymbol{\Sigma}}^{-1}\hat{\boldsymbol{\Sigma}}\hat{\boldsymbol{\Sigma}}^{-1}\mathbf{s} = (n-1)\,\mathbf{s}'\hat{\boldsymbol{\Sigma}}^{-1}\mathbf{s}
$$

and $\text{SST} = (n-1)s_y^2$. Dividing, $R^2 = \mathbf{s}'\hat{\boldsymbol{\Sigma}}^{-1}\mathbf{s}/s_y^2$. For one predictor, $\hat{\boldsymbol{\Sigma}} = s_x^2$ and $\mathbf{s} = s_{xy}$, so $R^2 = s_{xy}^2/(s_x^2s_y^2) = r_{xy}^2$, as in Theorem 10.15.

**10.15.** With unit-length centered columns, $\mathbf{X}_c'\mathbf{X}_c = \begin{bmatrix} 1 & r \\ r & 1 \end{bmatrix}$, whose inverse is $\tfrac{1}{1 - r^2}\begin{bmatrix} 1 & -r \\ -r & 1 \end{bmatrix}$. Hence

$$
\mathbf{b} = \frac{1}{1 - r^2}\begin{bmatrix} c_1 - rc_2 \\ c_2 - rc_1 \end{bmatrix}
$$

Adding the entries gives $b_1 + b_2 = \dfrac{(c_1 + c_2)(1 - r)}{1 - r^2} = \dfrac{c_1 + c_2}{1 + r}$, and subtracting gives $b_1 - b_2 = \dfrac{(c_1 - c_2)(1 + r)}{1 - r^2} = \dfrac{c_1 - c_2}{1 - r}$. As $r \to 1$ the sum tends to $(c_1 + c_2)/2$, which is bounded. The difference has denominator tending to $0$, so it blows up unless $c_1 = c_2$. The sum is the stable quantity (the effect of the two nearly equal columns together), and the split between them is unstable. This is the pattern of Figure 10.1.

## Coding Exercises

**10.C1.** The code builds five random designs and checks each property. The last lines make the fourth column the sum of the first two.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)


def hat(X):
    return X @ np.linalg.solve(X.T @ X, X.T)


rng = np.random.default_rng(1)
for k in range(5):
    X = rng.normal(size=(20, 4))
    y = rng.normal(size=20)
    P = hat(X)
    yh = P @ y
    e = y - yh
    print(np.allclose(P, P.T), np.allclose(P @ P, P), round(np.trace(P), 6),
          np.allclose(X.T @ e, 0), np.isclose(y @ y, yh @ yh + e @ e))

X[:, 3] = X[:, 0] + X[:, 1]
fit_ls = X @ np.linalg.lstsq(X, y, rcond=None)[0]
print(np.linalg.matrix_rank(X), np.allclose(fit_ls, hat(X[:, :3]) @ y))
```

Each of the five lines prints `True True 4.0 True True`, and the last line prints `3 True`. The checks confirm Theorem 10.8 (symmetry, idempotence, trace $p = 4$, orthogonality of the residual to the columns, and the Pythagorean identity). With the dependent column, `lstsq` reports rank 3 and returns fitted values equal to those from the first three columns, as Theorem 10.16 predicts: the column space is the same, so the projection is the same.

**10.C2.** The code makes 30 values of $x$ with $x_1 = 6$ far from the rest, computes the leverages, and shifts one response by 10.

```python
rng = np.random.default_rng(2)
x = rng.normal(0, 1, 30)
x[0] = 6.0
X = np.column_stack([np.ones(30), x])
P = hat(X)
h = np.diag(P)
y = rng.normal(0, 1, 30)
for i in (np.argmax(h), np.argmin(h)):
    y2 = y.copy()
    y2[i] += 10
    print(i, h[i], (P @ y2 - P @ y)[i], 10 * h[i])
xc = x - x.mean()
print(np.allclose(h, 1 / 30 + xc**2 / (xc @ xc)))
```

The extreme point (index 0) has leverage $0.558$, and shifting its response by 10 moves its fitted value by $5.581 = 10 \cdot 0.558$. The least extreme point (index 18, with $x$ closest to the mean) has leverage $0.0333$, and its fitted value moves by $0.333$, again exactly $10\,h_{ii}$. The last line prints `True`, confirming the formula $h_{ii} = 1/n + (x_i - \bar{x})^2/\mathbf{x}_c'\mathbf{x}_c$. A plot of $h_{ii}$ against $x_i$ is a U-shaped parabola with its minimum $1/30$ at $x = \bar{x}$, with the point at $x = 6$ far up the right arm.

**10.C3.** The code regenerates the class design of Section 10.4 with its seed, then draws 1000 responses at once as the columns of a matrix.

```python
rng = np.random.default_rng(10)
n = 200
hrs = rng.normal(5, 2, n)
prior = 70 + 3 * (hrs - 5) + rng.normal(0, 6, n)
Xc = np.column_stack([np.ones(n), hrs, prior])
rng = np.random.default_rng(3)
beta = np.array([20, 4, 0.5])
Y = (Xc @ beta)[:, None] + rng.normal(0, 6, (n, 1000))
B = np.linalg.solve(Xc.T @ Xc, Xc.T @ Y)
E = Y - Xc @ B
sse = (E ** 2).sum(axis=0)
print(B.mean(axis=1), sse.mean(), 36 * (n - 3))
```

The mean coefficient vector is $(19.934, 3.992, 0.502)$, close to the truth $(20, 4, 0.5)$. The mean of $\lVert\mathbf{e}\rVert^2$ over the 1000 draws is $7083.49$, close to $36 \cdot 197 = 7092$. The explanation: write $\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon}$ with noise $\boldsymbol{\varepsilon}$. Since $(\mathbf{I} - \mathbf{P}_{\mathbf{X}})\mathbf{X} = \mathbf{O}$, the residual is $\mathbf{e} = (\mathbf{I} - \mathbf{P}_{\mathbf{X}})\boldsymbol{\varepsilon}$, and $\lVert\mathbf{e}\rVert^2 = \boldsymbol{\varepsilon}'(\mathbf{I} - \mathbf{P}_{\mathbf{X}})\boldsymbol{\varepsilon}$. If the noise entries have mean 0, variance $\sigma^2$, and are uncorrelated, the average of this quadratic form is $\sigma^2\operatorname{tr}(\mathbf{I} - \mathbf{P}_{\mathbf{X}}) = \sigma^2(n - p)$. Here $\sigma^2 = 36$, $n = 200$, $p = 3$. Chapter 23 proves the averaging step. The trace of the residual maker counts the $n - p$ dimensions in which the noise is left over after the fit has used $p$ of them.
