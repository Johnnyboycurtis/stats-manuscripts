# Chapter 23: Matrices in Statistics

Every earlier chapter treated the data as fixed numbers. A statistician asks a different question: if the data had come out differently, how different would the answer be? A regression slope computed from one class of students is one number. The slope from another class of the same kind would differ. How much it differs, and in which directions the coefficients move together, is the covariance matrix of the estimator, and that matrix has a formula built from the same products of matrices we have used all book long.

This chapter is the capstone. It introduces random vectors, defines the mean vector and the covariance matrix, and proves a short list of rules for how they change under a matrix. The rules give the mean and covariance of the least squares estimator, a proof that it is the best linear unbiased estimator, an unbiased estimate of the noise variance, and the whitening idea behind generalized least squares. Then the regression thread and the principal components thread meet on one simulated data set.

The chapter uses means and covariances only. It uses no densities, no likelihoods, and no distribution theory: the normal, chi-squared, and $t$ families, confidence intervals, and tests all need distributions and belong to a course in mathematical statistics, not to this book. What you get here is the part of statistics that is linear algebra.

> **Chapter at a Glance**
>
> - **Random vectors (§23.1):** The mean vector $\boldsymbol{\mu}$ and covariance matrix $\boldsymbol{\Sigma}$ of a random vector $\mathbf{Y}$; $\boldsymbol{\Sigma}$ is symmetric and nonnegative definite.
> - **Linear maps (§23.2):** $\operatorname{E}[\mathbf{A}\mathbf{Y} + \mathbf{b}] = \mathbf{A}\boldsymbol{\mu} + \mathbf{b}$ and $\operatorname{Var}(\mathbf{A}\mathbf{Y}) = \mathbf{A}\boldsymbol{\Sigma}\mathbf{A}'$.
> - **Quadratic forms (§23.3):** $\operatorname{E}[\mathbf{Y}'\mathbf{A}\mathbf{Y}] = \operatorname{tr}(\mathbf{A}\boldsymbol{\Sigma}) + \boldsymbol{\mu}'\mathbf{A}\boldsymbol{\mu}$.
> - **Least squares (§23.4):** $\hat{\boldsymbol{\beta}}$ is unbiased with covariance $\tau^2(\mathbf{X}'\mathbf{X})^{-1}$, is best among linear unbiased estimators, and $\mathbf{e}'\mathbf{e}/(n-p)$ is unbiased for the noise variance $\tau^2$.
> - **Whitening (§23.5):** Cholesky and the symmetric square root turn correlated measurements into uncorrelated ones; generalized least squares is ordinary least squares on whitened data.
> - **Threads (§23.6):** Regress out hours studied, then run principal components on the residuals.
> - **Lab (§23.7):** A Monte Carlo check of every formula.

---

## 23.1 Random Vectors, the Mean Vector, and the Covariance Matrix

Pick a student from a class at random and record four scores: math, physics, reading, writing. Before you look, each score is uncertain, and the four together are a *random vector* $\mathbf{Y} = (Y_1, Y_2, Y_3, Y_4)'$. After you look, you hold an observed vector $\mathbf{y}$ of four numbers. In this chapter, and only here, a bold uppercase letter such as $\mathbf{Y}$ names a random vector, and the matching lowercase letter names its observed value. Matrices of constants, such as the design matrix $\mathbf{X}$ of Chapter 10, keep their uppercase letters and are not random.

Probability theory is not developed in this book, so we state exactly what we take from it. A random scalar $U$ has an *expected value* $\operatorname{E}[U]$, a number, with two properties. First, expectation is linear: $\operatorname{E}[aU + bV + c] = a\operatorname{E}[U] + b\operatorname{E}[V] + c$ for random scalars $U$, $V$ and constants $a$, $b$, $c$. Second, if $U \ge 0$ always, then $\operatorname{E}[U] \ge 0$. The *variance* of $U$ is $\operatorname{Var}(U) = \operatorname{E}[(U - \operatorname{E}[U])^2]$, which is nonnegative by the second property. These hold under every probability model, so every formula below holds under every model. The most concrete model is a list of $N$ rows with one row chosen at random, each equally likely. Then $\operatorname{E}$ is the average over the list, and Example 23.4 uses it.

Expectation of a random vector or random matrix acts entry by entry. Linearity then passes to matrices.

**Definition 23.1 (Mean vector and covariance matrix).** For a random vector $\mathbf{Y}$ in $\mathbb{R}^n$, the *mean vector* is $\boldsymbol{\mu} = \operatorname{E}[\mathbf{Y}]$, the vector of the $\operatorname{E}[Y_i]$. For random vectors $\mathbf{Y}$ and $\mathbf{Z}$ with means $\boldsymbol{\mu}$ and $\boldsymbol{\nu}$, the *covariance* is the matrix

$$
\operatorname{Cov}(\mathbf{Y}, \mathbf{Z}) = \operatorname{E}\bigl[(\mathbf{Y} - \boldsymbol{\mu})(\mathbf{Z} - \boldsymbol{\nu})'\bigr]
$$

Its $(i, j)$ entry is $\operatorname{E}[(Y_i - \mu_i)(Z_j - \nu_j)]$. The *covariance matrix* of $\mathbf{Y}$ is $\boldsymbol{\Sigma} = \operatorname{Var}(\mathbf{Y}) = \operatorname{Cov}(\mathbf{Y}, \mathbf{Y}) = \operatorname{E}[(\mathbf{Y} - \boldsymbol{\mu})(\mathbf{Y} - \boldsymbol{\mu})']$. Its diagonal entries are the variances $\sigma_{ii}$ and its off-diagonal entries are the covariances $\sigma_{ij}$.

Two entries of $\mathbf{Y}$ are *uncorrelated* when their covariance is 0. This matrix $\boldsymbol{\Sigma}$ describes the random vector, a property of how $\mathbf{Y}$ varies from draw to draw. The sample covariance matrix $\hat{\boldsymbol{\Sigma}}$ of Chapter 10 is computed from a data matrix. The two are linked in Exercise 23.9 and in the lab.

**Lemma 23.2 (Linearity for matrices).** Let $\mathbf{W}$ be a random $m \times k$ matrix and let $\mathbf{A}$ ($l \times m$), $\mathbf{B}$ ($k \times q$), $\mathbf{C}$ ($l \times q$) be constant. Then $\operatorname{E}[\mathbf{A}\mathbf{W}\mathbf{B} + \mathbf{C}] = \mathbf{A}\operatorname{E}[\mathbf{W}]\mathbf{B} + \mathbf{C}$.

*Proof.* Entry $(i, j)$ of $\mathbf{A}\mathbf{W}\mathbf{B} + \mathbf{C}$ is $\sum_{r}\sum_{s} a_{ir}W_{rs}b_{sj} + c_{ij}$, a linear combination of the $W_{rs}$ plus a constant. By linearity of $\operatorname{E}$ its expectation is $\sum_{r}\sum_{s} a_{ir}\operatorname{E}[W_{rs}]b_{sj} + c_{ij}$, which is entry $(i, j)$ of $\mathbf{A}\operatorname{E}[\mathbf{W}]\mathbf{B} + \mathbf{C}$.

$\square$

**Theorem 23.3 (A covariance matrix is symmetric and nonnegative definite).** Let $\mathbf{Y}$ have mean $\boldsymbol{\mu}$ and covariance matrix $\boldsymbol{\Sigma}$. Then $\boldsymbol{\Sigma}' = \boldsymbol{\Sigma}$, and for every constant $\mathbf{z} \in \mathbb{R}^n$,

$$
\mathbf{z}'\boldsymbol{\Sigma}\mathbf{z} = \operatorname{Var}(\mathbf{z}'\mathbf{Y}) \ge 0
$$

so $\boldsymbol{\Sigma} \succeq \mathbf{O}$.

*Proof.* Entry $(i, j)$ of $\boldsymbol{\Sigma}$ is $\operatorname{E}[(Y_i - \mu_i)(Y_j - \mu_j)]$, and the product of two numbers commutes, so $\sigma_{ij} = \sigma_{ji}$. For the second claim, $\mathbf{z}'\mathbf{Y}$ is a random scalar with mean $\mathbf{z}'\boldsymbol{\mu}$ by Lemma 23.2. Taking $\mathbf{A} = \mathbf{z}'$ and $\mathbf{B} = \mathbf{z}$ in Lemma 23.2,

$$
\begin{aligned}
\mathbf{z}'\boldsymbol{\Sigma}\mathbf{z} &= \operatorname{E}\bigl[\mathbf{z}'(\mathbf{Y} - \boldsymbol{\mu})(\mathbf{Y} - \boldsymbol{\mu})'\mathbf{z}\bigr] \\
&= \operatorname{E}\bigl[(\mathbf{z}'\mathbf{Y} - \mathbf{z}'\boldsymbol{\mu})^2\bigr] = \operatorname{Var}(\mathbf{z}'\mathbf{Y})
\end{aligned}
$$

The expectation of a square is nonnegative by the second property of $\operatorname{E}$.

$\square$

So no combination of the entries of $\mathbf{Y}$ can have negative variance, and this is the whole reason a covariance matrix is nonnegative definite. By Chapter 17, $\boldsymbol{\Sigma} \succ \mathbf{O}$ exactly when every nonzero combination $\mathbf{z}'\mathbf{Y}$ has positive variance. A singular $\boldsymbol{\Sigma}$ means some nonzero combination has variance 0 (Exercise 23.7): the entries carry a redundancy, such as a total score that is the sum of the parts.

**Example 23.4 (A population of four students).** Let $\mathbf{Y} = (Y_1, Y_2)'$ be the (math, reading) pair of a student chosen at random from the list $(2, 1)$, $(4, 3)$, $(6, 3)$, $(8, 5)$ (made-up scores), each equally likely. The mean vector is $\boldsymbol{\mu} = (5, 3)'$. The deviations $\mathbf{Y} - \boldsymbol{\mu}$ are $(-3, -2)'$, $(-1, 0)'$, $(1, 0)'$, $(3, 2)'$, and averaging the four outer products $(\mathbf{Y} - \boldsymbol{\mu})(\mathbf{Y} - \boldsymbol{\mu})'$ gives

$$
\boldsymbol{\Sigma} = \tfrac{1}{4}\left(\begin{bmatrix} 9 & 6 \\ 6 & 4 \end{bmatrix} + \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix} + \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix} + \begin{bmatrix} 9 & 6 \\ 6 & 4 \end{bmatrix}\right) = \begin{bmatrix} 5 & 3 \\ 3 & 2 \end{bmatrix}
$$

Its determinant is $10 - 9 = 1 > 0$ and its trace is positive, so it is positive definite. It divides by $N = 4$, whereas $\hat{\boldsymbol{\Sigma}}$ of Chapter 10 would divide the same sum by $N - 1 = 3$.

---

## 23.2 Linear Transformations of Random Vectors

Most statistics are linear functions of the data: a mean, a difference of two scores, the fitted values. If we know $\boldsymbol{\mu}$ and $\boldsymbol{\Sigma}$ of $\mathbf{Y}$, we can find the mean and covariance of a linear function without redoing any averaging.

**Theorem 23.5 (Mean and covariance under a linear map).** Let $\mathbf{Y}$ and $\mathbf{Z}$ be random vectors, with $\mathbf{Y}$ having mean $\boldsymbol{\mu}$ and covariance matrix $\boldsymbol{\Sigma}$, and let $\mathbf{A}$, $\mathbf{B}$ be constant matrices and $\mathbf{b}$, $\mathbf{c}$ constant vectors of compatible sizes. Then

1. $\operatorname{E}[\mathbf{A}\mathbf{Y} + \mathbf{b}] = \mathbf{A}\boldsymbol{\mu} + \mathbf{b}$.
2. $\operatorname{Cov}(\mathbf{A}\mathbf{Y} + \mathbf{b},\ \mathbf{B}\mathbf{Z} + \mathbf{c}) = \mathbf{A}\operatorname{Cov}(\mathbf{Y}, \mathbf{Z})\mathbf{B}'$.
3. $\operatorname{Var}(\mathbf{A}\mathbf{Y} + \mathbf{b}) = \mathbf{A}\boldsymbol{\Sigma}\mathbf{A}'$.

*Proof.* Part 1 is Lemma 23.2 with $\mathbf{W} = \mathbf{Y}$ and $\mathbf{B} = \mathbf{I}$. For part 2, by part 1 the mean of $\mathbf{A}\mathbf{Y} + \mathbf{b}$ is $\mathbf{A}\boldsymbol{\mu} + \mathbf{b}$, and that of $\mathbf{B}\mathbf{Z} + \mathbf{c}$ is $\mathbf{B}\boldsymbol{\nu} + \mathbf{c}$. The constants cancel in the deviations, $(\mathbf{A}\mathbf{Y} + \mathbf{b}) - (\mathbf{A}\boldsymbol{\mu} + \mathbf{b}) = \mathbf{A}(\mathbf{Y} - \boldsymbol{\mu})$, so

$$
\begin{aligned}
\operatorname{Cov}(\mathbf{A}\mathbf{Y} + \mathbf{b}, \mathbf{B}\mathbf{Z} + \mathbf{c}) &= \operatorname{E}\bigl[\mathbf{A}(\mathbf{Y} - \boldsymbol{\mu})(\mathbf{Z} - \boldsymbol{\nu})'\mathbf{B}'\bigr] \\
&= \mathbf{A}\operatorname{E}\bigl[(\mathbf{Y} - \boldsymbol{\mu})(\mathbf{Z} - \boldsymbol{\nu})'\bigr]\mathbf{B}'
\end{aligned}
$$

by Lemma 23.2. Part 3 is part 2 with $\mathbf{Z} = \mathbf{Y}$, $\mathbf{B} = \mathbf{A}$, $\mathbf{c} = \mathbf{b}$.

$\square$

The sandwich $\mathbf{A}\boldsymbol{\Sigma}\mathbf{A}'$ is the matrix form of the scalar rule $\operatorname{Var}(aU) = a^2\operatorname{Var}(U)$. For one row, $\mathbf{A} = \mathbf{a}'$, it reads $\operatorname{Var}(\mathbf{a}'\mathbf{Y}) = \mathbf{a}'\boldsymbol{\Sigma}\mathbf{a}$, the quadratic form of Chapter 17. Adding the constant $\mathbf{b}$ shifts the mean and does nothing to the covariance. A matrix $\mathbf{A}\boldsymbol{\Sigma}\mathbf{A}'$ is again symmetric and nonnegative definite, as it must be (it is a Gram matrix of Chapter 17 when $\boldsymbol{\Sigma} = \mathbf{G}'\mathbf{G}$).

**Example 23.6 (Sum and difference).** With $\boldsymbol{\Sigma}$ of Example 23.4, let $\mathbf{A} = \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}$, so $\mathbf{A}\mathbf{Y}$ holds the sum and the difference of math and reading. Then

$$
\mathbf{A}\boldsymbol{\Sigma}\mathbf{A}' = \begin{bmatrix} 8 & 5 \\ 2 & 1 \end{bmatrix}\begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix} = \begin{bmatrix} 13 & 3 \\ 3 & 1 \end{bmatrix}
$$

where $\mathbf{A}\boldsymbol{\Sigma} = \begin{bmatrix} 8 & 5 \\ 2 & 1 \end{bmatrix}$. The sum has variance 13 and the difference variance 1. They are correlated, with covariance $\sigma_{11} - \sigma_{22} = 3$. The determinant is $13 - 9 = 4 = (\det\mathbf{A})^2\det\boldsymbol{\Sigma}$, as the product rule of Chapter 14 predicts.

The same theorem explains principal components: if $\boldsymbol{\Sigma} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}'$ (Chapter 16), the scores $\mathbf{Q}'(\mathbf{Y} - \boldsymbol{\mu})$ have covariance matrix $\mathbf{Q}'\boldsymbol{\Sigma}\mathbf{Q} = \boldsymbol{\Lambda}$, so they are uncorrelated with variances equal to the eigenvalues. It also gives the variance of an average. If the entries of $\mathbf{Y}$ are uncorrelated with common variance $\tau^2$, so $\boldsymbol{\Sigma} = \tau^2\mathbf{I}$, the mean $\bar{Y} = \tfrac{1}{n}\mathbf{1}'\mathbf{Y}$ has variance $\tfrac{1}{n^2}\mathbf{1}'(\tau^2\mathbf{I})\mathbf{1} = \tau^2/n$.

---

## 23.3 The Expected Value of a Quadratic Form

Sums of squares such as $\mathbf{e}'\mathbf{e}$ are quadratic forms in a random vector, and to ask what they estimate we need their expectation.

**Theorem 23.7 (Expected value of a quadratic form).** Let $\mathbf{Y}$ have mean $\boldsymbol{\mu}$ and covariance matrix $\boldsymbol{\Sigma}$, and let $\mathbf{A}$ be any constant $n \times n$ matrix. Then

$$
\operatorname{E}[\mathbf{Y}'\mathbf{A}\mathbf{Y}] = \operatorname{tr}(\mathbf{A}\boldsymbol{\Sigma}) + \boldsymbol{\mu}'\mathbf{A}\boldsymbol{\mu}
$$

*Proof.* Write $\mathbf{Y} = \boldsymbol{\mu} + \mathbf{d}$ with $\mathbf{d} = \mathbf{Y} - \boldsymbol{\mu}$, so $\operatorname{E}[\mathbf{d}] = \mathbf{0}$ and $\operatorname{E}[\mathbf{d}\mathbf{d}'] = \boldsymbol{\Sigma}$. Expanding,

$$
\mathbf{Y}'\mathbf{A}\mathbf{Y} = \boldsymbol{\mu}'\mathbf{A}\boldsymbol{\mu} + \boldsymbol{\mu}'\mathbf{A}\mathbf{d} + \mathbf{d}'\mathbf{A}\boldsymbol{\mu} + \mathbf{d}'\mathbf{A}\mathbf{d}
$$

The two middle terms are constant row or column vectors times $\mathbf{d}$, so their expectations are $0$ by Lemma 23.2. The last term is a $1 \times 1$ matrix, equal to its trace, and $\operatorname{tr}(\mathbf{d}'\mathbf{A}\mathbf{d}) = \operatorname{tr}(\mathbf{A}\mathbf{d}\mathbf{d}')$ because $\operatorname{tr}(\mathbf{M}\mathbf{N}) = \operatorname{tr}(\mathbf{N}\mathbf{M})$ (Chapter 2). The trace is a sum of entries, so $\operatorname{E}$ passes through it:

$$
\operatorname{E}[\mathbf{d}'\mathbf{A}\mathbf{d}] = \operatorname{E}\bigl[\operatorname{tr}(\mathbf{A}\mathbf{d}\mathbf{d}')\bigr] = \operatorname{tr}\bigl(\mathbf{A}\operatorname{E}[\mathbf{d}\mathbf{d}']\bigr) = \operatorname{tr}(\mathbf{A}\boldsymbol{\Sigma})
$$

$\square$

The first term measures spread and the second measures location.

**Example 23.8.** In Example 23.4 take $\mathbf{A} = \mathbf{I}$. Then $\operatorname{E}[\mathbf{Y}'\mathbf{Y}] = \operatorname{tr}(\boldsymbol{\Sigma}) + \boldsymbol{\mu}'\boldsymbol{\mu} = 7 + 34 = 41$. Directly, the four values of $\mathbf{Y}'\mathbf{Y}$ are $5$, $25$, $45$, $89$, whose average is $164/4 = 41$.

We check Examples 23.4, 23.6, and 23.8 in code.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True)

pop = np.array([[2, 1], [4, 3], [6, 3], [8, 5]], dtype=float)
mu = pop.mean(axis=0)
dev = pop - mu
Sigma = dev.T @ dev / len(pop)             # average over the list
print(mu, Sigma, np.linalg.det(Sigma), sep="\n")

A = np.array([[1.0, 1], [1, -1]])
print(A @ Sigma @ A.T)
print(np.cov((pop @ A.T).T, bias=True))    # transform rows, then Var
print((pop ** 2).sum(axis=1).mean(), np.trace(Sigma) + mu @ mu)
```

The output matches: $\boldsymbol{\mu} = (5, 3)'$, $\boldsymbol{\Sigma}$ as above with determinant $1$, the matrix $\begin{bmatrix} 13 & 3 \\ 3 & 1 \end{bmatrix}$ computed both ways, and $41$ twice.

---

## 23.4 The Least Squares Estimator

We now put the regression thread into the random setting. We treat the design matrix $\mathbf{X}$ as an $n \times p$ constant matrix with independent columns (in practice we condition on the observed predictors and study how estimates vary across repeated draws of the noise). The response is a random vector, and the model says it is a signal plus noise.

**Definition 23.9 (Linear model with uncorrelated noise of equal variance).** The random vector $\mathbf{Y}$ follows the model $\mathbf{Y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon}$, where $\boldsymbol{\beta}$ is a constant vector (the truth, unknown in practice) and the noise vector $\boldsymbol{\varepsilon}$ satisfies $\operatorname{E}[\boldsymbol{\varepsilon}] = \mathbf{0}$ and $\operatorname{Var}(\boldsymbol{\varepsilon}) = \tau^2\mathbf{I}$.

The symbols $\boldsymbol{\varepsilon}$ and $\tau^2$ are used in this chapter only. Substantively, $\operatorname{E}[\boldsymbol{\varepsilon}] = \mathbf{0}$ says there is no systematic bias at any predictor value, and $\operatorname{Var}(\boldsymbol{\varepsilon}) = \tau^2\mathbf{I}$ says every subject has the same noise variance $\tau^2$ (*homoscedasticity*) and different subjects have uncorrelated errors. (The spatial companion book of this series uses the same $\tau^2$.) By Theorem 23.5 the response has $\operatorname{E}[\mathbf{Y}] = \mathbf{X}\boldsymbol{\beta}$ and $\operatorname{Var}(\mathbf{Y}) = \tau^2\mathbf{I}$. These two facts are all we use. The estimator is the formula of Chapter 10 applied to the random $\mathbf{Y}$, so it is random too: $\hat{\boldsymbol{\beta}} = (\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}'\mathbf{Y}$, and the fitted values and residuals are $\hat{\mathbf{Y}} = \mathbf{P}\mathbf{Y}$ and $\mathbf{e} = (\mathbf{I} - \mathbf{P})\mathbf{Y}$, where $\mathbf{P} = \mathbf{P}_{\mathbf{X}}$. Applied to the observed $\mathbf{y}$ the same formulas give the numbers of Chapter 10. (These three keep their hats and lowercase letters from Chapter 10 even when random.)

**Theorem 23.10 (Mean and covariance of the least squares output).** Under Definition 23.9:

1. $\operatorname{E}[\hat{\boldsymbol{\beta}}] = \boldsymbol{\beta}$ and $\operatorname{Var}(\hat{\boldsymbol{\beta}}) = \tau^2(\mathbf{X}'\mathbf{X})^{-1}$.
2. $\operatorname{E}[\hat{\mathbf{Y}}] = \mathbf{X}\boldsymbol{\beta}$ and $\operatorname{Var}(\hat{\mathbf{Y}}) = \tau^2\mathbf{P}$.
3. $\operatorname{E}[\mathbf{e}] = \mathbf{0}$ and $\operatorname{Var}(\mathbf{e}) = \tau^2(\mathbf{I} - \mathbf{P})$.
4. $\operatorname{Cov}(\hat{\mathbf{Y}}, \mathbf{e}) = \mathbf{O}$.

*Proof.* Part 1: $\hat{\boldsymbol{\beta}} = \mathbf{A}\mathbf{Y}$ with $\mathbf{A} = (\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}'$. By Theorem 23.5, $\operatorname{E}[\hat{\boldsymbol{\beta}}] = \mathbf{A}\mathbf{X}\boldsymbol{\beta} = (\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}'\mathbf{X}\boldsymbol{\beta} = \boldsymbol{\beta}$, and

$$
\operatorname{Var}(\hat{\boldsymbol{\beta}}) = \mathbf{A}(\tau^2\mathbf{I})\mathbf{A}' = \tau^2(\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}'\mathbf{X}(\mathbf{X}'\mathbf{X})^{-1} = \tau^2(\mathbf{X}'\mathbf{X})^{-1}
$$

Parts 2 and 3: $\mathbf{P}$ and $\mathbf{I} - \mathbf{P}$ are symmetric and idempotent with $\mathbf{P}\mathbf{X} = \mathbf{X}$ and $(\mathbf{I} - \mathbf{P})\mathbf{X} = \mathbf{O}$ (Chapter 10). So the means are $\mathbf{P}\mathbf{X}\boldsymbol{\beta} = \mathbf{X}\boldsymbol{\beta}$ and $(\mathbf{I} - \mathbf{P})\mathbf{X}\boldsymbol{\beta} = \mathbf{0}$, and the covariances are $\tau^2\mathbf{P}\mathbf{P}' = \tau^2\mathbf{P}$ and $\tau^2(\mathbf{I} - \mathbf{P})(\mathbf{I} - \mathbf{P})' = \tau^2(\mathbf{I} - \mathbf{P})$. Part 4: by Theorem 23.5, part 2, $\operatorname{Cov}(\mathbf{P}\mathbf{Y}, (\mathbf{I} - \mathbf{P})\mathbf{Y}) = \mathbf{P}(\tau^2\mathbf{I})(\mathbf{I} - \mathbf{P})' = \tau^2\mathbf{P}(\mathbf{I} - \mathbf{P}) = \mathbf{O}$.

$\square$

Part 1 says that across many classes drawn from the same model, the estimates average to the truth (the estimator is *unbiased*) and scatter around it with covariance $\tau^2(\mathbf{X}'\mathbf{X})^{-1}$. The diagonal entries are the variances of the individual coefficients, and the off-diagonal entries say how coefficients move together. The orthogonal pieces of Chapter 10, the fit and the residual, are uncorrelated (part 4). The matrix $(\mathbf{X}'\mathbf{X})^{-1}$ also explains the collinearity of Chapter 10: when two columns are nearly equal, $\mathbf{X}'\mathbf{X}$ is nearly singular and the inverse has huge entries (Exercise 23.15).

**Example 23.11 (Five students).** For $\mathbf{X} = [\mathbf{1}\ \ \mathbf{x}]$ with hours $(2, 3, 5, 6, 9)'$ from Chapter 1, $\mathbf{X}'\mathbf{X} = \begin{bmatrix} 5 & 25 \\ 25 & 155 \end{bmatrix}$ with determinant $775 - 625 = 150$, so

$$
\operatorname{Var}(\hat{\boldsymbol{\beta}}) = \frac{\tau^2}{150}\begin{bmatrix} 155 & -25 \\ -25 & 5 \end{bmatrix}
$$

The slope has variance $5\tau^2/150 = \tau^2/30$, and $30 = \sum(x_i - \bar{x})^2$ is the sum of squares of the centered hours. The intercept and slope are negatively correlated, because a line pivoting about the middle of the data trades a higher slope for a lower intercept.

The unknown $\tau^2$ must itself be estimated, and the residuals do it.

**Theorem 23.12 (Unbiased estimate of the noise variance).** Under Definition 23.9, $\operatorname{E}[\mathbf{e}'\mathbf{e}] = \tau^2(n - p)$. So $s^2 = \mathbf{e}'\mathbf{e}/(n - p)$ is unbiased for $\tau^2$.

*Proof.* The residual is $\mathbf{e} = (\mathbf{I} - \mathbf{P})\mathbf{Y}$, and $\mathbf{I} - \mathbf{P}$ is symmetric and idempotent, so $\mathbf{e}'\mathbf{e} = \mathbf{Y}'(\mathbf{I} - \mathbf{P})\mathbf{Y}$. Apply Theorem 23.7 with $\mathbf{A} = \mathbf{I} - \mathbf{P}$, $\boldsymbol{\mu} = \mathbf{X}\boldsymbol{\beta}$, and $\boldsymbol{\Sigma} = \tau^2\mathbf{I}$:

$$
\operatorname{E}[\mathbf{e}'\mathbf{e}] = \tau^2\operatorname{tr}(\mathbf{I} - \mathbf{P}) + \boldsymbol{\beta}'\mathbf{X}'(\mathbf{I} - \mathbf{P})\mathbf{X}\boldsymbol{\beta}
$$

The second term is $0$ because $(\mathbf{I} - \mathbf{P})\mathbf{X} = \mathbf{O}$. For the trace, $\operatorname{tr}(\mathbf{P}) = \operatorname{tr}(\mathbf{X}(\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}') = \operatorname{tr}((\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}'\mathbf{X}) = \operatorname{tr}(\mathbf{I}_p) = p$, so $\operatorname{tr}(\mathbf{I} - \mathbf{P}) = n - p$.

$\square$

The divisor $n - p$ is the dimension of the space $\mathcal{C}(\mathbf{X})^{\perp}$ in which the residual lives. Dividing by $n$ would give $\tau^2(n-p)/n$ on average, too small. Plugging in $s^2$ gives the estimated covariance matrix $s^2(\mathbf{X}'\mathbf{X})^{-1}$, unbiased for $\operatorname{Var}(\hat{\boldsymbol{\beta}})$, and the *standard error* of $\hat{\beta}_j$ is the square root of its diagonal entry. For the five students, Chapter 10 found $\mathbf{e}'\mathbf{e} = 101.467$, so $s^2 = 101.467/3 = 33.822$ and the standard error of the slope is $\sqrt{33.822/30} = 1.062$.

```python
hours = np.array([2.0, 3, 5, 6, 9])
score = np.array([60.0, 55, 72, 66, 87])
X5 = np.column_stack([np.ones(5), hours])
XtXi = np.linalg.inv(X5.T @ X5)             # the inverse is the point here
print(XtXi * 150)
b5 = XtXi @ X5.T @ score
e5 = score - X5 @ b5
s2_5 = e5 @ e5 / (5 - 2)
print(b5, e5 @ e5, s2_5, np.sqrt(s2_5 * XtXi[1, 1]))
```

### 23.4.1 Why the Least Squares Estimator Is Best

Is $\hat{\boldsymbol{\beta}}$ any good compared with other estimators? A *linear estimator* of $\boldsymbol{\beta}$ is $\mathbf{A}\mathbf{Y}$ for a constant $p \times n$ matrix $\mathbf{A}$. It is *unbiased* if $\operatorname{E}[\mathbf{A}\mathbf{Y}] = \mathbf{A}\mathbf{X}\boldsymbol{\beta} = \boldsymbol{\beta}$ for every $\boldsymbol{\beta}$, which holds exactly when $\mathbf{A}\mathbf{X} = \mathbf{I}$. Many such $\mathbf{A}$ exist, and $(\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}'$ is one. The next theorem says it has the smallest covariance matrix in the sense of $\succeq$, and the proof is a projection argument in $\mathbb{R}^n$.

**Theorem 23.13 (Gauss-Markov).** Under Definition 23.9, let $\mathbf{A}\mathbf{Y}$ be any linear unbiased estimator of $\boldsymbol{\beta}$. Then $\operatorname{Var}(\mathbf{A}\mathbf{Y}) - \operatorname{Var}(\hat{\boldsymbol{\beta}}) \succeq \mathbf{O}$. In particular $\operatorname{Var}(\mathbf{c}'\mathbf{A}\mathbf{Y}) \ge \operatorname{Var}(\mathbf{c}'\hat{\boldsymbol{\beta}})$ for every $\mathbf{c} \in \mathbb{R}^p$, with equality for all $\mathbf{c}$ only if $\mathbf{A}\mathbf{Y} = \hat{\boldsymbol{\beta}}$.

*Proof.* Fix $\mathbf{c}$ and put $\mathbf{a} = \mathbf{A}'\mathbf{c}$, so $\mathbf{c}'\mathbf{A}\mathbf{Y} = \mathbf{a}'\mathbf{Y}$. Unbiasedness, $\mathbf{A}\mathbf{X} = \mathbf{I}$, gives $\mathbf{X}'\mathbf{a} = \mathbf{X}'\mathbf{A}'\mathbf{c} = \mathbf{c}$. The vector $\mathbf{a}_0 = \mathbf{X}(\mathbf{X}'\mathbf{X})^{-1}\mathbf{c}$ lies in $\mathcal{C}(\mathbf{X})$, satisfies $\mathbf{X}'\mathbf{a}_0 = \mathbf{c}$, and gives $\mathbf{a}_0'\mathbf{Y} = \mathbf{c}'(\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}'\mathbf{Y} = \mathbf{c}'\hat{\boldsymbol{\beta}}$. Let $\mathbf{d} = \mathbf{a} - \mathbf{a}_0$. Then $\mathbf{X}'\mathbf{d} = \mathbf{c} - \mathbf{c} = \mathbf{0}$, so $\mathbf{d} \in \mathcal{N}(\mathbf{X}') = \mathcal{C}(\mathbf{X})^{\perp}$, and therefore $\mathbf{d} \perp \mathbf{a}_0$. By Theorem 23.5 and the Pythagorean identity of Chapter 1,

$$
\operatorname{Var}(\mathbf{a}'\mathbf{Y}) = \tau^2\lVert\mathbf{a}\rVert^2 = \tau^2\bigl(\lVert\mathbf{a}_0\rVert^2 + \lVert\mathbf{d}\rVert^2\bigr) \ge \tau^2\lVert\mathbf{a}_0\rVert^2 = \operatorname{Var}(\mathbf{c}'\hat{\boldsymbol{\beta}})
$$

with equality only if $\mathbf{d} = \mathbf{0}$. Since $\operatorname{Var}(\mathbf{c}'\mathbf{A}\mathbf{Y}) - \operatorname{Var}(\mathbf{c}'\hat{\boldsymbol{\beta}}) = \mathbf{c}'[\operatorname{Var}(\mathbf{A}\mathbf{Y}) - \operatorname{Var}(\hat{\boldsymbol{\beta}})]\mathbf{c} \ge 0$ for every $\mathbf{c}$, the difference is nonnegative definite. If equality held for all $\mathbf{c}$, then $\mathbf{d} = \mathbf{0}$ for every $\mathbf{c}$, so $\mathbf{A}'\mathbf{c} = \mathbf{X}(\mathbf{X}'\mathbf{X})^{-1}\mathbf{c}$ for all $\mathbf{c}$ and $\mathbf{A} = (\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}'$.

$\square$

The picture: unbiasedness fixes the part of the weight vector $\mathbf{a}$ that lies in $\mathcal{C}(\mathbf{X})$, and the part in $\mathcal{C}(\mathbf{X})^{\perp}$ is free. That free part adds no information about $\boldsymbol{\beta}$, only noise. Least squares sets it to zero. The theorem makes two claims only: it compares estimators that are linear in $\mathbf{Y}$ and unbiased. Estimators that accept some bias can have smaller variance, and nothing here rules them out.

---

## 23.5 Whitening: Cholesky and the Spectral Square Root

Correlated measurements are awkward: a large value of one predicts a large value of another, so each carries partly the same information. *Whitening* is a linear change of variables that removes the correlation and equalizes the variances.

**Definition 23.14 (Whitening matrix).** Let $\mathbf{Y}$ have a positive definite covariance matrix $\boldsymbol{\Sigma}$. A *whitening matrix* is a square matrix $\mathbf{W}$ with $\operatorname{Var}(\mathbf{W}\mathbf{Y}) = \mathbf{I}$.

By Theorem 23.5, $\operatorname{Var}(\mathbf{W}\mathbf{Y}) = \mathbf{W}\boldsymbol{\Sigma}\mathbf{W}'$, so $\mathbf{W}$ is a whitening matrix exactly when $\mathbf{W}\boldsymbol{\Sigma}\mathbf{W}' = \mathbf{I}$. Two factorizations of $\boldsymbol{\Sigma}$ give one.

**Theorem 23.15 (Whiteners).** Let $\boldsymbol{\Sigma} \succ \mathbf{O}$.

1. If $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}'$ is the Cholesky factorization (Chapter 4), then $\mathbf{W}_1 = \mathbf{L}^{-1}$ is a whitening matrix.
2. If $\boldsymbol{\Sigma} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}'$ is the spectral decomposition, then $\mathbf{W}_2 = \boldsymbol{\Sigma}^{-1/2} = \mathbf{Q}\boldsymbol{\Lambda}^{-1/2}\mathbf{Q}'$ is a whitening matrix.
3. If $\mathbf{W}$ and $\mathbf{W}^{\ast}$ are both whitening matrices, then $\mathbf{W}^{\ast}\mathbf{W}^{-1}$ is orthogonal. So whiteners differ by a rotation or reflection.
4. Conversely, if $\operatorname{E}[\mathbf{Z}] = \mathbf{0}$ and $\operatorname{Var}(\mathbf{Z}) = \mathbf{I}$, then $\boldsymbol{\mu} + \mathbf{L}\mathbf{Z}$ and $\boldsymbol{\mu} + \boldsymbol{\Sigma}^{1/2}\mathbf{Z}$ have mean $\boldsymbol{\mu}$ and covariance matrix $\boldsymbol{\Sigma}$.

*Proof.* Part 1: $\mathbf{L}^{-1}\boldsymbol{\Sigma}(\mathbf{L}^{-1})' = \mathbf{L}^{-1}\mathbf{L}\mathbf{L}'(\mathbf{L}')^{-1} = \mathbf{I}$. Part 2: the matrix $\boldsymbol{\Sigma}^{-1/2}$ is symmetric (Chapter 16), and $\boldsymbol{\Sigma}^{-1/2}\boldsymbol{\Sigma}\boldsymbol{\Sigma}^{-1/2} = \mathbf{Q}\boldsymbol{\Lambda}^{-1/2}\boldsymbol{\Lambda}\boldsymbol{\Lambda}^{-1/2}\mathbf{Q}' = \mathbf{I}$. Part 3: from $\mathbf{W}\boldsymbol{\Sigma}\mathbf{W}' = \mathbf{I}$ we get $\boldsymbol{\Sigma} = \mathbf{W}^{-1}(\mathbf{W}')^{-1} = (\mathbf{W}'\mathbf{W})^{-1}$. With $\mathbf{Q} = \mathbf{W}^{\ast}\mathbf{W}^{-1}$,

$$
\mathbf{Q}\mathbf{Q}' = \mathbf{W}^{\ast}\mathbf{W}^{-1}(\mathbf{W}')^{-1}\mathbf{W}^{\ast\prime} = \mathbf{W}^{\ast}(\mathbf{W}'\mathbf{W})^{-1}\mathbf{W}^{\ast\prime} = \mathbf{W}^{\ast}\boldsymbol{\Sigma}\mathbf{W}^{\ast\prime} = \mathbf{I}
$$

Part 4 is Theorem 23.5 with $\mathbf{A} = \mathbf{L}$ (or $\boldsymbol{\Sigma}^{1/2}$): the covariance is $\mathbf{L}\mathbf{I}\mathbf{L}' = \boldsymbol{\Sigma}$.

$\square$

Part 4 is the recipe of Chapter 4 for simulating correlated measurements from uncorrelated ones; part 1 undoes it. The two whiteners behave differently. $\mathbf{L}^{-1}$ is lower triangular, so whitened variable $i$ uses only $Y_1, \dots, Y_i$: each new variable is the part of $Y_i$ not predictable from the earlier ones, divided by its size. The symmetric $\boldsymbol{\Sigma}^{-1/2}$ treats the variables alike and mixes all of them. Part 3 says the results differ only by a rotation.

**Example 23.16 (A two-score whitener).** Let $\boldsymbol{\Sigma} = \begin{bmatrix} 4 & 6 \\ 6 & 13 \end{bmatrix}$. Its Cholesky factor is $\mathbf{L} = \begin{bmatrix} 2 & 0 \\ 3 & 2 \end{bmatrix}$ (check: $\mathbf{L}\mathbf{L}' = \begin{bmatrix} 4 & 6 \\ 6 & 13 \end{bmatrix}$), with $\mathbf{L}^{-1} = \begin{bmatrix} 1/2 & 0 \\ -3/4 & 1/2 \end{bmatrix}$. So $\mathbf{L}^{-1}\mathbf{Y} = (Y_1/2,\ (Y_2 - \tfrac{3}{2}Y_1)/2)'$: the second entry removes the part of $Y_2$ predicted by $Y_1$ (slope $\sigma_{21}/\sigma_{11} = 3/2$). The eigenvalues are $16$ and $1$, with unit eigenvectors $(1, 2)'/\sqrt{5}$ and $(2, -1)'/\sqrt{5}$, so

$$
\boldsymbol{\Sigma}^{1/2} = \tfrac{1}{5}\begin{bmatrix} 8 & 6 \\ 6 & 17 \end{bmatrix}, \qquad \boldsymbol{\Sigma}^{-1/2} = \tfrac{1}{20}\begin{bmatrix} 17 & -6 \\ -6 & 8 \end{bmatrix}
$$

and the orthogonal matrix of Theorem 23.15, part 3, is $\boldsymbol{\Sigma}^{-1/2}\mathbf{L}$.

```python
Sig2 = np.array([[4.0, 6], [6, 13]])
L = np.linalg.cholesky(Sig2)
Li = np.linalg.inv(L)
vals, Qe = np.linalg.eigh(Sig2)
Sih = Qe @ np.diag(vals ** -0.5) @ Qe.T
print(L, Li, vals, Sih * 20, sep="\n")
print(Li @ Sig2 @ Li.T, Sih @ Sig2 @ Sih, sep="\n")
O = Sih @ L
print(O, O @ O.T, sep="\n")
```

### 23.5.1 Generalized Least Squares

Suppose the noise is correlated or has unequal variances: $\operatorname{Var}(\boldsymbol{\varepsilon}) = \boldsymbol{\Sigma}$ with $\boldsymbol{\Sigma} \succ \mathbf{O}$ known, and $\operatorname{E}[\boldsymbol{\varepsilon}] = \mathbf{0}$. Ordinary least squares is still unbiased (Theorem 23.10, part 1 used only the mean), but its covariance becomes $(\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}'\boldsymbol{\Sigma}\mathbf{X}(\mathbf{X}'\mathbf{X})^{-1}$ by Theorem 23.5, and it is no longer best. Whiten first.

**Theorem 23.17 (Generalized least squares).** Let $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}'$, $\tilde{\mathbf{Y}} = \mathbf{L}^{-1}\mathbf{Y}$ and $\tilde{\mathbf{X}} = \mathbf{L}^{-1}\mathbf{X}$. Then $\tilde{\mathbf{Y}} = \tilde{\mathbf{X}}\boldsymbol{\beta} + \tilde{\boldsymbol{\varepsilon}}$ has noise with mean $\mathbf{0}$ and covariance $\mathbf{I}$, and ordinary least squares on the whitened data is

$$
\hat{\boldsymbol{\beta}}_{\text{GLS}} = (\tilde{\mathbf{X}}'\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}'\tilde{\mathbf{Y}} = (\mathbf{X}'\boldsymbol{\Sigma}^{-1}\mathbf{X})^{-1}\mathbf{X}'\boldsymbol{\Sigma}^{-1}\mathbf{Y}
$$

It is unbiased with $\operatorname{Var}(\hat{\boldsymbol{\beta}}_{\text{GLS}}) = (\mathbf{X}'\boldsymbol{\Sigma}^{-1}\mathbf{X})^{-1}$, and among all linear unbiased estimators $\mathbf{A}\mathbf{Y}$ of $\boldsymbol{\beta}$ it has the smallest covariance matrix in the sense of $\succeq$.

*Proof.* Theorem 23.5 gives $\operatorname{Var}(\mathbf{L}^{-1}\boldsymbol{\varepsilon}) = \mathbf{L}^{-1}\boldsymbol{\Sigma}(\mathbf{L}^{-1})' = \mathbf{I}$, so the whitened model satisfies Definition 23.9 with $\tau^2 = 1$ and design $\tilde{\mathbf{X}}$ (which has independent columns, since $\mathbf{L}^{-1}$ is invertible). Theorem 23.10 gives mean $\boldsymbol{\beta}$ and covariance $(\tilde{\mathbf{X}}'\tilde{\mathbf{X}})^{-1}$. Since $\tilde{\mathbf{X}}'\tilde{\mathbf{X}} = \mathbf{X}'(\mathbf{L}')^{-1}\mathbf{L}^{-1}\mathbf{X} = \mathbf{X}'\boldsymbol{\Sigma}^{-1}\mathbf{X}$ and $\tilde{\mathbf{X}}'\tilde{\mathbf{Y}} = \mathbf{X}'\boldsymbol{\Sigma}^{-1}\mathbf{Y}$, the formulas follow. For optimality, a linear unbiased $\mathbf{A}\mathbf{Y}$ in the original model equals $(\mathbf{A}\mathbf{L})\tilde{\mathbf{Y}}$, which is linear in $\tilde{\mathbf{Y}}$ and unbiased because $(\mathbf{A}\mathbf{L})\tilde{\mathbf{X}} = \mathbf{A}\mathbf{X} = \mathbf{I}$. Theorem 23.13 applied to the whitened model finishes the argument.

$\square$

Using $\boldsymbol{\Sigma}^{-1/2}$ in place of $\mathbf{L}^{-1}$ gives the same $\hat{\boldsymbol{\beta}}_{\text{GLS}}$, because a rotation of the whitened data does not change the least squares fit (Exercise 23.13). With $\boldsymbol{\Sigma} = \tau^2\mathbf{I}$ the estimator is ordinary least squares, and with a diagonal $\boldsymbol{\Sigma}$ it is weighted least squares.

---

## 23.6 Putting the Threads Together: Regression, Then Principal Components

The regression thread asked how scores depend on hours studied. The covariance thread asked what drives the four subject scores together. Here both questions meet in one simulated data set (simulated, with known truth). A class of $n = 200$ students has hours studied and four subject scores. Each score has a baseline of 70, rises by 3 points per hour above 5, and includes two hidden abilities $\mathbf{Z}$ (uncorrelated, unit variance, $\operatorname{Var}(\mathbf{Z}) = \mathbf{I}_2$) as in Chapter 0: a quantitative ability behind math and physics with weights (*loadings*) 9 and 8, and a verbal ability behind reading and writing with loadings 6 and 5, plus independent subject-specific noise $\boldsymbol{\eta}$ of standard deviations $4, 5, 4, 5$ ($\operatorname{Var}(\boldsymbol{\eta}) = \operatorname{diag}(16, 25, 16, 25)$). Thus the scores after removing hours have the form $\mathbf{F}\mathbf{Z} + \boldsymbol{\eta}$ where $\mathbf{F}$ is the $4 \times 2$ loading matrix, so by Theorem 23.5 their true covariance matrix at a fixed number of hours is $\boldsymbol{\Sigma}_{\text{true}} = \mathbf{F}\mathbf{I}_2\mathbf{F}' + \operatorname{diag}(16, 25, 16, 25) = \mathbf{F}\mathbf{F}' + \operatorname{diag}(16, 25, 16, 25)$, and its principal axes are the ability blocks.

Principal components of the raw scores cannot see this cleanly. The hours effect adds a large variance along the direction $(1, 1, 1, 1)'$ and mixes the blocks. The remedy is to regress first. Fit each subject on $[\mathbf{1}\ \ \mathbf{x}]$ with the same design and stack the four residual vectors as the columns of an $n \times 4$ matrix $\mathbf{X}_e$ (a name used in this chapter only). Its columns have mean 0 because $\mathbf{1} \in \mathcal{C}(\mathbf{X})$, and by Theorem 23.12 applied to each column, and its cross-product version in Exercise 23.16, $\hat{\boldsymbol{\Sigma}}_e = \mathbf{X}_e'\mathbf{X}_e/(n - p)$ is unbiased for $\boldsymbol{\Sigma}_{\text{true}}$ (here $p = 2$). The SVD $\mathbf{X}_e = \mathbf{U}\mathbf{D}\mathbf{V}'$ of Chapter 18 gives its eigenvalues as $\sigma_i^2/(n - p)$ and its principal axes as the columns of $\mathbf{V}$.

```python
rng = np.random.default_rng(2301)
n = 200
hrs6 = rng.normal(5, 2, n)
quant, verbal = rng.normal(size=n), rng.normal(size=n)
noise = rng.normal(size=(n, 4))
F = np.array([[9.0, 0], [8, 0], [0, 6], [0, 5]])
sd = np.array([4.0, 5, 4, 5])
scores = (70 + 3 * (hrs6 - 5)[:, None]
          + np.column_stack([quant, verbal]) @ F.T + noise * sd)
Sig_true = F @ F.T + np.diag(sd ** 2)

X6 = np.column_stack([np.ones(n), hrs6])
B6 = np.linalg.solve(X6.T @ X6, X6.T @ scores)        # 2 x 4
Xe = scores - X6 @ B6                                  # residual matrix
print(B6[1], Xe.mean(axis=0))

def pca(M, df):
    U, d, Vt = np.linalg.svd(M, full_matrices=False)
    V = Vt.T * np.sign(Vt.sum(axis=1))          # fix each sign
    return d ** 2 / df, V

lam_e, V_e = pca(Xe, n - 2)
lam_r, V_r = pca(scores - scores.mean(axis=0), n - 1)
print(np.linalg.eigvalsh(Sig_true)[::-1])
print(lam_e, lam_e[:2].sum() / lam_e.sum())
print(lam_r, lam_r[:2].sum() / lam_r.sum())
print(V_e[:, :2].T, V_r[:, :2].T, sep="\n")
```

The slopes on hours recovered by the regression are $2.856$, $3.061$, $3.027$, and $3.124$ for math, physics, reading, and writing, near the truth of 3. The true eigenvalues of $\boldsymbol{\Sigma}_{\text{true}}$ are $165.1$, $81.0$, $21.0$, $20.9$: two large ones for the two abilities and two small ones for noise. The residual covariance matrix gives $192.6$, $79.7$, $22.1$, $19.7$, a sample of 200 recovering the pattern with the usual wobble in the leading value. The first residual component has loadings $(0.684, 0.715, -0.054, -0.134)'$, the quantitative block, and the second has $(0.095, 0.093, 0.716, 0.685)'$, the verbal block. On the raw scores the first two components have loadings $(0.616, 0.651, 0.331, 0.295)'$ and $(-0.307, -0.317, 0.602, 0.665)'$: both mix the two blocks, and the first eigenvalue is inflated to $300.6$ by the hours effect. The first two raw components explain $91.2\%$ of the variance, but a share of that is hours studied, not ability. After regressing hours out, the two residual components explain $86.7\%$, against the true share $85.5\%$.

This is a common pattern: remove what a regression explains, then look for structure in what is left.

---

## 23.7 Python Lab: A Monte Carlo Check of Every Formula

Every formula in this chapter is a statement about averages over many hypothetical data sets, and a computer can produce them. We simulate with known truth and compare empirical means and covariances with the formulas. The normal random numbers from `rng.normal` are a convenient source of noise with the stated mean and covariance. We use nothing about them beyond that.

### 23.7.1 Least Squares: Theorems 23.10, 23.12, and 23.13

We keep the design of the class of 200 from Chapter 10 (hours, prior average, intercept; truth $(20, 4, 0.5)'$; $\tau = 6$) fixed, and draw $10{,}000$ new noise vectors.

```python
rng = np.random.default_rng(10)
n = 200
hrs = rng.normal(5, 2, n)
prior = 70 + 3 * (hrs - 5) + rng.normal(0, 6, n)
X = np.column_stack([np.ones(n), hrs, prior])      # fixed design
beta = np.array([20.0, 4.0, 0.5])
tau, p = 6.0, 3
XtXi = np.linalg.inv(X.T @ X)
P = X @ XtXi @ X.T
I = np.eye(n)

rng = np.random.default_rng(23)
R = 10000
Ys = X @ beta + rng.normal(0, tau, size=(R, n))    # row r: data set r
Bh = Ys @ X @ XtXi                                 # row r: beta-hat
print(Bh.mean(axis=0))
print(np.cov(Bh.T))
print(tau ** 2 * XtXi)

Res = Ys - Ys @ P                                  # residual vectors
sse = (Res ** 2).sum(axis=1)
print(sse.mean() / (n - p), sse.mean() / n, tau ** 2 * (n - p) / n)
print(np.abs(np.cov(Ys @ P.T, Res, rowvar=False)[:n, n:]).max())

G = rng.normal(size=(p, n))
A_alt = XtXi @ X.T + 0.004 * G @ (I - P)           # another unbiased A
print(np.allclose(A_alt @ X, np.eye(p)))
B_alt = Ys @ A_alt.T
gap = np.cov(B_alt.T) - np.cov(Bh.T)
print(np.diag(gap), np.diag(tau ** 2 * (A_alt @ A_alt.T - XtXi)))
print(np.linalg.eigvalsh(gap).min())
```

### 23.7.2 Correlated Vectors: Theorems 23.5 and 23.7

Here $\mathbf{Y}$ has a general mean and covariance matrix, built from Theorem 23.15, part 4.

```python
rng = np.random.default_rng(24)
G3 = rng.normal(size=(3, 3))
Sig3 = G3 @ G3.T + np.eye(3)
mu3 = np.array([1.0, 2, 3])
Lc3 = np.linalg.cholesky(Sig3)
Yd = mu3 + rng.normal(size=(400000, 3)) @ Lc3.T    # rows: draws of Y

A2 = rng.normal(size=(2, 3))
b2 = np.array([5.0, -1])
T = Yd @ A2.T + b2
print(T.mean(axis=0), A2 @ mu3 + b2)
print(np.cov(T.T), A2 @ Sig3 @ A2.T, sep="\n")

Aq = rng.normal(size=(3, 3))                       # not symmetric
q = np.einsum("ri,ij,rj->r", Yd, Aq, Yd)
print(q.mean(), np.trace(Aq @ Sig3) + mu3 @ Aq @ mu3)
```

### 23.7.3 Generalized Least Squares: Theorem 23.17

We now let the 200 students sit in 20 study groups of 10 with similar hours. Students in a group share a group effect, so their noises are correlated: $\boldsymbol{\Sigma} = \tau^2[(1 - \rho)\mathbf{I} + \rho\,\mathbf{B}]$ with $\rho = 0.5$ and $\mathbf{B}$ the matrix with entry 1 when two students share a group.

```python
order = np.argsort(hrs)
Xs = X[order]                                      # groups = hours order
grp = np.repeat(np.arange(20), 10)
rho = 0.5
Sig = tau ** 2 * ((1 - rho) * I + rho * (grp[:, None] == grp[None, :]))
Lg = np.linalg.cholesky(Sig)
Xt = np.linalg.solve(Lg, Xs)                       # whitened design
v_gls = np.linalg.inv(Xt.T @ Xt)
A_ols = np.linalg.solve(Xs.T @ Xs, Xs.T)
v_ols = A_ols @ Sig @ A_ols.T
print(np.diag(v_ols), np.diag(v_gls))
print(np.linalg.eigvalsh(v_ols - v_gls).min())

R2 = 4000
Ysg = Xs @ beta + rng.normal(size=(R2, n)) @ Lg.T  # correlated noise
b_ols = Ysg @ A_ols.T
Yt = np.linalg.solve(Lg, Ysg.T).T                  # whitened responses
b_gls = Yt @ Xt @ v_gls
print(b_ols.mean(axis=0), b_gls.mean(axis=0))
print(np.diag(np.cov(b_ols.T)), np.diag(np.cov(b_gls.T)))
```

### 23.7.4 Figures

Figure 23.1 draws 500 correlated pairs from the $\boldsymbol{\Sigma}$ of Example 23.16 and whitens them both ways. Figure 23.2 shows the spread of $(\hat{\beta}_{\text{hours}}, \hat{\beta}_{\text{prior}})$ over the simulated data sets, with the level curve $\mathbf{u}'[\tau^2(\mathbf{X}'\mathbf{X})^{-1}]^{-1}\mathbf{u} = 4$ around the truth, and the first two principal axes of Section 23.6 before and after regressing out hours.

```python
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figures/ch23", exist_ok=True)
rng = np.random.default_rng(25)
Ycl = rng.normal(size=(500, 2)) @ L.T              # Sig2 and L from 23.5
panels = [("correlated, Var $=\Sigma$", Ycl),
          ("whitened by $L^{-1}$", Ycl @ Li.T),
          ("whitened by $\Sigma^{-1/2}$", Ycl @ Sih.T)]
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.6), sharex=True, sharey=True)
for a, (title, pts) in zip(ax, panels):
    a.scatter(pts[:, 0], pts[:, 1], s=6, color="tab:blue", alpha=0.6)
    a.set(title=title, xlabel="first entry", aspect="equal")
    a.axhline(0, color="gray", lw=0.5)
    a.axvline(0, color="gray", lw=0.5)
ax[0].set_ylabel("second entry")
fig.tight_layout()
fig.savefig("figures/ch23/fig_23_1_whitening.png", dpi=150)

S2 = tau ** 2 * XtXi[1:, 1:]
w, Qs = np.linalg.eigh(S2)
S2h = Qs @ np.diag(np.sqrt(w)) @ Qs.T
th = np.linspace(0, 2 * np.pi, 200)
curve = beta[1:, None] + 2 * S2h @ np.vstack([np.cos(th), np.sin(th)])
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].scatter(Bh[:1500, 1], Bh[:1500, 2], s=5, color="tab:blue",
              alpha=0.4)
ax[0].plot(curve[0], curve[1], color="tab:orange")
ax[0].plot(*beta[1:], "k*", ms=10)
ax[0].set(xlabel="hours coefficient", ylabel="prior coefficient")
x = np.arange(4)
for k, (Vk, lab, col) in enumerate([(V_r, "raw scores", "tab:gray"),
                                    (V_e, "residuals", "tab:blue")]):
    ax[1].bar(x + 0.2 * k, Vk[:, 0], 0.2, color=col, label=lab)
    ax[1].bar(x + 0.2 * k + 0.5, Vk[:, 1], 0.2, color=col, alpha=0.5)
ax[1].set_xticks(x + 0.35, ["math", "phys", "read", "writ"])
ax[1].set(ylabel="loading (solid: PC1, light: PC2)")
ax[1].legend()
fig.tight_layout()
fig.savefig("figures/ch23/fig_23_2_estimator_and_pca.png", dpi=150)
```

![Figure 23.1. Left: 500 pairs with covariance matrix $\boldsymbol{\Sigma}$, a tilted cloud. Middle and right: the same pairs whitened by $\mathbf{L}^{-1}$ and by $\boldsymbol{\Sigma}^{-1/2}$.  Both whitened clouds are round with unit spread, and they differ by a rotation (Theorem 23.15, part 3).](../figures/ch23/fig_23_1_whitening.png)

![Figure 23.2. Left: 1,500 estimates of the hours and prior coefficients over simulated data sets, with the curve for covariance matrix $\tau^2(\mathbf{X}'\mathbf{X})^{-1}$ and the truth (star). Right: loadings of the first (solid) and second (light) principal axes of the four subject scores, for the raw scores (gray) and for the residuals after regressing on hours (blue). The residual axes separate the quantitative block (math, physics) from the verbal block (reading, writing); the raw axes mix them.](../figures/ch23/fig_23_2_estimator_and_pca.png)

What the runs show. In Section 23.7.1 the average of the $10{,}000$ coefficient vectors is $(20.008, 4.000, 0.500)'$, against the truth $(20, 4, 0.5)'$, and the empirical covariance matrix agrees with $\tau^2(\mathbf{X}'\mathbf{X})^{-1}$ to within Monte Carlo error (for example $16.278$ against $16.405$ for the intercept variance, and $0.107$ against $0.109$ for the hours variance). The average of $\mathbf{e}'\mathbf{e}/(n-p)$ is $35.986$, near $\tau^2 = 36$, while the average of $\mathbf{e}'\mathbf{e}/n$ is $35.446$, near $\tau^2(n-p)/n = 35.46$. The largest entry of the empirical covariance between fitted values and residuals is $0.249$, small beside a variance of $36$ and consistent with the exact value $0$. The competing unbiased estimator (the check `A_alt @ X` equals $\mathbf{I}$ prints `True`) has variances above those of least squares by about $0.1$, and the smallest eigenvalue of the difference of covariance matrices is positive ($0.079$), as Theorem 23.13 requires.

In Section 23.7.2 the empirical mean and covariance matrix of $\mathbf{A}\mathbf{Y} + \mathbf{b}$ match $\mathbf{A}\boldsymbol{\mu} + \mathbf{b}$ and $\mathbf{A}\boldsymbol{\Sigma}\mathbf{A}'$, and the average of a quadratic form with a nonsymmetric matrix is $31.906$, against the formula's $31.894$.

In Section 23.7.3 both estimators average to the truth. Their variances differ. The variance of the intercept estimate is $23.902$ for ordinary least squares and $14.028$ for generalized least squares, and the simulation gives $24.313$ and $14.568$; for the hours coefficient the values are $0.337$ and $0.267$ in theory and $0.338$ and $0.262$ in the simulation. The difference of the two covariance matrices is nonnegative definite, as Theorem 23.17 says, with a smallest eigenvalue of zero up to rounding. A zero is expected here: because $\mathbf{1} = \mathbf{X}\mathbf{e}_1$ is an eigenvector of $\boldsymbol{\Sigma}$ (with eigenvalue $\lambda_1$), setting $\mathbf{v} = \mathbf{X}'\mathbf{1} = \mathbf{X}'\mathbf{X}\mathbf{e}_1$ gives $(\mathbf{X}'\mathbf{X})^{-1}\mathbf{v} = \mathbf{e}_1$ and $(\mathbf{X}'\boldsymbol{\Sigma}^{-1}\mathbf{X})^{-1}\mathbf{v} = \lambda_1\mathbf{e}_1$, so $\mathbf{v}'\operatorname{Var}(\hat{\boldsymbol{\beta}}_{\text{OLS}})\mathbf{v} = \lambda_1\mathbf{1}'\mathbf{1} = \mathbf{v}'\operatorname{Var}(\hat{\boldsymbol{\beta}}_{\text{GLS}})\mathbf{v}$.

---

## Exercises

### Math Exercises

#### Warm-Up

**23.1.** A student is drawn at random from the list $(1, 2)$, $(3, 0)$, $(5, 4)$, $(3, 2)$ of (math, reading) pairs, each equally likely. Compute $\boldsymbol{\mu}$ and $\boldsymbol{\Sigma}$, and the variance of $Y_1 - Y_2$ in two ways.

**23.2.** Let $\operatorname{Var}(\mathbf{Y}) = \begin{bmatrix} 4 & 6 \\ 6 & 13 \end{bmatrix}$ and $\operatorname{E}[\mathbf{Y}] = (1, 2)'$. Find the mean vector and covariance matrix of $\mathbf{T} = \begin{bmatrix} 1 & 1 \\ 2 & -1 \end{bmatrix}\mathbf{Y} + \begin{bmatrix} 3 \\ 0 \end{bmatrix}$.

**23.3.** With $\boldsymbol{\mu} = (1, 2)'$, $\boldsymbol{\Sigma} = \begin{bmatrix} 2 & 1 \\ 1 & 3 \end{bmatrix}$ and $\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 0 & 3 \end{bmatrix}$, compute $\operatorname{E}[\mathbf{Y}'\mathbf{A}\mathbf{Y}]$.

**23.4.** For the five students of Example 23.11, find the estimated covariance matrix $s^2(\mathbf{X}'\mathbf{X})^{-1}$ and the standard error of the intercept.

**23.5.** Let $\boldsymbol{\Sigma} = \begin{bmatrix} 4 & 2 \\ 2 & 5 \end{bmatrix}$. Find the Cholesky factor $\mathbf{L}$, the whitening matrix $\mathbf{L}^{-1}$, and verify $\mathbf{L}^{-1}\boldsymbol{\Sigma}(\mathbf{L}^{-1})' = \mathbf{I}$.

**23.6.** Which of these can be the covariance matrix of a random vector? (a) $\begin{bmatrix} 1 & 2 \\ 2 & 1 \end{bmatrix}$; (b) $\begin{bmatrix} 2 & 2 \\ 2 & 2 \end{bmatrix}$; (c) $\begin{bmatrix} 1 & 0 \\ 0 & -1 \end{bmatrix}$. For each that can, say whether some nonzero combination has variance 0.

#### Core

**23.7.** (a) Show that $\boldsymbol{\Sigma} = \operatorname{E}[\mathbf{Y}\mathbf{Y}'] - \boldsymbol{\mu}\boldsymbol{\mu}'$. (b) Show that for $\boldsymbol{\Sigma} \succeq \mathbf{O}$, $\mathbf{z}'\boldsymbol{\Sigma}\mathbf{z} = 0$ if and only if $\boldsymbol{\Sigma}\mathbf{z} = \mathbf{0}$, and conclude that $\boldsymbol{\Sigma}$ is singular exactly when some nonzero combination $\mathbf{z}'\mathbf{Y}$ has variance 0.

**23.8.** Under Definition 23.9 show that $\operatorname{tr}\operatorname{Var}(\hat{\mathbf{Y}}) = p\tau^2$ and $\operatorname{tr}\operatorname{Var}(\mathbf{e}) = (n - p)\tau^2$. Explain why the first is the total variance of the fitted values spread over $p$ dimensions.

**23.9.** Let $\mathbf{Y}$ have $\operatorname{E}[\mathbf{Y}] = \mu\mathbf{1}$ and $\operatorname{Var}(\mathbf{Y}) = \tau^2\mathbf{I}$. Use Theorem 23.7 and the centering matrix $\mathbf{C}_n$ of Chapter 10 to show that $\operatorname{E}[\mathbf{Y}'\mathbf{C}_n\mathbf{Y}] = (n - 1)\tau^2$, so the sample variance of the entries of $\mathbf{Y}$ is unbiased for $\tau^2$.

**23.10.** For simple regression with $\mathbf{X} = [\mathbf{1}\ \ \mathbf{x}]$ and $S_{xx} = \sum(x_i - \bar{x})^2$, show $\operatorname{Var}(\hat{\beta}_1) = \tau^2/S_{xx}$, $\operatorname{Var}(\hat{\beta}_0) = \tau^2(1/n + \bar{x}^2/S_{xx})$, and $\operatorname{Cov}(\hat{\beta}_0, \hat{\beta}_1) = -\tau^2\bar{x}/S_{xx}$. What happens to the covariance if $\mathbf{x}$ is centered first?

**23.11.** (Matrix Gauss-Markov) Let $\mathbf{A}\mathbf{Y}$ be linear unbiased and $\mathbf{D} = \mathbf{A} - (\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}'$. Show $\mathbf{D}\mathbf{X} = \mathbf{O}$ and $\operatorname{Var}(\mathbf{A}\mathbf{Y}) = \operatorname{Var}(\hat{\boldsymbol{\beta}}) + \tau^2\mathbf{D}\mathbf{D}'$, and conclude $\operatorname{Var}(\mathbf{A}\mathbf{Y}) - \operatorname{Var}(\hat{\boldsymbol{\beta}}) \succeq \mathbf{O}$.

**23.12.** Let $\mathbf{Y}$ have mean $\boldsymbol{\mu}$ and covariance matrix $\boldsymbol{\Sigma} \succ \mathbf{O}$ of size $n \times n$. Show that $\mathbf{Z} = \boldsymbol{\Sigma}^{-1/2}(\mathbf{Y} - \boldsymbol{\mu})$ has mean $\mathbf{0}$ and covariance matrix $\mathbf{I}$, and that $\operatorname{E}[(\mathbf{Y} - \boldsymbol{\mu})'\boldsymbol{\Sigma}^{-1}(\mathbf{Y} - \boldsymbol{\mu})] = n$.

#### Stretch

**23.13.** Show that if $\mathbf{Q}$ is orthogonal, ordinary least squares on $(\mathbf{Q}\tilde{\mathbf{X}}, \mathbf{Q}\tilde{\mathbf{y}})$ gives the same coefficients and residual length as on $(\tilde{\mathbf{X}}, \tilde{\mathbf{y}})$. Use it to show that $\boldsymbol{\Sigma}^{-1/2}$ and $\mathbf{L}^{-1}$ give the same generalized least squares estimator. Then, for diagonal $\boldsymbol{\Sigma} = \operatorname{diag}(\sigma_1^2, \dots, \sigma_n^2)$, show that $\hat{\boldsymbol{\beta}}_{\text{GLS}}$ minimizes $\sum_i (y_i - \mathbf{x}_{i\ast}'\boldsymbol{\beta})^2/\sigma_i^2$.

**23.14.** Suppose the true mean is $\operatorname{E}[\mathbf{Y}] = \mathbf{X}\boldsymbol{\beta} + \mathbf{z}\gamma$ with $\mathbf{z} \notin \mathcal{C}(\mathbf{X})$ a constant predictor left out of the fit, and $\operatorname{Var}(\mathbf{Y}) = \tau^2\mathbf{I}$. Show $\operatorname{E}[\mathbf{e}'\mathbf{e}/(n - p)] = \tau^2 + \gamma^2\lVert(\mathbf{I} - \mathbf{P})\mathbf{z}\rVert^2/(n - p)$ and $\operatorname{E}[\hat{\boldsymbol{\beta}}] = \boldsymbol{\beta} + \gamma(\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}'\mathbf{z}$. Say what this means for the hours-only slope of Chapter 10.

**23.15.** Show that $\operatorname{tr}\operatorname{Var}(\hat{\boldsymbol{\beta}}) = \tau^2\sum_{j=1}^p 1/\lambda_j$, where $\lambda_j$ are the eigenvalues of $\mathbf{X}'\mathbf{X}$. If $\mathbf{u}$ is a unit eigenvector for the smallest eigenvalue $\lambda_{\min}$, show $\operatorname{Var}(\mathbf{u}'\hat{\boldsymbol{\beta}}) = \tau^2/\lambda_{\min}$ and $\lVert\mathbf{X}\mathbf{u}\rVert^2 = \lambda_{\min}$. Explain the near-duplicate columns of Chapter 10.

**23.16.** Let $\mathbf{Y}_1, \mathbf{Y}_2$ be two response vectors with $\operatorname{E}[\mathbf{Y}_k] = \mathbf{X}\boldsymbol{\beta}_k$ and $\operatorname{Cov}(\mathbf{Y}_1, \mathbf{Y}_2) = \sigma_{12}\mathbf{I}$. Show $\operatorname{E}[\mathbf{Y}_1'(\mathbf{I} - \mathbf{P})\mathbf{Y}_2] = (n - p)\sigma_{12}$. Conclude that for the $n \times q$ residual matrix $\mathbf{X}_e$ of $q$ responses with common design and $\operatorname{Cov}(\mathbf{Y}_j, \mathbf{Y}_k) = \sigma_{jk}\mathbf{I}$, $\operatorname{E}[\mathbf{X}_e'\mathbf{X}_e] = (n - p)\boldsymbol{\Sigma}$.

### Coding Exercises

**23.C1.** Draw a random $4 \times 4$ positive definite $\boldsymbol{\Sigma}$ and a random $3 \times 4$ matrix $\mathbf{A}$. Simulate $200{,}000$ vectors with covariance $\boldsymbol{\Sigma}$ using the Cholesky factor, and print the largest entry of $\lvert\operatorname{cov}(\mathbf{A}\mathbf{Y}) - \mathbf{A}\boldsymbol{\Sigma}\mathbf{A}'\rvert$. Repeat with $20{,}000$ draws and report how the error changes.

**23.C2.** In the lab design, add the omitted predictor $\mathbf{z} = \text{prior}$ to the truth with $\gamma = 0.5$ but fit only $[\mathbf{1}\ \ \text{hours}]$. Over $5{,}000$ simulated data sets print the mean of $\mathbf{e}'\mathbf{e}/(n-2)$ and of $\hat{\boldsymbol{\beta}}$, and compare with Exercise 23.14.

**23.C3.** For the four-subject $\boldsymbol{\Sigma}_{\text{true}}$ of Section 23.6, compute $\mathbf{L}^{-1}$ and $\boldsymbol{\Sigma}^{-1/2}$, whiten $10{,}000$ simulated vectors both ways, print both sample covariance matrices, and verify that $\boldsymbol{\Sigma}^{-1/2}\mathbf{L}$ is orthogonal.

---

## What Comes Next

This is the last chapter of the book. The tools of the earlier chapters (projection, factorization, eigenvalues, the SVD) reappear here as the language of linear models and multivariate statistics. Distributions come next in a mathematical statistics course: with them, the means and covariances of this chapter grow into confidence regions, tests, and the multivariate normal family, whose ellipses are the ellipses of Chapter 17. Appendix D lists directions for further reading.
