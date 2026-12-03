# Chapter 21: Norms, Convergence, and Iterative Methods

Elimination (Chapters 3 and 4) solves a linear system in a fixed number of steps, and that number grows like $n^3$. For a system with a million unknowns, such as a heat problem on a fine grid, this is too much, and the matrix is mostly zeros, which elimination fills in. A different plan is to guess a solution, improve it with a cheap rule, and repeat. Each improvement costs one multiplication by a sparse matrix. Whether the guesses approach the answer, and how fast, depends on powers of a matrix: the error after $k$ steps is a matrix to the power $k$ applied to the first error.

So we need to say when $\mathbf{A}^k$ shrinks to zero and how to measure the size of a vector or a matrix. This chapter defines norms, proves that $\mathbf{A}^k \to \mathbf{O}$ exactly when every eigenvalue has absolute value below 1, and bounds the error of a linear solve by the condition number. In the network thread, four web pages are ranked by a crowd of surfers using repeated multiplication. In the grid thread of Chapters 3 and 4, the heat system is solved by Jacobi, Gauss-Seidel, over-relaxation, and conjugate gradients, compared by their step counts.

> **Chapter at a Glance**
>
> - **Powers (§21.1):** An iteration $\mathbf{x}_{k+1} = \mathbf{G}\mathbf{x}_k + \mathbf{c}$ has error $\mathbf{G}^k\mathbf{e}_0$, so everything depends on $\mathbf{G}^k$.
> - **Vector norms (§21.2):** $\lVert\mathbf{x}\rVert_1$, $\lVert\mathbf{x}\rVert_2$, $\lVert\mathbf{x}\rVert_\infty$ and the inequalities between them.
> - **Matrix norms (§21.3):** Induced norms, their formulas, and the Frobenius norm $\lVert\mathbf{A}\rVert_F$.
> - **Spectral radius (§21.4):** $\rho(\mathbf{A}) \le \lVert\mathbf{A}\rVert$, and $\mathbf{A}^k \to \mathbf{O}$ if and only if $\rho(\mathbf{A}) < 1$.
> - **Gerschgorin (§21.5):** Eigenvalues lie in discs read off the rows.
> - **Condition number (§21.6):** $\kappa(\mathbf{A})$ bounds the relative error of a solve, and equals $\sigma_1/\sigma_n$.
> - **Markov chains (§21.7):** Column-stochastic matrices, the stationary distribution, and PageRank.
> - **Iterative solvers (§21.8):** Jacobi, Gauss-Seidel, SOR, and conjugate gradients on the heat system.
> - **Lab (§21.9):** The two figures, PageRank, and a sparse system with 2000 unknowns.

---

## 21.1 Linear Iterative Systems and the Convergence of Matrix Powers

A *linear iterative system* repeats one rule: $\mathbf{x}_{k+1} = \mathbf{G}\mathbf{x}_k + \mathbf{c}$ for a fixed square matrix $\mathbf{G}$ and fixed vector $\mathbf{c}$. Chapter 15 met the case $\mathbf{c} = \mathbf{0}$ in the Fibonacci numbers and the weather chain. Now suppose the rule is built so that the wanted solution $\mathbf{x}$ satisfies $\mathbf{x} = \mathbf{G}\mathbf{x} + \mathbf{c}$. Subtracting this equation from the rule gives the error recursion for $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}$:

$$
\mathbf{e}_{k+1} = \mathbf{G}\mathbf{e}_k, \qquad \text{so} \qquad \mathbf{e}_k = \mathbf{G}^k\mathbf{e}_0
$$

The method converges from every starting guess exactly when $\mathbf{G}^k\mathbf{e}_0 \to \mathbf{0}$ for every $\mathbf{e}_0$, that is, when $\mathbf{G}^k \to \mathbf{O}$. A sequence of vectors or matrices converges when each entry converges, and we write $\mathbf{G}^k \to \mathbf{O}$ when every entry of $\mathbf{G}^k$ tends to 0.

The natural guess is that $\mathbf{G}^k \to \mathbf{O}$ when the eigenvalues of $\mathbf{G}$ are small, since diagonalizing gives $\mathbf{G}^k = \mathbf{V}\boldsymbol{\Lambda}^k\mathbf{V}^{-1}$ (Chapter 15). The guess is right, but the size of the entries before they shrink can mislead.

**Example 21.1 (A long detour).** Let $\mathbf{A} = \begin{bmatrix} 0.9 & 5 \\ 0 & 0.9 \end{bmatrix}$. Both eigenvalues equal $0.9$. By induction, $\mathbf{A}^k = \begin{bmatrix} 0.9^k & 5k\,0.9^{k-1} \\ 0 & 0.9^k \end{bmatrix}$. The corner entry $5k\,0.9^{k-1}$ rises to about $19.4$ at $k = 9$ and $k = 10$ before it falls to 0, because $k\,0.9^{k-1} \to 0$.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)

A = np.array([[0.9, 5.0], [0.0, 0.9]])
P = np.eye(2)
for k in range(1, 81):
    P = P @ A
    if k in (1, 5, 9, 10, 20, 40, 80):
        print(k, P[0, 1], np.abs(P).max())
```

The eigenvalues alone do not say how large the iterates get on the way down; the matrix as a whole does. Sections 21.2 and 21.3 give the tools to measure that, and Section 21.4 proves the answer to the convergence question.

---

## 21.2 Vector Norms

Chapter 1 measured a vector by its Euclidean length. There are other sensible measures, and each suits some job: the total of the absolute entries, the largest absolute entry, or the length. What they share is three properties.

**Definition 21.2 (Vector norm).** A *norm* on $\mathbb{R}^n$ is a function $\lVert\cdot\rVert$ that assigns to each vector a real number and satisfies, for all vectors $\mathbf{x}, \mathbf{y}$ and scalars $c$:

1. $\lVert\mathbf{x}\rVert \ge 0$, with $\lVert\mathbf{x}\rVert = 0$ only for $\mathbf{x} = \mathbf{0}$;
2. $\lVert c\mathbf{x}\rVert = \lvert c\rvert\,\lVert\mathbf{x}\rVert$;
3. $\lVert\mathbf{x} + \mathbf{y}\rVert \le \lVert\mathbf{x}\rVert + \lVert\mathbf{y}\rVert$ (the triangle inequality).

**Definition 21.3 ($p$-norms).** For $\mathbf{x} \in \mathbb{R}^n$,

$$
\lVert\mathbf{x}\rVert_1 = \sum_{i=1}^n \lvert x_i\rvert, \qquad
\lVert\mathbf{x}\rVert_2 = \Bigl(\sum_{i=1}^n x_i^2\Bigr)^{1/2}, \qquad
\lVert\mathbf{x}\rVert_\infty = \max_i \lvert x_i\rvert
$$

and for $1 \le p < \infty$, $\lVert\mathbf{x}\rVert_p = \bigl(\sum_i \lvert x_i\rvert^p\bigr)^{1/p}$.

The 2-norm is the length of Chapter 1, the one written $\lVert\mathbf{x}\rVert$ with no subscript there; from now on we write the subscript whenever the choice matters. For $\mathbf{x} = (3, -4, 12)'$ the three norms are $19$, $13$, and $12$.

**Theorem 21.4.** The functions $\lVert\cdot\rVert_1$, $\lVert\cdot\rVert_2$, and $\lVert\cdot\rVert_\infty$ are norms.

*Proof.* Properties 1 and 2 are immediate from the formulas, since $\lvert c x_i\rvert = \lvert c\rvert\lvert x_i\rvert$ and a sum or maximum of absolute values is zero only when every entry is zero. For the triangle inequality: $\lvert x_i + y_i\rvert \le \lvert x_i\rvert + \lvert y_i\rvert$ for each entry. Summing over $i$ gives it for the 1-norm. Taking the maximum over $i$ of the left side, which is at most $\max_i \lvert x_i\rvert + \max_i \lvert y_i\rvert$, gives it for the $\infty$-norm. For the 2-norm it is the triangle inequality proved in Chapter 1 from the Cauchy-Schwarz inequality.

$\square$

The same holds for every $p \ge 1$ (the Minkowski inequality), which we take from the literature. Figure 21.1 shows the unit balls $\{\mathbf{x} : \lVert\mathbf{x}\rVert \le 1\}$ in the plane. The 2-norm gives a disc, the $\infty$-norm a square, and the 1-norm a diamond. A norm decides what "close" means, and the three shapes disagree about which of two points is closer to the origin.

![Figure 21.1. The boundaries of the unit balls of the 1-norm (diamond), 2-norm (circle), and $\infty$-norm (square) in $\mathbb{R}^2$. The point $(1, 1)/\sqrt{2}$ has 2-norm 1, and it lies outside the diamond and inside the square.](../figures/ch21/fig_21_1_unit_balls.png)

The three norms are within fixed factors of each other.

**Theorem 21.5 (Comparing the norms).** For every $\mathbf{x} \in \mathbb{R}^n$,

$$
\lVert\mathbf{x}\rVert_\infty \le \lVert\mathbf{x}\rVert_2 \le \lVert\mathbf{x}\rVert_1 \le \sqrt{n}\,\lVert\mathbf{x}\rVert_2 \le n\,\lVert\mathbf{x}\rVert_\infty
$$

*Proof.* Let $m = \lVert\mathbf{x}\rVert_\infty = \lvert x_j\rvert$. Then $m^2 = x_j^2 \le \sum_i x_i^2$, which is the first inequality. Next, $\lVert\mathbf{x}\rVert_1^2 = \sum_i\sum_l \lvert x_i\rvert\lvert x_l\rvert \ge \sum_i x_i^2 = \lVert\mathbf{x}\rVert_2^2$, since the terms with $i = l$ are among the nonnegative terms of the double sum. This is the second inequality. The Cauchy-Schwarz inequality applied to $\mathbf{1}$ and $(\lvert x_1\rvert, \dots, \lvert x_n\rvert)'$ gives $\lVert\mathbf{x}\rVert_1 \le \sqrt{n}\,\lVert\mathbf{x}\rVert_2$. Finally $\lVert\mathbf{x}\rVert_2^2 \le n m^2$ because each of the $n$ squares is at most $m^2$.

$\square$

**Theorem 21.6 (Equivalence of norms).** For any two norms $\lVert\cdot\rVert_a$ and $\lVert\cdot\rVert_b$ on $\mathbb{R}^n$ there are constants $0 < c \le C$ with $c\,\lVert\mathbf{x}\rVert_a \le \lVert\mathbf{x}\rVert_b \le C\,\lVert\mathbf{x}\rVert_a$ for all $\mathbf{x}$.

We state this without proof. (The idea: a norm is a continuous function, a continuous function is bounded above and below by positive numbers on the closed and bounded (that is, *compact*) unit sphere of the $\infty$-norm, and homogeneity extends the bounds to all $\mathbf{x}$.) Two consequences matter here. A sequence converges entrywise, which is convergence in the $\infty$-norm, exactly when it converges in any norm, so "$\mathbf{x}_k \to \mathbf{x}$" has one meaning. And a bound in one norm becomes a bound in another at the cost of a constant, which we use in Section 21.4.

**The statistics link.** The mean $\bar{y}$ minimizes $\lVert\mathbf{y} - c\mathbf{1}\rVert_2$ (Chapter 1), the median minimizes $\lVert\mathbf{y} - c\mathbf{1}\rVert_1$, and the midrange minimizes $\lVert\mathbf{y} - c\mathbf{1}\rVert_\infty$ (Exercise 21.17). The 1-norm gives fits that resist outliers, and the $\infty$-norm controls the worst error.

```python
x = np.array([3.0, -4.0, 12.0])
print([np.linalg.norm(x, p) for p in (1, 2, np.inf)])
```

The code prints $19, 13, 12$. Exercise 21.C1 checks the chain of Theorem 21.5 on random vectors.

---

## 21.3 Matrix Norms: Induced Norms and the Frobenius Norm

To measure a matrix we ask how much it can stretch a vector, relative to the norm used for vectors.

**Definition 21.7 (Induced matrix norm).** Given a vector norm on $\mathbb{R}^n$ and on $\mathbb{R}^m$, the *induced norm* of an $m \times n$ matrix $\mathbf{A}$ is

$$
\lVert\mathbf{A}\rVert = \max_{\mathbf{x} \ne \mathbf{0}} \frac{\lVert\mathbf{A}\mathbf{x}\rVert}{\lVert\mathbf{x}\rVert} = \max_{\lVert\mathbf{x}\rVert = 1}\lVert\mathbf{A}\mathbf{x}\rVert
$$

The two forms agree because scaling $\mathbf{x}$ does not change the ratio. The maximum exists because $\lVert\mathbf{A}\mathbf{x}\rVert$ is a continuous function on the unit sphere, which is closed and bounded. We write $\lVert\mathbf{A}\rVert_1$, $\lVert\mathbf{A}\rVert_2$, $\lVert\mathbf{A}\rVert_\infty$ for the norms induced by the vector norms of the same names.

**Theorem 21.8 (Properties of an induced norm).** An induced norm is a norm on matrices, and

1. $\lVert\mathbf{A}\mathbf{x}\rVert \le \lVert\mathbf{A}\rVert\,\lVert\mathbf{x}\rVert$ for every $\mathbf{x}$;
2. $\lVert\mathbf{A}\mathbf{B}\rVert \le \lVert\mathbf{A}\rVert\,\lVert\mathbf{B}\rVert$ whenever the product is defined;
3. $\lVert\mathbf{I}\rVert = 1$.

*Proof.* Statement 1 is the definition of the maximum. For statement 2, apply it twice: $\lVert\mathbf{A}\mathbf{B}\mathbf{x}\rVert \le \lVert\mathbf{A}\rVert\lVert\mathbf{B}\mathbf{x}\rVert \le \lVert\mathbf{A}\rVert\lVert\mathbf{B}\rVert\lVert\mathbf{x}\rVert$, and take the maximum over unit $\mathbf{x}$. Statement 3 holds because $\lVert\mathbf{I}\mathbf{x}\rVert = \lVert\mathbf{x}\rVert$. The norm axioms for matrices follow from those for vectors; for the triangle inequality, $\lVert(\mathbf{A} + \mathbf{B})\mathbf{x}\rVert \le \lVert\mathbf{A}\mathbf{x}\rVert + \lVert\mathbf{B}\mathbf{x}\rVert \le (\lVert\mathbf{A}\rVert + \lVert\mathbf{B}\rVert)\lVert\mathbf{x}\rVert$ for unit $\mathbf{x}$.

$\square$

The definition is a maximization, but for three norms it collapses to a formula.

**Theorem 21.9 (Formulas for induced norms).** For an $m \times n$ matrix $\mathbf{A}$,

$$
\lVert\mathbf{A}\rVert_1 = \max_{j}\sum_{i=1}^m \lvert a_{ij}\rvert, \qquad
\lVert\mathbf{A}\rVert_\infty = \max_{i}\sum_{j=1}^n \lvert a_{ij}\rvert, \qquad
\lVert\mathbf{A}\rVert_2 = \sigma_1
$$

the largest absolute column sum, the largest absolute row sum, and the largest singular value of $\mathbf{A}$.

*Proof.* For the 1-norm, let $s = \max_j \sum_i \lvert a_{ij}\rvert$. For any $\mathbf{x}$,

$$
\lVert\mathbf{A}\mathbf{x}\rVert_1 = \sum_i \Bigl\lvert\sum_j a_{ij}x_j\Bigr\rvert \le \sum_i\sum_j \lvert a_{ij}\rvert\lvert x_j\rvert = \sum_j \lvert x_j\rvert\sum_i \lvert a_{ij}\rvert \le s\,\lVert\mathbf{x}\rVert_1
$$

so $\lVert\mathbf{A}\rVert_1 \le s$. If column $j^\ast$ attains the maximum, then $\mathbf{x} = \mathbf{e}_{j^\ast}$ has $\lVert\mathbf{x}\rVert_1 = 1$ and $\lVert\mathbf{A}\mathbf{x}\rVert_1 = s$, so equality holds. The $\infty$-norm formula is Exercise 21.8. For the 2-norm, $\lVert\mathbf{A}\mathbf{x}\rVert_2^2 = \mathbf{x}'\mathbf{A}'\mathbf{A}\mathbf{x}$, so $\lVert\mathbf{A}\mathbf{x}\rVert_2^2/\lVert\mathbf{x}\rVert_2^2$ is the Rayleigh quotient of the symmetric matrix $\mathbf{A}'\mathbf{A}$ (Chapter 17). By the Rayleigh bounds its largest value is the largest eigenvalue of $\mathbf{A}'\mathbf{A}$, attained at a corresponding eigenvector. The singular values of $\mathbf{A}$ (Chapter 18) are the square roots of these eigenvalues, so the largest ratio is $\sigma_1^2$.

$\square$

So the 2-norm of a matrix is the length of the longest semi-axis of the ellipse that $\mathbf{A}$ makes from the unit circle (Chapter 18). It is the hardest of the three to compute and the one used most in theory.

**Example 21.10.** Let $\mathbf{B} = \begin{bmatrix} 1 & -2 \\ 3 & 4 \end{bmatrix}$. The absolute column sums are $4$ and $6$, so $\lVert\mathbf{B}\rVert_1 = 6$. The absolute row sums are $3$ and $7$, so $\lVert\mathbf{B}\rVert_\infty = 7$. For the 2-norm, $\mathbf{B}'\mathbf{B} = \begin{bmatrix} 10 & 10 \\ 10 & 20 \end{bmatrix}$, with trace $30$ and determinant $100$, so its eigenvalues solve $\lambda^2 - 30\lambda + 100 = 0$, giving $\lambda = 15 \pm \sqrt{125}$. Hence $\sigma_1 = \sqrt{15 + 5\sqrt{5}} \approx 5.117$.

The induced norms are not the only matrix norms. The most common other one treats the matrix as a long vector.

**Definition 21.11 (Frobenius norm).** The *Frobenius norm* of $\mathbf{A}$ is $\lVert\mathbf{A}\rVert_F = \bigl(\sum_{i,j} a_{ij}^2\bigr)^{1/2}$.

Chapter 18 used it to measure the error of a low-rank approximation. It is a norm because it is the 2-norm of the vector of entries. Its square is the sum of the squared column lengths, which is $\operatorname{tr}(\mathbf{A}'\mathbf{A})$, so it equals $(\sigma_1^2 + \cdots + \sigma_r^2)^{1/2}$, as $\operatorname{tr}(\mathbf{A}'\mathbf{A})$ is the sum of the eigenvalues of $\mathbf{A}'\mathbf{A}$. Consequently $\lVert\mathbf{A}\rVert_2 \le \lVert\mathbf{A}\rVert_F \le \sqrt{r}\,\lVert\mathbf{A}\rVert_2$. It is also submultiplicative (Exercise 21.10), but it is not induced when $n \ge 2$, because $\lVert\mathbf{I}_n\rVert_F = \sqrt{n}$, not 1. For $\mathbf{B}$ above, $\lVert\mathbf{B}\rVert_F = \sqrt{30} \approx 5.477$.

```python
B = np.array([[1.0, -2.0], [3.0, 4.0]])
col = np.abs(B).sum(axis=0).max()
row = np.abs(B).sum(axis=1).max()
sig = np.linalg.svd(B, compute_uv=False)
fro = np.sqrt((B**2).sum())
print(col, row, sig[0], fro)
print(np.linalg.norm(B, 1), np.linalg.norm(B, np.inf),
      np.linalg.norm(B, 2), np.linalg.norm(B, "fro"))
```

The hand formulas and `np.linalg.norm` agree: $6$, $7$, $5.117$, and $5.477$.

---

## 21.4 The Spectral Radius and Convergence of $\mathbf{A}^k$

Eigenvectors of a real matrix can be complex, so from here on vectors and matrices may have complex entries, with $\lvert x_i\rvert$ the modulus. Every definition and theorem of Sections 21.2 and 21.3 holds word for word in that setting, including the formulas of Theorem 21.9 (Chapter 15 recalls the complex arithmetic).

**Definition 21.12 (Spectral radius).** The *spectral radius* $\rho(\mathbf{A})$ of a square matrix is the largest absolute value of an eigenvalue of $\mathbf{A}$.

The spectral radius is not a norm (a nonzero upper triangular matrix with zero diagonal has $\rho = 0$). It sits below every induced norm.

**Theorem 21.13.** For every induced norm, $\rho(\mathbf{A}) \le \lVert\mathbf{A}\rVert$.

*Proof.* Let $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ with $\mathbf{v} \ne \mathbf{0}$ and $\lvert\lambda\rvert = \rho(\mathbf{A})$. Then $\rho(\mathbf{A})\lVert\mathbf{v}\rVert = \lVert\lambda\mathbf{v}\rVert = \lVert\mathbf{A}\mathbf{v}\rVert \le \lVert\mathbf{A}\rVert\lVert\mathbf{v}\rVert$, and we divide by $\lVert\mathbf{v}\rVert > 0$.

$\square$

So $\rho(\mathbf{A}) \le \min\{\lVert\mathbf{A}\rVert_1, \lVert\mathbf{A}\rVert_\infty, \lVert\mathbf{A}\rVert_2\}$, and a row sum or column sum bounds every eigenvalue. The inequality can be strict by a wide margin: the matrix of Example 21.1 has $\rho = 0.9$ and 2-norm $5.16$. Now the main result.

**Theorem 21.14 (Convergence of matrix powers).** For a square matrix $\mathbf{A}$, $\mathbf{A}^k \to \mathbf{O}$ if and only if $\rho(\mathbf{A}) < 1$.

*Proof.* We use the Schur form of Chapter 15, not the Jordan form. Suppose $\mathbf{A}^k \to \mathbf{O}$ and $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ with $\mathbf{v} \ne \mathbf{0}$. Then $\mathbf{A}^k\mathbf{v} = \lambda^k\mathbf{v} \to \mathbf{0}$, which forces $\lvert\lambda\rvert < 1$.

Conversely, let $\rho = \rho(\mathbf{A}) < 1$ and choose $\varepsilon > 0$ with $\rho + \varepsilon < 1$. By Schur's theorem, $\mathbf{A} = \mathbf{Q}\mathbf{R}\mathbf{Q}^{\mathsf{H}}$ with $\mathbf{Q}$ unitary and $\mathbf{R}$ upper triangular with the eigenvalues on its diagonal, so $\lvert r_{ii}\rvert \le \rho$. For $0 < t \le 1$ put $\mathbf{D}_t = \operatorname{diag}(1, t, t^2, \dots, t^{n-1})$. Entry $(i, j)$ of $\mathbf{M} = \mathbf{D}_t^{-1}\mathbf{R}\mathbf{D}_t$ is $t^{j-i}r_{ij}$, so the diagonal is unchanged and the entries above it are multiplied by powers of $t$. Let $m = \max_i\sum_{j>i}\lvert r_{ij}\rvert$ and take $t = \min\{1, \varepsilon/(m+1)\}$. Every absolute row sum of $\mathbf{M}$ is at most $\rho + t\,m \le \rho + \varepsilon$, so $\lVert\mathbf{M}\rVert_\infty \le \rho + \varepsilon$. Now $\mathbf{A}^k = \mathbf{Q}\mathbf{D}_t\mathbf{M}^k\mathbf{D}_t^{-1}\mathbf{Q}^{\mathsf{H}}$. Unitary matrices preserve the 2-norm, $\lVert\mathbf{D}_t\rVert_2 = 1$, and $\lVert\mathbf{D}_t^{-1}\rVert_2 = t^{-(n-1)}$. By submultiplicativity, the comparison $\lVert\mathbf{N}\rVert_2 \le \sqrt{n}\,\lVert\mathbf{N}\rVert_\infty$ (from Theorem 21.5: $\lVert\mathbf{N}\mathbf{x}\rVert_2 \le \sqrt{n}\lVert\mathbf{N}\mathbf{x}\rVert_\infty \le \sqrt{n}\lVert\mathbf{N}\rVert_\infty\lVert\mathbf{x}\rVert_\infty \le \sqrt{n}\lVert\mathbf{N}\rVert_\infty\lVert\mathbf{x}\rVert_2$), and again submultiplicativity,

$$
\lVert\mathbf{A}^k\rVert_2 \le t^{-(n-1)}\lVert\mathbf{M}^k\rVert_2 \le t^{-(n-1)}\sqrt{n}\,\lVert\mathbf{M}\rVert_\infty^k \le t^{-(n-1)}\sqrt{n}\,(\rho + \varepsilon)^k
$$

The right side tends to 0. Each entry satisfies $\lvert(\mathbf{A}^k)_{ij}\rvert = \lvert\mathbf{e}_i'\mathbf{A}^k\mathbf{e}_j\rvert \le \lVert\mathbf{A}^k\rVert_2$, so every entry tends to 0.

$\square$

The proof gives more. The eigenvalues of $\mathbf{A}^k$ are $\lambda_i^k$, so Theorem 21.13 gives $\rho^k \le \lVert\mathbf{A}^k\rVert_2$. Together with the bound above, $\rho \le \lVert\mathbf{A}^k\rVert_2^{1/k} \le (t^{-(n-1)}\sqrt{n})^{1/k}(\rho + \varepsilon)$, and the constant tends to 1 as $k$ grows. Since $\varepsilon$ was arbitrary, $\lVert\mathbf{A}^k\rVert^{1/k} \to \rho(\mathbf{A})$. In words, the size of $\mathbf{A}^k$ falls at the geometric rate $\rho^k$ in the long run, up to a constant that can be large (Example 21.1, where the constant produced the detour to $19.4$). A reader who has met the Jordan form can see the same thing from the blocks: the power of a block with eigenvalue $\lambda$ has entries like $k\lambda^{k-1}$, which still decay when $\lvert\lambda\rvert < 1$. We do not need that route, and Chapter 19 is optional.

```python
rng = np.random.default_rng(5)
C = rng.normal(size=(5, 5))
C = 0.9 * C / np.abs(np.linalg.eigvals(C)).max()
Ck = np.linalg.matrix_power(C, 200)
print(np.abs(Ck).max(), np.linalg.norm(Ck, 2) ** (1 / 200))
```

A random matrix scaled to $\rho = 0.9$ has a tiny $\mathbf{C}^{200}$ (largest entry $4.9 \times 10^{-10}$), and $\lVert\mathbf{C}^{200}\rVert_2^{1/200} = 0.901$.

---

## 21.5 Gerschgorin Circles

Computing $\rho(\mathbf{A})$ means finding eigenvalues. Often a quick region that contains them is enough. The rows of the matrix supply one.

**Theorem 21.15 (Gerschgorin).** Let $\mathbf{A}$ be a square matrix, and let $r_i = \sum_{j \ne i}\lvert a_{ij}\rvert$. Every eigenvalue of $\mathbf{A}$ lies in at least one of the discs $\{z : \lvert z - a_{ii}\rvert \le r_i\}$, $i = 1, \dots, n$.

*Proof.* Let $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ with $\mathbf{v} \ne \mathbf{0}$, and choose $i$ with $\lvert v_i\rvert = \lVert\mathbf{v}\rVert_\infty > 0$. Row $i$ of the eigenvalue equation reads $\lambda v_i = a_{ii}v_i + \sum_{j \ne i}a_{ij}v_j$, so

$$
\lvert\lambda - a_{ii}\rvert\,\lvert v_i\rvert = \Bigl\lvert\sum_{j \ne i}a_{ij}v_j\Bigr\rvert \le \sum_{j \ne i}\lvert a_{ij}\rvert\lvert v_j\rvert \le r_i\lvert v_i\rvert
$$

and dividing by $\lvert v_i\rvert$ gives $\lvert\lambda - a_{ii}\rvert \le r_i$.

$\square$

Since $\mathbf{A}'$ has the same eigenvalues, the same holds with column sums. A refinement from the literature, which we do not prove: if the union of $k$ discs is disjoint from the others, it contains exactly $k$ eigenvalues.

**Example 21.16 (The heat matrix).** The $3 \times 3$ matrix $\mathbf{T} = \begin{bmatrix} 2 & -1 & 0 \\ -1 & 2 & -1 \\ 0 & -1 & 2 \end{bmatrix}$ of the grid thread has discs centered at $2$ with radii $1$, $2$, $1$. All lie inside the disc of radius 2 about 2. The matrix is symmetric, so its eigenvalues are real, and they lie in $[0, 4]$. The true eigenvalues are $2 - \sqrt{2}$, $2$, and $2 + \sqrt{2}$.

A matrix is *strictly diagonally dominant* (by rows) when $\lvert a_{ii}\rvert > r_i$ for every $i$. Then no disc contains $0$, so $0$ is not an eigenvalue and the matrix is invertible. If such a matrix is also symmetric with positive diagonal, every disc lies in the open right half plane, so all eigenvalues are positive and the matrix is positive definite (Chapter 17). Strict dominance is also the hypothesis of the convergence theorem for Jacobi and Gauss-Seidel in Section 21.8.

---

## 21.6 The Condition Number, With the SVD Revisited

Chapter 3 showed a system whose solution moves a long way when the right-hand side moves a little. The cause is the matrix, not the algorithm, and a norm measures it.

**Definition 21.17 (Condition number).** For an invertible matrix $\mathbf{A}$ and an induced norm, the *condition number* is $\kappa(\mathbf{A}) = \lVert\mathbf{A}\rVert\,\lVert\mathbf{A}^{-1}\rVert$. Unless stated otherwise we use the 2-norm.

Since $1 = \lVert\mathbf{I}\rVert = \lVert\mathbf{A}\mathbf{A}^{-1}\rVert \le \kappa(\mathbf{A})$, the condition number is at least 1.

**Theorem 21.18 (Relative error in solving $\mathbf{A}\mathbf{x} = \mathbf{b}$).** Let $\mathbf{A}$ be invertible and $\mathbf{b} \ne \mathbf{0}$.

1. If $\mathbf{A}\mathbf{x} = \mathbf{b}$ and $\mathbf{A}(\mathbf{x} + \delta\mathbf{x}) = \mathbf{b} + \delta\mathbf{b}$, then
$$
\frac{\lVert\delta\mathbf{x}\rVert}{\lVert\mathbf{x}\rVert} \le \kappa(\mathbf{A})\,\frac{\lVert\delta\mathbf{b}\rVert}{\lVert\mathbf{b}\rVert}
$$
2. If $\mathbf{A}\mathbf{x} = \mathbf{b}$ and $(\mathbf{A} + \mathbf{E})\hat{\mathbf{x}} = \mathbf{b}$, then
$$
\frac{\lVert\hat{\mathbf{x}} - \mathbf{x}\rVert}{\lVert\hat{\mathbf{x}}\rVert} \le \kappa(\mathbf{A})\,\frac{\lVert\mathbf{E}\rVert}{\lVert\mathbf{A}\rVert}
$$

*Proof.* (1) Subtracting the two equations gives $\mathbf{A}\delta\mathbf{x} = \delta\mathbf{b}$, so $\delta\mathbf{x} = \mathbf{A}^{-1}\delta\mathbf{b}$ and $\lVert\delta\mathbf{x}\rVert \le \lVert\mathbf{A}^{-1}\rVert\lVert\delta\mathbf{b}\rVert$. Also $\lVert\mathbf{b}\rVert = \lVert\mathbf{A}\mathbf{x}\rVert \le \lVert\mathbf{A}\rVert\lVert\mathbf{x}\rVert$, so $1/\lVert\mathbf{x}\rVert \le \lVert\mathbf{A}\rVert/\lVert\mathbf{b}\rVert$. Multiply the two bounds. (2) From $\mathbf{A}\mathbf{x} = \mathbf{b} = \mathbf{A}\hat{\mathbf{x}} + \mathbf{E}\hat{\mathbf{x}}$ we get $\mathbf{x} - \hat{\mathbf{x}} = \mathbf{A}^{-1}\mathbf{E}\hat{\mathbf{x}}$. Hence $\lVert\hat{\mathbf{x}} - \mathbf{x}\rVert \le \lVert\mathbf{A}^{-1}\rVert\lVert\mathbf{E}\rVert\lVert\hat{\mathbf{x}}\rVert$, and we write $\lVert\mathbf{A}^{-1}\rVert\lVert\mathbf{E}\rVert = \kappa(\mathbf{A})\lVert\mathbf{E}\rVert/\lVert\mathbf{A}\rVert$.

$\square$

A rule of thumb follows: if $\kappa(\mathbf{A}) \approx 10^s$ and the data carry relative error $10^{-d}$, expect to lose about $s$ of the $d$ correct digits in the solution. Rounding in double precision acts like a perturbation of relative size $10^{-16}$.

The condition number in the 2-norm is a ratio of singular values, which is how Chapters 7, 11, and 18 used it.

**Theorem 21.19.** If $\mathbf{A}$ is invertible with singular values $\sigma_1 \ge \cdots \ge \sigma_n > 0$, then $\kappa(\mathbf{A}) = \sigma_1/\sigma_n$. The bound in Theorem 21.18 (1) is attained for some $\mathbf{b}$ and $\delta\mathbf{b}$. Moreover $\kappa(\mathbf{A}'\mathbf{A}) = \kappa(\mathbf{A})^2$.

*Proof.* Write $\mathbf{A} = \mathbf{U}\mathbf{D}\mathbf{V}'$ (Chapter 18). Then $\mathbf{A}^{-1} = \mathbf{V}\mathbf{D}^{-1}\mathbf{U}'$, which is a singular value decomposition with singular values $1/\sigma_n \ge \cdots \ge 1/\sigma_1$, so $\lVert\mathbf{A}^{-1}\rVert_2 = 1/\sigma_n$ by Theorem 21.9 and $\kappa = \sigma_1/\sigma_n$. For sharpness, take $\mathbf{b} = \mathbf{u}_1$ and $\delta\mathbf{b} = \varepsilon\mathbf{u}_n$. Since $\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$, we get $\mathbf{x} = \mathbf{v}_1/\sigma_1$ and $\delta\mathbf{x} = \varepsilon\mathbf{v}_n/\sigma_n$, so $\lVert\delta\mathbf{x}\rVert/\lVert\mathbf{x}\rVert = \varepsilon\sigma_1/\sigma_n = \kappa\,\lVert\delta\mathbf{b}\rVert/\lVert\mathbf{b}\rVert$. Finally $\mathbf{A}'\mathbf{A} = \mathbf{V}\mathbf{D}^2\mathbf{V}'$ is a singular value decomposition with singular values $\sigma_i^2$, so $\kappa(\mathbf{A}'\mathbf{A}) = \sigma_1^2/\sigma_n^2$.

$\square$

The worst case needs a perturbation along the weakest direction, so a random perturbation usually does better than the bound. A rotation or reflection has all singular values 1, so $\kappa(\mathbf{Q}) = 1$, which is why orthogonal methods (Chapters 11 and 12) are safe.

**An ill-conditioned regression.** The normal equations of Chapter 10, $\mathbf{X}'\mathbf{X}\boldsymbol{\beta} = \mathbf{X}'\mathbf{y}$, are a square system with matrix $\mathbf{X}'\mathbf{X}$, whose condition number is $\kappa(\mathbf{X})^2$. We simulate $n = 100$ subjects with two nearly identical predictors, $x_2 = x_1 + 0.001z$, true coefficients $(1, 1)'$, and noise with standard deviation $0.1$. (The data are simulated.) We then perturb the right-hand side $\mathbf{X}'\mathbf{y}$ by one part in $10^{8}$, in a random direction and in the worst direction.

```python
rng = np.random.default_rng(3)
n = 100
x1 = rng.normal(size=n)
X = np.column_stack([x1, x1 + 0.001 * rng.normal(size=n)])
y = X @ np.array([1.0, 1.0]) + 0.1 * rng.normal(size=n)
S, b = X.T @ X, X.T @ y
print(np.linalg.cond(X), np.linalg.cond(S), np.linalg.cond(X) ** 2)

def amplification(S, b, db):
    x = np.linalg.solve(S, b)
    dx = np.linalg.solve(S, b + db) - x
    return (np.linalg.norm(dx) / np.linalg.norm(x)) / (
        np.linalg.norm(db) / np.linalg.norm(b))

db = rng.normal(size=2)
db *= 1e-8 * np.linalg.norm(b) / np.linalg.norm(db)
print(amplification(S, b, db))
U, s, Vt = np.linalg.svd(S)
print(amplification(S, U[:, 0], 1e-8 * U[:, 1]), s[0] / s[1])
```

Here $\kappa(\mathbf{X}) \approx 2.2 \times 10^{3}$ and $\kappa(\mathbf{X}'\mathbf{X}) \approx 4.6 \times 10^{6}$, the square. A random perturbation of relative size $10^{-8}$ is amplified by a factor of about $2.2 \times 10^{5}$, so the solution moves by about $0.2$ percent, far below the bound but already a large change for a perturbation of one part in $10^8$. The worst-case perturbation is amplified by exactly the condition number, $\sigma_1/\sigma_2$ of $\mathbf{X}'\mathbf{X}$, as Theorem 21.19 says: a change of about $5$ percent.  

---

## 21.7 Markov Chains and Web Page Ranking

Four web pages link to each other. A crowd of surfers sits on the pages, and each surfer clicks one of the links on the current page, chosen with equal shares. Page 1 links to pages 2 and 3, page 2 to page 3, page 3 to page 1, and page 4 to pages 1 and 3. (The graph is made up.) Let $\mathbf{x}_k$ list the fractions of the crowd on the four pages after $k$ clicks. Page 1 sends half of its crowd to page 2 and half to page 3, so those entries of the first column of the transition matrix are $\tfrac12$:

$$
\mathbf{M} = \begin{bmatrix} 0 & 0 & 1 & \tfrac12 \\ \tfrac12 & 0 & 0 & 0 \\ \tfrac12 & 1 & 0 & \tfrac12 \\ 0 & 0 & 0 & 0 \end{bmatrix}, \qquad \mathbf{x}_{k+1} = \mathbf{M}\mathbf{x}_k
$$

Entry $m_{ij}$ is the fraction of the crowd on page $j$ that moves to page $i$. This is the weather chain of Chapter 15 with four states. We use nothing about the chain except the entries of $\mathbf{M}$.

**Definition 21.20 (Column-stochastic matrix).** A square matrix $\mathbf{M}$ is *column-stochastic* if all its entries are nonnegative and each column sums to 1, that is, $\mathbf{1}'\mathbf{M} = \mathbf{1}'$. A *stationary distribution* of $\mathbf{M}$ is a vector $\boldsymbol{\pi}$ with nonnegative entries summing to 1 and $\mathbf{M}\boldsymbol{\pi} = \boldsymbol{\pi}$.

**Theorem 21.21 (Basic facts).** Let $\mathbf{M}$ be column-stochastic. Then $\mathbf{M}$ maps vectors with nonnegative entries to vectors with nonnegative entries, and preserves the sum of the entries; $\lVert\mathbf{M}\rVert_1 = 1$; and $\rho(\mathbf{M}) = 1$.

*Proof.* Nonnegative entries stay nonnegative, since $\mathbf{M}\mathbf{x}$ combines the entries of $\mathbf{x}$ with nonnegative weights. The sum is preserved because $\mathbf{1}'\mathbf{M}\mathbf{x} = \mathbf{1}'\mathbf{x}$. The largest absolute column sum is 1, so $\lVert\mathbf{M}\rVert_1 = 1$ by Theorem 21.9, and $\rho(\mathbf{M}) \le 1$ by Theorem 21.13. Since $\mathbf{M}'\mathbf{1} = \mathbf{1}$, the number 1 is an eigenvalue of $\mathbf{M}'$, which has the same characteristic polynomial as $\mathbf{M}$, so 1 is an eigenvalue of $\mathbf{M}$.

$\square$

So a stationary distribution is an eigenvector for the eigenvalue $\rho(\mathbf{M}) = 1$, and the question is whether $\mathbf{M}^k\mathbf{x}_0$ approaches it. A nonnegative matrix is *primitive* if some power of it has all entries positive. The following theorem from the literature (the Perron-type theorem for primitive matrices) answers the question: *if $\mathbf{M}$ is column-stochastic and primitive, then 1 is a simple eigenvalue, every other eigenvalue has absolute value below 1, there is exactly one stationary distribution $\boldsymbol{\pi}$, its entries are positive, and $\mathbf{M}^k\mathbf{x}_0 \to \boldsymbol{\pi}$ for every nonnegative $\mathbf{x}_0$ with entries summing to 1.* We prove the convergence and uniqueness when all entries of $\mathbf{M}$ are positive; the general case applies this to a positive power.

**Theorem 21.22 (Positive case).** Let $\mathbf{M}$ be an $n \times n$ column-stochastic matrix with every entry at least $\delta > 0$. Then there is a unique stationary distribution $\boldsymbol{\pi}$, and for every vector $\mathbf{x}_0$ with nonnegative entries summing to 1, $\lVert\mathbf{M}^k\mathbf{x}_0 - \boldsymbol{\pi}\rVert_1 \le 2c^k$ with $c = 1 - n\delta < 1$.

*Proof.* Since each column has $n$ entries at least $\delta$ and sums to 1, $n\delta \le 1$, so $0 \le c < 1$. *Step 1: a contraction.* Let $\mathbf{z}$ be a real vector with $\mathbf{1}'\mathbf{z} = 0$. Split $\mathbf{z} = \mathbf{z}^+ - \mathbf{z}^-$ into the positive and negative parts, both nonnegative. Their sums are equal, and each equals $s = \tfrac12\lVert\mathbf{z}\rVert_1$. Every entry of $\mathbf{M}\mathbf{z}^+$ is at least $\delta s$ (each entry combines the entries of $\mathbf{z}^+$ with weights at least $\delta$). So $\mathbf{u} = \mathbf{M}\mathbf{z}^+ - \delta s\mathbf{1}$ and $\mathbf{w} = \mathbf{M}\mathbf{z}^- - \delta s\mathbf{1}$ are nonnegative, each with entries summing to $s - n\delta s = cs$. Then $\mathbf{M}\mathbf{z} = \mathbf{u} - \mathbf{w}$, so $\lVert\mathbf{M}\mathbf{z}\rVert_1 \le \lVert\mathbf{u}\rVert_1 + \lVert\mathbf{w}\rVert_1 = 2cs = c\lVert\mathbf{z}\rVert_1$. *Step 2: convergence.* Apply Step 1 to $\mathbf{M}\mathbf{x}_0 - \mathbf{x}_0$ (sum zero) repeatedly: $\lVert\mathbf{x}_{k+1} - \mathbf{x}_k\rVert_1 \le c^k\lVert\mathbf{x}_1 - \mathbf{x}_0\rVert_1 \le 2c^k$, so by the triangle inequality the terms of $\mathbf{x}_k = \mathbf{M}^k\mathbf{x}_0$ get arbitrarily close to each other (a *Cauchy sequence*, which in $\mathbb{R}^n$ always converges to a limit $\boldsymbol{\pi}$). The limit has nonnegative entries summing to 1, and $\mathbf{M}\boldsymbol{\pi} = \lim\mathbf{x}_{k+1} = \boldsymbol{\pi}$. *Step 3: uniqueness and rate.* If $\mathbf{y}_0$ is any distribution, $\mathbf{M}^k\mathbf{y}_0 - \boldsymbol{\pi} = \mathbf{M}^k(\mathbf{y}_0 - \boldsymbol{\pi})$ with $\mathbf{1}'(\mathbf{y}_0 - \boldsymbol{\pi}) = 0$, so its 1-norm is at most $c^k\lVert\mathbf{y}_0 - \boldsymbol{\pi}\rVert_1 \le 2c^k$. A second stationary distribution would be constant under $\mathbf{M}^k$ and hence equal to $\boldsymbol{\pi}$.

$\square$

**Example 21.23 (The four pages).** Our $\mathbf{M}$ is not positive: row 4 is zero, because nobody links to page 4. Yet the iteration settles, and we can solve for $\boldsymbol{\pi}$ by hand. With $\pi_4 = 0$ the equations $\mathbf{M}\boldsymbol{\pi} = \boldsymbol{\pi}$ read $\pi_1 = \pi_3$, $\pi_2 = \tfrac12\pi_1$, and $\pi_3 = \tfrac12\pi_1 + \pi_2$. Taking $\pi_1 = 1$ gives $(1, \tfrac12, 1, 0)$, and dividing by the sum $2.5$ gives $\boldsymbol{\pi} = (0.4, 0.2, 0.4, 0)'$. Pages 1 and 3 each hold $40\%$ of the crowd, and page 4 holds none.

A page that nobody links to gets rank 0, which is a poor ranking. The fix is to let each surfer, with a small chance $1 - \alpha$, jump to a page chosen uniformly instead of following a link. The new matrix is $\mathbf{G}_\alpha = \alpha\mathbf{M} + \tfrac{1-\alpha}{n}\mathbf{1}\mathbf{1}'$ (with $\alpha = 0.85$ a common choice). It is column-stochastic, and every entry is at least $(1-\alpha)/n$. The *PageRank* of the pages is its stationary distribution, found by the iteration with a clear rate.

**Theorem 21.24 (Damped PageRank).** Let $\mathbf{M}$ be column-stochastic and $0 < \alpha < 1$. Then $\mathbf{G}_\alpha$ has a unique stationary distribution $\boldsymbol{\pi}$, it solves the linear system $(\mathbf{I} - \alpha\mathbf{M})\boldsymbol{\pi} = \tfrac{1-\alpha}{n}\mathbf{1}$, and the power iteration $\mathbf{x}_{k+1} = \mathbf{G}_\alpha\mathbf{x}_k$ from any distribution satisfies $\lVert\mathbf{x}_k - \boldsymbol{\pi}\rVert_1 \le 2\alpha^k$.

*Proof.* Existence and uniqueness follow from Theorem 21.22, since $\mathbf{G}_\alpha$ is positive. Because $\mathbf{1}'\boldsymbol{\pi} = 1$, the equation $\boldsymbol{\pi} = \alpha\mathbf{M}\boldsymbol{\pi} + \tfrac{1-\alpha}{n}\mathbf{1}(\mathbf{1}'\boldsymbol{\pi})$ is the stated linear system. For the rate, $\mathbf{e}_k = \mathbf{x}_k - \boldsymbol{\pi}$ has $\mathbf{1}'\mathbf{e}_k = 0$, so $\mathbf{G}_\alpha\mathbf{e}_k = \alpha\mathbf{M}\mathbf{e}_k$, and $\lVert\mathbf{e}_{k+1}\rVert_1 \le \alpha\lVert\mathbf{M}\rVert_1\lVert\mathbf{e}_k\rVert_1 = \alpha\lVert\mathbf{e}_k\rVert_1$. Hence $\lVert\mathbf{e}_k\rVert_1 \le \alpha^k\lVert\mathbf{e}_0\rVert_1 \le 2\alpha^k$.

$\square$

This bound holds for any column-stochastic $\mathbf{M}$, including one with zero rows. (A page with no outgoing links would give a zero column; the usual repair replaces that column by $\tfrac1n\mathbf{1}$. Our graph has none.)

```python
M = np.array([[0, 0, 1, .5], [.5, 0, 0, 0], [.5, 1, 0, .5], [0, 0, 0, 0]])
print(M.sum(axis=0))
ev = np.linalg.eigvals(M)
print(np.round(ev, 3), np.round(np.abs(ev), 3))
x = np.full(4, 0.25)
for k in range(1, 21):
    x = M @ x
    if k in (1, 2, 5, 10, 20):
        print(k, x)

alpha = 0.85
G = alpha * M + (1 - alpha) / 4 * np.ones((4, 4))
pi = np.linalg.solve(np.eye(4) - alpha * M, (1 - alpha) / 4 * np.ones(4))
x = np.full(4, 0.25)
for k in range(1, 200):
    x = G @ x
    if np.abs(x - pi).sum() < 1e-10:
        break
print(pi, k, 2 * alpha ** k)
```

The undamped iteration passes through $(0.375, 0.125, 0.5, 0)'$ at step 1 and reaches $(0.4, 0.2, 0.4, 0)'$ to three digits by step 20. The eigenvalues of $\mathbf{M}$ are $1$, $-0.5 \pm 0.5i$, and $0$; the complex pair has absolute value $0.707$, which sets the pace. With damping, the stationary distribution is about $(0.380, 0.199, 0.384, 0.038)'$: page 4 now has a small rank, page 3 edges ahead of page 1, and the iteration reaches the tolerance $10^{-10}$ at step $k = 44$, earlier than the guarantee $2\alpha^k \le 10^{-10}$ requires (about 146 steps) because the actual rate is the second eigenvalue, $0.601$.

---

## 21.8 Iterative Methods for Linear Systems: Jacobi, Gauss-Seidel, SOR, and Conjugate Gradients

The heat system of Chapters 3 and 4 is $\mathbf{T}\mathbf{u} = h^2\mathbf{f}$, where $\mathbf{T}$ is $n \times n$ tridiagonal with $2$ on the diagonal and $-1$ beside it ($\mathbf{T}_n$ in Chapters 3 and 20), $h = 1/(n+1)$, and the source is the constant $f = 16$. We write $\mathbf{A}\mathbf{x} = \mathbf{b}$ for a general system. Each step below touches only the nonzero entries of $\mathbf{A}$.

### 21.8.1 Splittings

Split $\mathbf{A} = \mathbf{D} + \mathbf{L} + \mathbf{U}$, where $\mathbf{D}$ holds the diagonal, $\mathbf{L}$ the entries below it, and $\mathbf{U}$ the entries above it. (In this section $\mathbf{L}$ and $\mathbf{U}$ are these parts of $\mathbf{A}$ and not the factors of Chapter 4.) Assume every $a_{ii} \ne 0$. Writing $\mathbf{A}\mathbf{x} = \mathbf{b}$ as $\mathbf{D}\mathbf{x} = \mathbf{b} - (\mathbf{L} + \mathbf{U})\mathbf{x}$ suggests solving for the diagonal part using the current guess on the right.

- **Jacobi:** $\mathbf{D}\mathbf{x}_{k+1} = \mathbf{b} - (\mathbf{L} + \mathbf{U})\mathbf{x}_k$. Each new entry uses only old entries, so all can be computed at once.
- **Gauss-Seidel:** $(\mathbf{D} + \mathbf{L})\mathbf{x}_{k+1} = \mathbf{b} - \mathbf{U}\mathbf{x}_k$. Sweeping $i = 1, \dots, n$, entry $i$ uses the entries $1, \dots, i-1$ already updated in this sweep.
- **SOR** (successive over-relaxation) with a parameter $\omega$: $(\mathbf{D} + \omega\mathbf{L})\mathbf{x}_{k+1} = \omega\mathbf{b} + \bigl((1-\omega)\mathbf{D} - \omega\mathbf{U}\bigr)\mathbf{x}_k$. Entry $i$ takes $(1-\omega)$ times its old value plus $\omega$ times the Gauss-Seidel update: $\omega = 1$ is Gauss-Seidel, and $\omega > 1$ extrapolates past it to speed up slow, monotonic sweeps.

Each has the form $\mathbf{x}_{k+1} = \mathbf{G}\mathbf{x}_k + \mathbf{c}$ with $\mathbf{G}_{\text{J}} = -\mathbf{D}^{-1}(\mathbf{L} + \mathbf{U})$, $\mathbf{G}_{\text{GS}} = -(\mathbf{D} + \mathbf{L})^{-1}\mathbf{U}$, and $\mathbf{G}_\omega = (\mathbf{D} + \omega\mathbf{L})^{-1}\bigl((1-\omega)\mathbf{D} - \omega\mathbf{U}\bigr)$, and the exact solution is a fixed point. By Section 21.1 and Theorem 21.14, *the method converges from every start if and only if $\rho(\mathbf{G}) < 1$*, and the error shrinks like $\rho(\mathbf{G})^k$ in the long run. The number of steps for a drop of the error by a factor $10^{-8}$ is about $\ln(10^{-8})/\ln\rho(\mathbf{G})$.

**Theorem 21.25 (Diagonal dominance).** If $\mathbf{A}$ is strictly diagonally dominant by rows, then Jacobi and Gauss-Seidel converge for every starting vector.

*Proof.* *Jacobi.* The entries of $\mathbf{G}_{\text{J}}$ are $-a_{ij}/a_{ii}$ for $j \ne i$ and $0$ on the diagonal, so its absolute row sums are $r_i/\lvert a_{ii}\rvert < 1$. Hence $\rho(\mathbf{G}_{\text{J}}) \le \lVert\mathbf{G}_{\text{J}}\rVert_\infty < 1$ by Theorem 21.13. *Gauss-Seidel.* Let $\mathbf{G}_{\text{GS}}\mathbf{v} = \lambda\mathbf{v}$, that is, $-\mathbf{U}\mathbf{v} = \lambda(\mathbf{D} + \mathbf{L})\mathbf{v}$, and choose $i$ with $\lvert v_i\rvert = \lVert\mathbf{v}\rVert_\infty = 1$ after scaling. Row $i$ reads $-\sum_{j>i}a_{ij}v_j = \lambda\bigl(a_{ii}v_i + \sum_{j<i}a_{ij}v_j\bigr)$, so, using $\lvert v_j\rvert \le 1$,

$$
\lvert\lambda\rvert\lvert a_{ii}\rvert \le \sum_{j>i}\lvert a_{ij}\rvert + \lvert\lambda\rvert\sum_{j<i}\lvert a_{ij}\rvert
\quad\Longrightarrow\quad
\lvert\lambda\rvert \le \frac{\sum_{j>i}\lvert a_{ij}\rvert}{\lvert a_{ii}\rvert - \sum_{j<i}\lvert a_{ij}\rvert} < 1
$$

where the denominator is positive and exceeds the numerator by strict dominance. So $\rho(\mathbf{G}_{\text{GS}}) < 1$.

$\square$

The heat matrix is only weakly dominant (its interior rows have $2 = 1 + 1$), so this theorem does not cover it. For symmetric positive definite matrices, which $\mathbf{T}$ is, Gauss-Seidel converges, and SOR converges for $0 < \omega < 2$; we take these from the literature. The range cannot be widened.

**Theorem 21.26 (Range of $\omega$).** $\rho(\mathbf{G}_\omega) \ge \lvert\omega - 1\rvert$, so SOR can converge only if $0 < \omega < 2$.

*Proof.* The matrix $\mathbf{D} + \omega\mathbf{L}$ is lower triangular with determinant $\prod_i a_{ii}$, and $(1-\omega)\mathbf{D} - \omega\mathbf{U}$ is upper triangular with determinant $(1-\omega)^n\prod_i a_{ii}$. So $\det\mathbf{G}_\omega = (1-\omega)^n$. The determinant is the product of the eigenvalues (Chapter 15), so $\lvert 1 - \omega\rvert^n \le \rho(\mathbf{G}_\omega)^n$.

$\square$

For $\mathbf{T}$ the eigenvalues are known in closed form: $\lambda_j = 2 - 2\cos\frac{j\pi}{n+1}$ with eigenvector entries $\sin\frac{ij\pi}{n+1}$ (Exercise 21.16). Since $\mathbf{D} = 2\mathbf{I}$, $\mathbf{G}_{\text{J}} = \mathbf{I} - \tfrac12\mathbf{T}$ has eigenvalues $\cos\frac{j\pi}{n+1}$, so $\rho(\mathbf{G}_{\text{J}}) = \cos\frac{\pi}{n+1}$. Two more facts for this matrix, taken from the literature and checked in the code: $\rho(\mathbf{G}_{\text{GS}}) = \rho(\mathbf{G}_{\text{J}})^2$, so Gauss-Seidel needs about half as many steps as Jacobi, and the best SOR parameter is $\omega^\ast = 2/(1 + \sin\frac{\pi}{n+1})$, with $\rho(\mathbf{G}_{\omega^\ast}) = \omega^\ast - 1$. For $n = 50$ these give $\rho \approx 0.9981$ (Jacobi), $0.9962$ (Gauss-Seidel), and $0.884$ (SOR). The first two are very close to 1, because $\cos\frac{\pi}{n+1} \approx 1 - \frac{\pi^2}{2n^2}$: the steps needed grow like $n^2$.

### 21.8.2 Conjugate Gradients

When $\mathbf{A}$ is symmetric positive definite, solving $\mathbf{A}\mathbf{x} = \mathbf{b}$ is minimizing the bowl $f(\mathbf{x}) = \tfrac12\mathbf{x}'\mathbf{A}\mathbf{x} - \mathbf{b}'\mathbf{x}$ (Chapter 17), whose gradient is $-\mathbf{r}$ with $\mathbf{r} = \mathbf{b} - \mathbf{A}\mathbf{x}$ the residual. Along a direction $\mathbf{p}$, $f(\mathbf{x} + a\mathbf{p})$ is a parabola in $a$ with derivative $a\,\mathbf{p}'\mathbf{A}\mathbf{p} - \mathbf{p}'\mathbf{r}$, so the best step is $a = \mathbf{p}'\mathbf{r}/\mathbf{p}'\mathbf{A}\mathbf{p}$. Steepest descent takes $\mathbf{p} = \mathbf{r}$ and zigzags across a long thin bowl. Conjugate gradients chooses directions that are $\mathbf{A}$-orthogonal, $\mathbf{p}_i'\mathbf{A}\mathbf{p}_j = 0$ for $i \ne j$ (under the change of variables $\tilde{\mathbf{x}} = \mathbf{A}^{1/2}\mathbf{x}$ that turns the elliptical bowl into a sphere, these are ordinary orthogonal axes, so minimizing along each new direction leaves earlier directions minimized). Starting from $\mathbf{x}_0 = \mathbf{0}$, $\mathbf{r}_0 = \mathbf{p}_0 = \mathbf{b}$, it repeats

$$
a_k = \frac{\mathbf{r}_k'\mathbf{r}_k}{\mathbf{p}_k'\mathbf{A}\mathbf{p}_k}, \quad
\mathbf{x}_{k+1} = \mathbf{x}_k + a_k\mathbf{p}_k, \quad
\mathbf{r}_{k+1} = \mathbf{r}_k - a_k\mathbf{A}\mathbf{p}_k, \quad
\mathbf{p}_{k+1} = \mathbf{r}_{k+1} + \frac{\mathbf{r}_{k+1}'\mathbf{r}_{k+1}}{\mathbf{r}_k'\mathbf{r}_k}\mathbf{p}_k
$$

(the formula for $a_k$ equals $\mathbf{p}_k'\mathbf{r}_k/\mathbf{p}_k'\mathbf{A}\mathbf{p}_k$ because $\mathbf{p}_k'\mathbf{r}_k = \mathbf{r}_k'\mathbf{r}_k$). Each step costs one multiplication by $\mathbf{A}$. We state the main facts without proof; they follow by induction on $k$ from the recurrences.

**Theorem 21.27 (Conjugate gradients, stated).** In exact arithmetic the residuals are mutually orthogonal, $\mathbf{r}_i'\mathbf{r}_j = 0$ for $i \ne j$, and the directions are $\mathbf{A}$-orthogonal. So $\mathbf{r}_k = \mathbf{0}$ for some $k \le n$ (at most $n$ nonzero orthogonal vectors exist in $\mathbb{R}^n$), and the method finds the exact solution in at most $n$ steps. Moreover the error $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}$ satisfies $\sqrt{\mathbf{e}_k'\mathbf{A}\mathbf{e}_k} \le 2\Bigl(\dfrac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\Bigr)^k\sqrt{\mathbf{e}_0'\mathbf{A}\mathbf{e}_0}$ with $\kappa = \kappa(\mathbf{A})$.

The rate depends on $\sqrt{\kappa}$, not on $\kappa$, which is why CG beats the splitting methods on ill-conditioned systems. In floating point the orthogonality is lost slowly, so CG is used as a method that converges well before step $n$.

### 21.8.3 The Four Methods on the Heat System

We take $n = 50$ and $\mathbf{b} = 16h^2\mathbf{1}$, start from $\mathbf{x}_0 = \mathbf{0}$, and stop when the relative residual $\lVert\mathbf{b} - \mathbf{A}\mathbf{x}\rVert_2/\lVert\mathbf{b}\rVert_2$ falls below $10^{-8}$. The routines below are written from scratch with loops.

```python
def rel_res(A, b, x):
    return np.linalg.norm(b - A @ x) / np.linalg.norm(b)

def jacobi(A, b, tol=1e-8, maxit=50000):
    d = np.diag(A)
    x, hist = np.zeros(len(b)), [1.0]
    for k in range(1, maxit + 1):
        x = (b - A @ x + d * x) / d
        hist.append(rel_res(A, b, x))
        if hist[-1] < tol:
            break
    return x, k, hist

def sor(A, b, omega=1.0, tol=1e-8, maxit=50000):
    n = len(b)
    x, hist = np.zeros(n), [1.0]
    for k in range(1, maxit + 1):
        for i in range(n):
            s = A[i, :i] @ x[:i] + A[i, i + 1:] @ x[i + 1:]
            x[i] = (1 - omega) * x[i] + omega * (b[i] - s) / A[i, i]
        hist.append(rel_res(A, b, x))
        if hist[-1] < tol:
            break
    return x, k, hist

def cg(A, b, tol=1e-8):
    x, r = np.zeros(len(b)), b.copy()
    p, rr = r.copy(), r @ r
    hist, resids = [1.0], [r.copy()]
    for k in range(1, len(b) + 1):
        Ap = A @ p
        a = rr / (p @ Ap)
        x = x + a * p
        r = r - a * Ap
        rr_new = r @ r
        hist.append(np.sqrt(rr_new) / np.linalg.norm(b))
        resids.append(r.copy())
        if hist[-1] < tol:
            break
        p = r + (rr_new / rr) * p
        rr = rr_new
    return x, k, hist, resids

n = 50
h = 1 / (n + 1)
T = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
b = 16 * h**2 * np.ones(n)
x_ref = np.linalg.solve(T, b)

theta = np.pi / (n + 1)
lam = 2 - 2 * np.cos(np.arange(1, n + 1) * theta)
print(np.allclose(np.sort(np.linalg.eigvalsh(T)), lam))
w_opt = 2 / (1 + np.sin(theta))
Dm, Lm, Um = np.diag(np.diag(T)), np.tril(T, -1), np.triu(T, 1)
G_j = -np.linalg.solve(Dm, Lm + Um)
G_gs = -np.linalg.solve(Dm + Lm, Um)
G_w = np.linalg.solve(Dm + w_opt * Lm, (1 - w_opt) * Dm - w_opt * Um)
rad = [np.abs(np.linalg.eigvals(G)).max() for G in (G_j, G_gs, G_w)]
print(np.round(rad, 5), np.cos(theta), np.cos(theta)**2, w_opt - 1)

x_j, k_j, h_j = jacobi(T, b)
x_gs, k_gs, h_gs = sor(T, b, 1.0)
x_sor, k_sor, h_sor = sor(T, b, w_opt)
x_cg, k_cg, h_cg, R = cg(T, b)
print(k_j, k_gs, k_sor, k_cg)
print([np.linalg.norm(z - x_ref) for z in (x_j, x_gs, x_sor, x_cg)])
Rm = np.array(R[:10])
Rm = Rm / np.linalg.norm(Rm, axis=1, keepdims=True)
print(np.abs(Rm @ Rm.T - np.eye(10)).max())
print(np.linalg.cond(T))
```

Theory and experiment agree. The computed spectral radii are $0.99810$, $0.99621$, and $0.88402$, matching $\cos\frac{\pi}{51}$, its square, and $\omega^\ast - 1$ with $\omega^\ast = 1.884$. The step counts are $9653$ (Jacobi), $4828$ (Gauss-Seidel, half), $189$ (SOR), and $25$ (conjugate gradients). The predicted counts $\ln(10^{-8})/\ln\rho$ are about $9700$, $4900$, and $150$; the SOR count is higher than predicted because the transient of Example 21.1 adds steps when $\rho$ is small. The 2-norm errors are $1.1 \times 10^{-7}$, $1.1 \times 10^{-7}$, $3.1 \times 10^{-8}$, and $5.7 \times 10^{-14}$ (CG has finished, the others have only reached the tolerance). The normalized CG residuals are orthogonal to about $10^{-15}$ over the first ten steps, as Theorem 21.27 says, and the condition number of $\mathbf{T}$ is about $1053$.

CG stops in 25 steps rather than 50 because of the constant source: $\mathbf{b}$ is a combination of the 25 eigenvectors of odd index only (the others are antisymmetric about the midpoint, hence orthogonal to $\mathbf{1}$), and CG needs about one step per eigenvalue involved. A random right-hand side takes all 50 (Exercise 21.C2).

---

## 21.9 Python Lab: PageRank by Power Iteration, and Comparing Four Solvers on One System

The lab draws the two figures, varies the PageRank damping, and runs CG on a sparse system with 2000 unknowns. The first block draws Figure 21.1.

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

t = np.linspace(0, 2 * np.pi, 400)
c, s_ = np.cos(t), np.sin(t)
fig, ax = plt.subplots(figsize=(4.2, 4.2))
ax.plot(c, s_, color="tab:blue", label="2-norm")
ax.plot([1, 0, -1, 0, 1], [0, 1, 0, -1, 0], color="tab:orange",
        label="1-norm")
ax.plot([1, 1, -1, -1, 1], [1, -1, -1, 1, 1], color="gray",
        label="$\\infty$-norm")
ax.plot([1 / np.sqrt(2)], [1 / np.sqrt(2)], "ko", ms=4)
ax.set_aspect("equal")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
fig.tight_layout()
fig.savefig("figures/ch21/fig_21_1_unit_balls.png", dpi=150,
            bbox_inches="tight")
plt.close(fig)
```

The second block draws the residual histories of the four solvers, which were stored by the routines of Section 21.8.3, on a logarithmic horizontal axis because the counts differ by a factor of 400.

```python
fig, ax = plt.subplots(figsize=(6.2, 4.0))
for hist, name, col in [(h_j, "Jacobi", "gray"),
                        (h_gs, "Gauss-Seidel", "tab:orange"),
                        (h_sor, "SOR", "tab:green"),
                        (h_cg, "CG", "tab:blue")]:
    ax.semilogy(np.arange(len(hist)), hist, color=col, label=name)
ax.set_xscale("symlog", linthresh=10)
ax.set_xlabel("iteration")
ax.set_ylabel("relative residual")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("figures/ch21/fig_21_2_solvers.png", dpi=150)
plt.close(fig)
```

![Figure 21.2. Relative residual against iteration for the four solvers on the heat system with $n = 50$ (horizontal axis on a log-like scale). Jacobi and Gauss-Seidel barely move for hundreds of steps and end near 5000 and 10000 steps, SOR ends near 200, and conjugate gradients drops sharply at step 25. The residuals of SOR and CG first rise above 1 before they fall.](../figures/ch21/fig_21_2_solvers.png)

The next block tests how the damping $\alpha$ changes the number of power-iteration steps on the four-page graph (Theorem 21.24 predicts a rate $\alpha$).

```python
for alpha in (0.5, 0.85, 0.99):
    G = alpha * M + (1 - alpha) / 4 * np.ones((4, 4))
    pi = np.linalg.solve(np.eye(4) - alpha * M,
                         (1 - alpha) / 4 * np.ones(4))
    x = np.full(4, 0.25)
    for k in range(1, 5000):
        x = G @ x
        if np.abs(x - pi).sum() < 1e-10:
            break
    lam2 = np.sort(np.abs(np.linalg.eigvals(G)))[-2]
    print(alpha, k, np.round(pi, 3), round(lam2, 3))
```

A smaller $\alpha$ converges in fewer steps (21, 44, and 62 steps for $\alpha = 0.5, 0.85, 0.99$) but ranks every page closer to equal, because the random jump counts for more. The second-largest eigenvalue modulus of $\mathbf{G}_\alpha$ is $0.707\,\alpha$ here, below the bound $\alpha$.

Finally a system too large to want a dense matrix. We announce one use of `scipy.sparse`: it stores the tridiagonal matrix with $n = 2000$ in three diagonals, and `spsolve` gives a reference solution. Our CG routine runs unchanged, because it only multiplies by the matrix.

```python
import scipy.sparse as sps
from scipy.sparse.linalg import spsolve

N = 2000
hN = 1 / (N + 1)
Ts = sps.diags([-np.ones(N - 1), 2 * np.ones(N), -np.ones(N - 1)],
               [-1, 0, 1], format="csr")
bN = 16 * hN**2 * np.ones(N)
xN, kN, hN_hist, _ = cg(Ts, bN)
xs = spsolve(Ts.tocsc(), bN)
print(kN, np.linalg.norm(xN - xs) / np.linalg.norm(xs))
```

With $n = 2000$ the condition number is about $1.6 \times 10^{6}$, and CG stops after 1000 steps, half of $n$ for the same reason as before, with a relative error of about $2 \times 10^{-12}$ against `spsolve`. Each step costs one sparse product with about 6000 stored entries.

---

## Exercises

### Math Exercises

#### Warm-Up

**21.1.** For $\mathbf{x} = (2, -1, -2, 4)'$ compute $\lVert\mathbf{x}\rVert_1$, $\lVert\mathbf{x}\rVert_2$, and $\lVert\mathbf{x}\rVert_\infty$, and check each inequality of Theorem 21.5.

**21.2.** For $\mathbf{C} = \begin{bmatrix} 1 & -3 & 2 \\ 0 & 4 & -1 \\ 2 & 1 & 1 \end{bmatrix}$ find $\lVert\mathbf{C}\rVert_1$, $\lVert\mathbf{C}\rVert_\infty$, and $\lVert\mathbf{C}\rVert_F$.

**21.3.** For $\mathbf{A} = \begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix}$ find $\lVert\mathbf{A}\rVert_1$, $\lVert\mathbf{A}\rVert_\infty$, the singular values, $\lVert\mathbf{A}\rVert_2$, and $\kappa(\mathbf{A})$ in the 2-norm.

**21.4.** Use Gerschgorin's theorem for $\mathbf{A} = \begin{bmatrix} 4 & 1 & 0 \\ 1 & 5 & 2 \\ 0 & 2 & 6 \end{bmatrix}$ to find an interval containing all eigenvalues, and conclude that $\mathbf{A}$ is positive definite.

**21.5.** The matrix $\mathbf{M} = \begin{bmatrix} 0.5 & 0.2 & 0.3 \\ 0.3 & 0.6 & 0.3 \\ 0.2 & 0.2 & 0.4 \end{bmatrix}$ is column-stochastic and positive. Find its stationary distribution by solving $(\mathbf{M} - \mathbf{I})\boldsymbol{\pi} = \mathbf{0}$ with $\mathbf{1}'\boldsymbol{\pi} = 1$, and give the contraction factor $c$ of Theorem 21.22.

#### Core

**21.6.** Prove that $\lVert\cdot\rVert_\infty$ satisfies the three axioms of a norm, and prove that $\lVert\mathbf{x}\rVert_\infty \le \lVert\mathbf{x}\rVert_2 \le \sqrt{n}\,\lVert\mathbf{x}\rVert_\infty$ with equality cases for both.

**21.7.** Let $\mathbf{A} = \begin{bmatrix} 4 & 1 \\ 2 & 5 \end{bmatrix}$. Write down the Jacobi and Gauss-Seidel iteration matrices, find their spectral radii, and compare with $\lVert\mathbf{G}_{\text{J}}\rVert_\infty$. Then show that for $\mathbf{F} = \begin{bmatrix} 1 & 2 \\ 3 & 1 \end{bmatrix}$ the Jacobi iteration diverges, while exchanging the two rows gives a matrix for which both methods converge.

**21.8.** Prove that $\lVert\mathbf{A}\rVert_\infty = \max_i\sum_j\lvert a_{ij}\rvert$. Hint: for the upper bound bound each entry of $\mathbf{A}\mathbf{x}$; for equality choose $\mathbf{x}$ with entries $\pm1$ matching the signs of the best row.

**21.9.** Show that for any matrix $\lVert\mathbf{A}\rVert_2 = \lVert\mathbf{A}'\rVert_2$, that $\lVert\mathbf{Q}\mathbf{A}\rVert_2 = \lVert\mathbf{A}\rVert_2$ for orthogonal $\mathbf{Q}$, and that $\lVert\mathbf{A}\rVert_2^2 \le \lVert\mathbf{A}\rVert_1\lVert\mathbf{A}\rVert_\infty$ (hint: $\lVert\mathbf{A}\rVert_2^2 = \rho(\mathbf{A}'\mathbf{A})$ and Theorem 21.13).

**21.10.** Prove that $\lVert\mathbf{A}\rVert_F^2 = \sigma_1^2 + \cdots + \sigma_r^2$, and that $\lVert\mathbf{A}\mathbf{B}\rVert_F \le \lVert\mathbf{A}\rVert_F\lVert\mathbf{B}\rVert_F$ (hint: the entries of $\mathbf{A}\mathbf{B}$ are dot products of rows of $\mathbf{A}$ with columns of $\mathbf{B}$, then Cauchy-Schwarz).

**21.11.** (Neumann series) Let $\lVert\cdot\rVert$ be an induced norm with $\lVert\mathbf{A}\rVert < 1$. Show that $\mathbf{I} - \mathbf{A}$ is invertible, that $(\mathbf{I} - \mathbf{A})^{-1} = \sum_{k \ge 0}\mathbf{A}^k$, and that $\lVert(\mathbf{I} - \mathbf{A})^{-1}\rVert \le 1/(1 - \lVert\mathbf{A}\rVert)$. (Hint: $(\mathbf{I} - \mathbf{A})\sum_{k=0}^{K}\mathbf{A}^k = \mathbf{I} - \mathbf{A}^{K+1}$.)

**21.12.** Show that $\kappa(c\mathbf{A}) = \kappa(\mathbf{A})$ for $c \ne 0$, that $\kappa(\mathbf{A}\mathbf{B}) \le \kappa(\mathbf{A})\kappa(\mathbf{B})$, and that an orthogonal matrix has $\kappa_2 = 1$. Explain why the first fact shows that $\kappa$ is not measured by the size of the determinant: compute $\det(10^{-3}\mathbf{I}_{10})$ and $\kappa(10^{-3}\mathbf{I}_{10})$.

**21.13.** Let $\mathbf{M} = \begin{bmatrix} 1 - a & b \\ a & 1 - b \end{bmatrix}$ with $0 < a, b < 1$. Show that its eigenvalues are $1$ and $1 - a - b$, that $\boldsymbol{\pi} = (b, a)'/(a + b)$ is stationary, and that $\mathbf{M}^k\mathbf{x}_0 - \boldsymbol{\pi}$ is multiplied by $1 - a - b$ at each step, for any start with entries summing to 1.

**21.14.** Let $\mathbf{M}$ be a positive column-stochastic matrix with entries at least $\delta$. Show that if $\mathbf{M}\mathbf{v} = \lambda\mathbf{v}$ with a real vector $\mathbf{v} \ne \mathbf{0}$ and a real $\lambda \ne 1$, then $\mathbf{1}'\mathbf{v} = 0$ and $\lvert\lambda\rvert \le 1 - n\delta$.

#### Stretch

**21.15.** Verify that the PageRank matrix $\mathbf{G}_\alpha$ is column-stochastic with every entry at least $(1-\alpha)/n$, and that $(\mathbf{I} - \alpha\mathbf{M})$ is invertible with $\lVert\alpha\mathbf{M}\rVert_1 = \alpha < 1$. Deduce that $\boldsymbol{\pi} = \tfrac{1-\alpha}{n}\sum_{k\ge0}\alpha^k\mathbf{M}^k\mathbf{1}$, and say in words what this series counts for the surfers.

**21.16.** (Eigenvalues of the heat matrix) Let $\theta = \pi/(n+1)$ and $\mathbf{v}_j$ the vector with entries $\sin(ij\theta)$, $i = 1, \dots, n$. Show with $\sin(a - b) + \sin(a + b) = 2\sin a\cos b$ that $\mathbf{T}\mathbf{v}_j = (2 - 2\cos j\theta)\mathbf{v}_j$. Deduce that $\rho(\mathbf{G}_{\text{J}}) = \cos\theta$ and $\kappa_2(\mathbf{T}) = (1 + \cos\theta)/(1 - \cos\theta)$, and evaluate it for $n = 50$.

**21.17.** (Three centers) For $\mathbf{y} = (1, 2, 4, 9, 11)'$ find the $c$ that minimizes $\sum_i\lvert y_i - c\rvert$ (the median, with an argument: the function is piecewise linear and its slope is the number of $y_i$ below $c$ minus the number above), and the $c$ that minimizes $\max_i\lvert y_i - c\rvert$ (the midrange, with an argument). Compare with the mean.

**21.18.** (Powers of a defective matrix) Let $\mathbf{A} = \begin{bmatrix} \lambda & a \\ 0 & \lambda \end{bmatrix}$ with $0 < \lambda < 1$ and $a > 0$. Prove by induction that $\mathbf{A}^k = \begin{bmatrix} \lambda^k & ak\lambda^{k-1} \\ 0 & \lambda^k \end{bmatrix}$, show directly that $\mathbf{A}^k \to \mathbf{O}$ (use $k\lambda^{k-1} \to 0$, for instance from the ratio test), and find the $k$ near which $k\lambda^{k-1}$ is largest. For $\lambda = 0.9$ compare with Example 21.1.

### Coding Exercises

**21.C1.** (Checking the theorems) With seed 11, draw 500 random $6 \times 6$ matrices with `rng.normal`. For each, verify numerically (a) Theorem 21.9 for the three induced norms against `np.linalg.norm`, (b) $\rho(\mathbf{A}) \le$ each norm, (c) that every eigenvalue lies in a Gerschgorin disc, and (d) that $\kappa_2(\mathbf{A}'\mathbf{A}) = \kappa_2(\mathbf{A})^2$ to relative accuracy $10^{-6}$. Print how often each check passes (it should be all 500).

**21.C2.** (Scaling with the grid) For $n = 10, 20, 40, 80$ solve the heat system with $\mathbf{b} = 16h^2\mathbf{1}$ by Jacobi, Gauss-Seidel, SOR with $\omega^\ast$, and CG, using the routines of Section 21.8.3, and print a table of step counts. Fit how each count grows when $n$ doubles. Repeat CG with a random right-hand side (seed 2) and compare the counts.

**21.C3.** (A random web) With seed 4, build a random link graph on 30 pages: each ordered pair $(i, j)$ with $i \ne j$ is a link from $j$ to $i$ with probability $0.1$; give any page with no outgoing links links to every page. Build the column-stochastic $\mathbf{M}$, compute the PageRank for $\alpha = 0.85$ by power iteration and by the linear system, print the five top pages, and show that the observed number of steps to reach $10^{-10}$ in the 1-norm is at most the bound from Theorem 21.24.

---

## What Comes Next

This chapter measured vectors and matrices, proved that $\mathbf{A}^k \to \mathbf{O}$ exactly when $\rho(\mathbf{A}) < 1$, bounded the error of a solve by the condition number, and used these tools for Markov chains and four iterative solvers. Chapter 22 steps back from columns of numbers to general vector spaces, where polynomials and functions are vectors, inner products and norms are defined by axioms, and the four fundamental subspaces reappear for linear transformations. Chapter 23 puts the pieces together in statistics, with the covariance matrix, the least squares estimator, and whitening.
