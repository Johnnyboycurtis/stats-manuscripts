# Solutions to Chapter 22

Worked solutions to the exercises of Chapter 22, in the same order as the exercises. Try each exercise before you read its solution.

## Math Exercises

### Warm-Up

**22.1.** (a) The set $\{p \in \mathcal{P}_3 : p(1) = 0\}$ contains $0$, and if $p(1) = q(1) = 0$ then $(cp + dq)(1) = 0$. So it is a subspace. The one condition $p(1) = 0$ removes one dimension from $\dim(\mathcal{P}_3) = 4$: the polynomials $t - 1$, $t^2 - 1$, $t^3 - 1$ are independent (different top degrees) and every $p$ with $p(1) = 0$ is $p = p_1(t - 1) + p_2(t^2 - 1) + p_3(t^3 - 1)$ with $p = \sum p_jt^j$, since the constant terms add up to $-p_1 - p_2 - p_3 = p_0$. So the dimension is 3. (b) Not a subspace: the zero polynomial has $p(0) = 0 \ne 1$. (c) A subspace: a sum or multiple of symmetric matrices is symmetric. A basis is $\begin{bmatrix}1&0\\0&0\end{bmatrix}$, $\begin{bmatrix}0&0\\0&1\end{bmatrix}$, $\begin{bmatrix}0&1\\1&0\end{bmatrix}$, so the dimension is 3. (d) Not a subspace: the zero matrix is not invertible, and $\mathbf{I} + (-\mathbf{I}) = \mathbf{O}$ shows closure under addition fails.

**22.2.** Since $(t - 1)^2 = t^2 - 2t + 1$, we have $p(t) = 3 - 2t + t^2 = (t-1)^2 + 2$. So $[p]_{\mathcal{B}} = (2, 0, 1)'$. For the basis claim, suppose $c_0 + c_1(t - 1) + c_2(t-1)^2 = 0$. The coefficient of $t^2$ is $c_2 = 0$. Then the coefficient of $t$ is $c_1 - 2c_2 = c_1 = 0$, and the constant term gives $c_0 = 0$. The list is independent and has $3 = \dim(\mathcal{P}_2)$ vectors, so it is a basis.

**22.3.** $\langle 1 + t, 1 - t\rangle = \int_{-1}^{1}(1 - t^2)\,dt = 2 - \tfrac{2}{3} = \tfrac{4}{3}$. Also $\lVert 1 + t\rVert^2 = \int(1 + 2t + t^2)\,dt = 2 + \tfrac{2}{3} = \tfrac{8}{3}$, and the same for $1 - t$. So $\cos\theta = (4/3)/(8/3) = \tfrac{1}{2}$ and $\theta = 60^{\circ}$.

**22.4.** The images of $1, t, t^2$ are $0, 1, 2t$ with coordinates $(0,0)'$, $(1,0)'$, $(0,2)'$, so the matrix is $\begin{bmatrix}0&1&0\\0&0&2\end{bmatrix}$. The kernel is the constants (dimension 1), and the image is all of $\mathcal{P}_1$, since $a + bt = \partial(at + bt^2/2)$ (dimension 2). Rank-nullity: $1 + 2 = 3 = \dim(\mathcal{P}_2)$.

**22.5.** (a) Linear: $(cp + dq)(2) = c\,p(2) + d\,q(2)$. (b) Not linear: replacing $p$ by $2p$ multiplies the result by 4, not 2. (c) Linear: $(c\mathbf{A} + d\mathbf{B}) + (c\mathbf{A} + d\mathbf{B})' = c(\mathbf{A} + \mathbf{A}') + d(\mathbf{B} + \mathbf{B}')$. (d) Linear: the integral of $cf + dg$ is $c$ times the integral of $f$ plus $d$ times that of $g$.

### Core

**22.6.** (a) Expanding with the inner product axioms,

$$
\begin{aligned}
\lVert\mathbf{u} + \mathbf{v}\rVert^2 &= \lVert\mathbf{u}\rVert^2 + 2\langle\mathbf{u}, \mathbf{v}\rangle + \lVert\mathbf{v}\rVert^2 \\
\lVert\mathbf{u} - \mathbf{v}\rVert^2 &= \lVert\mathbf{u}\rVert^2 - 2\langle\mathbf{u}, \mathbf{v}\rangle + \lVert\mathbf{v}\rVert^2
\end{aligned}
$$

and adding gives $2\lVert\mathbf{u}\rVert^2 + 2\lVert\mathbf{v}\rVert^2$. (b) With $f = 1$ and $g = t$ on $[0,1]$: $\lVert f\rVert_{\max} = 1$, $\lVert g\rVert_{\max} = 1$, $\lVert f + g\rVert_{\max} = \max(1 + t) = 2$, and $\lVert f - g\rVert_{\max} = \max(1 - t) = 1$. The left side of the law is $4 + 1 = 5$ and the right side is $2 + 2 = 4$. The law fails, so no inner product produces this norm.

**22.7.** Here $\lVert 1\rVert^2 = 1$ and $\langle t, 1\rangle = \tfrac{1}{2}$, so $q_1 = t - \tfrac{1}{2}$, with $\lVert q_1\rVert^2 = \int_0^1(t - \tfrac12)^2\,dt = \tfrac{1}{12}$. Next $\langle t^2, 1\rangle = \tfrac{1}{3}$ and $\langle t^2, q_1\rangle = \int_0^1(t^3 - \tfrac{1}{2}t^2)\,dt = \tfrac{1}{4} - \tfrac{1}{6} = \tfrac{1}{12}$. So

$$
q_2 = t^2 - \tfrac{1}{3}\cdot 1 - \tfrac{1/12}{1/12}\left(t - \tfrac{1}{2}\right) = t^2 - t + \tfrac{1}{6}
$$

Check: $\langle q_0, q_1\rangle = \tfrac12 - \tfrac12 = 0$; $\langle q_0, q_2\rangle = \tfrac13 - \tfrac12 + \tfrac16 = 0$; and $\langle q_1, q_2\rangle = \int_0^1(t^3 - \tfrac32t^2 + \tfrac23t - \tfrac{1}{12})\,dt = \tfrac14 - \tfrac12 + \tfrac13 - \tfrac1{12} = 0$.

**22.8.** The minimizer is the projection of $t^3$ onto $\mathcal{P}_1$, with orthogonal basis $q_0 = 1$, $q_1 = t$. The weights are $\langle t^3, 1\rangle/2 = 0$ and $\langle t^3, t\rangle/\lVert t\rVert^2 = (2/5)/(2/3) = \tfrac35$. So $a = 0$, $b = \tfrac{3}{5}$. By Theorem 22.10(c) the minimum is $\lVert t^3\rVert^2 - \lVert\mathbf{p}\rVert^2 = \tfrac27 - \tfrac{9}{25}\cdot\tfrac23 = \tfrac27 - \tfrac{6}{25} = \tfrac{8}{175}$. This equals $\lVert q_3\rVert^2$ because the residual $t^3 - \tfrac35t$ is exactly $q_3$: in Gram-Schmidt the component of $t^3$ along $q_2$ is zero, so subtracting the projection onto $\mathcal{P}_1$ and onto $\mathcal{P}_2$ gives the same vector.

**22.9.** $T(\mathbf{A}) = \mathbf{0}$ means $\mathbf{A} = \mathbf{A}'$, so $\mathcal{N}(T)$ is the symmetric matrices, with basis $\mathbf{E}_{11}$, $\mathbf{E}_{22}$, $\mathbf{E}_{12} + \mathbf{E}_{21}$ and dimension 3. For $\mathbf{A} = \begin{bmatrix}a&b\\c&d\end{bmatrix}$, $T(\mathbf{A}) = \begin{bmatrix}0&b-c\\c-b&0\end{bmatrix} = (b - c)\mathbf{K}$ with $\mathbf{K} = \begin{bmatrix}0&1\\-1&0\end{bmatrix}$, so $\mathcal{C}(T)$ is spanned by $\mathbf{K}$ and has dimension 1. Then $3 + 1 = 4 = \dim(\mathbb{R}^{2 \times 2})$. For orthogonality, $\operatorname{tr}(\mathbf{S}'\mathbf{K})$ is the sum of products of corresponding entries, which for symmetric $\mathbf{S}$ is $0\cdot s_{11} + 1\cdot s_{12} + (-1)s_{21} + 0\cdot s_{22} = s_{12} - s_{21} = 0$.

**22.10.** Let $\mathbf{v}_1, \dots, \mathbf{v}_k$ be independent and suppose $\sum_jc_j\,T\mathbf{v}_j = \mathbf{0}$. Then $T(\sum_jc_j\mathbf{v}_j) = \mathbf{0}$, so $\sum_jc_j\mathbf{v}_j \in \mathcal{N}(T) = \{\mathbf{0}\}$, and independence gives every $c_j = 0$. For the second claim let $\dim(\mathcal{V}) = \dim(\mathcal{W}) = n$. If $T$ is one-to-one, the kernel is $\{\mathbf{0}\}$, so rank-nullity gives $\dim(\mathcal{C}(T)) = n = \dim(\mathcal{W})$, and a subspace of full dimension is the whole space, so $T$ is onto. If $T$ is onto, the rank is $n$, so the nullity is $0$ and $T$ is one-to-one.

**22.11.** For all $\mathbf{v}, \mathbf{x}$: $\langle ST\mathbf{v}, \mathbf{x}\rangle = \langle T\mathbf{v}, S^{\ast}\mathbf{x}\rangle = \langle\mathbf{v}, T^{\ast}S^{\ast}\mathbf{x}\rangle$. So $T^{\ast}S^{\ast}$ satisfies the defining identity of $(ST)^{\ast}$, and by uniqueness (Theorem 22.19) it is $(ST)^{\ast}$. Now the identity transformation is its own adjoint, because $\langle\mathbf{v}, \mathbf{w}\rangle = \langle\mathbf{v}, I\mathbf{w}\rangle$. Apply the first part to $T^{-1}T = I$ and to $T\,T^{-1} = I$: $T^{\ast}(T^{-1})^{\ast} = I$ and $(T^{-1})^{\ast}T^{\ast} = I$. So $(T^{-1})^{\ast}$ is the inverse of $T^{\ast}$.

**22.12.** (a) The images of $1, t, t^2$ are $1$, $t + 1$, $(t+1)^2 = t^2 + 2t + 1$, with coordinates $(1,0,0)'$, $(1,1,0)'$, $(1,2,1)'$. So $\mathbf{A} = \begin{bmatrix}1&1&1\\0&1&2\\0&0&1\end{bmatrix}$. (b) The images under $p(t) \mapsto p(t-1)$ are $1$, $t - 1$, $t^2 - 2t + 1$, so the matrix is $\mathbf{B} = \begin{bmatrix}1&-1&1\\0&1&-2\\0&0&1\end{bmatrix}$, and

$$
\mathbf{A}\mathbf{B} = \begin{bmatrix}1 & -1 + 1 & 1 - 2 + 1 \\ 0 & 1 & -2 + 2 \\ 0 & 0 & 1\end{bmatrix} = \mathbf{I}
$$

(c) The basis $\mathcal{B}_2 = (1, t - 1, (t-1)^2)$ has monomial coordinates $(1,0,0)'$, $(-1,1,0)'$, $(1,-2,1)'$, so $\mathbf{S} = \mathbf{B} = \mathbf{A}^{-1}$. By Theorem 22.27, $\mathbf{A}_2 = \mathbf{S}^{-1}\mathbf{A}\mathbf{S} = \mathbf{A}\mathbf{A}\mathbf{A}^{-1} = \mathbf{A}$. Directly: $T1 = 1$, $T(t - 1) = t = (t - 1) + 1$, $T(t-1)^2 = t^2 = (t-1)^2 + 2(t - 1) + 1$, with coordinates $(1,0,0)'$, $(1,1,0)'$, $(1,2,1)'$, the columns of $\mathbf{A}$. The two matrices are equal, hence similar, because $\mathbf{S}$ is a power of $\mathbf{A}$ and commutes with it.

### Stretch

**22.13.** In the monomial basis $(1, t)$, $\mathbf{G} = \operatorname{diag}(2, \tfrac23)$. The images are $T1 = 0$ and $Tt = 1$, so $[T] = \begin{bmatrix}0&1\\0&0\end{bmatrix}$. By Theorem 22.31,

$$
[T^{\ast}] = \mathbf{G}^{-1}[T]'\mathbf{G} = \begin{bmatrix}\tfrac12&0\\0&\tfrac32\end{bmatrix}\begin{bmatrix}0&0\\1&0\end{bmatrix}\begin{bmatrix}2&0\\0&\tfrac23\end{bmatrix} = \begin{bmatrix}\tfrac12&0\\0&\tfrac32\end{bmatrix}\begin{bmatrix}0&0\\2&0\end{bmatrix} = \begin{bmatrix}0&0\\3&0\end{bmatrix}
$$

So $T^{\ast}(a + bt) = 3a\,t$. Check 1: $p = t$, $q = 1$. Then $\langle Tp, q\rangle = \langle 1, 1\rangle = 2$ and $\langle p, T^{\ast}q\rangle = \langle t, 3t\rangle = 3\cdot\tfrac23 = 2$. Check 2: $p = 1 + t$, $q = 2 - t$. Then $Tp = 1$ and $\langle 1, 2 - t\rangle = 4$. Also $T^{\ast}q = 6t$ and $\langle 1 + t, 6t\rangle = 6\cdot\tfrac23 = 4$.

**22.14.** Suppose $\partial p = \lambda p$ with $p \ne 0$ of degree $d$. If $\lambda \ne 0$, then $\lambda p$ has degree $d$. But $\partial p$ has degree $d - 1$ if $d \ge 1$, and is $0$ if $d = 0$, so the two sides cannot be equal. Hence $\lambda = 0$. The eigenspace for $0$ is $\mathcal{N}(\partial)$, the constants, of dimension 1. If some basis made the matrix of $\partial$ diagonal, its $n + 1$ vectors would be eigenvectors, all with eigenvalue 0 (the only one), so $\mathcal{N}(\partial)$ would contain $n + 1$ independent vectors. That needs $n + 1 \le 1$, which fails for $n \ge 1$.

**22.15.** $\lVert\mathbf{x}\rVert^2 = \sum_{k \ge 0}4^{-k} = \tfrac{1}{1 - 1/4} = \tfrac43$. The inner products with $\mathbf{e}_2, \mathbf{e}_3, \dots$ are the entries $\tfrac12, \tfrac14, \dots$, so the Bessel sum is $\sum_{k \ge 1}4^{-k} = \tfrac{1/4}{1 - 1/4} = \tfrac13$. The projection onto the closed span of $\mathbf{e}_2, \mathbf{e}_3, \dots$ is $\mathbf{x}$ with its first entry removed, so the residual is $\mathbf{e}_1$ and the squared distance is $1$. Then $\tfrac13 + 1 = \tfrac43$.

**22.16.** (a) Symmetry and bilinearity come from those of the sum. Also $\langle p, p\rangle = \sum_ip(t_i)^2 \ge 0$, and it is zero only if $p$ vanishes at all $n \ge 3$ distinct points. A nonzero polynomial of degree at most 2 has at most 2 roots, so $p = 0$. (b) The entry in row $i$, column $j$ of the Gram matrix ($i, j = 0, 1, 2$) is $\langle t^i, t^j\rangle = \sum_kt_k^{i+j}$, and $\mathbf{X}'\mathbf{X}$ has the same entry, because column $j$ of $\mathbf{X}$ is $(t_1^j, \dots, t_n^j)'$. (c) The fitted values are $\mathbf{X}\hat{\boldsymbol{\beta}}$ with $\mathbf{X}'\mathbf{X}\hat{\boldsymbol{\beta}} = \mathbf{X}'\mathbf{y}$ (Chapter 10), and $\mathbf{X}\hat{\boldsymbol{\beta}} = (p(t_1), \dots, p(t_n))'$ for $p = \sum_j\hat\beta_jt^j$. For $q = t^i$, $\langle p, t^i\rangle = \sum_j\hat\beta_j\sum_kt_k^{i+j} = (\mathbf{X}'\mathbf{X}\hat{\boldsymbol{\beta}})_i = (\mathbf{X}'\mathbf{y})_i = \sum_ky_kt_k^i$. By linearity, $\langle p, q\rangle = \sum_iy_iq(t_i)$ for every $q \in \mathcal{P}_2$. This identifies $p$ as the projection of the data onto $\mathcal{P}_2$ (Theorem 22.10 with this inner product).

### A numerical check of the hand computations

```python
import numpy as np
from numpy.polynomial import polynomial as P

np.set_printoptions(precision=4, suppress=True)

def gram_mono(n, a=-1.0, b=1.0):
    """Gram matrix of 1, ..., t^n under the integral on [a, b]."""
    k = np.arange(n + 1)
    s = k[:, None] + k[None, :] + 1
    return (b ** s - a ** s) / s

def ip(p, q, a=-1.0, b=1.0):
    return p @ gram_mono(len(p) - 1, a, b) @ q

# 22.2: coordinates of 3 - 2t + t^2 in (1, t-1, (t-1)^2)
S = np.array([[1, -1, 1], [0, 1, -2], [0, 0, 1.0]])
print(np.linalg.solve(S, [3, -2, 1]))

# 22.3: angle between 1 + t and 1 - t
u, v = np.array([1.0, 1.0]), np.array([1.0, -1.0])
c = ip(u, v) / np.sqrt(ip(u, u) * ip(v, v))
print(ip(u, v), np.degrees(np.arccos(c)))

# 22.7: Gram-Schmidt on [0, 1]
def gs(B, a, b):
    U = []
    for x in B:
        w = x.copy()
        for z in U:
            w = w - ip(x, z, a, b) / ip(z, z, a, b) * z
        U.append(w)
    return np.array(U)

Q01 = gs(np.eye(3), 0.0, 1.0)
print(Q01)
M = Q01 @ gram_mono(2, 0.0, 1.0) @ Q01.T
print(np.allclose(M, np.diag(np.diag(M))))

# 22.8: projection of t^3 onto P_1 on [-1, 1]
G1 = gram_mono(1)
b1 = np.array([0.0, 2.0 / 5.0])          # <t^3, 1>, <t^3, t>
print(np.linalg.solve(G1, b1), 2 / 7 - b1 @ np.linalg.solve(G1, b1), 8 / 175)

# 22.9: rank-nullity for A -> A - A' on 2 x 2 matrices
Tm = np.column_stack([(E - E.T).ravel() for E in np.eye(4).reshape(4, 2, 2)])
print(np.linalg.matrix_rank(Tm), 4 - np.linalg.matrix_rank(Tm))

# 22.12: shift matrices
A = np.array([[1, 1, 1], [0, 1, 2], [0, 0, 1.0]])
B = np.array([[1, -1, 1], [0, 1, -2], [0, 0, 1.0]])
print(A @ B, np.allclose(np.linalg.inv(B) @ A @ B, A))

# 22.13: adjoint of the derivative on P_1
G = gram_mono(1)
Tmat = np.array([[0.0, 1.0], [0.0, 0.0]])
Tadj = np.linalg.solve(G, Tmat.T @ G)
print(Tadj)
p, q = np.array([1.0, 1.0]), np.array([2.0, -1.0])
print(ip(Tmat @ p, q), ip(p, Tadj @ q))

# 22.15: geometric sequence in l^2 (truncated)
x = 0.5 ** np.arange(60)
print(x @ x, x[1:] @ x[1:], 4 / 3, 1 / 3)
```

The printed values reproduce the hand results: coordinates $(2, 0, 1)$; $\langle 1+t, 1-t\rangle = 1.3333$ and $60^{\circ}$; the rows $1$, $t - 0.5$, $t^2 - t + 0.1667$ with orthogonal rows; the projection $(0, 0.6)$ with minimum $8/175 = 0.0457$; rank 1 and rank-nullity $1 + 3 = 4$ for the map $\mathbf{A} \mapsto \mathbf{A} - \mathbf{A}'$ (rank $1$ means image dimension 1, and the second printed number is the kernel dimension 3); the product $\mathbf{A}\mathbf{B} = \mathbf{I}$; the adjoint matrix with the single entry 3; and the series sums $4/3$ and $1/3$.

## Coding Exercises

**22.C1.** The Gram matrix on $[0,1]$ is the Hilbert matrix. Both condition numbers grow exponentially, and the one on $[0,1]$ grows faster, because the monomials on $[0,1]$ are nearly parallel (all increasing and positive), while on $[-1,1]$ the odd and even powers are exactly orthogonal. A large condition number means that solving the normal equations $\mathbf{G}\mathbf{c} = \mathbf{b}$ loses digits, so an approximation by high-degree polynomials should use an orthogonal basis.

```python
import numpy as np

print("n   cond[-1,1]   cond[0,1]")
for n in range(1, 13):
    c1 = np.linalg.cond(gram_mono(n, -1.0, 1.0))
    c2 = np.linalg.cond(gram_mono(n, 0.0, 1.0))
    print(f"{n:2d}  {c1:10.3e}  {c2:10.3e}")
```

On a log scale (`plt.semilogy`) both curves are close to straight lines, the signature of exponential growth. The condition number on $[0,1]$ passes $10^{16}$, the limit of double precision, at $n = 11$.

**22.C2.** Gram-Schmidt produces the monic orthogonal polynomials, and the Legendre polynomials are the same polynomials with the scaling $P_k(1) = 1$. After dividing both by their value at 1, they agree up to rounding, with largest difference about $2 \times 10^{-14}$. The comparison shows that Gram-Schmidt on the monomials with the integral inner product is a way to compute the Legendre polynomials.

```python
import numpy as np
from numpy.polynomial import polynomial as P
from numpy.polynomial import legendre as L

Q6 = gs(np.eye(6), -1.0, 1.0)
worst = 0.0
for k in range(6):
    mine = Q6[k] / P.polyval(1.0, Q6[k])
    ref = np.zeros(6)
    lp = L.leg2poly(np.eye(6)[k])
    ref[:len(lp)] = lp / P.polyval(1.0, lp)
    worst = max(worst, np.abs(mine - ref).max())
print(worst)
```

**22.C3.** The fitted values from the two methods differ by at most about $10^{-12}$, since both are the projection of the data onto the same space of polynomials of degree at most 8. The difference is in the arithmetic: the cross-product matrix of the monomial design has condition number about $2.9 \times 10^5$, while that of the Legendre design has about 16, so the orthogonal basis is the safer computation, and the gap widens quickly with the degree.

```python
import numpy as np
from numpy.polynomial import legendre as L

rng = np.random.default_rng(5)
t = np.linspace(-1, 1, 200)
y = np.sin(2 * t) + 0.1 * rng.normal(size=t.size)    # simulated

Xm = np.vander(t, 9, increasing=True)
beta = np.linalg.solve(Xm.T @ Xm, Xm.T @ y)
fit_m = Xm @ beta

Xl = L.legvander(t, 8)
gam = np.linalg.lstsq(Xl, y, rcond=None)[0]
fit_l = Xl @ gam

print(np.abs(fit_m - fit_l).max())
print(np.linalg.cond(Xm.T @ Xm), np.linalg.cond(Xl.T @ Xl))
```
