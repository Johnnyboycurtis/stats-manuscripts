# Chapter 22: Abstract Linear Algebra

Every chapter so far worked with columns of numbers, yet much of the argument never touched an entry. Chapter 1 listed eight rules of vector arithmetic and promised that polynomials and functions obey the same rules. This chapter keeps that promise. The ideas of Chapters 5 to 9 (span, independence, basis, dimension, inner products, projection, rank-nullity) are statements about the eight rules, so they apply to polynomials, to functions, and to matrices viewed as vectors.

The gain is practical. Fitting a curve to a function is an orthogonal projection in a space of functions, the derivative is a linear transformation with a matrix, and the fact that a matrix depends on the basis while its rank and eigenvalues do not says that one object is seen in different coordinates.

> **Chapter at a Glance**
>
> - **Vector spaces (§22.1):** The eight rules define a vector space. Polynomials, continuous functions, and matrices are examples, and Chapter 6's basis and dimension theory carries over.
> - **Inner products (§22.2):** An inner product on functions gives lengths, angles, Cauchy-Schwarz, orthogonal polynomials by Gram-Schmidt, and best approximation by projection.
> - **Transformations (§22.3):** Linear transformations, kernel and image, rank-nullity, and the adjoint.
> - **Subspaces and inverses (§22.4):** The four fundamental subspaces of a transformation, and when a transformation has an inverse.
> - **Matrices of transformations (§22.5):** Coordinates turn a transformation into a matrix. Change of basis gives equivalent and similar matrices.
> - **Hilbert spaces (§22.6):** The finite-dimensional picture (Bessel and Parseval) and what changes with infinitely many dimensions.
> - **Lab (§22.7):** Polynomials as arrays, the matrix of the derivative, and least squares approximation through the Gram matrix.

---

## 22.1 General Vector Spaces: Polynomials, Functions, and Matrices as Vectors

Take two polynomials, $p(t) = 1 - 2t + 3t^2$ and $q(t) = t + 4t^2$. We can add them, $p + q = 1 - t + 7t^2$, and scale them, $5p = 5 - 10t + 15t^2$. Both operations act on the coefficients, exactly as addition and scaling act on the entries of $(1, -2, 3)'$ and $(0, 1, 4)'$. The question of this section is how far the analogy goes. The answer is that it goes all the way, because the theory of $\mathbb{R}^n$ used only the eight rules of Chapter 1.

> **Recall.** The eight rules of vector arithmetic (Chapter 1) are commutativity and associativity of addition, a zero vector, an additive inverse $(-1)\mathbf{x}$, two distributive laws, the compatibility $(cd)\mathbf{x} = c(d\mathbf{x})$, and $1\mathbf{x} = \mathbf{x}$.

**Definition 22.1 (Vector space).** A *vector space* $\mathcal{V}$ (over the real numbers) is a set of objects called vectors, together with an addition $\mathbf{u} + \mathbf{v}$ and a multiplication by scalars $c\mathbf{u}$ that produce vectors in $\mathcal{V}$ (the set is *closed* under both operations) and obey the eight rules of Theorem 1.4: for all $\mathbf{u}, \mathbf{v}, \mathbf{w} \in \mathcal{V}$ and all scalars $c, d$,

1. $\mathbf{u} + \mathbf{v} = \mathbf{v} + \mathbf{u}$
2. $(\mathbf{u} + \mathbf{v}) + \mathbf{w} = \mathbf{u} + (\mathbf{v} + \mathbf{w})$
3. there is a vector $\mathbf{0}$ with $\mathbf{u} + \mathbf{0} = \mathbf{u}$
4. $\mathbf{u} + (-1)\mathbf{u} = \mathbf{0}$
5. $c(\mathbf{u} + \mathbf{v}) = c\mathbf{u} + c\mathbf{v}$
6. $(c + d)\mathbf{u} = c\mathbf{u} + d\mathbf{u}$
7. $(cd)\mathbf{u} = c(d\mathbf{u})$
8. $1\mathbf{u} = \mathbf{u}$

Scalars are real numbers throughout this chapter. When the vectors are polynomials or functions we write them as $p, q, f, g$ and write the zero vector as $0$, the function that is zero everywhere.

**Example 22.2 (Four spaces).**

- $\mathbb{R}^n$, with the entrywise operations. This is the space of Chapter 1.
- $\mathcal{P}_n$, the polynomials of degree at most $n$, with $(p + q)(t) = p(t) + q(t)$ and $(cp)(t) = c\,p(t)$. Sums and multiples of such polynomials have degree at most $n$, the zero polynomial is the zero vector, and the other rules hold because they hold for real numbers, applied to each value $p(t)$. The symbol $\mathcal{P}_n$ is local to this chapter.
- $C[a,b]$, the continuous real functions on the interval $[a,b]$, with the same pointwise operations. Sums and multiples of continuous functions are continuous, and the rules hold value by value. (We write $C[a,b]$ in plain type to avoid confusion with the column space $\mathcal{C}(\mathbf{A})$.) The space $\mathcal{P}_n$ sits inside $C[a,b]$.
- $\mathbb{R}^{m \times n}$, the $m \times n$ matrices, with entrywise addition and scaling. Each rule is checked entry by entry, as in Chapter 1.

**Example 22.3 (Two non-examples).** The polynomials of degree *exactly* 2 are not a vector space: $t^2$ and $1 - t^2$ both have degree 2, but their sum is the constant 1, so the set is not closed under addition. It has no zero vector either. For a failure of a rule, put the usual addition on $\mathbb{R}^2$ and define $c \cdot (x, y)' = (cx, 0)'$. Rules 1, 2, 3, 5, 6, and 7 hold, but $1 \cdot (x, y)' = (x, 0)' \ne (x, y)'$, so rule 8 fails. (Rule 4 fails too.)

A *subspace* of $\mathcal{V}$ is a subset that contains $\mathbf{0}$ and is closed under addition and scaling, as in Chapter 5. It is then a vector space on its own, so $\mathcal{P}_n$ is a subspace of $C[a,b]$. The definitions of *linear combination*, *span*, *linearly independent*, *basis*, and *dimension* are word for word those of Chapters 5 and 6.

**Theorem 22.4 (Basis and dimension in a general space).** Let $\mathcal{B} = (\mathbf{b}_1, \dots, \mathbf{b}_n)$ be a basis of a vector space $\mathcal{V}$.

(a) Every $\mathbf{v} \in \mathcal{V}$ is $c_1\mathbf{b}_1 + \cdots + c_n\mathbf{b}_n$ for exactly one list of weights. The *coordinate vector* is $[\mathbf{v}]_{\mathcal{B}} = (c_1, \dots, c_n)' \in \mathbb{R}^n$.

(b) The map $\mathbf{v} \mapsto [\mathbf{v}]_{\mathcal{B}}$ respects addition and scaling, is one-to-one and onto, and a list in $\mathcal{V}$ is independent exactly when the list of its coordinate vectors is independent.

(c) Every basis of $\mathcal{V}$ has $n$ vectors, so $\dim(\mathcal{V}) = n$.

*Proof.* The proofs of Chapter 6 use the eight rules and nothing else, so they carry over. For (a), two sets of weights for the same $\mathbf{v}$ differ by weights that give $\mathbf{0}$, and independence makes that difference zero. For (b), $\alpha\mathbf{v} + \beta\mathbf{w}$ has weights $\alpha c_j + \beta d_j$ by rules 5 to 7, and a relation $\sum_j \gamma_j\mathbf{y}_j = \mathbf{0}$ holds exactly when $\sum_j \gamma_j [\mathbf{y}_j]_{\mathcal{B}} = \mathbf{0}$, by (a) applied to $\mathbf{0}$. For (c), the exchange theorem of Chapter 6 says that an independent list inside the span of $n$ vectors has at most $n$ vectors. Its proof only moves vectors in and out of lists, so it needs only the eight rules. Two bases are independent lists in the span of each other, so they have the same size.

$\square$

A space that has a basis with finitely many vectors is *finite-dimensional*. A space with no such basis, such as $C[a,b]$ (see below), is *infinite-dimensional*.

**Example 22.5 (The check, in $\mathcal{P}_2$).** The polynomials $1, t, t^2$ are independent: if $c_0 + c_1t + c_2t^2$ is the zero function, it has infinitely many roots, and a nonzero polynomial of degree at most 2 has at most 2, so $c_0 = c_1 = c_2 = 0$. They span $\mathcal{P}_2$ by definition, so they form the *monomial basis* and $\dim(\mathcal{P}_2) = 3$. The same argument gives $\dim(\mathcal{P}_n) = n + 1$. Now test the list $1 + t$, $t + t^2$, $1 + t^2$. By Theorem 22.4(b) we can work with coordinate vectors in the monomial basis, $(1,1,0)'$, $(0,1,1)'$, $(1,0,1)'$, exactly as in Chapter 6. A relation $c_1(1,1,0)' + c_2(0,1,1)' + c_3(1,0,1)' = \mathbf{0}$ means

$$
c_1 + c_3 = 0, \qquad c_1 + c_2 = 0, \qquad c_2 + c_3 = 0
$$

so $c_3 = -c_1$ and $c_2 = -c_1$, and the last equation gives $-2c_1 = 0$. All weights are zero, the three polynomials are independent, and since $\dim(\mathcal{P}_2) = 3$ they are a basis. In the same way, $\dim(\mathbb{R}^{m \times n}) = mn$, with a basis of matrices that have a single 1.

The space $C[a,b]$ has no finite basis: it contains $\mathcal{P}_n$ for every $n$, so a basis of $k$ vectors would force $n + 1 \le k$ for every $n$.

---

## 22.2 General Inner Products, and Angles Between Functions

How long is the function $f(t) = t$ on $[-1, 1]$, and what is the angle between $f$ and the constant function $1$? In $\mathbb{R}^n$ the dot product answers such questions. In $C[-1,1]$ we need a replacement, and the right one comes from the properties that Chapters 1 and 9 used.

**Definition 22.6 (Inner product).** An *inner product* on a vector space $\mathcal{V}$ assigns to each pair $\mathbf{u}, \mathbf{v}$ a real number $\langle\mathbf{u}, \mathbf{v}\rangle$ such that, for all vectors and scalars,

1. $\langle\mathbf{u}, \mathbf{v}\rangle = \langle\mathbf{v}, \mathbf{u}\rangle$ (symmetry),
2. $\langle c\mathbf{u} + d\mathbf{v}, \mathbf{w}\rangle = c\langle\mathbf{u}, \mathbf{w}\rangle + d\langle\mathbf{v}, \mathbf{w}\rangle$ (linearity in the first slot, hence in both),
3. $\langle\mathbf{u}, \mathbf{u}\rangle \ge 0$, with equality only for $\mathbf{u} = \mathbf{0}$ (positive definiteness).

A vector space with an inner product is an *inner product space*. The *norm* is $\lVert\mathbf{u}\rVert = \sqrt{\langle\mathbf{u}, \mathbf{u}\rangle}$, two vectors are *orthogonal* when $\langle\mathbf{u}, \mathbf{v}\rangle = 0$, and $\mathcal{S}^{\perp}$ is the set of vectors orthogonal to every vector of a subspace $\mathcal{S}$.

**Example 22.7 (Three inner products and a non-example).**

- On $\mathbb{R}^n$, the dot product $\mathbf{x}'\mathbf{y}$.
- On $C[-1,1]$ and its subspace $\mathcal{P}_n$, the *integral inner product* $\langle f, g\rangle = \int_{-1}^{1} f(t)g(t)\,dt$. Symmetry and linearity come from the integral. For positivity, $\int f^2\,dt \ge 0$, and a continuous $f$ that is nonzero at one point has $f^2 > 0$ on a small interval, so the integral is positive.
- On $\mathbb{R}^{m \times n}$, $\langle\mathbf{A}, \mathbf{B}\rangle = \operatorname{tr}(\mathbf{A}'\mathbf{B})$, the sum of the products of corresponding entries.
- Not an inner product: $\langle f, g\rangle = f(0)g(0)$ on $C[-1,1]$. It is symmetric and linear, but $\langle f, f\rangle = 0$ for every function that vanishes at 0.

A basis ties every inner product on a finite-dimensional space to a matrix. If $\mathcal{B} = (\mathbf{b}_1, \dots, \mathbf{b}_n)$ is a basis, the *Gram matrix* $\mathbf{G}_{\mathcal{B}}$ has entries $\langle\mathbf{b}_i, \mathbf{b}_j\rangle$ (a symbol local to this chapter). Expanding both vectors in the basis and using linearity gives $\langle\mathbf{u}, \mathbf{v}\rangle = [\mathbf{u}]_{\mathcal{B}}'\,\mathbf{G}_{\mathcal{B}}\,[\mathbf{v}]_{\mathcal{B}}$. The matrix is symmetric, and it is positive definite because $\mathbf{c}'\mathbf{G}_{\mathcal{B}}\mathbf{c} = \lVert\sum_j c_j\mathbf{b}_j\rVert^2 > 0$ for $\mathbf{c} \ne \mathbf{0}$. For the monomials $1, t, \dots, t^n$ (indexed $i, j = 0, 1, \dots, n$) on $[-1,1]$ the entries are $\int_{-1}^{1} t^{i+j}\,dt$, which is $2/(i + j + 1)$ when $i + j$ is even and $0$ when it is odd.

**Theorem 22.8 (Cauchy-Schwarz inequality).** In any inner product space, $\lvert\langle\mathbf{u}, \mathbf{v}\rangle\rvert \le \lVert\mathbf{u}\rVert\,\lVert\mathbf{v}\rVert$, with equality exactly when one vector is a multiple of the other.

*Proof.* If $\mathbf{v} = \mathbf{0}$ both sides are 0. Otherwise let $t = \langle\mathbf{u}, \mathbf{v}\rangle / \langle\mathbf{v}, \mathbf{v}\rangle$. Then

$$
\begin{aligned}
0 \le \langle\mathbf{u} - t\mathbf{v}, \mathbf{u} - t\mathbf{v}\rangle
&= \langle\mathbf{u}, \mathbf{u}\rangle - 2t\langle\mathbf{u}, \mathbf{v}\rangle + t^2\langle\mathbf{v}, \mathbf{v}\rangle \\
&= \langle\mathbf{u}, \mathbf{u}\rangle - \frac{\langle\mathbf{u}, \mathbf{v}\rangle^2}{\langle\mathbf{v}, \mathbf{v}\rangle}
\end{aligned}
$$

Multiplying by $\langle\mathbf{v}, \mathbf{v}\rangle > 0$ gives $\langle\mathbf{u}, \mathbf{v}\rangle^2 \le \langle\mathbf{u}, \mathbf{u}\rangle\langle\mathbf{v}, \mathbf{v}\rangle$. Equality holds exactly when $\mathbf{u} - t\mathbf{v} = \mathbf{0}$.

$\square$

So the *angle* between nonzero vectors, $\cos\theta = \langle\mathbf{u}, \mathbf{v}\rangle / (\lVert\mathbf{u}\rVert\lVert\mathbf{v}\rVert)$, always exists, and the triangle inequality follows as in Chapter 1.

**Example 22.9 (Angles between powers of $t$).** On $[-1,1]$ with the integral inner product, $\langle 1, t\rangle = \int t\,dt = 0$, so $1$ and $t$ are orthogonal. An odd function times an even function is odd and integrates to zero over a symmetric interval, so every even power is orthogonal to every odd power. For $1$ and $t^2$:

$$
\langle 1, t^2\rangle = \tfrac{2}{3}, \qquad \lVert 1\rVert^2 = 2, \qquad \lVert t^2\rVert^2 = \int_{-1}^{1} t^4\,dt = \tfrac{2}{5}, \qquad \cos\theta = \frac{2/3}{\sqrt{2 \cdot 2/5}} = \frac{\sqrt{5}}{3}
$$

so $\theta \approx 41.8^{\circ}$. The monomials are far from orthogonal. We repair that next.

### 22.2.1 Projection and the Gram-Schmidt Process

Chapters 9 and 11 built orthogonal projections and Gram-Schmidt from the dot product using only the three inner product axioms, so both work in any inner product space.

The *Gram-Schmidt process* turns an independent list $\mathbf{b}_1, \dots, \mathbf{b}_k$ into an orthogonal list $\mathbf{u}_1, \dots, \mathbf{u}_k$ with the same spans at every step:

$$
\mathbf{u}_j = \mathbf{b}_j - \sum_{i < j}\frac{\langle\mathbf{b}_j, \mathbf{u}_i\rangle}{\langle\mathbf{u}_i, \mathbf{u}_i\rangle}\,\mathbf{u}_i
$$

Each step subtracts from $\mathbf{b}_j$ its projections on the earlier $\mathbf{u}_i$. In particular every finite-dimensional inner product space has an orthogonal basis.

**Theorem 22.10 (Projection and best approximation).** Let $\mathbf{u}_1, \dots, \mathbf{u}_k$ be an orthogonal basis of a subspace $\mathcal{S}$ of an inner product space $\mathcal{V}$, and for $\mathbf{v} \in \mathcal{V}$ put

$$
\mathbf{p} = \sum_{j=1}^{k}\frac{\langle\mathbf{v}, \mathbf{u}_j\rangle}{\langle\mathbf{u}_j, \mathbf{u}_j\rangle}\,\mathbf{u}_j
$$

Then (a) $\mathbf{v} - \mathbf{p}$ is orthogonal to every vector in $\mathcal{S}$; (b) for every $\mathbf{s} \in \mathcal{S}$, $\lVert\mathbf{v} - \mathbf{s}\rVert^2 = \lVert\mathbf{v} - \mathbf{p}\rVert^2 + \lVert\mathbf{p} - \mathbf{s}\rVert^2$, so $\mathbf{p}$ is the unique closest vector of $\mathcal{S}$ to $\mathbf{v}$; (c) $\lVert\mathbf{v}\rVert^2 = \lVert\mathbf{p}\rVert^2 + \lVert\mathbf{v} - \mathbf{p}\rVert^2$, where $\lVert\mathbf{p}\rVert^2 = \sum_j \langle\mathbf{v}, \mathbf{u}_j\rangle^2/\langle\mathbf{u}_j, \mathbf{u}_j\rangle$.

*Proof.* (a) For each $i$, orthogonality of the $\mathbf{u}_j$ gives $\langle\mathbf{v} - \mathbf{p}, \mathbf{u}_i\rangle = \langle\mathbf{v}, \mathbf{u}_i\rangle - \langle\mathbf{v}, \mathbf{u}_i\rangle = 0$, and linearity extends this to every combination of the $\mathbf{u}_i$. (b) Write $\mathbf{v} - \mathbf{s} = (\mathbf{v} - \mathbf{p}) + (\mathbf{p} - \mathbf{s})$. Since $\mathbf{p} - \mathbf{s} \in \mathcal{S}$, part (a) makes the cross term $2\langle\mathbf{v} - \mathbf{p}, \mathbf{p} - \mathbf{s}\rangle$ vanish, and the identity follows. It is smallest, and equal to $\lVert\mathbf{v} - \mathbf{p}\rVert^2$, only for $\mathbf{s} = \mathbf{p}$. (c) Take $\mathbf{s} = \mathbf{0}$ in (b), and expand $\lVert\mathbf{p}\rVert^2$ using orthogonality.

$\square$

Part (a) also shows that $\mathcal{V} = \mathcal{S} \oplus \mathcal{S}^{\perp}$ whenever $\mathcal{S}$ has finite dimension: $\mathbf{v} = \mathbf{p} + (\mathbf{v} - \mathbf{p})$, and a vector in both $\mathcal{S}$ and $\mathcal{S}^{\perp}$ is orthogonal to itself, so it is $\mathbf{0}$. For finite-dimensional $\mathcal{V}$ this gives $\dim(\mathcal{S}^{\perp}) = \dim(\mathcal{V}) - \dim(\mathcal{S})$ and $(\mathcal{S}^{\perp})^{\perp} = \mathcal{S}$.

**Example 22.11 (Orthogonal polynomials).** Apply Gram-Schmidt to $1, t, t^2, t^3$ in $\mathcal{P}_3$ with the integral inner product on $[-1,1]$. Write $q_0, \dots, q_3$ for the results.

$$
\begin{aligned}
q_0 &= 1, \qquad \lVert q_0\rVert^2 = 2 \\
q_1 &= t - \tfrac{\langle t, 1\rangle}{2}\cdot 1 = t, \qquad \lVert q_1\rVert^2 = \tfrac{2}{3} \\
q_2 &= t^2 - \tfrac{2/3}{2}\cdot 1 - \tfrac{0}{2/3}\,t = t^2 - \tfrac{1}{3}, \qquad \lVert q_2\rVert^2 = \tfrac{2}{5} - \tfrac{4}{9} + \tfrac{2}{9} = \tfrac{8}{45} \\
q_3 &= t^3 - \tfrac{0}{2}\cdot 1 - \tfrac{2/5}{2/3}\,t - \tfrac{0}{8/45}\,q_2 = t^3 - \tfrac{3}{5}t, \qquad \lVert q_3\rVert^2 = \tfrac{2}{7} - \tfrac{12}{25} + \tfrac{6}{25} = \tfrac{8}{175}
\end{aligned}
$$

For $q_3$ we used $\langle t^3, 1\rangle = 0$, $\langle t^3, t\rangle = \tfrac{2}{5}$, and $\langle t^3, q_2\rangle = \int (t^5 - t^3/3)\,dt = 0$. These are the Legendre polynomials up to constant factors.

**Example 22.12 (Approximating $\lvert t\rvert$ by a quadratic).** The function $f(t) = \lvert t\rvert$ is continuous but is not a polynomial. Which polynomial in $\mathcal{P}_2$ is closest to it in the norm of $C[-1,1]$, that is, minimizes $\int_{-1}^{1}(\lvert t\rvert - p(t))^2\,dt$? By Theorem 22.10, project onto $\mathcal{P}_2$ using $q_0, q_1, q_2$. The needed inner products are $\langle f, q_0\rangle = 2\int_0^1 t\,dt = 1$, $\langle f, q_1\rangle = 0$ (odd integrand), and $\langle f, q_2\rangle = 2\int_0^1 (t^3 - t/3)\,dt = \tfrac{1}{2} - \tfrac{1}{3} = \tfrac{1}{6}$. So

$$
\mathbf{p} = \frac{1}{2}\,q_0 + 0\cdot q_1 + \frac{1/6}{8/45}\,q_2 = \frac{1}{2} + \frac{15}{16}\left(t^2 - \frac{1}{3}\right) = \frac{3}{16} + \frac{15}{16}\,t^2
$$

The squared error is $\lVert f\rVert^2 - \lVert\mathbf{p}\rVert^2$ by part (c). Here $\lVert f\rVert^2 = \int t^2\,dt = \tfrac{2}{3}$ and $\lVert\mathbf{p}\rVert^2 = \tfrac{1}{4}\cdot 2 + \tfrac{225}{256}\cdot\tfrac{8}{45} = \tfrac{1}{2} + \tfrac{5}{32} = \tfrac{21}{32}$, so the squared error is $\tfrac{2}{3} - \tfrac{21}{32} = \tfrac{1}{96}$. Figure 22.1 shows the $q_k$.

![Figure 22.1. The first four orthogonal polynomials of Example 22.11, each rescaled so that its value at $t = 1$ is 1. Each $q_k$ crosses zero $k$ times in $(-1, 1)$ and is orthogonal to all polynomials of lower degree.](../figures/ch22/fig_22_1_orthogonal_polynomials.png)

**The statistics link.** Regression on polynomial features is a projection in a space of functions. Suppose the responses are $y_i$ at points $t_1, \dots, t_n$, and we fit $\beta_0 + \beta_1 t + \beta_2 t^2$. Define $\langle p, q\rangle = \sum_i p(t_i)q(t_i)$ on $\mathcal{P}_2$. This is an inner product when at least three of the $t_i$ differ, because a nonzero quadratic has at most two roots. Its Gram matrix in the monomial basis is $\mathbf{X}'\mathbf{X}$, where $\mathbf{X}$ has columns $\mathbf{1}$, $\mathbf{t}$, and $\mathbf{t}^2$, and the least squares fit is the projection of the data onto $\mathcal{P}_2$ in this inner product (Chapter 10). When the $t_i$ fill $[-1,1]$ evenly, $\tfrac{2}{n}\sum_i p(t_i)q(t_i)$ approaches the integral inner product, so the fit approaches the projection of the underlying curve (checked in Section 22.7).

---

## 22.3 Linear Transformations, the Adjoint, and Rank

A matrix $\mathbf{A}$ sends $\mathbf{x}$ to $\mathbf{A}\mathbf{x}$, and the two properties that matter are $\mathbf{A}(\mathbf{x} + \mathbf{y}) = \mathbf{A}\mathbf{x} + \mathbf{A}\mathbf{y}$ and $\mathbf{A}(c\mathbf{x}) = c\mathbf{A}\mathbf{x}$. Differentiating polynomials has the same two properties, with no matrix in sight.

**Definition 22.13 (Linear transformation).** Let $\mathcal{V}$ and $\mathcal{W}$ be vector spaces. A function $T: \mathcal{V} \to \mathcal{W}$ is a *linear transformation* if $T(c\mathbf{u} + d\mathbf{v}) = c\,T\mathbf{u} + d\,T\mathbf{v}$ for all vectors and scalars. Applying the definition with $c = d = 0$ shows $T\mathbf{0} = \mathbf{0}$.

**Example 22.14 (Linear transformations).** (a) For a matrix $\mathbf{A}$, $\mathbf{x} \mapsto \mathbf{A}\mathbf{x}$ is a linear transformation $\mathbb{R}^n \to \mathbb{R}^m$. (b) The derivative $\partial: \mathcal{P}_n \to \mathcal{P}_n$, $(\partial p)(t) = dp/dt$, is linear. (We write $\partial$ for the derivative and avoid a prime, which means transpose in this book.) (c) Evaluation at a point, $p \mapsto p(0)$, is a linear transformation $\mathcal{P}_n \to \mathbb{R}$. (d) The coordinate map $\mathbf{v} \mapsto [\mathbf{v}]_{\mathcal{B}}$ of Theorem 22.4 is linear. (e) Not linear: $p \mapsto p(0) + 1$, since it sends $0$ to $1$.

**Definition 22.15 (Kernel and image).** The *kernel* of $T: \mathcal{V} \to \mathcal{W}$ is $\mathcal{N}(T) = \{\mathbf{v} \in \mathcal{V} : T\mathbf{v} = \mathbf{0}\}$ and the *image* is $\mathcal{C}(T) = \{T\mathbf{v} : \mathbf{v} \in \mathcal{V}\}$. When $T$ is $\mathbf{x} \mapsto \mathbf{A}\mathbf{x}$ these are the null space $\mathcal{N}(\mathbf{A})$ and the column space $\mathcal{C}(\mathbf{A})$.

Both are subspaces: if $T\mathbf{u} = T\mathbf{v} = \mathbf{0}$ then $T(c\mathbf{u} + d\mathbf{v}) = \mathbf{0}$, and $c\,T\mathbf{u} + d\,T\mathbf{v} = T(c\mathbf{u} + d\mathbf{v})$ lies in the image. The *rank* of $T$ is $\dim(\mathcal{C}(T))$ and its *nullity* is $\dim(\mathcal{N}(T))$.

**Theorem 22.16 (Rank-nullity for transformations).** If $\mathcal{V}$ is finite-dimensional, then $\dim(\mathcal{V}) = \dim(\mathcal{N}(T)) + \dim(\mathcal{C}(T))$.

*Proof.* Let $\mathbf{a}_1, \dots, \mathbf{a}_k$ be a basis of $\mathcal{N}(T)$, and extend it to a basis $\mathbf{a}_1, \dots, \mathbf{a}_k, \mathbf{b}_1, \dots, \mathbf{b}_r$ of $\mathcal{V}$ (an independent list extends to a basis, as in Chapter 6). We show that $T\mathbf{b}_1, \dots, T\mathbf{b}_r$ is a basis of $\mathcal{C}(T)$. *Spanning:* any $\mathbf{v} = \sum_i\alpha_i\mathbf{a}_i + \sum_j\beta_j\mathbf{b}_j$ has $T\mathbf{v} = \sum_j\beta_j\,T\mathbf{b}_j$, because $T\mathbf{a}_i = \mathbf{0}$. *Independence:* if $\sum_j\beta_j\,T\mathbf{b}_j = \mathbf{0}$, then $\sum_j\beta_j\mathbf{b}_j \in \mathcal{N}(T)$, so it equals $\sum_i\gamma_i\mathbf{a}_i$ for some weights. Then $\sum_i\gamma_i\mathbf{a}_i - \sum_j\beta_j\mathbf{b}_j = \mathbf{0}$, and independence of the full basis forces every $\beta_j$ (and $\gamma_i$) to be zero. So the rank is $r$, and $\dim(\mathcal{V}) = k + r$.

$\square$

**Example 22.17 (The derivative).** On $\mathcal{P}_3$, $\partial p = 0$ exactly for constants, so $\mathcal{N}(\partial)$ is spanned by $1$ and has dimension 1. The image is all of $\mathcal{P}_2$: any $a + bt + ct^2$ is the derivative of $at + bt^2/2 + ct^3/3$. Then $1 + 3 = 4 = \dim(\mathcal{P}_3)$.

The theorem needs $\mathcal{V}$ to be finite-dimensional. On the space of all polynomials, the derivative has a one-dimensional kernel and an image equal to the whole space.

### 22.3.1 The Adjoint

Chapter 9 showed that the transpose moves a matrix across a dot product, $(\mathbf{A}\mathbf{x})'\mathbf{y} = \mathbf{x}'(\mathbf{A}'\mathbf{y})$. A transformation between inner product spaces has such a partner.

**Definition 22.18 (Adjoint).** Let $\mathcal{V}$ and $\mathcal{W}$ be inner product spaces and $T: \mathcal{V} \to \mathcal{W}$ linear. An *adjoint* of $T$ is a linear transformation $T^{\ast}: \mathcal{W} \to \mathcal{V}$ with $\langle T\mathbf{v}, \mathbf{w}\rangle_{\mathcal{W}} = \langle\mathbf{v}, T^{\ast}\mathbf{w}\rangle_{\mathcal{V}}$ for all $\mathbf{v} \in \mathcal{V}$ and $\mathbf{w} \in \mathcal{W}$.

**Theorem 22.19 (Existence and uniqueness of the adjoint).** If $\mathcal{V}$ is finite-dimensional, the adjoint exists and is unique. For $T = (\mathbf{x} \mapsto \mathbf{A}\mathbf{x})$ with the dot products, $T^{\ast}$ is $\mathbf{y} \mapsto \mathbf{A}'\mathbf{y}$.

*Proof.* *Uniqueness.* If $S_1$ and $S_2$ are both adjoints, then $\langle\mathbf{v}, (S_1 - S_2)\mathbf{w}\rangle = 0$ for all $\mathbf{v}$. Taking $\mathbf{v} = (S_1 - S_2)\mathbf{w}$ gives $(S_1 - S_2)\mathbf{w} = \mathbf{0}$. *Existence.* Let $\mathbf{u}_1, \dots, \mathbf{u}_n$ be an orthogonal basis of $\mathcal{V}$ (Gram-Schmidt) and define $T^{\ast}\mathbf{w} = \sum_j \langle\mathbf{w}, T\mathbf{u}_j\rangle\,\mathbf{u}_j / \langle\mathbf{u}_j, \mathbf{u}_j\rangle$, which is linear in $\mathbf{w}$. For each basis vector, $\langle\mathbf{u}_i, T^{\ast}\mathbf{w}\rangle = \langle\mathbf{w}, T\mathbf{u}_i\rangle = \langle T\mathbf{u}_i, \mathbf{w}\rangle$, and linearity in the first slot extends this from the $\mathbf{u}_i$ to every $\mathbf{v}$. The matrix case is the statement $(\mathbf{A}\mathbf{x})'\mathbf{y} = \mathbf{x}'(\mathbf{A}'\mathbf{y})$ together with uniqueness.

$\square$

**Example 22.20 (The adjoint of evaluation).** Let $T: \mathcal{P}_2 \to \mathbb{R}$ be $T p = p(0)$ with the integral inner product on $\mathcal{P}_2$ and the ordinary product on $\mathbb{R}$. Then $T^{\ast}c = c\,k$ for the polynomial $k$ with $\langle p, k\rangle = p(0)$ for all $p$. The formula in the proof, with the basis $q_0, q_1, q_2$ of Example 22.11 and $Tq_j = q_j(0)$, gives

$$
k = \frac{q_0(0)}{2}\,q_0 + \frac{q_1(0)}{2/3}\,q_1 + \frac{q_2(0)}{8/45}\,q_2 = \frac{1}{2} + 0 - \frac{1/3}{8/45}\left(t^2 - \frac{1}{3}\right) = \frac{9}{8} - \frac{15}{8}\,t^2
$$

Check: $\langle 1, k\rangle = \tfrac{9}{4} - \tfrac{5}{4} = 1$, $\langle t, k\rangle = 0$, and $\langle t^2, k\rangle = \tfrac{3}{4} - \tfrac{3}{4} = 0$, matching $p(0)$ for $p = 1, t, t^2$.

---

## 22.4 The Four Fundamental Subspaces Revisited, and Inverses of Transformations

Chapter 9 gave the fundamental theorem of linear algebra for matrices: $\mathcal{N}(\mathbf{A}') = \mathcal{C}(\mathbf{A})^{\perp}$ and $\mathcal{C}(\mathbf{A}') = \mathcal{N}(\mathbf{A})^{\perp}$. The adjoint puts it in general form.

**Theorem 22.21 (Fundamental subspaces of a transformation).** Let $\mathcal{V}$ and $\mathcal{W}$ be finite-dimensional inner product spaces and $T: \mathcal{V} \to \mathcal{W}$ linear. Then $\mathcal{N}(T^{\ast}) = \mathcal{C}(T)^{\perp}$ and $\mathcal{C}(T^{\ast}) = \mathcal{N}(T)^{\perp}$. Consequently $\mathcal{V} = \mathcal{N}(T) \oplus \mathcal{C}(T^{\ast})$ and $\mathcal{W} = \mathcal{C}(T) \oplus \mathcal{N}(T^{\ast})$, each with orthogonal pieces, and $\operatorname{rank}(T^{\ast}) = \operatorname{rank}(T)$.

*Proof.* For $\mathbf{w} \in \mathcal{W}$: $T^{\ast}\mathbf{w} = \mathbf{0}$ if and only if $\langle\mathbf{v}, T^{\ast}\mathbf{w}\rangle = 0$ for all $\mathbf{v}$ (take $\mathbf{v} = T^{\ast}\mathbf{w}$ for the forward direction), if and only if $\langle T\mathbf{v}, \mathbf{w}\rangle = 0$ for all $\mathbf{v}$, if and only if $\mathbf{w} \perp \mathcal{C}(T)$. So $\mathcal{N}(T^{\ast}) = \mathcal{C}(T)^{\perp}$. The defining identity of $T^{\ast}$ also says that $T$ is the adjoint of $T^{\ast}$, and adjoints are unique, so $(T^{\ast})^{\ast} = T$. Applying the first result to $T^{\ast}$ gives $\mathcal{N}(T) = \mathcal{C}(T^{\ast})^{\perp}$, and taking orthogonal complements (using $(\mathcal{S}^{\perp})^{\perp} = \mathcal{S}$ from Section 22.2) gives $\mathcal{C}(T^{\ast}) = \mathcal{N}(T)^{\perp}$. The direct sums are $\mathcal{V} = \mathcal{S} \oplus \mathcal{S}^{\perp}$ for $\mathcal{S} = \mathcal{N}(T)$, and likewise in $\mathcal{W}$. Finally $\dim(\mathcal{C}(T^{\ast})) = \dim(\mathcal{V}) - \dim(\mathcal{N}(T)) = \dim(\mathcal{C}(T))$ by Theorem 22.16.

$\square$

In Example 22.20, $\mathcal{N}(T) = \operatorname{span}\{t, t^2\}$ and $\mathcal{C}(T^{\ast})$ is spanned by $k$, which is orthogonal to $t$ and $t^2$.

### 22.4.1 Inverses

A transformation $T$ is *invertible* if some function $T^{-1}: \mathcal{W} \to \mathcal{V}$ satisfies $T^{-1}T\mathbf{v} = \mathbf{v}$ and $T\,T^{-1}\mathbf{w} = \mathbf{w}$, which means $T$ is one-to-one and onto.

**Theorem 22.22 (Invertible transformations).** (a) $T$ is invertible if and only if $\mathcal{N}(T) = \{\mathbf{0}\}$ and $\mathcal{C}(T) = \mathcal{W}$, and then $T^{-1}$ is linear. (b) If $\dim(\mathcal{V}) = \dim(\mathcal{W})$ is finite, either condition alone is enough. (c) Two finite-dimensional spaces are isomorphic (there is an invertible transformation between them) if and only if they have the same dimension.

*Proof.* (a) $T\mathbf{u} = T\mathbf{v}$ means $T(\mathbf{u} - \mathbf{v}) = \mathbf{0}$, so $T$ is one-to-one exactly when the kernel is $\{\mathbf{0}\}$, and onto means the image is $\mathcal{W}$. The inverse is linear because $T(c\,T^{-1}\mathbf{w}_1 + d\,T^{-1}\mathbf{w}_2) = c\mathbf{w}_1 + d\mathbf{w}_2$, so applying $T^{-1}$ gives $T^{-1}(c\mathbf{w}_1 + d\mathbf{w}_2) = c\,T^{-1}\mathbf{w}_1 + d\,T^{-1}\mathbf{w}_2$. (b) By Theorem 22.16, $\dim(\mathcal{N}(T)) = 0$ if and only if $\dim(\mathcal{C}(T)) = \dim(\mathcal{V}) = \dim(\mathcal{W})$, and a subspace of $\mathcal{W}$ with full dimension is $\mathcal{W}$. (c) If $\dim(\mathcal{V}) = \dim(\mathcal{W}) = n$, the composite of the coordinate maps $\mathcal{V} \to \mathbb{R}^n \to \mathcal{W}$ is invertible by Theorem 22.4(b). Conversely an invertible $T$ sends a basis of $\mathcal{V}$ to a basis of $\mathcal{W}$ (one-to-one keeps independence, onto keeps spanning).

$\square$

So every $n$-dimensional space is $\mathbb{R}^n$ in disguise. What distinguishes them is extra structure, such as an inner product.

**Example 22.23 (Solving $p + \partial p = q$).** On $\mathcal{P}_n$ the derivative lowers degree, so $\partial^{n+1} = 0$. Then $(I + \partial)(I - \partial + \partial^2 - \cdots + (-1)^n\partial^n) = I + (-1)^n\partial^{n+1} = I$, so $I + \partial$ is invertible with inverse $\sum_{k=0}^{n}(-\partial)^k$. For $q = t^2$ the solution of $p + \partial p = t^2$ is $p = q - \partial q + \partial^2 q = t^2 - 2t + 2$. Check: $p + \partial p = t^2 - 2t + 2 + 2t - 2 = t^2$.

In infinite dimensions Theorem 22.22(b) fails: on all polynomials, $\partial$ is onto but not one-to-one, and integration from 0 is one-to-one but not onto.

---

## 22.5 Linear Transformations and Matrices, Change of Basis, Equivalence, and Similarity

Now the transformation comes first, and its matrix depends on the bases we pick.

**Definition 22.24 (The matrix of a transformation).** Let $T: \mathcal{V} \to \mathcal{W}$ be linear, $\mathcal{B} = (\mathbf{b}_1, \dots, \mathbf{b}_n)$ a basis of $\mathcal{V}$, and $\mathcal{F}$ a basis of $\mathcal{W}$ with $m$ vectors. The matrix of $T$ is the $m \times n$ matrix $[T]_{\mathcal{F},\mathcal{B}}$ whose $j$th column is $[T\mathbf{b}_j]_{\mathcal{F}}$. When $\mathcal{V} = \mathcal{W}$ and $\mathcal{F} = \mathcal{B}$ we write $[T]_{\mathcal{B}}$.

**Theorem 22.25 (The matrix does what $T$ does).** For every $\mathbf{v} \in \mathcal{V}$, $[T\mathbf{v}]_{\mathcal{F}} = [T]_{\mathcal{F},\mathcal{B}}\,[\mathbf{v}]_{\mathcal{B}}$. For $S: \mathcal{W} \to \mathcal{X}$ with basis $\mathcal{H}$ of $\mathcal{X}$, $[ST]_{\mathcal{H},\mathcal{B}} = [S]_{\mathcal{H},\mathcal{F}}[T]_{\mathcal{F},\mathcal{B}}$.

*Proof.* Write $\mathbf{v} = \sum_j c_j\mathbf{b}_j$. Coordinates respect sums and scaling, so $[T\mathbf{v}]_{\mathcal{F}} = \sum_j c_j[T\mathbf{b}_j]_{\mathcal{F}}$, which is the matrix times $\mathbf{c}$. For the product, $[ST\mathbf{v}]_{\mathcal{H}} = [S]_{\mathcal{H},\mathcal{F}}[T\mathbf{v}]_{\mathcal{F}} = [S]_{\mathcal{H},\mathcal{F}}[T]_{\mathcal{F},\mathcal{B}}[\mathbf{v}]_{\mathcal{B}}$. A matrix $\mathbf{M}$ with $[ST\mathbf{v}]_{\mathcal{H}} = \mathbf{M}[\mathbf{v}]_{\mathcal{B}}$ for all $\mathbf{v}$ is unique (take $\mathbf{v}$ to be each $\mathbf{b}_j$), which gives the claim.

$\square$

Matrix multiplication is composition of transformations in coordinates.

**Example 22.26 (The derivative as a matrix).** Take $\partial: \mathcal{P}_3 \to \mathcal{P}_2$ with the monomial bases $(1, t, t^2, t^3)$ and $(1, t, t^2)$. The images of the basis vectors are $0, 1, 2t, 3t^2$, with coordinates $(0,0,0)'$, $(1,0,0)'$, $(0,2,0)'$, $(0,0,3)'$. So

$$
[\partial]_{\mathcal{F},\mathcal{B}} = \begin{bmatrix} 0 & 1 & 0 & 0 \\ 0 & 0 & 2 & 0 \\ 0 & 0 & 0 & 3 \end{bmatrix}
$$

This matrix has rank 3 and a null space spanned by $(1,0,0,0)'$, the coordinates of the constant polynomial. Rank-nullity reads $3 + 1 = 4$ again, now as a statement about a $3 \times 4$ matrix. Differentiating $5 - t + 2t^2 + 4t^3$ is the product of this matrix with $(5, -1, 2, 4)'$, which gives $(-1, 4, 12)'$, the polynomial $-1 + 4t + 12t^2$. On $\mathcal{P}_3 \to \mathcal{P}_3$ the matrix is the same with a zero row appended.

**Theorem 22.27 (Change of basis).** Let $\mathcal{B}_1, \mathcal{B}_2$ be bases of $\mathcal{V}$ and $\mathcal{F}_1, \mathcal{F}_2$ bases of $\mathcal{W}$. Let $\mathbf{S}$ be the matrix whose $j$th column is the $\mathcal{B}_1$-coordinate vector of the $j$th vector of $\mathcal{B}_2$, and let $\mathbf{R}$ be the same for $\mathcal{F}_2$ in $\mathcal{F}_1$. Both are invertible, and

$$
[T]_{\mathcal{F}_2,\mathcal{B}_2} = \mathbf{R}^{-1}\,[T]_{\mathcal{F}_1,\mathcal{B}_1}\,\mathbf{S}
$$

*Proof.* By the proof of Theorem 22.4(a) and linearity of coordinates, $[\mathbf{v}]_{\mathcal{B}_1} = \mathbf{S}[\mathbf{v}]_{\mathcal{B}_2}$ and $[\mathbf{w}]_{\mathcal{F}_1} = \mathbf{R}[\mathbf{w}]_{\mathcal{F}_2}$. The matrices are invertible because going from the second basis back to the first is the same construction in the other direction. Then

$$
[T\mathbf{v}]_{\mathcal{F}_2} = \mathbf{R}^{-1}[T\mathbf{v}]_{\mathcal{F}_1} = \mathbf{R}^{-1}[T]_{\mathcal{F}_1,\mathcal{B}_1}[\mathbf{v}]_{\mathcal{B}_1} = \mathbf{R}^{-1}[T]_{\mathcal{F}_1,\mathcal{B}_1}\mathbf{S}\,[\mathbf{v}]_{\mathcal{B}_2}
$$

and by uniqueness (as in the proof of Theorem 22.25) the matrix in front of $[\mathbf{v}]_{\mathcal{B}_2}$ is $[T]_{\mathcal{F}_2,\mathcal{B}_2}$.

$\square$

**Definition 22.28 (Equivalent and similar matrices).** Two $m \times n$ matrices $\mathbf{A}$ and $\mathbf{B}$ are *equivalent* if $\mathbf{B} = \mathbf{R}^{-1}\mathbf{A}\mathbf{S}$ for invertible $\mathbf{R}$ ($m \times m$) and $\mathbf{S}$ ($n \times n$). Two square matrices are *similar* if $\mathbf{B} = \mathbf{S}^{-1}\mathbf{A}\mathbf{S}$ for one invertible $\mathbf{S}$, as in Chapter 6.

By Theorem 22.27, two matrices of one transformation $T: \mathcal{V} \to \mathcal{W}$ are equivalent. For a transformation of a space to itself, using the same basis at both ends, two matrices of $T$ are similar.

**Example 22.29 (A new basis for the derivative).** On $\mathcal{P}_2$ let $\mathcal{B}_1$ be the monomial basis and $\mathcal{B}_2 = (1, t, t^2/2)$. The matrix of $\partial$ in $\mathcal{B}_1$ is $\mathbf{A} = \begin{bmatrix} 0 & 1 & 0 \\ 0 & 0 & 2 \\ 0 & 0 & 0 \end{bmatrix}$ and the change of basis matrix is $\mathbf{S} = \operatorname{diag}(1, 1, \tfrac{1}{2})$. Then

$$
\mathbf{A}\mathbf{S} = \begin{bmatrix} 0 & 1 & 0 \\ 0 & 0 & 1 \\ 0 & 0 & 0 \end{bmatrix}, \qquad \mathbf{S}^{-1}\mathbf{A}\mathbf{S} = \begin{bmatrix} 0 & 1 & 0 \\ 0 & 0 & 1 \\ 0 & 0 & 0 \end{bmatrix}
$$

since the third row of $\mathbf{A}\mathbf{S}$ is zero. In this basis $\partial$ sends each basis vector to the previous one: $\partial(t^2/2) = t$. The same pattern holds on $\mathcal{P}_n$ with the basis $t^k/k!$, where the matrix is a Jordan block with eigenvalue 0 (Chapter 19).

What do two similar matrices share? Anything that describes $T$ and not the coordinates: the rank, the trace (since $\operatorname{tr}(\mathbf{S}^{-1}\mathbf{A}\mathbf{S}) = \operatorname{tr}(\mathbf{A}\mathbf{S}\mathbf{S}^{-1}) = \operatorname{tr}(\mathbf{A})$ by the cyclic property of the trace), the determinant, and the eigenvalues (Chapters 14 and 15). So $\operatorname{tr}(T)$, $\det(T)$, and the eigenvalues of $T: \mathcal{V} \to \mathcal{V}$ are well defined, with no basis chosen. The derivative on $\mathcal{P}_n$ has trace 0 and the single eigenvalue 0.

**Theorem 22.30 (Equivalence is decided by rank).** Two $m \times n$ matrices are equivalent if and only if they have the same rank.

*Proof.* Multiplying by invertible matrices does not change the rank (Chapter 7). Conversely, a matrix of rank $r$ is equivalent to the rank-normal form $\begin{bmatrix}\mathbf{I}_r & \mathbf{O} \\ \mathbf{O} & \mathbf{O}\end{bmatrix}$ by the rank-normal form theorem of Chapter 7, and equivalence is a symmetric and transitive relation, so two matrices of rank $r$ are equivalent to each other.

$\square$

Equivalence is coarse: only the rank survives, because the two bases are chosen independently. Similarity is much finer, because one basis serves both ends. Chapters 15 and 19 describe what survives.

**Theorem 22.31 (The matrix of the adjoint).** With Gram matrices $\mathbf{G}_{\mathcal{B}}$ and $\mathbf{G}_{\mathcal{F}}$ of the two bases, $[T^{\ast}]_{\mathcal{B},\mathcal{F}} = \mathbf{G}_{\mathcal{B}}^{-1}\,[T]_{\mathcal{F},\mathcal{B}}'\,\mathbf{G}_{\mathcal{F}}$. If both bases are orthonormal, $[T^{\ast}]_{\mathcal{B},\mathcal{F}} = [T]_{\mathcal{F},\mathcal{B}}'$.

*Proof.* Put $\mathbf{M} = [T]_{\mathcal{F},\mathcal{B}}$ and $\mathbf{N} = [T^{\ast}]_{\mathcal{B},\mathcal{F}}$. Using $\langle\mathbf{u}, \mathbf{v}\rangle = [\mathbf{u}]'\mathbf{G}[\mathbf{v}]$, the left side of $\langle T\mathbf{v}, \mathbf{w}\rangle = \langle\mathbf{v}, T^{\ast}\mathbf{w}\rangle$ is $[\mathbf{v}]_{\mathcal{B}}'\mathbf{M}'\mathbf{G}_{\mathcal{F}}[\mathbf{w}]_{\mathcal{F}}$ and the right side is $[\mathbf{v}]_{\mathcal{B}}'\mathbf{G}_{\mathcal{B}}\mathbf{N}[\mathbf{w}]_{\mathcal{F}}$. These agree for all coordinate vectors, so $\mathbf{M}'\mathbf{G}_{\mathcal{F}} = \mathbf{G}_{\mathcal{B}}\mathbf{N}$. For orthonormal bases the Gram matrices are identity matrices.

$\square$

So the adjoint is the transpose only in orthonormal coordinates. In the monomial basis, the adjoint of $\partial$ on $\mathcal{P}_3$ is $\mathbf{G}^{-1}[\partial]'\mathbf{G}$ with $\mathbf{G}$ the Gram matrix of Section 22.2, which Section 22.7 checks.

---

## 22.6 Hilbert Spaces: The Finite-Dimensional Picture and What Changes in Infinite Dimensions

Section 22.2 made best approximation by projection a theorem in any inner product space. Taking an orthogonal basis of the whole space, or of a subspace, gives the two classical identities for expansions.

**Corollary 22.32 (Bessel and Parseval).** Let $\mathbf{u}_1, \dots, \mathbf{u}_k$ be nonzero, mutually orthogonal vectors in an inner product space, and let $\mathbf{v}$ be any vector. Then

$$
\sum_{j=1}^{k}\frac{\langle\mathbf{v}, \mathbf{u}_j\rangle^2}{\langle\mathbf{u}_j, \mathbf{u}_j\rangle} \le \lVert\mathbf{v}\rVert^2 \qquad \text{(Bessel's inequality)}
$$

and the gap is the squared distance from $\mathbf{v}$ to $\operatorname{span}\{\mathbf{u}_1, \dots, \mathbf{u}_k\}$. If the $\mathbf{u}_j$ are a basis of the whole space, equality holds for every $\mathbf{v}$ (Parseval's identity), and then $\mathbf{v} = \sum_j (\langle\mathbf{v}, \mathbf{u}_j\rangle/\langle\mathbf{u}_j, \mathbf{u}_j\rangle)\mathbf{u}_j$.

*Proof.* The left side is $\lVert\mathbf{p}\rVert^2$ for the projection $\mathbf{p}$ onto the span, so Theorem 22.10(c) gives the identity $\lVert\mathbf{v}\rVert^2 = \text{left side} + \lVert\mathbf{v} - \mathbf{p}\rVert^2$. If the $\mathbf{u}_j$ span the whole space, then $\mathbf{p} = \mathbf{v}$ and the gap is zero.

$\square$

For orthonormal vectors the denominators are 1 and Parseval reads $\lVert\mathbf{v}\rVert^2 = \sum_j\langle\mathbf{v}, \mathbf{q}_j\rangle^2$: the squared length is the sum of squared coordinates, as in $\mathbb{R}^n$. For $f(t) = \lvert t\rvert$ on $[-1,1]$, Example 22.12 is Bessel for $q_0, q_1, q_2$: the sum is $\tfrac{21}{32}$ and the gap, $\tfrac{1}{96}$, is the squared distance to $\mathcal{P}_2$. Each added $q_k$ moves the sum closer to $\lVert f\rVert^2 = \tfrac{2}{3}$.

Nothing here required finite dimension, only finitely many vectors $\mathbf{u}_j$. In statistics, infinite-dimensional Hilbert spaces arise whenever we work with all finite-variance random variables (where $\operatorname{E}[UV]$ acts like an inner product and conditional expectation is orthogonal projection) or with smooth curves in functional data analysis. With infinitely many orthogonal vectors, three things change; we state them without proof and without the measure theory that a full account needs.

- **Completeness.** A *Hilbert space* is an inner product space in which every sequence whose terms get arbitrarily close to each other converges to a vector of the space. Every finite-dimensional inner product space is a Hilbert space. $C[-1,1]$ with the integral inner product is not: continuous functions can converge, in the norm $\lVert f - g\rVert$, to a function with a jump (such as a step function). Completing the space by adding those limits gives $L^2[-1,1]$, the Hilbert space of square-integrable functions (defined with the Lebesgue integral, which handles jumps and limits cleanly). Another standard example is the space $\ell^2$ of sequences with $\sum_i x_i^2 < \infty$.
- **Bases and expansions.** In an infinite-dimensional Hilbert space, an orthogonal list is a *basis* when Parseval's identity holds for every vector, and the expansion $\mathbf{v} = \sum_{j=1}^{\infty}(\cdots)\mathbf{u}_j$ is a limit in the norm, not a finite sum. Bessel's inequality can be strict. In $\ell^2$ the vectors $\mathbf{e}_2, \mathbf{e}_3, \dots$ are orthonormal, but for $\mathbf{x} = \mathbf{e}_1$ every inner product is 0 while $\lVert\mathbf{x}\rVert = 1$. For the polynomials, the Legendre polynomials $q_0, q_1, q_2, \dots$ of Example 22.11 are an orthogonal basis of $L^2[-1,1]$. The reason is that polynomials can approximate any continuous function uniformly on a closed interval (the Weierstrass theorem), and continuous functions are *dense* in $L^2$ (every $L^2$ function can be approximated arbitrarily closely in $\lVert\cdot\rVert$ by a continuous one). So for $f = \lvert t\rvert$ the partial sums in Parseval's identity increase to $\tfrac{2}{3}$, and the error of the best polynomial fit goes to zero as the degree grows (Figure 22.2).
- **Projection and adjoints need care.** The projection theorem holds for a *closed* subspace, one that contains the limits of its convergent sequences. Finite-dimensional subspaces are always closed. For other subspaces, $\mathcal{S}^{\perp\perp}$ is the closure of $\mathcal{S}$ (the subspace together with all limits of its sequences). A linear transformation need not have an adjoint: the adjoint exists for *bounded* transformations (those with $\lVert Tv\rVert \le C\lVert v\rVert$ for some constant $C$, i.e., finite operator norm as in Chapter 21), and the derivative is not bounded, since $\partial t^k = kt^{k-1}$ has a norm that grows with $k$ relative to $\lVert t^k\rVert$. Rank-nullity has no meaning when dimensions are infinite. The spectral theorem of Chapter 16 and the singular value decomposition of Chapter 18 have infinite-dimensional versions for *compact* transformations (operators approximated by finite-rank ones, which is a different notion from compact sets in $\mathbb{R}^n$), stated here without proof.

![Figure 22.2. Left: $f(t) = \lvert t\rvert$ (black) and its orthogonal projections onto $\mathcal{P}_2$ (blue, the curve $\tfrac{3}{16} + \tfrac{15}{16}t^2$ of Example 22.12) and $\mathcal{P}_6$ (orange). Right: the partial sums $\sum_{k \le n}\langle f, q_k\rangle^2/\langle q_k, q_k\rangle$ against the degree $n$, rising toward $\lVert f\rVert^2 = \tfrac{2}{3}$ (dashed), as Bessel and Parseval say. The sum is flat from an even degree to the next odd one because $\lvert t\rvert$ is even and so is orthogonal to the odd $q_k$.](../figures/ch22/fig_22_2_projection.png)

---

## 22.7 Python Lab: Polynomials as Vectors, and the Matrix of the Derivative

We store a polynomial of degree at most $n$ as its coefficient array of length $n + 1$, with entry $j$ the coefficient of $t^j$. This is the coordinate vector in the monomial basis of Theorem 22.4.

### 22.7.1 Polynomials as Vectors, and the Integral Inner Product

```python
import numpy as np
from numpy.polynomial import polynomial as P

np.set_printoptions(precision=4, suppress=True)

p = np.array([1.0, -2.0, 0.0, 3.0])      # 1 - 2t + 3t^3
q = np.array([0.0, 1.0, 4.0, 0.0])       # t + 4t^2
print(p + q, 5 * p)                      # vector operations are array ops
print(P.polyval(2.0, p + q), P.polyval(2.0, p) + P.polyval(2.0, q))

def gram_mono(n):
    """Gram matrix of 1, t, ..., t^n under the integral on [-1, 1]."""
    s = np.arange(n + 1)[:, None] + np.arange(n + 1)[None, :]
    return np.where(s % 2 == 0, 2.0 / (s + 1), 0.0)

def ip(p, q):
    return p @ gram_mono(len(p) - 1) @ q

def angle(p, q):
    c = ip(p, q) / np.sqrt(ip(p, p) * ip(q, q))
    return np.degrees(np.arccos(c))

I4 = np.eye(4)            # rows: coefficient vectors of 1, t, t^2, t^3
print(angle(I4[0], I4[1]), angle(I4[0], I4[2]))
print(np.degrees(np.arccos(np.sqrt(5) / 3)))

def gram_schmidt(B):
    U = []
    for b in B:
        u = b.copy()
        for w in U:
            u = u - ip(b, w) / ip(w, w) * w
        U.append(u)
    return np.array(U)

Q = gram_schmidt(I4)
print(Q)
M = Q @ gram_mono(3) @ Q.T
print(np.allclose(M, np.diag(np.diag(M))), np.diag(M))
```

Adding polynomials is adding arrays, and evaluation respects the sum. The angle between $1$ and $t$ is $90^{\circ}$ and between $1$ and $t^2$ is about $41.8^{\circ}$, matching Example 22.9. The rows of `Q` are the coefficients of $q_0, \dots, q_3$ of Example 22.11 ($t^2 - 0.3333$ and $t^3 - 0.6t$), and the diagonal of the matrix `M` holds $\lVert q_k\rVert^2 = 2$, $0.6667$, $0.1778$, $0.0457$, which are $2$, $\tfrac{2}{3}$, $\tfrac{8}{45}$, $\tfrac{8}{175}$. The off-diagonal entries vanish.

### 22.7.2 The Matrix of the Derivative

```python
def deriv(p):
    return np.append(P.polyder(p), 0.0)      # derivative, kept in P_3

Dm = np.column_stack([deriv(e) for e in I4])  # column j: image of t^j
print(Dm)
c = np.array([5.0, -1.0, 2.0, 4.0])
print(Dm @ c, deriv(c))
print(np.linalg.matrix_power(Dm, 4).any())    # False: D^4 = 0

S = np.diag([1.0, 1.0, 0.5, 1.0 / 6.0])       # basis 1, t, t^2/2, t^3/6
print(np.linalg.inv(S) @ Dm @ S)

G = gram_mono(3)
Dadj = np.linalg.solve(G, Dm.T @ G)           # Theorem 22.31
rng = np.random.default_rng(22)
u, v = rng.normal(size=4), rng.normal(size=4)
print(ip(Dm @ u, v), ip(u, Dadj @ v))
```

The matrix `Dm` is the $4 \times 4$ version of Example 22.26. Applying it to $(5, -1, 2, 4)'$ gives $(-1, 4, 12, 0)'$, the same as differentiating. The fourth power is zero, as $\partial^4 = 0$ on $\mathcal{P}_3$. In the basis $t^k/k!$ the matrix has ones on the superdiagonal, as in Example 22.29. The last line checks Theorem 22.31: $\langle\partial u, v\rangle$ equals $\langle u, \partial^{\ast}v\rangle$ for the matrix $\mathbf{G}^{-1}\mathbf{D}'\mathbf{G}$, with $\mathbf{D}$ the matrix `Dm`. The transpose $\mathbf{D}'$ alone would not give this, because the monomials are not orthonormal.

### 22.7.3 Approximating a Function Through the Gram Matrix

The projection of $f$ onto $\mathcal{P}_n$ has coefficients $\mathbf{c}$ in the monomial basis that satisfy $\mathbf{G}\mathbf{c} = \mathbf{b}$, with $b_k = \langle f, t^k\rangle$. These are the normal equations of Chapter 10 with $\mathbf{G}$ in place of $\mathbf{X}'\mathbf{X}$. For $f = \lvert t\rvert$ we have $b_k = 2/(k + 2)$ for even $k$ and $0$ for odd $k$, and $\lVert f\rVert^2 = \tfrac{2}{3}$.

```python
def moments(n):
    k = np.arange(n + 1)
    return np.where(k % 2 == 0, 2.0 / (k + 2), 0.0)   # <|t|, t^k>

for n in [2, 4, 6, 8, 10]:
    Gn, b = gram_mono(n), moments(n)
    c = np.linalg.solve(Gn, b)
    err = np.sqrt(2.0 / 3.0 - b @ c)       # Theorem 22.10(c)
    print(n, np.linalg.cond(Gn), err)
    if n == 2:
        print(c)

Qn = gram_schmidt(np.eye(11))              # orthogonal basis of P_10
nq = np.einsum('ij,jk,ik->i', Qn, gram_mono(10), Qn)    # <q_k, q_k>
cq = (Qn @ moments(10)) / nq               # coefficients in the q basis
print(np.allclose(Qn.T @ cq, c))           # same projection, new basis
print(np.cumsum(cq**2 * nq))               # Bessel partial sums

t = np.linspace(-1, 1, 2000)               # simulated regression data
y = np.abs(t) + 0.1 * rng.normal(size=t.size)
X = np.vander(t, 3, increasing=True)       # columns 1, t, t^2
print(np.linalg.lstsq(X, y, rcond=None)[0])
```

For $n = 2$ the coefficients are $(0.1875, 0, 0.9375)$ and the error is $\sqrt{1/96} \approx 0.102$, as in Example 22.12. As the degree grows the error falls, from 0.102 at $n = 2$ to 0.017 at $n = 10$, while the condition number of the Gram matrix grows from 14 to about $9.4 \times 10^{6}$: this is the ill-conditioning of the monomial basis, the same effect as a collinear design matrix in Chapter 7. In the orthogonal basis the Gram matrix is diagonal, so the coefficients `cq` come from division, and the check shows that both bases give the same projection.The Bessel partial sums rise from $0.5$ through $0.6562$ at degree 2 to $0.6664$ at degree 10, toward $\tfrac{2}{3} = 0.6667$, slowly because $\lvert t\rvert$ has a corner at 0. The last line fits the quadratic to 2000 simulated points with noise of standard deviation 0.1 around $\lvert t\rvert$. The fitted coefficients, $(0.1849, 0.0011, 0.9466)$, are close to the projection $(0.1875, 0, 0.9375)$, as the statistics link of Section 22.2 predicts.

### 22.7.4 Drawing the Figures

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

Path("figures/ch22").mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GRAY = "#1f77b4", "#d95f02", "#666666"
tt = np.linspace(-1, 1, 400)

fig, ax = plt.subplots(figsize=(5.5, 4))
for k, col in zip(range(4), [GRAY, BLUE, ORANGE, "black"]):
    vals = P.polyval(tt, Q[k]) / P.polyval(1.0, Q[k])
    ax.plot(tt, vals, color=col, label=f"$q_{k}$")
ax.axhline(0, color="lightgray", lw=0.8)
ax.set_xlabel("$t$")
ax.set_ylabel("$q_k(t) / q_k(1)$")
ax.legend()
fig.tight_layout()
fig.savefig("figures/ch22/fig_22_1_orthogonal_polynomials.png", dpi=150)
plt.close(fig)

def project_abs(n):
    return P.polyval(tt, np.linalg.solve(gram_mono(n), moments(n)))

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
axes[0].plot(tt, np.abs(tt), color="black", label="$|t|$")
axes[0].plot(tt, project_abs(2), color=BLUE, label="$\\mathcal{P}_2$")
axes[0].plot(tt, project_abs(6), color=ORANGE, label="$\\mathcal{P}_6$")
axes[0].set_xlabel("$t$")
axes[0].legend()
cq10 = np.cumsum(cq**2 * nq)
axes[1].plot(range(11), cq10, "o-", color=BLUE)
axes[1].axhline(2.0 / 3.0, color=GRAY, ls="--")
axes[1].set_xlabel("degree $n$")
axes[1].set_ylabel("Bessel partial sum")
fig.tight_layout()
fig.savefig("figures/ch22/fig_22_2_projection.png", dpi=150)
plt.close(fig)
```

---

## Exercises

### Math Exercises

#### Warm-Up

**22.1.** Decide which of these are subspaces of the given space, and find the dimension of each one that is. (a) $\{p \in \mathcal{P}_3 : p(1) = 0\}$. (b) $\{p \in \mathcal{P}_3 : p(0) = 1\}$. (c) the symmetric matrices in $\mathbb{R}^{2 \times 2}$. (d) the invertible matrices in $\mathbb{R}^{2 \times 2}$.

**22.2.** Find the coordinate vector of $p(t) = 3 - 2t + t^2$ in the basis $\mathcal{B} = (1, t - 1, (t-1)^2)$ of $\mathcal{P}_2$. Show that $\mathcal{B}$ is a basis.

**22.3.** On $C[-1,1]$ with the integral inner product, compute $\langle 1 + t, 1 - t\rangle$, the two norms, and the angle between $1 + t$ and $1 - t$.

**22.4.** Find the matrix of $\partial: \mathcal{P}_2 \to \mathcal{P}_1$ in the monomial bases. State its kernel and image, and verify rank-nullity.

**22.5.** Which of these are linear transformations? (a) $p \mapsto p(2)$ on $\mathcal{P}_3$. (b) $p \mapsto p(2)^2$ on $\mathcal{P}_3$. (c) $\mathbf{A} \mapsto \mathbf{A} + \mathbf{A}'$ on $\mathbb{R}^{2 \times 2}$. (d) $f \mapsto \int_0^1 f(t)\,dt$ on $C[0,1]$.

#### Core

**22.6.** (a) Prove the parallelogram law $\lVert\mathbf{u} + \mathbf{v}\rVert^2 + \lVert\mathbf{u} - \mathbf{v}\rVert^2 = 2\lVert\mathbf{u}\rVert^2 + 2\lVert\mathbf{v}\rVert^2$ in any inner product space. (b) For $f = 1$ and $g = t$ in $C[0,1]$, with $\lVert f\rVert_{\max} = \max_{0 \le t \le 1}\lvert f(t)\rvert$, show the law fails, so this norm does not come from an inner product.

**22.7.** Apply Gram-Schmidt to $1, t, t^2$ in $\mathcal{P}_2$ with $\langle f, g\rangle = \int_0^1 f(t)g(t)\,dt$. Verify that the three results are orthogonal.

**22.8.** Find the polynomial $a + bt$ minimizing $\int_{-1}^{1}(t^3 - a - bt)^2\,dt$, and the minimum value. Compare the value with $\lVert q_3\rVert^2$ from Example 22.11 and explain.

**22.9.** Let $T: \mathbb{R}^{2 \times 2} \to \mathbb{R}^{2 \times 2}$ be $T(\mathbf{A}) = \mathbf{A} - \mathbf{A}'$. Find $\mathcal{N}(T)$ and $\mathcal{C}(T)$ with bases and verify rank-nullity. Check that $\mathcal{N}(T)$ and $\mathcal{C}(T)$ are orthogonal under $\langle\mathbf{A}, \mathbf{B}\rangle = \operatorname{tr}(\mathbf{A}'\mathbf{B})$.

**22.10.** Show that if $\mathcal{N}(T) = \{\mathbf{0}\}$, then $T$ sends every independent list to an independent list. Deduce that a linear transformation between finite-dimensional spaces of the same dimension is one-to-one if and only if it is onto.

**22.11.** Let $S: \mathcal{W} \to \mathcal{X}$ and $T: \mathcal{V} \to \mathcal{W}$ be linear between finite-dimensional inner product spaces. Prove $(ST)^{\ast} = T^{\ast}S^{\ast}$. If $T$ is invertible, prove $(T^{-1})^{\ast} = (T^{\ast})^{-1}$.

**22.12.** Let $T: \mathcal{P}_2 \to \mathcal{P}_2$ be $(Tp)(t) = p(t + 1)$. (a) Find its matrix $\mathbf{A}$ in the monomial basis. (b) Find the matrix of $T^{-1}$, the shift $p(t) \mapsto p(t - 1)$, and verify that the product is $\mathbf{I}$. (c) Show that $\mathbf{A}$ and the matrix $\mathbf{A}_2$ of $T$ in the basis $(1, t - 1, (t-1)^2)$ are similar, and find $\mathbf{A}_2$ using Theorem 22.27.

#### Stretch

**22.13.** Let $T: \mathcal{P}_1 \to \mathcal{P}_1$ be $T(a + bt) = b$ (the derivative) with the integral inner product on $[-1,1]$. Use Theorem 22.31 to find the matrix of $T^{\ast}$ in the monomial basis, write $T^{\ast}(a + bt)$ explicitly, and verify $\langle T p, q\rangle = \langle p, T^{\ast}q\rangle$ for $p = t$, $q = 1$ and for $p = 1 + t$, $q = 2 - t$.

**22.14.** Show that $\partial: \mathcal{P}_n \to \mathcal{P}_n$ has no eigenvalue other than 0 (an eigenvector is a nonzero $p$ with $\partial p = \lambda p$), find its eigenspace for $\lambda = 0$, and deduce that no basis of $\mathcal{P}_n$ makes the matrix of $\partial$ diagonal when $n \ge 1$.

**22.15.** In $\ell^2$ let $\mathbf{x} = (1, \tfrac12, \tfrac14, \tfrac18, \dots)'$. Compute $\lVert\mathbf{x}\rVert^2$. For the orthonormal list $\mathbf{e}_2, \mathbf{e}_3, \dots$, compute the Bessel sum and the squared distance from $\mathbf{x}$ to the closed span of that list, and check that the two add to $\lVert\mathbf{x}\rVert^2$.

**22.16.** Let $t_1, \dots, t_n$ be distinct with $n \ge 3$, and define $\langle p, q\rangle = \sum_i p(t_i)q(t_i)$ on $\mathcal{P}_2$. (a) Prove this is an inner product. (b) Show its Gram matrix in the monomial basis is $\mathbf{X}'\mathbf{X}$, with $\mathbf{X}$ having rows $(1, t_i, t_i^2)$. (c) Show that for data $y_i$, the vector of fitted values of least squares regression on $1, t, t^2$ is $(p(t_1), \dots, p(t_n))'$ for the polynomial $p$ with $\langle p, q\rangle = \langle y, q\rangle$ for all $q \in \mathcal{P}_2$, where $\langle y, q\rangle = \sum_i y_iq(t_i)$.

### Coding Exercises

**22.C1.** Using `gram_mono` from the lab, print the condition number of the Gram matrix of $1, t, \dots, t^n$ on $[-1,1]$ for $n = 1, \dots, 12$, and the same for the matrix on $[0,1]$, whose entries are $1/(i + j + 1)$. Plot both on a log scale against $n$. State which grows faster, and what that says about computing a polynomial approximation through the monomial basis.

**22.C2.** Run Gram-Schmidt on $1, t, \dots, t^5$ with the integral inner product on $[-1,1]$. Compare each result with the Legendre polynomial from `np.polynomial.legendre.leg2poly`, after dividing both by their value at $t = 1$. Print the largest difference. State what the comparison shows.

**22.C3.** Simulate $y_i = \sin(2t_i) + 0.1\,\varepsilon_i$ at 200 equally spaced points of $[-1,1]$, with `rng = np.random.default_rng(5)` and standard normal $\varepsilon_i$. Fit a polynomial of degree 8 by (a) the normal equations $\mathbf{X}'\mathbf{X}\boldsymbol{\beta} = \mathbf{X}'\mathbf{y}$ in the monomial basis, and (b) `np.linalg.lstsq` in the basis of Legendre polynomials evaluated at the $t_i$ (use `np.polynomial.legendre.legvander`). Print the largest difference between the two sets of fitted values and the condition numbers of the two design matrices' cross-product matrices. Explain the result.

---

## What Comes Next

Chapter 23 returns to data. It brings the regression thread and the covariance and principal components thread together through random vectors, using only means and covariances. The Gauss-Markov argument that ordinary least squares is best among linear unbiased estimators is a projection argument in the same geometric spirit as this chapter.
