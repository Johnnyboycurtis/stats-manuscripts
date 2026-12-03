# Appendix B: Proofs and Complex Numbers

This appendix collects two kinds of background that the main chapters use without stopping to explain: the standard patterns of mathematical proof, and the arithmetic of complex numbers and complex vectors. Read Sections B.1 and B.2 alongside Chapters 1 and 2 if proofs are new to you (after seeing matrix multiplication and the transpose in Chapter 2), and Sections B.3 and B.4 before the eigenvalue chapters.

---

## B.1 Reading and Writing Proofs

A *proof* is a chain of statements, each of which follows from the assumptions or from earlier statements by a rule that the reader accepts. The aim of a proof is to convince a careful reader that a claim holds in every case, and the test of a proof is whether each line can be checked. A numerical example illustrates a claim, and it never proves a claim about all matrices. Most claims in this book have the form "if $P$, then $Q$": the assumption $P$ is given, and the conclusion $Q$ is to be shown. Five patterns cover nearly every proof in the book. Each pattern is shown on a small fact about matrices. The facts used along the way (the product rule for the transpose, the properties of the trace) come from Chapter 2.

### B.1.1 Direct proof

Assume $P$, then reach $Q$ by a sequence of steps. This is the default pattern.

**Example B.1.** If $\mathbf{A}$ and $\mathbf{B}$ are symmetric $n \times n$ matrices and $\mathbf{A}\mathbf{B} = \mathbf{B}\mathbf{A}$, then $\mathbf{A}\mathbf{B}$ is symmetric.

*Proof.* A matrix is symmetric when it equals its transpose, so we compute $(\mathbf{A}\mathbf{B})'$. By the product rule for the transpose, $(\mathbf{A}\mathbf{B})' = \mathbf{B}'\mathbf{A}'$. Since $\mathbf{A}$ and $\mathbf{B}$ are symmetric, $\mathbf{B}'\mathbf{A}' = \mathbf{B}\mathbf{A}$. By assumption $\mathbf{B}\mathbf{A} = \mathbf{A}\mathbf{B}$. So $(\mathbf{A}\mathbf{B})' = \mathbf{A}\mathbf{B}$.

$\square$

Each step used one fact, and the assumption that the matrices commute entered at the last step. If you try to drop that assumption, the proof breaks at exactly that line, which is a good way to see why the assumption is there.

### B.1.2 Contrapositive

The statement "if $P$, then $Q$" and the statement "if not $Q$, then not $P$" are equivalent: each is true exactly when the other is. The second is the *contrapositive* of the first. When "not $Q$" gives you more to work with than $P$ does, prove the contrapositive.

**Example B.2.** If $\mathbf{A}$ is a square matrix and the system $\mathbf{A}\mathbf{x} = \mathbf{b}$ has two different solutions, then $\mathbf{A}$ is not invertible.

*Proof.* We prove the contrapositive: if $\mathbf{A}$ is invertible, then $\mathbf{A}\mathbf{x} = \mathbf{b}$ has at most one solution. Suppose $\mathbf{A}^{-1}$ exists and that $\mathbf{x}_1$ and $\mathbf{x}_2$ both solve the system, so $\mathbf{A}\mathbf{x}_1 = \mathbf{b}$ and $\mathbf{A}\mathbf{x}_2 = \mathbf{b}$. Multiplying each equation on the left by $\mathbf{A}^{-1}$ gives $\mathbf{x}_1 = \mathbf{A}^{-1}\mathbf{b}$ and $\mathbf{x}_2 = \mathbf{A}^{-1}\mathbf{b}$. So $\mathbf{x}_1 = \mathbf{x}_2$.

$\square$

The *converse* of "if $P$, then $Q$" is "if $Q$, then $P$", and it is a different statement. The converse of Example B.2 says that a non-invertible matrix always gives two solutions. That is false: the zero matrix $\mathbf{O}$ with $\mathbf{b} \ne \mathbf{0}$ gives no solution at all.

### B.1.3 Contradiction

To prove a claim, assume that it is false and derive something impossible, such as a statement and its opposite. The assumption must then be wrong.

**Example B.3.** There are no $n \times n$ matrices $\mathbf{A}$ and $\mathbf{B}$ with $\mathbf{A}\mathbf{B} - \mathbf{B}\mathbf{A} = \mathbf{I}_n$.

*Proof.* Suppose such matrices exist. Take the trace of both sides. The trace is linear, so $\operatorname{tr}(\mathbf{A}\mathbf{B} - \mathbf{B}\mathbf{A}) = \operatorname{tr}(\mathbf{A}\mathbf{B}) - \operatorname{tr}(\mathbf{B}\mathbf{A})$, and this is 0 because $\operatorname{tr}(\mathbf{A}\mathbf{B}) = \operatorname{tr}(\mathbf{B}\mathbf{A})$ for square matrices. But $\operatorname{tr}(\mathbf{I}_n) = n \ge 1$. Then $0 = n$, which is impossible. So no such matrices exist.

$\square$

### B.1.4 Induction

To prove a statement for every whole number $k \ge 1$, prove two things: the *base case*, that it holds for $k = 1$, and the *inductive step*, that if it holds for some $k$, then it holds for $k + 1$. The base case starts the chain, and the step passes the truth along from each $k$ to the next.

**Example B.4.** For every square matrix $\mathbf{A}$ and every whole number $k \ge 1$, $(\mathbf{A}^k)' = (\mathbf{A}')^k$.

*Proof.* For $k = 1$ the claim reads $\mathbf{A}' = \mathbf{A}'$, which is true. Now assume the claim holds for some $k$. Then

$$
\begin{aligned}
(\mathbf{A}^{k+1})' &= (\mathbf{A}^k \mathbf{A})' \\
&= \mathbf{A}'(\mathbf{A}^k)' && \text{(product rule for the transpose)} \\
&= \mathbf{A}'(\mathbf{A}')^k && \text{(the assumption for } k\text{)} \\
&= (\mathbf{A}')^{k+1}.
\end{aligned}
$$

So the claim holds for $k + 1$, and by induction for every $k \ge 1$.

$\square$

### B.1.5 If and only if

A statement "$P$ if and only if $Q$" claims two things: if $P$ then $Q$, and if $Q$ then $P$. Prove each direction separately and say which one you are proving.

**Example B.5.** For a real $m \times n$ matrix $\mathbf{A}$, $\mathbf{A}'\mathbf{A} = \mathbf{O}$ if and only if $\mathbf{A} = \mathbf{O}$.

*Proof.* ($\Leftarrow$) If $\mathbf{A} = \mathbf{O}$, then $\mathbf{A}'\mathbf{A} = \mathbf{O}'\mathbf{O} = \mathbf{O}$.

($\Rightarrow$) Suppose $\mathbf{A}'\mathbf{A} = \mathbf{O}$. The $(j, j)$ entry of $\mathbf{A}'\mathbf{A}$ is the dot product of column $j$ of $\mathbf{A}$ with itself, so $\mathbf{a}_{\ast j}'\mathbf{a}_{\ast j} = \sum_{i=1}^{m} a_{ij}^2 = 0$. A sum of squares of real numbers is zero only when every term is zero, so $a_{ij} = 0$ for all $i$, and this holds for every column $j$. So $\mathbf{A} = \mathbf{O}$.

$\square$

In regression it says that $\mathbf{X}'\mathbf{X}$ is the zero matrix only when the data matrix $\mathbf{X}$ is itself zero. The following code checks the examples on random matrices. A check on examples is not a proof, but it catches misremembered statements.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)
rng = np.random.default_rng(12)

M = rng.normal(size=(3, 3))
A = M + M.T                          # symmetric
B = A @ A + 2 * np.eye(3)            # symmetric, and commutes with A
print(np.allclose(A @ B, B @ A), np.allclose((A @ B).T, A @ B))

C = rng.normal(size=(4, 4))
D = rng.normal(size=(4, 4))
print(np.trace(C @ D - D @ C), np.trace(np.eye(4)))
print(np.allclose(np.linalg.matrix_power(C, 5).T,
                  np.linalg.matrix_power(C.T, 5)))
E = rng.normal(size=(5, 3))
print(np.allclose(E.T @ E, 0))
print(np.isclose(np.trace(E.T @ E), np.sum(E ** 2)))
```

The trace of $\mathbf{C}\mathbf{D} - \mathbf{D}\mathbf{C}$ prints as about $4 \times 10^{-16}$, which is 0 up to rounding, while the trace of $\mathbf{I}_4$ is 4, as in Example B.3. The last two lines show that $\mathbf{E}'\mathbf{E}$ of a random nonzero $\mathbf{E}$ is far from the zero matrix, and that its trace is the sum of squares of the entries of $\mathbf{E}$, the fact used in Example B.5. The comparisons use `np.allclose` and `np.isclose`, for the reasons given in Appendix A.

Three variants of these patterns also recur across the chapters: proving two subspaces equal ($\mathcal{S} = \mathcal{T}$) by showing $\mathcal{S} \subseteq \mathcal{T}$ and $\mathcal{T} \subseteq \mathcal{S}$ separately; proving uniqueness by assuming two objects satisfy the condition and showing they are equal (as in Example B.2); and proving "the following are equivalent" by a cycle of implications such as $(1) \Rightarrow (2) \Rightarrow (3) \Rightarrow (1)$.

---

## B.2 Quantifiers and Negation

Most mathematical statements carry a *quantifier*: "for every" (written $\forall$ in symbols) or "there exists" (written $\exists$). Two rules govern them.

The first rule is that *order matters*. Compare two statements about real numbers. "For every $x$ there is a $y$ with $x + y = 0$" is true: take $y = -x$. "There is a $y$ such that for every $x$, $x + y = 0$" is false, because one $y$ cannot cancel every $x$. The same switch appears with matrices. The statement "for every $\mathbf{b}$ in $\mathbb{R}^2$ there is an $\mathbf{x}$ with $\mathbf{I}\mathbf{x} = \mathbf{b}$" is true: take $\mathbf{x} = \mathbf{b}$. The statement "there is an $\mathbf{x}$ such that for every $\mathbf{b}$, $\mathbf{I}\mathbf{x} = \mathbf{b}$" is false, since it would require $\mathbf{x} = \mathbf{0}$ and $\mathbf{x} = \mathbf{e}_1$ at the same time. Chapter 3 states that a system is solvable for every right-hand side exactly when the column space is everything, and that is the first form.

The second rule is how to *negate*. To deny "for every $x$, $P(x)$" you need one $x$ where $P$ fails. To deny "there exists an $x$ with $P(x)$" you must show that $P$ fails for every $x$. In short, negation swaps the two quantifiers and negates what follows them. Two more negations are used constantly:

- The negation of "if $P$ then $Q$" is "$P$ holds and $Q$ fails".
- The negation of "$P$ and $Q$" is "not $P$ or not $Q$", and the negation of "$P$ or $Q$" is "not $P$ and not $Q$".

**Example B.6 (Linear independence and dependence).** The columns $\mathbf{v}_1, \dots, \mathbf{v}_k$ are linearly independent when: for every choice of numbers $c_1, \dots, c_k$, if $c_1\mathbf{v}_1 + \dots + c_k\mathbf{v}_k = \mathbf{0}$ then $c_1 = \dots = c_k = 0$. Negate it. The statement begins with "for every", so its negation begins with "there exist", and the negation of an "if-then" is "the assumption holds and the conclusion fails". The result is: there exist numbers $c_1, \dots, c_k$ with $c_1\mathbf{v}_1 + \dots + c_k\mathbf{v}_k = \mathbf{0}$ and not all of $c_1, \dots, c_k$ equal to zero. That is the definition of linear dependence, and it is the form used in Chapter 6.

A claim of the form "for every $x$, $P(x)$" is disproved by one *counterexample*, an $x$ where $P$ fails. The claim "every symmetric matrix is invertible" is false, because the symmetric matrix with all four entries equal to 1 has determinant $1 \cdot 1 - 1 \cdot 1 = 0$. Chapter 14 shows why a zero determinant means no inverse.

```python
S = np.array([[1.0, 1.0],
              [1.0, 1.0]])
print(np.allclose(S, S.T), np.linalg.det(S), np.linalg.matrix_rank(S))
```

---

## B.3 Complex Numbers

The equation $x^2 + 1 = 0$ has no real solution, because the square of a real number is never negative. We add a new number $i$ with $i^2 = -1$, and the numbers we get this way are the complex numbers. Real matrices need them: a rotation of the plane has no real eigenvector, as Chapter 15 shows, and its eigenvalues are complex.

### B.3.1 Arithmetic, conjugate, and modulus

A *complex number* is $z = a + bi$ with $a$ and $b$ real. The number $a$ is the *real part* and $b$ is the *imaginary part*. The set of all complex numbers is $\mathbb{C}$, and every real number $a$ is the complex number $a + 0i$. A complex number is drawn as the point $(a, b)$ in the plane.

Addition works entry by entry: $(a + bi) + (c + di) = (a + c) + (b + d)i$. Multiplication distributes and uses $i^2 = -1$:

$$
(a + bi)(c + di) = ac + adi + bci + bd\,i^2 = (ac - bd) + (ad + bc)i
$$

The *conjugate* of $z = a + bi$ is $\bar{z} = a - bi$, the mirror image of $z$ across the real axis. (The bar also marks a mean in Chapter 1, as in $\bar{x}$. The two uses never meet: a bar over a complex number is a conjugate, and a bar over a list of real data is its average.) The conjugate respects arithmetic: $\overline{z + w} = \bar{z} + \bar{w}$ and $\overline{zw} = \bar{z}\,\bar{w}$. The product of a number with its conjugate is real and not negative:

$$
z\bar{z} = (a + bi)(a - bi) = a^2 + b^2
$$

The *modulus* of $z$ is $\lvert z\rvert = \sqrt{z\bar{z}} = \sqrt{a^2 + b^2}$, the distance from the origin to the point $(a, b)$. Division uses the conjugate to clear the denominator: $z/w = z\bar{w}/\lvert w\rvert^2$.

**Example B.7.** Let $z = 2 + 3i$ and $w = 1 - 2i$. Then

$$
\begin{aligned}
z + w &= 3 + i \\
zw &= 2 - 4i + 3i - 6i^2 = 8 - i \\
\bar{w} &= 1 + 2i, \qquad \lvert w\rvert^2 = 1 + 4 = 5 \\
z/w &= \frac{(2 + 3i)(1 + 2i)}{5} = \frac{2 + 4i + 3i + 6i^2}{5} = \frac{-4 + 7i}{5}
\end{aligned}
$$

and $\lvert z\rvert = \sqrt{4 + 9} = \sqrt{13}$.

### B.3.2 Polar form and Euler's formula

A point in the plane can be described by its distance $r$ from the origin and the angle $\theta$ it makes with the positive real axis. For $z \ne 0$, take $r = \lvert z\rvert$. Then $z = r(\cos\theta + i\sin\theta)$, and $\theta$ is the *argument* of $z$. *Euler's formula*, which we state without proof (it is proved in a calculus course by comparing power series), says

$$
e^{i\theta} = \cos\theta + i\sin\theta
$$

so that $z = re^{i\theta}$. The polar form turns multiplication into a rotation and a stretch. For two angles $\alpha$ and $\beta$, the addition formulas for sine and cosine give

$$
\begin{aligned}
e^{i\alpha}e^{i\beta} &= (\cos\alpha + i\sin\alpha)(\cos\beta + i\sin\beta) \\
&= (\cos\alpha\cos\beta - \sin\alpha\sin\beta) + i(\sin\alpha\cos\beta + \cos\alpha\sin\beta) \\
&= \cos(\alpha + \beta) + i\sin(\alpha + \beta) = e^{i(\alpha + \beta)}
\end{aligned}
$$

So $r_1e^{i\alpha}\cdot r_2e^{i\beta} = r_1r_2\,e^{i(\alpha + \beta)}$: moduli multiply and angles add. Repeating this gives $z^k = r^ke^{ik\theta}$. For $z = 1 + i$ we have $r = \sqrt{2}$ and $\theta = \pi/4$, so $z^8 = (\sqrt{2})^8e^{i2\pi} = 16$.

### B.3.3 The fundamental theorem of algebra

**Theorem B.8 (Fundamental theorem of algebra).** Every polynomial of degree $n \ge 1$ with complex coefficients has at least one complex root. Consequently it factors as $c(z - z_1)(z - z_2)\cdots(z - z_n)$, where $z_1, \dots, z_n$ are complex numbers (not necessarily distinct) and $c$ is the leading coefficient.

We cite this theorem without proof. Its main use in this book is that the characteristic polynomial of an $n \times n$ matrix, which has degree $n$, always has $n$ roots in $\mathbb{C}$ when each root is counted as often as it appears in the factorization. For a polynomial with real coefficients the nonreal roots come in conjugate pairs. To see it, suppose $p(z) = 0$ where $p$ has real coefficients. The conjugate respects sums and products, and real numbers equal their own conjugates, so $p(\bar{z}) = \overline{p(z)} = \bar{0} = 0$. For example, the roots of $z^2 - 2z + 5$ are $1 + 2i$ and $1 - 2i$.

Python writes the imaginary unit as `1j`. The next block checks Example B.7, Euler's formula, and the roots above.

```python
z = 2 + 3j
w = 1 - 2j
print(z + w, z * w, z / w, abs(z), np.sqrt(13))
print(z.conjugate(), (z * w).conjugate() == z.conjugate() * w.conjugate())

u = 1 + 1j
print(abs(u), np.angle(u), np.pi / 4)
print(u ** 8)
theta = 0.7
print(np.exp(1j * theta), np.cos(theta) + 1j * np.sin(theta))
print(np.roots([1, -2, 5]))
```

---

## B.4 Complex Vectors and the Conjugate Transpose

The space $\mathbb{C}^n$ consists of columns with $n$ complex entries. Addition and multiplication by complex scalars work as in $\mathbb{R}^n$. The dot product needs one change, and the reason is visible in a small case. Take $\mathbf{x} = (1, i)'$. The real-style product is $\mathbf{x}'\mathbf{x} = 1 + i^2 = 0$, although $\mathbf{x}$ is not the zero vector, so $\mathbf{x}'\mathbf{x}$ cannot serve as a squared length. The repair is to conjugate as well as transpose.

The *conjugate transpose* of a matrix $\mathbf{A}$ is $\mathbf{A}^{\mathsf{H}}$, the matrix obtained by transposing $\mathbf{A}$ and replacing every entry by its conjugate. For a real matrix $\mathbf{A}^{\mathsf{H}} = \mathbf{A}'$, so nothing changes for real data. The inner product of two complex vectors is $\mathbf{x}^{\mathsf{H}}\mathbf{y}$, and the length of $\mathbf{x}$ is

$$
\lVert\mathbf{x}\rVert = \sqrt{\mathbf{x}^{\mathsf{H}}\mathbf{x}} = \sqrt{\lvert x_1\rvert^2 + \dots + \lvert x_n\rvert^2}
$$

which is real and positive for every nonzero $\mathbf{x}$. For $\mathbf{x} = (1, i)'$ we get $\mathbf{x}^{\mathsf{H}}\mathbf{x} = 1\cdot 1 + (-i)(i) = 2$, so $\lVert\mathbf{x}\rVert = \sqrt{2}$.

Rules that hold for the transpose carry over with one extra conjugation: $(\mathbf{A}^{\mathsf{H}})^{\mathsf{H}} = \mathbf{A}$, $(\lambda\mathbf{v})^{\mathsf{H}} = \bar{\lambda}\mathbf{v}^{\mathsf{H}}$, and $(\mathbf{A}\mathbf{B})^{\mathsf{H}} = \mathbf{B}^{\mathsf{H}}\mathbf{A}^{\mathsf{H}}$, because conjugation respects products. Two complex vectors $\mathbf{x}, \mathbf{y} \in \mathbb{C}^n$ are *orthogonal* when $\mathbf{x}^{\mathsf{H}}\mathbf{y} = 0$, and a square complex matrix $\mathbf{Q}$ with $\mathbf{Q}^{\mathsf{H}}\mathbf{Q} = \mathbf{I}$ is *unitary* (the complex analogue of an orthogonal matrix). A square matrix with $\mathbf{A}^{\mathsf{H}} = \mathbf{A}$ is *Hermitian*. A real symmetric matrix is Hermitian, and Hermitian matrices are the complex analogue of symmetric ones. The central fact about them, used in Chapter 16 for real symmetric matrices, has a short proof.

**Theorem B.9.** The eigenvalues of a Hermitian matrix are real.

*Proof.* Let $\mathbf{A}^{\mathsf{H}} = \mathbf{A}$ and $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ with $\mathbf{v} \ne \mathbf{0}$. Compute $\mathbf{v}^{\mathsf{H}}\mathbf{A}\mathbf{v}$ in two ways. First, $\mathbf{v}^{\mathsf{H}}\mathbf{A}\mathbf{v} = \lambda\mathbf{v}^{\mathsf{H}}\mathbf{v}$. Second, $\mathbf{v}^{\mathsf{H}}\mathbf{A} = (\mathbf{A}^{\mathsf{H}}\mathbf{v})^{\mathsf{H}} = (\mathbf{A}\mathbf{v})^{\mathsf{H}} = (\lambda\mathbf{v})^{\mathsf{H}} = \bar{\lambda}\mathbf{v}^{\mathsf{H}}$, so $\mathbf{v}^{\mathsf{H}}\mathbf{A}\mathbf{v} = \bar{\lambda}\mathbf{v}^{\mathsf{H}}\mathbf{v}$. Hence $\lambda\mathbf{v}^{\mathsf{H}}\mathbf{v} = \bar{\lambda}\mathbf{v}^{\mathsf{H}}\mathbf{v}$. The number $\mathbf{v}^{\mathsf{H}}\mathbf{v} = \lVert\mathbf{v}\rVert^2$ is positive, so we may divide by it and get $\lambda = \bar{\lambda}$. A number equal to its conjugate has imaginary part 0, so $\lambda$ is real.

$\square$

**Example B.10.** The matrix

$$
\mathbf{A} = \begin{bmatrix} 2 & 1 - i \\ 1 + i & 3 \end{bmatrix}
$$

is Hermitian: its diagonal is real, and the $(1,2)$ entry $1 - i$ is the conjugate of the $(2,1)$ entry $1 + i$. Its trace is 5 and its determinant is $6 - (1 - i)(1 + i) = 6 - 2 = 4$, so its characteristic polynomial is $\lambda^2 - 5\lambda + 4 = (\lambda - 1)(\lambda - 4)$ and its eigenvalues are 1 and 4, both real.

A real matrix need not have real eigenvalues, because the proof above needs $\mathbf{A}^{\mathsf{H}} = \mathbf{A}$. The matrix $\mathbf{B} = \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix}$ rotates the plane by a quarter turn. To find an eigenvector for $\lambda = i$, solve $(\mathbf{B} - i\mathbf{I})\mathbf{v} = \mathbf{0}$: row reduction on $\begin{bmatrix} -i & -1 \\ 1 & -i \end{bmatrix}$ (add $i$ times row 2 to row 1, or divide row 1 by $-i$, which multiplies by $i$) gives $v_1 - iv_2 = 0$, so setting $v_2 = -i$ gives $v_1 = 1$ and $\mathbf{v} = (1, -i)'$ (or equivalently $v_2 = 1$ gives $(i, 1)'$). Checking: $\mathbf{B}\mathbf{v} = (i, 1)' = i\mathbf{v}$. The conjugate vector gives the eigenvalue $-i$.

In `numpy`, `A.conj().T` is $\mathbf{A}^{\mathsf{H}}$, and `np.vdot(x, y)` computes $\mathbf{x}^{\mathsf{H}}\mathbf{y}$: it conjugates its first argument. Plain `x @ y` does not conjugate.

```python
x = np.array([1, 1j])
print(x @ x, np.vdot(x, x), np.linalg.norm(x))

A = np.array([[2, 1 - 1j],
              [1 + 1j, 3]])
print(np.allclose(A.conj().T, A))
print(np.linalg.eigvalsh(A))

Bm = np.array([[0.0, -1.0],
               [1.0, 0.0]])
vals, vecs = np.linalg.eig(Bm)
print(vals)
v = np.array([1, -1j])
print(Bm @ v, 1j * v)
```

The first line prints 0 for `x @ x`, 2 for `np.vdot(x, x)`, and $\sqrt{2}$ for the norm, matching the hand computation above. The function `np.linalg.eigvalsh` is the eigenvalue routine for Hermitian matrices, and it returns real numbers in increasing order.
