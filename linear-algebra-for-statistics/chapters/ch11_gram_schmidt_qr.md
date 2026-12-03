# Chapter 11: Gram-Schmidt, Orthogonal Matrices, and QR

Chapter 9 ended with a promise. If the columns of a matrix are orthonormal, the projection formula loses its inverse, and the projection onto the column space is a sum of separate shadows. This chapter shows how to turn any independent list of columns into an orthonormal list that spans the same space, and what that does to a regression.

The tool is the Gram-Schmidt process, and its bookkeeping is the QR decomposition $\mathbf{A} = \mathbf{Q}\mathbf{R}$, where $\mathbf{Q}$ has orthonormal columns and $\mathbf{R}$ is upper triangular. QR solves least squares without forming $\mathbf{X}'\mathbf{X}$, and it loses much less accuracy when predictors are nearly redundant. We will watch the loss happen in code, and see that two textbook versions of Gram-Schmidt behave very differently.

By the end you will be able to prove that orthogonal matrices preserve lengths and angles, carry out Gram-Schmidt by hand, prove when the thin QR decomposition exists and is unique, and solve a regression by back substitution. Three correlated predictors are orthogonalized in Section 11.2, and the five students of Chapter 1 are regressed by QR in Section 11.4. All data are made up or simulated.

> **Chapter at a Glance**
>
> - **Orthogonal matrices (§11.1):** Orthonormal columns keep lengths and angles, and a square $\mathbf{Q}$ has $\mathbf{Q}^{-1} = \mathbf{Q}'$.
> - **Gram-Schmidt (§11.2):** Subtract shadows on earlier vectors. Classical and modified versions agree on paper and differ on a computer.
> - **QR (§11.3):** $\mathbf{A} = \mathbf{Q}\mathbf{R}$ exists, and is unique when the diagonal of $\mathbf{R}$ is positive.
> - **Least squares by QR (§11.4):** Solve $\mathbf{R}\boldsymbol{\beta} = \mathbf{Q}'\mathbf{y}$ without forming $\mathbf{X}'\mathbf{X}$.
> - **Lab (§11.5):** Loss of orthogonality, and `np.linalg.qr`.

---

## 11.1 Orthogonal Matrices: Lengths, Angles, and Why They Are Numerically Safe

Chapter 9 called a list of vectors orthonormal when each has length 1 and any two are orthogonal. Put such a list into the columns of a matrix and the whole condition becomes one equation. The entry in position $(i, j)$ of $\mathbf{Q}'\mathbf{Q}$ is the dot product of columns $i$ and $j$ (the table of dot products among the columns), so the columns are orthonormal exactly when that table is the identity.

**Definition 11.1 (Orthonormal columns, orthogonal matrix).** An $m \times n$ matrix $\mathbf{Q}$ has *orthonormal columns* when $\mathbf{Q}'\mathbf{Q} = \mathbf{I}_n$. A square matrix with orthonormal columns is called an *orthogonal matrix*.

(The name is a historical accident, since the columns are orthonormal.) A rectangular $\mathbf{Q}$ with orthonormal columns is not called orthogonal.

**Theorem 11.2 (Orthogonal matrices preserve lengths and angles).** Let $\mathbf{Q}$ be an $m \times n$ matrix with orthonormal columns.

1. For all $\mathbf{x}, \mathbf{y}$ in $\mathbb{R}^n$, $(\mathbf{Q}\mathbf{x})'(\mathbf{Q}\mathbf{y}) = \mathbf{x}'\mathbf{y}$. Consequently $\lVert\mathbf{Q}\mathbf{x}\rVert = \lVert\mathbf{x}\rVert$, and for nonzero $\mathbf{x}$ and $\mathbf{y}$ the angle between $\mathbf{Q}\mathbf{x}$ and $\mathbf{Q}\mathbf{y}$ equals the angle between $\mathbf{x}$ and $\mathbf{y}$.
2. If $m = n$, then $\mathbf{Q}$ is invertible, $\mathbf{Q}^{-1} = \mathbf{Q}'$, $\mathbf{Q}\mathbf{Q}' = \mathbf{I}$, and the rows of $\mathbf{Q}$ are also orthonormal.

*Proof.* (1) By the product rule for the transpose, $(\mathbf{Q}\mathbf{x})'(\mathbf{Q}\mathbf{y}) = \mathbf{x}'\mathbf{Q}'\mathbf{Q}\mathbf{y} = \mathbf{x}'\mathbf{I}\mathbf{y} = \mathbf{x}'\mathbf{y}$. Taking $\mathbf{y} = \mathbf{x}$ gives $\lVert\mathbf{Q}\mathbf{x}\rVert^2 = \lVert\mathbf{x}\rVert^2$. The angle $\theta$ between nonzero vectors has $\cos\theta = \mathbf{x}'\mathbf{y}/(\lVert\mathbf{x}\rVert\lVert\mathbf{y}\rVert)$ (Chapter 1), and the numerator and both lengths are unchanged by $\mathbf{Q}$, so the angle is unchanged.

(2) Now $\mathbf{Q}$ is square and $\mathbf{Q}'\mathbf{Q} = \mathbf{I}$, so $\mathbf{Q}'$ is a left inverse of $\mathbf{Q}$. A square matrix with a left inverse is invertible, and the left inverse is the inverse (the invertibility criterion of Chapters 3 and 7). Hence $\mathbf{Q}^{-1} = \mathbf{Q}'$ and $\mathbf{Q}\mathbf{Q}' = \mathbf{I}$. The last equation says that the dot product of rows $i$ and $j$ of $\mathbf{Q}$ is 1 or 0, which is the statement about rows.

$\square$

In words: an orthogonal matrix moves vectors rigidly. It can rotate or reflect, and it cannot stretch or shear. A rectangular $\mathbf{Q}$ with orthonormal columns places a copy of $\mathbb{R}^n$ inside $\mathbb{R}^m$ without distortion.

**Example 11.3.** The rotation by an angle $\phi$ and the reflection across the line at angle $\phi/2$ are

$$
\begin{bmatrix} \cos\phi & -\sin\phi \\ \sin\phi & \cos\phi \end{bmatrix},
\qquad
\begin{bmatrix} \cos\phi & \sin\phi \\ \sin\phi & -\cos\phi \end{bmatrix}
$$

and in both, each column has squared length $\cos^2\phi + \sin^2\phi = 1$ and the two columns have dot product 0. A $3 \times 3$ example with whole-number entries inside is

$$
\mathbf{Q} = \frac{1}{3}\begin{bmatrix} 1 & 2 & 2 \\ 2 & 1 & -2 \\ 2 & -2 & 1 \end{bmatrix}
$$

Its column dot products are $\tfrac{1}{9}(2 + 2 - 4)$, $\tfrac{1}{9}(2 - 4 + 2)$, and $\tfrac{1}{9}(4 - 2 - 2)$, all zero, and each column has squared length $\tfrac{1}{9}(1 + 4 + 4) = 1$. For $\mathbf{x} = (3, 0, 6)'$ and $\mathbf{y} = (1, 4, -2)'$ we get $\mathbf{Q}\mathbf{x} = (5, -2, 4)'$ and $\mathbf{Q}\mathbf{y} = \tfrac{1}{3}(5, 10, -8)'$. The squared lengths are $45 = 45$ and $21 = \tfrac{1}{9}(189)$, and the dot products are $\mathbf{x}'\mathbf{y} = -9 = \tfrac{1}{3}(25 - 20 - 32) = (\mathbf{Q}\mathbf{x})'(\mathbf{Q}\mathbf{y})$.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)
rng = np.random.default_rng(11)

Q3 = np.array([[1, 2, 2], [2, 1, -2], [2, -2, 1]]) / 3
x = np.array([3.0, 0.0, 6.0])
y = np.array([1.0, 4.0, -2.0])
print(np.allclose(Q3.T @ Q3, np.eye(3)))
print(Q3 @ x, 3 * (Q3 @ y))
print(np.linalg.norm(Q3 @ x) ** 2, np.linalg.norm(Q3 @ y) ** 2)
print(x @ y, (Q3 @ x) @ (Q3 @ y))
```

### 11.1.1 Why Orthogonal Matrices Are Numerically Safe

Solving $\mathbf{Q}\mathbf{x} = \mathbf{b}$ for an orthogonal $\mathbf{Q}$ needs no elimination: $\mathbf{x} = \mathbf{Q}'\mathbf{b}$, one matrix-vector product. The same fact explains safety. If the right side is disturbed by a small error $\boldsymbol{\delta}$, the solution moves by $\mathbf{Q}'\boldsymbol{\delta}$. The matrix $\mathbf{Q}'$ is orthogonal too (its columns are the rows of $\mathbf{Q}$, orthonormal by Theorem 11.2), so $\lVert\mathbf{Q}'\boldsymbol{\delta}\rVert = \lVert\boldsymbol{\delta}\rVert$. An error of size $10^{-8}$ in the data becomes an error of size $10^{-8}$ in the answer.

Compare $\mathbf{A} = \begin{bmatrix} 1 & 1 \\ 1 & 1.0001 \end{bmatrix}$, whose columns are nearly dependent. With $\mathbf{b} = (2, 2.0001)'$ the solution is $(1, 1)'$. Change $\mathbf{b}$ by $\boldsymbol{\delta} = (0, 0.0001)'$. The change $\mathbf{d}$ in the solution satisfies $d_1 + d_2 = 0$ and $d_1 + 1.0001\,d_2 = 0.0001$, so $0.0001\,d_2 = 0.0001$ and $\mathbf{d} = (-1, 1)'$. A disturbance of size $10^{-4}$ produces a change of size $\sqrt{2}$, an amplification of about 14,000.

```python
A = np.array([[1.0, 1.0], [1.0, 1.0001]])
b = np.array([2.0, 2.0001])
db = np.array([0.0, 1e-4])
print(np.linalg.solve(A, b))
print(np.linalg.solve(A, b + db) - np.linalg.solve(A, b))
```

Orthogonal matrices never amplify, which is why numerical linear algebra prefers to build solutions out of orthogonal steps (Chapter 12 follows this thread, and Chapter 21 measures amplification with the condition number).

---

## 11.2 Gram-Schmidt Orthogonalization, Classical and Modified

Take two independent, non-orthogonal vectors in the plane, and ask for two orthonormal vectors spanning the same plane. Keep the direction of the first and normalize it, $\mathbf{q}_1 = \mathbf{a}_1/\lVert\mathbf{a}_1\rVert$. For the second, remove the part of $\mathbf{a}_2$ along $\mathbf{q}_1$. By Chapter 1 that part is the projection $(\mathbf{q}_1'\mathbf{a}_2)\mathbf{q}_1$, and what is left is the residual, which is perpendicular to $\mathbf{q}_1$. Normalize it and we are done. In any dimension the recipe is the same: process the vectors in order, subtract the projections on the orthonormal vectors already built, and divide what is left by its length.

**Theorem 11.4 (Gram-Schmidt).** Let $\mathbf{a}_1, \dots, \mathbf{a}_n$ be linearly independent vectors in $\mathbb{R}^m$. Define, for $j = 1, \dots, n$,

$$
\mathbf{v}_j = \mathbf{a}_j - \sum_{i=1}^{j-1} (\mathbf{q}_i'\mathbf{a}_j)\,\mathbf{q}_i,
\qquad
\mathbf{q}_j = \frac{\mathbf{v}_j}{\lVert\mathbf{v}_j\rVert}
$$

(the sum is empty when $j = 1$). Then every $\mathbf{v}_j$ is nonzero, so the definition makes sense, the vectors $\mathbf{q}_1, \dots, \mathbf{q}_n$ are orthonormal, and for every $j$,

$$
\operatorname{span}\{\mathbf{q}_1, \dots, \mathbf{q}_j\} = \operatorname{span}\{\mathbf{a}_1, \dots, \mathbf{a}_j\}
$$

*Proof.* We prove by induction on $j$ that $\mathbf{v}_j \ne \mathbf{0}$, that $\mathbf{q}_1, \dots, \mathbf{q}_j$ are orthonormal, and that the two spans agree. For $j = 1$, $\mathbf{v}_1 = \mathbf{a}_1$ is nonzero because an independent list contains no zero vector, and $\mathbf{q}_1$ has length 1 and spans the same line as $\mathbf{a}_1$.

Suppose the claim holds for $j - 1$. If $\mathbf{v}_j$ were zero, then $\mathbf{a}_j = \sum_{i<j}(\mathbf{q}_i'\mathbf{a}_j)\mathbf{q}_i$ would lie in $\operatorname{span}\{\mathbf{q}_1, \dots, \mathbf{q}_{j-1}\} = \operatorname{span}\{\mathbf{a}_1, \dots, \mathbf{a}_{j-1}\}$, contradicting the independence of the $\mathbf{a}$'s. So $\mathbf{v}_j \ne \mathbf{0}$, and $\mathbf{q}_j$ has length 1. For $k < j$, using $\mathbf{q}_k'\mathbf{q}_i = 0$ for $i \ne k$ and $\mathbf{q}_k'\mathbf{q}_k = 1$,

$$
\begin{aligned}
\mathbf{q}_k'\mathbf{v}_j &= \mathbf{q}_k'\mathbf{a}_j - \sum_{i=1}^{j-1} (\mathbf{q}_i'\mathbf{a}_j)\,\mathbf{q}_k'\mathbf{q}_i \\
&= \mathbf{q}_k'\mathbf{a}_j - \mathbf{q}_k'\mathbf{a}_j = 0
\end{aligned}
$$

so $\mathbf{q}_j$ is orthogonal to all earlier $\mathbf{q}_k$, and the list $\mathbf{q}_1, \dots, \mathbf{q}_j$ is orthonormal. For the spans: $\mathbf{q}_j$ is a combination of $\mathbf{a}_j$ and $\mathbf{q}_1, \dots, \mathbf{q}_{j-1}$, which lie in $\operatorname{span}\{\mathbf{a}_1, \dots, \mathbf{a}_j\}$, so the span of the $\mathbf{q}$'s is contained in the span of the $\mathbf{a}$'s. In the other direction, $\mathbf{a}_j = \lVert\mathbf{v}_j\rVert\,\mathbf{q}_j + \sum_{i<j}(\mathbf{q}_i'\mathbf{a}_j)\mathbf{q}_i$ lies in $\operatorname{span}\{\mathbf{q}_1, \dots, \mathbf{q}_j\}$, and $\mathbf{a}_1, \dots, \mathbf{a}_{j-1}$ lie there by the induction hypothesis.

$\square$

So the first $j$ vectors $\mathbf{q}$ are an orthonormal basis of the span of the first $j$ vectors $\mathbf{a}$, for every $j$ at once. In words, $\mathbf{q}_j$ is the part of $\mathbf{a}_j$ that is new relative to $\mathbf{a}_1, \dots, \mathbf{a}_{j-1}$, normalized.

**Example 11.5.** Take the polynomial columns $\mathbf{a}_1 = (1, 1, 1, 1)'$, $\mathbf{a}_2 = (0, 1, 2, 3)'$, and $\mathbf{a}_3 = (0, 1, 4, 9)'$ in $\mathbb{R}^4$. They are the constant, linear, and quadratic functions evaluated at $0, 1, 2, 3$.

Step 1. $\lVert\mathbf{a}_1\rVert = 2$, so $\mathbf{q}_1 = \tfrac{1}{2}(1, 1, 1, 1)'$.

Step 2. $\mathbf{q}_1'\mathbf{a}_2 = \tfrac{1}{2}(0 + 1 + 2 + 3) = 3$, so $\mathbf{v}_2 = \mathbf{a}_2 - 3\mathbf{q}_1 = (-1.5, -0.5, 0.5, 1.5)'$. Its squared length is $2.25 + 0.25 + 0.25 + 2.25 = 5$, so $\mathbf{q}_2 = \tfrac{1}{2\sqrt{5}}(-3, -1, 1, 3)'$.

Step 3. $\mathbf{q}_1'\mathbf{a}_3 = \tfrac{1}{2}(14) = 7$ and $\mathbf{q}_2'\mathbf{a}_3 = \tfrac{1}{2\sqrt{5}}(0 - 1 + 4 + 27) = 3\sqrt{5}$. Then

$$
\mathbf{v}_3 = \begin{bmatrix} 0 \\ 1 \\ 4 \\ 9 \end{bmatrix}
- 7\cdot\tfrac{1}{2}\begin{bmatrix} 1 \\ 1 \\ 1 \\ 1 \end{bmatrix}
- 3\sqrt{5}\cdot\tfrac{1}{2\sqrt{5}}\begin{bmatrix} -3 \\ -1 \\ 1 \\ 3 \end{bmatrix}
= \begin{bmatrix} 0 - 3.5 + 4.5 \\ 1 - 3.5 + 1.5 \\ 4 - 3.5 - 1.5 \\ 9 - 3.5 - 4.5 \end{bmatrix}
= \begin{bmatrix} 1 \\ -1 \\ -1 \\ 1 \end{bmatrix}
$$

which has length 2, so $\mathbf{q}_3 = \tfrac{1}{2}(1, -1, -1, 1)'$. Step 2 centered $\mathbf{a}_2$ (Chapter 1), and step 3 removed the best linear fit from $\mathbf{a}_3$, leaving the curvature.

### 11.2.1 Classical and Modified Gram-Schmidt

The formula of Theorem 11.4 computes every coefficient $\mathbf{q}_i'\mathbf{a}_j$ from the original $\mathbf{a}_j$. This is *classical Gram-Schmidt* (CGS). In *modified Gram-Schmidt* (MGS), start with $\mathbf{w} = \mathbf{a}_j$ and, for $i = 1, \dots, j-1$ in turn, compute the coefficient from the current $\mathbf{w}$ and subtract that projection from $\mathbf{w}$. It looks like a harmless reordering, and in exact arithmetic it is.

**Lemma 11.6 (CGS and MGS agree in exact arithmetic).** Let $\mathbf{q}_1, \dots, \mathbf{q}_{j-1}$ be orthonormal and $\mathbf{a}_j$ any vector. Put $\mathbf{w}^{(0)} = \mathbf{a}_j$ and $\mathbf{w}^{(i)} = \mathbf{w}^{(i-1)} - (\mathbf{q}_i'\mathbf{w}^{(i-1)})\,\mathbf{q}_i$ for $i = 1, \dots, j-1$. Then $\mathbf{q}_i'\mathbf{w}^{(i-1)} = \mathbf{q}_i'\mathbf{a}_j$ for each $i$, so $\mathbf{w}^{(j-1)} = \mathbf{a}_j - \sum_{i<j}(\mathbf{q}_i'\mathbf{a}_j)\mathbf{q}_i$.

*Proof.* Induct on $i$. If the claim holds for all $k < i$, unrolling the recursion gives $\mathbf{w}^{(i-1)} = \mathbf{a}_j - \sum_{k<i}(\mathbf{q}_k'\mathbf{a}_j)\mathbf{q}_k$, and since $\mathbf{q}_i \perp \mathbf{q}_k$ for $k \ne i$, $\mathbf{q}_i'\mathbf{w}^{(i-1)} = \mathbf{q}_i'\mathbf{a}_j$.

$\square$

On a computer the $\mathbf{q}_i$ carry rounding error and are only approximately orthogonal, and then the two orders differ. MGS measures each coefficient on a vector already cleaned of earlier directions, so it catches leftovers that CGS does not see. Double-precision arithmetic keeps roughly 16 digits (its *rounding unit* is about $10^{-16}$), and the *condition number* of a matrix (defined formally in Chapter 21) bounds how much relative errors amplify when solving a system. Known results from numerical analysis, not proved here, say that the loss of orthogonality is roughly the condition number times the rounding unit for MGS, and its square times the rounding unit for CGS. Section 11.5 shows both. The two algorithms in code:

```python
def cgs(A):
    """Classical Gram-Schmidt: thin Q and R with A = Q R."""
    m, n = A.shape
    Q, R = np.zeros((m, n)), np.zeros((n, n))
    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            R[i, j] = Q[:, i] @ A[:, j]      # coefficient from original
            v = v - R[i, j] * Q[:, i]
        R[j, j] = np.linalg.norm(v)
        Q[:, j] = v / R[j, j]
    return Q, R


def mgs(A):
    """Modified Gram-Schmidt: same output, different order."""
    m, n = A.shape
    Q, R = np.zeros((m, n)), np.zeros((n, n))
    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            R[i, j] = Q[:, i] @ v            # coefficient from current v
            v = v - R[i, j] * Q[:, i]
        R[j, j] = np.linalg.norm(v)
        Q[:, j] = v / R[j, j]
    return Q, R


A_poly = np.array([[1, 0, 0], [1, 1, 1], [1, 2, 4], [1, 3, 9]], float)
Qp, Rp = mgs(A_poly)
print(Qp)
print(Rp)
print(np.allclose(Qp @ Rp, A_poly), np.allclose(cgs(A_poly)[0], Qp))
```

The code stores the coefficients in a matrix $\mathbf{R}$, for a reason that Section 11.3 explains. On Example 11.5 it returns $\mathbf{q}_2 = (-0.671, -0.224, 0.224, 0.671)'$ and $\mathbf{q}_3 = (0.5, -0.5, -0.5, 0.5)'$, as computed by hand, and CGS and MGS agree.

### 11.2.2 Story: Three Correlated Predictors

A simulated class of 200 students has three predictors of the exam score: hours studied, practice problems worked, and lectures attended. Students who study more also tend to work more problems and attend more lectures, so the three are positively correlated. We orthogonalize the list (constant, hours, problems, lectures), the order in which a regression would add them.

```python
n = 200
z = rng.normal(size=(n, 3))
hours = 10 + 3 * z[:, 0]
probs = 20 + 4 * (0.8 * z[:, 0] + 0.6 * z[:, 1])
lects = 12 + 2 * (0.6 * z[:, 0] + 0.5 * z[:, 1] + 0.62 * z[:, 2])
P3 = np.column_stack([hours, probs, lects])
print(np.corrcoef(P3.T))

A_pred = np.column_stack([np.ones(n), P3])
Qs, Rs = mgs(A_pred)
print(np.corrcoef(Qs[:, 1:].T))
Pc = P3 - P3.mean(axis=0)
print(np.linalg.norm(Pc, axis=0))
print(np.diag(Rs)[1:])
```

The raw correlations are $0.796$ (hours and problems), $0.605$ (hours and lectures), and $0.785$ (problems and lectures). The last three columns of $\mathbf{Q}$ have correlation zero with each other to the printed precision. The reason is that these columns are orthogonal to the constant column $\mathbf{q}_1$, so their entries sum to zero, and for centered vectors the dot product is, up to scale, the correlation.

The diagonal of $\mathbf{R}$ shows what each predictor adds. Gram-Schmidt on (constant, hours) centers hours, so the first diagonal entry after the constant is the centered length $43.215$. For problems the diagonal entry is $33.658$ against a centered length of $55.624$, and for lectures it is $15.284$ against $24.709$. Each later predictor keeps about 61% of its centered length, and the rest is already explained by the earlier columns. A predictor correlated with earlier ones carries less independent information, and Exercise 11.15 makes this exact.

---

## 11.3 The QR Decomposition: Thin and Full

Gram-Schmidt computes more than the vectors $\mathbf{q}_j$. Along the way it produces the coefficients $\mathbf{q}_i'\mathbf{a}_j$ and the lengths $\lVert\mathbf{v}_j\rVert$, and these are all that is needed to rebuild the $\mathbf{a}$'s. Solve the definition of $\mathbf{v}_j$ for $\mathbf{a}_j$:

$$
\mathbf{a}_j = \sum_{i=1}^{j-1} (\mathbf{q}_i'\mathbf{a}_j)\,\mathbf{q}_i + \lVert\mathbf{v}_j\rVert\,\mathbf{q}_j
$$

Each $\mathbf{a}_j$ is a combination of $\mathbf{q}_1, \dots, \mathbf{q}_j$ and no later $\mathbf{q}$. Collect the weights into a matrix $\mathbf{R}$ with $r_{ij} = \mathbf{q}_i'\mathbf{a}_j$ for $i < j$, $r_{jj} = \lVert\mathbf{v}_j\rVert$, and $r_{ij} = 0$ for $i > j$. Then column $j$ of $\mathbf{Q}\mathbf{R}$ is $\mathbf{a}_j$, which is the matrix equation $\mathbf{A} = \mathbf{Q}\mathbf{R}$.

**Theorem 11.7 (Thin QR decomposition).** Let $\mathbf{A}$ be an $m \times n$ matrix with linearly independent columns (so $m \ge n$). Then there is a matrix $\mathbf{Q}$ ($m \times n$, orthonormal columns) and an upper triangular $n \times n$ matrix $\mathbf{R}$ with positive diagonal entries such that $\mathbf{A} = \mathbf{Q}\mathbf{R}$. This factorization is unique: if $\mathbf{A} = \mathbf{Q}_1\mathbf{R}_1 = \mathbf{Q}_2\mathbf{R}_2$ are two such factorizations, then $\mathbf{Q}_1 = \mathbf{Q}_2$ and $\mathbf{R}_1 = \mathbf{R}_2$. Moreover $\mathcal{C}(\mathbf{Q}) = \mathcal{C}(\mathbf{A})$ and $\mathbf{A}'\mathbf{A} = \mathbf{R}'\mathbf{R}$.

*Proof.* *Existence.* Apply Theorem 11.4 to the columns of $\mathbf{A}$ and build $\mathbf{R}$ as above. The diagonal entries $\lVert\mathbf{v}_j\rVert$ are positive because every $\mathbf{v}_j$ is nonzero. The span statement is the case $j = n$ of Theorem 11.4. Also $\mathbf{A}'\mathbf{A} = \mathbf{R}'\mathbf{Q}'\mathbf{Q}\mathbf{R} = \mathbf{R}'\mathbf{R}$.

*Uniqueness.* Let $\mathbf{A} = \mathbf{Q}_1\mathbf{R}_1 = \mathbf{Q}_2\mathbf{R}_2$. An upper triangular matrix with positive diagonal is invertible, and its inverse is upper triangular with positive diagonal, and so is a product of two such matrices (facts about triangular matrices from Chapters 2 to 4). Put $\mathbf{T} = \mathbf{R}_1\mathbf{R}_2^{-1}$, which is upper triangular with positive diagonal. From $\mathbf{Q}_1\mathbf{R}_1 = \mathbf{Q}_2\mathbf{R}_2$ we get $\mathbf{Q}_2 = \mathbf{Q}_1\mathbf{T}$. Then

$$
\mathbf{I} = \mathbf{Q}_2'\mathbf{Q}_2 = \mathbf{T}'\mathbf{Q}_1'\mathbf{Q}_1\mathbf{T} = \mathbf{T}'\mathbf{T}
$$

so $\mathbf{T}$ is an orthogonal matrix, and $\mathbf{T}^{-1} = \mathbf{T}'$ by Theorem 11.2. The inverse of an upper triangular matrix is upper triangular, and the transpose of one is lower triangular, so $\mathbf{T}' = \mathbf{T}^{-1}$ is both upper and lower triangular, hence diagonal. Then $\mathbf{T}'\mathbf{T} = \mathbf{I}$ says each diagonal entry squares to 1, and positivity forces each to be $+1$. So $\mathbf{T} = \mathbf{I}$, which gives $\mathbf{R}_1 = \mathbf{R}_2$ and $\mathbf{Q}_1 = \mathbf{Q}_2$.

$\square$

Positivity of the diagonal is what makes the factorization unique: flipping the sign of column $j$ of $\mathbf{Q}$ and of row $j$ of $\mathbf{R}$ gives another valid pair (Exercise 11.10). Software does not always follow this convention, and Section 11.5 shows `np.linalg.qr` returning negative diagonal entries.

The relation $\mathbf{A}'\mathbf{A} = \mathbf{R}'\mathbf{R}$ connects this chapter to Chapter 4. The matrix $\mathbf{A}'\mathbf{A}$ is the Gram matrix of Chapter 9, and $\mathbf{R}'$ is lower triangular with positive diagonal, so $\mathbf{R}'\mathbf{R}$ is the Cholesky factorization of $\mathbf{A}'\mathbf{A}$. The triangular factor of QR is the Cholesky factor of the Gram matrix, computed without forming the Gram matrix.

If the columns of $\mathbf{A}$ are dependent, some $\mathbf{v}_j$ is zero and Gram-Schmidt stops. Chapter 13 treats that case.

**Example 11.8.** For the matrix of Example 11.5, the coefficients of the three steps give

$$
\mathbf{R} = \begin{bmatrix} 2 & 3 & 7 \\ 0 & \sqrt{5} & 3\sqrt{5} \\ 0 & 0 & 2 \end{bmatrix}
$$

and the third column of $\mathbf{Q}\mathbf{R}$ is $7\mathbf{q}_1 + 3\sqrt{5}\mathbf{q}_2 + 2\mathbf{q}_3 = (0, 1, 4, 9)'$, which is $\mathbf{a}_3$.

### 11.3.1 The Full QR Decomposition

When $m > n$ the thin $\mathbf{Q}$ is not square, and we may want an orthogonal matrix. The independent vectors $\mathbf{q}_1, \dots, \mathbf{q}_n$ extend to a basis of $\mathbb{R}^m$ (Chapter 6). Apply Gram-Schmidt to this basis. For $j \le n$ the vectors are already orthonormal, so each $\mathbf{v}_j$ equals $\mathbf{q}_j$, and the remaining steps produce $\mathbf{q}_{n+1}, \dots, \mathbf{q}_m$. Let $\mathbf{Q}_2 = [\mathbf{q}_{n+1}\ \cdots\ \mathbf{q}_m]$. Then

$$
\mathbf{A} = \begin{bmatrix} \mathbf{Q} & \mathbf{Q}_2 \end{bmatrix}
\begin{bmatrix} \mathbf{R} \\ \mathbf{O} \end{bmatrix}
$$

where $[\mathbf{Q}\ \ \mathbf{Q}_2]$ is $m \times m$ and orthogonal, and the zero block is $(m - n) \times n$. This is the *full* QR decomposition. The extra columns are an orthonormal basis of $\mathcal{C}(\mathbf{A})^{\perp} = \mathcal{N}(\mathbf{A}')$ (Exercise 11.14). For Example 11.5 there is one extra column in $\mathbb{R}^4$, $\mathbf{q}_4 = \tfrac{1}{\sqrt{20}}(-1, 3, -3, 1)'$, orthogonal to $\mathbf{q}_1$, $\mathbf{q}_2$, and $\mathbf{q}_3$. Computations use the thin form, which stores less, and proofs use the full form, which is orthogonal. The thin $\mathbf{Q}$ also gives the projector of Chapter 9 with no inverse: $\mathbf{P}_{\mathcal{C}(\mathbf{A})} = \mathbf{Q}\mathbf{Q}'$ (Exercise 11.8).

---

## 11.4 Least Squares by QR, and Why It Beats the Normal Equations

Least squares asks for the $\boldsymbol{\beta}$ that makes $\lVert\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\rVert$ as small as possible, where $\mathbf{X}$ is an $n \times p$ design matrix with independent columns and $\mathbf{y}$ is in $\mathbb{R}^n$. Chapter 10 solved it through the normal equations $\mathbf{X}'\mathbf{X}\boldsymbol{\beta} = \mathbf{X}'\mathbf{y}$. With $\mathbf{X} = \mathbf{Q}\mathbf{R}$ there is a second route. We write $n$ and $p$ for the sizes here, as in Chapter 10, in place of the $m$ and $n$ of the last section.

**Theorem 11.9 (Least squares by QR).** Let $\mathbf{X}$ be $n \times p$ with independent columns, $\mathbf{X} = \mathbf{Q}\mathbf{R}$ its thin QR decomposition, and $\mathbf{y}$ in $\mathbb{R}^n$. Then $\lVert\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\rVert$ is smallest at exactly one vector $\hat{\boldsymbol{\beta}}$, the solution of the triangular system

$$
\mathbf{R}\hat{\boldsymbol{\beta}} = \mathbf{Q}'\mathbf{y}
$$

The fitted values are $\hat{\mathbf{y}} = \mathbf{Q}\mathbf{Q}'\mathbf{y}$, the residual $\mathbf{e} = \mathbf{y} - \mathbf{X}\hat{\boldsymbol{\beta}}$ has $\lVert\mathbf{e}\rVert^2 = \lVert\mathbf{y}\rVert^2 - \lVert\mathbf{Q}'\mathbf{y}\rVert^2$, and the triangular system is equivalent to the normal equations.

*Proof.* Let $[\mathbf{Q}\ \ \mathbf{Q}_2]$ be the orthogonal matrix of the full QR decomposition. Its transpose is orthogonal, so multiplying a vector by it preserves length (Theorem 11.2). Apply it to $\mathbf{y} - \mathbf{X}\boldsymbol{\beta}$, using $[\mathbf{Q}\ \ \mathbf{Q}_2]'\mathbf{X} = [\mathbf{R};\ \mathbf{O}]$ (stacked):

$$
\begin{aligned}
\lVert\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\rVert^2
&= \left\lVert \begin{bmatrix} \mathbf{Q}'\mathbf{y} - \mathbf{R}\boldsymbol{\beta} \\ \mathbf{Q}_2'\mathbf{y} \end{bmatrix} \right\rVert^2 \\
&= \lVert\mathbf{Q}'\mathbf{y} - \mathbf{R}\boldsymbol{\beta}\rVert^2 + \lVert\mathbf{Q}_2'\mathbf{y}\rVert^2
\end{aligned}
$$

The second term does not depend on $\boldsymbol{\beta}$. The first is zero exactly when $\mathbf{R}\boldsymbol{\beta} = \mathbf{Q}'\mathbf{y}$, and since $\mathbf{R}$ is invertible (positive diagonal) this has exactly one solution $\hat{\boldsymbol{\beta}}$, the unique minimizer. At the minimum $\lVert\mathbf{e}\rVert^2 = \lVert\mathbf{Q}_2'\mathbf{y}\rVert^2$, and length preservation applied to $\mathbf{y}$ gives $\lVert\mathbf{y}\rVert^2 = \lVert\mathbf{Q}'\mathbf{y}\rVert^2 + \lVert\mathbf{Q}_2'\mathbf{y}\rVert^2$, which yields the formula. The fitted values are $\mathbf{Q}\mathbf{R}\hat{\boldsymbol{\beta}} = \mathbf{Q}\mathbf{Q}'\mathbf{y}$. Finally, using $\mathbf{X}'\mathbf{X} = \mathbf{R}'\mathbf{R}$ and $\mathbf{X}'\mathbf{y} = \mathbf{R}'\mathbf{Q}'\mathbf{y}$, the normal equations read $\mathbf{R}'(\mathbf{R}\boldsymbol{\beta} - \mathbf{Q}'\mathbf{y}) = \mathbf{0}$, and $\mathbf{R}'$ is invertible, so they are equivalent to $\mathbf{R}\boldsymbol{\beta} = \mathbf{Q}'\mathbf{y}$.

$\square$

The triangular system is solved by back substitution (Chapters 3 and 4): the last equation gives $\hat\beta_p$, the one before gives $\hat\beta_{p-1}$, and so on up. The entries of $\mathbf{Q}'\mathbf{y}$ are the shadows of $\mathbf{y}$ along the orthonormal columns.

**Example 11.10 (The five students, by QR).** The design is $\mathbf{X} = [\mathbf{1}\ \ \mathbf{x}]$ with hours $\mathbf{x} = (2, 3, 5, 6, 9)'$, and the scores are $\mathbf{y} = (60, 55, 72, 66, 87)'$. Gram-Schmidt: $\lVert\mathbf{1}\rVert = \sqrt{5}$, so $\mathbf{q}_1 = \mathbf{1}/\sqrt{5}$, $r_{11} = \sqrt{5}$. Then $r_{12} = \mathbf{q}_1'\mathbf{x} = 25/\sqrt{5} = 5\sqrt{5}$, and $\mathbf{v}_2 = \mathbf{x} - 5\mathbf{1} = \mathbf{x}_c = (-3, -2, 0, 1, 4)'$, the centered hours of Chapter 1, with squared length $9 + 4 + 0 + 1 + 16 = 30$. So $r_{22} = \sqrt{30}$ and $\mathbf{q}_2 = \mathbf{x}_c/\sqrt{30}$. The right side is

$$
\mathbf{Q}'\mathbf{y} = \begin{bmatrix} \mathbf{1}'\mathbf{y}/\sqrt{5} \\ \mathbf{x}_c'\mathbf{y}/\sqrt{30} \end{bmatrix}
= \begin{bmatrix} 340/\sqrt{5} \\ 124/\sqrt{30} \end{bmatrix}
= \begin{bmatrix} 68\sqrt{5} \\ 124/\sqrt{30} \end{bmatrix}
$$

since $\mathbf{x}_c'\mathbf{y} = -180 - 110 + 0 + 66 + 348 = 124$. Back substitution on $\mathbf{R}\hat{\boldsymbol{\beta}} = \mathbf{Q}'\mathbf{y}$, with $\mathbf{R} = \begin{bmatrix} \sqrt{5} & 5\sqrt{5} \\ 0 & \sqrt{30} \end{bmatrix}$:

$$
\begin{aligned}
\sqrt{30}\,\hat\beta_1 &= 124/\sqrt{30} \quad\Rightarrow\quad \hat\beta_1 = 124/30 = 4.133 \\
\sqrt{5}\,\hat\beta_0 + 5\sqrt{5}\,\hat\beta_1 &= 68\sqrt{5} \quad\Rightarrow\quad \hat\beta_0 = 68 - 5\hat\beta_1 = 47.333
\end{aligned}
$$

These are the coefficients of Chapter 9, and the slope is the one from the centered vectors of Chapter 1, because Gram-Schmidt performed that centering as its second step. In general, $r_{jj}$ is the length of predictor $j$ after projecting out predictors $1, \dots, j-1$, and $(\mathbf{q}_j'\mathbf{y})^2$ is the exact reduction in $\mathrm{SSE}$ (sequential sum of squares) from adding predictor $j$ in that order (Exercise 11.15). The residual length needs no residuals: $\lVert\mathbf{Q}'\mathbf{y}\rVert^2 = 5\cdot 68^2 + 124^2/30 = 23632.533$, so $\lVert\mathbf{e}\rVert^2 = 23734 - 23632.533 = 101.467$.

```python
hours = np.array([2.0, 3.0, 5.0, 6.0, 9.0])
score = np.array([60.0, 55.0, 72.0, 66.0, 87.0])
X5 = np.column_stack([np.ones(5), hours])
Q5, R5 = mgs(X5)
qty = Q5.T @ score
print(R5)
print(qty)


def back_sub(R, c):
    """Solve R b = c for upper triangular R, last row first."""
    b = np.zeros(len(c))
    for i in range(len(c) - 1, -1, -1):
        b[i] = (c[i] - R[i, i + 1:] @ b[i + 1:]) / R[i, i]
    return b


beta5 = back_sub(R5, qty)
print(beta5)
print(score @ score - qty @ qty)
```

### 11.4.1 Why QR Beats the Normal Equations

Both routes are exact on paper, and on a computer they are not equally accurate. The normal equations form $\mathbf{X}'\mathbf{X} = \mathbf{R}'\mathbf{R}$, and when the columns of $\mathbf{X}$ are nearly dependent this matrix is much worse behaved than $\mathbf{X}$. Chapter 21 shows that the condition number of $\mathbf{X}'\mathbf{X}$ is the square of that of $\mathbf{X}$. A condition number of $10^8$ becomes $10^{16}$, about the reciprocal of the rounding unit of double precision, and the computed $\mathbf{X}'\mathbf{X}$ can be indistinguishable from a singular matrix. The QR route never forms it. It multiplies by $\mathbf{Q}'$, which does not amplify errors (Section 11.1.1), and solves with $\mathbf{R}$, whose condition number equals that of $\mathbf{X}$ because $\mathbf{Q}$ preserves lengths.

QR costs about twice the arithmetic of the normal equations, which buys the digits that the normal equations lose when predictors are nearly redundant. Library routines such as `np.linalg.lstsq` use orthogonal factorizations, though not Gram-Schmidt: Chapter 12 builds QR from reflections that keep $\mathbf{Q}$ orthogonal to rounding accuracy, and Chapter 18 gives the route through the singular value decomposition.

---

## 11.5 Python Lab: Gram-Schmidt from Scratch, Loss of Orthogonality, and `np.linalg.qr`

This lab compares `cgs` and `mgs` of Section 11.2.1 with each other and with the library, then measures what the normal equations lose. First, the library's thin QR on the matrix of Example 11.5.

```python
Ql, Rl = np.linalg.qr(A_poly)
print(Rl)
print(np.allclose(Ql @ Rl, A_poly))
s = np.sign(np.diag(Rl))
print(np.allclose(Ql * s, Qp), np.allclose((Rl.T * s).T, Rp))
```

The library satisfies $\mathbf{A} = \mathbf{Q}\mathbf{R}$ but returns negative diagonal entries in $\mathbf{R}$, so it does not follow the convention of Theorem 11.7. Multiplying column $j$ of $\mathbf{Q}$ and row $j$ of $\mathbf{R}$ by the sign of $r_{jj}$ gives the unique factorization, which matches our output. The argument `mode="complete"` returns the full $\mathbf{Q}$.

### 11.5.1 Loss of Orthogonality on an Ill-Conditioned Matrix

The $8 \times 8$ Hilbert matrix has entries $1/(i + j - 1)$, and its columns are nearly dependent. We measure the loss of orthogonality as the largest absolute entry of $\mathbf{Q}'\mathbf{Q} - \mathbf{I}$, which is zero for orthonormal columns. The routine `np.linalg.cond` returns the condition number (Chapter 21), which grows as columns approach dependence.

```python
def loss(Q):
    return np.abs(Q.T @ Q - np.eye(Q.shape[1])).max()


k = 8
H = 1 / (np.arange(1, k + 1)[:, None] + np.arange(k)[None, :])
print(np.linalg.cond(H))
for name, f in [("CGS", cgs), ("MGS", mgs), ("np.linalg.qr", np.linalg.qr)]:
    Qh, Rh = f(H)
    print(name, loss(Qh), np.abs(Qh @ Rh - H).max())
```

The condition number of $\mathbf{H}$ is about $1.5 \times 10^{10}$. Classical Gram-Schmidt returns columns with loss of orthogonality about $1.0$: some pair of "orthonormal" columns has dot product near 1. Modified Gram-Schmidt keeps the loss near $8 \times 10^{-8}$, and `np.linalg.qr` near $7 \times 10^{-16}$, the rounding unit. All three reproduce $\mathbf{H}$ to about $10^{-16}$, so $\mathbf{Q}\mathbf{R} = \mathbf{A}$ holds for all of them. What fails for CGS is the property that makes $\mathbf{Q}$ useful.

### 11.5.2 Loss Against Condition Number

To see the pattern, build matrices with a chosen condition number. Let $\mathbf{U}$ ($50 \times 10$) and $\mathbf{V}$ ($10 \times 10$) come from our own `mgs` applied to random normal matrices, and form $\mathbf{A} = \mathbf{U}\operatorname{diag}(\mathbf{s})\mathbf{V}'$ with ten entries of $\mathbf{s}$ running from 1 down to $10^{-p}$. This $\mathbf{A}$ has condition number $10^p$ (Chapter 18 explains why).

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

Path("figures/ch11").mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GRAY = "#1f77b4", "#d95f02", "#666666"

U = mgs(rng.normal(size=(50, 10)))[0]
V = mgs(rng.normal(size=(10, 10)))[0]
conds, L_c, L_m, L_q = [], [], [], []
for p in range(0, 13):
    Ak = U @ np.diag(np.logspace(0, -p, 10)) @ V.T
    conds.append(np.linalg.cond(Ak))
    L_c.append(loss(cgs(Ak)[0]))
    L_m.append(loss(mgs(Ak)[0]))
    L_q.append(loss(np.linalg.qr(Ak)[0]))

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.loglog(conds, L_c, "o-", color=ORANGE, label="CGS")
ax.loglog(conds, L_m, "s-", color=BLUE, label="MGS")
ax.loglog(conds, L_q, "^-", color=GRAY, label="np.linalg.qr")
cc = np.array(conds)
ax.loglog(cc, np.minimum(1e-16 * cc, 1), "--", color=BLUE, alpha=0.5)
ax.loglog(cc, np.minimum(1e-16 * cc ** 2, 1), "--", color=ORANGE, alpha=0.5)
ax.set_xlabel("condition number of A")
ax.set_ylabel("largest entry of |Q'Q - I|")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figures/ch11/fig_11_1_orthogonality_loss.png", dpi=150)
plt.close(fig)
for k in (4, 8):
    print(conds[k], L_c[k], L_m[k], L_q[k])
```

![Figure 11.1. Loss of orthogonality against the condition number of $\mathbf{A}$ (log scales). The dashed lines show $10^{-16}$ times the condition number (blue) and its square (orange). Classical Gram-Schmidt climbs at the steeper rate and saturates near 1, modified Gram-Schmidt climbs at the gentler rate, and the library QR stays at rounding level.](../figures/ch11/fig_11_1_orthogonality_loss.png)

The CGS curve rises about a factor of 100 for each factor of 10 in the condition number and reaches 1 near $10^9$, where its orthonormality is gone. The MGS curve rises about a factor of 10 per factor of 10 and is still at $10^{-4}$ for a condition number of $10^{12}$. At condition number $10^4$ the printed losses are $3.7 \times 10^{-10}$ (CGS), $1.6 \times 10^{-13}$ (MGS), and $6.7 \times 10^{-16}$ (library); at $10^8$ they are $7.4 \times 10^{-3}$, $2.9 \times 10^{-9}$, and $4.4 \times 10^{-16}$.

### 11.5.3 Least Squares: QR Against the Normal Equations

Now the regression. A polynomial design has columns $1, t, t^2, \dots, t^d$ evaluated at 30 equally spaced points on $[0, 1]$, and these columns become nearly dependent as $d$ grows. Choose the true coefficients to be all ones and set $\mathbf{y} = \mathbf{X}\boldsymbol{\beta}$ with no noise. The answer is known exactly, and any error in $\hat{\boldsymbol{\beta}}$ is the computer's. We solve by the normal equations and by QR (using `np.linalg.qr` for $\mathbf{Q}$ and $\mathbf{R}$, and our `back_sub`).

```python
t = np.linspace(0, 1, 30)
for d in (3, 7, 11, 13):
    Xd = np.vander(t, d + 1, increasing=True)
    beta_true = np.ones(d + 1)
    yd = Xd @ beta_true
    b_ne = np.linalg.solve(Xd.T @ Xd, Xd.T @ yd)
    Qd, Rd = np.linalg.qr(Xd)
    b_qr = back_sub(Rd, Qd.T @ yd)
    print(d, np.linalg.cond(Xd), np.linalg.norm(b_ne - beta_true),
          np.linalg.norm(b_qr - beta_true))
```

At degree 3 the condition number of $\mathbf{X}$ is $114$ and the errors are $8.9 \times 10^{-13}$ (normal equations) and $1.6 \times 10^{-14}$ (QR). At degree 7 the condition number is $1.1 \times 10^5$ and the errors are $5.8 \times 10^{-7}$ and $2.1 \times 10^{-11}$. At degree 11 it is $1.2 \times 10^8$, and the normal equations are off by $0.89$ (the true coefficients are all 1) while QR is accurate to $2.7 \times 10^{-9}$. At degree 13 the errors are $24$ and $5.7 \times 10^{-7}$. The normal equations lose about twice as many digits as QR, as the squared condition number predicts.

---

## Exercises

### Math Exercises

#### Warm-Up

**11.1.** For each matrix decide whether $\mathbf{Q}'\mathbf{Q} = \mathbf{I}$, whether $\mathbf{Q}\mathbf{Q}' = \mathbf{I}$, and whether it is orthogonal. (a) $\tfrac{1}{\sqrt{2}}\begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}$. (b) $\begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}$. (c) $\tfrac{1}{3}\begin{bmatrix} 2 & -2 & 1 \\ 1 & 2 & 2 \\ 2 & 1 & -2 \end{bmatrix}$. (d) $\tfrac{1}{3}\begin{bmatrix} 1 & 2 \\ 2 & 1 \\ 2 & -2 \end{bmatrix}$.

**11.2.** Let $\mathbf{Q} = \begin{bmatrix} 0.6 & -0.8 \\ 0.8 & 0.6 \end{bmatrix}$, $\mathbf{x} = (1, 0)'$, and $\mathbf{y} = (1, 1)'$. Compute $\mathbf{Q}\mathbf{x}$ and $\mathbf{Q}\mathbf{y}$, and verify that the lengths and the dot product are unchanged, and that the angle between $\mathbf{Q}\mathbf{x}$ and $\mathbf{Q}\mathbf{y}$ is $45^\circ$.

**11.3.** With $\mathbf{Q}$ the matrix of Exercise 11.1(c), solve $\mathbf{Q}\mathbf{x} = (3, 6, 9)'$ without elimination, and check that $\lVert\mathbf{x}\rVert = \lVert\mathbf{b}\rVert$ for $\mathbf{b} = (3, 6, 9)'$.

**11.4.** Apply Gram-Schmidt to $\mathbf{a}_1 = (1, 1, 0)'$, $\mathbf{a}_2 = (1, 0, 1)'$, $\mathbf{a}_3 = (0, 1, 1)'$ and write down $\mathbf{Q}$ and $\mathbf{R}$.

**11.5.** Find the thin QR decomposition (positive diagonal) of $\mathbf{A} = \begin{bmatrix} 3 & 1 \\ 4 & 7 \end{bmatrix}$, verify $\mathbf{Q}\mathbf{R} = \mathbf{A}$, and solve $\mathbf{A}\mathbf{x} = (5, 10)'$ by $\mathbf{R}\mathbf{x} = \mathbf{Q}'\mathbf{b}$.

#### Core

**11.6.** (a) Let $\mathbf{Q}_1$ and $\mathbf{Q}_2$ be $n \times n$ orthogonal matrices. Show that $\mathbf{Q}_1^{-1}$ and $\mathbf{Q}_1\mathbf{Q}_2$ are orthogonal, and that a diagonal orthogonal matrix has diagonal entries $\pm 1$. (b) Prove the converse of Theorem 11.2: if an $m \times n$ matrix $\mathbf{Q}$ satisfies $\lVert\mathbf{Q}\mathbf{x}\rVert = \lVert\mathbf{x}\rVert$ for every $\mathbf{x}$, then its columns are orthonormal. (Hint: expand $\lVert\mathbf{Q}(\mathbf{x} + \mathbf{y})\rVert^2$, then take $\mathbf{x} = \mathbf{e}_i$ and $\mathbf{y} = \mathbf{e}_j$.)

**11.7.** Show that every $2 \times 2$ orthogonal matrix is either a rotation $\begin{bmatrix} c & -s \\ s & c \end{bmatrix}$ or a reflection $\begin{bmatrix} c & s \\ s & -c \end{bmatrix}$ with $c^2 + s^2 = 1$.

**11.8.** Let $\mathbf{Q}$ be $m \times n$ with orthonormal columns. Show that $\mathbf{P} = \mathbf{Q}\mathbf{Q}'$ is symmetric, satisfies $\mathbf{P}^2 = \mathbf{P}$, has $\operatorname{tr}(\mathbf{P}) = n$, and satisfies $\mathbf{P}\mathbf{Q} = \mathbf{Q}$. Conclude that it is the orthogonal projector onto $\mathcal{C}(\mathbf{Q})$.

**11.9.** In Gram-Schmidt, show that $\lVert\mathbf{v}_j\rVert$ is the distance from $\mathbf{a}_j$ to the subspace $\operatorname{span}\{\mathbf{a}_1, \dots, \mathbf{a}_{j-1}\}$. Use it to compute the distance from $(0, 1, 4, 9)'$ to the plane spanned by $(1, 1, 1, 1)'$ and $(0, 1, 2, 3)'$.

**11.10.** Let $\mathbf{A} = \mathbf{Q}\mathbf{R}$ be the thin QR decomposition with positive diagonal, and let $\mathbf{S}$ be a diagonal matrix with diagonal entries $\pm 1$. Show that $\mathbf{A} = (\mathbf{Q}\mathbf{S})(\mathbf{S}\mathbf{R})$ is another factorization into a matrix with orthonormal columns and an upper triangular matrix, and that every such factorization with invertible $\mathbf{R}$ arises this way.

**11.11.** For $\mathbf{A}$ of Exercise 11.5 compute $\mathbf{A}'\mathbf{A}$ and verify $\mathbf{A}'\mathbf{A} = \mathbf{R}'\mathbf{R}$. Then find the Cholesky factor of $\mathbf{A}'\mathbf{A}$ by the method of Chapter 4 and compare it with $\mathbf{R}'$.

**11.12.** Let $\mathbf{x} = (1, 2, 3, 4)'$ and $\mathbf{y} = (2, 1, 4, 3)'$. Find the thin QR decomposition of $\mathbf{X} = [\mathbf{1}\ \ \mathbf{x}]$, solve $\mathbf{R}\hat{\boldsymbol{\beta}} = \mathbf{Q}'\mathbf{y}$, and find $\lVert\mathbf{e}\rVert^2$ by Theorem 11.9. Check it against the residual vector.

#### Stretch

**11.13.** Let $0 < \varepsilon$ be so small that a computer rounds $1 + \varepsilon^2$ to 1 (for example $\varepsilon = 10^{-9}$ in double precision), and $\mathbf{X} = \begin{bmatrix} 1 & 1 \\ \varepsilon & 0 \\ 0 & \varepsilon \end{bmatrix}$. Show that the columns are independent and that $\mathbf{X}'\mathbf{X}$ is invertible, and then that the stored matrix is singular. What does this say about the normal equations?

**11.14.** In the full QR decomposition of Section 11.3.1, show that the columns of $\mathbf{Q}_2$ form an orthonormal basis of $\mathcal{N}(\mathbf{A}')$, and that $\mathbf{I} - \mathbf{Q}\mathbf{Q}' = \mathbf{Q}_2\mathbf{Q}_2'$.

**11.15.** (Correlation and the diagonal of $\mathbf{R}$) Let $\mathbf{A} = [\mathbf{1}\ \ \mathbf{x}_1\ \ \mathbf{x}_2]$ have independent columns, with centered vectors $\mathbf{x}_{1c}$ and $\mathbf{x}_{2c}$ and sample correlation $r$ between $\mathbf{x}_1$ and $\mathbf{x}_2$. (a) Show that $r_{22} = \lVert\mathbf{x}_{1c}\rVert$, $r_{23} = \mathbf{x}_{1c}'\mathbf{x}_{2c}/\lVert\mathbf{x}_{1c}\rVert$, and $r_{33} = \lVert\mathbf{x}_{2c}\rVert\sqrt{1 - r^2}$. (b) What happens to the new information in $\mathbf{x}_2$ as $r \to \pm 1$? (c) Show that for a response $\mathbf{y}$, adding $\mathbf{x}_2$ to the model $[\mathbf{1}\ \ \mathbf{x}_1]$ lowers the sum of squared residuals by exactly $(\mathbf{q}_3'\mathbf{y})^2$.

### Coding Exercises

**11.C1.** Write a two-pass classical Gram-Schmidt: for each column, run the subtraction loop twice, the second time on the cleaned vector, adding the new coefficients into `R`. Apply `cgs`, `mgs`, and your version to the $8 \times 8$ Hilbert matrix and print each loss of orthogonality. What does the extra pass buy?

**11.C2.** Draw a random $6 \times 4$ matrix with `rng.normal` (seed 3), and take its thin $\mathbf{Q}$ from `np.linalg.qr`. Verify numerically that $\mathbf{Q}'\mathbf{Q} = \mathbf{I}$ and that $\lVert\mathbf{Q}\mathbf{x}\rVert = \lVert\mathbf{x}\rVert$ and the angle is preserved for 1000 random pairs. Then take the full $6 \times 6$ $\mathbf{Q}$ (`mode="complete"`), check $\mathbf{Q}'\mathbf{Q} = \mathbf{Q}\mathbf{Q}' = \mathbf{I}$, and (previewing the determinant of Chapter 14 via `np.linalg.det(Q)`) verify that $\lvert\det(\mathbf{Q})\rvert = 1$.

**11.C3.** Simulate $n = 100$ observations (seed 5): $\mathbf{x}_1$ standard normal, $\mathbf{x}_2 = \mathbf{x}_1 + 10^{-6}\,\mathbf{z}_2$, $\mathbf{x}_3 = \mathbf{x}_1 + 10^{-6}\,\mathbf{z}_3$ with $\mathbf{z}_2, \mathbf{z}_3$ standard normal, and $\mathbf{y} = \mathbf{X}\boldsymbol{\beta}$ for $\boldsymbol{\beta} = (1, 2, 3)'$, with no noise. Solve by the normal equations and by QR (with `back_sub`), and print each error and each condition number. Which method is better, and by how many digits?

---

## What Comes Next

This chapter produced orthonormal bases and $\mathbf{A} = \mathbf{Q}\mathbf{R}$, and showed that least squares by QR avoids the squared condition number of the normal equations. Gram-Schmidt is a good way to think about orthogonalization and a poor way to compute it when columns are nearly dependent. Chapter 12 (optional) builds QR from Householder reflections and Givens rotations, which keep $\mathbf{Q}$ orthogonal to rounding accuracy. Chapter 13 treats designs whose columns are exactly dependent, where QR in the form of this chapter stops. Chapter 16 returns to orthogonal matrices when the spectral theorem diagonalizes every symmetric matrix with one.
