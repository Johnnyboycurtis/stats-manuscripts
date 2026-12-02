# Solutions to Chapter 13

Worked solutions to the exercises of Chapter 13, in the same order as the exercises. Try each exercise before you read its solution.

## Math Exercises

### Warm-Up

**13.1.** Row 2 is twice row 1 and $b_2 = 2b_1$, so the system is the single equation $x_1 + 2x_2 + 3x_3 = 3$ and it is consistent. A particular solution is $\mathbf{x}_p = (3, 0, 0)'$. Solving for $x_1 = 3 - 2x_2 - 3x_3$ with $x_2, x_3$ free gives the special solutions $\mathbf{z}_1 = (-2, 1, 0)'$ and $\mathbf{z}_2 = (-3, 0, 1)'$, so

$$
\mathbf{x} = \begin{bmatrix} 3 \\ 0 \\ 0 \end{bmatrix} + s\begin{bmatrix} -2 \\ 1 \\ 0 \end{bmatrix} + t\begin{bmatrix} -3 \\ 0 \\ 1 \end{bmatrix}
$$

The rank is 1, so the nullity is $3 - 1 = 2$.

**13.2.** The matrix has rank 1, since column 2 is twice column 1. For $\mathbf{b} = (1, 2, 3)'$ the augmented matrix has columns $(1,2,3)'$, $(2,4,6)'$, $(1,2,3)'$, all multiples of one vector, so its rank is 1 and the system is consistent ($\mathbf{x} = (1, 0)'$ works). For $\mathbf{b}^{\ast} = (1, 2, 4)'$ the third column is not a multiple of $(1, 2, 3)'$, so the augmented rank is 2, which exceeds 1, and the system is inconsistent.

**13.3.** Write $\mathbf{A} = \mathbf{f}\mathbf{f}'$ with $\mathbf{f} = (1, 2)'$. Then $\mathbf{A}\mathbf{G}\mathbf{A} = \mathbf{f}(\mathbf{f}'\mathbf{G}\mathbf{f})\mathbf{f}' = (\mathbf{f}'\mathbf{G}\mathbf{f})\mathbf{A}$, so $\mathbf{G}$ is a generalized inverse exactly when $\mathbf{f}'\mathbf{G}\mathbf{f} = G_{11} + 2G_{12} + 2G_{21} + 4G_{22} = 1$. The four candidates give $1$, $4$, $2$, and $3 - 2 = 1$. So the first and fourth are generalized inverses, and the second and third are not.

**13.4.** Take $\mathbf{F} = \mathbf{f}$ and $\mathbf{G} = \mathbf{f}'$, a rank factorization. Then $\mathbf{G}\mathbf{G}' = \mathbf{f}'\mathbf{f} = 5$ and $\mathbf{F}'\mathbf{F} = 5$, so

$$
\mathbf{A}^{+} = \mathbf{f}\cdot\tfrac15\cdot\tfrac15\cdot\mathbf{f}' = \frac{1}{25}\begin{bmatrix} 1 & 2 \\ 2 & 4 \end{bmatrix}
$$

The minimum-norm solution of $\mathbf{A}\mathbf{x} = (3, 6)'$ is $\mathbf{A}^{+}(3, 6)' = \tfrac{1}{25}(3 + 12,\ 6 + 24)' = (0.6, 1.2)'$. Check: $0.6 + 2(1.2) = 3$, and $(0.6, 1.2)'$ is a multiple of the row $(1, 2)$, the foot of the perpendicular from the origin to the line $x_1 + 2x_2 = 3$.

**13.5.** The matrix $\mathbf{D}^{+} = \operatorname{diag}(\tfrac12, 0, -\tfrac13)$ inverts the nonzero diagonal entries and keeps the zero. Both $\mathbf{D}\mathbf{D}^{+}$ and $\mathbf{D}^{+}\mathbf{D}$ equal $\operatorname{diag}(1, 0, 1)$, which is symmetric (conditions 3 and 4). Condition 1: $\mathbf{D}\mathbf{D}^{+}\mathbf{D} = \operatorname{diag}(2\cdot\tfrac12\cdot 2,\ 0,\ (-3)(-\tfrac13)(-3)) = \operatorname{diag}(2, 0, -3) = \mathbf{D}$. Condition 2: $\mathbf{D}^{+}\mathbf{D}\mathbf{D}^{+} = \operatorname{diag}(\tfrac12\cdot 2\cdot\tfrac12,\ 0,\ (-\tfrac13)(-3)(-\tfrac13)) = \mathbf{D}^{+}$.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)
rank = np.linalg.matrix_rank


def rref_with_E(M, tol=1e-10):
    """Reduced row echelon form R = E M, the pivot columns, and E."""
    M = np.array(M, dtype=float)
    m, n = M.shape
    W = np.column_stack([M, np.eye(m)])
    piv = []
    row = 0
    for col in range(n):
        if row == m:
            break
        k = row + np.argmax(np.abs(W[row:, col]))
        if abs(W[k, col]) < tol:
            continue
        W[[row, k]] = W[[k, row]]
        W[row] = W[row] / W[row, col]
        for i in range(m):
            if i != row:
                W[i] = W[i] - W[i, col] * W[row]
        piv.append(col)
        row += 1
    return W[:, :n], piv, W[:, n:]


def g_inverse(M):
    """A generalized inverse: row p_i of the result is row i of E."""
    R, piv, E = rref_with_E(M)
    m, n = np.shape(M)
    H = np.zeros((n, m))
    H[piv, :] = E[:len(piv), :]
    return H


# hand checks for the Warm-Up exercises
A1 = np.array([[1, 2, 3], [2, 4, 6]], dtype=float)
print(rank(A1), np.allclose(A1 @ np.array([3.0, 0, 0]), [3, 6]))
A2 = np.array([[1, 2], [2, 4], [3, 6]], dtype=float)
for bb in ([1, 2, 3], [1, 2, 4]):
    print(rank(A2), rank(np.column_stack([A2, bb])))
A3 = np.array([[1, 2], [2, 4]], dtype=float)
for Gc in ([[1, 0], [0, 0]], [[0, 0], [0, 1]], [[0, 1], [0, 0]],
           [[3, -1], [0, 0]]):
    Gc = np.array(Gc, dtype=float)
    print(np.allclose(A3 @ Gc @ A3, A3))
print(np.allclose(np.linalg.pinv(A3), A3 / 25), np.linalg.pinv(A3) @ [3, 6])
D = np.diag([2.0, 0, -3])
print(np.linalg.pinv(D))
# Exercise 13.15 with hours and minutes (c = 60)
h = np.array([2.0, 3, 5, 6, 9])
Xc = np.column_stack([h, 60 * h])
yy = np.array([60.0, 55, 72, 66, 87])
bc = np.linalg.pinv(Xc) @ yy
print(bc, bc[0] + 60 * bc[1])
print(bc * 3601 / (bc[0] + 60 * bc[1]))
```

The output shows ranks $1$, the two consistency checks for Exercise 13.2 (augmented rank 1, then 2), the four tests of Exercise 13.3 (`True`, `False`, `False`, `True`), the check $\mathbf{A}^{+} = \mathbf{A}/25$ with $\mathbf{A}^{+}(3, 6)' = (0.6, 1.2)'$, and $\mathbf{D}^{+}$.

### Core

**13.6.** *Consistent for every $\mathbf{b}$.* The system is consistent for every $\mathbf{b}$ exactly when every $\mathbf{b} \in \mathbb{R}^m$ lies in $\mathcal{C}(\mathbf{A})$, that is, when $\mathcal{C}(\mathbf{A}) = \mathbb{R}^m$. This holds exactly when $\dim\mathcal{C}(\mathbf{A}) = m$ (a subspace of $\mathbb{R}^m$ of dimension $m$ is all of it), that is, when $\operatorname{rank}(\mathbf{A}) = m$. *At most one solution.* If $\mathcal{N}(\mathbf{A}) = \{\mathbf{0}\}$ and $\mathbf{x}, \mathbf{x}'$ both solve $\mathbf{A}\mathbf{x} = \mathbf{b}$, then $\mathbf{x} - \mathbf{x}' \in \mathcal{N}(\mathbf{A})$ is $\mathbf{0}$. If $\mathcal{N}(\mathbf{A})$ contains some $\mathbf{z} \ne \mathbf{0}$, then $\mathbf{b} = \mathbf{0}$ has the two solutions $\mathbf{0}$ and $\mathbf{z}$. So uniqueness for all $\mathbf{b}$ holds exactly when $\mathcal{N}(\mathbf{A}) = \{\mathbf{0}\}$, that is, nullity 0, which by rank-nullity is $\operatorname{rank}(\mathbf{A}) = n$.

**13.7.** A vector $\mathbf{y}$ has $\mathbf{y}'\mathbf{A} = \mathbf{0}'$ exactly when $\mathbf{y}'\mathbf{a}_{\ast j} = 0$ for every column of $\mathbf{A}$, that is, when $\mathbf{y}$ is orthogonal to $\mathcal{C}(\mathbf{A})$. So $\mathcal{N}(\mathbf{A}') = \mathcal{C}(\mathbf{A})^{\perp}$, and the condition says $\mathbf{b}$ is orthogonal to every vector of $\mathcal{C}(\mathbf{A})^{\perp}$, which means $\mathbf{b} \in (\mathcal{C}(\mathbf{A})^{\perp})^{\perp} = \mathcal{C}(\mathbf{A})$. By the solvability theorem of Chapter 5 this is consistency. (The easy direction: if $\mathbf{A}\mathbf{x} = \mathbf{b}$ then $\mathbf{y}'\mathbf{b} = \mathbf{y}'\mathbf{A}\mathbf{x} = 0$.)

**13.8.** Transposing $\mathbf{A}\mathbf{A}^{-}\mathbf{A} = \mathbf{A}$ gives $\mathbf{A}'(\mathbf{A}^{-})'\mathbf{A}' = \mathbf{A}'$, so $(\mathbf{A}^{-})'$ is a generalized inverse of $\mathbf{A}'$. Let $\mathbf{H} = \mathbf{A}^{-}\mathbf{A}\mathbf{A}^{-}$. Then $\mathbf{A}\mathbf{H}\mathbf{A} = (\mathbf{A}\mathbf{A}^{-}\mathbf{A})\mathbf{A}^{-}\mathbf{A} = \mathbf{A}\mathbf{A}^{-}\mathbf{A} = \mathbf{A}$, so $\mathbf{H}$ is a generalized inverse. Also $\mathbf{H}\mathbf{A}\mathbf{H} = \mathbf{A}^{-}(\mathbf{A}\mathbf{A}^{-}\mathbf{A})\mathbf{A}^{-}\mathbf{A}\mathbf{A}^{-} = \mathbf{A}^{-}\mathbf{A}\mathbf{A}^{-}\mathbf{A}\mathbf{A}^{-} = \mathbf{A}^{-}(\mathbf{A}\mathbf{A}^{-}\mathbf{A})\mathbf{A}^{-} = \mathbf{A}^{-}\mathbf{A}\mathbf{A}^{-} = \mathbf{H}$, which is condition 2.

**13.9.** If $\mathbf{A}$ is invertible and $\mathbf{A}\mathbf{G}\mathbf{A} = \mathbf{A}$, multiply on the left and on the right by $\mathbf{A}^{-1}$ to get $\mathbf{G} = \mathbf{A}^{-1}$. Now let $\mathbf{A}$ be $m \times n$ and not invertible, with rank $r$. Then $r < n$ or $r < m$: if $r = n = m$ the matrix would be invertible, and if $m \ne n$ then $r \le \min(m, n)$ is smaller than $\max(m, n)$. Let $\mathbf{G}$ be a generalized inverse (it exists by Theorem 13.9). If $r < n$, then $\mathbf{G}\mathbf{A}$ has rank $r < n$ (Theorem 13.11), so $\mathbf{G}\mathbf{A} \ne \mathbf{I}_n$ and $\mathbf{I}_n - \mathbf{G}\mathbf{A}$ has a nonzero column $\mathbf{c}$ in some position $j$. With $\mathbf{U} = \mathbf{e}_j\mathbf{e}_1'$ ($\mathbf{e}_j \in \mathbb{R}^n$, $\mathbf{e}_1 \in \mathbb{R}^m$), $(\mathbf{I}_n - \mathbf{G}\mathbf{A})\mathbf{U} = \mathbf{c}\,\mathbf{e}_1' \ne \mathbf{O}$, so $\mathbf{G} + (\mathbf{I}_n - \mathbf{G}\mathbf{A})\mathbf{U}$ is a second generalized inverse by Theorem 13.12. If $r < m$, then $\mathbf{I}_m - \mathbf{A}\mathbf{G} \ne \mathbf{O}$ has a nonzero row $\mathbf{c}'$ in position $i$, and $\mathbf{V} = \mathbf{e}_1\mathbf{e}_i'$ gives $\mathbf{V}(\mathbf{I}_m - \mathbf{A}\mathbf{G}) = \mathbf{e}_1\mathbf{c}' \ne \mathbf{O}$ and a second generalized inverse.

**13.10.** The four conditions for the pair $(\mathbf{A}, \mathbf{B})$ are mapped to each other when we swap $\mathbf{A}$ and $\mathbf{B}$: condition 1 becomes condition 2, and condition 3 becomes condition 4. So if $\mathbf{B} = \mathbf{A}^{+}$ satisfies the four conditions for $\mathbf{A}$, then $\mathbf{A}$ satisfies them for $\mathbf{B}$, and by uniqueness $\mathbf{A} = \mathbf{B}^{+} = (\mathbf{A}^{+})^{+}$. For the transpose, transposing conditions 1 and 2 gives $\mathbf{A}'(\mathbf{A}^{+})'\mathbf{A}' = \mathbf{A}'$ and $(\mathbf{A}^{+})'\mathbf{A}'(\mathbf{A}^{+})' = (\mathbf{A}^{+})'$. Also $\mathbf{A}'(\mathbf{A}^{+})' = (\mathbf{A}^{+}\mathbf{A})' = \mathbf{A}^{+}\mathbf{A}$ by condition 4, and this matrix is symmetric, which is condition 3 for the pair $(\mathbf{A}', (\mathbf{A}^{+})')$. Likewise $(\mathbf{A}^{+})'\mathbf{A}' = (\mathbf{A}\mathbf{A}^{+})' = \mathbf{A}\mathbf{A}^{+}$ is symmetric, which is condition 4. By uniqueness, $(\mathbf{A}')^{+} = (\mathbf{A}^{+})'$.

**13.11.** Let $\mathbf{B} = (\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'$, where $\mathbf{A}'\mathbf{A}$ is invertible by Chapter 7. Then $\mathbf{B}\mathbf{A} = \mathbf{I}_n$, which is symmetric (condition 4), and $\mathbf{A}\mathbf{B} = \mathbf{A}(\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'$ has transpose $\mathbf{A}(\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'$, since $(\mathbf{A}'\mathbf{A})^{-1}$ is symmetric (condition 3). Then $\mathbf{A}\mathbf{B}\mathbf{A} = \mathbf{A}\mathbf{I}_n = \mathbf{A}$ and $\mathbf{B}\mathbf{A}\mathbf{B} = \mathbf{I}_n\mathbf{B} = \mathbf{B}$. If $\mathbf{Q}'\mathbf{Q} = \mathbf{I}$, then $\mathbf{Q}\mathbf{x} = \mathbf{0}$ implies $\mathbf{x} = \mathbf{Q}'\mathbf{Q}\mathbf{x} = \mathbf{0}$, so $\mathbf{Q}$ has full column rank, and $\mathbf{Q}^{+} = (\mathbf{Q}'\mathbf{Q})^{-1}\mathbf{Q}' = \mathbf{Q}'$.

### Stretch

**13.12.** By the proof of Theorem 13.19, the solutions of the normal equations are the least squares solutions $\mathbf{x}^{+} + \mathbf{z}$ with $\mathbf{z} \in \mathcal{N}(\mathbf{A})$, and $\mathbf{x}^{+} = \mathbf{A}^{+}\mathbf{b} \in \mathcal{C}(\mathbf{A}')$. If $\mathbf{x}^{+} + \mathbf{z} \in \mathcal{C}(\mathbf{A}')$ too, then $\mathbf{z} \in \mathcal{C}(\mathbf{A}')$. Every vector of $\mathcal{N}(\mathbf{A})$ is orthogonal to every row of $\mathbf{A}$, hence to $\mathcal{C}(\mathbf{A}')$, so $\mathbf{z}'\mathbf{z} = 0$ and $\mathbf{z} = \mathbf{0}$. Only $\mathbf{x}^{+}$ qualifies. For the second claim, if $\mathbf{A}\mathbf{x} = \mathbf{b}$, then $\mathbf{A}^{+}\mathbf{b} = \mathbf{A}^{+}\mathbf{A}\mathbf{x}$, which is the orthogonal projection of $\mathbf{x}$ onto the row space by Theorem 13.18.

**13.13.** By Theorem 13.11, $\mathbf{A}\mathbf{G}$ is idempotent with column space $\mathcal{C}(\mathbf{A})$, and it is symmetric by hypothesis. The first step of the proof of Theorem 13.18 shows that a symmetric idempotent matrix is the orthogonal projector onto its column space, so $\mathbf{A}\mathbf{G} = \mathbf{P}_{\mathcal{C}(\mathbf{A})}$. Then $\mathbf{A}(\mathbf{G}\mathbf{b}) = \mathbf{P}_{\mathcal{C}(\mathbf{A})}\mathbf{b}$, and $\mathbf{G}\mathbf{b}$ is a least squares solution by the characterization in the proof of Theorem 13.19.

**13.14.** The design has $k + 1$ columns. The $k$ indicators are independent (the groups are nonempty and disjoint) and their sum is the column of ones, so the rank is $k$ and the nullity is 1, with $\mathbf{z} = (1, -1, \dots, -1)'$ spanning the null space: $\mathbf{X}\mathbf{z}$ has entry $1 - 1 = 0$ in every row. A coefficient vector $(\mu, \alpha_1, \dots, \alpha_k)'$ gives fitted value $\mu + \alpha_j$ for a subject of group $j$, so every least squares solution satisfies $\mu + \alpha_j = \bar{y}_j$. The minimum-norm solution lies in the row space, which is orthogonal to $\mathbf{z}$ (Theorem 13.19), so $\mu - (\alpha_1 + \cdots + \alpha_k) = 0$. Summing the $k$ fitted-value equations, $k\mu + (\alpha_1 + \cdots + \alpha_k) = (k + 1)\mu = \sum_j \bar{y}_j$. So $\mu = \sum_j \bar{y}_j/(k + 1)$ and $\alpha_j = \bar{y}_j - \mu$. For Example 13.20, $k = 3$ and $\sum\bar{y}_j = 225$, so $\mu = 225/4 = 56.25$ and the effects are $17.75$, $7.75$, $30.75$, as found there.

**13.15.** Since $\mathbf{X}\mathbf{b} = (b_1 + c\,b_2)\mathbf{h} = s\,\mathbf{h}$, and every least squares solution has the same fitted vector $\mathbf{P}_{\mathcal{C}(\mathbf{X})}\mathbf{y}$, with $\mathbf{h} \ne \mathbf{0}$, the number $s$ is the same for all of them. The design has rank 1, and $\mathbf{X}(c, -1)' = c\,\mathbf{h} - c\,\mathbf{h} = \mathbf{0}$, so $\mathcal{N}(\mathbf{X}) = \operatorname{span}\{(c, -1)'\}$. The minimum-norm solution is orthogonal to $(c, -1)'$, and the vectors of $\mathbb{R}^2$ orthogonal to it are multiples of $(1, c)'$. So $\mathbf{b} = \tau(1, c)'$ with $s = \tau + c\cdot c\,\tau = \tau(1 + c^2)$, giving $\tau = s/(1 + c^2)$ and $\mathbf{b} = \bigl(s/(1 + c^2),\ c\,s/(1 + c^2)\bigr)'$. With $c = 60$ (hours and minutes) nearly all of the slope goes to the minutes column, because a unit step in minutes costs so little norm, and the printout in the first code block shows $b_1 = 0.003$ and $b_2 = 0.196$ for the five students, with $b_1 + 60b_2 = 11.77$. In other units the split changes, so the minimum-norm solution describes the coefficient vector in the units of the columns and is not unit-free.

**13.16.** By Theorem 13.5 the normal equations $\mathbf{X}'\mathbf{X}\boldsymbol{\beta} = \mathbf{X}'\mathbf{y}$ are consistent, so by Theorem 13.13 (with $\mathbf{X}'\mathbf{X}$ in the role of $\mathbf{A}$ and $\mathbf{X}'\mathbf{y}$ in the role of $\mathbf{b}$), $\boldsymbol{\beta} = (\mathbf{X}'\mathbf{X})^{-}\mathbf{X}'\mathbf{y}$ is a solution. If $\boldsymbol{\beta}_1$ and $\boldsymbol{\beta}_2$ come from two choices of generalized inverse, then $\mathbf{z} = \boldsymbol{\beta}_1 - \boldsymbol{\beta}_2$ satisfies $\mathbf{X}'\mathbf{X}\mathbf{z} = \mathbf{0}$, so $\mathbf{z} \in \mathcal{N}(\mathbf{X}'\mathbf{X}) = \mathcal{N}(\mathbf{X})$ by Chapter 7, and $\mathbf{X}\boldsymbol{\beta}_1 = \mathbf{X}\boldsymbol{\beta}_2$. So the fitted vector does not depend on the choice. By the proof of Theorem 13.19 it is $\mathbf{P}_{\mathcal{C}(\mathbf{X})}\mathbf{y}$.

## Coding Exercises

**13.C1.** The random $6 \times 5$ matrix of rank 3 is a product of a $6 \times 3$ and a $3 \times 5$ random matrix. The first generalized inverse comes from the reduced echelon form, and the second from Theorem 13.12.

```python
rng = np.random.default_rng(5)
A = rng.normal(size=(6, 3)) @ rng.normal(size=(3, 5))
G1 = g_inverse(A)
U = rng.normal(size=(5, 6))
V = rng.normal(size=(5, 6))
G2 = (G1 + (np.eye(5) - G1 @ A) @ U
      + V @ (np.eye(6) - A @ G1))
print(rank(A), np.allclose(A @ G1 @ A, A), np.allclose(A @ G2 @ A, A))
b_in = A @ rng.normal(size=5)
b_out = rng.normal(size=6)
print(np.allclose(G1 @ b_in, G2 @ b_in))
print(np.allclose(A @ G1 @ b_in, A @ G2 @ b_in),
      np.allclose(A @ G1 @ b_in, b_in))
print(np.allclose(A @ G1 @ b_out, A @ G2 @ b_out))
print(np.allclose(A @ G1 @ b_out, b_out))
```

Both satisfy $\mathbf{A}\mathbf{A}^{-}\mathbf{A} = \mathbf{A}$. For $\mathbf{b}$ in the column space the two give different solutions $\mathbf{A}^{-}\mathbf{b}$ (`False`) with the same product $\mathbf{A}\mathbf{A}^{-}\mathbf{b} = \mathbf{b}$ (`True`, `True`). For $\mathbf{b}$ outside the column space, $\mathbf{A}\mathbf{A}^{-}\mathbf{b}$ differs between the two and differs from $\mathbf{b}$ (`False`, `False`), so these generalized inverses give no least squares fit there.

**13.C2.** The matrix $\mathbf{I} - \mathbf{A}^{-}\mathbf{A}$ has rank $6 - 3 = 3$, and its columns span $\mathcal{N}(\mathbf{A})$ (Theorem 13.13), so adding random multiples of them to $\mathbf{x}^{+}$ gives random solutions.

```python
rng = np.random.default_rng(9)
A = rng.normal(size=(3, 6))
b = rng.normal(size=3)
x_plus = np.linalg.pinv(A) @ b
Gi = g_inverse(A)
N = np.eye(6) - Gi @ A
print(rank(N), np.allclose(A @ N, 0))
norms = []
for _ in range(2000):
    x = x_plus + N @ rng.normal(size=6) * 3
    assert np.allclose(A @ x, b)
    norms.append(np.linalg.norm(x))
print(np.linalg.norm(x_plus), min(norms))
print(N.T @ x_plus)
print(np.allclose(N.T @ x_plus, 0))
```

The minimum-norm solution has norm $0.707$, and the shortest of 2,000 other solutions has norm $0.919$, which is longer. Its dot products with the null space columns are zero (up to rounding), so it is orthogonal to $\mathcal{N}(\mathbf{A})$. The Pythagorean argument of Theorem 13.19 explains both: $\lVert\mathbf{x}^{+} + \mathbf{z}\rVert^2 = \lVert\mathbf{x}^{+}\rVert^2 + \lVert\mathbf{z}\rVert^2$ for every null vector $\mathbf{z}$.

**13.C3.**

```python
rng = np.random.default_rng(21)
grp = np.repeat(np.arange(3), 40)
true_means = np.array([10.0, 14.0, 9.0])
y = true_means[grp] + rng.normal(0, 2, size=120)
X = np.column_stack([np.ones(120), np.eye(3)[grp]])
ybar = np.array([y[grp == j].mean() for j in range(3)])
b_mn = np.linalg.pinv(X) @ y
mu = ybar.sum() / 4
print(ybar, b_mn, mu, ybar - mu)
Xb = X[:, [0, 2, 3]]
b_base = np.linalg.lstsq(Xb, y, rcond=None)[0]
b_zero = np.array([ybar.mean(), *(ybar - ybar.mean())])
print(b_base, b_zero)
fit_mn = X @ b_mn
print(np.allclose(fit_mn, Xb @ b_base), np.allclose(fit_mn, X @ b_zero))
print(np.allclose(fit_mn, ybar[grp]))
print(np.linalg.norm(b_mn), np.linalg.norm(b_zero))
```

The group means are $10.26$, $13.86$, and $8.93$ (the truth is $10$, $14$, $9$). The minimum-norm coefficients are $(8.261, 1.996, 5.595, 0.670)$, equal to the formula $\mu = \sum_j\bar{y}_j/4 = 8.261$ and $\alpha_j = \bar{y}_j - \mu$ of Exercise 13.14. The baseline fit is $(10.257, 3.600, -1.326)$ and the effects-add-to-zero vector is $(11.014, -0.758, 2.842, -2.084)$. All three give the fitted values equal to the group means (`True`, `True`, `True`), and the minimum-norm vector has the smallest norm ($10.20$ against $11.59$ for the sum-to-zero vector).
