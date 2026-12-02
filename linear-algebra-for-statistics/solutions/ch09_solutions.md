# Solutions to Chapter 9

Worked solutions to the exercises of Chapter 9, in the same order as the exercises. Try each exercise before you read its solution.

## Math Exercises

### Warm-Up

**9.1.** The dot products are $\mathbf{u}'\mathbf{v} = 2 + 0 - 2 = 0$, $\mathbf{u}'\mathbf{w} = 1 - 3 + 2 = 0$, and $\mathbf{v}'\mathbf{w} = 2 + 0 - 1 = 1$. So $\mathbf{u} \perp \mathbf{v}$ and $\mathbf{u} \perp \mathbf{w}$, and $\mathbf{v}$, $\mathbf{w}$ are not orthogonal. For the pair $\mathbf{u}, \mathbf{v}$: $\mathbf{u} + \mathbf{v} = (3, -1, 1)'$ has squared length $11$, and $\lVert\mathbf{u}\rVert^2 + \lVert\mathbf{v}\rVert^2 = 6 + 5 = 11$. For the pair $\mathbf{u}, \mathbf{w}$: $\mathbf{u} + \mathbf{w} = (2, 2, 3)'$ has squared length $17$, and $6 + 11 = 17$.

**9.2.** With $\mathbf{A}$ having columns $(1, 1, 0)'$ and $(0, 1, 1)'$, Theorem 9.7 gives $\mathcal{S}^{\perp} = \mathcal{N}(\mathbf{A}')$, the solutions of $x_1 + x_2 = 0$ and $x_2 + x_3 = 0$. Then $x_1 = -x_2$ and $x_3 = -x_2$, so with $x_2 = -1$ the solution is $(1, -1, 1)'$, and $\mathcal{S}^{\perp}$ is the line it spans. Check: $(1, -1, 1)\cdot(1, 1, 0) = 1 - 1 = 0$ and $(1, -1, 1)\cdot(0, 1, 1) = -1 + 1 = 0$.

**9.3.** Here $\mathbf{x}'\mathbf{x} = 25$, so
$$
\mathbf{P}_{\mathcal{S}} = \frac{\mathbf{x}\mathbf{x}'}{\mathbf{x}'\mathbf{x}} = \frac{1}{25}\begin{bmatrix} 9 & 12 \\ 12 & 16 \end{bmatrix}
$$
It is symmetric by inspection. Its square is $\frac{1}{625}\begin{bmatrix} 81 + 144 & 108 + 192 \\ 108 + 192 & 144 + 256 \end{bmatrix} = \frac{1}{625}\begin{bmatrix} 225 & 300 \\ 300 & 400 \end{bmatrix} = \mathbf{P}_{\mathcal{S}}$, and the trace is $(9 + 16)/25 = 1$. For $\mathbf{y} = (7, 1)'$, $\mathbf{x}'\mathbf{y} = 21 + 4 = 25$, so $\mathbf{p} = (25/25)\mathbf{x} = (3, 4)'$ and $\mathbf{r} = \mathbf{y} - \mathbf{p} = (4, -3)'$. Check: $\mathbf{x}'\mathbf{r} = 12 - 12 = 0$.

**9.4.** The Gram matrix is $\mathbf{A}'\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$ with determinant 3, so its inverse is $\tfrac{1}{3}\begin{bmatrix} 2 & -1 \\ -1 & 2 \end{bmatrix}$. Then
$$
\mathbf{A}(\mathbf{A}'\mathbf{A})^{-1} = \frac{1}{3}\begin{bmatrix} 2 & -1 \\ -1 & 2 \\ 1 & 1 \end{bmatrix},
\qquad
\mathbf{P}_{\mathcal{S}} = \frac{1}{3}\begin{bmatrix} 2 & -1 \\ -1 & 2 \\ 1 & 1 \end{bmatrix}\begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \end{bmatrix} = \frac{1}{3}\begin{bmatrix} 2 & -1 & 1 \\ -1 & 2 & 1 \\ 1 & 1 & 2 \end{bmatrix}
$$
For $\mathbf{y} = (3, 0, 0)'$ the first column of $\mathbf{P}_{\mathcal{S}}$ times 3 gives $\mathbf{p} = (2, -1, 1)'$ and $\mathbf{r} = (1, 1, -1)'$. Then $\mathbf{A}'\mathbf{r} = (1 + 0 - 1,\ 0 + 1 - 1)' = \mathbf{0}$, so $\mathbf{r}$ is orthogonal to both columns.

**9.5.** (a) False: $\mathbf{e}_1 \perp \mathbf{e}_2$ and $\mathbf{e}_2 \perp \mathbf{e}_1$, but $\mathbf{e}_1'\mathbf{e}_1 = 1$. (b) True: a vector in both $\mathcal{S}$ and $\mathcal{S}^{\perp}$ is orthogonal to itself, so its squared length is zero (Theorem 9.7). (c) False: $\begin{bmatrix} 1 & -1 \\ 0 & 0 \end{bmatrix}$ is idempotent and not symmetric. (d) True: by the Fundamental Theorem the left null space has dimension $m - r = 5 - 3 = 2$ and the null space has dimension $n - r = 8 - 3 = 5$.

### Core

**9.6.** The entries of $\mathbf{A}'\mathbf{A}$ are $\mathbf{a}_1'\mathbf{a}_1 = 4/4 = 1$, $\mathbf{a}_2'\mathbf{a}_2 = 4/4 = 1$, and $\mathbf{a}_1'\mathbf{a}_2 = (1 + 1 - 1 - 1)/4 = 0$, so $\mathbf{A}'\mathbf{A} = \mathbf{I}_2$. Then $\mathbf{P}_{\mathcal{S}} = \mathbf{A}(\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}' = \mathbf{A}\mathbf{I}\mathbf{A}' = \mathbf{A}\mathbf{A}'$. Also $\mathbf{A}\mathbf{A}'\mathbf{y} = \mathbf{A}(\mathbf{A}'\mathbf{y}) = \sum_j (\mathbf{a}_j'\mathbf{y})\mathbf{a}_j$. For $\mathbf{y} = (4, 2, 0, 2)'$: $\mathbf{a}_1'\mathbf{y} = (4 + 2 + 0 + 2)/2 = 4$ and $\mathbf{a}_2'\mathbf{y} = (4 + 2 - 0 - 2)/2 = 2$. So
$$
\mathbf{p} = 4\cdot\tfrac{1}{2}\begin{bmatrix} 1 \\ 1 \\ 1 \\ 1 \end{bmatrix} + 2\cdot\tfrac{1}{2}\begin{bmatrix} 1 \\ 1 \\ -1 \\ -1 \end{bmatrix} = \begin{bmatrix} 3 \\ 3 \\ 1 \\ 1 \end{bmatrix},
\qquad
\mathbf{r} = \mathbf{y} - \mathbf{p} = \begin{bmatrix} 1 \\ -1 \\ -1 \\ 1 \end{bmatrix}
$$
and $\mathbf{a}_1'\mathbf{r} = (1 - 1 - 1 + 1)/2 = 0$, $\mathbf{a}_2'\mathbf{r} = (1 - 1 + 1 - 1)/2 = 0$.

**9.7.** Fix $\mathbf{y}$. Put $\mathbf{p}_A = \mathbf{A}(\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'\mathbf{y}$ and $\mathbf{p}_B = \mathbf{B}(\mathbf{B}'\mathbf{B})^{-1}\mathbf{B}'\mathbf{y}$. Both lie in $\mathcal{S}$, and by Theorem 9.11(1) both have a residual in $\mathcal{S}^{\perp}$. The theorem says only one vector of $\mathcal{S}$ has this property, so $\mathbf{p}_A = \mathbf{p}_B$. This holds for every $\mathbf{y}$, in particular for $\mathbf{y} = \mathbf{e}_j$, which shows the two matrices have the same $j$th column for every $j$.

**9.8.** The entry in row 1, column 2 of $\mathbf{P}$ is $-1$ and the entry in row 2, column 1 is $0$, so $\mathbf{P} \ne \mathbf{P}'$. For $\mathbf{x} = (1, -1)'$ we get $\mathbf{P}\mathbf{x} = (1 + 1, 0)' = (2, 0)'$, of length $2$, while $\lVert\mathbf{x}\rVert = \sqrt{2}$. An orthogonal projector never lengthens a vector (Theorem 9.14(5)), and it is symmetric (part 1), so $\mathbf{P}$ is not an orthogonal projector. Its column space is spanned by $(1, 0)'$, and the orthogonal projector onto it is $\mathbf{e}_1\mathbf{e}_1'/\mathbf{e}_1'\mathbf{e}_1 = \operatorname{diag}(1, 0)$.

**9.9.** For any $\mathbf{y}$, the vector $\mathbf{P}_{\mathcal{T}}\mathbf{y}$ lies in $\mathcal{T}$, hence in $\mathcal{S}$. The projector $\mathbf{P}_{\mathcal{S}}$ fixes every vector of $\mathcal{S}$ (Theorem 9.14(2)), so $\mathbf{P}_{\mathcal{S}}\mathbf{P}_{\mathcal{T}}\mathbf{y} = \mathbf{P}_{\mathcal{T}}\mathbf{y}$, which gives $\mathbf{P}_{\mathcal{S}}\mathbf{P}_{\mathcal{T}} = \mathbf{P}_{\mathcal{T}}$. Taking transposes and using symmetry, $\mathbf{P}_{\mathcal{T}}\mathbf{P}_{\mathcal{S}} = (\mathbf{P}_{\mathcal{S}}\mathbf{P}_{\mathcal{T}})' = \mathbf{P}_{\mathcal{T}}' = \mathbf{P}_{\mathcal{T}}$. In words, projecting onto the large subspace first and then the small one, or the other way round, ends at the same place as projecting onto the small one directly.

**9.10.** Subtract twice row 1 from row 2 to get $(0, 0, 1)$, then clear above the pivot: the reduced echelon form is $\begin{bmatrix} 1 & 2 & 0 \\ 0 & 0 & 1 \end{bmatrix}$, with pivots in columns 1 and 3, so $r = 2$. Row space: basis $(1, 2, 0)'$ and $(0, 0, 1)'$. Null space (dimension $3 - 2 = 1$): the equations $x_1 + 2x_2 = 0$ and $x_3 = 0$ give the basis $(-2, 1, 0)'$. Column space: pivot columns $(1, 2)'$ and $(1, 3)'$, which span $\mathbb{R}^2$. Left null space: dimension $m - r = 0$, so it is $\{\mathbf{0}\}$. Orthogonality: $(1, 2, 0)\cdot(-2, 1, 0) = 0$ and $(0, 0, 1)\cdot(-2, 1, 0) = 0$. For $\mathbf{x} = (1, 0, 0)'$, the null part is the projection onto the line through $\mathbf{n} = (-2, 1, 0)'$: $\mathbf{x}_n = \frac{\mathbf{n}'\mathbf{x}}{\mathbf{n}'\mathbf{n}}\mathbf{n} = \frac{-2}{5}(-2, 1, 0)' = (\tfrac{4}{5}, -\tfrac{2}{5}, 0)'$. Then $\mathbf{x}_r = \mathbf{x} - \mathbf{x}_n = (\tfrac{1}{5}, \tfrac{2}{5}, 0)' = \tfrac{1}{5}(1, 2, 0)'$, which is in the row space. Finally $\mathbf{A}\mathbf{x} = (1, 2)'$ and $\mathbf{A}\mathbf{x}_r = (\tfrac{1}{5} + \tfrac{4}{5},\ \tfrac{2}{5} + \tfrac{8}{5})' = (1, 2)'$.

**9.11.** Suppose $\mathbf{A}\mathbf{x} = \mathbf{b}$ and $\mathbf{y} \in \mathcal{N}(\mathbf{A}')$. Then $\mathbf{y}'\mathbf{b} = \mathbf{y}'\mathbf{A}\mathbf{x} = (\mathbf{A}'\mathbf{y})'\mathbf{x} = 0$. Conversely, suppose $\mathbf{y}'\mathbf{b} = 0$ for every $\mathbf{y} \in \mathcal{N}(\mathbf{A}')$. Then $\mathbf{b} \in \mathcal{N}(\mathbf{A}')^{\perp} = \mathcal{C}(\mathbf{A})$ by the Fundamental Theorem, so $\mathbf{b} = \mathbf{A}\mathbf{x}$ for some $\mathbf{x}$. For the example, $\mathbf{A}' = \begin{bmatrix} 1 & 2 & 3 \\ 2 & 4 & 6 \end{bmatrix}$ has the single independent equation $y_1 + 2y_2 + 3y_3 = 0$, with null space basis $(-2, 1, 0)'$ and $(-3, 0, 1)'$. For $\mathbf{b} = (1, 2, 3)'$: $-2 + 2 = 0$ and $-3 + 3 = 0$, so a solution exists (indeed $\mathbf{x} = (1, 0)'$). For $\mathbf{b} = (1, 2, 4)'$: $-2 + 2 = 0$ but $-3 + 4 = 1 \ne 0$, so there is no solution.

**9.12.** Lemma 9.10 gives $\mathcal{N}(\mathbf{A}'\mathbf{A}) = \mathcal{N}(\mathbf{A})$. Both $\mathbf{A}'\mathbf{A}$ and $\mathbf{A}$ have $n$ columns, so by rank-nullity $\operatorname{rank}(\mathbf{A}'\mathbf{A}) = n - \operatorname{nullity}(\mathbf{A}'\mathbf{A}) = n - \operatorname{nullity}(\mathbf{A}) = \operatorname{rank}(\mathbf{A})$. Next, $\mathbf{A}'\mathbf{A}\mathbf{x} = \mathbf{A}'(\mathbf{A}\mathbf{x})$ lies in $\mathcal{C}(\mathbf{A}')$, so $\mathcal{C}(\mathbf{A}'\mathbf{A}) \subseteq \mathcal{C}(\mathbf{A}')$ and $\operatorname{rank}(\mathbf{A}'\mathbf{A}) \le \operatorname{rank}(\mathbf{A}')$. Hence $\operatorname{rank}(\mathbf{A}) = \operatorname{rank}(\mathbf{A}'\mathbf{A}) \le \operatorname{rank}(\mathbf{A}')$. Applying this inequality to $\mathbf{A}'$ in place of $\mathbf{A}$ gives $\operatorname{rank}(\mathbf{A}') \le \operatorname{rank}(\mathbf{A}'')= \operatorname{rank}(\mathbf{A})$. The two inequalities give equality.

### Stretch

**9.13.** Every vector of $\mathcal{T}$ is orthogonal to $\mathcal{S}$, so $\mathcal{T} \subseteq \mathcal{S}^{\perp}$, and likewise $\mathcal{S} \subseteq \mathcal{T}^{\perp}$. For any $\mathbf{y}$, $\mathbf{P}_{\mathcal{T}}\mathbf{y} \in \mathcal{T} \subseteq \mathcal{S}^{\perp} = \mathcal{N}(\mathbf{P}_{\mathcal{S}})$, so $\mathbf{P}_{\mathcal{S}}\mathbf{P}_{\mathcal{T}}\mathbf{y} = \mathbf{0}$, and $\mathbf{P}_{\mathcal{S}}\mathbf{P}_{\mathcal{T}} = \mathbf{O}$. Transposing gives $\mathbf{P}_{\mathcal{T}}\mathbf{P}_{\mathcal{S}} = \mathbf{O}$. Let $\mathbf{M} = \mathbf{P}_{\mathcal{S}} + \mathbf{P}_{\mathcal{T}}$. It is symmetric, and
$$
\mathbf{M}^2 = \mathbf{P}_{\mathcal{S}}^2 + \mathbf{P}_{\mathcal{S}}\mathbf{P}_{\mathcal{T}} + \mathbf{P}_{\mathcal{T}}\mathbf{P}_{\mathcal{S}} + \mathbf{P}_{\mathcal{T}}^2 = \mathbf{P}_{\mathcal{S}} + \mathbf{O} + \mathbf{O} + \mathbf{P}_{\mathcal{T}} = \mathbf{M}
$$
By Theorem 9.14(6), $\mathbf{M}$ is the orthogonal projector onto $\mathcal{C}(\mathbf{M})$. It remains to show $\mathcal{C}(\mathbf{M}) = \mathcal{S} + \mathcal{T}$. Each $\mathbf{M}\mathbf{y} = \mathbf{P}_{\mathcal{S}}\mathbf{y} + \mathbf{P}_{\mathcal{T}}\mathbf{y}$ is in $\mathcal{S} + \mathcal{T}$. Conversely, for $\mathbf{s} \in \mathcal{S}$ and $\mathbf{t} \in \mathcal{T}$, $\mathbf{M}(\mathbf{s} + \mathbf{t}) = \mathbf{P}_{\mathcal{S}}\mathbf{s} + \mathbf{P}_{\mathcal{S}}\mathbf{t} + \mathbf{P}_{\mathcal{T}}\mathbf{s} + \mathbf{P}_{\mathcal{T}}\mathbf{t} = \mathbf{s} + \mathbf{0} + \mathbf{0} + \mathbf{t}$, because $\mathbf{t} \in \mathcal{S}^{\perp}$ and $\mathbf{s} \in \mathcal{T}^{\perp}$. So $\mathbf{s} + \mathbf{t} \in \mathcal{C}(\mathbf{M})$.

**9.14.** The matrix $\mathbf{M}$ is symmetric. Since $\mathbf{1}'\mathbf{1} = n$,
$$
\mathbf{M}^2 = \mathbf{I} - \tfrac{2}{n}\mathbf{1}\mathbf{1}' + \tfrac{1}{n^2}\mathbf{1}(\mathbf{1}'\mathbf{1})\mathbf{1}' = \mathbf{I} - \tfrac{2}{n}\mathbf{1}\mathbf{1}' + \tfrac{1}{n}\mathbf{1}\mathbf{1}' = \mathbf{M}
$$
so $\mathbf{M}$ is an orthogonal projector (Theorem 9.14(6)) onto $\mathcal{C}(\mathbf{M}) = \mathcal{N}(\mathbf{M}')^{\perp} = \mathcal{N}(\mathbf{M})^{\perp}$ by the Fundamental Theorem. Now $\mathbf{M}\mathbf{y} = \mathbf{0}$ means $\mathbf{y} = \tfrac{1}{n}(\mathbf{1}'\mathbf{y})\mathbf{1}$, a constant vector, and $\mathbf{M}\mathbf{1} = \mathbf{1} - \mathbf{1} = \mathbf{0}$, so $\mathcal{N}(\mathbf{M}) = \operatorname{span}\{\mathbf{1}\}$ and $\mathcal{C}(\mathbf{M}) = \mathbf{1}^{\perp}$. Next, $\mathbf{M}\mathbf{y} = \mathbf{y} - \tfrac{1}{n}(\mathbf{1}'\mathbf{y})\mathbf{1} = \mathbf{y} - \bar{y}\mathbf{1} = \mathbf{y}_c$. The rank is $\dim\mathbf{1}^{\perp} = n - 1$ by Theorem 9.13. Finally $\mathbf{y}'\mathbf{M}\mathbf{y} = \mathbf{y}'\mathbf{M}'\mathbf{M}\mathbf{y} = \lVert\mathbf{M}\mathbf{y}\rVert^2 = \lVert\mathbf{y}_c\rVert^2$, so $\mathbf{y}'\mathbf{M}\mathbf{y}/(n - 1)$ is the sample variance. For the five scores $\mathbf{y}_c = (-8, -13, 4, -2, 19)'$ and $\mathbf{y}'\mathbf{M}\mathbf{y} = 64 + 169 + 16 + 4 + 361 = 614$.

**9.15.** First, $\mathbf{L}\mathbf{A} = (\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'\mathbf{A} = \mathbf{I}_k$ and $\mathbf{A}\mathbf{L} = \mathbf{A}(\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}' = \mathbf{P}_{\mathcal{C}(\mathbf{A})}$ by definition. Then $\mathbf{A}(\mathbf{L}\mathbf{y}) = \mathbf{P}_{\mathcal{C}(\mathbf{A})}\mathbf{y} = \mathbf{p}$, so $\mathbf{L}\mathbf{y}$ solves $\mathbf{A}\mathbf{c} = \mathbf{p}$. The solution is unique: if $\mathbf{A}\mathbf{c}_1 = \mathbf{A}\mathbf{c}_2$ then $\mathbf{A}(\mathbf{c}_1 - \mathbf{c}_2) = \mathbf{0}$, and independent columns force $\mathbf{c}_1 = \mathbf{c}_2$. So $\mathbf{c} = \mathbf{L}\mathbf{y}$, which is the formula $(\mathbf{A}'\mathbf{A})^{-1}\mathbf{A}'\mathbf{y}$ of Section 9.3. (Equivalently, $\mathbf{L}$ is a left inverse of $\mathbf{A}$.)

**9.16.** The matrix $\mathbf{A}'\mathbf{A}$ is symmetric, so by the Fundamental Theorem applied to it, $\mathcal{C}(\mathbf{A}'\mathbf{A}) = \mathcal{C}((\mathbf{A}'\mathbf{A})') = \mathcal{N}(\mathbf{A}'\mathbf{A})^{\perp}$. By Lemma 9.10, $\mathcal{N}(\mathbf{A}'\mathbf{A}) = \mathcal{N}(\mathbf{A})$, and by the Fundamental Theorem again $\mathcal{N}(\mathbf{A})^{\perp} = \mathcal{C}(\mathbf{A}')$. Hence $\mathcal{C}(\mathbf{A}'\mathbf{A}) = \mathcal{C}(\mathbf{A}')$. For the second statement, apply Lemma 9.10 to the matrix $\mathbf{A}'$: it says $\mathcal{N}((\mathbf{A}')'\mathbf{A}') = \mathcal{N}(\mathbf{A}')$, that is, $\mathcal{N}(\mathbf{A}\mathbf{A}') = \mathcal{N}(\mathbf{A}')$.

The numbers in these solutions can be checked in code.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)

u = np.array([1.0, -1.0, 2.0])
v = np.array([2.0, 0.0, -1.0])
w = np.array([1.0, 3.0, 1.0])
print(u @ v, u @ w, v @ w, (u + v) @ (u + v), (u + w) @ (u + w))

x = np.array([3.0, 4.0])
P = np.outer(x, x) / (x @ x)
print(25 * P, np.allclose(P @ P, P), np.trace(P), P @ [7.0, 1.0])

A = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
P = A @ np.linalg.solve(A.T @ A, A.T)
y = np.array([3.0, 0.0, 0.0])
print(3 * P, P @ y, A.T @ (y - P @ y))

A = 0.5 * np.array([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, -1.0, -1.0]]).T
y = np.array([4.0, 2.0, 0.0, 2.0])
print(A.T @ A, A @ (A.T @ y), y - A @ (A.T @ y))

P = np.array([[1.0, -1.0], [0.0, 0.0]])
xx = np.array([1.0, -1.0])
print(np.allclose(P @ P, P), P @ xx, np.linalg.norm(xx))

A = np.array([[1.0, 2.0, 1.0], [2.0, 4.0, 3.0]])
n = np.array([-2.0, 1.0, 0.0])
print(A @ n, np.linalg.matrix_rank(A))
x = np.array([1.0, 0.0, 0.0])
xn = (n @ x) / (n @ n) * n
xr = x - xn
print(5 * xn, 5 * xr, A @ x, A @ xr)

A = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
for b in ([1.0, 2.0, 3.0], [1.0, 2.0, 4.0]):
    for yv in ([-2.0, 1.0, 0.0], [-3.0, 0.0, 1.0]):
        print(b, yv, np.dot(yv, b), end="; ")
    print(np.linalg.matrix_rank(np.column_stack([A, b])))

M = np.eye(5) - np.ones((5, 5)) / 5
yv = np.array([60.0, 55.0, 72.0, 66.0, 87.0])
print(np.allclose(M @ M, M), np.trace(M), yv @ M @ yv)
```

The output confirms the hand values: the dot products $0, 0, 1$ and squared lengths $11$ and $17$ of Exercise 9.1; $25\mathbf{P}$ and the projection $(3, 4)'$ of 9.3; $3\mathbf{P}$, $\mathbf{p} = (2, -1, 1)'$ and a zero $\mathbf{A}'\mathbf{r}$ in 9.4; $\mathbf{A}'\mathbf{A} = \mathbf{I}$, $\mathbf{p} = (3, 3, 1, 1)'$ and $\mathbf{r} = (1, -1, -1, 1)'$ in 9.6; the lengthening in 9.8; the split of 9.10 (times 5); the two tests of 9.11 (a dot product of 1 with the second null vector for the unreachable $\mathbf{b}$, and an augmented matrix whose rank rises from 1 to 2 for that same $\mathbf{b}$); and $\mathbf{y}'\mathbf{M}\mathbf{y} = 614$ in 9.14.

## Coding Exercises

**9.C1.** The block draws the 200 random cases and tracks the worst error of each of the five quantities.

```python
rng = np.random.default_rng(1)
worst = np.zeros(5)
for _ in range(200):
    n = int(rng.integers(4, 13))
    k = int(rng.integers(1, 4))
    A = rng.normal(size=(n, k))
    y = rng.normal(size=n)
    P = A @ np.linalg.solve(A.T @ A, A.T)
    p = P @ y
    r = y - p
    errs = [np.abs(P - P.T).max(), np.abs(P @ P - P).max(),
            abs(np.trace(P) - k), np.abs(A.T @ r).max(),
            abs(y @ y - p @ p - r @ r)]
    worst = np.maximum(worst, errs)
print(" ".join(f"{e:.1e}" for e in worst))
```

All five worst-case errors are printed in scientific notation and are at the level of rounding error, around $10^{-14}$ or below (see the output), for numbers of size 1 to 10. The formula, the symmetry, the idempotence, the trace, and the right angle all hold to machine precision on every one of the 200 random problems.

**9.C2.** The projection gives the coefficients, which we compare with the library routine and with the truth.

```python
rng = np.random.default_rng(5)
n = 200
hrs = rng.uniform(0, 10, size=n)
sc = 50 + 4 * hrs + 5 * rng.normal(size=n)
X = np.column_stack([np.ones(n), hrs])
coef = np.linalg.solve(X.T @ X, X.T @ sc)
print(coef)
print(np.linalg.lstsq(X, sc, rcond=None)[0])
res = sc - X @ coef
print(res.sum(), res @ hrs)
```

The two routes print the same coefficients, $50.377$ and $3.897$, close to the true intercept $50$ and slope $4$ (the intercept is off by $0.38$ and the slope by $0.10$, which is the size of the noise divided by about $\sqrt{200}$ times the spread of the hours). The residuals add to zero and are orthogonal to the hours, up to rounding (about $10^{-11}$), as Theorem 9.11 requires.

**9.C3.** The near-redundant matrix makes $\mathbf{A}'\mathbf{A}$ nearly singular, so solving with it loses digits.

```python
rng = np.random.default_rng(3)
xs = rng.normal(size=50)
A = np.column_stack([xs, xs + 1e-7 * rng.normal(size=50)])
P1 = A @ np.linalg.solve(A.T @ A, A.T)
U = np.linalg.svd(A, full_matrices=False)[0]
P2 = U @ U.T
for P in (P1, P2):
    print(np.abs(P - P.T).max(), np.abs(P @ P - P).max())
print(np.abs(P1 - P2).max())
```

The formula route has an asymmetry of about $3 \times 10^{-10}$ and an idempotence error of about $7 \times 10^{-3}$, while the SVD route has errors near $10^{-16}$, and the largest entry of the difference of the two projectors is about $0.0077$. The SVD route is the one to trust: its basis is orthonormal to machine precision, and the projector is $\mathbf{U}\mathbf{U}'$ with no inverse. The Gram matrix $\mathbf{A}'\mathbf{A}$ squares the sensitivity of the columns: the two columns of $\mathbf{A}$ differ by about $10^{-7}$, so $\mathbf{A}'\mathbf{A}$ has a direction of size about $10^{-14}$ relative to the largest one, and the solve amplifies rounding error by that factor. Chapter 11 develops QR, which avoids forming the Gram matrix.
