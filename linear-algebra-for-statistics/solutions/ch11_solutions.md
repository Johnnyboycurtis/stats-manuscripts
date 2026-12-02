# Solutions to Chapter 11

Worked solutions to the exercises of Chapter 11, in the same order as the exercises. Try each exercise before you read its solution.

## Math Exercises

### Warm-Up

**11.1.** (a) The columns are $(1, 1)'/\sqrt{2}$ and $(1, -1)'/\sqrt{2}$. Each has length 1 and the dot product is $\tfrac{1}{2}(1 - 1) = 0$. The matrix is square, so $\mathbf{Q}'\mathbf{Q} = \mathbf{Q}\mathbf{Q}' = \mathbf{I}$ and it is orthogonal.

(b) Each column has squared length 2, so $\mathbf{Q}'\mathbf{Q} = 2\mathbf{I} \ne \mathbf{I}$, and likewise $\mathbf{Q}\mathbf{Q}' = 2\mathbf{I}$. It is not orthogonal.

(c) The columns are $\tfrac{1}{3}(2, 1, 2)'$, $\tfrac{1}{3}(-2, 2, 1)'$, $\tfrac{1}{3}(1, 2, -2)'$. Each has squared length $\tfrac{1}{9}(4 + 1 + 4) = 1$. The dot products are $\tfrac{1}{9}(-4 + 2 + 2) = 0$, $\tfrac{1}{9}(2 + 2 - 4) = 0$, and $\tfrac{1}{9}(-2 + 4 - 2) = 0$. So $\mathbf{Q}'\mathbf{Q} = \mathbf{I}$, and since the matrix is square, $\mathbf{Q}\mathbf{Q}' = \mathbf{I}$ too. It is orthogonal.

(d) The columns $\tfrac{1}{3}(1, 2, 2)'$ and $\tfrac{1}{3}(2, 1, -2)'$ have length 1 and dot product $\tfrac{1}{9}(2 + 2 - 4) = 0$, so $\mathbf{Q}'\mathbf{Q} = \mathbf{I}_2$. But $\mathbf{Q}\mathbf{Q}'$ is $3 \times 3$ with $(1, 1)$ entry $\tfrac{1}{9}(1 + 4) = \tfrac{5}{9} \ne 1$, so $\mathbf{Q}\mathbf{Q}' \ne \mathbf{I}$. The matrix is not square, so it is not orthogonal.

**11.2.** $\mathbf{Q}\mathbf{x} = (0.6, 0.8)'$ and $\mathbf{Q}\mathbf{y} = (0.6 - 0.8, 0.8 + 0.6)' = (-0.2, 1.4)'$. Lengths: $\lVert\mathbf{Q}\mathbf{x}\rVert^2 = 0.36 + 0.64 = 1 = \lVert\mathbf{x}\rVert^2$ and $\lVert\mathbf{Q}\mathbf{y}\rVert^2 = 0.04 + 1.96 = 2 = \lVert\mathbf{y}\rVert^2$. Dot products: $(\mathbf{Q}\mathbf{x})'(\mathbf{Q}\mathbf{y}) = -0.12 + 1.12 = 1 = \mathbf{x}'\mathbf{y}$. The cosine of the angle is $1/(1\cdot\sqrt{2})$, so the angle is $45^\circ$, the same as the angle between $\mathbf{x}$ and $\mathbf{y}$.

**11.3.** By Theorem 11.2, $\mathbf{x} = \mathbf{Q}'\mathbf{b}$. With $\mathbf{Q}' = \tfrac{1}{3}\begin{bmatrix} 2 & 1 & 2 \\ -2 & 2 & 1 \\ 1 & 2 & -2 \end{bmatrix}$,

$$
\mathbf{x} = \frac{1}{3}\begin{bmatrix} 6 + 6 + 18 \\ -6 + 12 + 9 \\ 3 + 12 - 18 \end{bmatrix} = \begin{bmatrix} 10 \\ 5 \\ -1 \end{bmatrix}
$$

Check: $\mathbf{Q}\mathbf{x} = \tfrac{1}{3}(20 - 10 - 1,\ 10 + 10 - 2,\ 20 + 5 + 2)' = (3, 6, 9)'$. Lengths: $\lVert\mathbf{x}\rVert^2 = 100 + 25 + 1 = 126 = 9 + 36 + 81 = \lVert\mathbf{b}\rVert^2$.

**11.4.** Step 1: $\lVert\mathbf{a}_1\rVert = \sqrt{2}$, $\mathbf{q}_1 = (1, 1, 0)'/\sqrt{2}$.

Step 2: $r_{12} = \mathbf{q}_1'\mathbf{a}_2 = 1/\sqrt{2}$, so $\mathbf{v}_2 = (1, 0, 1)' - \tfrac{1}{\sqrt{2}}\cdot\tfrac{1}{\sqrt{2}}(1, 1, 0)' = (\tfrac{1}{2}, -\tfrac{1}{2}, 1)'$ with squared length $\tfrac{1}{4} + \tfrac{1}{4} + 1 = \tfrac{3}{2}$. So $r_{22} = \sqrt{3/2} = \sqrt{6}/2$ and $\mathbf{q}_2 = (1, -1, 2)'/\sqrt{6}$.

Step 3: $r_{13} = \mathbf{q}_1'\mathbf{a}_3 = 1/\sqrt{2}$ and $r_{23} = \mathbf{q}_2'\mathbf{a}_3 = (0 - 1 + 2)/\sqrt{6} = 1/\sqrt{6}$. Then $\mathbf{v}_3 = (0, 1, 1)' - \tfrac{1}{2}(1, 1, 0)' - \tfrac{1}{6}(1, -1, 2)' = (-\tfrac{2}{3}, \tfrac{2}{3}, \tfrac{2}{3})'$, with squared length $\tfrac{4}{3}$, so $r_{33} = 2/\sqrt{3}$ and $\mathbf{q}_3 = (-1, 1, 1)'/\sqrt{3}$. Therefore

$$
\mathbf{Q} = \begin{bmatrix} 1/\sqrt{2} & 1/\sqrt{6} & -1/\sqrt{3} \\ 1/\sqrt{2} & -1/\sqrt{6} & 1/\sqrt{3} \\ 0 & 2/\sqrt{6} & 1/\sqrt{3} \end{bmatrix},
\qquad
\mathbf{R} = \begin{bmatrix} \sqrt{2} & 1/\sqrt{2} & 1/\sqrt{2} \\ 0 & \sqrt{6}/2 & 1/\sqrt{6} \\ 0 & 0 & 2/\sqrt{3} \end{bmatrix}
$$

**11.5.** Step 1: $\lVert(3, 4)'\rVert = 5$, $r_{11} = 5$, $\mathbf{q}_1 = (3, 4)'/5$. Step 2: $r_{12} = \mathbf{q}_1'\mathbf{a}_2 = (3 + 28)/5 = 31/5$ and

$$
\mathbf{v}_2 = \begin{bmatrix} 1 \\ 7 \end{bmatrix} - \frac{31}{5}\cdot\frac{1}{5}\begin{bmatrix} 3 \\ 4 \end{bmatrix}
= \frac{1}{25}\begin{bmatrix} 25 - 93 \\ 175 - 124 \end{bmatrix} = \frac{17}{25}\begin{bmatrix} -4 \\ 3 \end{bmatrix}
$$

so $r_{22} = \tfrac{17}{25}\cdot 5 = 17/5$ and $\mathbf{q}_2 = (-4, 3)'/5$. Thus

$$
\mathbf{Q} = \frac{1}{5}\begin{bmatrix} 3 & -4 \\ 4 & 3 \end{bmatrix},
\qquad
\mathbf{R} = \begin{bmatrix} 5 & 31/5 \\ 0 & 17/5 \end{bmatrix}
$$

Check: column 2 of $\mathbf{Q}\mathbf{R}$ is $\tfrac{31}{5}\mathbf{q}_1 + \tfrac{17}{5}\mathbf{q}_2 = \tfrac{1}{25}(93 - 68,\ 124 + 51)' = (1, 7)'$, and column 1 is $5\mathbf{q}_1 = (3, 4)'$.

For $\mathbf{b} = (5, 10)'$: $\mathbf{Q}'\mathbf{b} = \tfrac{1}{5}(15 + 40,\ -20 + 30)' = (11, 2)'$. Back substitution on $\mathbf{R}\mathbf{x} = (11, 2)'$: $\tfrac{17}{5}x_2 = 2$ gives $x_2 = 10/17$, and $5x_1 + \tfrac{31}{5}\cdot\tfrac{10}{17} = 11$ gives $5x_1 = 11 - \tfrac{62}{17} = \tfrac{125}{17}$, so $x_1 = 25/17$. Check: $3\cdot\tfrac{25}{17} + \tfrac{10}{17} = 5$ and $4\cdot\tfrac{25}{17} + 7\cdot\tfrac{10}{17} = 10$.

### Core

**11.6.** (a) By Theorem 11.2, $\mathbf{Q}_1^{-1} = \mathbf{Q}_1'$. Then $(\mathbf{Q}_1')'\mathbf{Q}_1' = \mathbf{Q}_1\mathbf{Q}_1' = \mathbf{I}$, again by Theorem 11.2 (a square matrix with orthonormal columns has $\mathbf{Q}\mathbf{Q}' = \mathbf{I}$), so $\mathbf{Q}_1^{-1}$ has orthonormal columns and is orthogonal. For the product, $(\mathbf{Q}_1\mathbf{Q}_2)'(\mathbf{Q}_1\mathbf{Q}_2) = \mathbf{Q}_2'\mathbf{Q}_1'\mathbf{Q}_1\mathbf{Q}_2 = \mathbf{Q}_2'\mathbf{Q}_2 = \mathbf{I}$. If $\mathbf{D}$ is diagonal and orthogonal, then $\mathbf{D}'\mathbf{D} = \mathbf{D}^2 = \mathbf{I}$, so each $d_i^2 = 1$ and $d_i = \pm 1$.

(b) Suppose $\lVert\mathbf{Q}\mathbf{x}\rVert = \lVert\mathbf{x}\rVert$ for all $\mathbf{x}$. Expand in two ways:

$$
\begin{aligned}
\lVert\mathbf{Q}(\mathbf{x} + \mathbf{y})\rVert^2 &= \lVert\mathbf{Q}\mathbf{x}\rVert^2 + 2(\mathbf{Q}\mathbf{x})'(\mathbf{Q}\mathbf{y}) + \lVert\mathbf{Q}\mathbf{y}\rVert^2 \\
\lVert\mathbf{x} + \mathbf{y}\rVert^2 &= \lVert\mathbf{x}\rVert^2 + 2\,\mathbf{x}'\mathbf{y} + \lVert\mathbf{y}\rVert^2
\end{aligned}
$$

The left sides are equal because $\mathbf{Q}$ preserves the length of $\mathbf{x} + \mathbf{y}$, and the squared-length terms agree, so $(\mathbf{Q}\mathbf{x})'(\mathbf{Q}\mathbf{y}) = \mathbf{x}'\mathbf{y}$. Take $\mathbf{x} = \mathbf{e}_i$ and $\mathbf{y} = \mathbf{e}_j$. Then $\mathbf{Q}\mathbf{e}_i$ is column $i$ of $\mathbf{Q}$, so the dot product of columns $i$ and $j$ is $\mathbf{e}_i'\mathbf{e}_j$, which is 1 when $i = j$ and 0 otherwise.

**11.7.** Let the first column be $(c, s)'$ with $c^2 + s^2 = 1$. The vector $(-s, c)'$ is nonzero and orthogonal to it. The set of vectors in $\mathbb{R}^2$ orthogonal to $(c, s)'$ is the orthogonal complement of a line, which has dimension $2 - 1 = 1$ (Chapter 9), so it is the line through $(-s, c)'$. The second column is therefore $t(-s, c)'$ for some $t$, and unit length gives $t^2 = 1$. For $t = 1$ the matrix is $\begin{bmatrix} c & -s \\ s & c \end{bmatrix}$, a rotation. For $t = -1$ it is $\begin{bmatrix} c & s \\ s & -c \end{bmatrix}$, a reflection.

**11.8.** The transpose of $\mathbf{P} = \mathbf{Q}\mathbf{Q}'$ is $(\mathbf{Q}')'\mathbf{Q}' = \mathbf{Q}\mathbf{Q}'$, so $\mathbf{P}$ is symmetric. Next, $\mathbf{P}^2 = \mathbf{Q}(\mathbf{Q}'\mathbf{Q})\mathbf{Q}' = \mathbf{Q}\mathbf{Q}' = \mathbf{P}$ and $\mathbf{P}\mathbf{Q} = \mathbf{Q}(\mathbf{Q}'\mathbf{Q}) = \mathbf{Q}$. The trace satisfies $\operatorname{tr}(\mathbf{Q}\mathbf{Q}') = \operatorname{tr}(\mathbf{Q}'\mathbf{Q}) = \operatorname{tr}(\mathbf{I}_n) = n$, using $\operatorname{tr}(\mathbf{A}\mathbf{B}) = \operatorname{tr}(\mathbf{B}\mathbf{A})$. For $\mathbf{y}$ in $\mathbb{R}^m$, the vector $\mathbf{P}\mathbf{y} = \mathbf{Q}(\mathbf{Q}'\mathbf{y})$ is in $\mathcal{C}(\mathbf{Q})$, and $\mathbf{Q}'(\mathbf{y} - \mathbf{P}\mathbf{y}) = \mathbf{Q}'\mathbf{y} - \mathbf{Q}'\mathbf{y} = \mathbf{0}$, so $\mathbf{y} - \mathbf{P}\mathbf{y}$ is orthogonal to every column of $\mathbf{Q}$ and hence to $\mathcal{C}(\mathbf{Q})$ (Chapter 9). By the uniqueness in the orthogonal projection theorem of Chapter 9, $\mathbf{P}\mathbf{y}$ is the projection of $\mathbf{y}$ onto $\mathcal{C}(\mathbf{Q})$, so $\mathbf{P}$ is the orthogonal projector.

**11.9.** Let $\mathcal{S} = \operatorname{span}\{\mathbf{a}_1, \dots, \mathbf{a}_{j-1}\}$. By Theorem 11.4, $\mathbf{q}_1, \dots, \mathbf{q}_{j-1}$ is an orthonormal basis of $\mathcal{S}$. Put $\mathbf{p} = \sum_{i<j}(\mathbf{q}_i'\mathbf{a}_j)\mathbf{q}_i$, which lies in $\mathcal{S}$, so $\mathbf{v}_j = \mathbf{a}_j - \mathbf{p}$. We showed in the proof of Theorem 11.4 that $\mathbf{q}_k'\mathbf{v}_j = 0$ for all $k < j$, so $\mathbf{v}_j$ is orthogonal to $\mathcal{S}$. By the projection theorem of Chapter 9, $\mathbf{p}$ is the closest point of $\mathcal{S}$ to $\mathbf{a}_j$, so the distance from $\mathbf{a}_j$ to $\mathcal{S}$ is $\lVert\mathbf{a}_j - \mathbf{p}\rVert = \lVert\mathbf{v}_j\rVert$. For $(0, 1, 4, 9)'$ and the plane spanned by $(1, 1, 1, 1)'$ and $(0, 1, 2, 3)'$, Example 11.5 computed $\lVert\mathbf{v}_3\rVert = 2$, which is the distance.

**11.10.** $\mathbf{S}$ is diagonal with $\mathbf{S}' = \mathbf{S}$ and $\mathbf{S}^2 = \mathbf{I}$. Then $(\mathbf{Q}\mathbf{S})'(\mathbf{Q}\mathbf{S}) = \mathbf{S}\mathbf{Q}'\mathbf{Q}\mathbf{S} = \mathbf{S}^2 = \mathbf{I}$, so $\mathbf{Q}\mathbf{S}$ has orthonormal columns. The matrix $\mathbf{S}\mathbf{R}$ multiplies row $i$ of $\mathbf{R}$ by $\pm 1$, which keeps the zeros below the diagonal, so it is upper triangular. And $(\mathbf{Q}\mathbf{S})(\mathbf{S}\mathbf{R}) = \mathbf{Q}\mathbf{S}^2\mathbf{R} = \mathbf{A}$.

Conversely, let $\mathbf{A} = \tilde{\mathbf{Q}}\tilde{\mathbf{R}}$ with $\tilde{\mathbf{Q}}$ having orthonormal columns and $\tilde{\mathbf{R}}$ upper triangular and invertible. An invertible triangular matrix has nonzero diagonal entries. Let $\mathbf{S}$ be the diagonal matrix of their signs. Then $\mathbf{S}\tilde{\mathbf{R}}$ is upper triangular with positive diagonal, $\tilde{\mathbf{Q}}\mathbf{S}$ has orthonormal columns by the first part, and $\mathbf{A} = (\tilde{\mathbf{Q}}\mathbf{S})(\mathbf{S}\tilde{\mathbf{R}})$. By the uniqueness in Theorem 11.7, $\tilde{\mathbf{Q}}\mathbf{S} = \mathbf{Q}$ and $\mathbf{S}\tilde{\mathbf{R}} = \mathbf{R}$, so $\tilde{\mathbf{Q}} = \mathbf{Q}\mathbf{S}$ and $\tilde{\mathbf{R}} = \mathbf{S}\mathbf{R}$.

**11.11.** With $\mathbf{A} = \begin{bmatrix} 3 & 1 \\ 4 & 7 \end{bmatrix}$,

$$
\mathbf{A}'\mathbf{A} = \begin{bmatrix} 9 + 16 & 3 + 28 \\ 3 + 28 & 1 + 49 \end{bmatrix} = \begin{bmatrix} 25 & 31 \\ 31 & 50 \end{bmatrix},
\qquad
\mathbf{R}'\mathbf{R} = \begin{bmatrix} 5 & 0 \\ 31/5 & 17/5 \end{bmatrix}\begin{bmatrix} 5 & 31/5 \\ 0 & 17/5 \end{bmatrix} = \begin{bmatrix} 25 & 31 \\ 31 & \tfrac{961 + 289}{25} \end{bmatrix}
$$

and $\tfrac{1250}{25} = 50$, so they agree. For the Cholesky factor $\mathbf{L}\mathbf{L}'$ of $\mathbf{A}'\mathbf{A}$: $l_{11} = \sqrt{25} = 5$, $l_{21} = 31/5$, and $l_{22} = \sqrt{50 - (31/5)^2} = \sqrt{289/25} = 17/5$. So $\mathbf{L} = \begin{bmatrix} 5 & 0 \\ 31/5 & 17/5 \end{bmatrix} = \mathbf{R}'$.

**11.12.** Gram-Schmidt: $\mathbf{q}_1 = \tfrac{1}{2}\mathbf{1}$, $r_{11} = 2$. Then $r_{12} = \tfrac{1}{2}(1 + 2 + 3 + 4) = 5$ and $\mathbf{v}_2 = \mathbf{x} - 5\cdot\tfrac{1}{2}\mathbf{1} = (-1.5, -0.5, 0.5, 1.5)'$ with squared length 5, so $r_{22} = \sqrt{5}$ and $\mathbf{q}_2 = \tfrac{1}{2\sqrt{5}}(-3, -1, 1, 3)'$. So $\mathbf{R} = \begin{bmatrix} 2 & 5 \\ 0 & \sqrt{5} \end{bmatrix}$.

Right side: $\mathbf{q}_1'\mathbf{y} = \tfrac{1}{2}(10) = 5$ and $\mathbf{q}_2'\mathbf{y} = \tfrac{1}{2\sqrt{5}}(-6 - 1 + 4 + 9) = 3/\sqrt{5}$. Back substitution: $\sqrt{5}\,\hat\beta_1 = 3/\sqrt{5}$ gives $\hat\beta_1 = 3/5$, and $2\hat\beta_0 + 5\cdot\tfrac{3}{5} = 5$ gives $\hat\beta_0 = 1$.

Residual: $\lVert\mathbf{y}\rVert^2 = 4 + 1 + 16 + 9 = 30$ and $\lVert\mathbf{Q}'\mathbf{y}\rVert^2 = 25 + 9/5 = 26.8$, so $\lVert\mathbf{e}\rVert^2 = 3.2$. Check: the fitted values are $1 + 0.6\mathbf{x} = (1.6, 2.2, 2.8, 3.4)'$, the residual is $(0.4, -1.2, 1.2, -0.4)'$, and its squared length is $0.16 + 1.44 + 1.44 + 0.16 = 3.2$.

### Stretch

**11.13.** The columns are $(1, \varepsilon, 0)'$ and $(1, 0, \varepsilon)'$. If $c_1$ times the first plus $c_2$ times the second is zero, entry 2 gives $c_1\varepsilon = 0$ and entry 3 gives $c_2\varepsilon = 0$, so $c_1 = c_2 = 0$ and the columns are independent. Exactly,

$$
\mathbf{X}'\mathbf{X} = \begin{bmatrix} 1 + \varepsilon^2 & 1 \\ 1 & 1 + \varepsilon^2 \end{bmatrix},
\qquad
\det = (1 + \varepsilon^2)^2 - 1 = 2\varepsilon^2 + \varepsilon^4 > 0
$$

so it is invertible (also by Lemma 9.10 of Chapter 9, since the columns are independent). In double precision with $\varepsilon = 10^{-9}$, $\varepsilon^2 = 10^{-18}$ is smaller than half the spacing of numbers near 1, so $1 + \varepsilon^2$ is stored as 1 and the stored matrix is $\begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}$, which is singular. The information that distinguishes the two columns lived in the $\varepsilon^2$ terms, and forming $\mathbf{X}'\mathbf{X}$ threw it away, so the normal equations cannot be solved even though the regression problem is perfectly well posed. Gram-Schmidt on $\mathbf{X}$ itself works with the entries $\varepsilon$ (not $\varepsilon^2$): $\mathbf{v}_2 = (1, 0, \varepsilon)' - (1, \varepsilon, 0)' = (0, -\varepsilon, \varepsilon)'$ is computed without any loss (code below).

**11.14.** The matrix $[\mathbf{Q}\ \ \mathbf{Q}_2]$ is orthogonal, so its columns are orthonormal and $\mathbf{Q}_2'\mathbf{Q} = \mathbf{O}$. Then $\mathbf{A}'\mathbf{Q}_2 = \mathbf{R}'\mathbf{Q}'\mathbf{Q}_2 = \mathbf{O}$, so $\mathbf{Q}_2'\mathbf{A} = \mathbf{O}$ is the same as $\mathbf{A}'\mathbf{Q}_2 = \mathbf{O}$ transposed, and every column $\mathbf{u}$ of $\mathbf{Q}_2$ satisfies $\mathbf{A}'\mathbf{u} = \mathbf{0}$, which says $\mathbf{u} \in \mathcal{N}(\mathbf{A}')$. The $m - n$ columns of $\mathbf{Q}_2$ are orthonormal, hence independent (Chapter 9). Since $\mathbf{A}$ has rank $n$, $\dim\mathcal{N}(\mathbf{A}') = m - n$ (rank-nullity applied to $\mathbf{A}'$, which has rank $n$ and $m$ columns). An independent list with as many vectors as the dimension is a basis, so the columns of $\mathbf{Q}_2$ are an orthonormal basis of $\mathcal{N}(\mathbf{A}')$. Finally $[\mathbf{Q}\ \ \mathbf{Q}_2]$ is orthogonal, so $\mathbf{I} = [\mathbf{Q}\ \ \mathbf{Q}_2][\mathbf{Q}\ \ \mathbf{Q}_2]' = \mathbf{Q}\mathbf{Q}' + \mathbf{Q}_2\mathbf{Q}_2'$, which gives $\mathbf{I} - \mathbf{Q}\mathbf{Q}' = \mathbf{Q}_2\mathbf{Q}_2'$.

**11.15.** (a) $\mathbf{q}_1 = \mathbf{1}/\sqrt{n}$ with $n$ the number of observations (sample size), $\mathbf{v}_2 = \mathbf{x}_1 - (\mathbf{q}_1'\mathbf{x}_1)\mathbf{q}_1 = \mathbf{x}_1 - \bar{x}_1\mathbf{1} = \mathbf{x}_{1c}$, so $r_{22} = \lVert\mathbf{x}_{1c}\rVert$ and $\mathbf{q}_2 = \mathbf{x}_{1c}/\lVert\mathbf{x}_{1c}\rVert$. Write $\mathbf{x}_2 = \mathbf{x}_{2c} + \bar{x}_2\mathbf{1}$. Since $\mathbf{x}_{1c}'\mathbf{1} = 0$, $r_{23} = \mathbf{q}_2'\mathbf{x}_2 = \mathbf{x}_{1c}'\mathbf{x}_{2c}/\lVert\mathbf{x}_{1c}\rVert$. For the third step, $r_{13}\mathbf{q}_1 = \bar{x}_2\mathbf{1}$, so $\mathbf{v}_3 = \mathbf{x}_{2c} - r_{23}\mathbf{q}_2$. This is orthogonal to $\mathbf{q}_2$, so by Pythagoras $\lVert\mathbf{x}_{2c}\rVert^2 = r_{23}^2 + \lVert\mathbf{v}_3\rVert^2$. The correlation is $r = \mathbf{x}_{1c}'\mathbf{x}_{2c}/(\lVert\mathbf{x}_{1c}\rVert\lVert\mathbf{x}_{2c}\rVert)$, so $r_{23} = r\lVert\mathbf{x}_{2c}\rVert$ and

$$
r_{33}^2 = \lVert\mathbf{v}_3\rVert^2 = \lVert\mathbf{x}_{2c}\rVert^2 - r^2\lVert\mathbf{x}_{2c}\rVert^2 = \lVert\mathbf{x}_{2c}\rVert^2(1 - r^2)
$$

so $r_{33} = \lVert\mathbf{x}_{2c}\rVert\sqrt{1 - r^2}$ (the columns are independent, so $\lvert r\rvert < 1$).

(b) As $r \to \pm 1$, $r_{33} \to 0$: the part of $\mathbf{x}_2$ not already explained by $\mathbf{1}$ and $\mathbf{x}_1$ shrinks to nothing. The vector $\mathbf{q}_3 = \mathbf{v}_3/r_{33}$ divides a tiny vector by a tiny number, so any rounding error in $\mathbf{v}_3$ is amplified, which is why nearly redundant predictors are a numerical problem as well as a statistical one. At $\lvert r\rvert = 1$ the columns are dependent and Gram-Schmidt breaks down.

(c) Gram-Schmidt builds the columns in order, so the first two columns of $\mathbf{Q}$ are the thin $\mathbf{Q}$ of $[\mathbf{1}\ \ \mathbf{x}_1]$ (Theorem 11.4, and the spans for $j = 1, 2$). By Theorem 11.9, the residual sum of squares of the model $[\mathbf{1}\ \ \mathbf{x}_1]$ is $\lVert\mathbf{y}\rVert^2 - (\mathbf{q}_1'\mathbf{y})^2 - (\mathbf{q}_2'\mathbf{y})^2$, and that of the model with $\mathbf{x}_2$ added is $\lVert\mathbf{y}\rVert^2 - (\mathbf{q}_1'\mathbf{y})^2 - (\mathbf{q}_2'\mathbf{y})^2 - (\mathbf{q}_3'\mathbf{y})^2$. The difference is $(\mathbf{q}_3'\mathbf{y})^2$.

### Numerical Checks of the Hand Computations

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)
rng = np.random.default_rng(11)


def mgs(A):
    m, n = A.shape
    Q, R = np.zeros((m, n)), np.zeros((n, n))
    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            R[i, j] = Q[:, i] @ v
            v = v - R[i, j] * Q[:, i]
        R[j, j] = np.linalg.norm(v)
        Q[:, j] = v / R[j, j]
    return Q, R


def cgs(A):
    m, n = A.shape
    Q, R = np.zeros((m, n)), np.zeros((n, n))
    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            R[i, j] = Q[:, i] @ A[:, j]
            v = v - R[i, j] * Q[:, i]
        R[j, j] = np.linalg.norm(v)
        Q[:, j] = v / R[j, j]
    return Q, R


def back_sub(R, c):
    b = np.zeros(len(c))
    for i in range(len(c) - 1, -1, -1):
        b[i] = (c[i] - R[i, i + 1:] @ b[i + 1:]) / R[i, i]
    return b


def loss(Q):
    return np.abs(Q.T @ Q - np.eye(Q.shape[1])).max()


# 11.1: (c) orthogonal, (d) Q'Q = I but QQ' is not
Qc = np.array([[2, -2, 1], [1, 2, 2], [2, 1, -2]]) / 3
Qd = np.array([[1, 2], [2, 1], [2, -2]]) / 3
print(np.allclose(Qc.T @ Qc, np.eye(3)), np.allclose(Qd.T @ Qd, np.eye(2)))
print((Qd @ Qd.T)[0, 0], 5 / 9)
# 11.3
print(Qc.T @ np.array([3.0, 6.0, 9.0]))
# 11.4
A4 = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]], float)
Q4, R4 = mgs(A4)
print(Q4)
print(R4)
print(np.sqrt(2), 1 / np.sqrt(2), np.sqrt(6) / 2, 1 / np.sqrt(6),
      2 / np.sqrt(3))
# 11.5, 11.11
A5 = np.array([[3.0, 1.0], [4.0, 7.0]])
Q5, R5 = mgs(A5)
print(Q5 * 5)
print(R5, 31 / 5, 17 / 5)
print(back_sub(R5, Q5.T @ np.array([5.0, 10.0])), 25 / 17, 10 / 17)
print(A5.T @ A5, R5.T @ R5)
print(np.linalg.cholesky(A5.T @ A5))
# 11.12
X12 = np.column_stack([np.ones(4), [1.0, 2.0, 3.0, 4.0]])
y12 = np.array([2.0, 1.0, 4.0, 3.0])
Q12, R12 = mgs(X12)
b12 = back_sub(R12, Q12.T @ y12)
e12 = y12 - X12 @ b12
print(R12, b12, e12, e12 @ e12, y12 @ y12 - (Q12.T @ y12) @ (Q12.T @ y12))
# Example 11.5 full Q: the extra column
Ap = np.array([[1, 0, 0], [1, 1, 1], [1, 2, 4], [1, 3, 9]], float)
Qf = np.linalg.qr(Ap, mode="complete")[0]
print(np.abs(Qf[:, 3]), 1 / np.sqrt(20) * np.array([1, 3, 3, 1]))
# 11.13: Lauchli matrix
eps = 1e-9
X13 = np.array([[1.0, 1.0], [eps, 0.0], [0.0, eps]])
G = X13.T @ X13
print(G, np.linalg.matrix_rank(G))
print(mgs(X13)[1][1, 1], np.sqrt(2) * eps)
print(loss(mgs(X13)[0]), loss(cgs(X13)[0]))
```

The checks agree with the hand work. In particular $\mathbf{Q}_d'\mathbf{Q}_d = \mathbf{I}_2$ with $(\mathbf{Q}_d\mathbf{Q}_d')_{11} = 5/9$, the solution of 11.5 is $(25/17, 10/17)$, $\mathbf{A}'\mathbf{A}$ matches $\mathbf{R}'\mathbf{R}$ and the library Cholesky factor equals $\mathbf{R}'$, and Exercise 11.12 gives coefficients $(1, 0.6)$ and residual squared length $3.2$. For Exercise 11.13 the stored Gram matrix is the singular matrix of ones, which has rank 1 (the printed matrix shows entries equal to 1, since $1 + 10^{-18}$ is stored as 1), while Gram-Schmidt on $\mathbf{X}$ gives $r_{22} = 1.41 \times 10^{-9} = \sqrt{2}\varepsilon$ (the printed value of `R[1, 1]` equals $\sqrt{2}\varepsilon$), as the hand computation says, with a loss of orthogonality of about $7 \times 10^{-10}$ for both versions. That is small compared with the complete failure of the normal equations. The full $\mathbf{Q}$ of Example 11.5 has the fourth column $(-1, 3, -3, 1)'/\sqrt{20}$ up to sign.

## Coding Exercises

**11.C1.** The two-pass version repeats the subtraction loop on the vector that is left, and adds the second-pass coefficients to those of the first.

```python
def cgs2(A):
    m, n = A.shape
    Q, R = np.zeros((m, n)), np.zeros((n, n))
    for j in range(n):
        v = A[:, j].copy()
        for _ in range(2):
            c = Q[:, :j].T @ v
            v = v - Q[:, :j] @ c
            R[:j, j] += c
        R[j, j] = np.linalg.norm(v)
        Q[:, j] = v / R[j, j]
    return Q, R


k = 8
H = 1 / (np.arange(1, k + 1)[:, None] + np.arange(k)[None, :])
for name, f in [("CGS", cgs), ("MGS", mgs), ("CGS2", cgs2)]:
    Qh, Rh = f(H)
    print(name, loss(Qh), np.abs(Qh @ Rh - H).max())
```

Output: classical Gram-Schmidt has loss of orthogonality $1.0$, modified $8.0 \times 10^{-8}$, and the two-pass version $3.3 \times 10^{-16}$, the rounding level, while all three reproduce $\mathbf{H}$ to about $10^{-16}$. One extra pass of classical Gram-Schmidt buys full orthogonality, because the second pass projects out the error components left by the first. (This is the idea of "twice is enough": two passes suffice for a numerically independent set of columns.)

**11.C2.**

```python
rng = np.random.default_rng(3)
A = rng.normal(size=(6, 4))
Qt = np.linalg.qr(A)[0]
print(np.allclose(Qt.T @ Qt, np.eye(4)))
worst_len, worst_ang = 0.0, 0.0
for _ in range(1000):
    u, w = rng.normal(size=4), rng.normal(size=4)
    worst_len = max(worst_len,
                    abs(np.linalg.norm(Qt @ u) - np.linalg.norm(u)))
    c1 = u @ w / (np.linalg.norm(u) * np.linalg.norm(w))
    a, b = Qt @ u, Qt @ w
    c2 = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    worst_ang = max(worst_ang, abs(c1 - c2))
print(worst_len, worst_ang)
Qfull = np.linalg.qr(A, mode="complete")[0]
print(np.allclose(Qfull.T @ Qfull, np.eye(6)),
      np.allclose(Qfull @ Qfull.T, np.eye(6)))
print(abs(np.linalg.det(Qfull)))
```

Output: $\mathbf{Q}'\mathbf{Q} = \mathbf{I}$ holds, the largest length discrepancy over the 1000 pairs is $1.8 \times 10^{-15}$ and the largest cosine discrepancy is $5.0 \times 10^{-16}$. For the full $\mathbf{Q}$, both $\mathbf{Q}'\mathbf{Q}$ and $\mathbf{Q}\mathbf{Q}'$ equal $\mathbf{I}$, and $\lvert\det\mathbf{Q}\rvert = 1$ (printed as $0.99999999999999$). The thin $\mathbf{Q}$ is $6 \times 4$, so it has no determinant, and $\mathbf{Q}\mathbf{Q}' \ne \mathbf{I}$ for it, in line with Theorem 11.2.

**11.C3.**

```python
rng = np.random.default_rng(5)
x1 = rng.normal(size=100)
X = np.column_stack([x1, x1 + 1e-6 * rng.normal(size=100),
                     x1 + 1e-6 * rng.normal(size=100)])
beta = np.array([1.0, 2.0, 3.0])
y = X @ beta
b_ne = np.linalg.solve(X.T @ X, X.T @ y)
Qx, Rx = np.linalg.qr(X)
b_qr = back_sub(Rx, Qx.T @ y)
print(np.linalg.cond(X), np.linalg.cond(X.T @ X))
print(np.linalg.norm(b_ne - beta), np.linalg.norm(b_qr - beta))
```

Output: the condition number of $\mathbf{X}$ is $2.8 \times 10^6$ and that of $\mathbf{X}'\mathbf{X}$ is $7.7 \times 10^{12}$, close to the square. The normal equations give an error of $7.9 \times 10^{-3}$ in $\hat{\boldsymbol{\beta}}$ and QR gives $2.0 \times 10^{-10}$. QR is better by about seven digits, even though the data have no noise at all.
