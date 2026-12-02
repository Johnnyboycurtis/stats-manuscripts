# Solutions to Chapter 5

Worked solutions to the exercises of Chapter 5, in the same order as the exercises. Try each exercise before you read its solution.

## Math Exercises

### Warm-Up

**5.1.** (a) A subspace. The zero vector satisfies $x_2 = 3x_1$. If $u_2 = 3u_1$ and $v_2 = 3v_1$ then $u_2 + v_2 = 3(u_1 + v_1)$, and $c\,u_2 = 3(c\,u_1)$.

(b) Not a subspace. The vectors $(1, 0)'$ and $(0, 1)'$ satisfy $x_1x_2 = 0$, but their sum $(1, 1)'$ has $1\cdot 1 = 1 \ne 0$. Line 2 fails.

(c) A subspace. The set is $\{\mathbf{x} : \mathbf{a}'\mathbf{x} = 0\}$ with $\mathbf{a} = (1, 2, -1)'$. The zero vector is in it. If $\mathbf{a}'\mathbf{u} = 0$ and $\mathbf{a}'\mathbf{v} = 0$ then $\mathbf{a}'(\mathbf{u} + \mathbf{v}) = 0$, and $\mathbf{a}'(c\,\mathbf{u}) = c\cdot 0 = 0$.

(d) Not a subspace. The vector $(1, 0, 0)'$ is in the set, but $(-1)(1, 0, 0)' = (-1, 0, 0)'$ has a negative first entry. Line 3 fails.

(e) Not a subspace. The zero vector has $0 + 0 + 0 = 0 \ne 1$. Line 1 fails.

(f) A subspace. The set is $\{(c, c, c)' : c \in \mathbb{R}\} = \{c\,\mathbf{1}\}$. It contains $\mathbf{0}$ (take $c = 0$), and $c\,\mathbf{1} + d\,\mathbf{1} = (c + d)\mathbf{1}$ and $d\,(c\,\mathbf{1}) = (dc)\mathbf{1}$ are in it.

**5.2.** For $(3, 1, 4)'$ the augmented matrix reduces as

$$
\begin{bmatrix} 1 & 0 & 3 \\ 0 & 1 & 1 \\ 1 & 1 & 4 \end{bmatrix}
\xrightarrow{R_3 - R_1}
\begin{bmatrix} 1 & 0 & 3 \\ 0 & 1 & 1 \\ 0 & 1 & 1 \end{bmatrix}
\xrightarrow{R_3 - R_2}
\begin{bmatrix} 1 & 0 & 3 \\ 0 & 1 & 1 \\ 0 & 0 & 0 \end{bmatrix}
$$

The system is consistent with $c_1 = 3$ and $c_2 = 1$, so $(3, 1, 4)' = 3(1, 0, 1)' + (0, 1, 1)'$ is in the span. For $(3, 1, 5)'$ the same operations end with the row $\begin{bmatrix} 0 & 0 & 1 \end{bmatrix}$, which says $0 = 1$. There is no solution, so $(3, 1, 5)'$ is not in the span.

**5.3.** Since $(-2, -4)' = -2\,(1, 2)'$, every combination $c_1(1, 2)' + c_2(-2, -4)' = (c_1 - 2c_2)(1, 2)'$ is a multiple of $(1, 2)'$. The span is the line $x_2 = 2x_1$ through the origin. For the second pair, we solve $c_1(1, 2)' + c_2(2, 1)' = (b_1, b_2)'$, that is, $c_1 + 2c_2 = b_1$ and $2c_1 + c_2 = b_2$. Subtracting twice the first equation from the second gives $-3c_2 = b_2 - 2b_1$, so $c_2 = (2b_1 - b_2)/3$, and then $c_1 = b_1 - 2c_2 = (2b_2 - b_1)/3$. These exist for every $\mathbf{b}$, so the span is all of $\mathbb{R}^2$.

**5.4.** Reduce $\mathbf{A}$:

$$
\begin{bmatrix} 1 & 2 & 0 \\ 0 & 0 & 1 \\ 1 & 2 & 1 \end{bmatrix}
\xrightarrow{R_3 - R_1}
\begin{bmatrix} 1 & 2 & 0 \\ 0 & 0 & 1 \\ 0 & 0 & 1 \end{bmatrix}
\xrightarrow{R_3 - R_2}
\begin{bmatrix} 1 & 2 & 0 \\ 0 & 0 & 1 \\ 0 & 0 & 0 \end{bmatrix}
$$

This is already in reduced form. The pivots are in columns 1 and 3 and column 2 is free. The rows say $x_1 + 2x_2 = 0$ and $x_3 = 0$, so $x_1 = -2x_2$ and $x_3 = 0$. Setting $x_2 = 1$ gives the special solution $(-2, 1, 0)'$, and $\mathcal{N}(\mathbf{A}) = \operatorname{span}\{(-2, 1, 0)'\}$. Check: $\mathbf{A}(-2, 1, 0)' = (-2 + 2,\ 0,\ -2 + 2 + 0)' = \mathbf{0}$.

**5.5.** Eliminate on $[\mathbf{A} \mid \mathbf{b}]$ with symbolic $\mathbf{b}$:

$$
\begin{bmatrix} 1 & 0 & b_1 \\ 1 & 1 & b_2 \\ 1 & 2 & b_3 \end{bmatrix}
\xrightarrow{\substack{R_2 - R_1 \\ R_3 - R_1}}
\begin{bmatrix} 1 & 0 & b_1 \\ 0 & 1 & b_2 - b_1 \\ 0 & 2 & b_3 - b_1 \end{bmatrix}
\xrightarrow{R_3 - 2R_2}
\begin{bmatrix} 1 & 0 & b_1 \\ 0 & 1 & b_2 - b_1 \\ 0 & 0 & b_3 - 2b_2 + b_1 \end{bmatrix}
$$

The system is consistent exactly when $b_1 - 2b_2 + b_3 = 0$. This is the equation of $\mathcal{C}(\mathbf{A})$. For $(1, 2, 3)'$ we get $1 - 4 + 3 = 0$, so it is in $\mathcal{C}(\mathbf{A})$, and the back substitution gives weights $(1, 1)'$: indeed $\mathbf{A}(1, 1)' = (1, 2, 3)'$. For $(1, 2, 4)'$ we get $1 - 4 + 4 = 1 \ne 0$, so it is not in $\mathcal{C}(\mathbf{A})$.

**5.6.** A vector in $\mathcal{S} \cap \mathcal{T}$ satisfies $a(1, 1, 0)' = b(0, 1, 1)'$. The first entries give $a = 0$ and the third entries give $0 = b$, so only the zero vector is common: $\mathcal{S} \cap \mathcal{T} = \{\mathbf{0}\}$. By Theorem 5.26, $\mathcal{S} + \mathcal{T} = \operatorname{span}\{(1, 1, 0)', (0, 1, 1)'\}$. A vector $(x_1, x_2, x_3)'$ with $x_2 = x_1 + x_3$ equals $x_1(1, 1, 0)' + x_3(0, 1, 1)'$, so it is in the span, and each of the two spanning vectors satisfies $x_2 = x_1 + x_3$ (and so do their combinations, by the argument of Example 5.3). So $\mathcal{S} + \mathcal{T}$ is the plane $x_1 - x_2 + x_3 = 0$. The union is not a subspace: $(1, 1, 0)' + (0, 1, 1)' = (1, 2, 1)'$ is in neither line, since it is not a multiple of $(1, 1, 0)'$ (third entry) or of $(0, 1, 1)'$ (first entry).

### Core

**5.7.** Let $\mathcal{X} = \{\mathbf{x} : \mathbf{A}\mathbf{x} = \mathbf{b}\}$ with $\mathbf{b} \ne \mathbf{0}$. The zero vector satisfies $\mathbf{A}\mathbf{0} = \mathbf{0} \ne \mathbf{b}$, so $\mathbf{0} \notin \mathcal{X}$ and line 1 of the test fails. (If $\mathcal{X}$ is empty it fails as well.) By Theorem 5.20 the nonempty case is the shifted copy $\mathbf{x}_p + \mathcal{N}(\mathbf{A})$ of a subspace, a flat that misses the origin.

**5.8.** Let $\mathbf{x} \in \mathcal{N}(\mathbf{B})$, so $\mathbf{B}\mathbf{x} = \mathbf{0}$. Then $(\mathbf{A}\mathbf{B})\mathbf{x} = \mathbf{A}(\mathbf{B}\mathbf{x}) = \mathbf{A}\mathbf{0} = \mathbf{0}$, so $\mathbf{x} \in \mathcal{N}(\mathbf{A}\mathbf{B})$. For a strict inclusion take $\mathbf{A} = \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}$ and $\mathbf{B} = \mathbf{I}_2$. Then $\mathcal{N}(\mathbf{B}) = \{\mathbf{0}\}$, while $\mathbf{A}\mathbf{B} = \mathbf{A}$ sends $\mathbf{e}_2$ to $\mathbf{0}$, so $\mathcal{N}(\mathbf{A}\mathbf{B}) = \operatorname{span}\{\mathbf{e}_2\}$ is larger.

**5.9.** Use Theorem 5.10. The vectors $\mathbf{u} + \mathbf{v}$ and $\mathbf{u} - \mathbf{v}$ are linear combinations of $\mathbf{u}$ and $\mathbf{v}$, so they lie in $\operatorname{span}\{\mathbf{u}, \mathbf{v}\}$, and therefore $\operatorname{span}\{\mathbf{u} + \mathbf{v}, \mathbf{u} - \mathbf{v}\} \subseteq \operatorname{span}\{\mathbf{u}, \mathbf{v}\}$. In the other direction,

$$
\mathbf{u} = \tfrac{1}{2}(\mathbf{u} + \mathbf{v}) + \tfrac{1}{2}(\mathbf{u} - \mathbf{v}),
\qquad
\mathbf{v} = \tfrac{1}{2}(\mathbf{u} + \mathbf{v}) - \tfrac{1}{2}(\mathbf{u} - \mathbf{v})
$$

show that $\mathbf{u}$ and $\mathbf{v}$ lie in $\operatorname{span}\{\mathbf{u} + \mathbf{v}, \mathbf{u} - \mathbf{v}\}$. By Theorem 5.10 the two spans are equal.

**5.10.** Let $\mathbf{M}$ be the $1 \times n$ matrix whose single row is $\mathbf{a}'$. Then $\mathbf{M}\mathbf{x} = \mathbf{a}'\mathbf{x}$, so the set is $\mathcal{N}(\mathbf{M})$, a subspace by Theorem 5.17. For $n = 3$ it is the plane $a_1x_1 + a_2x_2 + a_3x_3 = 0$ through the origin: all vectors orthogonal to $\mathbf{a}$.

**5.11.** Reduce the augmented matrix:

$$
\begin{bmatrix} 1 & 1 & 1 & 6 \\ 1 & 2 & 3 & 14 \end{bmatrix}
\xrightarrow{R_2 - R_1}
\begin{bmatrix} 1 & 1 & 1 & 6 \\ 0 & 1 & 2 & 8 \end{bmatrix}
\xrightarrow{R_1 - R_2}
\begin{bmatrix} 1 & 0 & -1 & -2 \\ 0 & 1 & 2 & 8 \end{bmatrix}
$$

Column 3 is free. The rows say $x_1 = -2 + x_3$ and $x_2 = 8 - 2x_3$. Setting $x_3 = 0$ gives the particular solution $\mathbf{x}_p = (-2, 8, 0)'$. Setting $x_3 = 1$ in the homogeneous version ($\mathbf{b} = \mathbf{0}$) gives the special solution $(1, -2, 1)'$, so $\mathcal{N}(\mathbf{A}) = \operatorname{span}\{(1, -2, 1)'\}$. The solutions are

$$
\mathbf{x} = \begin{bmatrix} -2 \\ 8 \\ 0 \end{bmatrix} + t\begin{bmatrix} 1 \\ -2 \\ 1 \end{bmatrix}, \qquad t \in \mathbb{R}
$$

Check: $\mathbf{A}\mathbf{x}_p = (-2 + 8 + 0,\ -2 + 16 + 0)' = (6, 14)'$, and $\mathbf{A}(1, -2, 1)' = (1 - 2 + 1,\ 1 - 4 + 3)' = (0, 0)'$.

**5.12.** Row reduce:

$$
\begin{bmatrix} 1 & 3 & 0 & 2 \\ 2 & 6 & 1 & 7 \\ 1 & 3 & 1 & 5 \end{bmatrix}
\xrightarrow{\substack{R_2 - 2R_1 \\ R_3 - R_1}}
\begin{bmatrix} 1 & 3 & 0 & 2 \\ 0 & 0 & 1 & 3 \\ 0 & 0 & 1 & 3 \end{bmatrix}
\xrightarrow{R_3 - R_2}
\begin{bmatrix} 1 & 3 & 0 & 2 \\ 0 & 0 & 1 & 3 \\ 0 & 0 & 0 & 0 \end{bmatrix} = \operatorname{rref}(\mathbf{A})
$$

The matrix is in reduced form already, since the entry above the second pivot is $0$. Pivot columns are $1$ and $3$, and free columns are $2$ and $4$. The rows of $\operatorname{rref}(\mathbf{A})$ say $x_1 = -3x_2 - 2x_4$ and $x_3 = -3x_4$. The special solutions are $\mathbf{s}_2 = (-3, 1, 0, 0)'$ (for $x_2 = 1$, $x_4 = 0$) and $\mathbf{s}_4 = (-2, 0, -3, 1)'$ (for $x_2 = 0$, $x_4 = 1$), so $\mathcal{N}(\mathbf{A}) = \operatorname{span}\{\mathbf{s}_2, \mathbf{s}_4\}$. By Theorem 5.19, the pivot columns of $\mathbf{A}$ itself span the column space: $\mathcal{C}(\mathbf{A}) = \operatorname{span}\{(1, 2, 1)', (0, 1, 1)'\}$. The free columns are combinations of them with the entries of $\operatorname{rref}(\mathbf{A})$ as weights: column 2 is $3\cdot(1, 2, 1)' = (3, 6, 3)'$, and column 4 is $2\cdot(1, 2, 1)' + 3\cdot(0, 1, 1)' = (2, 7, 5)'$. Both agree with the columns of $\mathbf{A}$.

**5.13.** For the intersection, the vector must satisfy both equations, so we reduce the stacked matrix:

$$
\begin{bmatrix} 1 & -1 & 1 \\ 1 & 1 & -1 \end{bmatrix}
\xrightarrow{R_2 - R_1}
\begin{bmatrix} 1 & -1 & 1 \\ 0 & 2 & -2 \end{bmatrix}
\xrightarrow{R_2 / 2}
\begin{bmatrix} 1 & -1 & 1 \\ 0 & 1 & -1 \end{bmatrix}
\xrightarrow{R_1 + R_2}
\begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & -1 \end{bmatrix}
$$

Column 3 is free: $x_1 = 0$ and $x_2 = x_3$, so $\mathcal{S} \cap \mathcal{T} = \operatorname{span}\{(0, 1, 1)'\}$. Check: $0 - 1 + 1 = 0$ and $0 + 1 - 1 = 0$.

For the sum, we exhibit each $\mathbf{e}_i$ as a sum $\mathbf{s} + \mathbf{t}$:

$$
\begin{aligned}
\mathbf{e}_1 &= \underbrace{\begin{bmatrix} 1/2 \\ 1/2 \\ 0 \end{bmatrix}}_{\in\,\mathcal{S}} + \underbrace{\begin{bmatrix} 1/2 \\ -1/2 \\ 0 \end{bmatrix}}_{\in\,\mathcal{T}},
\qquad
\mathbf{e}_2 = \underbrace{\begin{bmatrix} 1/2 \\ 1/2 \\ 0 \end{bmatrix}}_{\in\,\mathcal{S}} + \underbrace{\begin{bmatrix} -1/2 \\ 1/2 \\ 0 \end{bmatrix}}_{\in\,\mathcal{T}}, \\
\mathbf{e}_3 &= \underbrace{\begin{bmatrix} -1/2 \\ 0 \\ 1/2 \end{bmatrix}}_{\in\,\mathcal{S}} + \underbrace{\begin{bmatrix} 1/2 \\ 0 \\ 1/2 \end{bmatrix}}_{\in\,\mathcal{T}}
\end{aligned}
$$

The memberships check against the equations. For $\mathcal{S}$ ($x_1 - x_2 + x_3 = 0$): $\tfrac{1}{2} - \tfrac{1}{2} + 0 = 0$ and $-\tfrac{1}{2} - 0 + \tfrac{1}{2} = 0$. For $\mathcal{T}$ ($x_1 + x_2 - x_3 = 0$): $\tfrac{1}{2} - \tfrac{1}{2} - 0 = 0$, $-\tfrac{1}{2} + \tfrac{1}{2} - 0 = 0$, and $\tfrac{1}{2} + 0 - \tfrac{1}{2} = 0$. The sums are right entry by entry: for $\mathbf{e}_1$, $(\tfrac{1}{2} + \tfrac{1}{2}, \tfrac{1}{2} - \tfrac{1}{2}, 0)' = (1, 0, 0)'$, and similarly for the other two. Since $\mathcal{S} + \mathcal{T}$ is a subspace (Theorem 5.26) containing $\mathbf{e}_1$, $\mathbf{e}_2$, $\mathbf{e}_3$, it contains every combination $x_1\mathbf{e}_1 + x_2\mathbf{e}_2 + x_3\mathbf{e}_3$, which is every vector of $\mathbb{R}^3$.

**5.14.** Form $[\mathbf{A}\ \ {-\mathbf{B}}]$ and reduce:

$$
\begin{bmatrix} 1 & 0 & -1 & -1 \\ 0 & 1 & -1 & 0 \\ 1 & 1 & 0 & -1 \end{bmatrix}
\xrightarrow{R_3 - R_1}
\begin{bmatrix} 1 & 0 & -1 & -1 \\ 0 & 1 & -1 & 0 \\ 0 & 1 & 1 & 0 \end{bmatrix}
\xrightarrow{R_3 - R_2}
\begin{bmatrix} 1 & 0 & -1 & -1 \\ 0 & 1 & -1 & 0 \\ 0 & 0 & 2 & 0 \end{bmatrix}
$$

The last row gives $x_3 = 0$. Then the second row gives $x_2 = 0$, and the first gives $x_1 = x_4$. With $x_4 = 1$ the null space vector is $(1, 0, 0, 1)'$, so $\mathbf{u} = (1, 0)'$ and $\mathbf{v} = (0, 1)'$. The intersection is spanned by $\mathbf{A}\mathbf{u} = (1, 0, 1)'$. Check that it also equals $\mathbf{B}\mathbf{v} = (1, 0, 1)'$, the second column of $\mathbf{B}$. So $\mathcal{C}(\mathbf{A}) \cap \mathcal{C}(\mathbf{B}) = \operatorname{span}\{(1, 0, 1)'\}$.

**5.15.** The mean of the hours is $\bar{x} = 25/5 = 5$, so $\mathbf{x}_c = \mathbf{x} - 5\cdot\mathbf{1} = (-3, -2, 0, 1, 4)'$. The vectors $\mathbf{1}$ and $\mathbf{x}_c$ are in $\mathcal{C}([\mathbf{1}\ \ \mathbf{x}])$, since $\mathbf{x}_c = \mathbf{x} - 5\cdot\mathbf{1}$ is a combination of its columns. The vectors $\mathbf{1}$ and $\mathbf{x}$ are in $\mathcal{C}([\mathbf{1}\ \ \mathbf{x}_c])$, since $\mathbf{x} = \mathbf{x}_c + 5\cdot\mathbf{1}$. By Theorem 5.10 the two column spaces are equal. For the weights, $10\cdot\mathbf{1} + 2\mathbf{x} = 10\cdot\mathbf{1} + 2(\mathbf{x}_c + 5\cdot\mathbf{1}) = 20\cdot\mathbf{1} + 2\,\mathbf{x}_c$, so $(a, b)' = (20, 2)'$. Centering the predictor changed the intercept from $10$ to $20$ and kept the slope at $2$.

**5.16.** By the linearity of the matrix-vector product, $\mathbf{X}\mathbf{w}_1 - \mathbf{X}\mathbf{w}_2 = \mathbf{X}(\mathbf{w}_1 - \mathbf{w}_2)$. This is $\mathbf{0}$ exactly when $\mathbf{w}_1 - \mathbf{w}_2 \in \mathcal{N}(\mathbf{X})$, and $\mathbf{X}\mathbf{w}_1 - \mathbf{X}\mathbf{w}_2 = \mathbf{0}$ is the same as $\mathbf{X}\mathbf{w}_1 = \mathbf{X}\mathbf{w}_2$. For $\mathbf{X} = [\mathbf{1}\ \ \mathbf{x}\ \ 60\mathbf{x}]$ with $\mathbf{x} = (2, 3, 5, 6, 9)'$, the first two columns are pivot columns (the hours are not all equal, so $\mathbf{x}$ is not a multiple of $\mathbf{1}$) and column 3 is free, with $\mathbf{a}_{\ast 3} = 60\,\mathbf{a}_{\ast 2}$. The special solution is $(0, -60, 1)'$, so $\mathcal{N}(\mathbf{X}) = \operatorname{span}\{(0, -60, 1)'\}$. The weight vectors with the same fitted values as $\mathbf{w}_1$ are

$$
\mathbf{w}_1 + t\begin{bmatrix} 0 \\ -60 \\ 1 \end{bmatrix} = \begin{bmatrix} 10 \\ 2 - 60t \\ t \end{bmatrix}, \qquad t \in \mathbb{R}
$$

For $t = 1$ this is $(10, -58, 1)'$, as in Example 5.22.

### Stretch

**5.17.** A vector in $\mathcal{S}$ has the form $(a, a, b, b)' = a(1, 1, 0, 0)' + b(0, 0, 1, 1)'$, so $\mathcal{S} = \operatorname{span}\{(1, 1, 0, 0)', (0, 0, 1, 1)'\}$. For the intersection, a vector $(a, a, b, b)'$ is in $\mathcal{T}$ when $2a + 2b = 0$, that is, $b = -a$. So $\mathcal{S} \cap \mathcal{T} = \operatorname{span}\{(1, 1, -1, -1)'\}$. For the sum, $\mathcal{T}$ is the set of centered vectors (Example 5.6 with $n = 4$), and $\mathbf{1} = (1, 1, 0, 0)' + (0, 0, 1, 1)'$ is in $\mathcal{S}$. Any $\mathbf{y} \in \mathbb{R}^4$ is $\mathbf{y} = \bar{y}\,\mathbf{1} + (\mathbf{y} - \bar{y}\mathbf{1})$, with the first term in $\mathcal{S}$ (a multiple of $\mathbf{1}$) and the second in $\mathcal{T}$. So $\mathbf{y} \in \mathcal{S} + \mathcal{T}$, and $\mathcal{S} + \mathcal{T} = \mathbb{R}^4$.

**5.18.** If $\mathcal{S} \subseteq \mathcal{T}$ then $\mathcal{S} \cup \mathcal{T} = \mathcal{T}$, a subspace. If $\mathcal{T} \subseteq \mathcal{S}$ then the union is $\mathcal{S}$. Conversely, suppose $\mathcal{S} \cup \mathcal{T}$ is a subspace but neither contains the other. Then there are $\mathbf{s} \in \mathcal{S}$ with $\mathbf{s} \notin \mathcal{T}$ and $\mathbf{t} \in \mathcal{T}$ with $\mathbf{t} \notin \mathcal{S}$. Both are in the union, so $\mathbf{s} + \mathbf{t}$ is in the union, hence in $\mathcal{S}$ or in $\mathcal{T}$. If $\mathbf{s} + \mathbf{t} \in \mathcal{S}$, then $\mathbf{t} = (\mathbf{s} + \mathbf{t}) - \mathbf{s} \in \mathcal{S}$, because $\mathcal{S}$ is a subspace. This contradicts $\mathbf{t} \notin \mathcal{S}$. If $\mathbf{s} + \mathbf{t} \in \mathcal{T}$, then $\mathbf{s} = (\mathbf{s} + \mathbf{t}) - \mathbf{t} \in \mathcal{T}$, contradicting $\mathbf{s} \notin \mathcal{T}$. Both cases fail, so one subspace contains the other.

**5.19.** First, $\mathcal{N}(\mathbf{A}) \subseteq \mathcal{N}(\mathbf{A}'\mathbf{A})$ by Exercise 5.8 applied with the matrices $\mathbf{A}'$ and $\mathbf{A}$ (if $\mathbf{A}\mathbf{x} = \mathbf{0}$ then $\mathbf{A}'\mathbf{A}\mathbf{x} = \mathbf{A}'\mathbf{0} = \mathbf{0}$). Conversely, suppose $\mathbf{A}'\mathbf{A}\mathbf{x} = \mathbf{0}$. Multiply on the left by $\mathbf{x}'$ and use the transpose of a product:

$$
0 = \mathbf{x}'\mathbf{A}'\mathbf{A}\mathbf{x} = (\mathbf{A}\mathbf{x})'(\mathbf{A}\mathbf{x}) = \lVert\mathbf{A}\mathbf{x}\rVert^2
$$

A vector of length zero is the zero vector (Theorem 1.9), so $\mathbf{A}\mathbf{x} = \mathbf{0}$ and $\mathbf{x} \in \mathcal{N}(\mathbf{A})$. The two null spaces are equal. In regression, the normal equations $\mathbf{X}'\mathbf{X}\mathbf{w} = \mathbf{X}'\mathbf{y}$ have a unique solution exactly when $\mathcal{N}(\mathbf{X}'\mathbf{X}) = \{\mathbf{0}\}$, which is exactly when $\mathcal{N}(\mathbf{X}) = \{\mathbf{0}\}$, the case of no redundant predictors.

**5.20.** Let $\mathcal{S}$ be a subspace of $\mathbb{R}^2$. If $\mathcal{S}$ has only the zero vector, then $\mathcal{S} = \{\mathbf{0}\}$. Otherwise choose $\mathbf{v} \ne \mathbf{0}$ in $\mathcal{S}$. By Theorem 5.8, $\operatorname{span}\{\mathbf{v}\} \subseteq \mathcal{S}$, and $\operatorname{span}\{\mathbf{v}\}$ is the line through the origin along $\mathbf{v}$. If $\mathcal{S} = \operatorname{span}\{\mathbf{v}\}$ we are done. Otherwise there is $\mathbf{w} \in \mathcal{S}$ that is not a multiple of $\mathbf{v}$. We show that $d = v_1w_2 - v_2w_1 \ne 0$. Suppose $d = 0$, so $v_1w_2 = v_2w_1$. If $v_1 \ne 0$, then $\mathbf{w} = (w_1/v_1)\mathbf{v}$: the first entry is $w_1$, and the second is $w_1v_2/v_1 = v_1w_2/v_1 = w_2$. If $v_1 = 0$, then $v_2 \ne 0$ and $d = -v_2w_1 = 0$ gives $w_1 = 0$, so $\mathbf{w} = (w_2/v_2)\mathbf{v}$. Either way $\mathbf{w}$ is a multiple of $\mathbf{v}$, which is a contradiction. So $d \ne 0$. Now for any $\mathbf{b} \in \mathbb{R}^2$ put

$$
c_1 = \frac{b_1w_2 - b_2w_1}{d}, \qquad c_2 = \frac{v_1b_2 - v_2b_1}{d}
$$

Then the first entry of $c_1\mathbf{v} + c_2\mathbf{w}$ is

$$
\frac{(b_1w_2 - b_2w_1)v_1 + (v_1b_2 - v_2b_1)w_1}{d}
= \frac{b_1(v_1w_2 - v_2w_1)}{d} = b_1
$$

and the second entry is

$$
\frac{(b_1w_2 - b_2w_1)v_2 + (v_1b_2 - v_2b_1)w_2}{d}
= \frac{b_2(v_1w_2 - v_2w_1)}{d} = b_2
$$

So every $\mathbf{b}$ is a combination of $\mathbf{v}$ and $\mathbf{w}$, which lie in $\mathcal{S}$. By Lemma 5.5, $\mathbf{b} \in \mathcal{S}$, so $\mathcal{S} = \mathbb{R}^2$.

### Checking the Hand Computations in Code

The block below repeats the elimination code of Section 5.3 and checks the numerical answers above.

```python
import numpy as np
from fractions import Fraction

np.set_printoptions(precision=3, suppress=True)


def rref(M):
    """Reduced row echelon form of an integer matrix, exact."""
    R = [[Fraction(int(v)) for v in row] for row in M]
    m, n = len(R), len(R[0])
    pivots = []
    r = 0
    for c in range(n):
        if r == m:
            break
        p = next((i for i in range(r, m) if R[i][c] != 0), None)
        if p is None:
            continue
        R[r], R[p] = R[p], R[r]
        R[r] = [x / R[r][c] for x in R[r]]
        for i in range(m):
            if i != r and R[i][c] != 0:
                f = R[i][c]
                R[i] = [a - f * b for a, b in zip(R[i], R[r])]
        pivots.append(c)
        r += 1
    return R, pivots


def null_space_exact(M):
    """Special solutions of M x = 0 as the columns of a matrix."""
    R, pivots = rref(M)
    n = len(R[0])
    free = [j for j in range(n) if j not in pivots]
    S = np.zeros((n, len(free)))
    for k, j in enumerate(free):
        S[j, k] = 1.0
        for i, p in enumerate(pivots):
            S[p, k] = 0.0 - float(R[i][j])
    return S, pivots, free


# 5.3: weights for the second pair
M = np.array([[1.0, 2.0], [2.0, 1.0]])
b = np.array([5.0, 7.0])
c = np.array([(2 * b[1] - b[0]) / 3, (2 * b[0] - b[1]) / 3])
print(c, M @ c)
```

The weights come out as $c_1 = 3$ and $c_2 = 1$ for the target $(5, 7)'$, and $\mathbf{M}\mathbf{c}$ reproduces $(5, 7)'$, so the formulas $c_1 = (2b_2 - b_1)/3$ and $c_2 = (2b_1 - b_2)/3$ from Exercise 5.3 are correct.

```python
# 5.4, 5.11, 5.12 and 5.14: null spaces and special solutions
A4 = np.array([[1, 2, 0], [0, 0, 1], [1, 2, 1]])
print(null_space_exact(A4)[0].ravel())

A11 = np.array([[1, 1, 1], [1, 2, 3]])
N11 = null_space_exact(A11)[0]
xp = np.array([-2.0, 8.0, 0.0])
print(N11.ravel(), A11 @ xp, A11 @ (xp + 3 * N11.ravel()))

A12 = np.array([[1, 3, 0, 2], [2, 6, 1, 7], [1, 3, 1, 5]])
N12, piv12, free12 = null_space_exact(A12)
print(piv12, free12)
print(N12.T)
print(A12 @ N12)
print(3 * A12[:, 0], 2 * A12[:, 0] + 3 * A12[:, 2], A12[:, [1, 3]].T)

A14 = np.array([[1, 0], [0, 1], [1, 1]])
B14 = np.array([[1, 1], [1, 0], [0, 1]])
K14 = null_space_exact(np.hstack([A14, -B14]))[0]
print(K14.ravel(), A14 @ K14[:2, 0], B14 @ K14[2:, 0])
```

The output confirms: the null space of the matrix in Exercise 5.4 is the line through $(-2, 1, 0)'$; the particular solution and the shifted solution of Exercise 5.11 both reproduce $(6, 14)'$; the special solutions of Exercise 5.12 are $(-3, 1, 0, 0)'$ and $(-2, 0, -3, 1)'$ with pivot columns $0$ and $2$ (counting from 0), $\mathbf{A}\mathbf{N}$ is zero, and the free columns of $\mathbf{A}$ equal $3\mathbf{a}_{\ast 1}$ and $2\mathbf{a}_{\ast 1} + 3\mathbf{a}_{\ast 3}$; and the vector found in Exercise 5.14 is $(1, 0, 1)'$ from either side.

```python
# 5.2, 5.5, 5.6, 5.13, 5.15, 5.16, 5.17: membership and sums
def in_span(V, b):
    w = np.linalg.lstsq(V, b, rcond=None)[0]
    return bool(np.allclose(V @ w, b))


V = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
print(in_span(V, np.array([3.0, 1.0, 4.0])),
      in_span(V, np.array([3.0, 1.0, 5.0])))

A5 = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
print(in_span(A5, np.array([1.0, 2.0, 3.0])),
      in_span(A5, np.array([1.0, 2.0, 4.0])))

S6 = np.array([[1.0, 1.0, 0.0]]).T
T6 = np.array([[0.0, 1.0, 1.0]]).T
w6 = np.array([1.0, 2.0, 1.0])
print(in_span(S6, w6), in_span(T6, w6), in_span(np.hstack([S6, T6]), w6))

S13 = np.array([[1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]]).T
T13 = np.array([[-1.0, 1.0, 0.0], [1.0, 0.0, 1.0]]).T
for s, t in [([.5, .5, 0], [.5, -.5, 0]), ([.5, .5, 0], [-.5, .5, 0]),
             ([-.5, 0, .5], [.5, 0, .5])]:
    s, t = np.array(s), np.array(t)
    print(s + t, in_span(S13, s), in_span(T13, t))
print(null_space_exact(np.array([[1, -1, 1], [1, 1, -1]]))[0].ravel())

x = np.array([2.0, 3.0, 5.0, 6.0, 9.0])
xc = x - x.mean()
print(xc, 10 * np.ones(5) + 2 * x - (20 * np.ones(5) + 2 * xc))

X = np.column_stack([np.ones(5), x, 60 * x])
w1 = np.array([10.0, 2.0, 0.0])
t = 0.25
print(np.allclose(X @ w1, X @ (w1 + t * np.array([0.0, -60.0, 1.0]))))

ST = np.array([[1.0, 1, 0, 0], [0, 0, 1, 1]]).T
print(np.allclose(ST @ np.array([1.0, -1.0]), [1, 1, -1, -1]))
```

The membership answers are `True False` for Exercise 5.2, `True False` for Exercise 5.5, and `False False True` for Exercise 5.6 (the vector $(1, 2, 1)'$ is in neither line but is in their sum). The three splits of $\mathbf{e}_1$, $\mathbf{e}_2$, $\mathbf{e}_3$ in Exercise 5.13 each print the unit vector and `True True`, the intersection of the two planes is $(0, 1, 1)'$, the difference in Exercise 5.15 is the zero vector, and the last two checks print `True`.

## Coding Exercises

**5.C1.** The function fits the best weights by least squares and checks that the fit reaches $\mathbf{b}$ within a tolerance.

```python
import numpy as np

rng = np.random.default_rng(3)


def in_column_space(A, b, tol=1e-9):
    w = np.linalg.lstsq(A, b, rcond=None)[0]
    return bool(np.linalg.norm(A @ w - b) < tol)


X = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 4.0]])
tests = {"1": X[:, 0], "x": X[:, 1], "y": np.array([3.0, 5.0, 4.0]),
         "X(2,-1)": X @ np.array([2.0, -1.0])}
for name, b in tests.items():
    print(name, in_column_space(X, b))

count = sum(in_column_space(X, rng.normal(size=3)) for _ in range(1000))
print(count)
```

The output is `True` for $\mathbf{1}$, `True` for $\mathbf{x}$, `False` for $\mathbf{y} = (3, 5, 4)'$, and `True` for $\mathbf{X}(2, -1)'$, in agreement with Example 5.14 (the plane equation $2b_1 - 3b_2 + b_3 = 0$ gives $-5$ for $\mathbf{y}$). Of 1,000 random vectors in $\mathbb{R}^3$, none lies in $\mathcal{C}(\mathbf{X})$: the count is $0$. The reason is geometric. The column space is a plane, which has no thickness inside $\mathbb{R}^3$, and a random vector with continuous entries lands exactly on a given plane with probability zero. The test also depends on the tolerance: a random vector falls within $10^{-9}$ of the plane only with a probability that is essentially zero.

**5.C2.** For each random integer matrix we compute the special solutions and test one solution of the system, and we count free columns as the second dimension of the null space matrix.

```python
rng = np.random.default_rng(4)
free_counts, good = [], []
for _ in range(200):
    A = rng.integers(-2, 3, size=(5, 8))
    N, pivots, free = null_space_exact(A)
    free_counts.append(len(free))
    x0 = rng.integers(-5, 6, size=8).astype(float)
    b = A @ x0
    t = rng.normal(size=N.shape[1])
    good.append(np.allclose(A @ (x0 + N @ t), b))
print(all(good), min(free_counts), max(free_counts))
print(np.bincount(free_counts))
```

Every one of the 200 shifted vectors $\mathbf{x}_0 + \mathbf{N}\mathbf{t}$ solves the system, as Theorem 5.20 says. The number of free columns is at least $3$ for every matrix, because a $5 \times 8$ matrix has at most five pivots among its eight columns. The printed counts show that all 200 matrices have exactly three free columns (the count array reads $[0, 0, 0, 200]$), so each of these random matrices has all five pivots. So a random $5 \times 8$ matrix has a three-direction null space, and a system $\mathbf{A}\mathbf{x} = \mathbf{b}$ with such a matrix has many solutions whenever it has one.

**5.C3.** First build $\mathbf{B}$ so that its first column is $\mathbf{A}(1, 2)'$, a vector in both column spaces.

```python
rng = np.random.default_rng(6)
A = rng.integers(-3, 4, size=(6, 2))
b1 = A @ np.array([1, 2])
b2 = rng.integers(-3, 4, size=6)
B = np.column_stack([b1, b2])
K, piv, free = null_space_exact(np.hstack([A, -B]))
print(K.shape)
u = K[:2, 0]
x = A @ u
print(K.ravel(), x, b1)
print(np.allclose(x, b1))

B2 = rng.integers(-3, 4, size=(6, 2))
K2 = null_space_exact(np.hstack([A, -B2]))[0]
print(K2.shape)
```

The null space of $[\mathbf{A}\ \ {-\mathbf{B}}]$ has one column, so there is one free variable and the intersection is a line. The special solution is $(1, 2, 1, 0)'$, so its top half is $\mathbf{u} = (1, 2)'$ and $\mathbf{A}\mathbf{u} = \mathbf{b}_1 = \mathbf{A}(1, 2)'$, which is what the `allclose` line confirms: the intersection is the line through $\mathbf{b}_1$. After replacing the first column by another random vector, `K2.shape` has zero columns: no free variables, so the intersection is only $\{\mathbf{0}\}$. Two random two-dimensional pieces of $\mathbb{R}^6$ generally share only the origin, and an intersection is something we have to build in on purpose.

**5.C4.** We redraw the two planes of Exercise 5.13 with their common line $\operatorname{span}\{(0, 1, 1)'\}$, and add $\mathbf{e}_1$.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

Path("figures/ch05").mkdir(parents=True, exist_ok=True)


def sheet(ax, p, q, lo=-1.0, hi=1.0, color="#1f77b4", alpha=0.3):
    s, t = np.meshgrid(np.linspace(lo, hi, 12), np.linspace(lo, hi, 12))
    P = [s * p[i] + t * q[i] for i in range(3)]
    ax.plot_surface(P[0], P[1], P[2], color=color, alpha=alpha,
                    linewidth=0, shade=False)


sa, sb = np.array([1.0, 1, 0]), np.array([-1.0, 0, 1])
ta, tb = np.array([-1.0, 1, 0]), np.array([1.0, 0, 1])
d = np.array([0.0, 1.0, 1.0])
print(d[0] - d[1] + d[2], d[0] + d[1] - d[2])

fig = plt.figure(figsize=(7.0, 6.2))
fig.subplots_adjust(left=0.0, right=0.85)
ax = fig.add_subplot(1, 1, 1, projection="3d")
sheet(ax, sa, sb)
sheet(ax, ta, tb, color="#d95f02")
ax.plot(*np.array([-1.2 * d, 1.2 * d]).T, color="black", lw=3)
ax.quiver(0, 0, 0, 1, 0, 0, color="#666666", lw=2,
          arrow_length_ratio=0.12)
ax.text(1.05, 0.05, 0.05, "e1", fontsize=12)
for lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
    lim(-1.6, 1.6)
ax.set_box_aspect((1, 1, 1))
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.set_zlabel("$x_3$")
ax.view_init(20, -58)
fig.savefig("figures/ch05/fig_sol_5_C4.png", dpi=150,
            bbox_inches="tight", pad_inches=0.3)
plt.close(fig)
```

The printed check is `0.0 0.0`, so the direction $(0, 1, 1)'$ satisfies both plane equations ($0 - 1 + 1 = 0$ and $0 + 1 - 1 = 0$). The picture shows two sheets crossing along the black line, which lies in both. The intersection of two different planes through the origin is a line through the origin, and the arrow for $\mathbf{e}_1$ points out of the line: $\mathbf{e}_1$ is in neither plane (its entries give $1 \ne 0$ in both equations), though it is the sum of a vector from each, as Exercise 5.13 shows.
