# Solutions to Chapter 8

Worked solutions to the exercises of Chapter 8, in the same order as the exercises. Try each exercise before you read its solution. The code at the end of the math solutions checks the hand computations, and the coding solutions come last.

## Math Exercises

### Warm-Up

**8.1.** A vector of $\mathcal{S}$ has the form $a(1, 1, 0, 0)' + b(0, 1, 1, 0)' = (a, a+b, b, 0)'$, and a vector of $\mathcal{T}$ has the form $c(1, 0, -1, 0)' + d(0, 0, 0, 1)' = (c, 0, -c, d)'$. Setting them equal entry by entry gives $d = 0$, $a = c$, $a + b = 0$, and $b = -c$. The last two say $b = -a$ and $b = -c = -a$, which agree. So the intersection consists of the vectors $(a, 0, -a, 0)' = a(1, 0, -1, 0)'$. A basis of $\mathcal{S}\cap\mathcal{T}$ is $(1, 0, -1, 0)'$, and $\dim(\mathcal{S}\cap\mathcal{T}) = 1$. (This vector is the first basis vector of $\mathcal{T}$, and it equals the difference of the two basis vectors of $\mathcal{S}$.) Both $\mathcal{S}$ and $\mathcal{T}$ have two independent spanning vectors, so each has dimension 2. By the dimension formula, $\dim(\mathcal{S}+\mathcal{T}) = 2 + 2 - 1 = 3$.

**8.2.** *Complement.* A vector $(a, a, a)'$ in $\mathcal{T}$ lies in $\mathcal{S}$ only if its third entry is zero, so $a = 0$ and $\mathcal{S}\cap\mathcal{T} = \{\mathbf{0}\}$. Then $\dim(\mathcal{S}+\mathcal{T}) = 2 + 1 = 3$, so $\mathcal{S}+\mathcal{T} = \mathbb{R}^3$ by Theorem 8.4. *Split.* We need $\mathbf{x} = (2, 3, 5)' = \mathbf{s} + a(1, 1, 1)'$ with $\mathbf{s}$ having third entry 0. The third entry gives $a = 5$, so the $\mathcal{T}$-piece is $(5, 5, 5)'$ and the $\mathcal{S}$-piece is $(2-5, 3-5, 0)' = (-3, -2, 0)'$. *Not a complement.* The line $\operatorname{span}\{(1, 1, 0)'\}$ lies inside $\mathcal{S}$, so its intersection with $\mathcal{S}$ is the whole line and not $\{\mathbf{0}\}$.

**8.3.** (a) False. By the dimension formula, $\dim(\mathcal{S}\cap\mathcal{T}) = 2 + 2 - \dim(\mathcal{S}+\mathcal{T}) \ge 4 - 3 = 1$, so two planes in $\mathbb{R}^3$ always share at least a line, and complementary subspaces must share only $\mathbf{0}$. (Also, the dimensions $2 + 2$ do not add to 3.) (b) True. The intersection of the line with the plane is a subspace of the line, so it is $\{\mathbf{0}\}$ or the whole line, and the line is not inside the plane. Hence the intersection is $\{\mathbf{0}\}$, and $\dim(\mathcal{S}+\mathcal{T}) = 1 + 2 = 3$, so the sum is $\mathbb{R}^3$. (c) False. Theorem 8.7 says that a subspace other than $\{\mathbf{0}\}$ and $\mathbb{R}^n$ has more than one complement. For the line through $\mathbf{e}_1$, the lines through $\mathbf{e}_2$ and through $(1, 1)'$ are two different complements.

**8.4.** Square each matrix.

$$
\mathbf{A}_1^2 = \begin{bmatrix} 1 & 2 \\ 0 & 0 \end{bmatrix}\begin{bmatrix} 1 & 2 \\ 0 & 0 \end{bmatrix} = \begin{bmatrix} 1 & 2 \\ 0 & 0 \end{bmatrix},\qquad
\mathbf{A}_2^2 = \begin{bmatrix} 2 & 2 \\ 2 & 2 \end{bmatrix}
$$

$$
\mathbf{A}_3^2 = \begin{bmatrix} 4 - 2 & -4 + 2 \\ 2 - 1 & -2 + 1 \end{bmatrix} = \begin{bmatrix} 2 & -2 \\ 1 & -1 \end{bmatrix},\qquad
\mathbf{A}_4^2 = \begin{bmatrix} 0 & 1 \\ 0 & 1 \end{bmatrix}
$$

So $\mathbf{A}_1$, $\mathbf{A}_3$, and $\mathbf{A}_4$ are projectors, and $\mathbf{A}_2$ is not. For $\mathbf{A}_1$, the column space is spanned by $(1, 0)'$, and $\mathbf{A}_1\mathbf{x} = \mathbf{0}$ when $x_1 + 2x_2 = 0$, so the null space is spanned by $(2, -1)'$: it projects onto the horizontal axis along the line through $(2, -1)'$. For $\mathbf{A}_3$, the columns are multiples of $(2, 1)'$, and $\mathbf{A}_3\mathbf{x} = \mathbf{0}$ when $2x_1 - 2x_2 = 0$, so the null space is spanned by $(1, 1)'$: it projects onto the line through $(2, 1)'$ along the line through $(1, 1)'$. For $\mathbf{A}_4$, the columns are multiples of $(1, 1)'$, and $\mathbf{A}_4\mathbf{x} = \mathbf{0}$ when $x_2 = 0$: it projects onto the line through $(1, 1)'$ along the horizontal axis. (It equals $\mathbf{I} - \mathbf{P}$ for the matrix $\mathbf{P}$ of Example 8.11.)

**8.5.** Use Theorem 8.12 with $\mathbf{u} = (1, 1)'$. We need $\mathbf{v}$ with $\mathcal{N}(\mathbf{v}') = \operatorname{span}\{(1, -2)'\}$, so $\mathbf{v}'(1, -2)' = 0$. Take $\mathbf{v} = (2, 1)'$. Then $\mathbf{v}'\mathbf{u} = 3$ and

$$
\mathbf{P} = \frac{1}{3}\begin{bmatrix} 1 \\ 1 \end{bmatrix}\begin{bmatrix} 2 & 1 \end{bmatrix} = \frac{1}{3}\begin{bmatrix} 2 & 1 \\ 2 & 1 \end{bmatrix}
$$

Applied to $(4, 1)'$, this gives $\mathbf{P}(4, 1)' = \tfrac{1}{3}(9, 9)' = (3, 3)'$, which is in $\operatorname{span}\{(1, 1)'\}$. The other piece is $(4, 1)' - (3, 3)' = (1, -2)'$, which is in $\operatorname{span}\{(1, -2)'\}$.

**8.6.** The mean of $\mathbf{y} = (3, 5, 6, 10)'$ is $24/4 = 6$. Average and deviations: $\mathbf{y} = 6\cdot\mathbf{1} + (-3, -1, 0, 4)'$, and the deviations sum to $-3 - 1 + 0 + 4 = 0$, so they lie in $\mathcal{N}(\mathbf{1}')$. Baseline: $y_1 = 3$, so $\mathbf{y} = 3\cdot\mathbf{1} + (0, 2, 3, 7)'$, and the second piece has first entry 0, so it lies in $\mathcal{N}(\mathbf{e}_1')$. In both cases the two pieces add to $\mathbf{y}$.

### Core

**8.7.** The columns of $[\mathbf{A}\ \mathbf{B}]$ span $\mathcal{C}(\mathbf{A})+\mathcal{C}(\mathbf{B})$, since a combination of all columns is a combination of those of $\mathbf{A}$ plus a combination of those of $\mathbf{B}$. By the dimension formula,

$$
\operatorname{rank}([\mathbf{A}\ \mathbf{B}]) = \operatorname{rank}(\mathbf{A}) + \operatorname{rank}(\mathbf{B}) - \dim\bigl(\mathcal{C}(\mathbf{A})\cap\mathcal{C}(\mathbf{B})\bigr)
$$

so the rank of the combined matrix equals the sum of ranks exactly when the intersection has dimension 0, which means it is $\{\mathbf{0}\}$. For a matrix $\mathbf{X}$ and a single column $\mathbf{z}$, the rank of $\mathbf{z}$ is 1 if $\mathbf{z}\ne\mathbf{0}$ and 0 if $\mathbf{z} = \mathbf{0}$. The intersection $\mathcal{C}(\mathbf{X})\cap\operatorname{span}\{\mathbf{z}\}$ is $\{\mathbf{0}\}$ exactly when $\mathbf{z}\notin\mathcal{C}(\mathbf{X})$, or $\mathbf{z} = \mathbf{0}$. Hence $\operatorname{rank}([\mathbf{X}\ \mathbf{z}]) = \operatorname{rank}(\mathbf{X}) + 1$ exactly when $\mathbf{z}\notin\mathcal{C}(\mathbf{X})$ (the zero vector lies in $\mathcal{C}(\mathbf{X})$). For example, with $\mathbf{X}$ having columns $\mathbf{e}_1$ and $\mathbf{e}_2$ in $\mathbb{R}^3$, the vector $(1, 1, 0)'$ lies in $\mathcal{C}(\mathbf{X})$ and the rank stays 2, while $(0, 0, 1)'$ lies outside and the rank becomes 3.

**8.8.** Let $\mathbf{x}\in\mathcal{U}$. Since $\mathbb{R}^n = \mathcal{S}\oplus\mathcal{T}$, write $\mathbf{x} = \mathbf{s}+\mathbf{t}$ with $\mathbf{s}\in\mathcal{S}$ and $\mathbf{t}\in\mathcal{T}$. Because $\mathcal{S}\subseteq\mathcal{U}$, we have $\mathbf{s}\in\mathcal{U}$, so $\mathbf{t} = \mathbf{x}-\mathbf{s}\in\mathcal{U}$, and therefore $\mathbf{t}\in\mathcal{U}\cap\mathcal{T}$. This shows $\mathcal{U}\subseteq\mathcal{S}+(\mathcal{U}\cap\mathcal{T})$. For the other inclusion, $\mathcal{S}\subseteq\mathcal{U}$ and $\mathcal{U}\cap\mathcal{T}\subseteq\mathcal{U}$, and $\mathcal{U}$ is closed under addition. So $\mathcal{U} = \mathcal{S}+(\mathcal{U}\cap\mathcal{T})$. The sum is direct because $\mathcal{S}\cap(\mathcal{U}\cap\mathcal{T})\subseteq\mathcal{S}\cap\mathcal{T} = \{\mathbf{0}\}$.

**8.9.** (a) If $\mathbf{P}\mathbf{x} = \mathbf{x}$, then $\mathbf{x}$ is the image of $\mathbf{x}$ under $\mathbf{P}$, so $\mathbf{x}\in\mathcal{C}(\mathbf{P})$. If $\mathbf{x}\in\mathcal{C}(\mathbf{P})$, write $\mathbf{x} = \mathbf{P}\mathbf{w}$. Then $\mathbf{P}\mathbf{x} = \mathbf{P}^2\mathbf{w} = \mathbf{P}\mathbf{w} = \mathbf{x}$.

(b) $(\mathbf{I}-\mathbf{P})^2 = \mathbf{I} - 2\mathbf{P} + \mathbf{P}^2 = \mathbf{I}-\mathbf{P}$, so $\mathbf{I}-\mathbf{P}$ is a projector. If $\mathbf{x}\in\mathcal{N}(\mathbf{P})$, then $\mathbf{x} = \mathbf{x} - \mathbf{P}\mathbf{x} = (\mathbf{I}-\mathbf{P})\mathbf{x}\in\mathcal{C}(\mathbf{I}-\mathbf{P})$. Conversely $\mathbf{P}(\mathbf{I}-\mathbf{P})\mathbf{w} = \mathbf{P}\mathbf{w} - \mathbf{P}^2\mathbf{w} = \mathbf{0}$, so $\mathcal{C}(\mathbf{I}-\mathbf{P})\subseteq\mathcal{N}(\mathbf{P})$. Hence $\mathcal{C}(\mathbf{I}-\mathbf{P}) = \mathcal{N}(\mathbf{P})$. Next, $(\mathbf{I}-\mathbf{P})\mathbf{x} = \mathbf{0}$ exactly when $\mathbf{x} = \mathbf{P}\mathbf{x}$, which by (a) means $\mathbf{x}\in\mathcal{C}(\mathbf{P})$. Hence $\mathcal{N}(\mathbf{I}-\mathbf{P}) = \mathcal{C}(\mathbf{P})$.

(c) By (b), $\operatorname{rank}(\mathbf{I}-\mathbf{P}) = \dim\mathcal{N}(\mathbf{P}) = n - \operatorname{rank}(\mathbf{P})$ by rank-nullity. Adding $\operatorname{rank}(\mathbf{P})$ gives $n$.

**8.10.** We have

$$
\mathbf{u}\mathbf{v}' = \begin{bmatrix} 1 \\ 2 \\ 1 \end{bmatrix}\begin{bmatrix} 1 & 0 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 0 & 1 \\ 2 & 0 & 2 \\ 1 & 0 & 1 \end{bmatrix},\qquad \mathbf{v}'\mathbf{u} = 1 + 0 + 1 = 2
$$

so $\mathbf{P} = \tfrac{1}{2}\mathbf{u}\mathbf{v}'$. Write $\mathbf{M} = \mathbf{u}\mathbf{v}'$. The first row of $\mathbf{M}^2$ is $1\cdot(\text{row 1 of }\mathbf{M}) + 0\cdot(\text{row 2}) + 1\cdot(\text{row 3}) = (1, 0, 1) + (1, 0, 1) = (2, 0, 2)$, which is 2 times row 1 of $\mathbf{M}$. The second row is $2(1, 0, 1) + 2(1, 0, 1) = (4, 0, 4) = 2\cdot(\text{row 2})$, and the third is $(1, 0, 1) + (1, 0, 1) = (2, 0, 2) = 2\cdot(\text{row 3})$. So $\mathbf{M}^2 = 2\mathbf{M}$ and $\mathbf{P}^2 = \tfrac{1}{4}\mathbf{M}^2 = \tfrac{1}{2}\mathbf{M} = \mathbf{P}$. The column space is the line through $(1, 2, 1)'$. The null space is $\mathcal{N}(\mathbf{v}')$, the plane $x_1 + x_3 = 0$, spanned by $(1, 0, -1)'$ and $(0, 1, 0)'$. The trace is $\tfrac{1}{2}(1 + 0 + 1) = 1$, the rank. If $\mathbf{v}'\mathbf{u} = 0$, the formula divides by zero. The product $\mathbf{u}\mathbf{v}'$ still exists, and $(\mathbf{u}\mathbf{v}')^2 = \mathbf{u}(\mathbf{v}'\mathbf{u})\mathbf{v}' = \mathbf{O}$, so $\mathbf{u}\mathbf{v}'$ is nilpotent. In the language of the theorem, $\mathbf{u}$ lies in $\mathcal{N}(\mathbf{v}')$, so the line and the hyperplane are not complementary.

**8.11.** $(\mathbf{P}')^2 = (\mathbf{P}\mathbf{P})' = \mathbf{P}'$ by the product rule for the transpose, so $\mathbf{P}'$ is a projector. For $\mathbf{P} = \begin{bmatrix} 1 & -1 \\ 0 & 0 \end{bmatrix}$, we get $\mathbf{P}' = \begin{bmatrix} 1 & 0 \\ -1 & 0 \end{bmatrix}$. Its columns are multiples of $(1, -1)'$, so $\mathcal{C}(\mathbf{P}') = \operatorname{span}\{(1, -1)'\}$. And $\mathbf{P}'\mathbf{x} = (x_1, -x_1)' = \mathbf{0}$ exactly when $x_1 = 0$, so $\mathcal{N}(\mathbf{P}') = \operatorname{span}\{\mathbf{e}_2\}$. Compare $\mathcal{C}(\mathbf{P}) = \operatorname{span}\{\mathbf{e}_1\}$ and $\mathcal{N}(\mathbf{P}) = \operatorname{span}\{(1, 1)'\}$. The transpose projects onto a different line along a different line. Each of its two lines is at a right angle to one of the original lines: $(1, -1)'$ is orthogonal to $(1, 1)'$, and $\mathbf{e}_2$ is orthogonal to $\mathbf{e}_1$. Chapter 9 explains this pattern.

**8.12.** The constraint is $\mathbf{c}'\boldsymbol{\theta} = 0$ with $\mathbf{c} = (0, w_1, w_2, w_3)'$, and $\mathcal{N}(\mathbf{X}) = \operatorname{span}\{\mathbf{z}\}$ with $\mathbf{z} = (1, -1, -1, -1)'$. We have $\mathbf{c}'\mathbf{z} = -(w_1 + w_2 + w_3)$. By Theorem 8.16, $\mathcal{N}(\mathbf{c}')$ is a complement of $\mathcal{N}(\mathbf{X})$ exactly when $\mathbf{c}'\mathbf{z}\ne 0$, that is, when $w_1 + w_2 + w_3\ne 0$, and then Theorem 8.15 gives a unique representative of every parameter vector. For $\mathbf{w} = (1, 2, 1)'$: $\mathbf{c}'\mathbf{z} = -4$ and $\mathbf{c}'\boldsymbol{\theta}_0 = 74 + 2\cdot 64 + 87 = 289$. The representative is

$$
\boldsymbol{\theta}_0 - \frac{289}{-4}\,\mathbf{z} = \boldsymbol{\theta}_0 + 72.25\,\mathbf{z} = (72.25,\ 1.75,\ -8.25,\ 14.75)'
$$

Check the constraint: $1.75 + 2(-8.25) + 14.75 = 1.75 - 16.5 + 14.75 = 0$. Check the fitted values: $72.25 + 1.75 = 74$, $72.25 - 8.25 = 64$, $72.25 + 14.75 = 87$, the three section means. Here $\mu = 72.25 = (74 + 2\cdot 64 + 87)/4$ is the weighted mean of the section means with weights $(1, 2, 1)/4$.

**8.13.** $\mathbf{M}_1$: the column space is spanned by $(1, 0)'$, and $\mathbf{M}_1\mathbf{x} = (x_1 + x_2, 0)' = \mathbf{0}$ when $x_2 = -x_1$, so the null space is spanned by $(1, -1)'$. The two lines are different, so they meet only at $\mathbf{0}$ and have dimensions $1 + 1 = 2$: yes, $\mathbb{R}^2 = \mathcal{C}(\mathbf{M}_1)\oplus\mathcal{N}(\mathbf{M}_1)$. Also $\mathbf{M}_1^2 = \mathbf{M}_1$, so the ranks are $1$ and $1$. $\mathbf{M}_2$: the column space is spanned by $\mathbf{e}_1$ and $\mathbf{M}_2\mathbf{x} = (x_2, 0)' = \mathbf{0}$ when $x_2 = 0$, so the null space is also spanned by $\mathbf{e}_1$. The two coincide, so no. Here $\mathbf{M}_2^2 = \mathbf{O}$, so the ranks are $1$ and $0$. $\mathbf{M}_3$: the columns are multiples of $(1, 2)'$, so $\mathcal{C}(\mathbf{M}_3) = \operatorname{span}\{(1, 2)'\}$. And $\mathbf{M}_3\mathbf{x} = (x_1 + 2x_2)(1, 2)' = \mathbf{0}$ when $x_1 = -2x_2$, so $\mathcal{N}(\mathbf{M}_3) = \operatorname{span}\{(2, -1)'\}$. These lines differ, so yes. Here $\mathbf{M}_3^2 = \begin{bmatrix} 5 & 10 \\ 10 & 20 \end{bmatrix}$ has rank 1, the same as $\mathbf{M}_3$. In all three cases, Theorem 8.18 agrees: equal ranks exactly in the two cases with a direct sum.

### Stretch

**8.14.** Suppose $\mathbf{P}_1+\mathbf{P}_2$ is a projector. Then $(\mathbf{P}_1+\mathbf{P}_2)^2 = \mathbf{P}_1+\mathbf{P}_2$, and expanding the left side with $\mathbf{P}_1^2 = \mathbf{P}_1$ and $\mathbf{P}_2^2 = \mathbf{P}_2$ gives $\mathbf{P}_1\mathbf{P}_2 + \mathbf{P}_2\mathbf{P}_1 = \mathbf{O}$. Multiply this on the left by $\mathbf{P}_1$: $\mathbf{P}_1\mathbf{P}_2 + \mathbf{P}_1\mathbf{P}_2\mathbf{P}_1 = \mathbf{O}$. Multiply it on the right by $\mathbf{P}_1$: $\mathbf{P}_1\mathbf{P}_2\mathbf{P}_1 + \mathbf{P}_2\mathbf{P}_1 = \mathbf{O}$. Subtracting the second equation from the first gives $\mathbf{P}_1\mathbf{P}_2 - \mathbf{P}_2\mathbf{P}_1 = \mathbf{O}$, so the two products are equal. With $\mathbf{P}_1\mathbf{P}_2 + \mathbf{P}_2\mathbf{P}_1 = \mathbf{O}$ this gives $2\mathbf{P}_1\mathbf{P}_2 = \mathbf{O}$, so $\mathbf{P}_1\mathbf{P}_2 = \mathbf{P}_2\mathbf{P}_1 = \mathbf{O}$. Conversely, if both products are zero, then $(\mathbf{P}_1+\mathbf{P}_2)^2 = \mathbf{P}_1 + \mathbf{P}_2$.

For the column space, assume both products vanish. A vector in $\mathcal{C}(\mathbf{P}_1+\mathbf{P}_2)$ has the form $\mathbf{P}_1\mathbf{w}+\mathbf{P}_2\mathbf{w}$, which lies in $\mathcal{C}(\mathbf{P}_1)+\mathcal{C}(\mathbf{P}_2)$. In the other direction, if $\mathbf{x} = \mathbf{P}_1\mathbf{w}$, then $\mathbf{P}_2\mathbf{x} = \mathbf{P}_2\mathbf{P}_1\mathbf{w} = \mathbf{0}$, so $(\mathbf{P}_1+\mathbf{P}_2)\mathbf{x} = \mathbf{P}_1\mathbf{x} = \mathbf{x}$ (Exercise 8.9a). So $\mathcal{C}(\mathbf{P}_1)\subseteq\mathcal{C}(\mathbf{P}_1+\mathbf{P}_2)$, and likewise for $\mathbf{P}_2$, which gives $\mathcal{C}(\mathbf{P}_1+\mathbf{P}_2) = \mathcal{C}(\mathbf{P}_1)+\mathcal{C}(\mathbf{P}_2)$. The sum is direct: if $\mathbf{z}$ lies in both column spaces, then $\mathbf{z} = \mathbf{P}_1\mathbf{z}$ and $\mathbf{z} = \mathbf{P}_2\mathbf{z}$ (Exercise 8.9a), so $\mathbf{z} = \mathbf{P}_1\mathbf{P}_2\mathbf{z} = \mathbf{O}\mathbf{z} = \mathbf{0}$.

**8.15.** Squaring, $\mathbf{P}^2 = \mathbf{X}(\mathbf{Z}'\mathbf{X})^{-1}(\mathbf{Z}'\mathbf{X})(\mathbf{Z}'\mathbf{X})^{-1}\mathbf{Z}' = \mathbf{X}(\mathbf{Z}'\mathbf{X})^{-1}\mathbf{Z}' = \mathbf{P}$, so $\mathbf{P}$ is a projector. Every $\mathbf{P}\mathbf{x}$ is $\mathbf{X}$ times a vector, so $\mathcal{C}(\mathbf{P})\subseteq\mathcal{C}(\mathbf{X})$. And $\mathbf{P}\mathbf{X}\mathbf{w} = \mathbf{X}(\mathbf{Z}'\mathbf{X})^{-1}\mathbf{Z}'\mathbf{X}\mathbf{w} = \mathbf{X}\mathbf{w}$, so $\mathcal{C}(\mathbf{X})\subseteq\mathcal{C}(\mathbf{P})$. For the null space, $\mathbf{P}\mathbf{x} = \mathbf{0}$ means $\mathbf{X}\bigl[(\mathbf{Z}'\mathbf{X})^{-1}\mathbf{Z}'\mathbf{x}\bigr] = \mathbf{0}$. The columns of $\mathbf{X}$ are independent, so the bracket is $\mathbf{0}$, and since $(\mathbf{Z}'\mathbf{X})^{-1}$ is invertible, $\mathbf{Z}'\mathbf{x} = \mathbf{0}$. Conversely $\mathbf{Z}'\mathbf{x} = \mathbf{0}$ gives $\mathbf{P}\mathbf{x} = \mathbf{0}$. So $\mathcal{N}(\mathbf{P}) = \mathcal{N}(\mathbf{Z}')$, and by the converse in Theorem 8.10, $\mathbf{P}$ is the projector onto $\mathcal{C}(\mathbf{X})$ along $\mathcal{N}(\mathbf{Z}')$. For $\mathbf{X} = (1, 2, 3)'$ and $\mathbf{Z} = (1, 0, 1)'$ we have $\mathbf{Z}'\mathbf{X} = 1 + 0 + 3 = 4$, so

$$
\mathbf{P} = \frac{1}{4}\begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix}\begin{bmatrix} 1 & 0 & 1 \end{bmatrix} = \frac{1}{4}\begin{bmatrix} 1 & 0 & 1 \\ 2 & 0 & 2 \\ 3 & 0 & 3 \end{bmatrix}
$$

with trace $(1 + 0 + 3)/4 = 1$. It projects onto the line through $(1, 2, 3)'$ along the plane $x_1 + x_3 = 0$.

**8.16.** Two distinct lines through the origin in $\mathbb{R}^2$ meet only at $\mathbf{0}$, so each pair of the three lines has trivial intersection. But the sum of the three lies in $\mathbb{R}^2$ and has dimension at most 2, less than $1 + 1 + 1 = 3$, so the dimensions do not add and the sum is not direct. Concretely, with the lines through $\mathbf{e}_1$, $\mathbf{e}_2$, and $(1, 1)'$, we have $\mathbf{e}_1 + \mathbf{e}_2 + (-1)(1, 1)' = \mathbf{0}$, a zero sum of nonzero vectors, one from each line.

For the criterion, suppose the sum is direct. If $\mathbf{z}\in\mathcal{S}_1\cap\mathcal{S}_2$, then $\mathbf{z} + (-\mathbf{z}) + \mathbf{0} = \mathbf{0}$ is a zero sum with pieces in $\mathcal{S}_1$, $\mathcal{S}_2$, $\mathcal{S}_3$, so $\mathbf{z} = \mathbf{0}$. If $\mathbf{z}\in\mathcal{S}_3\cap(\mathcal{S}_1+\mathcal{S}_2)$, write $\mathbf{z} = \mathbf{s}_1 + \mathbf{s}_2$. Then $\mathbf{s}_1 + \mathbf{s}_2 + (-\mathbf{z}) = \mathbf{0}$, so $\mathbf{z} = \mathbf{0}$. Conversely, assume both conditions and let $\mathbf{s}_1 + \mathbf{s}_2 + \mathbf{s}_3 = \mathbf{0}$. Then $\mathbf{s}_3 = -(\mathbf{s}_1 + \mathbf{s}_2)$ lies in $\mathcal{S}_3\cap(\mathcal{S}_1+\mathcal{S}_2) = \{\mathbf{0}\}$, so $\mathbf{s}_3 = \mathbf{0}$. Then $\mathbf{s}_1 = -\mathbf{s}_2$ lies in $\mathcal{S}_1\cap\mathcal{S}_2 = \{\mathbf{0}\}$, so $\mathbf{s}_1 = \mathbf{s}_2 = \mathbf{0}$.

**8.17.** Let $\mathbf{P}$ be an $n\times n$ projector of rank $k$. By Theorem 8.10, $\mathbb{R}^n = \mathcal{C}(\mathbf{P})\oplus\mathcal{N}(\mathbf{P})$, with $\dim\mathcal{C}(\mathbf{P}) = k$ and $\dim\mathcal{N}(\mathbf{P}) = n-k$ by rank-nullity. Let $\mathbf{S}_1$ and $\mathbf{S}_2$ hold bases of these two subspaces and put $\mathbf{S} = [\mathbf{S}_1\ \mathbf{S}_2]$, which is invertible. Vectors of $\mathcal{C}(\mathbf{P})$ are fixed by $\mathbf{P}$ (Exercise 8.9a), so $\mathbf{P}\mathbf{S}_1 = \mathbf{S}_1$, and $\mathbf{P}\mathbf{S}_2 = \mathbf{O}$. Hence $\mathbf{P}\mathbf{S} = [\mathbf{S}_1\ \ \mathbf{O}] = \mathbf{S}\begin{bmatrix} \mathbf{I}_k & \mathbf{O} \\ \mathbf{O} & \mathbf{O} \end{bmatrix}$, so $\mathbf{S}^{-1}\mathbf{P}\mathbf{S} = \operatorname{diag}(\mathbf{I}_k, \mathbf{O})$. If $\mathbf{P}_a$ and $\mathbf{P}_b$ are two projectors of rank $k$, with $\mathbf{S}_a^{-1}\mathbf{P}_a\mathbf{S}_a = \mathbf{D} = \mathbf{S}_b^{-1}\mathbf{P}_b\mathbf{S}_b$, then $\mathbf{P}_b = (\mathbf{S}_b\mathbf{S}_a^{-1})\mathbf{P}_a(\mathbf{S}_b\mathbf{S}_a^{-1})^{-1}$, so they are similar. Similar matrices have equal trace by the cyclic property ($\operatorname{tr}(\mathbf{S}^{-1}\mathbf{P}\mathbf{S}) = \operatorname{tr}(\mathbf{P}\mathbf{S}\mathbf{S}^{-1}) = \operatorname{tr}(\mathbf{P})$), and the trace of $\mathbf{D}$ is $k$. So every rank-$k$ projector has trace $k$, which is also Theorem 8.10(4).

**8.18.** Let $\mathbf{N}^m = \mathbf{O}$ with $m\ge 1$. If $\mathbf{N}$ were invertible, then $\mathbf{N}^m$ would be a product of invertible matrices and hence invertible, but $\mathbf{O}$ is not invertible when $n\ge 1$. So $\mathbf{N}$ is not invertible.

Put $r_j = \operatorname{rank}(\mathbf{N}^j)$, with $r_0 = n$. Since $\mathcal{C}(\mathbf{N}^{j+1})\subseteq\mathcal{C}(\mathbf{N}^j)$, we have $r_{j+1}\le r_j$. Suppose $r_j = r_{j+1}$ for some $j$. Then $\mathcal{C}(\mathbf{N}^{j+1}) = \mathcal{C}(\mathbf{N}^j)$, since a subspace of a space with the same dimension is the whole space. Multiplying every vector of both spaces by $\mathbf{N}$ gives $\mathcal{C}(\mathbf{N}^{j+2}) = \mathcal{C}(\mathbf{N}^{j+1})$, so $r_{j+2} = r_{j+1}$, and so on: once two consecutive ranks agree, all later ranks agree. Now $r_m = 0$. If some positive rank repeated, it would repeat forever and could never reach 0. So as long as $r_j > 0$, the next rank is strictly smaller: $r_{j+1}\le r_j - 1$. Starting at $r_0 = n$, we get $r_j\le\max(n-j, 0)$ for every $j$, so $r_n = 0$, that is, $\mathbf{N}^n = \mathbf{O}$.

**8.19.** Compute $\mathbf{A}^2 = \begin{bmatrix} 4 & 2 & 1 \\ 0 & 0 & 0 \\ 0 & 0 & 0 \end{bmatrix}$ (first row: $2\cdot(2, 1, 0) + 1\cdot(0, 0, 1) = (4, 2, 1)$; second row: $(0, 0, 1)\mathbf{A}$ is the third row of $\mathbf{A}$, which is zero) and $\mathbf{A}^3 = \mathbf{A}^2\mathbf{A} = \begin{bmatrix} 8 & 4 & 2 \\ 0 & 0 & 0 \\ 0 & 0 & 0 \end{bmatrix} = 2\mathbf{A}^2$. The ranks of $\mathbf{A}^0,\dots,\mathbf{A}^3$ are $3, 2, 1, 1$, so $k = 2$ and $r = 1$. The column space $\mathcal{C}(\mathbf{A}^2)$ is spanned by $\mathbf{e}_1$, and $\mathbf{A}\mathbf{e}_1 = 2\mathbf{e}_1$, so $\mathbf{B} = [2]$. The null space $\mathcal{N}(\mathbf{A}^2)$ is the plane $4x_1 + 2x_2 + x_3 = 0$. Choose $\mathbf{w}_1 = (0, 1, -2)'$ (check: $0 + 2 - 2 = 0$). Then $\mathbf{w}_2 = \mathbf{A}\mathbf{w}_1 = (2\cdot 0 + 1,\ -2,\ 0)' = (1, -2, 0)'$, which is in the plane ($4 - 4 + 0 = 0$), and $\mathbf{A}\mathbf{w}_2 = (2 - 2, 0, 0)' = \mathbf{0}$. With

$$
\mathbf{S} = [\mathbf{e}_1\ \ \mathbf{w}_1\ \ \mathbf{w}_2] = \begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & -2 \\ 0 & -2 & 0 \end{bmatrix}
$$

whose determinant is $-4\ne 0$, we have $\mathbf{A}\mathbf{S} = [2\mathbf{e}_1\ \ \mathbf{w}_2\ \ \mathbf{0}] = \mathbf{S}\begin{bmatrix} 2 & 0 & 0 \\ 0 & 0 & 0 \\ 0 & 1 & 0 \end{bmatrix}$. So $\mathbf{S}^{-1}\mathbf{A}\mathbf{S} = \operatorname{diag}(\mathbf{B}, \mathbf{N})$ with $\mathbf{B} = [2]$ and $\mathbf{N} = \begin{bmatrix} 0 & 0 \\ 1 & 0 \end{bmatrix}$.

### Numerical Checks of the Hand Computations

This block checks the integer computations above.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)
rank = np.linalg.matrix_rank


def null_space(M):
    return np.linalg.svd(M)[2][rank(M):].T


def col_space(M):
    return np.linalg.svd(M)[0][:, :rank(M)]


def projector(S1, S2):
    n, k = S1.shape
    R1 = np.linalg.solve(np.hstack([S1, S2]), np.eye(n))[:k]
    return S1 @ R1


def col(*v):
    return np.array(v, dtype=float).reshape(-1, 1)


# 8.1: dimensions of S, T, S+T
S = np.hstack([col(1, 1, 0, 0), col(0, 1, 1, 0)])
T = np.hstack([col(1, 0, -1, 0), col(0, 0, 0, 1)])
print(rank(S), rank(T), rank(np.hstack([S, T])))

# 8.2: split of (2, 3, 5)'
S2_ = np.eye(3)[:, :2]
P2 = projector(S2_, col(1, 1, 1))
print(P2 @ col(2, 3, 5).ravel(), (np.eye(3) - P2) @ [2, 3, 5])

# 8.4: which matrices are idempotent
mats = [[[1, 2], [0, 0]], [[1, 1], [1, 1]], [[2, -2], [1, -1]],
        [[0, 1], [0, 1]]]
print([np.allclose(np.array(M) @ np.array(M), M) for M in mats])

# 8.5: projector onto (1,1)' along (1,-2)'
P5 = projector(col(1, 1), col(1, -2))
print(P5 * 3, P5 @ [4, 1])

# 8.10: rank-one projector
u, v = col(1, 2, 1), col(1, 0, 1)
P10 = u @ v.T / (v.T @ u)
print(P10 * 2, np.allclose(P10 @ P10, P10), np.trace(P10))

# 8.12: constrained representative with weights (1, 2, 1)
z = np.array([1.0, -1, -1, -1])
c = np.array([0.0, 1, 2, 1])
theta0 = np.array([0.0, 74, 64, 87])
rep = theta0 - (c @ theta0) / (c @ z) * z
print(c @ z, rep, c @ rep)

# 8.13: ranks of M and M^2
for M in ([[1, 1], [0, 0]], [[0, 1], [0, 0]], [[1, 2], [2, 4]]):
    M = np.array(M, dtype=float)
    print(rank(M), rank(M @ M))

# 8.15: P = X (Z'X)^{-1} Z'
X15, Z15 = col(1, 2, 3), col(1, 0, 1)
P15 = X15 @ np.linalg.solve(Z15.T @ X15, Z15.T)
print(P15 * 4, np.allclose(P15 @ P15, P15))

# 8.19: core-nilpotent form
A = np.array([[2, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=float)
print([rank(np.linalg.matrix_power(A, j)) for j in range(4)])
S19 = np.array([[1, 0, 1], [0, 1, -2], [0, -2, 0]], dtype=float)
print(np.linalg.det(S19), np.linalg.solve(S19, A @ S19))
```

The ranks in 8.1 are $2, 2, 3$. In 8.2 both pieces print as $(-3, -2, 0)$ and $(5, 5, 5)$. The idempotency test in 8.4 prints `True` for the first, third, and fourth matrix only. The matrix in 8.5 times 3 is $\begin{bmatrix} 2 & 1 \\ 2 & 1 \end{bmatrix}$, and the product with $(4, 1)'$ is $(3, 3)'$. In 8.10, twice the matrix is the integer matrix computed by hand, the matrix is idempotent, and the trace is 1. In 8.12, $\mathbf{c}'\mathbf{z} = -4$, the representative is $(72.25, 1.75, -8.25, 14.75)'$, and it satisfies the constraint. The rank pairs in 8.13 are $(1, 1)$, $(1, 0)$, $(1, 1)$. The projector in 8.15 times 4 is the integer matrix above. The ranks in 8.19 are $3, 2, 1, 1$, the determinant of $\mathbf{S}$ is $-4$, and $\mathbf{S}^{-1}\mathbf{A}\mathbf{S}$ is $\operatorname{diag}(2, \mathbf{N})$.

## Coding Exercises

**8.C1.** Build $\mathcal{S}$ and $\mathcal{T}$ from bases that share $q$ columns, so that $\mathcal{S}\cap\mathcal{T}$ contains at least those $q$ directions. The intersection is found from the null space of $[\mathbf{M}_1\ \ -\mathbf{M}_2]$ (as in Section 8.1) and the sum from the rank of $[\mathbf{M}_1\ \ \mathbf{M}_2]$.

```python
rng = np.random.default_rng(81)
table = {}
ok = True
for _ in range(500):
    q = int(rng.integers(0, 4))
    common = rng.normal(size=(8, q))
    M1 = np.hstack([common, rng.normal(size=(8, 5 - q))])
    M2 = np.hstack([common, rng.normal(size=(8, 4 - q))])
    d_sum = rank(np.hstack([M1, M2]))
    d_int = null_space(np.hstack([M1, -M2])).shape[1]
    ok = ok and (rank(M1) + rank(M2) - d_sum == d_int)
    table.setdefault(q, set()).add(d_int)
print(ok)
for q in sorted(table):
    print(q, sorted(table[q]))
```

The formula holds in all 500 trials (`True`). The table shows that the intersection has dimension 1 when $q = 0$, 1 when $q = 1$, 2 when $q = 2$, and 3 when $q = 3$. The dimension is $\max(q, 1)$. With $q = 0$ and $q = 1$ the bases share at most one column, yet the intersection is a line, because $\dim(\mathcal{S}+\mathcal{T})\le 8$ forces $\dim(\mathcal{S}\cap\mathcal{T})\ge 5 + 4 - 8 = 1$ in $\mathbb{R}^8$. Two random subspaces of dimensions 5 and 4 in $\mathbb{R}^8$ always meet in a line even with no shared columns.

**8.C2.** The ratio $\lVert\mathbf{P}\mathbf{x}\rVert/\lVert\mathbf{x}\rVert$ is computed for all 20,000 vectors at once, with the vectors as the columns of a matrix.

```python
rng = np.random.default_rng(82)
S1 = np.eye(4)[:, :2]
Xs = rng.normal(size=(4, 20000))


def max_ratio(P):
    return (np.linalg.norm(P @ Xs, axis=0)
            / np.linalg.norm(Xs, axis=0)).max()


for _ in range(5):
    P = projector(S1, rng.normal(size=(4, 2)))
    print(max_ratio(P), np.allclose(P, P.T))
P_orth = np.diag([1.0, 1.0, 0.0, 0.0])
print(max_ratio(P_orth), np.allclose(P_orth, P_orth.T))
```

All five random projectors are non-symmetric and stretch some vectors, with maximum ratios well above 1 (the printed values run from about 1.3 to 13.9 for this seed). The diagonal projector $\operatorname{diag}(1, 1, 0, 0)$, which slides along the coordinates perpendicular to $\mathcal{S}$, is symmetric and its maximum ratio is just under 1: it never lengthens a vector. The oblique projectors can lengthen vectors. Chapter 9 proves that orthogonal projectors never lengthen a vector.

**8.C3.** The null space vector is $\mathbf{z} = (1, -1, -1, -1, -1)'$, and the two constraint vectors are $\mathbf{c}_1 = (0, 1, 1, 1, 1)'$ and $\mathbf{c}_2 = (0, n_1, n_2, n_3, n_4)'$. Both have $\mathbf{c}'\mathbf{z}\ne 0$, so Theorem 8.16 applies.

```python
rng = np.random.default_rng(83)
sizes = np.array([5, 8, 12, 15])
true_means = np.array([50.0, 60.0, 55.0, 70.0])
grp = np.repeat(np.arange(4), sizes)
scores = true_means[grp] + 5 * rng.normal(size=sizes.sum())
G = np.eye(4)[grp]
Xd = np.column_stack([np.ones(40), G])
gm = np.array([scores[grp == j].mean() for j in range(4)])
fitted = G @ gm
z = null_space(Xd).ravel()
z = z / z[0]
print(np.round(gm, 3), rank(Xd), z)


def constrain(theta, c, z):
    return theta - (c @ theta) / (c @ z) * z


theta0 = np.concatenate([[0.0], gm])
for name, c in [("equal weights", np.array([0.0, 1, 1, 1, 1])),
                ("size weights", np.concatenate([[0.0], sizes]))]:
    th = constrain(theta0, c, z)
    print(name, np.round(th, 3), np.allclose(Xd @ th, fitted))
print(gm.mean(), scores.mean())
```

The design matrix has rank 4 and $\mathbf{z} = (1, -1, -1, -1, -1)'$. The group means are $47.431$, $60.502$, $55.484$, and $70.782$. Under the first constraint, $\mu = 58.550$ equals the mean of the four group means (the printed value of `gm.mean()`), and the effects add to zero. Under the second, $\mu = 61.217$ equals the mean of all 40 scores (the printed value of `scores.mean()`), and the size-weighted effects add to zero. Both representatives reproduce the group means (`True`). The two $\mu$ values differ because the groups have unequal sizes: the overall mean weights each group by its size and the mean of group means weights them equally. With equal group sizes the two constraints coincide. The constraint changes the meaning of $\mu$ and the effects, and leaves the fitted values alone.

**8.C4.** The helpers `col_space` and `null_space` from the checks above return bases of $\mathcal{C}(\mathbf{A}^k)$ and $\mathcal{N}(\mathbf{A}^k)$.

```python
rng = np.random.default_rng(84)
S_ = rng.normal(size=(5, 5))
B_ = rng.normal(size=(3, 3))
N_ = np.array([[0.0, 0.0], [1.0, 0.0]])
D_ = np.zeros((5, 5))
D_[:3, :3] = B_
D_[3:, 3:] = N_
A = S_ @ D_ @ np.linalg.inv(S_)
print([rank(np.linalg.matrix_power(A, j)) for j in range(5)])

k = 2
Ak = np.linalg.matrix_power(A, k)
S_new = np.hstack([col_space(Ak), null_space(Ak)])
Tm = np.linalg.solve(S_new, A @ S_new)
print(Tm)
print(np.abs(Tm[:3, 3:]).max() < 1e-8, np.abs(Tm[3:, :3]).max() < 1e-8)
print(rank(Tm[:3, :3]) == 3)
print(np.abs(np.linalg.matrix_power(Tm[3:, 3:], 2)).max() < 1e-8)
```

The ranks of $\mathbf{A}^0,\dots,\mathbf{A}^4$ are $5, 4, 3, 3, 3$, so $k = 2$ and the core has size 3. With bases from the SVD, both off-diagonal blocks of $\mathbf{S}'^{-1}\mathbf{A}\mathbf{S}'$ are zero to rounding, the $3\times 3$ block is invertible, and the $2\times 2$ block squares to the zero matrix, so it is nilpotent. The nilpotent block is not the matrix $\mathbf{N}$ used to build $\mathbf{A}$, because the basis of $\mathcal{N}(\mathbf{A}^2)$ is different, but it is similar to it: it has the same square-zero property.
