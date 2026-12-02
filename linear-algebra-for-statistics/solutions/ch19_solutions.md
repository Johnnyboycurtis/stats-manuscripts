# Solutions to Chapter 19

Worked solutions to the exercises of Chapter 19, in the same order as the exercises. Try each exercise before you read its solution.

## Math Exercises

### Warm-Up

**19.1.** The characteristic polynomial is $(3 - \lambda)(1 - \lambda) + 1 = \lambda^2 - 4\lambda + 4 = (\lambda - 2)^2$, so 2 is the only eigenvalue, with algebraic multiplicity 2. With $\mathbf{B} = \mathbf{A} - 2\mathbf{I} = \begin{bmatrix} 1 & 1 \\ -1 & -1 \end{bmatrix}$, the two rows are negatives of each other, so $\operatorname{rank}(\mathbf{B}) = 1$ and $\mathcal{N}(\mathbf{B}) = \operatorname{span}\{(1, -1)'\}$. The geometric multiplicity is 1, smaller than 2, so $\mathbf{A}$ is defective. Also $\mathbf{B}^2 = \begin{bmatrix} 1 - 1 & 1 - 1 \\ -1 + 1 & -1 + 1 \end{bmatrix} = \mathbf{O}$.

Take $\mathbf{w} = \mathbf{e}_1$, which is not in $\mathcal{N}(\mathbf{B})$. Then $\mathbf{B}\mathbf{w} = (1, -1)'$ and $\mathbf{B}^2\mathbf{w} = \mathbf{0}$, a chain of length 2. With the bottom first,

$$
\mathbf{S} = [\mathbf{B}\mathbf{w} \;\; \mathbf{w}] = \begin{bmatrix} 1 & 1 \\ -1 & 0 \end{bmatrix}, \qquad \det(\mathbf{S}) = 0 + 1 = 1, \qquad \mathbf{S}^{-1} = \begin{bmatrix} 0 & -1 \\ 1 & 1 \end{bmatrix}
$$

Check: $\mathbf{A}\mathbf{S} = [\mathbf{A}(1, -1)' \;\; \mathbf{A}\mathbf{e}_1] = \begin{bmatrix} 2 & 3 \\ -2 & -1 \end{bmatrix}$ and $\mathbf{S}\mathbf{J}_2(2) = \begin{bmatrix} 1 & 1 \\ -1 & 0 \end{bmatrix}\begin{bmatrix} 2 & 1 \\ 0 & 2 \end{bmatrix} = \begin{bmatrix} 2 & 1 + 2 \\ -2 & -1 \end{bmatrix}$. These agree, so $\mathbf{S}^{-1}\mathbf{A}\mathbf{S} = \mathbf{J}_2(2)$.

**19.2.** By Theorem 19.9(a) with $p = 4$, $\lambda = 2$: the diagonal entries are $2^4 = 16$, the entries on the first superdiagonal are $\binom{4}{1}2^3 = 32$, and the corner entry is $\binom{4}{2}2^2 = 24$:

$$
\mathbf{J}_3(2)^4 = \begin{bmatrix} 16 & 32 & 24 \\ 0 & 16 & 32 \\ 0 & 0 & 16 \end{bmatrix}
$$

Check: $\mathbf{J}_3(2)^2 = \begin{bmatrix} 4 & 4 & 1 \\ 0 & 4 & 4 \\ 0 & 0 & 4 \end{bmatrix}$, and squaring it, the $(1, 3)$ entry is $4 \cdot 1 + 4 \cdot 4 + 1 \cdot 4 = 24$, the $(1, 2)$ entry is $4 \cdot 4 + 4 \cdot 4 = 32$, and the $(1, 1)$ entry is $16$.

**19.3.** The Jordan forms correspond to the ways of writing 4 as a sum of block sizes. The geometric multiplicity is the number of blocks, and the minimal polynomial is $(t - 3)^k$ with $k$ the largest block size (Theorem 19.12(b)).

| Block sizes | Jordan form | Geometric multiplicity | Minimal polynomial |
| :--- | :--- | ---: | :--- |
| 4 | $\mathbf{J}_4(3)$ | 1 | $(t - 3)^4$ |
| 3, 1 | $\mathbf{J}_3(3) \oplus \mathbf{J}_1(3)$ | 2 | $(t - 3)^3$ |
| 2, 2 | $\mathbf{J}_2(3) \oplus \mathbf{J}_2(3)$ | 2 | $(t - 3)^2$ |
| 2, 1, 1 | $\mathbf{J}_2(3) \oplus \mathbf{J}_1(3) \oplus \mathbf{J}_1(3)$ | 3 | $(t - 3)^2$ |
| 1, 1, 1, 1 | $3\mathbf{I}_4$ | 4 | $t - 3$ |

**19.4.** The first row of $\mathbf{N}^2$ is $(0, 2, 1)$ times the columns of $\mathbf{N}$, namely $0$, $0 \cdot 2 + 2 \cdot 0 + 1 \cdot 0 = 0$, and $0 \cdot 1 + 2 \cdot 3 + 1 \cdot 0 = 6$. The other rows of $\mathbf{N}^2$ vanish, so $\mathbf{N}^2 = \begin{bmatrix} 0 & 0 & 6 \\ 0 & 0 & 0 \\ 0 & 0 & 0 \end{bmatrix}$. The first row of $\mathbf{N}^3 = \mathbf{N}^2\mathbf{N}$ is $(0, 0, 6)$ times the columns of $\mathbf{N}$, whose third entries are $0$, so $\mathbf{N}^3 = \mathbf{O}$.

Take $\mathbf{w} = \mathbf{e}_3$. Then $\mathbf{N}\mathbf{w} = (1, 3, 0)'$ and $\mathbf{N}^2\mathbf{w} = \mathbf{N}(1, 3, 0)' = (6, 0, 0)' \ne \mathbf{0}$, and $\mathbf{N}^3\mathbf{w} = \mathbf{0}$, so the chain has length 3. Listing it from the bottom,

$$
\mathbf{S} = [\mathbf{N}^2\mathbf{w} \;\; \mathbf{N}\mathbf{w} \;\; \mathbf{w}] = \begin{bmatrix} 6 & 1 & 0 \\ 0 & 3 & 0 \\ 0 & 0 & 1 \end{bmatrix}
$$

and $\mathbf{N}\mathbf{S} = [\mathbf{0} \;\; \mathbf{N}^2\mathbf{w} \;\; \mathbf{N}\mathbf{w}] = \mathbf{S}\begin{bmatrix} 0 & 1 & 0 \\ 0 & 0 & 1 \\ 0 & 0 & 0 \end{bmatrix} = \mathbf{S}\mathbf{J}_3(0)$. The matrix $\mathbf{S}$ is invertible (it is upper triangular with diagonal $6, 3, 1$), so $\mathbf{S}^{-1}\mathbf{N}\mathbf{S} = \mathbf{J}_3(0)$.

**19.5.** (a) True. With $n$ distinct eigenvalues each has algebraic multiplicity 1, hence geometric multiplicity 1, so each has a single block of size 1 (Theorem 19.7(c)), and the Jordan form is diagonal. (b) True. If $\mathbf{A}$ and $\mathbf{A}_2$ are similar, then $(\mathbf{A} - \lambda\mathbf{I})^j$ and $(\mathbf{A}_2 - \lambda\mathbf{I})^j$ are similar and have the same nullity for every $\lambda$ and $j$, so the block counts of Theorem 19.7(b) agree. (c) False. Both $\mathbf{J}_2(0) \oplus \mathbf{J}_2(0)$ and $\mathbf{J}_2(0) \oplus \mathbf{J}_1(0) \oplus \mathbf{J}_1(0)$ have characteristic polynomial $t^4$ and minimal polynomial $t^2$, but their geometric multiplicities of 0 are 2 and 3, so they are not similar by part (b).

#### Core

**19.6.** Apply Theorem 19.4 with $\mathcal{W} = \mathbb{C}^n$ and $\mathbf{N}^k = \mathbf{O}$: there is a basis of $\mathbb{C}^n$ of vectors $\mathbf{N}^j\mathbf{w}_i$ with $0 \le j < m_i$ and $\mathbf{N}^{m_i}\mathbf{w}_i = \mathbf{0}$. For each $i$ the $m_i$ vectors of the $i$th chain are part of a basis, so they are independent, and independent vectors in $\mathbb{C}^n$ number at most $n$. So $m_i \le n$ for every $i$. Then $\mathbf{N}^n(\mathbf{N}^j\mathbf{w}_i) = \mathbf{N}^{n+j}\mathbf{w}_i = \mathbf{0}$ because $n + j \ge m_i$. The matrix $\mathbf{N}^n$ sends every basis vector to $\mathbf{0}$, so $\mathbf{N}^n = \mathbf{O}$.

**19.7.** Theorem 19.7(b) with $\lambda = 0$ says the number of blocks of size at least $j$ is $\operatorname{nullity}(\mathbf{N}^j) - \operatorname{nullity}(\mathbf{N}^{j-1})$, with nullity $0$ at $j = 0$. The nullities $0, 3, 5, 6, 7$ for $j = 0, \dots, 4$ give the counts $3, 2, 1, 1$ for sizes at least $1, 2, 3, 4$. Since $\operatorname{nullity}(\mathbf{N}^4) = 7 = n$, $\mathbf{N}^4 = \mathbf{O}$, and the count for size at least 5 is $0$. The numbers of blocks of exactly each size are $3 - 2 = 1$ block of size 1, $2 - 1 = 1$ of size 2, $1 - 1 = 0$ of size 3, and $1 - 0 = 1$ of size 4. The Jordan form is $\mathbf{J}_4(0) \oplus \mathbf{J}_2(0) \oplus \mathbf{J}_1(0)$ (total size $4 + 2 + 1 = 7$), and the minimal polynomial is $t^4$.

**19.8.** Suppose $\mathbf{P}^2 = \mathbf{P}$. Then $\mathbf{P}$ is annihilated by $q(t) = t^2 - t = t(t - 1)$, so $m_{\mathbf{P}}$ divides $q$ by Theorem 19.12(a). Its roots are therefore among $0$ and $1$, each simple (a divisor of $t(t - 1)$ has no repeated factor). By Theorem 19.12(c), $\mathbf{P}$ is diagonalizable. If $\mathbf{R}^2 = \mathbf{I}$, then $\mathbf{R}$ is annihilated by $t^2 - 1 = (t - 1)(t + 1)$, whose roots are distinct, so $m_{\mathbf{R}}$ has simple roots and $\mathbf{R}$ is diagonalizable.

**19.9.** With $\mathbf{B} = \mathbf{A} - 2\mathbf{I}$ and $\mathbf{B}^2 = \mathbf{O}$, the binomial theorem gives $\mathbf{A}^k = (2\mathbf{I} + \mathbf{B})^k = 2^k\mathbf{I} + k\,2^{k-1}\mathbf{B}$, which is

$$
\mathbf{A}^k = 2^k\begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} + k\,2^{k-1}\begin{bmatrix} 1 & 1 \\ -1 & -1 \end{bmatrix} = 2^{k-1}\begin{bmatrix} 2 + k & k \\ -k & 2 - k \end{bmatrix}
$$

For $k = 2$ this is $2\begin{bmatrix} 4 & 2 \\ -2 & 0 \end{bmatrix} = \begin{bmatrix} 8 & 4 \\ -4 & 0 \end{bmatrix}$. Directly, $\mathbf{A}^2$ has first row $(9 - 1, 3 + 1) = (8, 4)$ and second row $(-3 - 1, -1 + 1) = (-4, 0)$.

**19.10.** The companion matrix is $\mathbf{C} = \begin{bmatrix} 1.6 & -0.64 \\ 1 & 0 \end{bmatrix}$. Its characteristic polynomial is $\lambda^2 - 1.6\lambda + 0.64 = (\lambda - 0.8)^2$. The matrix $\mathbf{C} - 0.8\mathbf{I} = \begin{bmatrix} 0.8 & -0.64 \\ 1 & -0.8 \end{bmatrix}$ is not zero and has determinant $-0.64 + 0.64 = 0$, so its rank is 1, the geometric multiplicity is 1, and $\mathbf{C}$ is defective. By Theorem 19.9 and $(\mathbf{C} - 0.8\mathbf{I})^2 = \mathbf{O}$ (Cayley-Hamilton), $\mathbf{C}^p = 0.8^p\mathbf{I} + p\,0.8^{p-1}(\mathbf{C} - 0.8\mathbf{I})$, so $x_t = (a + bt)\,0.8^t$. From $x_0 = 1$ we get $a = 1$, and from $x_1 = 0.8(1 + b) = 2$ we get $b = 1.5$. So $x_t = (1 + 1.5t)\,0.8^t$. Check: $x_2 = 1.6 \cdot 2 - 0.64 = 2.56$ and $(1 + 3)\,0.64 = 2.56$. The values are $x_3 = 5.5 \cdot 0.512 = 2.816$, $x_4 = 7 \cdot 0.4096 = 2.8672$, $x_5 = 8.5 \cdot 0.32768 = 2.785$, and the sequence decreases afterward, so the largest value is at $t = 4$. (The continuous function $(1 + 1.5t)\,0.8^t$ has its maximum where $1.5/(1 + 1.5t) = -\ln 0.8 \approx 0.223$, near $t = 3.8$, consistent with $t = 4$ among the integers.)

**19.11.** Since $\mathbf{A} = \mathbf{S}\mathbf{J}_2(2)\mathbf{S}^{-1}$ (Exercise 19.1), Theorem 19.13 gives $e^{t\mathbf{A}} = \mathbf{S}\,e^{2t}\begin{bmatrix} 1 & t \\ 0 & 1 \end{bmatrix}\mathbf{S}^{-1} = e^{2t}(\mathbf{I} + t\,\mathbf{S}\mathbf{N}_2\mathbf{S}^{-1})$, and $\mathbf{S}\mathbf{N}_2\mathbf{S}^{-1} = \mathbf{S}(\mathbf{J}_2(2) - 2\mathbf{I})\mathbf{S}^{-1} = \mathbf{A} - 2\mathbf{I} = \mathbf{B}$. So

$$
e^{t\mathbf{A}} = e^{2t}(\mathbf{I} + t\mathbf{B}) = e^{2t}\begin{bmatrix} 1 + t & t \\ -t & 1 - t \end{bmatrix}
$$

The derivative is $2e^{2t}(\mathbf{I} + t\mathbf{B}) + e^{2t}\mathbf{B}$, which at $t = 0$ equals $2\mathbf{I} + \mathbf{B} = \mathbf{A}$.

#### Stretch

**19.12.** The matrix $\mathbf{P}$ satisfies $\mathbf{P}\mathbf{e}_i = \mathbf{e}_{k+1-i}$, so $\mathbf{P}^2\mathbf{e}_i = \mathbf{e}_i$, that is, $\mathbf{P}^2 = \mathbf{I}$ and $\mathbf{P}^{-1} = \mathbf{P}$. For any $k \times k$ matrix $\mathbf{M}$, $(\mathbf{P}\mathbf{M}\mathbf{P})_{ij} = m_{k+1-i,\,k+1-j}$. For $\mathbf{M} = \mathbf{J}_k(\lambda)'$ the entry $m_{ab}$ is $\lambda$ if $a = b$, 1 if $a = b + 1$, and 0 otherwise. With $a = k + 1 - i$ and $b = k + 1 - j$: $a = b$ exactly when $i = j$, and $a = b + 1$ exactly when $j = i + 1$. So $\mathbf{P}\mathbf{J}_k(\lambda)'\mathbf{P}$ has $\lambda$ on the diagonal, 1 just above it, and 0 elsewhere, which is $\mathbf{J}_k(\lambda)$.

Now let $\mathbf{A} = \mathbf{S}\mathbf{J}\mathbf{S}^{-1}$ and let $\tilde{\mathbf{P}}$ be the block diagonal matrix with a $\mathbf{P}$ of the matching size for each block. Then $\tilde{\mathbf{P}}^{-1} = \tilde{\mathbf{P}}$ and $\tilde{\mathbf{P}}\mathbf{J}'\tilde{\mathbf{P}} = \mathbf{J}$, so $\mathbf{J}' = \tilde{\mathbf{P}}\mathbf{J}\tilde{\mathbf{P}}$. Transposing, $\mathbf{A}' = (\mathbf{S}')^{-1}\mathbf{J}'\mathbf{S}' = (\mathbf{S}')^{-1}\tilde{\mathbf{P}}\mathbf{J}\tilde{\mathbf{P}}\mathbf{S}' = \mathbf{Z}^{-1}\mathbf{J}\mathbf{Z}$ with $\mathbf{Z} = \tilde{\mathbf{P}}\mathbf{S}'$. Substituting $\mathbf{J} = \mathbf{S}^{-1}\mathbf{A}\mathbf{S}$ gives $\mathbf{A}' = (\mathbf{S}\mathbf{Z})^{-1}\mathbf{A}(\mathbf{S}\mathbf{Z})$, so $\mathbf{A}'$ is similar to $\mathbf{A}$.

**19.13.** Let $\lambda \ne 0$ be an eigenvalue of $\mathbf{A}$ (all eigenvalues are nonzero because $\mathbf{A}$ is invertible) and $\mu = 1/\lambda$. Then $-\mu\mathbf{A}^{-1}(\mathbf{A} - \lambda\mathbf{I}) = -\mu\mathbf{I} + \mu\lambda\mathbf{A}^{-1} = \mathbf{A}^{-1} - \mu\mathbf{I}$. All the matrices involved commute, so $(\mathbf{A}^{-1} - \mu\mathbf{I})^j = (-\mu)^j\mathbf{A}^{-j}(\mathbf{A} - \lambda\mathbf{I})^j$. Since $(-\mu)^j\mathbf{A}^{-j}$ is invertible, multiplying by it does not change the null space, so $\operatorname{nullity}((\mathbf{A}^{-1} - \mu\mathbf{I})^j) = \operatorname{nullity}((\mathbf{A} - \lambda\mathbf{I})^j)$ for every $j$. By Theorem 19.7(b), $\mathbf{A}^{-1}$ has as many blocks of size at least $j$ with eigenvalue $\mu$ as $\mathbf{A}$ has with eigenvalue $\lambda$, for every $j$, hence the same blocks. Every eigenvalue $\mu$ of $\mathbf{A}^{-1}$ arises this way: $\mathbf{A}^{-1}\mathbf{v} = \mu\mathbf{v}$ gives $\mathbf{A}\mathbf{v} = \mu^{-1}\mathbf{v}$. So the blocks of $\mathbf{A}^{-1}$ are $\mathbf{J}_{m_i}(1/\lambda_i)$ with the sizes $m_i$ of the blocks of $\mathbf{A}$.

**19.14.** Let $\mathbf{A} = \mathbf{S}\mathbf{J}\mathbf{S}^{-1}$ with $\mathbf{J}$ of size $n$ and diagonal entries $d_1, \dots, d_n$. For a number $\varepsilon \ne 0$ let $\mathbf{J}_\varepsilon = \mathbf{J} + \operatorname{diag}(\varepsilon, 2\varepsilon, \dots, n\varepsilon)$. It is upper triangular with diagonal entries $d_r + r\varepsilon$. Two of them, $d_r + r\varepsilon$ and $d_q + q\varepsilon$ with $r \ne q$, are equal only if $\varepsilon = (d_q - d_r)/(r - q)$, which excludes at most finitely many values of $\varepsilon$ (and not $\varepsilon = 0$ when $d_q = d_r$, since then equality forces $\varepsilon = 0$). For all other small $\varepsilon \ne 0$, $\mathbf{J}_\varepsilon$ has $n$ distinct eigenvalues, so it is diagonalizable (eigenvectors for distinct eigenvalues are independent, Chapter 15), and so is $\mathbf{A}_\varepsilon = \mathbf{S}\mathbf{J}_\varepsilon\mathbf{S}^{-1}$. As $\varepsilon \to 0$ every entry of $\mathbf{A}_\varepsilon$ tends to the corresponding entry of $\mathbf{A}$. (A single block $\mathbf{J}_k(\lambda)$ is the case $\mathbf{S} = \mathbf{I}$.)

This does not make the Jordan form unnecessary. As $\varepsilon \to 0$ the eigenvector matrices of $\mathbf{A}_\varepsilon$ become nearly singular (the eigenvectors approach one another), so diagonalizing a nearby matrix is numerically useless. The exact structure of $\mathbf{A}$, such as the factor $p\lambda^{p-1}$ in its powers, appears in the limit only as a cancellation between huge terms. The structure is also unstable under perturbation, as $\mathbf{J}_6(0)$ showed.

**19.15.** Since $\mathbf{N}^2 = \mathbf{O}$, every column of $\mathbf{N}$ is killed by $\mathbf{N}$, so $\mathcal{C}(\mathbf{N}) \subseteq \mathcal{N}(\mathbf{N})$ and $r \le n - r$, that is, $2r \le n$. If $\mathbf{N}\mathbf{v} = \lambda\mathbf{v}$ with $\mathbf{v} \ne \mathbf{0}$, then $\mathbf{0} = \mathbf{N}^2\mathbf{v} = \lambda^2\mathbf{v}$, so $\lambda = 0$, and all blocks have eigenvalue 0. By Theorem 19.7(b), the number of blocks of size at least $j$ is $\operatorname{nullity}(\mathbf{N}^j) - \operatorname{nullity}(\mathbf{N}^{j-1})$. The nullities are $0$, $n - r$, and $n$ for $j = 0, 1, 2$, and $n$ for every larger $j$. So there are $n - r$ blocks of size at least 1, $n - (n - r) = r$ blocks of size at least 2, and none of size at least 3. Hence there are $r$ blocks $\mathbf{J}_2(0)$ and $(n - r) - r = n - 2r$ blocks $\mathbf{J}_1(0)$. The Jordan form depends only on $n$ and $r$. If two such matrices are similar, they have equal ranks, because similarity preserves rank. If they have equal rank, both are similar to the same Jordan matrix, hence to each other.

## Coding Exercises

**19.C1.** The code builds $\mathbf{A}$ as in Section 19.5 and then tests the block counts, the `SymPy` form, and the two products. The product $(\mathbf{A} - \mathbf{I})^4(\mathbf{A} - 3\mathbf{I})$ vanishes because the largest block for 1 has size 4 and the one for 3 has size 1, so the minimal polynomial is $(t - 1)^4(t - 3)$ (Theorem 19.12(b)). The exponent 3 is too small.

```python
import numpy as np
import sympy as sp

np.set_printoptions(precision=3, suppress=True)


def jordan_block(lam, k):
    return lam * np.eye(k) + np.diag(np.ones(k - 1), 1)


def block_diag(*blocks):
    n = sum(b.shape[0] for b in blocks)
    out = np.zeros((n, n))
    i = 0
    for b in blocks:
        m = b.shape[0]
        out[i:i + m, i:i + m] = b
        i += m
    return out


def block_counts(A, lam, tol=1e-8):
    n = A.shape[0]
    B = A - lam * np.eye(n)
    nul = [0]
    for j in range(1, n + 1):
        Bj = np.linalg.matrix_power(B, j)
        nul.append(n - np.linalg.matrix_rank(Bj, tol=tol))
    ge = [nul[j] - nul[j - 1] for j in range(1, n + 1)] + [0]
    return {j: ge[j - 1] - ge[j] for j in range(1, n + 1)
            if ge[j - 1] - ge[j] > 0}


rng = np.random.default_rng(7)
J = block_diag(jordan_block(1, 4), jordan_block(1, 2),
               jordan_block(3, 1))
L = np.tril(rng.integers(-1, 2, size=(7, 7)), -1) + np.eye(7)
U = np.triu(rng.integers(-1, 2, size=(7, 7)), 1) + np.eye(7)
S = L @ U
A = np.round(S @ J @ np.round(np.linalg.inv(S)))
print("lambda = 1:", block_counts(A, 1.0))
print("lambda = 3:", block_counts(A, 3.0))
M = sp.Matrix(A.astype(int).tolist())
P, Jm = M.jordan_form()
print(np.array(Jm.tolist(), dtype=int))
I = np.eye(7)
mp = np.linalg.matrix_power
print("(A-I)^4 (A-3I) = O:", np.allclose(mp(A - I, 4) @ (A - 3 * I), 0))
print("(A-I)^3 (A-3I) = O:", np.allclose(mp(A - I, 3) @ (A - 3 * I), 0))
```

The output shows `{2: 1, 4: 1}` for $\lambda = 1$ (one block of size 2 and one of size 4) and `{1: 1}` for $\lambda = 3$. `SymPy` returns the same blocks, in a different order (a block of size 4, one of size 2, and the $1 \times 1$ block). The two product checks print `True` and `False`.

**19.C2.** With $\varepsilon = 10^{-14}$ the corner perturbation makes the characteristic polynomial of $\mathbf{J}_k(0)$ equal to $\pm(t^k - \varepsilon)$, whose roots have modulus $\varepsilon^{1/k}$. For $\mathbf{O}$ plus the same corner entry the matrix is nilpotent, with all eigenvalues exactly 0, and the computed moduli are 0.

```python
eps = 1e-14
print(" k  Jordan block   eps^(1/k)     zero matrix")
for k in range(2, 9):
    Jk = np.zeros((k, k)) + np.diag(np.ones(k - 1), 1)
    Jk[k - 1, 0] = eps
    Z = np.zeros((k, k))
    Z[k - 1, 0] = eps
    print(f"{k:2d}  {np.abs(np.linalg.eigvals(Jk)).max():.3e}"
          f"  {eps ** (1 / k):.3e}  "
          f"{np.abs(np.linalg.eigvals(Z)).max():.1e}")
```

The table agrees to many digits between the second and third columns: the moduli are $10^{-7}$ for $k = 2$, about $2.2 \times 10^{-5}$ for $k = 3$, $3.2 \times 10^{-4}$ for $k = 4$, and $1.8 \times 10^{-2}$ for $k = 8$. A perturbation of size $10^{-14}$ in one entry moves the eigenvalues by $\varepsilon^{1/k}$: a factor of $10^7$ for $k = 2$ and about $1.8 \times 10^{12}$ for $k = 8$. For the zero matrix plus a corner entry, the eigenvalues do not move. The difference is that the Jordan block is defective, and the eigenvalue of a defective matrix is an extremely sensitive function of the entries.

**19.C3.** The largest entry of $\mathbf{J}_3(0.95)^p$ is the top right entry $\binom{p}{2}0.95^{p-2}$, whose maximum is at $p = 39$ with value $111.07$, and the two peaks printed agree. The largest entry does not fall below $10^{-3}$ before $p = 200$, so the code extends the range to $p = 400$; it stays below $10^{-3}$ from $p = 352$ on.

```python
import os
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

J3 = np.diag(np.full(3, 0.95)) + np.diag(np.ones(2), 1)
ps = np.arange(401)
mx = np.array([np.abs(np.linalg.matrix_power(J3, p)).max() for p in ps])
top = np.array([p * (p - 1) / 2 * 0.95 ** (p - 2) if p >= 2 else 0.0
                for p in ps])
print("peak of largest entry:", mx.argmax(), round(mx.max(), 3))
print("peak of C(p,2) 0.95^(p-2):", top.argmax(), round(top.max(), 3))
last_big = np.nonzero(mx >= 1e-3)[0].max()
print("stays below 1e-3 from p =", last_big + 1)

fig, ax = plt.subplots(figsize=(5.5, 4))
ax.semilogy(ps, mx)
ax.set_xlabel("power p")
ax.set_ylabel("largest absolute entry")
fig.tight_layout()
fig.savefig(os.path.join(tempfile.gettempdir(), "ex_19_C3.png"), dpi=100)
plt.close(fig)
```

The plot rises from 1 to about 111 and then falls along a nearly straight line on the logarithmic axis, which is the geometric decay $0.95^p$ times a slowly changing polynomial factor. 
