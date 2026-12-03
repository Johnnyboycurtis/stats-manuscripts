# Chapter 19: The Jordan Canonical Form (Optional)

*This chapter handles matrices that cannot be diagonalized. Later chapters avoid depending on it, so it can be skipped.*

Chapter 15 diagonalized every matrix that has enough eigenvectors. Some matrices do not. The simplest example is a shear of the plane, which slides every horizontal line to the right and leaves only one direction alone. For such a matrix no basis produces a diagonal matrix.

The Jordan canonical form says how close one can get. Every square matrix is similar to a block diagonal matrix whose blocks have one eigenvalue on the diagonal and ones just above it. The blocks are determined by the matrix, and a diagonalizable matrix is the case in which every block has size 1. We build the form from generalized eigenvectors, which become eigenvectors after several applications of $\mathbf{A} - \lambda\mathbf{I}$, and use it to explain why the powers of a defective matrix grow like $k\lambda^{k}$ and not like $\lambda^k$.

By the end you will be able to find the Jordan form of a small matrix by counting ranks, build a basis of chains by hand, and say what the form implies about powers. You will also see why this is the one chapter where the exact arithmetic of `SymPy` is essential: the Jordan form is a discontinuous function of the entries, so no floating-point routine can compute it reliably.

> **Chapter at a Glance**
>
> - **Defective matrices (§19.1):** A shear has one eigendirection, so it is not diagonalizable.
> - **Generalized eigenvectors (§19.2):** Chains $\mathbf{w}, \mathbf{B}\mathbf{w}, \mathbf{B}^2\mathbf{w}, \dots$ with $\mathbf{B} = \mathbf{A} - \lambda\mathbf{I}$; a nilpotent matrix has a basis of chains.
> - **Jordan form (§19.3):** Every square matrix is similar to a direct sum of Jordan blocks, which are unique.
> - **Implications (§19.4):** Powers, the minimal polynomial, and the exponential of a block.
> - **Lab (§19.5):** `SymPy`'s `jordan_form`, a rank count, and powers of a defective matrix.

---

## 19.1 When Diagonalization Fails

Chapter 15 showed that an $n \times n$ matrix is diagonalizable exactly when it has $n$ linearly independent eigenvectors. Consider the shear

$$
\mathbf{F} = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}
$$

It sends $(x, y)'$ to $(x + y, y)'$: points on the horizontal axis stay put, and every other point slides right by its height. The characteristic polynomial is $(1 - \lambda)^2$, so $1$ is the only eigenvalue, with algebraic multiplicity 2. The matrix $\mathbf{F} - \mathbf{I} = \begin{bmatrix} 0 & 1 \\ 0 & 0 \end{bmatrix}$ has null space $\operatorname{span}\{\mathbf{e}_1\}$, so the eigenspace is a line and the geometric multiplicity is 1. Figure 19.1 (drawn in Section 19.5) shows the unit circle and its image, an ellipse, and the single eigendirection.

![Figure 19.1. The unit circle (gray) and its image under the shear $\mathbf{F}$ (blue ellipse). The dashed line is the only eigendirection. The orange arrows show the point $(0.6, 0.8)'$ and its image $(1.4, 0.8)'$.](../figures/ch19/fig_19_1_shear.png)

**Definition 19.1 (Defective).** An eigenvalue of $\mathbf{A}$ is *defective* if its geometric multiplicity is smaller than its algebraic multiplicity. A matrix with a defective eigenvalue is called *defective*.

By the diagonalization theorem and the multiplicity bound of Chapter 15, a square matrix is diagonalizable exactly when it has no defective eigenvalue. (The geometric multiplicities count the independent eigenvectors, and the algebraic multiplicities add up to $n$ over the complex numbers.) So the shear is defective. `NumPy` returns two eigenvector columns that are the same line up to rounding:

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)

F = np.array([[1.0, 1.0], [0.0, 1.0]])
lam, V = np.linalg.eig(F)
print("eigenvalues:", lam)
print("eigenvector matrix:")
print(V)
print("det(V):", np.linalg.det(V))
```

The determinant of $\mathbf{V}$ is about $2 \times 10^{-16}$: the eigenvector matrix is singular, and there is no $\mathbf{V}^{-1}$.

The powers of the shear show what is lost. Write $\mathbf{F} = \mathbf{I} + \mathbf{N}$ with $\mathbf{N} = \begin{bmatrix} 0 & 1 \\ 0 & 0 \end{bmatrix}$. Since $\mathbf{N}^2 = \mathbf{O}$ and $\mathbf{I}$ commutes with $\mathbf{N}$, the binomial theorem gives

$$
\mathbf{F}^k = (\mathbf{I} + \mathbf{N})^k = \mathbf{I} + k\mathbf{N} = \begin{bmatrix} 1 & k \\ 0 & 1 \end{bmatrix}
$$

A diagonalizable matrix whose only eigenvalue is 1 equals $\mathbf{V}\mathbf{I}\mathbf{V}^{-1} = \mathbf{I}$, whose powers stay bounded. The shear's powers grow linearly. The factor $k$ is the signature of a defective eigenvalue, and Section 19.4 shows how it appears in general.

We work over the complex numbers, because an eigenvalue exists by the fundamental theorem of algebra (cited in Chapter 15, not proved here). When a real matrix has only real eigenvalues, every vector and matrix below can be taken real.

---

## 19.2 Generalized Eigenvectors and Chains

The shear has a vector that is almost an eigenvector. With $\mathbf{B} = \mathbf{F} - \mathbf{I}$ we get $\mathbf{B}\mathbf{e}_2 = \mathbf{e}_1$, an eigenvector, so $\mathbf{B}^2\mathbf{e}_2 = \mathbf{0}$. Such vectors are the missing basis vectors.

**Definition 19.2 (Generalized eigenvector, chain).** Let $\lambda$ be an eigenvalue of the $n \times n$ matrix $\mathbf{A}$ and put $\mathbf{B} = \mathbf{A} - \lambda\mathbf{I}$. A nonzero vector $\mathbf{w}$ is a *generalized eigenvector* of $\mathbf{A}$ for $\lambda$ if $\mathbf{B}^m\mathbf{w} = \mathbf{0}$ for some $m \ge 1$. The smallest such $m$ is the *height* of $\mathbf{w}$. For a vector of height $m$, the list

$$
\mathbf{w},\ \mathbf{B}\mathbf{w},\ \mathbf{B}^2\mathbf{w},\ \dots,\ \mathbf{B}^{m-1}\mathbf{w}
$$

is a *chain* of length $m$ for $\lambda$, with *top* $\mathbf{w}$ and *bottom* $\mathbf{B}^{m-1}\mathbf{w}$. The *generalized eigenspace* $\mathcal{G}_\lambda$ is the null space $\mathcal{N}(\mathbf{B}^n)$.

The bottom of a chain is an eigenvector, and the vectors of height 1 are exactly the eigenvectors. The symbol $\mathcal{G}_\lambda$ is local to this chapter.

**Lemma 19.3 (Action of $\mathbf{A}$ on a chain).** If $\mathbf{w}$ has height $m$ and we set $\mathbf{v}_j = \mathbf{B}^{m-j}\mathbf{w}$ for $j = 1, \dots, m$ (so $\mathbf{v}_1$ is the bottom and $\mathbf{v}_m = \mathbf{w}$ is the top), then

$$
\mathbf{A}\mathbf{v}_1 = \lambda\mathbf{v}_1, \qquad \mathbf{A}\mathbf{v}_j = \lambda\mathbf{v}_j + \mathbf{v}_{j-1} \quad (j = 2, \dots, m)
$$

*Proof.* Since $\mathbf{A} = \mathbf{B} + \lambda\mathbf{I}$, $\mathbf{A}\mathbf{v}_j = \mathbf{B}^{m-j+1}\mathbf{w} + \lambda\mathbf{v}_j = \mathbf{v}_{j-1} + \lambda\mathbf{v}_j$, and $\mathbf{A}\mathbf{v}_1 = \mathbf{B}^m\mathbf{w} + \lambda\mathbf{v}_1 = \lambda\mathbf{v}_1$.

$\square$

So on the span of a chain, in the basis $\mathbf{v}_1, \dots, \mathbf{v}_m$, the matrix of $\mathbf{A}$ has $\lambda$ on the diagonal and 1 just above the diagonal: each column $j \ge 2$ is $\lambda\mathbf{e}_j + \mathbf{e}_{j-1}$. For the shear, the chain $\mathbf{e}_1, \mathbf{e}_2$ gives back $\mathbf{F}$ itself.

A square matrix $\mathbf{N}$ is *nilpotent* if $\mathbf{N}^k = \mathbf{O}$ for some $k$ (here $\mathbf{N}$ is a local name, as in Chapter 8). Nilpotent matrices are the heart of the matter, since $\mathbf{A} - \lambda\mathbf{I}$ is nilpotent on $\mathcal{G}_\lambda$. The next theorem gives a nilpotent matrix a basis made of chains. It is stated for an invariant subspace because the proof passes to a smaller one.

**Theorem 19.4 (Chain basis for a nilpotent matrix).** Let $\mathbf{N}$ be an $n \times n$ matrix and $\mathcal{W}$ a subspace of $\mathbb{C}^n$ with $\mathbf{N}\mathbf{w} \in \mathcal{W}$ for every $\mathbf{w} \in \mathcal{W}$, and with $\mathbf{N}^k\mathbf{w} = \mathbf{0}$ for every $\mathbf{w} \in \mathcal{W}$ for some $k$. Then $\mathcal{W}$ has a basis consisting of the vectors of chains: there are $\mathbf{w}_1, \dots, \mathbf{w}_s \in \mathcal{W}$ and lengths $m_1, \dots, m_s \ge 1$ with $\mathbf{N}^{m_i}\mathbf{w}_i = \mathbf{0}$, such that the vectors $\mathbf{N}^j\mathbf{w}_i$ with $0 \le j < m_i$ and $1 \le i \le s$ form a basis of $\mathcal{W}$.

*Proof.* Induct on $d = \dim(\mathcal{W})$. For $d = 0$ the empty list is a basis. Let $d \ge 1$ and assume the statement for subspaces of smaller dimension.

Let $\mathcal{K} = \mathcal{W} \cap \mathcal{N}(\mathbf{N})$. It is not $\{\mathbf{0}\}$: for a nonzero $\mathbf{w} \in \mathcal{W}$ and the largest $j$ with $\mathbf{N}^j\mathbf{w} \ne \mathbf{0}$, the vector $\mathbf{N}^j\mathbf{w}$ lies in $\mathcal{K}$. Let $\mathcal{W}' = \{\mathbf{N}\mathbf{w} : \mathbf{w} \in \mathcal{W}\}$. Rank-nullity for the map $\mathbf{w} \mapsto \mathbf{N}\mathbf{w}$ on $\mathcal{W}$, whose kernel is $\mathcal{K}$, gives $\dim(\mathcal{W}') = d - \dim(\mathcal{K}) < d$. Also $\mathcal{W}' \subseteq \mathcal{W}$, so $\mathbf{N}\mathcal{W}' \subseteq \mathbf{N}\mathcal{W} = \mathcal{W}'$, and $\mathbf{N}^k = \mathbf{O}$ on it. By the induction hypothesis $\mathcal{W}'$ has a basis $\mathbf{N}^j\mathbf{u}_i$ ($0 \le j < m_i$, $1 \le i \le s$) with $\mathbf{N}^{m_i}\mathbf{u}_i = \mathbf{0}$. Since $\mathbf{u}_i \in \mathcal{W}'$, choose $\mathbf{w}_i \in \mathcal{W}$ with $\mathbf{N}\mathbf{w}_i = \mathbf{u}_i$. The chain generated by $\mathbf{w}_i$ is $\mathbf{w}_i, \mathbf{u}_i, \dots, \mathbf{N}^{m_i-1}\mathbf{u}_i$, which has length $m_i + 1$, and its bottom is $\mathbf{b}_i = \mathbf{N}^{m_i}\mathbf{w}_i = \mathbf{N}^{m_i-1}\mathbf{u}_i$. The vectors $\mathbf{b}_1, \dots, \mathbf{b}_s$ lie in $\mathcal{K}$ and are independent, being members of a basis of $\mathcal{W}'$. Extend them by $\mathbf{z}_1, \dots, \mathbf{z}_t$ to a basis of $\mathcal{K}$; each $\mathbf{z}_l$ is a chain of length 1.

We claim that the vectors $\mathbf{N}^j\mathbf{w}_i$ ($0 \le j \le m_i$) and $\mathbf{z}_l$ form a basis of $\mathcal{W}$. Their number is $\sum_i (m_i + 1) + t = \dim(\mathcal{W}') + s + t = \dim(\mathcal{W}') + \dim(\mathcal{K}) = d$. So it suffices to show independence. Suppose

$$
\sum_{i}\sum_{j=0}^{m_i} c_{ij}\,\mathbf{N}^j\mathbf{w}_i + \sum_l d_l\,\mathbf{z}_l = \mathbf{0}
$$

Apply $\mathbf{N}$. The $\mathbf{z}_l$ and the terms with $j = m_i$ disappear, and $\mathbf{N}^{j+1}\mathbf{w}_i = \mathbf{N}^j\mathbf{u}_i$, so $\sum_i\sum_{j=0}^{m_i-1} c_{ij}\mathbf{N}^j\mathbf{u}_i = \mathbf{0}$. These vectors are a basis of $\mathcal{W}'$, so $c_{ij} = 0$ for all $j < m_i$. What remains is $\sum_i c_{i m_i}\mathbf{b}_i + \sum_l d_l\mathbf{z}_l = \mathbf{0}$, a relation among a basis of $\mathcal{K}$, so every remaining coefficient is zero.

$\square$

For $\mathcal{W} = \mathbb{C}^n$ this says that a nilpotent matrix is similar to one with ones just above the diagonal inside each chain and zeros elsewhere, when each chain is listed from bottom to top.

---

## 19.3 The Jordan Canonical Form

**Definition 19.5 (Jordan block).** The *Jordan block* $\mathbf{J}_k(\lambda)$ is the $k \times k$ matrix with $\lambda$ in every diagonal position, $1$ in every position just above the diagonal, and $0$ elsewhere:

$$
\mathbf{J}_3(\lambda) = \begin{bmatrix} \lambda & 1 & 0 \\ 0 & \lambda & 1 \\ 0 & 0 & \lambda \end{bmatrix}
$$

Thus $\mathbf{J}_k(\lambda) = \lambda\mathbf{I} + \mathbf{N}_k$, where $\mathbf{N}_k$ has ones just above the diagonal and $\mathbf{N}_k^k = \mathbf{O}$. By Lemma 19.3, a chain of length $m$ for $\lambda$ turns $\mathbf{A}$ into $\mathbf{J}_m(\lambda)$ on its span. To assemble chains into a basis we split $\mathbb{C}^n$ by eigenvalue. This is the core-nilpotent decomposition of Section 8.5 applied to $\mathbf{A} - \lambda\mathbf{I}$, reproved here so the chapter stands alone.

**Lemma 19.6 (Splitting off an eigenvalue).** Let $\lambda$ be an eigenvalue of the $n \times n$ matrix $\mathbf{A}$ and $\mathbf{B} = \mathbf{A} - \lambda\mathbf{I}$. Put $\mathcal{K} = \mathcal{N}(\mathbf{B}^n) = \mathcal{G}_\lambda$ and $\mathcal{R} = \mathcal{C}(\mathbf{B}^n)$. Then $\mathcal{K}$ and $\mathcal{R}$ are invariant under $\mathbf{A}$ and $\mathbf{B}$, $\mathbb{C}^n = \mathcal{K} \oplus \mathcal{R}$, and $\mathbf{B}^n = \mathbf{O}$ on $\mathcal{K}$. Also $\mathcal{K} \ne \{\mathbf{0}\}$.

*Proof.* If $\mathbf{B}^n\mathbf{x} = \mathbf{0}$, then $\mathbf{B}^n(\mathbf{B}\mathbf{x}) = \mathbf{B}(\mathbf{B}^n\mathbf{x}) = \mathbf{0}$, so $\mathcal{K}$ is $\mathbf{B}$-invariant; and $\mathbf{B}(\mathbf{B}^n\mathbf{y}) = \mathbf{B}^n(\mathbf{B}\mathbf{y})$ shows the same for $\mathcal{R}$. Invariance under $\mathbf{A}$ follows from $\mathbf{A} = \mathbf{B} + \lambda\mathbf{I}$. By definition $\mathbf{B}^n = \mathbf{O}$ on $\mathcal{K}$, and $\mathcal{K}$ contains an eigenvector for $\lambda$.

The null spaces $\mathcal{N}(\mathbf{B}^j)$ increase with $j$. If $\mathcal{N}(\mathbf{B}^j) = \mathcal{N}(\mathbf{B}^{j+1})$, then $\mathcal{N}(\mathbf{B}^{j+1}) = \mathcal{N}(\mathbf{B}^{j+2})$: if $\mathbf{B}^{j+2}\mathbf{x} = \mathbf{0}$, then $\mathbf{B}\mathbf{x} \in \mathcal{N}(\mathbf{B}^{j+1}) = \mathcal{N}(\mathbf{B}^j)$, so $\mathbf{B}^{j+1}\mathbf{x} = \mathbf{0}$. A strictly increasing chain of subspaces of $\mathbb{C}^n$ has at most $n$ steps, so $\mathcal{N}(\mathbf{B}^n) = \mathcal{N}(\mathbf{B}^{2n})$. Now let $\mathbf{x} \in \mathcal{K} \cap \mathcal{R}$, say $\mathbf{x} = \mathbf{B}^n\mathbf{y}$. Then $\mathbf{B}^{2n}\mathbf{y} = \mathbf{B}^n\mathbf{x} = \mathbf{0}$, so $\mathbf{y} \in \mathcal{N}(\mathbf{B}^{2n}) = \mathcal{N}(\mathbf{B}^n)$ and $\mathbf{x} = \mathbf{0}$. With $\dim(\mathcal{K}) + \dim(\mathcal{R}) = n$ by rank-nullity, we get $\mathbb{C}^n = \mathcal{K} \oplus \mathcal{R}$.

$\square$

**Theorem 19.7 (Jordan canonical form).** Let $\mathbf{A}$ be a square complex matrix.

(a) There is an invertible $\mathbf{S}$ with $\mathbf{S}^{-1}\mathbf{A}\mathbf{S} = \mathbf{J}$, where $\mathbf{J}$ is block diagonal with Jordan blocks $\mathbf{J}_{m_1}(\lambda_1), \dots, \mathbf{J}_{m_s}(\lambda_s)$ on the diagonal (the $\lambda_i$ need not be distinct).

(b) The blocks are unique up to order: for each eigenvalue $\lambda$ and each $j \ge 1$, the number of blocks $\mathbf{J}_k(\lambda)$ with $k \ge j$ equals $\operatorname{nullity}((\mathbf{A} - \lambda\mathbf{I})^j) - \operatorname{nullity}((\mathbf{A} - \lambda\mathbf{I})^{j-1})$.

(c) The algebraic multiplicity of $\lambda$ is the sum of the sizes of its blocks, the geometric multiplicity is the number of its blocks, and $\mathbf{A}$ is diagonalizable if and only if every block has size 1.

*Proof.* (a) Induct on $n$; the case $n = 1$ is $\mathbf{J}_1(\lambda)$. Let $n \ge 2$. The characteristic polynomial has a root $\lambda$, which is an eigenvalue. Split $\mathbb{C}^n = \mathcal{K} \oplus \mathcal{R}$ by Lemma 19.6. Apply Theorem 19.4 to $\mathbf{B} = \mathbf{A} - \lambda\mathbf{I}$ on $\mathcal{W} = \mathcal{K}$: we get chains for $\lambda$ whose vectors form a basis of $\mathcal{K}$. By Lemma 19.3, in this basis $\mathbf{A}$ acts on $\mathcal{K}$ as a block diagonal matrix of blocks $\mathbf{J}_{m}(\lambda)$, one per chain.

If $\mathcal{R} = \{\mathbf{0}\}$ we are done. Otherwise $\dim(\mathcal{R}) < n$, because $\mathcal{K} \ne \{\mathbf{0}\}$. Let $\mathbf{S}_1$ be a matrix whose columns are a basis of $\mathcal{R}$. By invariance, $\mathbf{A}\mathbf{S}_1 = \mathbf{S}_1\mathbf{A}_1$ for a square matrix $\mathbf{A}_1$ of size $\dim(\mathcal{R}) < n$. By the induction hypothesis $\mathbf{A}_1 = \mathbf{T}\mathbf{J}_1\mathbf{T}^{-1}$ with $\mathbf{J}_1$ in Jordan form, so $\mathbf{A}(\mathbf{S}_1\mathbf{T}) = (\mathbf{S}_1\mathbf{T})\mathbf{J}_1$: the columns of $\mathbf{S}_1\mathbf{T}$ form a basis of $\mathcal{R}$ in which $\mathbf{A}$ is in Jordan form. Putting the two bases of $\mathcal{K}$ and $\mathcal{R}$ side by side gives a basis of $\mathbb{C}^n$ in which $\mathbf{A}$ is block diagonal with Jordan blocks.

(b) Similar matrices have similar powers, hence equal nullities, so we may compute with $\mathbf{J}$, where $\mathbf{J} - \lambda\mathbf{I}$ is block diagonal. A block $\mathbf{J}_k(\mu) - \lambda\mathbf{I}$ with $\mu \ne \lambda$ is upper triangular with nonzero diagonal, so its powers are invertible. A block $\mathbf{J}_k(\lambda) - \lambda\mathbf{I} = \mathbf{N}_k$ has $\mathbf{N}_k^j\mathbf{e}_i = \mathbf{e}_{i-j}$ (zero if $i \le j$), so its null space is $\operatorname{span}\{\mathbf{e}_1, \dots, \mathbf{e}_{\min(j,k)}\}$ and its nullity is $\min(j, k)$. Hence $\operatorname{nullity}((\mathbf{A} - \lambda\mathbf{I})^j) = \sum \min(j, k_i)$ over the blocks of $\lambda$, and the difference between $j$ and $j - 1$ counts the blocks with $k_i \ge j$. These counts determine how many blocks of each size occur.

(c) Similar matrices have the same characteristic polynomial, since $\det(\mathbf{S}^{-1}(\mathbf{A} - t\mathbf{I})\mathbf{S}) = \det(\mathbf{A} - t\mathbf{I})$. For $\mathbf{J}$ it is $\prod_i (\lambda_i - t)^{m_i}$, so the multiplicity of $\lambda$ as a root is the sum of the sizes of its blocks. Taking $j = 1$ in (b), the geometric multiplicity $\operatorname{nullity}(\mathbf{A} - \lambda\mathbf{I})$ is the number of blocks for $\lambda$. The matrix is diagonalizable exactly when the two multiplicities agree for every eigenvalue, which happens when each block has size 1.

$\square$

Part (b) turns the existence result into a computation: the block sizes for $\lambda$ can be read from the ranks of $\mathbf{A} - \lambda\mathbf{I}$, $(\mathbf{A} - \lambda\mathbf{I})^2$, and so on. The columns of $\mathbf{S}$ are chains, each listed from bottom to top.

**Example 19.8 (A $3 \times 3$ matrix, by hand).** Let

$$
\mathbf{A} = \begin{bmatrix} 3 & 0 & -1 \\ 2 & 2 & -2 \\ 1 & 0 & 1 \end{bmatrix}, \qquad
\mathbf{B} = \mathbf{A} - 2\mathbf{I} = \begin{bmatrix} 1 & 0 & -1 \\ 2 & 0 & -2 \\ 1 & 0 & -1 \end{bmatrix}
$$

Here $\mathbf{B} = \mathbf{u}\mathbf{v}'$ with $\mathbf{u} = (1, 2, 1)'$ and $\mathbf{v} = (1, 0, -1)'$, so its rank is 1, and $\mathbf{B}^2 = \mathbf{u}(\mathbf{v}'\mathbf{u})\mathbf{v}' = \mathbf{O}$ because $\mathbf{v}'\mathbf{u} = 0$. So 2 is the only eigenvalue, with algebraic multiplicity 3. The nullities of $\mathbf{B}^0 = \mathbf{I}, \mathbf{B}, \mathbf{B}^2$ are $0, 2, 3$, so by Theorem 19.7(b) the numbers of blocks of size at least 1, 2, 3 are $2, 1, 0$: one block of size 2 and one of size 1, written as the block-diagonal *direct sum* $\mathbf{J} = \mathbf{J}_2(2) \oplus \mathbf{J}_1(2) = \operatorname{diag}(\mathbf{J}_2(2), \mathbf{J}_1(2))$.

For the basis, choose a vector in $\mathcal{N}(\mathbf{B}^2) \setminus \mathcal{N}(\mathbf{B})$: here $\mathbf{w} = \mathbf{e}_1$ works because $\mathbf{B}\mathbf{w} = \mathbf{u} \ne \mathbf{0}$ and $\mathbf{B}^2\mathbf{w} = \mathbf{0}$ (so $\mathbf{w}$ has height 2). The eigenspace $\mathcal{N}(\mathbf{B}) = \{\mathbf{x} : x_1 = x_3\}$ has dimension 2, so we add an eigenvector independent of $\mathbf{u}$: $\mathbf{z} = \mathbf{e}_2$. (A multiple of $\mathbf{u}$ would repeat a direction; this is the extension step in the proof of Theorem 19.4.) With $\mathbf{S} = [\mathbf{B}\mathbf{w} \;\; \mathbf{w} \;\; \mathbf{z}]$,

$$
\mathbf{S} = \begin{bmatrix} 1 & 1 & 0 \\ 2 & 0 & 1 \\ 1 & 0 & 0 \end{bmatrix}, \qquad
\mathbf{A}\mathbf{S} = [\,2\mathbf{u} \;\;\; 2\mathbf{e}_1 + \mathbf{u} \;\;\; 2\mathbf{e}_2\,] = \mathbf{S}\begin{bmatrix} 2 & 1 & 0 \\ 0 & 2 & 0 \\ 0 & 0 & 2 \end{bmatrix}
$$

using $\mathbf{A}\mathbf{u} = 2\mathbf{u} + \mathbf{B}\mathbf{u} = 2\mathbf{u}$ and $\mathbf{B}\mathbf{e}_2 = \mathbf{0}$. The code checks this.

```python
def jordan_block(lam, k):
    return lam * np.eye(k) + np.diag(np.ones(k - 1), 1)

A = np.array([[3.0, 0, -1], [2, 2, -2], [1, 0, 1]])
B = A - 2 * np.eye(3)
S3 = np.array([[1.0, 1, 0], [2, 0, 1], [1, 0, 0]])
print("B^2 = O:", np.allclose(B @ B, 0))
print("ranks of B^0..B^3:",
      [np.linalg.matrix_rank(np.linalg.matrix_power(B, j))
       for j in range(4)])
print(np.linalg.solve(S3, A @ S3))
print("det S:", np.linalg.det(S3))
```

In summary: find the eigenvalues, get the block sizes for each from the ranks of the powers of $\mathbf{A} - \lambda\mathbf{I}$, and build the chains, extending by eigenvectors that keep the list independent.

---

## 19.4 Implications: Powers, the Minimal Polynomial, and the Matrix Exponential

### 19.4.1 Powers

If $\mathbf{A} = \mathbf{S}\mathbf{J}\mathbf{S}^{-1}$ then $\mathbf{A}^p = \mathbf{S}\mathbf{J}^p\mathbf{S}^{-1}$, and $\mathbf{J}^p$ is block diagonal with blocks $\mathbf{J}_k(\lambda)^p$. Since $\lambda\mathbf{I}$ commutes with $\mathbf{N}_k$, the binomial theorem applies to $\lambda\mathbf{I} + \mathbf{N}_k$, and $\mathbf{N}_k^j$ has ones on the $j$th diagonal above the main one (and is $\mathbf{O}$ for $j \ge k$).

**Theorem 19.9 (Powers).** (a) For $p \ge 0$,

$$
\mathbf{J}_k(\lambda)^p = \sum_{j=0}^{k-1}\binom{p}{j}\lambda^{p-j}\mathbf{N}_k^j
$$

so the entry $j$ places above the diagonal is $\binom{p}{j}\lambda^{p-j}$ (0 when $j > p$). For $k = 2$, $\begin{bmatrix} \lambda & 1 \\ 0 & \lambda \end{bmatrix}^p = \begin{bmatrix} \lambda^p & p\lambda^{p-1} \\ 0 & \lambda^p \end{bmatrix}$.

(b) $\mathbf{A}^p \to \mathbf{O}$ as $p \to \infty$ if and only if every eigenvalue of $\mathbf{A}$ has modulus less than 1.

*Proof.* (a) is the binomial theorem, with $\mathbf{N}_k^j = \mathbf{O}$ for $j \ge k$. (b) We have $\mathbf{A}^p \to \mathbf{O}$ if and only if $\mathbf{J}^p = \mathbf{S}^{-1}\mathbf{A}^p\mathbf{S} \to \mathbf{O}$, which happens if and only if every block power tends to $\mathbf{O}$. The diagonal entries $\lambda^p$ tend to 0 only if $\lvert\lambda\rvert < 1$. Conversely, if $\lvert\lambda\rvert < 1$ then each entry satisfies $\bigl\lvert\binom{p}{j}\lambda^{p-j}\bigr\rvert \le p^j\lvert\lambda\rvert^{p-j}$, which tends to 0 because $p^j r^p \to 0$ for any fixed $j$ and $0 \le r < 1$ (a fact from calculus).

$\square$

A defective eigenvalue with $\lvert\lambda\rvert < 1$ still sends the powers to zero, but only after the entry $p\lambda^{p-1}$ has risen to a peak: for $\lambda = 0.9$ and $k = 2$ the peak is $3.87$, at $p = 9$ and $p = 10$ (Section 19.5). If $\lvert\lambda\rvert = 1$ and a block has size at least 2, the entry $p\lambda^{p-1}$ has modulus $p$ and the powers are unbounded, whereas a diagonalizable matrix has bounded powers whenever all $\lvert\lambda_i\rvert \le 1$. (Chapter 21 proves the spectral-radius convergence result via the Schur form so this chapter remains optional, though the Jordan form gives the exact $p^{k-1}$ transient factor.)

**Example 19.10 (A repeated root in a recursion).** The recursion $x_t = 1.8\,x_{t-1} - 0.81\,x_{t-2}$ is the deterministic part of a second-order autoregression (noise left out). Write $(x_t, x_{t-1})' = \mathbf{C}(x_{t-1}, x_{t-2})'$ with $\mathbf{C} = \begin{bmatrix} 1.8 & -0.81 \\ 1 & 0 \end{bmatrix}$. Its characteristic polynomial is $\lambda^2 - 1.8\lambda + 0.81 = (\lambda - 0.9)^2$, and $\mathbf{C} - 0.9\mathbf{I} = \begin{bmatrix} 0.9 & -0.81 \\ 1 & -0.9 \end{bmatrix}$ has rank 1, so $\mathbf{C}$ is defective. By Cayley-Hamilton $(\mathbf{C} - 0.9\mathbf{I})^2 = \mathbf{O}$, so $\mathbf{C}^p = 0.9^p\mathbf{I} + p\,0.9^{p-1}(\mathbf{C} - 0.9\mathbf{I})$, as in Theorem 19.9, and $x_t = (a + bt)\,0.9^t$ for constants $a$, $b$. With $x_0 = 1$ and $x_1 = 2$ we get $a = 1$ and $0.9(1 + b) = 2$, so $b = 11/9$. Check: $x_2 = 1.8 \cdot 2 - 0.81 = 2.79$, and $(1 + \tfrac{22}{9})\,0.81 = 2.79$. The response grows for several steps before the decay takes over: the largest value is $x_9 \approx 4.649$, more than four times $x_0$. The code confirms this.

```python
from math import comb

p = 7
J3 = jordan_block(0.9, 3)
P = sum(comb(p, j) * 0.9 ** (p - j) * np.diag(np.ones(3 - j), j)
        for j in range(3))
print("binomial formula:", np.allclose(np.linalg.matrix_power(J3, p), P))

C = np.array([[1.8, -0.81], [1.0, 0.0]])
print("rank(C - 0.9 I):", np.linalg.matrix_rank(C - 0.9 * np.eye(2)))
x = [1.0, 2.0]
for t in range(2, 31):
    x.append(1.8 * x[-1] - 0.81 * x[-2])
x = np.array(x)
tt = np.arange(31)
print("closed form:", np.allclose(x, (1 + 11 * tt / 9) * 0.9 ** tt))
print("peak at t =", x.argmax(), "value", x.max())
```

### 19.4.2 The Minimal Polynomial

For a polynomial $q(t) = c_0 + c_1t + \dots + c_dt^d$, the matrix $q(\mathbf{A}) = c_0\mathbf{I} + c_1\mathbf{A} + \dots + c_d\mathbf{A}^d$ is defined as in Chapter 15, and we write $p_{\mathbf{A}}(t) = \det(\mathbf{A} - t\mathbf{I})$. By Cayley-Hamilton, $p_{\mathbf{A}}(\mathbf{A}) = \mathbf{O}$, but a polynomial of smaller degree may also annihilate $\mathbf{A}$.

**Definition 19.11 (Minimal polynomial).** The *minimal polynomial* $m_{\mathbf{A}}(t)$ of a square matrix $\mathbf{A}$ is the monic polynomial (leading coefficient 1) of least degree with $m_{\mathbf{A}}(\mathbf{A}) = \mathbf{O}$.

It exists by Cayley-Hamilton and is unique, since two such polynomials differ by one of smaller degree that annihilates $\mathbf{A}$. The symbol $m_{\mathbf{A}}$ is local to this chapter.

**Theorem 19.12 (The minimal polynomial and the Jordan form).** Let $\lambda_1, \dots, \lambda_r$ be the distinct eigenvalues of $\mathbf{A}$, and let $k_i$ be the size of the largest Jordan block for $\lambda_i$.

(a) A polynomial $q$ satisfies $q(\mathbf{A}) = \mathbf{O}$ if and only if $m_{\mathbf{A}}$ divides $q$.

(b) $m_{\mathbf{A}}(t) = (t - \lambda_1)^{k_1}\cdots(t - \lambda_r)^{k_r}$.

(c) $\mathbf{A}$ is diagonalizable if and only if $m_{\mathbf{A}}$ has no repeated roots.

*Proof.* (a) If $q = s\,m_{\mathbf{A}}$ then $q(\mathbf{A}) = s(\mathbf{A})m_{\mathbf{A}}(\mathbf{A}) = \mathbf{O}$. Conversely, write $q = s\,m_{\mathbf{A}} + \rho$ with $\deg\rho < \deg m_{\mathbf{A}}$. Then $\rho(\mathbf{A}) = q(\mathbf{A}) - s(\mathbf{A})m_{\mathbf{A}}(\mathbf{A}) = \mathbf{O}$, and minimality forces $\rho = 0$.

(b) Since $q(\mathbf{S}^{-1}\mathbf{A}\mathbf{S}) = \mathbf{S}^{-1}q(\mathbf{A})\mathbf{S}$ (Chapter 15), $q(\mathbf{A}) = \mathbf{O}$ if and only if $q(\mathbf{J}) = \mathbf{O}$, and that holds if and only if $q$ annihilates every block. Take a block $\mathbf{J}_k(\lambda)$. Expanding $q$ around $\lambda$ (Taylor's formula for a polynomial) gives $q(t) = \sum_j c_j(t - \lambda)^j$ with $c_j = q^{(j)}(\lambda)/j!$, and substituting $\mathbf{J}_k(\lambda)$ for $t$ gives $q(\mathbf{J}_k(\lambda)) = \sum_j c_j\mathbf{N}_k^j$. The matrices $\mathbf{N}_k^0, \dots, \mathbf{N}_k^{k-1}$ have ones on different diagonals, so they are independent, and $\mathbf{N}_k^j = \mathbf{O}$ for $j \ge k$. So $q(\mathbf{J}_k(\lambda)) = \mathbf{O}$ if and only if $c_0 = \dots = c_{k-1} = 0$, that is, if and only if $(t - \lambda)^k$ divides $q$. Hence $q(\mathbf{A}) = \mathbf{O}$ if and only if $(t - \lambda_i)^{k_i}$ divides $q$ for every $i$. The factors $t - \lambda_i$ are distinct linear factors, so this holds if and only if the product $\prod_i (t - \lambda_i)^{k_i}$ divides $q$. The monic polynomial of least degree with this property is the product itself.

(c) $\mathbf{A}$ is diagonalizable if and only if all blocks have size 1 (Theorem 19.7(c)), that is, all $k_i = 1$, which is the statement that the roots of $m_{\mathbf{A}}$ are simple.

$\square$

Since $k_i$ is at most the algebraic multiplicity of $\lambda_i$, $m_{\mathbf{A}}$ divides $p_{\mathbf{A}}$, a second proof of Cayley-Hamilton. For the matrix of Example 19.8, $p_{\mathbf{A}}(t) = (2 - t)^3$ and $m_{\mathbf{A}}(t) = (t - 2)^2$; for the matrix $\mathbf{C}$ of Example 19.10, $m_{\mathbf{C}}(t) = (t - 0.9)^2$. Part (c) is a convenient test: a projector satisfies $\mathbf{P}^2 = \mathbf{P}$, is annihilated by $t(t - 1)$, and so is diagonalizable (Exercise 19.8).

### 19.4.3 The Matrix Exponential of a Block

For a square matrix $\mathbf{M}$, the matrix exponential is defined by the same series as the exponential of a number,

$$
e^{\mathbf{M}} = \sum_{p=0}^{\infty}\frac{\mathbf{M}^p}{p!}
$$

The series converges for every square matrix (a standard fact, used without proof), and $e^{\mathbf{S}\mathbf{J}\mathbf{S}^{-1}} = \mathbf{S}e^{\mathbf{J}}\mathbf{S}^{-1}$ because each power is conjugated. For a block the series can be summed exactly.

**Theorem 19.13 (Exponential of a Jordan block).** For a real number $t$,

$$
e^{t\mathbf{J}_k(\lambda)} = e^{\lambda t}\sum_{j=0}^{k-1}\frac{t^j}{j!}\,\mathbf{N}_k^j
$$

so the entry $j$ places above the diagonal is $e^{\lambda t}t^j/j!$. For $k = 2$ this is $e^{\lambda t}\begin{bmatrix} 1 & t \\ 0 & 1 \end{bmatrix}$.

*Proof.* By Theorem 19.9(a), $(t\mathbf{J}_k(\lambda))^p = t^p\sum_{j}\binom{p}{j}\lambda^{p-j}\mathbf{N}_k^j$. Summing over $p$ with weights $1/p!$ and collecting the coefficient of $\mathbf{N}_k^j$, which involves finitely many $j$,

$$
\sum_{p \ge j}\frac{t^p}{p!}\binom{p}{j}\lambda^{p-j} = \frac{t^j}{j!}\sum_{p \ge j}\frac{(\lambda t)^{p-j}}{(p-j)!} = \frac{t^j}{j!}\,e^{\lambda t}
$$

because $\binom{p}{j}/p! = 1/(j!\,(p-j)!)$.

$\square$

The function $\mathbf{x}(t) = e^{t\mathbf{A}}\mathbf{x}(0)$ solves $d\mathbf{x}/dt = \mathbf{A}\mathbf{x}$ (a standard fact), so a defective eigenvalue brings terms $t^je^{\lambda t}$, the counterpart of $p^j\lambda^p$.

---

## 19.5 Python Lab: Jordan Forms With SymPy, and Powers of a Defective Matrix

The Jordan form is the one place in this book where `SymPy` is essential, because the Jordan structure depends on exact ranks and ranks jump under the smallest perturbation. The matrix $\mathbf{J}_6(0)$ has the single eigenvalue 0. Changing one corner entry by $10^{-12}$ turns the characteristic polynomial into $t^6 = 10^{-12}$ up to sign, so the eigenvalues move to the sixth roots of $10^{-12}$, of modulus $10^{-2}$, ten billion times the change. Rounding errors in a floating-point routine are of this size, so it cannot tell a Jordan block from a nearby diagonalizable matrix. `SymPy` works in exact rational arithmetic and decides ranks exactly. We use only its `Matrix.jordan_form`.

```python
import sympy as sp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

Jp = jordan_block(0.0, 6)
Jp[5, 0] = 1e-12
print("moduli of eigenvalues:", np.abs(np.linalg.eigvals(Jp)))
```

All six moduli print as $0.01$. For a test matrix we hide a known Jordan form behind an integer similarity. With seed 19, $\mathbf{S}$ is a product of a unit lower and a unit upper triangular matrix with entries in $\{-1, 0, 1\}$ (so $\mathbf{S}^{-1}$ has integer entries), and $\mathbf{A} = \mathbf{S}\mathbf{J}\mathbf{S}^{-1}$ with $\mathbf{J} = \mathbf{J}_3(2) \oplus \mathbf{J}_1(2) \oplus \mathbf{J}_2(-1)$.

```python
def block_diag(*blocks):
    n = sum(b.shape[0] for b in blocks)
    out = np.zeros((n, n))
    i = 0
    for b in blocks:
        m = b.shape[0]
        out[i:i + m, i:i + m] = b
        i += m
    return out

rng = np.random.default_rng(19)
Jtrue = block_diag(jordan_block(2, 3), jordan_block(2, 1),
                   jordan_block(-1, 2))
L = np.tril(rng.integers(-1, 2, size=(6, 6)), -1) + np.eye(6)
U = np.triu(rng.integers(-1, 2, size=(6, 6)), 1) + np.eye(6)
S6 = L @ U
A6 = np.round(S6 @ Jtrue @ np.round(np.linalg.inv(S6)))
print(A6)
```

First the from-scratch method of Theorem 19.7(b): ranks of the powers of $\mathbf{A} - \lambda\mathbf{I}$, converted to block counts. The eigenvalues are passed in by hand, since `NumPy` cannot find a repeated eigenvalue exactly. Then we compare with `SymPy`.

```python
def block_counts(A, lam, tol=1e-8):
    """Return {block size: number of blocks} for eigenvalue lam."""
    n = A.shape[0]
    B = A - lam * np.eye(n)
    nul = [0]
    for j in range(1, n + 1):
        Bj = np.linalg.matrix_power(B, j)
        nul.append(n - np.linalg.matrix_rank(Bj, tol=tol))
    ge = [nul[j] - nul[j - 1] for j in range(1, n + 1)] + [0]
    return {j: ge[j - 1] - ge[j] for j in range(1, n + 1)
            if ge[j - 1] - ge[j] > 0}

for lam in (2.0, -1.0, 5.0):
    print("lambda =", lam, block_counts(A6, lam))

M = sp.Matrix(A6.astype(int).tolist())
Pm, Jm = M.jordan_form()
print(np.array(Jm.tolist(), dtype=int))
print("P J P^-1 = A:", Pm * Jm * Pm.inv() == M)
```

The rank count finds blocks of sizes 1 and 3 for $\lambda = 2$, one block of size 2 for $\lambda = -1$, and none for $\lambda = 5$. `SymPy` returns the same blocks (with the $-1$ block first), and its $\mathbf{P}$ satisfies $\mathbf{P}\mathbf{J}\mathbf{P}^{-1} = \mathbf{A}$ exactly.


Now the powers. The largest absolute entry of $\mathbf{J}_k(0.9)^p$ for $k = 1, 2, 3$ shows the effect of block size, and summing the exponential series to 60 terms checks Theorem 19.13.

```python
from math import factorial

ps = np.arange(81)
curves = {}
for k in (1, 2, 3):
    Jk = jordan_block(0.9, k)
    curves[k] = [np.abs(np.linalg.matrix_power(Jk, p)).max()
                 for p in ps]
    print("k =", k, "peak at p =", int(np.argmax(curves[k])),
          "value", round(max(curves[k]), 3))

t = 2.0
M3 = t * jordan_block(-0.5, 3)
series = sum(np.linalg.matrix_power(M3, p) / float(factorial(p))
             for p in range(60))
N3 = np.diag(np.ones(2), 1)
closed = np.exp(-0.5 * t) * (np.eye(3) + t * N3
                             + t ** 2 / 2 * N3 @ N3)
print("series matches Theorem 19.13:", np.allclose(series, closed))
```

The peaks are $1$ at $p = 0$ for $k = 1$ (no hump, since $\mathbf{J}_1(0.9)^p = 0.9^p$), $3.874$ at $p = 9$ for $k = 2$, and $28.518$ at $p = 20$ for $k = 3$. The larger the block, the higher and later the hump, although all three sequences tend to zero. The series check prints `True`. Finally, the code for Figure 19.1.

```python
import os

os.makedirs("figures/ch19", exist_ok=True)

th = np.linspace(0, 2 * np.pi, 400)
circle = np.vstack([np.cos(th), np.sin(th)])
image = F @ circle
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.plot(circle[0], circle[1], color="gray", label="unit circle")
ax.plot(image[0], image[1], color="#1f77b4", label="image under F")
ax.axhline(0, color="black", linestyle="--", linewidth=1,
           label="eigendirection")
pt = np.array([0.6, 0.8])
ax.annotate("", xy=pt, xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color="#ff7f0e"))
ax.annotate("", xy=F @ pt, xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color="#ff7f0e"))
ax.set_aspect("equal")
ax.set_xlabel("first coordinate")
ax.set_ylabel("second coordinate")
ax.legend(loc="lower right", fontsize=9)
fig.tight_layout()
fig.savefig("figures/ch19/fig_19_1_shear.png", dpi=150,
            bbox_inches="tight")
plt.close(fig)
```

---

## Exercises

### Math Exercises

#### Warm-Up

**19.1.** Let $\mathbf{A} = \begin{bmatrix} 3 & 1 \\ -1 & 1 \end{bmatrix}$. Show that 2 is its only eigenvalue and that $\mathbf{A}$ is defective. Find an invertible $\mathbf{S}$ with $\mathbf{S}^{-1}\mathbf{A}\mathbf{S} = \mathbf{J}_2(2)$ by building a chain.

**19.2.** Compute $\mathbf{J}_3(2)^4$ using Theorem 19.9(a), and check one entry by squaring $\mathbf{J}_3(2)^2$.

**19.3.** List every Jordan form (up to block order) of a $4 \times 4$ matrix whose only eigenvalue is 3, with the geometric multiplicity and minimal polynomial of each.

**19.4.** For $\mathbf{N} = \begin{bmatrix} 0 & 2 & 1 \\ 0 & 0 & 3 \\ 0 & 0 & 0 \end{bmatrix}$, compute $\mathbf{N}^2$ and $\mathbf{N}^3$, find a chain of length 3, and give $\mathbf{S}$ with $\mathbf{S}^{-1}\mathbf{N}\mathbf{S} = \mathbf{J}_3(0)$.

**19.5.** True or false, with a reason. (a) A matrix with $n$ distinct eigenvalues has Jordan form $\operatorname{diag}(\lambda_1, \dots, \lambda_n)$. (b) Similar matrices have the same Jordan blocks. (c) Two $4 \times 4$ matrices with the same characteristic polynomial and the same minimal polynomial are similar.

#### Core

**19.6.** Prove that if $\mathbf{N}$ is an $n \times n$ nilpotent matrix, then $\mathbf{N}^n = \mathbf{O}$. (Use Theorem 19.4.)

**19.7.** A $7 \times 7$ nilpotent matrix $\mathbf{N}$ has $\operatorname{nullity}(\mathbf{N}^j) = 3, 5, 6, 7$ for $j = 1, 2, 3, 4$. Find its Jordan form and its minimal polynomial.

**19.8.** Show that a matrix with $\mathbf{P}^2 = \mathbf{P}$ is diagonalizable, using Theorem 19.12. Do the same for a matrix with $\mathbf{R}^2 = \mathbf{I}$.

**19.9.** For $\mathbf{A}$ of Exercise 19.1, find a formula for $\mathbf{A}^k$ and check it for $k = 2$.

**19.10.** The recursion $x_t = 1.6x_{t-1} - 0.64x_{t-2}$ has $x_0 = 1$, $x_1 = 2$. Write its *companion matrix* $\mathbf{C} = \begin{bmatrix} 1.6 & -0.64 \\ 1 & 0 \end{bmatrix}$ mapping $(x_{t-1}, x_{t-2})'$ to $(x_t, x_{t-1})'$, show it is defective, find $x_t = (a + bt)\rho^t$, and find the $t$ at which $x_t$ is largest.

**19.11.** For $\mathbf{A}$ of Exercise 19.1, find $e^{t\mathbf{A}}$, and check that its derivative at $t = 0$ is $\mathbf{A}$.

#### Stretch

**19.12.** Let $\mathbf{P}$ be the $k \times k$ matrix with ones in positions $(i, k + 1 - i)$ and zeros elsewhere. Show $\mathbf{P}^{-1} = \mathbf{P}$ and $\mathbf{P}\mathbf{J}_k(\lambda)'\mathbf{P} = \mathbf{J}_k(\lambda)$, and conclude that every square matrix is similar to its transpose.

**19.13.** Let $\mathbf{A}$ be invertible. Show that the blocks of $\mathbf{A}^{-1}$ have eigenvalues $1/\lambda_i$ and the same sizes as the blocks of $\mathbf{A}$. (Use Theorem 19.7(b) and $\mathbf{A}^{-1} - \mu\mathbf{I} = -\mu\mathbf{A}^{-1}(\mathbf{A} - \mu^{-1}\mathbf{I})$.)

**19.14.** Show that every $\mathbf{J}_k(\lambda)$ is a limit of diagonalizable matrices, and deduce that every square complex matrix is. Why does this not make the Jordan form unnecessary? (See $\mathbf{J}_6(0)$ in Section 19.5.)

**19.15.** Let $\mathbf{N}$ be $n \times n$ with $\mathbf{N}^2 = \mathbf{O}$ and $\operatorname{rank}(\mathbf{N}) = r$. Show that $2r \le n$, that the Jordan form of $\mathbf{N}$ has $r$ blocks $\mathbf{J}_2(0)$ and $n - 2r$ blocks $\mathbf{J}_1(0)$, and that two such matrices are similar if and only if their ranks agree.

### Coding Exercises

**19.C1.** With seed 7, build a $7 \times 7$ integer matrix $\mathbf{A} = \mathbf{S}\mathbf{J}\mathbf{S}^{-1}$ with $\mathbf{J} = \mathbf{J}_4(1) \oplus \mathbf{J}_2(1) \oplus \mathbf{J}_1(3)$ as in Section 19.5. Print `block_counts` for $\lambda = 1$ and $\lambda = 3$ and the `SymPy` Jordan form, and confirm that $(\mathbf{A} - \mathbf{I})^4(\mathbf{A} - 3\mathbf{I}) = \mathbf{O}$ but $(\mathbf{A} - \mathbf{I})^3(\mathbf{A} - 3\mathbf{I}) \ne \mathbf{O}$.

**19.C2.** For $k = 2, \dots, 8$, add $\varepsilon = 10^{-14}$ to the lower left corner of $\mathbf{J}_k(0)$, and compare the largest eigenvalue modulus from `np.linalg.eigvals` with $\varepsilon^{1/k}$. Repeat with $\mathbf{O}$ plus the same corner entry instead of $\mathbf{J}_k(0)$. Print a table and explain the difference.

**19.C3.** For $p = 0, \dots, 200$, plot the largest absolute entry of $\mathbf{J}_3(0.95)^p$ on a logarithmic vertical axis, and print its peak. Compare with the peak of $\binom{p}{2}0.95^{p-2}$ (Theorem 19.9(a)), and find the smallest $p$ after which the largest entry stays below $10^{-3}$.

---

## What Comes Next

Chapter 20 studies the Kronecker product and the eigenvalues of the matrices it builds. Chapter 21 proves that $\mathbf{A}^p \to \mathbf{O}$ exactly when every eigenvalue has modulus below 1 via the Schur form so this chapter stays optional, while Theorem 19.9 explains the polynomial factor $p^{k-1}$ that appears in the transient.
