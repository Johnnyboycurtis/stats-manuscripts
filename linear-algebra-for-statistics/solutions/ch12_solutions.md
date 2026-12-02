# Solutions to Chapter 12

Worked solutions to the exercises of Chapter 12, in the same order as the exercises. Try each exercise before you read its solution.

## Math Exercises

### Warm-Up

**12.1.** Here $\mathbf{u}'\mathbf{u} = 2$, so $\mathbf{H}_{\mathbf{u}} = \mathbf{I} - \mathbf{u}\mathbf{u}' = \begin{bmatrix} 0 & -1 \\ -1 & 0 \end{bmatrix}$. Then $\mathbf{H}_{\mathbf{u}}(3, 1)' = (-1, -3)'$, and $\mathbf{H}_{\mathbf{u}}(1, -1)' = (0 + 1, -1 + 0)' = (1, -1)'$. The mirror is the set of vectors orthogonal to $\mathbf{u}$, the line $x_1 + x_2 = 0$ through $(1, -1)'$. The matrix swaps the two coordinates and flips both signs, which is the reflection across that line.

**12.2.** $\lVert\mathbf{x}\rVert = 3$ and $\sigma = 1$, so $\mathbf{u} = (1, 2, 2)' + 3\mathbf{e}_1 = (4, 2, 2)'$ and $\mathbf{u}'\mathbf{u} = 24$. Then $2/\mathbf{u}'\mathbf{u} = 1/12$ and

$$
\mathbf{H}_{\mathbf{u}} = \mathbf{I} - \tfrac{1}{12}\begin{bmatrix} 16 & 8 & 8 \\ 8 & 4 & 4 \\ 8 & 4 & 4 \end{bmatrix} = \tfrac{1}{3}\begin{bmatrix} -1 & -2 & -2 \\ -2 & 2 & -1 \\ -2 & -1 & 2 \end{bmatrix}
$$

and $\mathbf{H}_{\mathbf{u}}\mathbf{x} = \tfrac{1}{3}(-1 - 4 - 4,\; -2 + 4 - 2,\; -2 - 2 + 4)' = (-3, 0, 0)'$.

**12.3.** For $(5, 12)'$: $r = \sqrt{25 + 144} = 13$, $c = 5/13$, $s = 12/13$, and $\mathbf{G}_{12} = \tfrac{1}{13}\begin{bmatrix} 5 & 12 \\ -12 & 5 \end{bmatrix}$. The result is $\tfrac{1}{13}(25 + 144,\; -60 + 60)' = (13, 0)'$. For $(0, 3)'$: $r = 3$, $c = 0$, $s = 1$, $\mathbf{G}_{12} = \begin{bmatrix} 0 & 1 \\ -1 & 0 \end{bmatrix}$, and the result is $(3, 0)'$. This is a quarter turn clockwise.

**12.4.** (a) The explicit matrix-vector product has $n^2$ multiplications and about $n^2$ additions, so about $2n^2 = 2 \times 10^6$ flops. (b) The dot product $\mathbf{u}'\mathbf{x}$ takes about $2n$ flops, and scaling $\mathbf{u}$ and subtracting from $\mathbf{x}$ takes about $2n$ more, so about $4n = 4000$ flops. The ratio is $2 \times 10^6/4000 = 500$.

**12.5.** (a) True. $\mathbf{H}_{c\mathbf{u}} = \mathbf{I} - 2c^2\mathbf{u}\mathbf{u}'/(c^2\,\mathbf{u}'\mathbf{u}) = \mathbf{H}_{\mathbf{u}}$: only the line through $\mathbf{u}$ matters, which is also why the mirror is determined by that line. (b) False. In $\mathbb{R}^2$ take $\mathbf{H}_{\mathbf{e}_1} = \operatorname{diag}(-1, 1)$ and $\mathbf{H}_{\mathbf{e}_2} = \operatorname{diag}(1, -1)$. Their product is $-\mathbf{I}$, which fixes only the zero vector, while a reflector in $\mathbb{R}^2$ fixes a whole line (Theorem 12.2c). (By Exercise 12.13, the product of two reflectors in the plane is a rotation.) (c) False in general. The transpose of $\mathbf{G}_{ij}$ swaps the signs of $s$ and $-s$, so $\mathbf{G}_{ij}' = \mathbf{G}_{ij}$ only when $s = 0$.

### Core

**12.6.** Since $\mathbf{y} = \mathbf{x} - 2(\mathbf{u}'\mathbf{x}/\mathbf{u}'\mathbf{u})\mathbf{u}$, we have $\mathbf{y} - \mathbf{x} = -2(\mathbf{u}'\mathbf{x}/\mathbf{u}'\mathbf{u})\mathbf{u}$, a multiple of $\mathbf{u}$. The midpoint is $\mathbf{m} = \mathbf{x} - (\mathbf{u}'\mathbf{x}/\mathbf{u}'\mathbf{u})\mathbf{u}$, and

$$
\mathbf{u}'\mathbf{m} = \mathbf{u}'\mathbf{x} - \frac{\mathbf{u}'\mathbf{x}}{\mathbf{u}'\mathbf{u}}\,\mathbf{u}'\mathbf{u} = 0
$$

So $\mathbf{m}$ lies in the mirror, and the segment from $\mathbf{x}$ to $\mathbf{y}$ is perpendicular to the mirror and bisected by it.

**12.7.** Multiply and divide by $x_1 + \lVert\mathbf{x}\rVert > 0$:

$$
x_1 - \lVert\mathbf{x}\rVert = \frac{(x_1 - \lVert\mathbf{x}\rVert)(x_1 + \lVert\mathbf{x}\rVert)}{x_1 + \lVert\mathbf{x}\rVert} = \frac{x_1^2 - \lVert\mathbf{x}\rVert^2}{x_1 + \lVert\mathbf{x}\rVert} = -\frac{x_2^2 + \cdots + x_n^2}{x_1 + \lVert\mathbf{x}\rVert}
$$

For $\mathbf{x} = (1, 10^{-8})'$ the exact first entry of $\mathbf{u}$ is $\approx -5 \times 10^{-17}$. In double precision $\lVert\mathbf{x}\rVert = \sqrt{1 + 10^{-16}}$ rounds to exactly 1, because $10^{-16}$ is below half the spacing of numbers near 1, so the direct subtraction gives $u_1 = 0$ and $\mathbf{u} = (0, 10^{-8})'$. That is the wrong mirror: it sends $\mathbf{x}$ to $(1, -10^{-8})'$ instead of onto the first axis. The identity gives $u_1 = -10^{-16}/(1 + \lVert\mathbf{x}\rVert) \approx -5 \times 10^{-17}$ with full relative accuracy, and the choice $\sigma = +1$ avoids the subtraction altogether (it gives $\mathbf{u} = (2, 10^{-8})'$ and the image $(-1, 0)'$). The code block at the end of this section confirms the three outcomes.

**12.8.** *Step 1.* $\mathbf{H}_1$ is the matrix of Exercise 12.2, because the first column is $(1, 2, 2)'$. Applying it to the second column $(3, 2, 4)'$ gives $\tfrac{1}{3}(-3 - 4 - 8,\; -6 + 4 - 4,\; -6 - 2 + 8)' = (-5, -2, 0)'$, so

$$
\mathbf{H}_1\mathbf{A} = \begin{bmatrix} -3 & -5 \\ 0 & -2 \\ 0 & 0 \end{bmatrix}
$$

*Step 2.* The column to clear is $\mathbf{x} = (-2, 0)'$. It is already on the axis, but the rule of Theorem 12.4 still applies: $x_1 < 0$, so $\sigma = -1$ and $\mathbf{u} = \mathbf{x} - \lVert\mathbf{x}\rVert\mathbf{e}_1 = (-4, 0)'$. Then $\tilde{\mathbf{H}} = \mathbf{I} - \tfrac{2}{16}\begin{bmatrix} 16 & 0 \\ 0 & 0 \end{bmatrix} = \operatorname{diag}(-1, 1)$, which sends $\mathbf{x}$ to $(2, 0)'$, and $\mathbf{H}_2 = \operatorname{diag}(1, -1, 1)$. Therefore

$$
\mathbf{R} = \begin{bmatrix} -3 & -5 \\ 0 & 2 \end{bmatrix}, \qquad
\mathbf{Q}_1 = \text{first two columns of } \mathbf{H}_1\mathbf{H}_2 = \tfrac{1}{3}\begin{bmatrix} -1 & 2 \\ -2 & -2 \\ -2 & 1 \end{bmatrix}
$$

(the second column of $\mathbf{H}_1$ has its sign flipped by $\mathbf{H}_2$). Check: the first column of $\mathbf{Q}_1\mathbf{R}$ is $-3\cdot\tfrac{1}{3}(-1, -2, -2)' = (1, 2, 2)'$, and the second is $-5\cdot\tfrac{1}{3}(-1, -2, -2)' + 2\cdot\tfrac{1}{3}(2, -2, 1)' = \tfrac{1}{3}(9, 6, 12)' = (3, 2, 4)'$. Also $\mathbf{R}'\mathbf{R} = \begin{bmatrix} 9 & 15 \\ 15 & 29 \end{bmatrix}$ and $\mathbf{A}'\mathbf{A} = \begin{bmatrix} 1 + 4 + 4 & 3 + 4 + 8 \\ 15 & 9 + 4 + 16 \end{bmatrix} = \begin{bmatrix} 9 & 15 \\ 15 & 29 \end{bmatrix}$.

**12.9.** The entries are $a_{11} = 3$ and $a_{21} = 4$, so $r = 5$, $c = 3/5$, $s = 4/5$, and $\mathbf{G}_{12} = \tfrac{1}{5}\begin{bmatrix} 3 & 4 \\ -4 & 3 \end{bmatrix}$. Then

$$
\mathbf{R} = \mathbf{G}_{12}\mathbf{A} = \tfrac{1}{5}\begin{bmatrix} 9 + 16 & 15 + 20 \\ -12 + 12 & -20 + 15 \end{bmatrix} = \begin{bmatrix} 5 & 7 \\ 0 & -1 \end{bmatrix}
$$

and $\mathbf{Q} = \mathbf{G}_{12}' = \tfrac{1}{5}\begin{bmatrix} 3 & -4 \\ 4 & 3 \end{bmatrix}$. Check: $\mathbf{Q}\mathbf{R} = \tfrac{1}{5}\begin{bmatrix} 15 & 21 + 4 \\ 20 & 28 - 3 \end{bmatrix} = \begin{bmatrix} 3 & 5 \\ 4 & 5 \end{bmatrix}$.

**12.10.** Each diagonal entry $d_i$ of $\mathbf{D}$ is $\pm 1$ (the diagonal entries of an invertible triangular matrix are nonzero), so $\mathbf{D}' = \mathbf{D}$ and $\mathbf{D}^2 = \mathbf{I}$. First, $(\mathbf{Q}_1\mathbf{D})'(\mathbf{Q}_1\mathbf{D}) = \mathbf{D}\mathbf{Q}_1'\mathbf{Q}_1\mathbf{D} = \mathbf{D}^2 = \mathbf{I}$, so $\mathbf{Q}_1\mathbf{D}$ has orthonormal columns. Second, $\mathbf{D}\mathbf{R}$ is $\mathbf{R}$ with row $i$ multiplied by $d_i$, so it is still upper triangular, and its diagonal entries are $d_i r_{ii} = \lvert r_{ii}\rvert > 0$. Third, $(\mathbf{Q}_1\mathbf{D})(\mathbf{D}\mathbf{R}) = \mathbf{Q}_1\mathbf{D}^2\mathbf{R} = \mathbf{Q}_1\mathbf{R} = \mathbf{A}$. By the uniqueness in Chapter 11, these are the Chapter 11 factors.

**12.11.** Normal equations: $np^2 + p^3/3 = 10^4 \cdot 400 + 8000/3 \approx 4{,}002{,}667$ flops. Householder: $2np^2 - 2p^3/3 = 8{,}000{,}000 - 5{,}333 \approx 7{,}994{,}667$. The ratio is about $1.997$, essentially 2. A factor of 2 in arithmetic is cheap insurance when the predictors may be nearly collinear, because the normal equations square the sensitivity of the problem and QR does not.

**12.12.** Trace: $\operatorname{tr}(\mathbf{Q}'\mathbf{A}\mathbf{Q}) = \operatorname{tr}(\mathbf{A}\mathbf{Q}\mathbf{Q}') = \operatorname{tr}(\mathbf{A})$, using $\operatorname{tr}(\mathbf{X}\mathbf{Y}) = \operatorname{tr}(\mathbf{Y}\mathbf{X})$ with $\mathbf{X} = \mathbf{Q}'$ and $\mathbf{Y} = \mathbf{A}\mathbf{Q}$. The sum of squares of all entries of a matrix $\mathbf{M}$ is $\operatorname{tr}(\mathbf{M}'\mathbf{M})$. For $\mathbf{M} = \mathbf{Q}'\mathbf{A}\mathbf{Q}$ we get $\mathbf{M}'\mathbf{M} = \mathbf{Q}'\mathbf{A}'\mathbf{Q}\mathbf{Q}'\mathbf{A}\mathbf{Q} = \mathbf{Q}'\mathbf{A}'\mathbf{A}\mathbf{Q}$, whose trace is $\operatorname{tr}(\mathbf{A}'\mathbf{A}\mathbf{Q}\mathbf{Q}') = \operatorname{tr}(\mathbf{A}'\mathbf{A})$. For Example 12.11 both traces are 6. The sum of squares for $\mathbf{A}$ is $4 + 9 + 16 + 9 + 1 + 4 + 16 + 4 + 9 = 72$, and for $\mathbf{T}$ it is $4 + 25 + 25 + \tfrac{441}{25} + \tfrac{4}{25} + \tfrac{4}{25} + \tfrac{1}{25} = 54 + \tfrac{450}{25} = 72$.

### Stretch

**12.13.** With $\mathbf{u} = (-\sin\alpha, \cos\alpha)'$ we have $\mathbf{u}'\mathbf{u} = 1$, so

$$
\mathbf{H}_{\mathbf{u}} = \mathbf{I} - 2\begin{bmatrix} \sin^2\alpha & -\sin\alpha\cos\alpha \\ -\sin\alpha\cos\alpha & \cos^2\alpha \end{bmatrix} = \begin{bmatrix} 1 - 2\sin^2\alpha & 2\sin\alpha\cos\alpha \\ 2\sin\alpha\cos\alpha & 1 - 2\cos^2\alpha \end{bmatrix} = \begin{bmatrix} \cos 2\alpha & \sin 2\alpha \\ \sin 2\alpha & -\cos 2\alpha \end{bmatrix}
$$

by the double-angle formulas. The mirror is the line orthogonal to $\mathbf{u}$, spanned by $(\cos\alpha, \sin\alpha)'$. For the product, write $\mathbf{H}_\alpha$ and $\mathbf{H}_\beta$ for the two reflectors and multiply:

$$
\mathbf{H}_\alpha\mathbf{H}_\beta = \begin{bmatrix} \cos 2\alpha\cos 2\beta + \sin 2\alpha\sin 2\beta & \cos 2\alpha\sin 2\beta - \sin 2\alpha\cos 2\beta \\ \sin 2\alpha\cos 2\beta - \cos 2\alpha\sin 2\beta & \sin 2\alpha\sin 2\beta + \cos 2\alpha\cos 2\beta \end{bmatrix} = \begin{bmatrix} \cos\varphi & -\sin\varphi \\ \sin\varphi & \cos\varphi \end{bmatrix}
$$

with $\varphi = 2(\alpha - \beta)$, by the subtraction formulas for cosine and sine. This is a counterclockwise rotation through twice the angle between the two mirrors.

**12.14.** Since $\mathbf{H}$ is orthogonal, $\mathbf{H}' = \mathbf{H}^{-1}$, so $\mathbf{X} = \mathbf{H}'\begin{bmatrix} \mathbf{R} \\ \mathbf{O} \end{bmatrix}$ and $\mathbf{y} = \mathbf{H}'\begin{bmatrix} \mathbf{z}_1 \\ \mathbf{z}_2 \end{bmatrix}$. The least squares solution satisfies $\mathbf{R}\hat{\boldsymbol{\beta}} = \mathbf{z}_1$, so $\hat{\mathbf{y}} = \mathbf{X}\hat{\boldsymbol{\beta}} = \mathbf{H}'\begin{bmatrix} \mathbf{R}\hat{\boldsymbol{\beta}} \\ \mathbf{0} \end{bmatrix} = \mathbf{H}'\begin{bmatrix} \mathbf{z}_1 \\ \mathbf{0} \end{bmatrix}$. The residual is $\mathbf{y} - \hat{\mathbf{y}} = \mathbf{H}'\begin{bmatrix} \mathbf{0} \\ \mathbf{z}_2 \end{bmatrix}$. Now $\mathbf{z}_1 = \begin{bmatrix} \mathbf{I}_p & \mathbf{O} \end{bmatrix}\mathbf{H}\mathbf{y} = \mathbf{Q}_1'\mathbf{y}$, where $\mathbf{Q}_1 = \mathbf{H}'\begin{bmatrix} \mathbf{I}_p \\ \mathbf{O} \end{bmatrix}$ is the first $p$ columns of $\mathbf{H}'$. Hence $\hat{\mathbf{y}} = \mathbf{H}'\begin{bmatrix} \mathbf{I}_p \\ \mathbf{O} \end{bmatrix}\mathbf{z}_1 = \mathbf{Q}_1\mathbf{Q}_1'\mathbf{y}$ for every $\mathbf{y}$. The hat matrix of Chapter 10 satisfies $\hat{\mathbf{y}} = \mathbf{P}_{\mathbf{X}}\mathbf{y}$ for every $\mathbf{y}$, so $\mathbf{P}_{\mathbf{X}} = \mathbf{Q}_1\mathbf{Q}_1'$.

**12.15.** The block product gives $\begin{bmatrix} \mathbf{Q}_1\mathbf{R} \\ \mathbf{x}_0' \end{bmatrix} = \begin{bmatrix} \mathbf{X} \\ \mathbf{x}_0' \end{bmatrix}$, and the left factor has orthonormal columns. The matrix $\begin{bmatrix} \mathbf{R} \\ \mathbf{x}_0' \end{bmatrix}$ is $(p+1) \times p$. For $k = 1, \dots, p$ in turn, apply the rotation $\mathbf{G}_{k,p+1}$ computed from the entry in row $k$ and the entry in the last row, both in column $k$ (Theorem 12.7). It clears the last-row entry in column $k$. It mixes only row $k$ and the last row, and both of them already hold zeros in columns $1, \dots, k-1$ (row $k$ because $\mathbf{R}$ is triangular, the last row because of the earlier rotations), so earlier zeros stay. After $p$ rotations the matrix is $\begin{bmatrix} \mathbf{R}_{\text{new}} \\ \mathbf{0}' \end{bmatrix}$ with $\mathbf{R}_{\text{new}}$ upper triangular. Writing $\mathbf{G}$ for the product of the rotations, the new factorization is $\begin{bmatrix} \mathbf{X} \\ \mathbf{x}_0' \end{bmatrix} = \left(\begin{bmatrix} \mathbf{Q}_1 & \mathbf{0} \\ \mathbf{0}' & 1 \end{bmatrix}\mathbf{G}'\right)\begin{bmatrix} \mathbf{R}_{\text{new}} \\ \mathbf{0}' \end{bmatrix}$. Rotation $k$ acts on $p - k + 1$ entries of two rows, at 6 flops each, so the total is $6\sum_{k=1}^{p}(p - k + 1) \approx 3p^2$ flops to update $\mathbf{R}$ (and $\mathbf{z}_1$, if a response is carried along). Refactoring costs about $2np^2$. The update does not depend on $n$, which is what makes sequential regression practical.

**12.16.** The entry $b_{ij}$ is nonzero only for $j = i$ or $j = i + 1$, so column $j$ of $\mathbf{B}$ has nonzero entries only in rows $j - 1$ and $j$. The $(j, k)$ entry of $\mathbf{B}'\mathbf{B}$ is the dot product of columns $j$ and $k$, and it can be nonzero only if the row sets $\{j-1, j\}$ and $\{k-1, k\}$ overlap, which happens only when $\lvert j - k\rvert \le 1$. So $\mathbf{B}'\mathbf{B}$ is tridiagonal. For the given $\mathbf{B}$ the columns are $(2, 0, 0)'$, $(1, 3, 0)'$, $(0, 1, 4)'$, so

$$
\mathbf{B}'\mathbf{B} = \begin{bmatrix} 4 & 2 & 0 \\ 2 & 10 & 3 \\ 0 & 3 & 17 \end{bmatrix}
$$

The next block checks the hand computations of this section.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)

def house(x):
    u = np.array(x, dtype=float)
    sigma = 1.0 if u[0] >= 0 else -1.0
    u[0] += sigma * np.linalg.norm(x)
    return u

def refl(u):
    return np.eye(len(u)) - 2 * np.outer(u, u) / (u @ u)

# 12.1 and 12.2
H1 = refl(np.array([1.0, 1.0]))
print(H1 @ [3, 1], H1 @ [1, -1])
x = np.array([1.0, 2.0, 2.0])
H2 = refl(house(x))
print(house(x), 3 * H2, H2 @ x)

# 12.4: flop ratio; 12.8
A = np.array([[1.0, 3], [2, 2], [2, 4]])
Ha = H2 @ A
print(Ha)
R8 = np.array([[-3.0, -5], [0, 2]])
Q8 = np.array([[-1.0, 2], [-2, -2], [-2, 1]]) / 3
print(np.allclose(Q8 @ R8, A), np.allclose(R8.T @ R8, A.T @ A))
print(np.allclose(Q8.T @ Q8, np.eye(2)))

# 12.7: floating-point failure of the wrong sign
xx = np.array([1.0, 1e-8])
u_bad = xx - np.linalg.norm(xx) * np.array([1.0, 0.0])
u_good = house(xx)
u_exact = np.array([-1e-16 / (1 + np.linalg.norm(xx)), 1e-8])
print(u_bad[0], u_exact[0], u_good[0])
for u in (u_bad, u_exact, u_good):
    print(["%.3e" % v for v in refl(u) @ xx])

# 12.9
A9 = np.array([[3.0, 5], [4, 5]])
G = np.array([[3.0, 4], [-4, 3]]) / 5
print(G @ A9, np.allclose(G.T @ (G @ A9), A9))

# 12.11
n, p = 10_000, 20
ne, hh = n * p**2 + p**3 / 3, 2 * n * p**2 - 2 * p**3 / 3
print(ne, hh, hh / ne)

# 12.12 and Example 12.11
A12 = np.array([[2.0, 3, 4], [3, 1, 2], [4, 2, 3]])
Ht = np.diag([1.0, 1, 1])
Ht[1:, 1:] = refl(house(A12[1:, 0]))
T = Ht @ A12 @ Ht
print(T, np.trace(A12), np.trace(T), (A12**2).sum(), (T**2).sum())

# 12.13: product of two plane reflectors is a rotation
al, be = 0.7, 0.2
Hm = lambda a: np.array([[np.cos(2*a), np.sin(2*a)],
                         [np.sin(2*a), -np.cos(2*a)]])
phi = 2 * (al - be)
Rot = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
print(np.allclose(Hm(al) @ Hm(be), Rot))
print(np.allclose(Hm(al), refl(np.array([-np.sin(al), np.cos(al)]))))

# 12.16
B16 = np.array([[2.0, 1, 0], [0, 3, 1], [0, 0, 4]])
print(B16.T @ B16)
```

Expected output, in the order printed: `[-1. -3.] [ 1. -1.]`, then `[4. 2. 2.]`, the matrix $3\mathbf{H}$ of Exercise 12.2 and `[-3. 0. 0.]`, the matrix $\mathbf{H}_1\mathbf{A}$ of Exercise 12.8 with rows $(-3, -5)$, $(0, -2)$, $(0, 0)$, three `True` lines, three values of $u_1$ (`0.0`, about $-5 \times 10^{-17}$, and `2.0`), and three reflected vectors. The first has second entry $-10^{-8}$ (wrong), the second is $(1, 0)'$ to rounding, and the third is $(-1, 0)'$.

---

## Coding Exercises

**12.C1.** The Givens QR clears each entry below the diagonal with one rotation and accumulates the rotations in $\mathbf{Q}'$.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)

def house(x):
    u = np.array(x, dtype=float)
    sigma = 1.0 if u[0] >= 0 else -1.0
    u[0] += sigma * np.linalg.norm(x)
    return u

def householder_qr(A):
    m, n = A.shape
    R, Q = A.astype(float).copy(), np.eye(m)
    for k in range(min(n, m - 1)):
        x = R[k:, k]
        if np.all(x[1:] == 0):
            continue
        u = house(x)
        beta = 2 / (u @ u)
        R[k:, k:] -= beta * np.outer(u, u @ R[k:, k:])
        R[k + 1:, k] = 0.0
        Q[:, k:] -= beta * np.outer(Q[:, k:] @ u, u)
    return Q, R

def givens(a, b):
    r = np.hypot(a, b)
    return (1.0, 0.0) if r == 0 else (a / r, b / r)

def rotate(A, i, j, c, s):
    Ai, Aj = A[i].copy(), A[j].copy()
    A[i], A[j] = c * Ai + s * Aj, -s * Ai + c * Aj

def givens_qr(A):
    m, n = A.shape
    R, Qt, count = A.astype(float).copy(), np.eye(m), 0
    for k in range(n):
        for i in range(k + 1, m):
            c, s = givens(R[k, k], R[i, k])
            rotate(R, k, i, c, s)
            rotate(Qt, k, i, c, s)
            R[i, k] = 0.0
            count += 1
    return Qt.T, R, count

rng = np.random.default_rng(1)
A = rng.normal(size=(7, 4))
Q, R, count = givens_qr(A)
_, Rh = householder_qr(A)
print(count, sum(7 - k for k in range(1, 5)))
print(np.allclose(Q @ R, A), np.allclose(Q.T @ Q, np.eye(7)))
print(np.abs(np.abs(R) - np.abs(Rh)).max())
```

Expected: `18 18`, then `True True`, then a number near $10^{-15}$. The count is $6 + 5 + 4 + 3 = 18$. The two $\mathbf{R}$ factors agree in absolute value, since both are $\mathbf{Q}'\mathbf{A}$ for an orthogonal $\mathbf{Q}$ with the same first $n$ columns up to signs. They may differ in the sign of whole rows.

**12.C2.** The powers of $t$ on $[0, 1]$ are nearly collinear, so this matrix is badly conditioned.

```python
def cgs(A):
    m, n = A.shape
    Q, R = np.zeros((m, n)), np.zeros((n, n))
    for j in range(n):
        R[:j, j] = Q[:, :j].T @ A[:, j]        # all shadows from A[:, j]
        v = A[:, j] - Q[:, :j] @ R[:j, j]
        R[j, j] = np.linalg.norm(v)
        Q[:, j] = v / R[j, j]
    return Q, R

t = np.linspace(0, 1, 30)
V = np.vander(t, 8, increasing=True)
Qc, _ = cgs(V)
Qh, _ = householder_qr(V)
Ql, _ = np.linalg.qr(V)
err = lambda Q: np.abs(Q.T @ Q - np.eye(Q.shape[1])).max()
print(np.linalg.cond(V))
print(err(Qc), err(Qh[:, :8]), err(Ql))
```

The condition number is about $10^{5}$ (Chapter 21 defines it). The orthogonality error of classical Gram-Schmidt is about $10^{-6}$, nine orders of magnitude above machine precision, while the Householder $\mathbf{Q}$ and the library $\mathbf{Q}$ are orthogonal to about $10^{-16}$. Only the last two can be trusted as orthogonal factors. This is the reason the library builds $\mathbf{Q}$ from reflectors.

**12.C3.** Reduce a random matrix and a symmetric one to Hessenberg form.

```python
def hessenberg(A):
    n = A.shape[0]
    T, Q = A.astype(float).copy(), np.eye(n)
    for k in range(n - 2):
        x = T[k + 1:, k]
        if np.all(x[1:] == 0):
            continue
        u = house(x)
        beta = 2 / (u @ u)
        T[k + 1:, :] -= beta * np.outer(u, u @ T[k + 1:, :])
        T[:, k + 1:] -= beta * np.outer(T[:, k + 1:] @ u, u)
        Q[:, k + 1:] -= beta * np.outer(Q[:, k + 1:] @ u, u)
    return Q, T

rng = np.random.default_rng(3)
M = rng.normal(size=(6, 6))
S = M + M.T
for name, A in (("general", M), ("symmetric", S)):
    Q, T = hessenberg(A)
    below = np.abs(np.tril(T, -2)).max()
    above = np.abs(np.triu(T, 2)).max()
    ev_a = np.sort_complex(np.linalg.eigvals(A))
    ev_t = np.sort_complex(np.linalg.eigvals(T))
    print(name, np.allclose(Q.T @ A @ Q, T), below < 1e-12)
    print(" above superdiagonal:", above < 1e-12,
          " eigenvalue lists agree:", np.allclose(ev_a, ev_t))
```

Expected: for the general matrix, the similarity and the Hessenberg zero pattern check out (`True True`), the entries above the superdiagonal are not small (`False`), and the eigenvalue lists agree (`True`, possibly with complex conjugate pairs). For the symmetric matrix the entries above the superdiagonal are also zero to rounding, so $\mathbf{T}$ is tridiagonal, as Theorem 12.10 says.
