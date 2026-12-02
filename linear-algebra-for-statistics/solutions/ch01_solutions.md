# Solutions to Chapter 1

Worked solutions to the exercises of Chapter 1, in the same order as the exercises. Try each exercise before you read its solution.

## Math Exercises

### Warm-Up

**1.1.** Entry by entry,

$$
\mathbf{x} + \mathbf{y} = \begin{bmatrix} 2 + 0 \\ -1 + 4 \\ 3 - 2 \end{bmatrix} = \begin{bmatrix} 2 \\ 3 \\ 1 \end{bmatrix},
\qquad
3\mathbf{x} - 2\mathbf{y} = \begin{bmatrix} 6 \\ -3 \\ 9 \end{bmatrix} - \begin{bmatrix} 0 \\ 8 \\ -4 \end{bmatrix} = \begin{bmatrix} 6 \\ -11 \\ 13 \end{bmatrix}
$$

The lengths are $\lVert\mathbf{x}\rVert = \sqrt{4 + 1 + 9} = \sqrt{14} \approx 3.742$ and $\lVert\mathbf{y}\rVert = \sqrt{0 + 16 + 4} = \sqrt{20} = 2\sqrt{5} \approx 4.472$. The dot product is $\mathbf{x}'\mathbf{y} = 2\cdot 0 + (-1)\cdot 4 + 3\cdot(-2) = -10$.

**1.2.** The entries are the weights: $(5, -2, 7)' = 5\mathbf{e}_1 - 2\mathbf{e}_2 + 7\mathbf{e}_3$. For the second part, $2\mathbf{e}_1 - \mathbf{e}_3 = (2, 0, 0)' - (0, 0, 1)' = (2, 0, -1)'$.

**1.3.** The length is $\sqrt{4 + 9 + 36} = \sqrt{49} = 7$. Dividing by it gives the unit vector $(2/7, -3/7, 6/7)'$. Check: $4/49 + 9/49 + 36/49 = 1$.

**1.4.** The difference is $(1, 1, 1, 1)' - (3, -1, 5, 1)' = (-2, 2, -4, 0)'$, so the distance is $\sqrt{4 + 4 + 16 + 0} = \sqrt{24} = 2\sqrt{6} \approx 4.899$.

**1.5.** For $(1, 1)'$ and $(1, 0)'$: the dot product is 1, the lengths are $\sqrt{2}$ and $1$, so $\cos\theta = 1/\sqrt{2}$ and $\theta = 45^\circ$. For $(1, 1, 0)'$ and $(0, 1, 1)'$: the dot product is $0 + 1 + 0 = 1$ and both lengths are $\sqrt{2}$, so $\cos\theta = 1/2$ and $\theta = 60^\circ$.

**1.6.** (a) $1\cdot 3 + 2\cdot(-1) + (-1)\cdot 1 = 3 - 2 - 1 = 0$, so orthogonal. (b) $1 - 1 + 1 = 1 \ne 0$, so not orthogonal. (c) $4\cdot 1 + 0\cdot 5 + (-2)\cdot 2 = 4 - 4 = 0$, so orthogonal.

### Core

**1.7.** Compare the $i$th entries. For the first identity, the $i$th entry of $c(\mathbf{x} + \mathbf{y})$ is $c(x_i + y_i)$, and the $i$th entry of $c\mathbf{x} + c\mathbf{y}$ is $c\,x_i + c\,y_i$. These are equal by the distributive law for real numbers, and since this holds for every $i$, the vectors are equal. For the second, the $i$th entry of $(cd)\mathbf{x}$ is $(cd)x_i$ and that of $c(d\mathbf{x})$ is $c(d\,x_i)$, which are equal by associativity of multiplication of real numbers.

**1.8.** Expand both squared lengths using $\lVert\mathbf{v}\rVert^2 = \mathbf{v}'\mathbf{v}$ and the linearity of the dot product:

$$
\begin{aligned}
\lVert\mathbf{x} + \mathbf{y}\rVert^2 &= \lVert\mathbf{x}\rVert^2 + 2\,\mathbf{x}'\mathbf{y} + \lVert\mathbf{y}\rVert^2 \\
\lVert\mathbf{x} - \mathbf{y}\rVert^2 &= \lVert\mathbf{x}\rVert^2 - 2\,\mathbf{x}'\mathbf{y} + \lVert\mathbf{y}\rVert^2
\end{aligned}
$$

Adding the two lines, the terms $\pm 2\,\mathbf{x}'\mathbf{y}$ cancel and the sum is $2\lVert\mathbf{x}\rVert^2 + 2\lVert\mathbf{y}\rVert^2$. In a parallelogram with sides $\mathbf{x}$ and $\mathbf{y}$, the diagonals are $\mathbf{x} + \mathbf{y}$ and $\mathbf{x} - \mathbf{y}$, so the identity says that the sum of the squared lengths of the two diagonals equals the sum of the squared lengths of the four sides.

**1.9.** From the first expansion in Exercise 1.8, $\lVert\mathbf{x} + \mathbf{y}\rVert^2 = \lVert\mathbf{x}\rVert^2 + \lVert\mathbf{y}\rVert^2 + 2\,\mathbf{x}'\mathbf{y}$. The left side equals $\lVert\mathbf{x}\rVert^2 + \lVert\mathbf{y}\rVert^2$ exactly when $2\,\mathbf{x}'\mathbf{y} = 0$, that is, when $\mathbf{x}'\mathbf{y} = 0$. Both directions follow from the one equation.

**1.10.** Subtract the second expansion in Exercise 1.8 from the first. The squared lengths of $\mathbf{x}$ and $\mathbf{y}$ cancel, leaving $\lVert\mathbf{x} + \mathbf{y}\rVert^2 - \lVert\mathbf{x} - \mathbf{y}\rVert^2 = 4\,\mathbf{x}'\mathbf{y}$. Dividing by 4 gives the identity. It says that the dot product is determined by lengths alone: if you know how to measure the length of every vector, you can recover every dot product, and so every angle.

**1.11.** We have $\mathbf{x}'\mathbf{y} = 3 + 0 + 6 = 9$ and $\mathbf{x}'\mathbf{x} = 1 + 4 + 4 = 9$, so $t = 1$. Then

$$
\mathbf{p} = \begin{bmatrix} 1 \\ 2 \\ 2 \end{bmatrix},
\qquad
\mathbf{r} = \mathbf{y} - \mathbf{p} = \begin{bmatrix} 2 \\ -2 \\ 1 \end{bmatrix}
$$

Orthogonality: $\mathbf{x}'\mathbf{r} = 1\cdot 2 + 2\cdot(-2) + 2\cdot 1 = 2 - 4 + 2 = 0$. Pythagoras: $\lVert\mathbf{p}\rVert^2 = 1 + 4 + 4 = 9$, $\lVert\mathbf{r}\rVert^2 = 4 + 4 + 1 = 9$, and $\lVert\mathbf{y}\rVert^2 = 9 + 0 + 9 = 18 = 9 + 9$.

**1.12.** The projection onto the line through $c\,\mathbf{x}$ is

$$
\frac{(c\,\mathbf{x})'\mathbf{y}}{(c\,\mathbf{x})'(c\,\mathbf{x})}\,(c\,\mathbf{x})
= \frac{c\,\mathbf{x}'\mathbf{y}}{c^2\,\mathbf{x}'\mathbf{x}}\,c\,\mathbf{x}
= \frac{c^2}{c^2}\,\frac{\mathbf{x}'\mathbf{y}}{\mathbf{x}'\mathbf{x}}\,\mathbf{x}
= \frac{\mathbf{x}'\mathbf{y}}{\mathbf{x}'\mathbf{x}}\,\mathbf{x}
$$

The two lines are the same set of points when $c \ne 0$, and the projection is defined as the closest point on that set, so it cannot depend on which vector we used to describe the line.

**1.13.** Here $\mathbf{1}'\mathbf{y} = 3 + 5 + 6 + 10 = 24$ and $\mathbf{1}'\mathbf{1} = 4$, so $t = 6 = \bar{y}$. The projection is $\mathbf{p} = (6, 6, 6, 6)'$ and the residual is $\mathbf{r} = (3 - 6, 5 - 6, 6 - 6, 10 - 6)' = (-3, -1, 0, 4)'$. The entries of $\mathbf{r}$ sum to $-3 - 1 + 0 + 4 = 0$.

**1.14.** Let $\mathbf{x}_c = \mathbf{x} - \bar{x}\mathbf{1}$. Its entries sum to $\sum_i x_i - n\bar{x} = n\bar{x} - n\bar{x} = 0$. Since the mean of $\mathbf{x}_c$ is the sum divided by $n$, it is 0, and centering $\mathbf{x}_c$ gives $\mathbf{x}_c - 0\cdot\mathbf{1} = \mathbf{x}_c$, which is unchanged.

**1.15.** The mean of $a\mathbf{x} + b\mathbf{1}$ is $a\bar{x} + b$, so its centered version is

$$
a\mathbf{x} + b\mathbf{1} - (a\bar{x} + b)\mathbf{1} = a(\mathbf{x} - \bar{x}\mathbf{1}) = a\,\mathbf{x}_c
$$

Because $\mathbf{x}$ has two different entries, $\mathbf{x}_c \ne \mathbf{0}$. The correlation of $\mathbf{x}$ with $a\mathbf{x} + b\mathbf{1}$ is therefore

$$
\frac{\mathbf{x}_c'(a\,\mathbf{x}_c)}{\lVert\mathbf{x}_c\rVert\,\lVert a\,\mathbf{x}_c\rVert}
= \frac{a\,\lVert\mathbf{x}_c\rVert^2}{\lvert a\rvert\,\lVert\mathbf{x}_c\rVert^2}
= \frac{a}{\lvert a\rvert}
$$

which is $+1$ for $a > 0$ and $-1$ for $a < 0$. Changing units (a positive $a$) or adding a constant leaves the correlation at 1, and flipping the sign reverses it.

**1.16.** The correlation is $\cos\theta$ for the angle $\theta$ between $\mathbf{x}_c$ and $\mathbf{y}_c$. By the equality case of the Cauchy-Schwarz inequality (Theorem 1.14), $\lvert\mathbf{x}_c'\mathbf{y}_c\rvert = \lVert\mathbf{x}_c\rVert\lVert\mathbf{y}_c\rVert$ exactly when one vector is a scalar multiple of the other, and $\lvert r_{xy}\rvert = 1$ is precisely that equation divided by the lengths. If $\mathbf{y}_c = c\,\mathbf{x}_c$ then $r_{xy} = c/\lvert c\rvert = \pm 1$ by the computation in Exercise 1.15, with the sign of $c$.

### Stretch

**1.17.** By the triangle inequality, $\lVert\mathbf{x}\rVert = \lVert(\mathbf{x} - \mathbf{y}) + \mathbf{y}\rVert \le \lVert\mathbf{x} - \mathbf{y}\rVert + \lVert\mathbf{y}\rVert$, so $\lVert\mathbf{x}\rVert - \lVert\mathbf{y}\rVert \le \lVert\mathbf{x} - \mathbf{y}\rVert$. Swapping the roles of $\mathbf{x}$ and $\mathbf{y}$ gives $\lVert\mathbf{y}\rVert - \lVert\mathbf{x}\rVert \le \lVert\mathbf{y} - \mathbf{x}\rVert = \lVert\mathbf{x} - \mathbf{y}\rVert$, using Theorem 1.9 with $c = -1$. The number $\lVert\mathbf{x}\rVert - \lVert\mathbf{y}\rVert$ and its negative are both at most $\lVert\mathbf{x} - \mathbf{y}\rVert$, so the absolute value is too.

**1.18.** The distance from $\mathbf{y}$ to the line is $\lVert\mathbf{r}\rVert$, where $\mathbf{r} = \mathbf{y} - \mathbf{p}$. By the Pythagorean identity of Theorem 1.19, $\lVert\mathbf{r}\rVert^2 = \lVert\mathbf{y}\rVert^2 - \lVert\mathbf{p}\rVert^2$. The length of $\mathbf{p}$ is $\lVert\mathbf{y}\rVert\lvert\cos\theta\rvert$ (Example 1.20), so

$$
\lVert\mathbf{r}\rVert^2 = \lVert\mathbf{y}\rVert^2(1 - \cos^2\theta) = \lVert\mathbf{y}\rVert^2\sin^2\theta
$$

and $\lVert\mathbf{r}\rVert = \lVert\mathbf{y}\rVert\sin\theta$, since $\sin\theta \ge 0$ on $[0, \pi]$. For $\mathbf{x} = (3, 1)'$ and $\mathbf{y} = (2, 3)'$ we have $\cos\theta = 9/\sqrt{130}$, so $\sin^2\theta = 1 - 81/130 = 49/130$ and $\sin\theta = 7/\sqrt{130}$. Then $\lVert\mathbf{y}\rVert\sin\theta = \sqrt{13}\cdot 7/\sqrt{130} = 7/\sqrt{10} \approx 2.214$. Example 1.20 gave $\lVert\mathbf{r}\rVert^2 = 4.9 = 49/10$, so $\lVert\mathbf{r}\rVert = 7/\sqrt{10}$, in agreement.

**1.19.** Suppose $c_1\mathbf{x}_1 + \cdots + c_k\mathbf{x}_k = \mathbf{0}$. Take the dot product of both sides with $\mathbf{x}_j$. By linearity of the dot product,

$$
0 = \mathbf{x}_j'\bigl(c_1\mathbf{x}_1 + \cdots + c_k\mathbf{x}_k\bigr) = c_1\,\mathbf{x}_j'\mathbf{x}_1 + \cdots + c_k\,\mathbf{x}_j'\mathbf{x}_k = c_j\,\mathbf{x}_j'\mathbf{x}_j = c_j\lVert\mathbf{x}_j\rVert^2
$$

because every term with $i \ne j$ vanishes by orthogonality. Since $\mathbf{x}_j \ne \mathbf{0}$, we have $\lVert\mathbf{x}_j\rVert^2 > 0$, so $c_j = 0$. This holds for each $j$.

**1.20.** The sum is $\sum_i (y_i - c)^2 = \lVert\mathbf{y} - c\,\mathbf{1}\rVert^2$, the squared distance from $\mathbf{y}$ to the point $c\,\mathbf{1}$ on the line through $\mathbf{1}$. *Geometric proof:* by Theorem 1.19 the closest point on that line is the projection of $\mathbf{y}$ onto $\mathbf{1}$, which is $\bar{y}\mathbf{1}$ (Example 1.21). So the minimizing $c$ is $\bar{y}$. *Calculus proof:* let $f(c) = \sum_i (y_i - c)^2$. Then $f'(c) = -2\sum_i (y_i - c) = -2(n\bar{y} - nc)$, which is zero exactly when $c = \bar{y}$, and $f''(c) = 2n > 0$, so this is a minimum.

**1.21.** Take $\mathbf{x} = (1, 2, 3)'$ and $\mathbf{y} = (11, 12, 13)' = \mathbf{x} + 10\cdot\mathbf{1}$. Both have centered vector $(-1, 0, 1)'$, so $r_{xy} = 1$. The uncentered cosine is

$$
\frac{\mathbf{x}'\mathbf{y}}{\lVert\mathbf{x}\rVert\,\lVert\mathbf{y}\rVert}
= \frac{11 + 24 + 39}{\sqrt{14}\sqrt{434}} = \frac{74}{\sqrt{6076}} \approx 0.949
$$

The gap exists because adding a constant to every entry changes the direction of the vector in $\mathbb{R}^3$, moving it toward $\mathbf{1}$, but leaves the centered vector alone. The correlation measures the angle after the shift has been removed, and the uncentered cosine does not remove it. Equality of the uncentered cosine to 1 would need $\mathbf{y}$ to be a multiple of $\mathbf{x}$, and it is not.

**1.22.** The mean of $\mathbf{w} = \mathbf{x} + \mathbf{y}$ is $\bar{x} + \bar{y}$, so $\mathbf{w}_c = \mathbf{x} + \mathbf{y} - (\bar{x} + \bar{y})\mathbf{1} = \mathbf{x}_c + \mathbf{y}_c$. Then

$$
s_w^2 = \frac{\lVert\mathbf{x}_c + \mathbf{y}_c\rVert^2}{n - 1}
= \frac{\lVert\mathbf{x}_c\rVert^2 + 2\,\mathbf{x}_c'\mathbf{y}_c + \lVert\mathbf{y}_c\rVert^2}{n - 1}
= s_x^2 + 2s_{xy} + s_y^2
$$

## Coding Exercises

**1.C1.** The function below draws pairs and computes all their angles at once, using `axis=1` to take a dot product and a norm for each row.

```python
import numpy as np

rng = np.random.default_rng(7)


def random_angles(dim, trials=10000):
    u = rng.normal(size=(trials, dim))
    w = rng.normal(size=(trials, dim))
    dots = np.sum(u * w, axis=1)
    norms = np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1)
    return np.degrees(np.arccos(dots / norms))


for dim in (3, 2, 50):
    ang = random_angles(dim)
    print(dim, ang.mean(), ang.std(), ang.min(), ang.max())
```

For $\mathbb{R}^3$ the mean angle is $89.8^\circ$ with a standard deviation of $39.4^\circ$, and the angles range from $1.0^\circ$ to $178.8^\circ$. In $\mathbb{R}^2$ the mean is $89.8^\circ$ and the standard deviation is $52.1^\circ$: the angles are spread almost evenly over $0^\circ$ to $180^\circ$. In $\mathbb{R}^{50}$ the mean is $90.0^\circ$ but the standard deviation is only $8.2^\circ$, with almost all angles between $58^\circ$ and $121^\circ$. As the dimension grows, two random vectors are nearly orthogonal almost every time. The reason is that the dot product is a sum of $n$ terms with random signs, which grows like $\sqrt{n}$, while the product of the lengths grows like $n$, so the cosine shrinks toward zero like $1/\sqrt{n}$.

**1.C2.** Rounding can push a cosine just past 1 for two vectors that point in the same direction, and `arccos` of a number above 1 is not defined. The example below finds such a case.

```python
def angle(x, y):
    """Angle in degrees between two nonzero vectors."""
    cos = x @ y / (np.linalg.norm(x) * np.linalg.norm(y))
    # rounding can give 1.0000000000000002, and arccos needs [-1, 1]
    cos = np.clip(cos, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


print(angle(np.array([1.0, 1.0]), np.array([1.0, 0.0])))
print(angle(np.array([1.0, 1.0, 0.0]), np.array([0.0, 1.0, 1.0])))

x = np.array([0.3, 0.7, 0.3, 1.1])
y = 3.7 * x
raw = x @ y / (np.linalg.norm(x) * np.linalg.norm(y))
print(repr(raw), angle(x, y))
```

The first two lines print $45.0$ and $60.0$ (to rounding), matching Exercise 1.5. The last example has $\mathbf{y} = 3.7\,\mathbf{x}$, so the true cosine is exactly 1, but the floating-point value prints as `1.0000000000000002`, and without `np.clip` the call to `arccos` would return `nan`. With the clip the angle is $0$, as it should be.

**1.C3.** The weight $t$ in the projection is $\mathbf{x}'\mathbf{y}/\mathbf{x}'\mathbf{x}$. If $\mathbf{y}$ is rotated by an angle $\alpha$ from its starting position, the angle between $\mathbf{x}$ and $\mathbf{y}$ becomes $37.875^\circ + \alpha$, where $37.875^\circ$ is the starting angle from Example 1.13, so by Theorem 1.12 we expect $t = (\lVert\mathbf{y}\rVert/\lVert\mathbf{x}\rVert)\cos(37.875^\circ + \alpha)$.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

Path("figures/ch01").mkdir(parents=True, exist_ok=True)
x = np.array([3.0, 1.0])
y0 = np.array([2.0, 3.0])
alphas = np.arange(0, 181, 15)
weights = []
for alpha in alphas:
    a = np.radians(alpha)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    y = rot @ y0
    weights.append(x @ y / (x @ x))
weights = np.array(weights)

start = np.degrees(np.arccos(x @ y0 / (np.linalg.norm(x)
                                       * np.linalg.norm(y0))))
formula = (np.linalg.norm(y0) / np.linalg.norm(x)
           * np.cos(np.radians(start + alphas)))
print(weights)
print(np.max(np.abs(weights - formula)))

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(alphas, weights, marker="o", color="#1f77b4")
ax.axhline(0, color="#666666", lw=0.8)
ax.set_xlabel("rotation of y (degrees)")
ax.set_ylabel("projection weight t")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figures/ch01/fig_sol_1_C3.png", dpi=150)
plt.close(fig)
```

The weight starts at $0.9$ (Example 1.20), falls through zero at a rotation of about $52^\circ$, where $\mathbf{y}$ is orthogonal to $\mathbf{x}$, reaches its minimum of $-\sqrt{13/10} \approx -1.14$ near $142^\circ$ (the sampled angles $135^\circ$ and $150^\circ$ give $-1.131$ and $-1.129$), and returns to $-0.9$ at $180^\circ$, when $\mathbf{y}$ points opposite to its starting direction. The curve is a cosine wave, and the largest difference between the computed weights and the formula is on the order of $10^{-16}$. The formula is Theorem 1.12, since $t\,\lVert\mathbf{x}\rVert = \lVert\mathbf{y}\rVert\cos\theta$ is the signed length of the shadow.

**1.C4.** Compute the correlation as a cosine of centered vectors, compare it with `np.corrcoef`, and then shift both vectors.

```python
rng = np.random.default_rng(11)
n = 200
xs = rng.normal(size=n)
zs = rng.normal(size=n)
ys = 0.6 * xs + 0.8 * zs


def cosine(u, w):
    return u @ w / (np.linalg.norm(u) * np.linalg.norm(w))


xc = xs - xs.mean()
yc = ys - ys.mean()
print(cosine(xc, yc), np.corrcoef(xs, ys)[0, 1])
print(cosine(xs, ys), cosine(xs + 50, ys + 50))
print(np.corrcoef(xs + 50, ys + 50)[0, 1])
```

The cosine of the centered vectors and `np.corrcoef` both give $0.626$, a sample value near the population value of $0.6$. The uncentered cosine of the raw vectors is $0.626$ as well, because these draws have means close to zero. After adding 50 to every entry, the uncentered cosine jumps to $0.9999$, while the correlation stays at $0.626$. Adding 50 puts a large component along $\mathbf{1}$ in both vectors, which makes them nearly parallel in $\mathbb{R}^{200}$ no matter how the fluctuations behave. Centering removes that common component first, which is why the correlation is the right measure of how the two variables move together.
