# Chapter 1: Vectors and Geometry

Open any data set and you find columns of numbers: the hours each student studied, the score each student earned. Statistics treats such a column as a single object and asks how it relates to other columns. Linear algebra gives that object a home. A column of $n$ numbers is a point in $n$-dimensional space, and the questions we ask about data (how spread out is it, how much do two columns move together, how much of one is explained by another) turn out to be questions about lengths, angles, and shadows.

This chapter builds that geometry from the ground up. You have probably met vectors as arrows with a length and a direction, in a physics or calculus course. We keep that picture whenever the dimension is 2 or 3, where we can draw it, and we write the algebra so that it works unchanged in dimension 5 or 5,000, where we cannot. By the end you will be able to add and scale vectors, measure length, distance, and angle, and project one vector onto another. You will also see why the correlation between two variables is the cosine of an angle, and why the mean of a column is a shadow.

Everything here uses a handful of numbers. Five students, their hours of study, and their exam scores will carry us through the chapter. The data are made up for the purpose.

> **Chapter at a Glance**
>
> - **Vectors (§1.1):** A column of $n$ numbers is a point, or an arrow, in $\mathbb{R}^n$.
> - **Combinations (§1.2):** Adding and scaling vectors gives linear combinations, the basic move of the whole subject.
> - **Length and distance (§1.3):** The norm $\lVert\mathbf{x}\rVert$ measures size, and $\lVert\mathbf{x} - \mathbf{y}\rVert$ measures how far apart two vectors are.
> - **Dot product and angle (§1.4):** $\mathbf{x}'\mathbf{y}$ detects right angles, gives the angle in any dimension, and turns correlation into a cosine.
> - **Projection (§1.5):** The closest point on a line to a given vector, with the mean and the simple regression slope as first examples.
> - **Lab (§1.6):** All of the above in `NumPy`, with the figures drawn by `matplotlib`.

---

## 1.1 Vectors as Lists and as Arrows

Five students record how many hours they studied for an exam and the score they earned.

| Student | 1 | 2 | 3 | 4 | 5 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Hours studied | 2 | 3 | 5 | 6 | 9 |
| Exam score | 60 | 55 | 72 | 66 | 87 |

Read down the columns of the table and you see five students. Read along the rows, and you see two variables. This book takes the second view: the hours form one list of five numbers, the scores form another, and each list is a vector (in Chapter 2, when tables become matrices, we will place subjects in rows and variables in columns).

**Definition 1.1 (Vector).** A *vector* in $\mathbb{R}^n$ is an ordered list of $n$ real numbers, written as a column:

$$
\mathbf{x} = \begin{bmatrix} x_1 \\ x_2 \\ \vdots \\ x_n \end{bmatrix}
$$

The number $x_i$ is the $i$th *entry* of $\mathbf{x}$. Two vectors are equal when all of their entries are equal. The symbol $\mathbb{R}^n$ stands for the collection of all such vectors, and $\mathbb{R}$ alone is the real numbers.

Writing a vector as a column is a convention that we keep throughout. When we need the same entries laid out as a row, we write $\mathbf{x}'$, read "$\mathbf{x}$ transpose":

$$
\mathbf{x}' = \begin{bmatrix} x_1 & x_2 & \cdots & x_n \end{bmatrix}
$$

Two vectors get special names. The *zero vector* $\mathbf{0}$ has every entry equal to 0, and the *ones vector* $\mathbf{1}$ has every entry equal to 1. Their length (the number of entries) is understood from context.

**Example 1.2 (Five students).** The hours and the scores are vectors in $\mathbb{R}^5$:

$$
\mathbf{x} = \begin{bmatrix} 2 \\ 3 \\ 5 \\ 6 \\ 9 \end{bmatrix}, \qquad
\mathbf{y} = \begin{bmatrix} 60 \\ 55 \\ 72 \\ 66 \\ 87 \end{bmatrix}
$$

Here $x_3 = 5$ and $y_5 = 87$. We use $\mathbf{x}$ and $\mathbf{y}$ as generic names for vectors in this chapter, and Chapter 10 gives them their roles in regression.

### 1.1.1 Two Pictures

A vector in $\mathbb{R}^2$ has two pictures. It is a *point* in the plane, with the entries as coordinates, and it is an *arrow* from the origin to that point. Both pictures are useful. The arrow shows direction and size, and the point is easier to plot when there are many. Figure 1.1 draws the vector $\mathbf{a} = (3, 1)'$ both ways in its left panel.

A vector in $\mathbb{R}^3$ is a point in space. The vectors of Example 1.2 live in $\mathbb{R}^5$, which nobody can draw. This is not a problem. Every rule in this chapter is stated as an algebraic fact about entries, and then checked against the picture in dimensions 2 and 3, where the picture is trustworthy. The algebra does not care that the picture has run out.

> **Recall.** In a calculus or physics course a vector was an arrow with a length and a direction, and you added arrows tip to tail. That is exactly the picture here for $n = 2$ and $n = 3$. What is new is that a list of 5 or 500 numbers gets the same treatment.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)

hours = np.array([2, 3, 5, 6, 9])
score = np.array([60, 55, 72, 66, 87])
print(hours.shape, score.shape)
print(hours[0], hours[4])
```

`NumPy` stores a vector as a one-dimensional array. Its indices start at 0, so $x_1$ is `hours[0]` and $x_5$ is `hours[4]`.

---

## 1.2 Adding and Scaling Vectors

There are two basic operations on vectors, and both act entry by entry.

**Definition 1.3 (Addition and scalar multiplication).** For $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$ and a real number $c$ (called a *scalar*), the *sum* and the *scalar multiple* are

$$
\mathbf{x} + \mathbf{y} = \begin{bmatrix} x_1 + y_1 \\ \vdots \\ x_n + y_n \end{bmatrix}, \qquad
c\,\mathbf{x} = \begin{bmatrix} c\,x_1 \\ \vdots \\ c\,x_n \end{bmatrix}
$$

The difference is $\mathbf{x} - \mathbf{y} = \mathbf{x} + (-1)\mathbf{y}$.

The pictures match the algebra. To add two arrows in the plane, slide the tail of the second to the tip of the first, and the sum is the arrow from the origin to the new tip. Scaling by $c$ stretches the arrow by the factor $\lvert c \rvert$, and flips it to point the opposite way when $c < 0$. The two panels of Figure 1.1 show both.

![Figure 1.1. Left: the sum $\mathbf{a} + \mathbf{b}$ is the diagonal of the parallelogram built on $\mathbf{a}$ and $\mathbf{b}$. Right: scalar multiples of one vector all lie on the same line through the origin, and a negative scalar flips the direction.](../figures/ch01/fig_1_1_add_scale.png)

Because the operations act on entries, they inherit the usual rules of arithmetic.

**Theorem 1.4 (Rules of vector arithmetic).** For all $\mathbf{x}, \mathbf{y}, \mathbf{z} \in \mathbb{R}^n$ and all scalars $c, d$:

1. $\mathbf{x} + \mathbf{y} = \mathbf{y} + \mathbf{x}$
2. $(\mathbf{x} + \mathbf{y}) + \mathbf{z} = \mathbf{x} + (\mathbf{y} + \mathbf{z})$
3. $\mathbf{x} + \mathbf{0} = \mathbf{x}$
4. $\mathbf{x} + (-1)\mathbf{x} = \mathbf{0}$
5. $c(\mathbf{x} + \mathbf{y}) = c\mathbf{x} + c\mathbf{y}$
6. $(c + d)\mathbf{x} = c\mathbf{x} + d\mathbf{x}$
7. $(cd)\mathbf{x} = c(d\mathbf{x})$
8. $1\mathbf{x} = \mathbf{x}$

*Proof.* Each statement says that two vectors are equal, which means that their $i$th entries agree for every $i$. The $i$th entries are real numbers, and the corresponding rule holds for real numbers. For rule 5, the $i$th entry of the left side is $c(x_i + y_i)$ and the $i$th entry of the right side is $c\,x_i + c\,y_i$, and these are equal by the distributive law for real numbers. The other seven rules are checked the same way.

$\square$

These eight rules are all that the later chapters use about addition and scaling. In Chapter 22 we meet objects that are not lists of numbers, such as polynomials and functions, which obey the same eight rules, and everything in this chapter that depends only on the rules carries over to them.

### 1.2.1 Linear Combinations

Adding and scaling can be combined, and the combination is the central move of linear algebra.

**Definition 1.5 (Linear combination).** A *linear combination* of vectors $\mathbf{v}_1, \dots, \mathbf{v}_k$ in $\mathbb{R}^n$ is a vector of the form

$$
c_1\mathbf{v}_1 + c_2\mathbf{v}_2 + \cdots + c_k\mathbf{v}_k
$$

where $c_1, \dots, c_k$ are scalars, called the *weights*.

**Example 1.6 (A course grade).** A course grade is $0.3$ times the quiz score plus $0.7$ times the exam score. For three students with quiz scores $\mathbf{q} = (60, 80, 70)'$ and exam scores $\mathbf{e} = (90, 70, 80)'$, the vector of grades is the linear combination

$$
0.3\,\mathbf{q} + 0.7\,\mathbf{e}
= \begin{bmatrix} 18 \\ 24 \\ 21 \end{bmatrix} + \begin{bmatrix} 63 \\ 49 \\ 56 \end{bmatrix}
= \begin{bmatrix} 81 \\ 73 \\ 77 \end{bmatrix}
$$

Weighted averages, totals, and differences between variables are all linear combinations of columns. This is one reason the idea appears everywhere in statistics.

The simplest vectors to combine are the *standard basis vectors* $\mathbf{e}_1, \dots, \mathbf{e}_n$ in $\mathbb{R}^n$. The vector $\mathbf{e}_j$ has a 1 in position $j$ and zeros elsewhere. Every vector is a linear combination of them, with its own entries as the weights:

$$
\begin{bmatrix} 5 \\ -2 \\ 7 \end{bmatrix}
= 5\begin{bmatrix} 1 \\ 0 \\ 0 \end{bmatrix} - 2\begin{bmatrix} 0 \\ 1 \\ 0 \end{bmatrix} + 7\begin{bmatrix} 0 \\ 0 \\ 1 \end{bmatrix}
= 5\,\mathbf{e}_1 - 2\,\mathbf{e}_2 + 7\,\mathbf{e}_3
$$

### 1.2.2 What Can Linear Combinations Reach?

A natural question is which vectors can be written as a linear combination of some given vectors. The answer depends on how the given vectors sit relative to each other, and we can see it in the plane.

**Example 1.7 (Reaching vectors in the plane).** Take $\mathbf{a} = (2, 1)'$ and $\mathbf{b} = (1, 3)'$. A few combinations: $\mathbf{a} + \mathbf{b} = (3, 4)'$, $3\mathbf{a} = (6, 3)'$, and $2\mathbf{a} - \mathbf{b} = (3, -1)'$. Can we reach every vector in the plane? Take the target $(4, 7)'$ and look for weights $c_1, c_2$ with $c_1\mathbf{a} + c_2\mathbf{b} = (4, 7)'$. Matching entries gives two equations:

$$
\begin{aligned}
2c_1 + c_2 &= 4 \\
c_1 + 3c_2 &= 7
\end{aligned}
$$

The first equation says $c_2 = 4 - 2c_1$. Substituting into the second gives $c_1 + 12 - 6c_1 = 7$, so $c_1 = 1$ and $c_2 = 2$. Check: $\mathbf{a} + 2\mathbf{b} = (2 + 2, 1 + 6)' = (4, 7)'$.

The same steps work for any target $(t_1, t_2)'$, because the two equations can always be solved: the arrows $\mathbf{a}$ and $\mathbf{b}$ point in different directions. Their combinations fill the whole plane. Now take $\mathbf{a} = (2, 1)'$ and $\mathbf{b} = (-4, -2)' = -2\mathbf{a}$. These two arrows lie along the same line, and every combination $c_1\mathbf{a} + c_2\mathbf{b} = (c_1 - 2c_2)\mathbf{a}$ is a multiple of $\mathbf{a}$. The combinations reach only that line. Figure 1.2 shows both cases.

![Figure 1.2. Left: two vectors along the same line reach only that line. Right: two vectors in different directions reach the whole plane; the dots are the combinations with whole-number weights from $-3$ to $3$, and the highlighted dot is $\mathbf{a} + 2\mathbf{b} = (4, 7)'$.](../figures/ch01/fig_1_2_reach.png)

This is a preview of three ideas that return later with full proofs. Finding weights that reach a target is solving a linear system (Chapter 3). The set of everything reachable is a subspace (Chapter 5). Vectors that lie along the same line are linearly dependent (Chapter 6).

```python
a = np.array([2.0, 1.0])
b = np.array([1.0, 3.0])
print(a + b)
print(3 * a)
print(2 * a - b)
print(1.0 * a + 2.0 * b)

quiz = np.array([60, 80, 70])
exam = np.array([90, 70, 80])
print(0.3 * quiz + 0.7 * exam)
```

`NumPy` applies `+` and `*` entry by entry, exactly as in Definition 1.3.

---

## 1.3 Length and Distance

To compare vectors we need a way to say how big one is. In the plane the length of the arrow from the origin to $(x_1, x_2)'$ is $\sqrt{x_1^2 + x_2^2}$, by the Pythagorean theorem. In space, apply the theorem twice: the diagonal of the floor of a box has length $\sqrt{x_1^2 + x_2^2}$, and the diagonal of the box rises from there by $x_3$, so the length is $\sqrt{x_1^2 + x_2^2 + x_3^2}$. The same formula defines length in any dimension.

**Definition 1.8 (Norm).** The *norm* (or *length*) of $\mathbf{x} \in \mathbb{R}^n$ is

$$
\lVert\mathbf{x}\rVert = \sqrt{x_1^2 + x_2^2 + \cdots + x_n^2}
$$

The *distance* between $\mathbf{x}$ and $\mathbf{y}$ is the length of their difference, $\lVert\mathbf{x} - \mathbf{y}\rVert$. A vector with norm 1 is a *unit vector*.

The norm behaves the way length should.

**Theorem 1.9 (Properties of the norm).** For $\mathbf{x} \in \mathbb{R}^n$ and a scalar $c$:

1. $\lVert\mathbf{x}\rVert \ge 0$, and $\lVert\mathbf{x}\rVert = 0$ only when $\mathbf{x} = \mathbf{0}$.
2. $\lVert c\,\mathbf{x}\rVert = \lvert c \rvert\,\lVert\mathbf{x}\rVert$.

*Proof.* For the first, a sum of squares is never negative, so its square root is not either. The sum equals zero only if every square is zero, which means every entry is zero. For the second,

$$
\lVert c\,\mathbf{x}\rVert
= \sqrt{c^2x_1^2 + \cdots + c^2x_n^2}
= \sqrt{c^2\,(x_1^2 + \cdots + x_n^2)}
= \lvert c \rvert\,\lVert\mathbf{x}\rVert
$$

$\square$

The second property gives a way to build unit vectors. If $\mathbf{x} \ne \mathbf{0}$, then $\mathbf{x}/\lVert\mathbf{x}\rVert$ has length $\lVert\mathbf{x}\rVert/\lVert\mathbf{x}\rVert = 1$ and points in the same direction as $\mathbf{x}$. Dividing by the length keeps the direction and sets the size to 1.

**Example 1.10 (Length, unit vector, distance).** Let $\mathbf{x} = (1, 2, 2)'$. Then

$$
\lVert\mathbf{x}\rVert = \sqrt{1 + 4 + 4} = 3,
\qquad
\frac{\mathbf{x}}{\lVert\mathbf{x}\rVert} = \begin{bmatrix} 1/3 \\ 2/3 \\ 2/3 \end{bmatrix}
$$

and the squares of the entries of the unit vector add to $1/9 + 4/9 + 4/9 = 1$. For $\mathbf{v} = (4, 6, 2)'$ the difference is $\mathbf{v} - \mathbf{x} = (3, 4, 0)'$, so the distance between $\mathbf{x}$ and $\mathbf{v}$ is $\sqrt{9 + 16 + 0} = 5$.

```python
x = np.array([1.0, 2.0, 2.0])
print(np.sqrt(np.sum(x**2)), np.linalg.norm(x))

u = x / np.linalg.norm(x)
print(u, np.linalg.norm(u))

v = np.array([4.0, 6.0, 2.0])
print(np.linalg.norm(v - x))
```

The first line computes the norm from the definition and with the library routine `np.linalg.norm`, and the two agree.

A word on why this definition of size suits statistics. Statistics measures the spread of a variable by the sum of squared deviations from its mean, and the right-hand side of Definition 1.8 is a sum of squares. Section 1.4.3 shows that the variance of a column is the squared length of its centered version, divided by $n - 1$.

---

## 1.4 The Dot Product and the Angle Between Vectors

### 1.4.1 The Dot Product

Length measures one vector. To compare two vectors we use a single number built from both.

**Definition 1.11 (Dot product).** The *dot product* (or *inner product*) of $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$ is

$$
\mathbf{x}'\mathbf{y} = x_1y_1 + x_2y_2 + \cdots + x_ny_n
$$

It is also written $\langle \mathbf{x}, \mathbf{y} \rangle$. The notation $\mathbf{x}'\mathbf{y}$ treats $\mathbf{x}'$ as a row and multiplies it by the column $\mathbf{y}$, entry by entry, then adds. Chapter 2 makes this row-times-column rule the basis of matrix multiplication.

Three facts follow at once from the definition. The dot product is symmetric, $\mathbf{x}'\mathbf{y} = \mathbf{y}'\mathbf{x}$. It is linear in each argument, so $(c\mathbf{x} + d\mathbf{z})'\mathbf{y} = c\,\mathbf{x}'\mathbf{y} + d\,\mathbf{z}'\mathbf{y}$. And a vector dotted with itself gives its squared length, $\mathbf{x}'\mathbf{x} = x_1^2 + \cdots + x_n^2 = \lVert\mathbf{x}\rVert^2$.

What does the dot product measure? In the plane or in space, it measures the angle.

**Theorem 1.12 (Dot product and angle).** Let $\mathbf{x}$ and $\mathbf{y}$ be nonzero vectors in $\mathbb{R}^2$ or $\mathbb{R}^3$, and let $\theta$ be the angle between them, with $0 \le \theta \le \pi$. Then

$$
\mathbf{x}'\mathbf{y} = \lVert\mathbf{x}\rVert\,\lVert\mathbf{y}\rVert\cos\theta
$$

*Proof.* The points $\mathbf{0}$, $\mathbf{x}$, and $\mathbf{y}$ form a triangle in a plane, with the vector $\mathbf{x} - \mathbf{y}$ connecting the tip of $\mathbf{y}$ to the tip of $\mathbf{x}$ (since $\mathbf{y} + (\mathbf{x} - \mathbf{y}) = \mathbf{x}$). Its sides have lengths $\lVert\mathbf{x}\rVert$, $\lVert\mathbf{y}\rVert$, and $\lVert\mathbf{x} - \mathbf{y}\rVert$, and the angle at the origin is $\theta$. By the law of cosines from trigonometry ($c^2 = a^2 + b^2 - 2ab\cos\theta$), which also holds in the degenerate cases $\theta = 0$ and $\theta = \pi$,

$$
\lVert\mathbf{x} - \mathbf{y}\rVert^2 = \lVert\mathbf{x}\rVert^2 + \lVert\mathbf{y}\rVert^2 - 2\lVert\mathbf{x}\rVert\,\lVert\mathbf{y}\rVert\cos\theta
$$

On the other hand, expanding the left side with the entries,

$$
\begin{aligned}
\lVert\mathbf{x} - \mathbf{y}\rVert^2
&= \sum_{i=1}^n (x_i - y_i)^2 \\
&= \sum_{i=1}^n x_i^2 - 2\sum_{i=1}^n x_iy_i + \sum_{i=1}^n y_i^2 \\
&= \lVert\mathbf{x}\rVert^2 - 2\,\mathbf{x}'\mathbf{y} + \lVert\mathbf{y}\rVert^2
\end{aligned}
$$

Setting the two expressions equal and cancelling $\lVert\mathbf{x}\rVert^2 + \lVert\mathbf{y}\rVert^2$ from both sides leaves $-2\,\mathbf{x}'\mathbf{y} = -2\lVert\mathbf{x}\rVert\,\lVert\mathbf{y}\rVert\cos\theta$, which is the claim.

$\square$

Three consequences read directly off the formula. If the angle is less than a right angle, $\cos\theta > 0$ and the dot product is positive. If the vectors meet at a right angle, $\cos\theta = 0$ and the dot product is zero. If the angle is wider than a right angle, the dot product is negative. Figure 1.3 shows one vector $\mathbf{x}$ against three others.

![Figure 1.3. The sign of the dot product tells the angle type. With $\mathbf{x} = (3, 1)'$ fixed, a vector at an acute angle has a positive dot product, one at a right angle has dot product zero, and one at an obtuse angle has a negative dot product.](../figures/ch01/fig_1_3_angles.png)

**Example 1.13.** For $\mathbf{x} = (3, 1)'$ and $\mathbf{y} = (2, 3)'$ we get $\mathbf{x}'\mathbf{y} = 6 + 3 = 9$, $\lVert\mathbf{x}\rVert = \sqrt{10}$, and $\lVert\mathbf{y}\rVert = \sqrt{13}$. By Theorem 1.12,

$$
\cos\theta = \frac{9}{\sqrt{10}\sqrt{13}} = \frac{9}{\sqrt{130}} \approx 0.789,
\qquad \theta \approx 37.9^\circ
$$

The vectors $(1, 2)'$ and $(-2, 1)'$ have dot product $-2 + 2 = 0$, so they are perpendicular.

Theorem 1.12 is a statement about the plane and space, where angles are drawn. In $\mathbb{R}^5$ there is no picture of an angle, so we use the theorem as a definition. Before we can do that, we have to be sure the number $\mathbf{x}'\mathbf{y}/(\lVert\mathbf{x}\rVert\lVert\mathbf{y}\rVert)$ is a legitimate cosine, which means it must lie between $-1$ and $1$.

### 1.4.2 The Cauchy-Schwarz and Triangle Inequalities

**Theorem 1.14 (Cauchy-Schwarz inequality).** For all $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$,

$$
\lvert\mathbf{x}'\mathbf{y}\rvert \le \lVert\mathbf{x}\rVert\,\lVert\mathbf{y}\rVert
$$

with equality exactly when one of the two vectors is a scalar multiple of the other.

*Proof.* If $\mathbf{y} = \mathbf{0}$ both sides are zero and $\mathbf{y} = 0\cdot\mathbf{x}$, so the claim holds. Suppose $\mathbf{y} \ne \mathbf{0}$. For any real number $t$, a squared length is not negative, so

$$
0 \le \lVert\mathbf{x} - t\,\mathbf{y}\rVert^2
= \lVert\mathbf{x}\rVert^2 - 2t\,\mathbf{x}'\mathbf{y} + t^2\lVert\mathbf{y}\rVert^2
$$

This holds for every $t$, so we may choose $t = \mathbf{x}'\mathbf{y}/\lVert\mathbf{y}\rVert^2$. Then the middle term is $-2(\mathbf{x}'\mathbf{y})^2/\lVert\mathbf{y}\rVert^2$ and the last term is $(\mathbf{x}'\mathbf{y})^2/\lVert\mathbf{y}\rVert^2$, so

$$
0 \le \lVert\mathbf{x}\rVert^2 - \frac{(\mathbf{x}'\mathbf{y})^2}{\lVert\mathbf{y}\rVert^2}
$$

Multiplying by $\lVert\mathbf{y}\rVert^2$ and taking square roots gives $\lvert\mathbf{x}'\mathbf{y}\rvert \le \lVert\mathbf{x}\rVert\,\lVert\mathbf{y}\rVert$. Equality holds exactly when $\lVert\mathbf{x} - t\,\mathbf{y}\rVert^2 = 0$ for this $t$, that is, when $\mathbf{x} = t\,\mathbf{y}$ (Theorem 1.9).

$\square$

**Theorem 1.15 (Triangle inequality).** For all $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$,

$$
\lVert\mathbf{x} + \mathbf{y}\rVert \le \lVert\mathbf{x}\rVert + \lVert\mathbf{y}\rVert
$$

*Proof.* Expand the squared length and apply the Cauchy-Schwarz inequality to the middle term:

$$
\begin{aligned}
\lVert\mathbf{x} + \mathbf{y}\rVert^2
&= \lVert\mathbf{x}\rVert^2 + 2\,\mathbf{x}'\mathbf{y} + \lVert\mathbf{y}\rVert^2 \\
&\le \lVert\mathbf{x}\rVert^2 + 2\lVert\mathbf{x}\rVert\,\lVert\mathbf{y}\rVert + \lVert\mathbf{y}\rVert^2 \\
&= \bigl(\lVert\mathbf{x}\rVert + \lVert\mathbf{y}\rVert\bigr)^2
\end{aligned}
$$

Taking square roots of both sides gives the claim.

$\square$

In words, the direct route from $\mathbf{0}$ to $\mathbf{x} + \mathbf{y}$ is never longer than going to $\mathbf{x}$ first and then travelling $\mathbf{y}$ more.

The Cauchy-Schwarz inequality is the license we needed. For nonzero $\mathbf{x}$ and $\mathbf{y}$, it says that $\mathbf{x}'\mathbf{y}/(\lVert\mathbf{x}\rVert\lVert\mathbf{y}\rVert)$ lies in $[-1, 1]$, and every number in that interval is the cosine of exactly one angle in $[0, \pi]$.

**Definition 1.16 (Angle).** For nonzero $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$, the *angle* between them is the number $\theta$ in $[0, \pi]$ with

$$
\cos\theta = \frac{\mathbf{x}'\mathbf{y}}{\lVert\mathbf{x}\rVert\,\lVert\mathbf{y}\rVert}
$$

The vectors are *orthogonal*, written $\mathbf{x} \perp \mathbf{y}$, when $\mathbf{x}'\mathbf{y} = 0$.

In dimensions 2 and 3 this agrees with the angle you can draw, by Theorem 1.12. In higher dimensions it is a definition, and a useful one, because every fact about angles we prove from the properties above holds in every dimension. Orthogonal is the word we use in place of "perpendicular" from here on.

### 1.4.3 Centered Vectors and Correlation as a Cosine

We now return to the five students. The *mean* of a vector is $\bar{x} = (x_1 + \cdots + x_n)/n$, which can be written $\bar{x} = \mathbf{1}'\mathbf{x}/n$. Subtracting the mean from every entry gives the *centered vector* $\mathbf{x} - \bar{x}\mathbf{1}$, whose entries are the deviations from the mean. The entries of a centered vector add to zero.

**Definition 1.17 (Sample variance, covariance, and correlation).** For $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$ with $n \ge 2$, write $\mathbf{x}_c = \mathbf{x} - \bar{x}\mathbf{1}$ and $\mathbf{y}_c = \mathbf{y} - \bar{y}\mathbf{1}$. The *sample variance* of $\mathbf{x}$, the *sample covariance* of $\mathbf{x}$ and $\mathbf{y}$, and the *sample correlation* are

$$
s_x^2 = \frac{\lVert\mathbf{x}_c\rVert^2}{n - 1}, \qquad
s_{xy} = \frac{\mathbf{x}_c'\mathbf{y}_c}{n - 1}, \qquad
r_{xy} = \frac{\mathbf{x}_c'\mathbf{y}_c}{\lVert\mathbf{x}_c\rVert\,\lVert\mathbf{y}_c\rVert}
$$

The last formula is the cosine of the angle between the centered vectors. It is therefore the formula in Definition 1.16 applied to $\mathbf{x}_c$ and $\mathbf{y}_c$, and the Cauchy-Schwarz inequality shows at once that $-1 \le r_{xy} \le 1$. Many courses state this bound without proof. Here it costs nothing, because we proved the inequality for every pair of vectors.

**Example 1.18 (Five students).** The mean of the hours is $\bar{x} = 25/5 = 5$ and the mean of the scores is $\bar{y} = 340/5 = 68$. The centered vectors are

$$
\mathbf{x}_c = \begin{bmatrix} -3 \\ -2 \\ 0 \\ 1 \\ 4 \end{bmatrix}, \qquad
\mathbf{y}_c = \begin{bmatrix} -8 \\ -13 \\ 4 \\ -2 \\ 19 \end{bmatrix}
$$

Both sum to zero. The pieces of the correlation are

$$
\begin{aligned}
\lVert\mathbf{x}_c\rVert^2 &= 9 + 4 + 0 + 1 + 16 = 30 \\
\lVert\mathbf{y}_c\rVert^2 &= 64 + 169 + 16 + 4 + 361 = 614 \\
\mathbf{x}_c'\mathbf{y}_c &= 24 + 26 + 0 - 2 + 76 = 124
\end{aligned}
$$

The sample variances are $s_x^2 = 30/4 = 7.5$ and $s_y^2 = 614/4 = 153.5$, the sample covariance is $s_{xy} = 124/4 = 31$, and the correlation is

$$
r_{xy} = \frac{124}{\sqrt{30}\sqrt{614}} \approx 0.914
$$

The angle between the centered vectors is $\arccos(0.914) \approx 24.0^\circ$. A correlation close to 1 means that the two centered vectors point in nearly the same direction in $\mathbb{R}^5$. A correlation of 0 means they are orthogonal, and a correlation of $-1$ means they point in exactly opposite directions.

Centering matters. The cosine of the raw vectors $\mathbf{x}$ and $\mathbf{y}$ is $\mathbf{x}'\mathbf{y}/(\lVert\mathbf{x}\rVert\lVert\mathbf{y}\rVert) \approx 0.951$, an angle of $18.0^\circ$. That is a different number, because the raw vectors also carry the information that both columns have positive means. The correlation is the cosine after the means have been removed.

```python
hours = hours.astype(float)
score = score.astype(float)
hc = hours - hours.mean()
sc = score - score.mean()
print(hc, sc, hc.sum(), sc.sum())
print(hc @ hc / 4, sc @ sc / 4, hc @ sc / 4)

r = hc @ sc / (np.linalg.norm(hc) * np.linalg.norm(sc))
print(r, np.degrees(np.arccos(r)), np.corrcoef(hours, score)[0, 1])

raw = hours @ score / (np.linalg.norm(hours) * np.linalg.norm(score))
print(raw, np.degrees(np.arccos(raw)))
```

The correlation computed as a cosine matches `np.corrcoef`. The uncentered cosine does not.

---

## 1.5 Projection onto a Line

Suppose we want to describe the score vector $\mathbf{y}$ using the hours vector $\mathbf{x}$ alone. The best we can do with one vector is to use a multiple of it, $t\,\mathbf{x}$, so the question is which multiple comes closest to $\mathbf{y}$. The multiples $t\,\mathbf{x}$ fill out the line through the origin in the direction of $\mathbf{x}$. We are asking for the point on this line nearest to $\mathbf{y}$, its *projection*, and we can think of it as the shadow of $\mathbf{y}$ on the line when the light shines at a right angle to the line.

The squared distance from $\mathbf{y}$ to the point $t\,\mathbf{x}$ is

$$
\lVert\mathbf{y} - t\,\mathbf{x}\rVert^2
= \lVert\mathbf{y}\rVert^2 - 2t\,\mathbf{x}'\mathbf{y} + t^2\lVert\mathbf{x}\rVert^2
$$

This is a quadratic function of $t$ with a positive leading coefficient (when $\mathbf{x} \ne \mathbf{0}$), so it has a single minimum, where the derivative $-2\,\mathbf{x}'\mathbf{y} + 2t\lVert\mathbf{x}\rVert^2$ is zero. The minimizer is $t = \mathbf{x}'\mathbf{y}/\mathbf{x}'\mathbf{x}$.

**Theorem 1.19 (Projection onto a line).** Let $\mathbf{x} \ne \mathbf{0}$ and $\mathbf{y}$ be vectors in $\mathbb{R}^n$. Among all points on the line $\{t\,\mathbf{x} : t \in \mathbb{R}\}$, the one closest to $\mathbf{y}$ is

$$
\mathbf{p} = \frac{\mathbf{x}'\mathbf{y}}{\mathbf{x}'\mathbf{x}}\,\mathbf{x}
$$

Let $\mathbf{r} = \mathbf{y} - \mathbf{p}$ be the *residual*. Then:

1. $\mathbf{r}$ is orthogonal to $\mathbf{x}$, that is, $\mathbf{x}'\mathbf{r} = 0$.
2. $\lVert\mathbf{y}\rVert^2 = \lVert\mathbf{p}\rVert^2 + \lVert\mathbf{r}\rVert^2$.

*Proof.* The calculation above shows that $t = \mathbf{x}'\mathbf{y}/\mathbf{x}'\mathbf{x}$ minimizes the distance, so $\mathbf{p} = t\,\mathbf{x}$ is the closest point. For the first claim,

$$
\mathbf{x}'\mathbf{r} = \mathbf{x}'\mathbf{y} - t\,\mathbf{x}'\mathbf{x} = \mathbf{x}'\mathbf{y} - \mathbf{x}'\mathbf{y} = 0
$$

For the second, $\mathbf{y} = \mathbf{p} + \mathbf{r}$, so $\lVert\mathbf{y}\rVert^2 = \lVert\mathbf{p}\rVert^2 + 2\,\mathbf{p}'\mathbf{r} + \lVert\mathbf{r}\rVert^2$. Since $\mathbf{p} = t\,\mathbf{x}$, we have $\mathbf{p}'\mathbf{r} = t\,\mathbf{x}'\mathbf{r} = 0$, which removes the middle term.

$\square$

The second claim is the Pythagorean theorem: $\mathbf{p}$, $\mathbf{r}$, and $\mathbf{y}$ form a right triangle. The first claim says the closest point is the one where the segment to $\mathbf{y}$ meets the line at a right angle. We will see in Chapter 9 that this holds for projection onto any subspace, not only a line, and it is the geometric heart of least squares.

**Example 1.20.** Project $\mathbf{y} = (2, 3)'$ onto the line through $\mathbf{x} = (3, 1)'$. We have $\mathbf{x}'\mathbf{y} = 9$ and $\mathbf{x}'\mathbf{x} = 10$, so $t = 0.9$ and

$$
\mathbf{p} = 0.9\begin{bmatrix} 3 \\ 1 \end{bmatrix} = \begin{bmatrix} 2.7 \\ 0.9 \end{bmatrix},
\qquad
\mathbf{r} = \mathbf{y} - \mathbf{p} = \begin{bmatrix} -0.7 \\ 2.1 \end{bmatrix}
$$

Check the two claims. First, $\mathbf{x}'\mathbf{r} = 3(-0.7) + 1(2.1) = 0$. Second, $\lVert\mathbf{p}\rVert^2 = 7.29 + 0.81 = 8.1$ and $\lVert\mathbf{r}\rVert^2 = 0.49 + 4.41 = 4.9$, which add to $13 = 4 + 9 = \lVert\mathbf{y}\rVert^2$. Figure 1.4 draws the picture. The length of the shadow is $\lVert\mathbf{p}\rVert = \lvert\mathbf{x}'\mathbf{y}\rvert/\lVert\mathbf{x}\rVert = \lVert\mathbf{y}\rVert\lvert\cos\theta\rvert$, which is $\sqrt{8.1} \approx 2.846$ here.

![Figure 1.4. The projection $\mathbf{p}$ of $\mathbf{y} = (2, 3)'$ onto the line through $\mathbf{x} = (3, 1)'$. The residual $\mathbf{r} = \mathbf{y} - \mathbf{p}$ meets the line at a right angle, and $\mathbf{p}$ is the point of the line nearest to $\mathbf{y}$.](../figures/ch01/fig_1_4_projection.png)

### 1.5.1 Two Projections That Matter in Statistics

Two projections turn up so often that they are worth working out now.

**Example 1.21 (The mean is a projection).** Project $\mathbf{y}$ onto the line through $\mathbf{1}$. Here $\mathbf{1}'\mathbf{y} = y_1 + \cdots + y_n$ and $\mathbf{1}'\mathbf{1} = n$, so $t = \mathbf{1}'\mathbf{y}/n = \bar{y}$, and the projection is

$$
\mathbf{p} = \bar{y}\,\mathbf{1}
$$

The residual is $\mathbf{y} - \bar{y}\mathbf{1}$, the centered vector. So the mean is the weight in the projection onto the line of constant vectors, and centering a vector removes its shadow on that line. By Theorem 1.19, the mean $\bar{y}$ is also the constant $c$ that makes $\lVert\mathbf{y} - c\mathbf{1}\rVert^2$ as small as possible, which is why the mean is the natural single-number summary of a column. For the five scores, $\bar{y} = 68$.

The second projection takes up the original question. After centering, project $\mathbf{y}_c$ onto the line through $\mathbf{x}_c$. The weight is

$$
t = \frac{\mathbf{x}_c'\mathbf{y}_c}{\mathbf{x}_c'\mathbf{x}_c} = \frac{124}{30} \approx 4.133
$$

so the projection is $4.133\,\mathbf{x}_c = (-12.4, -8.267, 0, 4.133, 16.533)'$. In words, the best description of the centered scores as a multiple of the centered hours says that each additional hour of study goes with about 4.13 additional points. That weight is the slope $b_1$ of the least squares line $\text{score} \approx b_0 + b_1\,\text{hours}$ from Section 0.2.1: once we center both columns so the line passes through $(\bar{x}, \bar{y})$, the intercept $b_0 = \bar{y} - b_1\bar{x}$ is absorbed and only the slope remains (Chapter 10 derives both together). The squared length of the shadow compared with the squared length of $\mathbf{y}_c$ is

$$
\frac{\lVert\mathbf{p}\rVert^2}{\lVert\mathbf{y}_c\rVert^2} = \frac{(\mathbf{x}_c'\mathbf{y}_c)^2}{\lVert\mathbf{x}_c\rVert^2\lVert\mathbf{y}_c\rVert^2} = r_{xy}^2 = \cos^2\theta \approx \frac{4.133^2 \cdot 30}{614} \approx 0.835
$$

which equals $0.914^2$. So the squared correlation is the fraction of the squared length of the centered scores that lies along the direction of the centered hours: about 83.5% here.

```python
def project(y, x):
    """Projection of y onto the line through x, and the residual."""
    t = (x @ y) / (x @ x)
    p = t * x
    return p, y - p

x = np.array([3.0, 1.0])
y = np.array([2.0, 3.0])
p, res = project(y, x)
print(p, res, x @ res)
print(p @ p, res @ res, y @ y)

p_mean, res_mean = project(score, np.ones(5))
print(p_mean, res_mean)

p_c, res_c = project(sc, hc)
print(hc @ sc / (hc @ hc), p_c)
print(p_c @ p_c / (sc @ sc), r ** 2)
```

The function `project` is Theorem 1.19 in three lines. Its output reproduces Example 1.20, the mean as a projection, the slope $124/30$, and the identity between the shadow fraction and $r^2$.

---

## 1.6 Python Lab

This lab collects two things: a numerical check of the two inequalities, and the code that draws the four figures of the chapter.

### 1.6.1 Checking the Inequalities

A theorem is proved once, but a numerical check catches typing slips in code and builds trust. Draw 10,000 random pairs of vectors in $\mathbb{R}^5$ and confirm that the Cauchy-Schwarz and triangle inequalities hold for all of them.

```python
rng = np.random.default_rng(1)
slack_cs = []
slack_tri = []
for _ in range(10000):
    u = rng.normal(size=5)
    w = rng.normal(size=5)
    nu, nw = np.linalg.norm(u), np.linalg.norm(w)
    slack_cs.append(nu * nw - abs(u @ w))
    slack_tri.append(nu + nw - np.linalg.norm(u + w))
print(min(slack_cs) > 0, min(slack_tri) > 0)
print(min(slack_cs), min(slack_tri))
```

Both slacks are positive in every trial, as the theorems say. The smallest values are the closest calls: they are positive but not zero, because equality needs vectors along the same line, which random draws essentially never produce.

### 1.6.2 Drawing the Figures

The code below draws the four figures. The helper `arrow` draws a vector as an arrow, and `setup` makes an axis with equal scales so that angles look like angles.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

Path("figures/ch01").mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GRAY = "#1f77b4", "#d95f02", "#666666"


def arrow(ax, v, start=(0.0, 0.0), color=BLUE, label=None, ls="-",
          off=(0.1, 0.1)):
    tip = (start[0] + v[0], start[1] + v[1])
    ax.annotate("", xy=tip, xytext=start, arrowprops=dict(
        arrowstyle="-|>", color=color, lw=2, ls=ls, shrinkA=0, shrinkB=0))
    if label:
        ax.text(tip[0] + off[0], tip[1] + off[1], label, color=color,
                fontsize=12)


def setup(ax, xlim, ylim, title):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.grid(alpha=0.3)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("first entry")
    ax.set_ylabel("second entry")


# Figure 1.1: addition and scaling
a = np.array([3.0, 1.0])
b = np.array([1.0, 2.0])
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
setup(axes[0], (-1, 5), (-1, 4), "Addition")
arrow(axes[0], a, label="a")
arrow(axes[0], b, label="b", color=ORANGE)
arrow(axes[0], a, start=tuple(b), color=BLUE, ls="--")
arrow(axes[0], b, start=tuple(a), color=ORANGE, ls="--")
arrow(axes[0], a + b, label="a + b", color="black")
setup(axes[1], (-3, 5), (-2, 3), "Scalar multiples of x")
x2 = np.array([2.0, 1.0])
for c, col, off in [(2.0, BLUE, (0.1, 0.1)), (0.5, ORANGE, (-0.2, -0.5)),
                    (-1.0, GRAY, (-0.5, -0.5))]:
    arrow(axes[1], c * x2, color=col, label=f"{c:g}x", off=off)
arrow(axes[1], x2, color="black", label="x", off=(0.1, 0.1))
fig.tight_layout()
fig.savefig("figures/ch01/fig_1_1_add_scale.png", dpi=150)
plt.close(fig)

# Figure 1.2: what combinations reach
a = np.array([2.0, 1.0])
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
b = -2.0 * a
setup(axes[0], (-6, 6), (-4, 4), "Same line: reach only a line")
axes[0].plot([-6, 6], [-3, 3], color=GRAY, lw=6, alpha=0.25)
arrow(axes[0], a, label="a")
arrow(axes[0], b, label="b", color=ORANGE)
b = np.array([1.0, 3.0])
setup(axes[1], (-8, 12), (-10, 12), "Different directions: reach the plane")
w = np.arange(-3, 4)
pts = np.array([c1 * a + c2 * b for c1 in w for c2 in w])
axes[1].scatter(pts[:, 0], pts[:, 1], s=14, color=GRAY)
axes[1].scatter([4], [7], s=60, color=ORANGE, zorder=3)
arrow(axes[1], a, label="a")
arrow(axes[1], b, label="b", color=BLUE)
fig.tight_layout()
fig.savefig("figures/ch01/fig_1_2_reach.png", dpi=150)
plt.close(fig)

# Figure 1.3: sign of the dot product
x = np.array([3.0, 1.0])
cases = [("Acute: x'y = 9", np.array([2.0, 3.0])),
         ("Right angle: x'y = 0", np.array([-1.0, 3.0])),
         ("Obtuse: x'y = -8", np.array([-3.0, 1.0]))]
fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
for ax, (title, y) in zip(axes, cases):
    setup(ax, (-4, 4), (-2, 4), title)
    arrow(ax, x, label="x")
    arrow(ax, y, label="y", color=ORANGE)
fig.tight_layout()
fig.savefig("figures/ch01/fig_1_3_angles.png", dpi=150)
plt.close(fig)

# Figure 1.4: projection onto a line
y = np.array([2.0, 3.0])
p, res = project(y, x)
fig, ax = plt.subplots(figsize=(5.5, 4.8))
setup(ax, (-1, 5), (-1, 4), "Projection of y onto the line through x")
ax.plot([-1.5, 4.5], [-0.5, 1.5], color=GRAY, lw=6, alpha=0.25)
arrow(ax, x, label="x")
arrow(ax, y, label="y", color=ORANGE)
arrow(ax, p, label="p", color="black", off=(-0.1, -0.45))
arrow(ax, res, start=tuple(p), color=ORANGE, ls="--")
ax.text(p[0] - 0.55, p[1] + 1.0, "r", color=ORANGE, fontsize=12)
u = x / np.linalg.norm(x)
n = np.array([-u[1], u[0]])
sq = np.array([p, p + 0.2 * u, p + 0.2 * u + 0.2 * n, p + 0.2 * n])
ax.plot(sq[:, 0], sq[:, 1], color="black", lw=1)
fig.tight_layout()
fig.savefig("figures/ch01/fig_1_4_projection.png", dpi=150)
plt.close(fig)
```

Open the four PNG files in `figures/ch01/` and compare them with the claims in the text: the diagonal of the parallelogram in Figure 1.1, the line versus the plane in Figure 1.2, the three angle types in Figure 1.3, and the right angle at $\mathbf{p}$ in Figure 1.4.

---

## Exercises

### Math Exercises

#### Warm-Up

**1.1.** Let $\mathbf{x} = (2, -1, 3)'$ and $\mathbf{y} = (0, 4, -2)'$. Compute $\mathbf{x} + \mathbf{y}$, $3\mathbf{x} - 2\mathbf{y}$, $\lVert\mathbf{x}\rVert$, $\lVert\mathbf{y}\rVert$, and $\mathbf{x}'\mathbf{y}$.

**1.2.** Write $(5, -2, 7)'$ as a linear combination of $\mathbf{e}_1$, $\mathbf{e}_2$, $\mathbf{e}_3$. Then compute $2\mathbf{e}_1 - \mathbf{e}_3$ in $\mathbb{R}^3$.

**1.3.** Find the unit vector in the direction of $(2, -3, 6)'$.

**1.4.** Find the distance between $(1, 1, 1, 1)'$ and $(3, -1, 5, 1)'$.

**1.5.** Find the angle between $(1, 1)'$ and $(1, 0)'$, and the angle between $(1, 1, 0)'$ and $(0, 1, 1)'$.

**1.6.** Decide which of these pairs are orthogonal: (a) $(1, 2, -1)'$ and $(3, -1, 1)'$; (b) $(1, 1, 1)'$ and $(1, -1, 1)'$; (c) $(4, 0, -2)'$ and $(1, 5, 2)'$.

#### Core

**1.7.** Using only the entry-by-entry definitions, prove $c(\mathbf{x} + \mathbf{y}) = c\mathbf{x} + c\mathbf{y}$ and $(cd)\mathbf{x} = c(d\mathbf{x})$.

**1.8.** (Parallelogram law) Prove that $\lVert\mathbf{x} + \mathbf{y}\rVert^2 + \lVert\mathbf{x} - \mathbf{y}\rVert^2 = 2\lVert\mathbf{x}\rVert^2 + 2\lVert\mathbf{y}\rVert^2$. Say what this says about the diagonals and sides of a parallelogram.

**1.9.** Prove that $\mathbf{x}'\mathbf{y} = 0$ if and only if $\lVert\mathbf{x} + \mathbf{y}\rVert^2 = \lVert\mathbf{x}\rVert^2 + \lVert\mathbf{y}\rVert^2$. This is the Pythagorean theorem and its converse in $\mathbb{R}^n$.

**1.10.** (Polarization) Prove that $\mathbf{x}'\mathbf{y} = \tfrac{1}{4}\bigl(\lVert\mathbf{x} + \mathbf{y}\rVert^2 - \lVert\mathbf{x} - \mathbf{y}\rVert^2\bigr)$. What does the identity say about recovering dot products from lengths?

**1.11.** Let $\mathbf{x} = (1, 2, 2)'$ and $\mathbf{y} = (3, 0, 3)'$. Compute the projection $\mathbf{p}$ of $\mathbf{y}$ onto the line through $\mathbf{x}$ and the residual $\mathbf{r}$. Verify that $\mathbf{x}'\mathbf{r} = 0$ and that $\lVert\mathbf{y}\rVert^2 = \lVert\mathbf{p}\rVert^2 + \lVert\mathbf{r}\rVert^2$.

**1.12.** Show that the projection of $\mathbf{y}$ onto the line through $\mathbf{x}$ equals the projection onto the line through $c\,\mathbf{x}$, for any scalar $c \ne 0$. Explain in one sentence why this had to be true.

**1.13.** Let $\mathbf{y} = (3, 5, 6, 10)'$. Project $\mathbf{y}$ onto $\mathbf{1}$ in $\mathbb{R}^4$ and find the residual. Check that the residual entries sum to zero.

**1.14.** Show that the entries of every centered vector sum to zero, and that centering a centered vector changes nothing.

**1.15.** Let $a$ and $b$ be scalars with $a \ne 0$, and let $\mathbf{x}$ be a vector with at least two different entries. Show that the centered version of $a\mathbf{x} + b\mathbf{1}$ is $a\,\mathbf{x}_c$. Use this to show that the correlation between $\mathbf{x}$ and $a\mathbf{x} + b\mathbf{1}$ is $+1$ if $a > 0$ and $-1$ if $a < 0$.

**1.16.** Show that $r_{xy} = \pm 1$ exactly when the centered vectors $\mathbf{x}_c$ and $\mathbf{y}_c$ are scalar multiples of each other (both nonzero).

#### Stretch

**1.17.** (Reverse triangle inequality) Prove that $\bigl\lvert\lVert\mathbf{x}\rVert - \lVert\mathbf{y}\rVert\bigr\rvert \le \lVert\mathbf{x} - \mathbf{y}\rVert$.

**1.18.** Show that the distance from $\mathbf{y}$ to the line through $\mathbf{x}$ equals $\lVert\mathbf{y}\rVert\sin\theta$, where $\theta$ is the angle between them. Compute it for $\mathbf{x} = (3, 1)'$ and $\mathbf{y} = (2, 3)'$ and compare with Example 1.20.

**1.19.** Let $\mathbf{x}_1, \dots, \mathbf{x}_k$ be nonzero vectors that are mutually orthogonal ($\mathbf{x}_i'\mathbf{x}_j = 0$ for $i \ne j$). Show that if $c_1\mathbf{x}_1 + \cdots + c_k\mathbf{x}_k = \mathbf{0}$, then every $c_j = 0$. (In Chapter 6 this is the statement that orthogonal nonzero vectors are linearly independent.)

**1.20.** (The mean as a minimizer) For $\mathbf{y} \in \mathbb{R}^n$ show that $\sum_{i=1}^n (y_i - c)^2$ is smallest when $c = \bar{y}$. Give two proofs: one using Theorem 1.19 and one using calculus.

**1.21.** Find vectors $\mathbf{x}, \mathbf{y} \in \mathbb{R}^3$ with $r_{xy} = 1$ whose uncentered cosine $\mathbf{x}'\mathbf{y}/(\lVert\mathbf{x}\rVert\lVert\mathbf{y}\rVert)$ is strictly less than 1, and explain the gap.

**1.22.** Let $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$ and let $\mathbf{w} = \mathbf{x} + \mathbf{y}$. Show that $\mathbf{w}_c = \mathbf{x}_c + \mathbf{y}_c$, and deduce that the sample variance of $\mathbf{w}$ equals $s_x^2 + s_y^2 + 2s_{xy}$.

### Coding Exercises

**1.C1.** Draw 10,000 random pairs of vectors in $\mathbb{R}^3$ with `rng.normal`, using seed 7. Compute the angle between each pair. Print the mean angle in degrees and the smallest and largest angle. Then repeat with vectors in $\mathbb{R}^2$ and in $\mathbb{R}^{50}$ and compare the spread of the angles. What happens to the spread as the dimension grows?

**1.C2.** Write a function `angle(x, y)` that returns the angle in degrees between two vectors, and test it on the pairs in Exercise 1.5. Add a line that guards against a cosine slightly above 1 or below $-1$ from rounding (use `np.clip`), and explain in a comment why this can occur.

**1.C3.** Reproduce Figure 1.4 for $\mathbf{y} = (2, 3)'$ rotated through angles from $0^\circ$ to $180^\circ$ in steps of $15^\circ$ (keeping its length). For each angle, compute the projection onto the line through $\mathbf{x} = (3, 1)'$ and plot the signed weight $t$ against the angle. State what the curve shows and which formula from the chapter explains it.

**1.C4.** Simulate $n = 200$ pairs from a population in which the true correlation is 0.6, using seed 11 (draw $\mathbf{x}$ as standard normal, then $\mathbf{y} = 0.6\,\mathbf{x} + 0.8\,\mathbf{z}$ with $\mathbf{z}$ standard normal). Compute the sample correlation as the cosine of the centered vectors and with `np.corrcoef`, and show that they agree. Then add 50 to every entry of both vectors and compute the uncentered cosine before and after the shift. What happens, and why?

---

## What Comes Next

This chapter treated vectors one at a time and in small families. Chapter 2 introduces the object that organizes whole families of vectors: the matrix. A matrix is a table of numbers, a list of columns, and a function that turns vectors into vectors, and the dot product of this chapter becomes the rule for multiplying a row by a column. In Chapter 3 we return to the question of Section 1.2.2, which weights reach a given target, as the problem of solving a linear system.
