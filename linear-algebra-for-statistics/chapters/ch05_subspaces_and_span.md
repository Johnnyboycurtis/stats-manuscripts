# Chapter 5: Subspaces and Span

Chapter 1 left a question open, and Chapters 3 and 4 focused on square, invertible systems where $\mathbf{A}\mathbf{x} = \mathbf{b}$ has one exact solution. In regression, however, a design matrix $\mathbf{X}$ is usually tall and rectangular, so $\mathbf{X}\mathbf{w} = \mathbf{y}$ almost never holds exactly. Given the columns of $\mathbf{X}$, which vectors can you reach by adding and scaling them? A choice of weights $\mathbf{w}$ produces the fitted values $\mathbf{X}\mathbf{w}$, a combination of those columns. The set of all fitted values the model can produce is the set of vectors reachable from the columns. What shape does that set have, and what does it mean when the observed response lies outside it?

This chapter gives these sets a name and a few working rules. The sets that arise (lines and planes through the origin, and their higher-dimensional cousins) are called subspaces, and a short test decides whether a set is one. The set reached by a list of vectors is their span. Two subspaces come with every matrix: the column space, which collects everything the matrix can output, and the null space, which collects every input the matrix sends to zero. We compute the null space by elimination, by hand and in code, and see why it answers a statistical question: when do two different sets of regression weights give exactly the same fitted values? We close by combining subspaces through intersections and sums.

From Chapter 1 we use vectors, linear combinations, and the dot product. From Chapter 2 we use the fact that $\mathbf{A}\mathbf{x}$ is a combination of the columns of $\mathbf{A}$ with the entries of $\mathbf{x}$ as weights, and that the columns of $\mathbf{A}\mathbf{B}$ are $\mathbf{A}$ times the columns of $\mathbf{B}$. From Chapter 3 we use row reduction to the reduced row echelon form, pivots, free variables, and the fact that each row operation is multiplication by an invertible elementary matrix. Chapter 6 turns the informal word "size of a subspace" into dimension. Here we use pictures and counts of free variables.

> **Chapter at a Glance**
>
> - **Subspaces (§5.1):** A set of vectors is a subspace when it contains $\mathbf{0}$ and is closed under addition and scaling. Planes and lines through the origin pass the test, and planes that miss the origin do not.
> - **Span (§5.2):** The span of some vectors is the set of all their linear combinations. It is the smallest subspace containing them.
> - **Column space and null space (§5.3):** $\mathcal{C}(\mathbf{A})$ is every vector $\mathbf{A}\mathbf{x}$ can equal, and $\mathcal{N}(\mathbf{A})$ is every $\mathbf{x}$ with $\mathbf{A}\mathbf{x} = \mathbf{0}$. Elimination finds $\mathcal{N}(\mathbf{A})$, and the solutions of $\mathbf{A}\mathbf{x} = \mathbf{b}$ form a shifted copy of it.
> - **Intersections and sums (§5.4):** $\mathcal{S} \cap \mathcal{T}$ and $\mathcal{S} + \mathcal{T}$ are again subspaces. Two planes through the origin in $\mathbb{R}^3$ meet in a line and together reach all of $\mathbb{R}^3$.
> - **Lab (§5.5):** Planes and lines in three dimensions with `matplotlib`, and numerical checks of the theorems.

---

## 5.1 Vector Spaces of Columns, and Subspaces: The Three-Line Test

Start with a picture. Take the plane in $\mathbb{R}^3$ made of all points $(x_1, x_2, x_3)'$ with $x_3 = x_1 + x_2$. It passes through the origin, and it is flat and unbounded. Pick two points on it, say $(1, 0, 1)'$ and $(0, 1, 1)'$. Their sum $(1, 1, 2)'$ is on the plane, since $2 = 1 + 1$. Triple the first point and you get $(3, 0, 3)'$, still on the plane. Now slide the plane up by one unit, so it is the set $x_3 = x_1 + x_2 + 1$. It no longer contains the origin, and the sum of two of its points leaves it: $(1, 0, 2)'$ and $(0, 1, 2)'$ lie on the shifted plane, but their sum $(1, 1, 4)'$ has $4 \ne 1 + 1 + 1$. Figure 5.1 shows both planes.

![Figure 5.1. Left: a plane through the origin. The sum of two vectors in the plane stays in the plane. Right: the same plane shifted up by one unit. It misses the origin, and the sum of two of its points (the open circle) lies off the plane.](../figures/ch05/fig_5_1_planes.png)

The plane through the origin is a good place to do linear algebra, because combining vectors inside it never takes you out. The shifted plane is not, because it fails that requirement. We want a precise statement of the requirement.

> **Recall.** A plane through the origin in $\mathbb{R}^3$ is the set of points $(x_1, x_2, x_3)'$ with $a_1x_1 + a_2x_2 + a_3x_3 = 0$, where $a_1, a_2, a_3$ are not all zero. Shifting the plane away from the origin changes the right-hand side from $0$ to a nonzero number.

### 5.1.1 The Definition

The space $\mathbb{R}^n$ of Chapter 1 obeys the eight rules of Theorem 1.4 in that chapter. We call it the *vector space of columns* with $n$ entries. A subspace is a part of $\mathbb{R}^n$ that is complete enough to use on its own.

**Definition 5.1 (Subspace).** A set $\mathcal{S}$ of vectors in $\mathbb{R}^n$ is a *subspace* of $\mathbb{R}^n$ if it passes the *three-line test*:

1. $\mathbf{0} \in \mathcal{S}$.
2. If $\mathbf{u}, \mathbf{v} \in \mathcal{S}$, then $\mathbf{u} + \mathbf{v} \in \mathcal{S}$. (We say $\mathcal{S}$ is *closed under addition*.)
3. If $\mathbf{u} \in \mathcal{S}$ and $c$ is a scalar, then $c\,\mathbf{u} \in \mathcal{S}$. (We say $\mathcal{S}$ is *closed under scaling*.)

Checking "nonempty" in place of line 1 gives the same test, since a nonempty set closed under scaling contains $0\,\mathbf{u} = \mathbf{0}$. Two subspaces are always present in $\mathbb{R}^n$: $\{\mathbf{0}\}$ and $\mathbb{R}^n$ itself.

The word "subspace" is earned by the next result: a subspace is a vector space in its own right, so every rule from Chapter 1 continues to hold inside it.

**Theorem 5.2 (A subspace obeys the rules of vector arithmetic).** Let $\mathcal{S}$ be a subspace of $\mathbb{R}^n$. Then adding and scaling vectors of $\mathcal{S}$ never leaves $\mathcal{S}$, the zero vector and the vector $(-1)\mathbf{x}$ belong to $\mathcal{S}$ for every $\mathbf{x} \in \mathcal{S}$, and the eight rules of Theorem 1.4 hold for vectors in $\mathcal{S}$.

*Proof.* Lines 2 and 3 say that sums and scalar multiples stay in $\mathcal{S}$. Line 1 puts $\mathbf{0}$ in $\mathcal{S}$, and line 3 with $c = -1$ puts $(-1)\mathbf{x}$ in $\mathcal{S}$. The eight rules hold for all vectors of $\mathbb{R}^n$, hence for those of $\mathcal{S}$, and every vector that appears in a rule stays in $\mathcal{S}$.

$\square$

**Example 5.3 (The plane through the origin is a subspace).** Let $\mathcal{S} = \{\mathbf{x} \in \mathbb{R}^3 : x_3 = x_1 + x_2\}$.

1. For $\mathbf{x} = \mathbf{0}$ the equation reads $0 = 0 + 0$, so $\mathbf{0} \in \mathcal{S}$.
2. If $u_3 = u_1 + u_2$ and $v_3 = v_1 + v_2$, then $u_3 + v_3 = (u_1 + v_1) + (u_2 + v_2)$, so $\mathbf{u} + \mathbf{v} \in \mathcal{S}$.
3. If $u_3 = u_1 + u_2$, then $c\,u_3 = c\,u_1 + c\,u_2$, so $c\,\mathbf{u} \in \mathcal{S}$.

All three lines hold, so $\mathcal{S}$ is a subspace. The same steps work for any equation $a_1x_1 + a_2x_2 + a_3x_3 = 0$ with a zero right-hand side. With a nonzero right-hand side, line 1 fails at once.

The lines of the test are independent of each other: a set can pass some and fail others, as four sets in $\mathbb{R}^2$ show.

**Example 5.4 (Sets that pass and fail).** In $\mathbb{R}^2$ consider

- (a) the line $\mathcal{L}_1 = \{\mathbf{x} : x_2 = x_1/2\}$,
- (b) the line $\mathcal{L}_2 = \{\mathbf{x} : x_2 = x_1/2 + 1\}$,
- (c) the first quadrant $\mathcal{Q} = \{\mathbf{x} : x_1 \ge 0,\ x_2 \ge 0\}$,
- (d) the union $\mathcal{K}$ of the two coordinate axes, $\{\mathbf{x} : x_1x_2 = 0\}$.

Set (a) passes by the same argument as Example 5.3. Set (b) fails line 1, because $\mathbf{0}$ gives $0 \ne 0/2 + 1$. Set (c) contains $\mathbf{0}$ and is closed under addition, but it fails line 3: $(1, 1)'$ is in $\mathcal{Q}$ while $(-1)(1, 1)' = (-1, -1)'$ is not. Set (d) contains $\mathbf{0}$ and is closed under scaling, but it fails line 2: $(1, 0)'$ and $(0, 1)'$ are in $\mathcal{K}$ while their sum $(1, 1)'$ is not. A single counterexample is enough to show that a line of the test fails.

Because a subspace is closed under both operations, it is closed under every linear combination, which is the form in which we use it from now on.

**Lemma 5.5 (Closed under combinations).** If $\mathcal{S}$ is a subspace and $\mathbf{v}_1, \dots, \mathbf{v}_k \in \mathcal{S}$, then every linear combination $c_1\mathbf{v}_1 + \cdots + c_k\mathbf{v}_k$ lies in $\mathcal{S}$.

*Proof.* We use induction on $k$. For $k = 1$, the vector $c_1\mathbf{v}_1$ is in $\mathcal{S}$ by line 3. Suppose the claim holds for $k - 1$ vectors. Then $\mathbf{w} = c_1\mathbf{v}_1 + \cdots + c_{k-1}\mathbf{v}_{k-1}$ is in $\mathcal{S}$, and $c_k\mathbf{v}_k$ is in $\mathcal{S}$ by line 3, so their sum $\mathbf{w} + c_k\mathbf{v}_k$ is in $\mathcal{S}$ by line 2.

$\square$

### 5.1.2 Subspaces of the Plane and of Space

The pictures suggest a complete list. The subspaces of $\mathbb{R}^2$ are $\{\mathbf{0}\}$, the lines through the origin, and $\mathbb{R}^2$. The subspaces of $\mathbb{R}^3$ are $\{\mathbf{0}\}$, the lines through the origin, the planes through the origin, and $\mathbb{R}^3$. Chapter 6 proves that the list is complete, after it defines dimension, and Exercise 5.20 does $\mathbb{R}^2$ directly. Curves, disks, quadrants, and flat sets that miss the origin are all absent.

### 5.1.3 A Statistical Example: Centered Vectors

**Example 5.6 (Constant vectors and centered vectors).** Fix $n$ and look in $\mathbb{R}^n$ at two sets. The constant vectors $\{c\,\mathbf{1} : c \in \mathbb{R}\}$ form a subspace, the line through the origin along $\mathbf{1}$: it contains $\mathbf{0} = 0\cdot\mathbf{1}$, and $c\,\mathbf{1} + d\,\mathbf{1} = (c + d)\mathbf{1}$ and $d\,(c\,\mathbf{1}) = (dc)\mathbf{1}$ are constant.

The second set is $\mathcal{T} = \{\mathbf{x} \in \mathbb{R}^n : \mathbf{1}'\mathbf{x} = 0\}$, the vectors whose entries sum to zero. Every centered vector has entries that sum to zero (Chapter 1), and a vector whose entries sum to zero has mean $0$ and equals its own centered version. So $\mathcal{T}$ is exactly the set of centered vectors. It is a subspace: $\mathbf{1}'\mathbf{0} = 0$, and if $\mathbf{1}'\mathbf{u} = 0$ and $\mathbf{1}'\mathbf{v} = 0$, then $\mathbf{1}'(\mathbf{u} + \mathbf{v}) = 0$ and $\mathbf{1}'(c\,\mathbf{u}) = 0$. For $n = 3$ it is the plane $x_1 + x_2 + x_3 = 0$. The set of vectors with mean $5$, on the other hand, does not contain $\mathbf{0}$ and is not a subspace. Centering moves a vector into $\mathcal{T}$, and we return to $\mathcal{T}$ in Section 5.4.

---

## 5.2 Linear Combinations and Spans

Section 1.2 defined a linear combination and asked what the combinations of given vectors can reach. Now we give the reachable set a name.

**Definition 5.7 (Span).** The *span* of vectors $\mathbf{v}_1, \dots, \mathbf{v}_k$ in $\mathbb{R}^n$ is the set of all their linear combinations,

$$
\operatorname{span}\{\mathbf{v}_1, \dots, \mathbf{v}_k\} = \{c_1\mathbf{v}_1 + \cdots + c_k\mathbf{v}_k : c_1, \dots, c_k \in \mathbb{R}\}
$$

If $\mathcal{S} = \operatorname{span}\{\mathbf{v}_1, \dots, \mathbf{v}_k\}$, we say that the vectors *span* $\mathcal{S}$, or that they form a *spanning set* for $\mathcal{S}$.

The span of one nonzero vector is the line through the origin along it. The span of two vectors that do not lie on a common line is a plane through the origin. These are the two cases of Figure 1.2 in Chapter 1, now with a name.

**Theorem 5.8 (A span is the smallest subspace containing its vectors).** Let $\mathbf{v}_1, \dots, \mathbf{v}_k \in \mathbb{R}^n$. Then:

1. $\operatorname{span}\{\mathbf{v}_1, \dots, \mathbf{v}_k\}$ is a subspace of $\mathbb{R}^n$ and contains each $\mathbf{v}_i$.
2. Every subspace of $\mathbb{R}^n$ that contains $\mathbf{v}_1, \dots, \mathbf{v}_k$ contains $\operatorname{span}\{\mathbf{v}_1, \dots, \mathbf{v}_k\}$.

*Proof.* For the first claim, write $\mathcal{S}$ for the span and run the three-line test. Taking every weight equal to $0$ gives $\mathbf{0} \in \mathcal{S}$. If $\mathbf{u} = \sum_i c_i\mathbf{v}_i$ and $\mathbf{w} = \sum_i d_i\mathbf{v}_i$, then $\mathbf{u} + \mathbf{w} = \sum_i (c_i + d_i)\mathbf{v}_i$, which is a combination of the $\mathbf{v}_i$, and $a\,\mathbf{u} = \sum_i (a\,c_i)\mathbf{v}_i$ is also one. Each $\mathbf{v}_j$ is in $\mathcal{S}$ by taking $c_j = 1$ and all other weights $0$. For the second claim, let $\mathcal{T}$ be any subspace containing $\mathbf{v}_1, \dots, \mathbf{v}_k$. By Lemma 5.5 every linear combination of the $\mathbf{v}_i$ lies in $\mathcal{T}$, so $\mathcal{S} \subseteq \mathcal{T}$.

$\square$

**Example 5.9 (The plane as a span; testing membership).** Let $\mathbf{v}_1 = (1, 0, 1)'$ and $\mathbf{v}_2 = (0, 1, 1)'$. We claim that $\operatorname{span}\{\mathbf{v}_1, \mathbf{v}_2\}$ is the plane $\mathcal{S}$ of Example 5.3, where $x_3 = x_1 + x_2$. A combination is $c_1\mathbf{v}_1 + c_2\mathbf{v}_2 = (c_1, c_2, c_1 + c_2)'$, whose third entry is the sum of the first two, so the span lies in $\mathcal{S}$. Conversely, a point of $\mathcal{S}$ has the form $(x_1, x_2, x_1 + x_2)' = x_1\mathbf{v}_1 + x_2\mathbf{v}_2$, so it is in the span. The two sets are equal.

To decide whether $\mathbf{b}$ is in a span, we ask whether weights exist with $c_1\mathbf{v}_1 + c_2\mathbf{v}_2 = \mathbf{b}$. By Chapter 2 the left side is the matrix $[\mathbf{v}_1\ \mathbf{v}_2]$ times the weights, so this is a linear system, and elimination decides it. For $\mathbf{b} = (2, 3, 5)'$:

$$
\begin{bmatrix} 1 & 0 & 2 \\ 0 & 1 & 3 \\ 1 & 1 & 5 \end{bmatrix}
\xrightarrow{R_3 - R_1}
\begin{bmatrix} 1 & 0 & 2 \\ 0 & 1 & 3 \\ 0 & 1 & 3 \end{bmatrix}
\xrightarrow{R_3 - R_2}
\begin{bmatrix} 1 & 0 & 2 \\ 0 & 1 & 3 \\ 0 & 0 & 0 \end{bmatrix}
$$

The system is consistent with $c_1 = 2$ and $c_2 = 3$, so $\mathbf{b} = 2\mathbf{v}_1 + 3\mathbf{v}_2$ is in the span. For $\mathbf{b} = (2, 3, 4)'$ the same steps end with the row $\begin{bmatrix} 0 & 0 & -1 \end{bmatrix}$, which says $0 = -1$, so $(2, 3, 4)'$ is not in the span. This agrees with the plane equation: $5 = 2 + 3$ but $4 \ne 2 + 3$.

In code we use the library least squares routine (Chapter 10 explains it) as a black box: it returns the weights whose combination is nearest to $\mathbf{b}$, and $\mathbf{b}$ is in the span exactly when that combination reaches $\mathbf{b}$.

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)


def in_span(V, b):
    """True when b is a linear combination of the columns of V."""
    w = np.linalg.lstsq(V, b, rcond=None)[0]
    return bool(np.allclose(V @ w, b))


V = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
print(in_span(V, np.array([2.0, 3.0, 5.0])))
print(in_span(V, np.array([2.0, 3.0, 4.0])))


def same_span(P, Q):
    """True when the columns of P and Q span the same subspace."""
    return (all(in_span(P, q) for q in Q.T)
            and all(in_span(Q, p) for p in P.T))
```

The first call prints `True` and the second `False`, matching the elimination. The function `same_span` is used later. Different lists of vectors can have the same span, and the second claim of Theorem 5.8 is how we compare them.

**Theorem 5.10 (Comparing spans).** Let $\mathbf{v}_1, \dots, \mathbf{v}_k$ and $\mathbf{w}_1, \dots, \mathbf{w}_l$ be vectors in $\mathbb{R}^n$. Then $\operatorname{span}\{\mathbf{v}_1, \dots, \mathbf{v}_k\} \subseteq \operatorname{span}\{\mathbf{w}_1, \dots, \mathbf{w}_l\}$ if and only if every $\mathbf{v}_i$ is in $\operatorname{span}\{\mathbf{w}_1, \dots, \mathbf{w}_l\}$. Consequently the two spans are equal if and only if each list lies in the span of the other.

*Proof.* Write $\mathcal{S}_1$ and $\mathcal{S}_2$ for the span of the $\mathbf{v}$'s and the span of the $\mathbf{w}$'s. If $\mathcal{S}_1 \subseteq \mathcal{S}_2$, then each $\mathbf{v}_i$ lies in $\mathcal{S}_1$ by Theorem 5.8, hence in $\mathcal{S}_2$. Conversely, suppose every $\mathbf{v}_i$ is in $\mathcal{S}_2$. By Theorem 5.8, $\mathcal{S}_2$ is a subspace that contains $\mathbf{v}_1, \dots, \mathbf{v}_k$, so it contains their span $\mathcal{S}_1$.

$\square$

**Example 5.11 (Adding a vector to a list).** Keep $\mathbf{v}_1 = (1, 0, 1)'$ and $\mathbf{v}_2 = (0, 1, 1)'$, and add $\mathbf{v}_3 = (1, 2, 3)'$. Since $\mathbf{v}_3 = \mathbf{v}_1 + 2\mathbf{v}_2$, the new vector is in the plane already, and by Theorem 5.10 the span of the three vectors equals the span of the first two: still the plane. Adding $\mathbf{v}_3$ gave no new reach. Now add $\mathbf{v}_4 = (0, 0, 1)'$ instead. It is not in the plane, since $1 \ne 0 + 0$, and any $\mathbf{x} \in \mathbb{R}^3$ can be written as

$$
\mathbf{x} = x_1\mathbf{v}_1 + x_2\mathbf{v}_2 + (x_3 - x_1 - x_2)\,\mathbf{v}_4
$$

(the third entry is $x_1 + x_2 + x_3 - x_1 - x_2 = x_3$). So $\operatorname{span}\{\mathbf{v}_1, \mathbf{v}_2, \mathbf{v}_4\} = \mathbb{R}^3$. A vector off the plane enlarges the span, and a vector on it does not (Figure 5.2).

![Figure 5.2. Left: the span of $\mathbf{v}_1$ and $\mathbf{v}_2$ is a plane, drawn with the points $c_1\mathbf{v}_1 + c_2\mathbf{v}_2$ for whole-number weights from $-1$ to $2$, and $\mathbf{v}_3 = \mathbf{v}_1 + 2\mathbf{v}_2$ lies in it. Right: the vector $\mathbf{v}_4$ sticks out of the plane, and adding it to the list lets the span fill all of space.](../figures/ch05/fig_5_2_span.png)

A spanning set can contain vectors that add nothing, as $\mathbf{v}_3$ did. Chapter 6 gives the precise language (linear independence, basis) for trimming a spanning set to the vectors that matter.

---

## 5.3 The Column Space and the Null Space of a Matrix

Every matrix carries two subspaces, one among its outputs and one among its inputs. Let $\mathbf{A}$ be $m \times n$, so it takes $\mathbf{x}$ in $\mathbb{R}^n$ to $\mathbf{A}\mathbf{x}$ in $\mathbb{R}^m$.

### 5.3.1 The Column Space

> **Recall.** The product $\mathbf{A}\mathbf{x}$ equals $x_1\mathbf{a}_{\ast 1} + x_2\mathbf{a}_{\ast 2} + \cdots + x_n\mathbf{a}_{\ast n}$, the combination of the columns of $\mathbf{A}$ with the entries of $\mathbf{x}$ as weights.

**Definition 5.12 (Column space).** The *column space* of an $m \times n$ matrix $\mathbf{A}$ is the span of its columns,

$$
\mathcal{C}(\mathbf{A}) = \operatorname{span}\{\mathbf{a}_{\ast 1}, \dots, \mathbf{a}_{\ast n}\} \subseteq \mathbb{R}^m
$$

By Theorem 5.8 it is a subspace of $\mathbb{R}^m$. By the recall above, it is also the set of all outputs, $\mathcal{C}(\mathbf{A}) = \{\mathbf{A}\mathbf{x} : \mathbf{x} \in \mathbb{R}^n\}$. The column space is the answer to a question we have asked since Chapter 1: which right-hand sides can the system $\mathbf{A}\mathbf{x} = \mathbf{b}$ reach?

**Theorem 5.13 (Solvability).** The system $\mathbf{A}\mathbf{x} = \mathbf{b}$ has a solution if and only if $\mathbf{b} \in \mathcal{C}(\mathbf{A})$.

*Proof.* A vector $\mathbf{x}$ solves the system exactly when $x_1\mathbf{a}_{\ast 1} + \cdots + x_n\mathbf{a}_{\ast n} = \mathbf{b}$. Such weights exist exactly when $\mathbf{b}$ is a linear combination of the columns, that is, when $\mathbf{b}$ is in their span.

$\square$

**Example 5.14 (Reachable fitted values for three students).** This is the regression thread. Three students studied for $1$, $2$, and $4$ hours, and we fit a line to their scores with an intercept and a slope. The design matrix has a column of ones and a column of hours,

$$
\mathbf{X} = \begin{bmatrix} 1 & 1 \\ 1 & 2 \\ 1 & 4 \end{bmatrix}
$$

and weights $\mathbf{w} = (w_1, w_2)'$ give fitted values $\mathbf{X}\mathbf{w} = w_1\mathbf{1} + w_2\mathbf{x}$ with $\mathbf{x} = (1, 2, 4)'$. The reachable fitted values form $\mathcal{C}(\mathbf{X})$, a plane through the origin in $\mathbb{R}^3$. To find its equation, eliminate on $[\mathbf{X} \mid \mathbf{b}]$ with the entries of $\mathbf{b}$ kept as symbols:

$$
\begin{bmatrix} 1 & 1 & b_1 \\ 1 & 2 & b_2 \\ 1 & 4 & b_3 \end{bmatrix}
\xrightarrow{\substack{R_2 - R_1 \\ R_3 - R_1}}
\begin{bmatrix} 1 & 1 & b_1 \\ 0 & 1 & b_2 - b_1 \\ 0 & 3 & b_3 - b_1 \end{bmatrix}
\xrightarrow{R_3 - 3R_2}
\begin{bmatrix} 1 & 1 & b_1 \\ 0 & 1 & b_2 - b_1 \\ 0 & 0 & b_3 - 3b_2 + 2b_1 \end{bmatrix}
$$

The system is consistent exactly when the last entry is zero, so $\mathcal{C}(\mathbf{X})$ is the plane $2b_1 - 3b_2 + b_3 = 0$. The columns satisfy it: $2 - 3 + 1 = 0$ for $\mathbf{1}$ and $2 - 6 + 4 = 0$ for $\mathbf{x}$. Suppose the three scores are $\mathbf{y} = (3, 5, 4)'$ (made-up numbers). Then $2\cdot 3 - 3\cdot 5 + 4 = -5 \ne 0$, so $\mathbf{y}$ is off the plane and no line fits all three points exactly (Figure 5.3). Chapters 9 and 10 find the point of the plane nearest to $\mathbf{y}$, which is least squares.

![Figure 5.3. The column space of the $3 \times 2$ design matrix is a plane through the origin, spanned by the arrows $\mathbf{1}$ and $\mathbf{x}$. The score vector $\mathbf{y}$ is off the plane, so no weights reproduce it exactly. The dashed segment joins $\mathbf{y}$ to the point of the plane directly above it.](../figures/ch05/fig_5_3_column_space.png)

Products of matrices have column spaces that cannot grow.

**Theorem 5.15 (Column space of a product).** If $\mathbf{A}$ is $m \times n$ and $\mathbf{B}$ is $n \times p$, then $\mathcal{C}(\mathbf{A}\mathbf{B}) \subseteq \mathcal{C}(\mathbf{A})$.

*Proof.* Column $j$ of $\mathbf{A}\mathbf{B}$ is $\mathbf{A}$ times column $j$ of $\mathbf{B}$, a combination of the columns of $\mathbf{A}$. So $\mathcal{C}(\mathbf{A})$ contains every column of $\mathbf{A}\mathbf{B}$, and by Theorem 5.8 it contains their span.

$\square$

Multiplying on the right by $\mathbf{B}$ recombines the columns of $\mathbf{A}$, and recombining cannot reach anything new. Chapter 7 uses this fact to bound the rank of a product.

### 5.3.2 The Null Space

The second subspace lives among the inputs.

**Definition 5.16 (Null space).** The *null space* of an $m \times n$ matrix $\mathbf{A}$ is the set of vectors that $\mathbf{A}$ sends to zero,

$$
\mathcal{N}(\mathbf{A}) = \{\mathbf{x} \in \mathbb{R}^n : \mathbf{A}\mathbf{x} = \mathbf{0}\}
$$

The vector $\mathbf{0}$ is always in $\mathcal{N}(\mathbf{A})$, because $\mathbf{A}\mathbf{0} = \mathbf{0}$. A nonzero vector in $\mathcal{N}(\mathbf{A})$ is a set of weights that combines the columns of $\mathbf{A}$ into zero. It is also a vector orthogonal to every row of $\mathbf{A}$, since entry $i$ of $\mathbf{A}\mathbf{x}$ is the dot product of row $i$ with $\mathbf{x}$.

**Theorem 5.17 (The null space is a subspace).** For every $m \times n$ matrix $\mathbf{A}$, the set $\mathcal{N}(\mathbf{A})$ is a subspace of $\mathbb{R}^n$.

*Proof.* We run the three-line test. First, $\mathbf{A}\mathbf{0} = \mathbf{0}$, so $\mathbf{0} \in \mathcal{N}(\mathbf{A})$. Second, if $\mathbf{A}\mathbf{u} = \mathbf{0}$ and $\mathbf{A}\mathbf{v} = \mathbf{0}$, then $\mathbf{A}(\mathbf{u} + \mathbf{v}) = \mathbf{A}\mathbf{u} + \mathbf{A}\mathbf{v} = \mathbf{0}$. Third, $\mathbf{A}(c\,\mathbf{u}) = c\,\mathbf{A}\mathbf{u} = \mathbf{0}$. Here we used that the matrix-vector product respects sums and scalar multiples, which follows from the entry-by-entry definition.

$\square$

For an $m \times n$ matrix, $\mathcal{C}(\mathbf{A})$ is in $\mathbb{R}^m$ and $\mathcal{N}(\mathbf{A})$ is in $\mathbb{R}^n$. Chapter 7 adds the row space and the left null space and shows how the four fit together.

### 5.3.3 Computing the Null Space by Elimination

> **Recall.** Row reduction brings a matrix $\mathbf{A}$ to its reduced row echelon form $\operatorname{rref}(\mathbf{A})$. A column of $\operatorname{rref}(\mathbf{A})$ that contains the leading 1 of a row is a pivot column, and the other columns are free columns. Setting the free variables to chosen values and solving for the pivot variables gives the solutions of $\operatorname{rref}(\mathbf{A})\mathbf{x} = \mathbf{0}$.

Take the $3 \times 4$ matrix

$$
\mathbf{A} = \begin{bmatrix} 1 & 2 & 1 & 3 \\ 2 & 4 & 3 & 8 \\ 1 & 2 & 2 & 5 \end{bmatrix}
$$

and look for all $\mathbf{x} \in \mathbb{R}^4$ with $\mathbf{A}\mathbf{x} = \mathbf{0}$. A zero right-hand side stays zero under row operations, so we reduce $\mathbf{A}$ alone:

$$
\begin{bmatrix} 1 & 2 & 1 & 3 \\ 2 & 4 & 3 & 8 \\ 1 & 2 & 2 & 5 \end{bmatrix}
\xrightarrow{\substack{R_2 - 2R_1 \\ R_3 - R_1}}
\begin{bmatrix} 1 & 2 & 1 & 3 \\ 0 & 0 & 1 & 2 \\ 0 & 0 & 1 & 2 \end{bmatrix}
\xrightarrow{R_3 - R_2}
\begin{bmatrix} 1 & 2 & 1 & 3 \\ 0 & 0 & 1 & 2 \\ 0 & 0 & 0 & 0 \end{bmatrix}
\xrightarrow{R_1 - R_2}
\begin{bmatrix} 1 & 2 & 0 & 1 \\ 0 & 0 & 1 & 2 \\ 0 & 0 & 0 & 0 \end{bmatrix}
$$

The pivots are in columns 1 and 3, so $x_1$ and $x_3$ are pivot variables and $x_2$ and $x_4$ are free. The two nonzero rows of $\operatorname{rref}(\mathbf{A})$ say

$$
\begin{aligned}
x_1 + 2x_2 + x_4 &= 0 \\
x_3 + 2x_4 &= 0
\end{aligned}
\qquad\text{so}\qquad
\begin{aligned}
x_1 &= -2x_2 - x_4 \\
x_3 &= -2x_4
\end{aligned}
$$

and every solution has the form

$$
\mathbf{x} = \begin{bmatrix} -2x_2 - x_4 \\ x_2 \\ -2x_4 \\ x_4 \end{bmatrix}
= x_2\begin{bmatrix} -2 \\ 1 \\ 0 \\ 0 \end{bmatrix}
+ x_4\begin{bmatrix} -1 \\ 0 \\ -2 \\ 1 \end{bmatrix}
$$

with $x_2$ and $x_4$ free. The two vectors on the right are the *special solutions*: each one has a 1 in one free position and 0 in the other free position. Check the second against $\mathbf{A}$: the three rows give $-1 - 2 + 3 = 0$, $-2 - 6 + 8 = 0$, and $-1 - 4 + 5 = 0$. So $\mathcal{N}(\mathbf{A}) = \operatorname{span}\{(-2, 1, 0, 0)', (-1, 0, -2, 1)'\}$, a plane in $\mathbb{R}^4$: two free variables, two directions to move in.

The steps above work for every matrix, and we record them as a theorem.

**Theorem 5.18 (Null space by elimination).** Let $\operatorname{rref}(\mathbf{A})$ be the reduced row echelon form of $\mathbf{A}$, with pivot columns $p_1, \dots, p_r$ and free columns $f_1, \dots, f_s$ (so $r + s = n$). For each free column $f$, the *special solution* $\mathbf{s}_f$ is the vector with $1$ in position $f$, $0$ in every other free position, and, in pivot position $p_i$, the entry $-[\operatorname{rref}(\mathbf{A})]_{if}$ (minus the entry of $\operatorname{rref}(\mathbf{A})$ in row $i$ and column $f$). Then $\mathcal{N}(\mathbf{A}) = \operatorname{span}\{\mathbf{s}_{f_1}, \dots, \mathbf{s}_{f_s}\}$. If there are no free columns, $\mathcal{N}(\mathbf{A}) = \{\mathbf{0}\}$.

*Proof.* By Chapter 3, $\operatorname{rref}(\mathbf{A}) = \mathbf{E}\mathbf{A}$ with $\mathbf{E}$ a product of elementary matrices, so $\mathbf{E}$ is invertible. If $\mathbf{A}\mathbf{x} = \mathbf{0}$ then $\operatorname{rref}(\mathbf{A})\mathbf{x} = \mathbf{E}\mathbf{A}\mathbf{x} = \mathbf{0}$, and if $\operatorname{rref}(\mathbf{A})\mathbf{x} = \mathbf{0}$ then $\mathbf{A}\mathbf{x} = \mathbf{E}^{-1}\operatorname{rref}(\mathbf{A})\mathbf{x} = \mathbf{0}$. So we may solve $\operatorname{rref}(\mathbf{A})\mathbf{x} = \mathbf{0}$ instead. Row $i \le r$ of $\operatorname{rref}(\mathbf{A})$ has a $1$ in column $p_i$, zeros in the other pivot columns, and arbitrary entries in the free columns, so it reads $x_{p_i} = -\sum_f [\operatorname{rref}(\mathbf{A})]_{if}\,x_f$ with the sum over free columns. The other rows are zero rows. The free variables take any values and each pivot variable follows, so every solution is $\mathbf{x} = \sum_f x_f\,\mathbf{s}_f$. Conversely each $\mathbf{s}_f$ is a solution, and by Theorem 5.17 so is every combination. If there is no free column, the only solution is $\mathbf{0}$.

$\square$

Elimination leaves the null space alone but can change the column space. For $\mathbf{A} = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}$ the column space is the line through $(1, 1)'$, while $\operatorname{rref}(\mathbf{A}) = \begin{bmatrix} 1 & 1 \\ 0 & 0 \end{bmatrix}$ has the line through $(1, 0)'$. Elimination still finds a spanning set for $\mathcal{C}(\mathbf{A})$: the pivot columns of $\mathbf{A}$ itself (not of $\operatorname{rref}(\mathbf{A})$).

**Theorem 5.19 (Pivot columns span the column space).** The columns of $\mathbf{A}$ in the pivot positions of $\operatorname{rref}(\mathbf{A})$ span $\mathcal{C}(\mathbf{A})$.

*Proof.* For a free column $f$, the special solution has $\mathbf{A}\mathbf{s}_f = \mathbf{0}$ with nonzero entries only $1$ in position $f$ and $-[\operatorname{rref}(\mathbf{A})]_{if}$ in pivot position $p_i$. Reading $\mathbf{A}\mathbf{s}_f$ as a combination of columns gives $\mathbf{a}_{\ast f} - \sum_i [\operatorname{rref}(\mathbf{A})]_{if}\,\mathbf{a}_{\ast p_i} = \mathbf{0}$, so every free column is a combination of the pivot columns. Any combination of all the columns can then be rewritten using the pivot columns alone.

$\square$

For our matrix the pivot columns are columns 1 and 3 of $\mathbf{A}$, so $\mathcal{C}(\mathbf{A}) = \operatorname{span}\{(1, 2, 1)', (1, 3, 2)'\}$. The free columns follow the formula: column 2 is $2$ times column 1, and column 4 is column 1 plus $2$ times column 3, which is $(1 + 2, 2 + 6, 1 + 4)' = (3, 8, 5)'$.

In code, the function `rref` below does the elimination exactly, using the `Fraction` type from the Python standard library so that no rounding enters (it accepts integer matrices, which is all we need). The function `null_space_exact` assembles the special solutions of Theorem 5.18.

```python
from fractions import Fraction


def rref(M):
    """Reduced row echelon form of an integer matrix, with exact
    fractions. Returns the rows of R and the list of pivot columns."""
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


A = np.array([[1, 2, 1, 3], [2, 4, 3, 8], [1, 2, 2, 5]])
R, pivots = rref(A)
print(np.array(R, dtype=float))
N, pivots, free = null_space_exact(A)
print(pivots, free)
print(N)
print(A @ N)
```

The output shows the reduced matrix of the hand computation, the pivot columns $0$ and $2$ (Python counts from 0), the two special solutions as the columns of `N`, and a zero matrix for `A @ N`.

`NumPy` has no single call for the null space. A library route uses the singular value decomposition of Chapter 18, as a black box: `np.linalg.svd` returns $\min(m, n)$ singular values in `s` and an $n \times n$ matrix `Vt` whose rows correspond to input directions, so zero-padding `s` to length $n$ and taking the rows of `Vt` with singular value below `tol` spans the null space. The two methods return different vectors, since a null space has many spanning sets, so we compare them with `same_span`.

```python
def null_space_svd(A, tol=1e-10):
    """Orthonormal vectors spanning the null space, from the SVD."""
    A = np.asarray(A, dtype=float)
    _, s, Vt = np.linalg.svd(A)
    s_all = np.zeros(A.shape[1])
    s_all[:len(s)] = s
    return Vt[s_all < tol].T


N_svd = null_space_svd(A)
print(N_svd.shape, np.allclose(A @ N_svd, 0))
print(same_span(N, N_svd))
```

Both routes give two columns that $\mathbf{A}$ sends to zero, and `same_span` reports `True`.

### 5.3.4 Solutions of $\mathbf{A}\mathbf{x} = \mathbf{b}$ and the Role of the Null Space

The null space explains the shape of the full solution set. When $\mathbf{b} \ne \mathbf{0}$, the solutions of $\mathbf{A}\mathbf{x} = \mathbf{b}$ are not a subspace, because $\mathbf{0}$ is not a solution. They are a shifted copy of one.

**Theorem 5.20 (Solutions of a consistent system).** Suppose $\mathbf{A}\mathbf{x}_p = \mathbf{b}$. Then the set of all solutions of $\mathbf{A}\mathbf{x} = \mathbf{b}$ is

$$
\{\mathbf{x}_p + \mathbf{z} : \mathbf{z} \in \mathcal{N}(\mathbf{A})\}
$$

*Proof.* If $\mathbf{z} \in \mathcal{N}(\mathbf{A})$, then $\mathbf{A}(\mathbf{x}_p + \mathbf{z}) = \mathbf{b} + \mathbf{0} = \mathbf{b}$, so $\mathbf{x}_p + \mathbf{z}$ is a solution. Conversely, if $\mathbf{A}\mathbf{x} = \mathbf{b}$, put $\mathbf{z} = \mathbf{x} - \mathbf{x}_p$. Then $\mathbf{A}\mathbf{z} = \mathbf{b} - \mathbf{b} = \mathbf{0}$, so $\mathbf{z} \in \mathcal{N}(\mathbf{A})$ and $\mathbf{x} = \mathbf{x}_p + \mathbf{z}$.

$\square$

So a system has no solution, exactly one (when the null space is $\{\mathbf{0}\}$), or infinitely many, a whole shifted copy of the null space. This is the three-outcome picture of Chapter 3, now with the information that the many solutions differ by vectors of the null space.

**Example 5.21 (A full solution set).** For the matrix $\mathbf{A}$ above, take $\mathbf{x}_p = (1, 1, 1, 1)'$, so $\mathbf{b} = \mathbf{A}\mathbf{x}_p = (7, 17, 10)'$, the row sums. By Theorem 5.20 every solution of $\mathbf{A}\mathbf{x} = (7, 17, 10)'$ is

$$
\mathbf{x} = \begin{bmatrix} 1 \\ 1 \\ 1 \\ 1 \end{bmatrix}
+ s\begin{bmatrix} -2 \\ 1 \\ 0 \\ 0 \end{bmatrix}
+ t\begin{bmatrix} -1 \\ 0 \\ -2 \\ 1 \end{bmatrix}
$$

For $s = 1$ and $t = 0$ this is $(-1, 2, 1, 1)'$, whose rows give $-1 + 4 + 1 + 3 = 7$, $-2 + 8 + 3 + 8 = 17$, and $-1 + 4 + 2 + 5 = 10$. Section 5.5 tests Theorem 5.20 on random matrices.

**Example 5.22 (Redundant predictors: two sets of weights, one fit).** Suppose a regression records the hours studied, $\mathbf{x} = (2, 3, 5, 6, 9)'$ for the five students of Chapter 1, and also the same time in minutes, $60\,\mathbf{x}$. The design matrix is $\mathbf{X} = [\mathbf{1}\ \ \mathbf{x}\ \ 60\mathbf{x}]$, and its third column is $60$ times its second. The vector $(0, -60, 1)'$ is in $\mathcal{N}(\mathbf{X})$, since $-60\,\mathbf{x} + 60\,\mathbf{x} = \mathbf{0}$, and it is the special solution for the free column $3$. Take weights $\mathbf{w}_1 = (10, 2, 0)'$, with fitted values $10 + 2x_i$, and add the null space vector to get $\mathbf{w}_2 = (10, -58, 1)'$. Then $\mathbf{X}\mathbf{w}_2 = \mathbf{X}\mathbf{w}_1 + \mathbf{X}(0, -60, 1)' = \mathbf{X}\mathbf{w}_1$: the fitted values $10 - 58x_i + 60x_i = 10 + 2x_i$ are identical, and no data could tell the two weight vectors apart. Whenever $\mathcal{N}(\mathbf{X})$ holds a nonzero vector, regression weights are not unique. A nonzero null space is the algebraic form of redundant predictors. Chapter 7 returns to this through $\mathbf{X}'\mathbf{X}$, and Chapter 13 shows how to pick one set of weights out of the many.

```python
hours = np.array([2, 3, 5, 6, 9])
X = np.column_stack([np.ones(5, dtype=int), hours, 60 * hours])
N_X, piv_X, free_X = null_space_exact(X)
print(piv_X, free_X)
print(N_X.ravel())
w1 = np.array([10.0, 2.0, 0.0])
w2 = w1 + N_X.ravel()
print(w2, X @ w1, X @ w2)
```

The free column is the third, the special solution is $(0, -60, 1)'$, and the two weight vectors give the same five fitted values.

---

## 5.4 Intersections and Sums of Subspaces

Two subspaces can be combined in two natural ways. Picture two different planes through the origin in $\mathbb{R}^3$. They meet along a line, and between them the two planes reach every point of space. The line is the intersection, and the whole space is the sum.

### 5.4.1 Definitions

**Definition 5.23 (Intersection).** The *intersection* of subspaces $\mathcal{S}$ and $\mathcal{T}$ of $\mathbb{R}^n$ is the set of vectors that belong to both,

$$
\mathcal{S} \cap \mathcal{T} = \{\mathbf{x} : \mathbf{x} \in \mathcal{S} \text{ and } \mathbf{x} \in \mathcal{T}\}
$$

**Theorem 5.24 (The intersection is a subspace).** If $\mathcal{S}$ and $\mathcal{T}$ are subspaces of $\mathbb{R}^n$, then so is $\mathcal{S} \cap \mathcal{T}$.

*Proof.* Run the three-line test. The zero vector belongs to both subspaces, so it belongs to the intersection. Let $\mathbf{u}, \mathbf{v} \in \mathcal{S} \cap \mathcal{T}$. Both are in $\mathcal{S}$, so $\mathbf{u} + \mathbf{v} \in \mathcal{S}$, and both are in $\mathcal{T}$, so $\mathbf{u} + \mathbf{v} \in \mathcal{T}$. Hence $\mathbf{u} + \mathbf{v} \in \mathcal{S} \cap \mathcal{T}$. The same argument works for $c\,\mathbf{u}$ with any scalar $c$.

$\square$

The union of two subspaces is a different story: the two axes of Example 5.4 form a union that is not a subspace, because the sum of a vector from each falls into neither. The right way to combine two subspaces is to allow sums of their members.

**Definition 5.25 (Sum of subspaces).** The *sum* of subspaces $\mathcal{S}$ and $\mathcal{T}$ of $\mathbb{R}^n$ is the set of all vectors that add one member of each,

$$
\mathcal{S} + \mathcal{T} = \{\mathbf{s} + \mathbf{t} : \mathbf{s} \in \mathcal{S},\ \mathbf{t} \in \mathcal{T}\}
$$

**Theorem 5.26 (The sum is a subspace).** Let $\mathcal{S}$ and $\mathcal{T}$ be subspaces of $\mathbb{R}^n$. Then:

1. $\mathcal{S} + \mathcal{T}$ is a subspace of $\mathbb{R}^n$ that contains both $\mathcal{S}$ and $\mathcal{T}$.
2. Every subspace that contains both $\mathcal{S}$ and $\mathcal{T}$ contains $\mathcal{S} + \mathcal{T}$.
3. If $\mathcal{S} = \operatorname{span}\{\mathbf{u}_1, \dots, \mathbf{u}_j\}$ and $\mathcal{T} = \operatorname{span}\{\mathbf{w}_1, \dots, \mathbf{w}_l\}$, then $\mathcal{S} + \mathcal{T} = \operatorname{span}\{\mathbf{u}_1, \dots, \mathbf{u}_j, \mathbf{w}_1, \dots, \mathbf{w}_l\}$.

*Proof.* For the first claim, $\mathbf{0} = \mathbf{0} + \mathbf{0}$ is in the sum, $(\mathbf{s} + \mathbf{t}) + (\mathbf{s}' + \mathbf{t}') = (\mathbf{s} + \mathbf{s}') + (\mathbf{t} + \mathbf{t}')$ has a part in each subspace, and so does $c\,(\mathbf{s} + \mathbf{t}) = c\,\mathbf{s} + c\,\mathbf{t}$. Also $\mathbf{s} = \mathbf{s} + \mathbf{0}$ and $\mathbf{t} = \mathbf{0} + \mathbf{t}$, so both subspaces sit inside the sum. For the second claim, a subspace containing $\mathcal{S}$ and $\mathcal{T}$ contains every $\mathbf{s} + \mathbf{t}$ by line 2. For the third, $\mathbf{s} + \mathbf{t}$ with $\mathbf{s} = \sum_i a_i\mathbf{u}_i$ and $\mathbf{t} = \sum_i b_i\mathbf{w}_i$ is a combination of all the $\mathbf{u}$'s and $\mathbf{w}$'s, and any such combination splits into a part in $\mathcal{S}$ and a part in $\mathcal{T}$.

$\square$

So the sum is the smallest subspace containing both, and it is computed by putting the spanning vectors of both into one list.

### 5.4.2 Two Planes in Space

**Example 5.27 (Two planes through the origin).** Let $\mathcal{S}$ be the plane $x_1 + x_2 - x_3 = 0$ (the plane of Example 5.3 written with everything on the left) and $\mathcal{T}$ the plane $x_1 - 2x_2 + x_3 = 0$. A vector is in $\mathcal{S} \cap \mathcal{T}$ when it satisfies both equations, that is, when it is in the null space of the matrix that stacks the two rows:

$$
\begin{bmatrix} 1 & 1 & -1 \\ 1 & -2 & 1 \end{bmatrix}
\xrightarrow{R_2 - R_1}
\begin{bmatrix} 1 & 1 & -1 \\ 0 & -3 & 2 \end{bmatrix}
\xrightarrow{R_2 / (-3)}
\begin{bmatrix} 1 & 1 & -1 \\ 0 & 1 & -\tfrac{2}{3} \end{bmatrix}
\xrightarrow{R_1 - R_2}
\begin{bmatrix} 1 & 0 & -\tfrac{1}{3} \\ 0 & 1 & -\tfrac{2}{3} \end{bmatrix}
$$

Column 3 is free. Setting $x_3 = 3$ (to clear fractions) gives $x_1 = 1$ and $x_2 = 2$, so $\mathcal{S} \cap \mathcal{T} = \operatorname{span}\{(1, 2, 3)'\}$, a line. Check in the equations: $1 + 2 - 3 = 0$ and $1 - 4 + 3 = 0$.

For the sum we need spanning vectors for each plane. From Example 5.9, $\mathcal{S}$ is spanned by $(1, 0, 1)'$ and $(0, 1, 1)'$. For $\mathcal{T}$, solve $x_1 = 2x_2 - x_3$ with $x_2$ and $x_3$ free to get the spanning vectors $(2, 1, 0)'$ and $(-1, 0, 1)'$. By Theorem 5.26, $\mathcal{S} + \mathcal{T}$ is the column space of the matrix with these four vectors as columns. Reduce it:

$$
\begin{bmatrix} 1 & 0 & 2 & -1 \\ 0 & 1 & 1 & 0 \\ 1 & 1 & 0 & 1 \end{bmatrix}
\xrightarrow{R_3 - R_1}
\begin{bmatrix} 1 & 0 & 2 & -1 \\ 0 & 1 & 1 & 0 \\ 0 & 1 & -2 & 2 \end{bmatrix}
\xrightarrow{R_3 - R_2}
\begin{bmatrix} 1 & 0 & 2 & -1 \\ 0 & 1 & 1 & 0 \\ 0 & 0 & -3 & 2 \end{bmatrix}
$$

Every row has a pivot, so no right-hand side can produce an inconsistent row, and every $\mathbf{b} \in \mathbb{R}^3$ is reachable. The sum is all of $\mathbb{R}^3$. Figure 5.4 shows the two planes and their common line. The sizes fit a pattern: two planes ($2$ and $2$), their line ($1$) and their sum ($3$) satisfy $2 + 2 = 3 + 1$. Chapter 6 proves that this counting rule holds for any pair of subspaces once "size" is defined as dimension.

![Figure 5.4. The planes $x_1 + x_2 - x_3 = 0$ (blue) and $x_1 - 2x_2 + x_3 = 0$ (orange) meet in the line through $(1, 2, 3)'$. Between them the two planes reach every point of space.](../figures/ch05/fig_5_4_intersection.png)

When the two subspaces are given by spanning vectors instead of equations, a different computation finds the intersection.

**Theorem 5.28 (Intersection of two column spaces).** Let $\mathbf{A}$ be $n \times j$ and $\mathbf{B}$ be $n \times l$, and let $[\mathbf{A}\ \ {-\mathbf{B}}]$ be the $n \times (j + l)$ matrix with the columns of $\mathbf{A}$ followed by the negatives of the columns of $\mathbf{B}$. Then $\mathbf{x} \in \mathcal{C}(\mathbf{A}) \cap \mathcal{C}(\mathbf{B})$ if and only if $\mathbf{x} = \mathbf{A}\mathbf{u}$ for some $\mathbf{u}$ such that $(\mathbf{u}, \mathbf{v})'$ is in the null space of $[\mathbf{A}\ \ {-\mathbf{B}}]$ for some $\mathbf{v}$.

*Proof.* A vector $\mathbf{x}$ is in $\mathcal{C}(\mathbf{A})$ when $\mathbf{x} = \mathbf{A}\mathbf{u}$ for some $\mathbf{u}$, and in $\mathcal{C}(\mathbf{B})$ when $\mathbf{x} = \mathbf{B}\mathbf{v}$ for some $\mathbf{v}$. It is in both exactly when there are $\mathbf{u}$ and $\mathbf{v}$ with $\mathbf{A}\mathbf{u} = \mathbf{B}\mathbf{v}$, that is, $\mathbf{A}\mathbf{u} - \mathbf{B}\mathbf{v} = \mathbf{0}$. This equation says $[\mathbf{A}\ \ {-\mathbf{B}}]\begin{bmatrix}\mathbf{u} \\ \mathbf{v}\end{bmatrix} = \mathbf{0}$, and then $\mathbf{x} = \mathbf{A}\mathbf{u}$.

$\square$

In practice, take the top part $\mathbf{u}$ of each special solution of $[\mathbf{A}\ \ {-\mathbf{B}}]$ and form $\mathbf{A}\mathbf{u}$. For the planes of Example 5.27, the columns of $\mathbf{A}$ are $(1, 0, 1)'$ and $(0, 1, 1)'$ and the columns of $\mathbf{B}$ are $(2, 1, 0)'$ and $(-1, 0, 1)'$.

```python
A2 = np.array([[1, 0], [0, 1], [1, 1]])
B2 = np.array([[2, -1], [1, 0], [0, 1]])
M = np.hstack([A2, -B2])
K, piv, free = null_space_exact(M)
print(K.ravel())
u_part = K[:2, 0]
print(A2 @ u_part)
```

The code sets the one free variable to $1$ and finds the special solution $(\tfrac{1}{3}, \tfrac{2}{3}, \tfrac{2}{3}, 1)'$. Its top half gives $\mathbf{A}\mathbf{u} = (\tfrac{1}{3}, \tfrac{2}{3}, 1)'$, which is $\tfrac{1}{3}$ times $(1, 2, 3)'$, the line found by hand.

### 5.4.3 Constants and Centered Vectors

**Example 5.29 (Constants plus centered vectors fill the space).** Return to Example 5.6. Let $\mathcal{S} = \operatorname{span}\{\mathbf{1}\}$ be the constant vectors and $\mathcal{T}$ the subspace of centered vectors, those with $\mathbf{1}'\mathbf{x} = 0$. We claim:

1. $\mathcal{S} \cap \mathcal{T} = \{\mathbf{0}\}$.
2. $\mathcal{S} + \mathcal{T} = \mathbb{R}^n$.
3. Every $\mathbf{y} \in \mathbb{R}^n$ splits in only one way as $\mathbf{y} = \mathbf{s} + \mathbf{t}$ with $\mathbf{s} \in \mathcal{S}$ and $\mathbf{t} \in \mathcal{T}$.

For (1), a vector in the intersection has the form $c\,\mathbf{1}$ and satisfies $\mathbf{1}'(c\,\mathbf{1}) = c\,n = 0$, so $c = 0$. For (2), every $\mathbf{y}$ is $\bar{y}\,\mathbf{1} + (\mathbf{y} - \bar{y}\mathbf{1})$, the constant vector of its mean plus its centered version, and the centered version is in $\mathcal{T}$ (Section 1.5.1 shows the decomposition). For (3), suppose $\mathbf{y} = \mathbf{s} + \mathbf{t} = \mathbf{s}' + \mathbf{t}'$ are two splits. Then $\mathbf{s} - \mathbf{s}' = \mathbf{t}' - \mathbf{t}$. The left side is in $\mathcal{S}$ and the right side is in $\mathcal{T}$, so the common vector is in $\mathcal{S} \cap \mathcal{T} = \{\mathbf{0}\}$, which forces $\mathbf{s} = \mathbf{s}'$ and $\mathbf{t} = \mathbf{t}'$.

For the five exam scores of Chapter 1, the split of $\mathbf{y} = (60, 55, 72, 66, 87)'$ is $68\,\mathbf{1} + (-8, -13, 4, -2, 19)'$. So two subspaces that meet only at $\mathbf{0}$ and add up to everything split every vector uniquely. Chapter 8 names this a direct sum, and Chapter 9 shows that here the two pieces are also orthogonal.

A second sum appears in the regression thread. The column space of $\mathbf{X} = [\mathbf{1}\ \ \mathbf{x}]$ is $\operatorname{span}\{\mathbf{1}\} + \operatorname{span}\{\mathbf{x}\}$ by Theorem 5.26, and since $\mathbf{x}_c = \mathbf{x} - \bar{x}\mathbf{1}$ and $\mathbf{x} = \mathbf{x}_c + \bar{x}\mathbf{1}$, Theorem 5.10 shows that it equals $\operatorname{span}\{\mathbf{1}\} + \operatorname{span}\{\mathbf{x}_c\}$. Centering the predictor changes the weights of a regression and leaves the set of fitted values alone (Exercise 5.15).

---

## 5.5 Python Lab: Drawing Planes and Lines in Three Dimensions

This lab does two things. It checks several results of the chapter on random matrices, and it draws the four figures. The checks come first.

### 5.5.1 Checking the Theorems on Random Matrices

Theorem 5.18 says that the special solutions span the null space, and Theorem 5.20 says that solutions of $\mathbf{A}\mathbf{x} = \mathbf{b}$ differ by null space vectors. Theorem 5.15 says that $\mathcal{C}(\mathbf{A}\mathbf{B}) \subseteq \mathcal{C}(\mathbf{A})$. We test all three on random integer matrices, and compare the exact null space with the singular value route each time.

```python
rng = np.random.default_rng(2)
ok_null, ok_same, ok_solve, ok_prod = [], [], [], []
for _ in range(200):
    A = rng.integers(-3, 4, size=(4, 6))
    N, _, _ = null_space_exact(A)
    ok_null.append(np.allclose(A @ N, 0))
    ok_same.append(same_span(N, null_space_svd(A)))
    x0 = rng.integers(-3, 4, size=6).astype(float)
    b = A @ x0
    z = N @ rng.normal(size=N.shape[1])
    ok_solve.append(np.allclose(A @ (x0 + z), b))
    B = rng.integers(-3, 4, size=(6, 3)).astype(float)
    AB = A @ B
    ok_prod.append(all(in_span(A.astype(float), AB[:, j])
                       for j in range(3)))
print(all(ok_null), all(ok_same), all(ok_solve), all(ok_prod))
```

All four checks pass in all 200 trials, so the singular value route finds the same subspace as exact elimination every time. A random $4 \times 6$ matrix has at least two free columns, so these null spaces are never trivial. A numerical check does not prove a theorem, and it does catch a mistake in a formula or a line of code.

### 5.5.2 Drawing the Figures

The figures use three-dimensional axes. A plane through the origin spanned by two vectors $\mathbf{p}$ and $\mathbf{q}$ is drawn as the grid of points $s\,\mathbf{p} + t\,\mathbf{q}$ for $s$ and $t$ in a range, and `plot_surface` renders it as a translucent sheet. An arrow is drawn with `quiver`. The helper `box3d` sets equal limits on the three axes so that planes are not distorted.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

Path("figures/ch05").mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GRAY = "#1f77b4", "#d95f02", "#666666"


def sheet(ax, p, q, shift=(0, 0, 0), lo=-1.0, hi=1.0, color=BLUE,
          alpha=0.3):
    """Draw the plane {shift + s p + t q}, s and t in [lo, hi]."""
    s, t = np.meshgrid(np.linspace(lo, hi, 12), np.linspace(lo, hi, 12))
    P = [shift[i] + s * p[i] + t * q[i] for i in range(3)]
    ax.plot_surface(P[0], P[1], P[2], color=color, alpha=alpha,
                    linewidth=0, shade=False)


def arrow3(ax, v, color=BLUE, label=None, start=(0, 0, 0), off=0.1):
    ax.quiver(*start, *v, color=color, arrow_length_ratio=0.12, lw=2)
    if label:
        tip = np.array(start) + np.array(v)
        ax.text(*(tip + off), label, color=color, fontsize=12)


def box3d(ax, xl, yl, zl, title, view=(22, -62)):
    """Axis limits (lo, hi) per axis, drawn at a true common scale."""
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_zlim(*zl)
    ax.set_box_aspect((xl[1] - xl[0], yl[1] - yl[0], zl[1] - zl[0]))
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_zlabel("$x_3$")
    ax.set_title(title, fontsize=11)
    ax.view_init(*view)


# Figure 5.1: a plane through the origin, and a shifted plane
pu, pv = np.array([1.0, 0, 1]), np.array([0, 1.0, 1])
lims = dict(xl=(-1, 2), yl=(-1, 2), zl=(-1, 4.5))
fig = plt.figure(figsize=(11, 5.5))
ax = fig.add_subplot(1, 2, 1, projection="3d")
sheet(ax, pu, pv, lo=-0.5, hi=1.3)
arrow3(ax, pu, ORANGE, "u")
arrow3(ax, pv, ORANGE, "v")
arrow3(ax, pu + pv, "black", "u+v")
ax.scatter([0], [0], [0], color="black", s=25)
box3d(ax, title="Plane through the origin", **lims)
ax = fig.add_subplot(1, 2, 2, projection="3d")
sheet(ax, pu, pv, shift=(0, 0, 1), lo=-0.5, hi=1.3, color=GRAY)
us, vs = np.array([1.0, 0, 2]), np.array([0, 1.0, 2])
arrow3(ax, us, ORANGE, "u")
arrow3(ax, vs, ORANGE, "v")
ax.scatter(*(us + vs), facecolors="none", edgecolors="black", s=60)
ax.text(*(us + vs + 0.1), "u+v", fontsize=12)
ax.scatter([0], [0], [0], color="black", s=25)
box3d(ax, title="Shifted plane: misses the origin", **lims)
fig.savefig("figures/ch05/fig_5_1_planes.png", dpi=150,
            bbox_inches="tight")
plt.close(fig)

# Figure 5.2: span of two vectors, and the effect of a third
v1, v2 = np.array([1.0, 0, 1]), np.array([0, 1.0, 1])
v3, v4 = v1 + 2 * v2, np.array([0, 0, 1.0])
w = np.arange(-1, 3)
pts = np.array([a * v1 + b * v2 for a in w for b in w])
lims = dict(xl=(-1.5, 3), yl=(-1.5, 3), zl=(-2, 5))
fig = plt.figure(figsize=(11, 5.5))
ax = fig.add_subplot(1, 2, 1, projection="3d")
sheet(ax, v1, v2, lo=-1.0, hi=2.0)
ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], color=GRAY, s=10)
arrow3(ax, v1, BLUE, "v1")
arrow3(ax, v2, BLUE, "v2")
arrow3(ax, v3, ORANGE, "v3")
box3d(ax, title="Third vector inside the plane", view=(30, 60), **lims)
ax = fig.add_subplot(1, 2, 2, projection="3d")
sheet(ax, v1, v2, lo=-1.0, hi=2.0)
arrow3(ax, v1, BLUE, "v1")
arrow3(ax, v2, BLUE, "v2")
arrow3(ax, 2.5 * v4, ORANGE, "v4 (up)", off=0.15)
box3d(ax, title="Third vector sticking out", view=(30, 60), **lims)
fig.savefig("figures/ch05/fig_5_2_span.png", dpi=150,
            bbox_inches="tight")
plt.close(fig)

# Figure 5.3: the column space of the 3 x 2 design matrix
X3 = np.array([[1.0, 1], [1, 2], [1, 4]])
y3 = np.array([3.0, 5.0, 4.0])
c1, c2 = X3[:, 0], X3[:, 1]
on_plane = np.array([3.0, 5.0, 3 * 5.0 - 2 * 3.0])
fig = plt.figure(figsize=(6.5, 6.5))
ax = fig.add_subplot(1, 1, 1, projection="3d")
sheet(ax, c1, c2, lo=-0.5, hi=2.0)
arrow3(ax, c1, BLUE, "1")
arrow3(ax, c2, BLUE, "x")
ax.plot(*np.array([y3, on_plane]).T, color=ORANGE, ls="--", lw=1.5)
ax.scatter(*y3, color=ORANGE, s=50)
ax.text(*(y3 + 0.2), "y", color=ORANGE, fontsize=12)
ax.scatter([0], [0], [0], color="black", s=25)
box3d(ax, (-1.5, 4.5), (-2, 6.5), (-3, 10.5),
      "Column space of X, and y off the plane", view=(18, -50))
ax.set_xlabel("student 1")
ax.set_ylabel("student 2")
ax.set_zlabel("student 3")
fig.savefig("figures/ch05/fig_5_3_column_space.png", dpi=150,
            bbox_inches="tight")
plt.close(fig)

# Figure 5.4: two planes meet in a line
sa, sb = np.array([1.0, 0, 1]), np.array([0, 1.0, 1])
ta, tb = np.array([2.0, 1, 0]), np.array([-1.0, 0, 1])
d = np.array([1.0, 2, 3])
fig = plt.figure(figsize=(7.0, 6.2))
fig.subplots_adjust(left=0.0, right=0.85)
ax = fig.add_subplot(1, 1, 1, projection="3d")
sheet(ax, sa, sb, color=BLUE)
sheet(ax, ta, tb, color=ORANGE)
ax.plot(*np.array([-0.8 * d, 0.8 * d]).T, color="black", lw=3)
ax.text(*(0.8 * d + 0.1), "line", fontsize=12)
box3d(ax, (-2.4, 2.4), (-2.4, 2.4), (-2.4, 2.4),
      "Two planes meet in a line", view=(20, -58))
fig.savefig("figures/ch05/fig_5_4_intersection.png", dpi=150,
            bbox_inches="tight", pad_inches=0.3)
plt.close(fig)
```

Open the four PNG files in `figures/ch05/` and compare them with the text: the shifted plane that misses the origin in Figure 5.1, the plane with and without the extra vector in Figure 5.2, the point $\mathbf{y}$ off the column space in Figure 5.3, and the line shared by the two planes in Figure 5.4.

---

## Exercises

### Math Exercises

#### Warm-Up

**5.1.** Decide which of these sets are subspaces. Justify each answer with the three-line test or a single counterexample. (a) $\{\mathbf{x} \in \mathbb{R}^2 : x_2 = 3x_1\}$. (b) $\{\mathbf{x} \in \mathbb{R}^2 : x_1x_2 = 0\}$. (c) $\{\mathbf{x} \in \mathbb{R}^3 : x_1 + 2x_2 - x_3 = 0\}$. (d) $\{\mathbf{x} \in \mathbb{R}^3 : x_1 \ge 0\}$. (e) $\{\mathbf{x} \in \mathbb{R}^3 : x_1 + x_2 + x_3 = 1\}$. (f) $\{\mathbf{x} \in \mathbb{R}^3 : x_1 = x_2 = x_3\}$.

**5.2.** Is $(3, 1, 4)'$ in $\operatorname{span}\{(1, 0, 1)', (0, 1, 1)'\}$? Is $(3, 1, 5)'$? Decide by elimination, and give the weights when the answer is yes.

**5.3.** Describe geometrically the span of $\{(1, 2)', (-2, -4)'\}$ and the span of $\{(1, 2)', (2, 1)'\}$.

**5.4.** Find $\mathcal{N}(\mathbf{A})$ for $\mathbf{A} = \begin{bmatrix} 1 & 2 & 0 \\ 0 & 0 & 1 \\ 1 & 2 & 1 \end{bmatrix}$, as the span of its special solutions.

**5.5.** Let $\mathbf{A} = \begin{bmatrix} 1 & 0 \\ 1 & 1 \\ 1 & 2 \end{bmatrix}$. Find the equation that a vector $\mathbf{b} \in \mathbb{R}^3$ must satisfy to lie in $\mathcal{C}(\mathbf{A})$. Test $(1, 2, 3)'$ and $(1, 2, 4)'$.

**5.6.** In $\mathbb{R}^3$ let $\mathcal{S} = \operatorname{span}\{(1, 1, 0)'\}$ and $\mathcal{T} = \operatorname{span}\{(0, 1, 1)'\}$. Find $\mathcal{S} \cap \mathcal{T}$ and $\mathcal{S} + \mathcal{T}$, and give an equation for $\mathcal{S} + \mathcal{T}$. Is $\mathcal{S} \cup \mathcal{T}$ a subspace?

#### Core

**5.7.** Let $\mathbf{b} \ne \mathbf{0}$. Show that the set of solutions of $\mathbf{A}\mathbf{x} = \mathbf{b}$ is not a subspace.

**5.8.** Let $\mathbf{A}$ be $m \times n$ and $\mathbf{B}$ be $n \times p$. Show that $\mathcal{N}(\mathbf{B}) \subseteq \mathcal{N}(\mathbf{A}\mathbf{B})$. Give a pair of $2 \times 2$ matrices for which the two subspaces are different.

**5.9.** Show that $\operatorname{span}\{\mathbf{u}, \mathbf{v}\} = \operatorname{span}\{\mathbf{u} + \mathbf{v}, \mathbf{u} - \mathbf{v}\}$ for any vectors $\mathbf{u}, \mathbf{v} \in \mathbb{R}^n$.

**5.10.** Fix a nonzero vector $\mathbf{a} \in \mathbb{R}^n$. Show that $\{\mathbf{x} \in \mathbb{R}^n : \mathbf{a}'\mathbf{x} = 0\}$ is a subspace by writing it as a null space. Describe it when $n = 3$.

**5.11.** Let $\mathbf{A} = \begin{bmatrix} 1 & 1 & 1 \\ 1 & 2 & 3 \end{bmatrix}$ and $\mathbf{b} = (6, 14)'$. Find all solutions of $\mathbf{A}\mathbf{x} = \mathbf{b}$ in the form $\mathbf{x}_p + \mathbf{z}$ with $\mathbf{z} \in \mathcal{N}(\mathbf{A})$.

**5.12.** For $\mathbf{A} = \begin{bmatrix} 1 & 3 & 0 & 2 \\ 2 & 6 & 1 & 7 \\ 1 & 3 & 1 & 5 \end{bmatrix}$, reduce to $\operatorname{rref}(\mathbf{A})$, find the special solutions, and find a spanning set for $\mathcal{C}(\mathbf{A})$ made of columns of $\mathbf{A}$. Express each free column as a combination of the pivot columns.

**5.13.** Let $\mathcal{S}$ be the plane $x_1 - x_2 + x_3 = 0$ and $\mathcal{T}$ the plane $x_1 + x_2 - x_3 = 0$ in $\mathbb{R}^3$. Find $\mathcal{S} \cap \mathcal{T}$, and show that $\mathcal{S} + \mathcal{T} = \mathbb{R}^3$ by writing $\mathbf{e}_1$, $\mathbf{e}_2$, and $\mathbf{e}_3$ each as a sum of a vector from $\mathcal{S}$ and a vector from $\mathcal{T}$.

**5.14.** Let $\mathbf{A} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}$ and $\mathbf{B} = \begin{bmatrix} 1 & 1 \\ 1 & 0 \\ 0 & 1 \end{bmatrix}$. Use Theorem 5.28 to find $\mathcal{C}(\mathbf{A}) \cap \mathcal{C}(\mathbf{B})$, and check your answer lies in both column spaces.

**5.15.** Let $\mathbf{x} = (2, 3, 5, 6, 9)'$ be the hours of the five students, and let $\mathbf{x}_c$ be the centered hours. Show by Theorem 5.10 that $\mathcal{C}([\mathbf{1}\ \ \mathbf{x}]) = \mathcal{C}([\mathbf{1}\ \ \mathbf{x}_c])$. Find weights $(a, b)'$ with $a\mathbf{1} + b\,\mathbf{x}_c = 10\cdot\mathbf{1} + 2\mathbf{x}$, which is the fit of Example 5.22.

**5.16.** For a design matrix $\mathbf{X}$ with $p$ columns and weight vectors $\mathbf{w}_1, \mathbf{w}_2 \in \mathbb{R}^p$, show that $\mathbf{X}\mathbf{w}_1 = \mathbf{X}\mathbf{w}_2$ if and only if $\mathbf{w}_1 - \mathbf{w}_2 \in \mathcal{N}(\mathbf{X})$. For $\mathbf{X} = [\mathbf{1}\ \ \mathbf{x}\ \ 60\mathbf{x}]$ in Example 5.22, describe all weight vectors that give the same fitted values as $\mathbf{w}_1 = (10, 2, 0)'$.

#### Stretch

**5.17.** In $\mathbb{R}^4$ let $\mathcal{S} = \{\mathbf{x} : x_1 = x_2 \text{ and } x_3 = x_4\}$ and $\mathcal{T} = \{\mathbf{x} : x_1 + x_2 + x_3 + x_4 = 0\}$. Find spanning vectors for $\mathcal{S}$, find $\mathcal{S} \cap \mathcal{T}$, and show that $\mathcal{S} + \mathcal{T} = \mathbb{R}^4$.

**5.18.** Prove that the union $\mathcal{S} \cup \mathcal{T}$ of two subspaces is a subspace if and only if $\mathcal{S} \subseteq \mathcal{T}$ or $\mathcal{T} \subseteq \mathcal{S}$.

**5.19.** Let $\mathbf{A}$ be $m \times n$. Show that $\mathcal{N}(\mathbf{A}'\mathbf{A}) = \mathcal{N}(\mathbf{A})$. (The system $\mathbf{A}'\mathbf{A}\mathbf{w} = \mathbf{A}'\mathbf{y}$ is the normal equations of Chapter 10, so this says that the weights are unique for the normal equations exactly when they are unique for the fit.)

**5.20.** Prove that every subspace $\mathcal{S}$ of $\mathbb{R}^2$ is $\{\mathbf{0}\}$, a line through the origin, or $\mathbb{R}^2$. (Hint: if $\mathcal{S}$ contains a nonzero $\mathbf{v}$ and a second vector $\mathbf{w}$ off the line through $\mathbf{v}$, show that $v_1w_2 - v_2w_1 \ne 0$ and solve $c_1\mathbf{v} + c_2\mathbf{w} = \mathbf{b}$ for any $\mathbf{b}$.)

### Coding Exercises

**5.C1.** Write a function `in_column_space(A, b)` that returns `True` when $\mathbf{b}$ is in $\mathcal{C}(\mathbf{A})$, using `np.linalg.lstsq` and a residual check with a tolerance. Test it on the design matrix of Example 5.14 with $\mathbf{b} = \mathbf{1}$, $\mathbf{b} = \mathbf{x}$, $\mathbf{b} = (3, 5, 4)'$, and $\mathbf{b} = \mathbf{X}(2, -1)'$. Then draw 1,000 random vectors in $\mathbb{R}^3$ with `rng.normal` (seed 3) and report how many are in $\mathcal{C}(\mathbf{X})$. Explain the answer geometrically.

**5.C2.** Use `null_space_exact` from Section 5.3 on 200 random integer matrices of size $5 \times 8$ with entries from $-2$ to $2$ (seed 4). For each, pick a random integer $\mathbf{x}_0$, set $\mathbf{b} = \mathbf{A}\mathbf{x}_0$, and test that $\mathbf{x}_0 + \mathbf{N}\mathbf{t}$ solves the system for a random $\mathbf{t}$. Also record the number of free columns for each matrix. Print the smallest and largest count and say what the counts show about random $5 \times 8$ matrices.

**5.C3.** Build two column spaces in $\mathbb{R}^6$ that share a single line. Draw `A` as a random $6 \times 2$ integer matrix with entries from $-3$ to $3$ (seed 6), let `B` have as its first column `A @ [1, 2]` and as its second column a random integer vector. Compute $\mathcal{C}(\mathbf{A}) \cap \mathcal{C}(\mathbf{B})$ with Theorem 5.28 and check that it is a line through $\mathbf{A}\,(1, 2)'$. Then replace the first column of `B` by another random vector and show that the intersection is now only $\{\mathbf{0}\}$ (the null space of $[\mathbf{A}\ \ {-\mathbf{B}}]$ has no free columns).

**5.C4.** Draw the two planes of Exercise 5.13 and their line of intersection in one three-dimensional axis, using the helpers of Section 5.5. Mark $\mathbf{e}_1$ with an arrow. Check in code that the direction vector of the line satisfies both plane equations, and describe in a sentence what the picture shows about $\mathcal{S} \cap \mathcal{T}$.

---

## What Comes Next

This chapter described subspaces by their shape, with only informal talk of size: a line, a plane, a space. Chapter 6 makes size precise. It defines linear independence, which says when a list of vectors has no redundant member (the vector $\mathbf{v}_3$ of Example 5.11 was redundant), and basis, which is a spanning list with no redundancy. Dimension follows, and with it the counting rule for two planes and their line, $2 + 2 = 3 + 1$, in full generality. Chapter 7 then counts the pivots of a matrix, which is its rank, and ties $\mathcal{C}(\mathbf{A})$ and $\mathcal{N}(\mathbf{A})$ together with the row space and left null space into the four fundamental subspaces.
