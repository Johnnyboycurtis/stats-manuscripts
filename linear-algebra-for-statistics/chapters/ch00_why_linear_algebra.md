# Chapter 0: Why Statisticians Need Linear Algebra

Almost every method in applied statistics, once you open it up, is linear algebra in disguise. A regression line is a vector that makes one list of numbers as close as possible to another. A covariance matrix is a table that records how every variable in a data set moves with every other. Principal components analysis asks for the directions in which a cloud of data stretches the most, and that is a question about eigenvalues. Software computes all of this in a fraction of a second, and it is easy to use these tools for years without knowing what they do.

This book is for a reader who took a linear algebra course some years ago, remembers part of it, and now needs it to work. Perhaps you are starting a graduate program in statistics and the notation $\mathbf{X}'\mathbf{X}$ appears on every page. Perhaps you use a method in your job and want to know why it breaks when two predictors are nearly the same. The book starts gently, rebuilds each idea with a picture and a small example, proves the main results, and then shows them working in Python.

This chapter has no theorems. It tells you what the book assumes, shows three data problems in miniature so you can see where the subject is headed, explains how the book is organized, helps you set up Python, and ends with a short quiz to find out what you remember.

> **Chapter at a Glance**
>
> - **Assumptions and paths (§0.1):** What you need to know, and how a returning reader can move quickly.
> - **Three threads (§0.2):** Regression, covariance, and principal components, each shown on a tiny table before any theory.
> - **How the book works (§0.3):** The rhythm of a chapter, Recall notes, optional sections, and exercises with worked solutions.
> - **Setting up Python (§0.4):** `NumPy`, `matplotlib`, and where `SciPy` and `SymPy` appear.
> - **Diagnostic (§0.5):** Ten questions that tell you which chapters to read closely.

---

## 0.1 What This Book Assumes, and How to Use It

You should have taken one introductory linear algebra course, at some point, and have the calculus that usually comes before it: derivatives and the idea of a function that depends on a variable. You do not need to remember the course well. Chapter 1 starts from the beginning of vectors, and the early chapters open by recalling what you probably remember before they move on to what you may not have fully understood the first time. No probability is assumed, and no programming: Appendix A teaches the little Python the book uses.

A few things are different from a first course.

- **Pictures first.** Each idea starts from a drawing or a small example with real numbers. A column of data is a point in space, a matrix moves points around, and least squares is a shadow. The algebra comes after you can see what it says.
- **Proofs.** Statements are exact and the main results are proved, because a proof is often the quickest way to see why something is true. Longer proofs are marked optional, and nothing later depends on them.
- **Statistics as the reason.** Three examples from statistics keep returning, so you always know what a tool is for.
- **Code as the check.** Each idea is tried in Python, often by building the method from a few lines first and then comparing it with the library routine.

The book has five parts, and each can be read at a different speed.

| Part | Chapters | What it does |
| :--- | :--- | :--- |
| I. Vectors, Matrices, and Linear Systems | 1 to 4 | Vectors and geometry, matrices as machines, elimination, and factorizations |
| II. Vector Spaces and Rank | 5 to 8 | Subspaces, bases, dimension, rank, and projectors |
| III. Orthogonality and Least Squares | 9 to 13 | Right angles, projection, regression, QR, and generalized inverses |
| IV. Determinants and Spectral Theory | 14 to 19 | Determinants, eigenvalues, quadratic forms, the SVD, and the Jordan form |
| V. Further Tools | 20 to 23 | Kronecker products, norms and iterative methods, abstract spaces, and matrices in statistics |

If you remember your course well, read the Recall boxes and the chapter openings, skim the hand examples, and work the Core exercises, which is a quick path through Parts I and II. If you remember little, read everything in order and start each chapter's exercises with the Warm-Up group. If you want only what statistics needs most, follow the threads: Chapters 1, 2, 3, 5, 6, 7 for the foundations, then 9, 10, 11 for least squares, 15, 16, 17, 18 for eigenvalues and the SVD, and 23 to tie them together. Chapters 12 and 19 are optional as wholes, and so are the sections marked (Optional).

---

## 0.2 Three Threads

Three examples run through the book. Here they appear in miniature, on tables small enough to hold in your head, so that you can see what the later chapters are building toward. You do not need to understand the code yet. Read the results, and run the code after Section 0.4 if you like.

### 0.2.1 Regression: Fitting a Line Is Solving for One Vector

Five students record the hours they studied and their exam scores. The data are made up for the purpose.

| Student | 1 | 2 | 3 | 4 | 5 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Hours studied | 2 | 3 | 5 | 6 | 9 |
| Exam score | 60 | 55 | 72 | 66 | 87 |

We want the line $\text{score} \approx b_0 + b_1\,\text{hours}$ that fits the five points best, in the sense that it makes the sum of squared vertical gaps as small as possible. Written out, this is five equations in two unknowns, $b_0$ and $b_1$:

$$
\begin{aligned}
b_0 + 2b_1 &\approx 60 \\
b_0 + 3b_1 &\approx 55 \\
b_0 + 5b_1 &\approx 72 \\
b_0 + 6b_1 &\approx 66 \\
b_0 + 9b_1 &\approx 87
\end{aligned}
$$

There are more equations than unknowns, so no line passes through all five points and the equations cannot all hold exactly. Linear algebra restates the problem as one question about vectors: find the combination of the two columns $(1, 1, 1, 1, 1)'$ and $(2, 3, 5, 6, 9)'$ that lies closest to the score column $(60, 55, 72, 66, 87)'$ (the prime `'` marks the transpose, turning a row into a column). The answer is a projection, and Chapters 9 and 10 build the theory. For now, a library routine gives the answer.

```python
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

np.set_printoptions(precision=3, suppress=True)
Path("figures/ch00").mkdir(parents=True, exist_ok=True)

hours = np.array([2.0, 3.0, 5.0, 6.0, 9.0])
score = np.array([60.0, 55.0, 72.0, 66.0, 87.0])

# a table whose columns are the two vectors we may combine
table = np.column_stack([np.ones(5), hours])
coef, *_ = np.linalg.lstsq(table, score, rcond=None)
fitted = table @ coef
print(coef)
print(fitted)
print(score - fitted)
```

The best line is $\text{score} \approx 47.33 + 4.13\,\text{hours}$: about 4.13 more points per extra hour. The leftover gaps (the residuals) are $4.4, -4.73, 4.0, -6.13, 2.47$, and they add to zero. Figure 0.1 draws the line and the gaps.

![Figure 0.1. Five students, the best-fitting line, and the vertical gaps (residuals) that the line leaves. The line is the one that makes the sum of the squared gaps as small as possible.](../figures/ch00/fig_0_1_line.png)

```python
fig, ax = plt.subplots(figsize=(6, 4.5))
grid = np.linspace(1, 10, 50)
ax.plot(grid, coef[0] + coef[1] * grid, color="#1f77b4", lw=2)
ax.vlines(hours, fitted, score, color="#d95f02", lw=1.5, ls="--")
ax.scatter(hours, score, color="black", zorder=3)
ax.set_xlabel("hours studied")
ax.set_ylabel("exam score")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figures/ch00/fig_0_1_line.png", dpi=150)
plt.close(fig)
```

This thread returns in Chapter 1 (the slope as a shadow), Chapter 10 (least squares and the hat matrix), Chapter 11 (QR), and Chapter 23 (the mean and covariance of the estimate).

### 0.2.2 Covariance: How a Table of Variables Moves Together

The second thread starts with a bigger table. Two hundred students take four exams: math, physics, reading, and writing. The data are simulated, and the simulation has a known truth. Each student has two hidden abilities, a quantitative ability and a verbal ability. Math and physics scores depend on the first, reading and writing scores depend on the second, and each score has some individual noise. Because we wrote the simulation, we know that the four scores come from two causes, and we can check whether the methods of this book discover that.

```python
rng = np.random.default_rng(2024)
n = 200
quant = rng.normal(size=n)
verbal = rng.normal(size=n)
noise = rng.normal(size=(n, 4))
scores = np.column_stack([
    70 + 9 * quant + 4 * noise[:, 0],
    70 + 8 * quant + 5 * noise[:, 1],
    70 + 6 * verbal + 4 * noise[:, 2],
    70 + 5 * verbal + 5 * noise[:, 3],
])
print(scores[:3])
```

Each row is a student, and each column is an exam. The *covariance matrix* of a table like this has one row and one column for each exam. The entry in row $i$ and column $j$ says how exams $i$ and $j$ move together: it is positive when students who do well on one tend to do well on the other. The diagonal entries are the variances of the individual exams. The correlation matrix is the same table with every entry rescaled to lie between $-1$ and $1$.

```python
cov = np.cov(scores, rowvar=False)
corr = np.corrcoef(scores, rowvar=False)
print(cov)
print(corr)
```

The covariance matrix is

$$
\begin{bmatrix}
92.06 & 65.65 & -2.94 & -3.48 \\
65.65 & 79.55 & -1.31 & -1.04 \\
-2.94 & -1.31 & 53.49 & 25.16 \\
-3.48 & -1.04 & 25.16 & 48.41
\end{bmatrix}
$$

and the correlation of math with physics is $0.77$, of reading with writing is $0.49$, and between the two groups is close to zero. The table has two blocks, one for each hidden ability, and the numbers show it. A covariance matrix is symmetric (the entry for math and physics equals the entry for physics and math), and it has a deeper property that Chapter 17 explains: no combination of the exams can have a negative variance.

This thread returns in Chapter 2 (the table as a matrix), Chapter 10 (the sample covariance matrix), Chapter 17 (quadratic forms and why variances cannot be negative), and Chapter 23 (covariance matrices of random vectors).

### 0.2.3 Principal Components: The Direction of Greatest Spread

Suppose you want to summarize the four exam scores with fewer numbers. Which combinations of the four scores carry the most information? Principal components analysis answers this with the *eigenvalues* and *eigenvectors* of the covariance matrix. An eigenvector is a direction, and its eigenvalue is the variance of the scores measured along that direction. Chapter 15 defines both, and Chapter 16 shows why the covariance matrix has such directions at right angles to one another.

```python
vals, vecs = np.linalg.eigh(cov)
vals = vals[::-1]
vecs = vecs[:, ::-1]
vecs = vecs * np.sign(vecs.sum(axis=0))
print(vals)
print(vals / vals.sum())
print(vecs[:, :2])
```

The four eigenvalues are $152.0$, $76.0$, $25.7$, and $19.8$. The first two carry $55.6\%$ and $27.8\%$ of the total variance, together $83.4\%$, and the last two are small. Two directions describe most of what the four exams do, which matches the two hidden abilities in the simulation. The directions themselves are the first two columns of `vecs`:

$$
\begin{bmatrix}
0.739 & 0.022 \\
0.671 & 0.063 \\
-0.042 & 0.740 \\
-0.042 & 0.669
\end{bmatrix}
$$

The first direction puts nearly all its weight on math and physics, and the second on reading and writing. (The overall sign of an eigenvector is arbitrary, and the code fixes it so that the entries sum to a positive number.) The method has found, from the table alone, that there are two groups of exams. Figure 0.2 shows the two views side by side.

![Figure 0.2. Left: math and physics scores for the 200 simulated students move together. Right: the four eigenvalues of the covariance matrix; two are large and two are small, matching the two hidden abilities.](../figures/ch00/fig_0_2_components.png)

```python
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
axes[0].scatter(scores[:, 0], scores[:, 1], s=14, color="#1f77b4")
axes[0].set_xlabel("math score")
axes[0].set_ylabel("physics score")
axes[0].grid(alpha=0.3)
axes[1].bar(np.arange(1, 5), vals, color="#1f77b4")
axes[1].set_xticks(np.arange(1, 5))
axes[1].set_xlabel("component")
axes[1].set_ylabel("eigenvalue (variance)")
fig.tight_layout()
fig.savefig("figures/ch00/fig_0_2_components.png", dpi=150)
plt.close(fig)
```

This thread returns in Chapter 16 (eigenvalues of symmetric matrices and the principal axes), Chapter 18 (the singular value decomposition, which computes components without forming the covariance matrix), and Chapter 23 (putting regression and components together).

---

## 0.3 How the Book Works

Each chapter follows the same rhythm, so you always know what to expect.

1. **A picture or a small example comes first.** A drawing, or a 2 by 2 or 3 by 3 matrix with real numbers, sets up the question.
2. **Then the definition and the result.** The idea is stated in words and in symbols, and the main results are stated exactly and proved. Definitions, theorems, and examples are numbered in one running count within each chapter, so "Theorem 7.2" is the second numbered item of Chapter 7.
3. **Then a hand-sized example,** with every intermediate matrix written out so you can check each entry on a calculator.
4. **Then the link to statistics,** using one of the three threads.
5. **Then code.** Where an algorithm is taught, we write it from a few lines first and then compare it with the library routine.

Three more conventions help you move through the text. A *Recall* box is a short reminder of something from your earlier course that the section builds on. If you remember it, skip the box. A section or subsection marked *(Optional)* can be skipped on a first reading, and later material never depends on it. A *Chapter at a Glance* box at the start of each chapter previews what is coming, and it may mention symbols that the chapter has not introduced yet.

Every chapter ends with exercises. The math exercises come first and make up most of the set, in three groups: Warm-Up (a step or two on a small matrix), Core (the main ideas, including proofs), and Stretch (harder proofs and extensions). They look like the problems in a mathematical statistics text. A few coding exercises follow, and they are the applied complement: they check a theorem numerically, reproduce a figure, or run a small simulation. **Every exercise, math and coding, has a complete worked solution** in the `solutions/` folder, one file per chapter. Try an exercise before you read its solution.

All data in the book are simulated or made up for the purpose, and they are labeled as such. Simulating the data has an advantage: the truth is known, so you can see what a method recovers and what it misses.

---

## 0.4 Setting Up Python

The code in this book uses Python with two libraries: `NumPy`, which stores vectors and matrices and does the arithmetic on them, and `matplotlib`, which draws figures. Two more libraries appear rarely. `SciPy` supplies sparse matrices and a few routines that `NumPy` lacks, and `SymPy` does exact arithmetic with fractions and symbols. Each time one of them is used, the text says so and gives the reason, so you will never be surprised by an import. Appendix A gives installation steps and a short tour of the language.

Check your setup by running the following. The version numbers on your machine will differ from ours, which is fine. Any recent Python 3 with a recent `NumPy` and `matplotlib` will do.

```python
import sys
import numpy
import matplotlib

print(sys.version.split()[0])
print(numpy.__version__)
print(matplotlib.__version__)
```

Three habits make the code easier to follow.

- **Run each chapter's code from top to bottom.** The code blocks in a chapter form one script, and later blocks use names that earlier blocks defined.
- **Check the numbers.** Every number quoted in the text came from running the code shown, with the seeds shown. If your output differs, look for a typo.
- **Seeds.** Whenever the code draws random numbers, it starts from a fixed seed, as in `np.random.default_rng(2024)`, so that you get the same numbers we did.

---

## 0.5 A Ten-Question Diagnostic

These ten questions test what you remember from an introductory course. Do them with pencil and paper, without looking anything up, and then check your answers against the solutions in `solutions/ch00_solutions.md`. They are not meant to be a hard test. They are meant to show you which chapters deserve a close read.

**D1.** (Chapter 1) Compute $(1, 2, 3)' + (4, -1, 0)'$ and $2\,(1, 2, 3)'$.

**D2.** (Chapter 1) Compute the dot product of $(1, 2, 3)'$ and $(4, -1, 0)'$. Are the two vectors perpendicular?

**D3.** (Chapter 2) Compute the product of the matrix with rows $(1, 2)$ and $(3, 4)$ and the vector $(1, 1)'$.

**D4.** (Chapter 2) Let $\mathbf{A}$ have rows $(1, 2)$ and $(0, 1)$ and let $\mathbf{B}$ have rows $(1, 0)$ and $(3, 1)$. Compute $\mathbf{A}\mathbf{B}$ and $\mathbf{B}\mathbf{A}$. Are they equal?

**D5.** (Chapter 3) Solve the system $2x + y = 5$, $x - y = 1$.

**D6.** (Chapter 3) Find the inverse of the matrix with rows $(2, 1)$ and $(1, 1)$.

**D7.** (Chapters 6 and 7) Are the vectors $(1, 0, 1)'$, $(0, 1, 1)'$, and $(1, 1, 2)'$ linearly independent? What is the dimension of the space they span?

**D8.** (Chapter 14) Compute the determinant of the matrix with rows $(3, 1)$ and $(2, 4)$. What does a nonzero determinant tell you about the matrix?

**D9.** (Chapters 15 and 16) Find the eigenvalues of the matrix with rows $(2, 1)$ and $(1, 2)$, and one eigenvector for each.

**D10.** (Chapters 1 and 10) Find the number $c$ that minimizes $(1 - c)^2 + (2 - c)^2 + (6 - c)^2$, and say what $c$ is in statistical terms.

Score yourself by the number you got right. With 8 to 10 right, you can move quickly through Parts I and II, reading the Recall boxes and trying the Core exercises. With 4 to 7 right, read the chapters in order and do the Warm-Up exercises as you go, which will rebuild what has faded. With 3 or fewer right, nothing is wrong: read everything slowly, and work every Warm-Up exercise before moving on. The chapter numbers in parentheses tell you where each topic is rebuilt.

---

## Exercises

The math exercises of this chapter are the ten diagnostic questions in Section 0.5, and their worked solutions are in `solutions/ch00_solutions.md`. The coding exercises follow.

### Coding Exercises

**0.C1.** Run the version check in Section 0.4 on your machine and report the three version numbers. Then create the array `np.arange(1, 6)`, print its shape, its sum, and the sum of its squares, and check each by hand.

**0.C2.** Rerun the simulation of Section 0.2.2 with seed 7 instead of 2024. Print the four eigenvalues of the covariance matrix and the fraction of the total variance carried by the first two. How much do the numbers change from the seed 2024 values? What stays the same, and what does that say about the hidden structure?

**0.C3.** Using the five students of Section 0.2.1, compute the sum of squared residuals for the best line (the code there gives the residuals). Then compute it for the line $\text{score} = 45 + 4\,\text{hours}$ and for the line $\text{score} = 50 + 3\,\text{hours}$. Which of the three has the smallest sum, and is that what you expected?

---

## What Comes Next

Chapter 1 starts from the beginning. A column of numbers becomes a vector, vectors get lengths and angles, and the dot product leads to the first projection. By the end of it, the slope of the regression line in Section 0.2.1 will have appeared as a shadow, and the correlation between hours and scores will have appeared as a cosine.
