# Appendix D: Further Reading and Where to Go Next

This appendix names ten books that continue where this one stops, grouped by purpose. Each entry says in a sentence what the book is good for. The list is short on purpose and is a starting point, not a survey.

---

## D.1 Linear Algebra Texts, at Three Levels

Linear algebra texts range from applications-first to proof-first. Three levels are useful for a reader of this book.

**A friendly second pass.** *Introduction to Linear Algebra* by Gilbert Strang is a long-standing first course that is organized around the four fundamental subspaces and around applications, so it is a good companion for Chapters 1 to 9 and for the view of matrices as operators on columns. *Matrix Analysis and Applied Linear Algebra* by Carl Meyer is a matrix-centered text that covers much of the same ground as this book, including generalized inverses and the Jordan form, with many exercises and a stronger emphasis on proof than a typical first course.

**A proof-based course.** *Linear Algebra Done Right* by Sheldon Axler is the place to learn the subject for abstract vector spaces and linear maps, which is the viewpoint of Chapter 22. It takes an approach that avoids determinants until late, so it makes a good complement to Chapter 14 and the chapters on eigenvalues.

**A graduate reference.** *Matrix Analysis* by Roger Horn and Charles Johnson is the standard reference for matrix theory at an advanced level, with full treatments of eigenvalues, the Jordan form, norms, positive definite matrices, and inequalities. It is a book to consult for a specific theorem more than a book to read straight through.

---

## D.2 Numerical Linear Algebra

This book builds algorithms from scratch on small matrices to show what they do. Real software must also handle rounding error, speed, and large sizes, and two books cover that ground.

*Numerical Linear Algebra* by Lloyd Trefethen and David Bau is a compact set of short lectures on the singular value decomposition, QR factorization, conditioning, stability, and eigenvalue algorithms, and it reads well after Chapters 11, 12, 18, and 21. *Matrix Computations* by Gene Golub and Charles Van Loan is the encyclopedic reference on matrix algorithms, valuable when you need the details of how a particular computation is done and what can go wrong.

---

## D.3 Linear Models and Multivariate Statistics

The statistical use of matrices is the subject of Chapters 10 and 23, and the following books develop it.

*Linear Algebra and Matrix Analysis for Statistics* by Sudipto Banerjee and Anindya Roy is a linear algebra text written with statisticians in mind, and it is a natural next step after this book for a reader who wants more of the matrix theory behind linear models. *Matrix Algebra From a Statistician's Perspective* by David Harville is a detailed reference on matrix results used in statistics, including generalized inverses and quadratic forms, written with complete proofs. For the statistical theory of linear models (estimability, Gauss-Markov, and normal-theory inference), *Plane Answers to Complex Questions* by Ronald Christensen develops the geometry-first view in full; for applied regression modeling, *Linear Models with R* by Julian Faraway (or the Python package `statsmodels` alongside the `NumPy` and `SciPy` reference manuals) connects these fits to data and diagnostics.

For multivariate analysis (principal components, the multivariate normal distribution, and hypothesis tests on covariance matrices), *Applied Multivariate Statistical Analysis* by Richard Johnson and Dean Wichern builds directly on the spectral, quadratic-form, and SVD tools of Chapters 16, 17, and 18.

---

## D.4 Matrix Calculus and Matrix-Variate Methods

This book does not differentiate with respect to matrices. When you need to, for maximum likelihood with a covariance matrix or for sensitivity of an estimate, the standard source is *Matrix Differential Calculus with Applications in Statistics and Econometrics* by Jan Magnus and Heinz Neudecker. It develops derivatives of matrix functions through differentials, using the Kronecker product, the vec operator, and the commutation matrix of Chapter 20, with applications to statistics and econometrics.

Taken together, the list suggests three directions. Toward theory, read Axler's text and then Horn and Johnson. Toward computation, read Trefethen and Bau and then implement the algorithms of Chapters 11, 12, and 18 on larger problems. Toward statistics, read Harville or Banerjee and Roy alongside a course on linear models, and use Faraway's book to practice the fitting side. Whichever direction you take, keep small examples and a computer within reach: a claim that can be checked on a three by three matrix is a claim you understand.
