# Math2Model

**Math2Model** is a collection of machine learning models built **from the mathematics up**.

Instead of relying on high-level machine learning libraries such as Scikit-learn, this project focuses on understanding what happens underneath the model — from mathematical equations and cost functions to gradients, optimization, and predictions.

The goal is simple:

> **Understand the math. Implement the algorithm. Build the model.**

## Why Math2Model?

Machine learning can often feel like:

```python
model.fit(X, y)
```

But what actually happens inside `fit()`?

Math2Model explores that question by implementing ML algorithms using fundamental Python scientific-computing tools such as **NumPy**, **SciPy**, and **Pandas**, while avoiding high-level ML frameworks wherever possible.

Each model is designed to connect:

**Mathematics → Algorithm → Python Implementation → Results**

## Philosophy

Math2Model is not intended to replace professional machine learning libraries.

Instead, it is a learning-focused project designed to answer:

**"What is actually happening inside a machine learning algorithm?"**

By implementing the mathematics directly, the project makes the connection between equations taught in machine learning courses and the code used to build real models more visible.

## Tech Stack

* **Python**
* **NumPy** — numerical computation
* **SciPy** — scientific computing where required
* **Pandas** — dataset manipulation
* **Matplotlib** — visualization

High-level machine learning frameworks are intentionally avoided in the core implementations.

The project will continue expanding with additional algorithms as their underlying mathematics is studied and implemented.

## Core Idea

Math2Model is built around one principle:

> **Don't just use the model. Understand the mathematics that makes the model work.**

## Roadmap & Progress

- [x] Linear Regression
- [x] Logistic Regression
- [x] Naive Bayes — Email Spam Classifier
- [x] Polynomial Regression
- [x] L2 Regularization
- [x] L1 Regularization
- [x] L1 vs L2 Regularization
- [x] Solved California Housing Dataset using Polynomial Regression and L2 Regularization
- [x] SVM (without the kernel trick)
- [ ] Neural Networks
- [ ] KNN
- [ ] K-Means
- [ ] Decision Trees
- [ ] Random Forests
- [ ] XGBoost

